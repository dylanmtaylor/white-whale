<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/restore-direct (4b4ab362 on main 3e03ef82) for WW_PREFIX_RESTORE_DIRECT (+ _CHUNK_MIB, _HASH_THREADS) and WW_PREFIX_QUEUE_PIN. The O_DIRECT read is correct: the whole file is read from offset 0 into one page-aligned anonymous mapping, every request offset is a multiple of the piece size (a multiple of 4096), the last piece is requested rounded up to 4 KiB and the result is cut to the file length; the header is the first 72 bytes of piece 0. Errors end the read cleanly and fall back as before (no double discard: the discard re-check stays buffered). One medium fix: a queue pin on an asynchronous store still in flight counted 0 bytes, so in-flight pins could pass the 3/4 cap (production runs WW_PREFIX_STORE_ASYNC=1); now ready stores are published first and an unready one counts at its bound. One low fix: a reader-thread panic left the reading thread waiting forever; now a failed piece. Doc fixes: API.md failed wording, the cap is per pin kind, the micro-benchmark README entry. New CPU+disk measurement: O_DIRECT also wins on page-cache-resident (214 -> 75 ms) and just-written, unsynced files (190 -> 69 ms, 864 MB XXH3 file). Engine tests 771 + 6 + 14. GPU gates: plan round 3 plus a pin-exercised check.
link: context-restore-400k-2026-12-13.md
-->
# Review: O_DIRECT snapshot reads and queue-time pins (`WW_PREFIX_RESTORE_DIRECT`, `WW_PREFIX_QUEUE_PIN`), 2026-12-13

Independent CPU-only review of `feature/restore-direct`, for whoever runs the GPU session or merges the branch.

- Design and evidence: [context-restore note §10](context-restore-400k-2026-12-13.md#10-built-o_direct-reads-and-queue-time-pins-2026-12-13).
- Plan: [context-restore-bracket.md, round 3](../../benchmarks/harness/plans/context-restore-bracket.md#round-3-o_direct-reads-and-queue-pins-featurerestore-direct-2026-12-13).

## 1. Verdict and branches

**MERGE-with-fixes.** No finding blocks the GPU round; the fixes are pushed.

| Branch | Commit | Content |
|---|---|---|
| `feature/restore-direct` | `4b4ab362` | reviewed (on `main` `3e03ef82`) |
| `review/restore-direct-fixes` | on top | F1, F2 fixes + tests, F3–F5 doc fixes, the bench's warm / dirty regimes, this note |

Engine tests on the fixes head: 771 + 6 + 14 passed (§5).

## 2. Findings, by severity

| # | Severity | Finding | Failing scenario | Status |
|---|---|---|---|---|
| F1 | Medium | `queue_pin` sized every key from the RAM tier only. A target whose asynchronous store is still in flight (pinned by design) counted **0 bytes**, at the cap check and later as a held pin | Production runs `WW_PREFIX_STORE_ASYNC=1`. Agents' next turns queue while their last stores are in flight: every such pin passes the cap. Once the images land, the queue pins can cover the whole tier. Every later insert then stays out of RAM until those jobs are admitted, including RAM-only share points and own-output images, which are lost | **Fixed:** with the pin on, `prefetch_with` publishes ready stores first (`land(false)`, as every lookup does), so they count at their real size. A store still in flight counts at its read bound (6 MiB + 2 KiB per token). `QueuePins` records each key's size at pin time. Test `queue_pins_on_in_flight_stores_count_toward_the_cap` fails on the old code (8 of 8 pinned) |
| F2 | Low | A panic in a direct-read worker left its piece `Pending`; the reading thread waited on the condvar forever and the scope never joined | Only on a bug (slice bounds) or an allocator abort; a hang of the scheduler thread or an async reader slot | **Fixed:** the worker's read runs under `catch_unwind`; a panic is a failed piece ("prefix direct reader panicked"). Test `a_direct_read_piece_failure_ends_the_read_cleanly` injects EIO on the first, a middle and the last piece, panics on 1 and 4 workers, and `EINVAL` mid-file |
| F3 | Low (doc) | API.md: `failed` said "the buffered path's fallback follows". A failed direct read is not re-read buffered; the caller's existing fallback runs: an async read's admission reads again, a synchronous restore discards after a buffered re-check and tries a shallower snapshot | A reader expecting a buffered retry after every `failed` | **Fixed** (API.md) |
| F4 | Low (doc) | The queue pins' 3/4 cap is their own. `WW_PREFIX_PENDING_PIN` (3/4) and `WW_PREFIX_SHARE` (1/2) have separate caps, so pins of all kinds together can cover the tier | Production runs `WW_PREFIX_SHARE=1` (pending pins off): share pins (≤ 1/2) plus queue pins (≤ 3/4) can cover the tier during a shared fan-out with queued RAM hits; new entries then stay out of RAM until admissions release pins. Performance only | **Documented** in `tools/configuration.toml` (CONFIGURATION.md regenerated) |
| F5 | Low (doc) | `benchmarks/micro/README.md` had no entry for `restore-direct/` | — | **Fixed:** section with build and run lines |
| F6 | Info | A non-EOF short `O_DIRECT` read with an unaligned count makes the next `pread` unaligned: `EINVAL`, reported as "unsupported here" and read buffered | Not seen on ext4 (direct reads return whole blocks except at EOF) | Accepted: the result is correct; only the log line's wording is wrong |
| F7 | Info | `prefix_queue_pin.evictions_refused` counts every insert into a full tier that finds a queue-pinned entry, also when an unpinned victim is evicted instead. The name reads like a refusal count; API.md states the real meaning | — | Not changed |
| F8 | Info | `WW_PREFIX_RESTORE_HASH_THREADS` = read workers; the digest is single-threaded (documented). On the bench 2 workers are equal to or better than 4 in both runs: §4 | — | GPU gate G5 |
| F9 | Info | `MADV_HUGEPAGE` on the read mapping: with THP `defrag=madvise` (this host) the first-touch faults of the `O_DIRECT` pins may compact memory directly | Not seen on the bench (the host had 170 GiB available) | GPU gate G6 |

## 3. Verification by question

### 3.1 O_DIRECT read (`src/prefix_direct_io.rs`)

| Question | Answer (code read) |
|---|---|
| Buffer alignment | One `MmapMut::map_anon` of the file size rounded up to 4096: page-aligned |
| Offsets, lengths | The read starts at offset 0 (header included), so piece `i` starts at `i * chunk`, and `chunk` is checked to be a multiple of 4096. Each request is `chunk` long; the last is `aligned - start`, a multiple of 4096 |
| Header | The first 72 bytes of piece 0; `begin` (magic, key, expected digest) runs once piece 0 has landed. No separate unaligned header read |
| Tail not a multiple of the block size | Requested rounded up into the mapping; the kernel returns the bytes up to EOF; `got >= want` ends the loop; `Bytes::slice(..total)` cuts the tail. Unit-tested with a payload of 3 MiB + 5 bytes |
| Partial reads | Looped at `start + got`; `Ok(0)` before `want` is `UnexpectedEof` (truncated file) |
| A piece fails while others are in flight | The worker marks it `Failed`, stores the first error, sets `abort`, notifies. The reading thread stops at that piece or at any pending piece once an error exists. Workers finish their current `pread` and exit; `thread::scope` joins them; the mapping drops |
| Order of the digest | In file order: the reading thread waits for piece `i` before hashing it, so no reorder buffer is needed; every piece is already in place in the mapping |
| Memory | One mapping per read, the same size as the buffered `Vec`, and no extra 64 MiB piece buffers. Peak with 6 readers = 6 images, as before |
| Threads | Scoped per read (`threads.min(pieces)`), joined before return; none leaked. 6 readers x 4 = 24 short-lived threads |
| `EINVAL` / unsupported | At open or from any piece: `Outcome::Unsupported`; the caller counts it, logs once, reads buffered |
| Failure paths unchanged | Size, magic, key and digest checks are the buffered ones. A failed direct read returns `Err`; async: the admission reads again; sync: discard with a buffered re-check, so a good file is never removed because of a direct-read error. Async readers never discard |
| Coherence with the persist path | Persist = `NamedTempFile` write, then rename into place; no fsync. A reader opens the final name only after the rename (whole file). `O_DIRECT` writes dirty ranges back before reading. Measured: a just-written, unsynced file verifies (§4) |
| Page cache, write path | Write path, `posix_fadvise` and the DSpark sidecar reads unchanged |

### 3.2 Queue pins (`src/prefix_restore.rs`, `src/prefix.rs`, `src/api/scheduler.rs`)

| Question | Answer |
|---|---|
| Pin vs the admission's choice | The pin names the deepest candidate present at queue time. If a deeper one appears before admission, admission restores that one; the pin is useless but still released at admission. The pinned entry cannot vanish meanwhile: `forget_share_point` and every eviction skip pinned keys; other RAM removals move the entry to the back |
| Release on every exit | The `QueuePin` lives in the job's `RestoreHold`. It drops at the end of `admit` (after `start`, also on the closed-reply early return), and when the job is cancelled, times out, errors or the scheduler exits. Scheduler test covers admitted + dropped |
| Eviction orders | `pinned()` covers queue pins. `oldest` leaves its fast path when any queue pin exists; `burst` and `chain` skip pinned keys. With every remaining entry pinned, the new durable entry stays out of RAM (disk has it); a RAM-only entry is dropped. Pinned + superseded: not a victim, and stores do not fail |
| Refused pin | `NotNeeded`: the job restores exactly as without the flag |
| Six 404k requests | 6 x 723 MB = 4.04 GiB; cap 3/4 x 6 GiB = 4.5 GiB: six fit, a seventh is refused (`capped`). Sidecars (≤ 2 MiB) are counted. With F1, six still-in-flight 404k stores count 6 x 795 MiB = 4.66 GiB, so the sixth would be refused until its image lands; the `land(false)` publishes ready ones first |
| `/metrics` | `taken`, `released`, `held`, `peak_held` consistent (`held` = taken − released) |

### 3.3 Conventions

| Check | Result |
|---|---|
| `runtime_flags` + test, `env_registry`, `configuration.toml` + CONFIGURATION.md, `gen_override` + `override.yml`, `tp2-prefill.yml` pass-throughs | Present for all four flags |
| API.md | Both `/metrics` blocks present (F3 fixed) |
| `DS4_` literals, the private model-rotation tool, keys | None in the diff |
| Notes, plan, ledger | Note §10, plan round 3, ledger lines present; index entry regenerated. Plan: one gate row added (§6, G4) |
| `benchmarks/micro/restore-direct` | Documented now (F5) |

## 4. Micro-benchmark: warm and just-written files (2026-12-13, measured)

`REGIMES=1` (added in this review) reads the XXH3 copy page-cache-resident (`warm`) and right after a buffered rewrite
without fsync (`dirty`), next to the cold rows. Source: an 864,287,448-byte production snapshot (larger than §10's
721 MB file); 3 runs, ms per file (min / median / max); production serving, no bench container.
[Raw](../../benchmarks/results/agents/restore-direct-20261213/review-regimes-run1.txt).

| XXH3 file | Sync today | Async today (64 MiB pipelined) | Direct 64 MiB x 4 |
|---|---|---|---|
| Cold | 242.7 / 247.0 / 266.7 | 238.5 / 243.2 / 253.3 | 64.9 / 65.5 / 66.2 |
| Warm (page cache) | 213.3 / 214.7 / 216.4 | 211.2 / 212.3 / 213.7 | 64.2 / 75.0 / 75.0 |
| Dirty (just written) | 210.4 / 210.4 / 213.8 | 184.9 / 189.9 / 194.3 | 69.1 / 69.2 / 73.1 |

- **Direct wins in every regime.** The buffered cost is the page faults and the copy, not the drive, so a cached file
  is barely faster than a cold one (214 vs 247 ms).
- **Just-written files:** the forced write-back did not show up (69 ms); the digest verified, so coherence holds.
- **Workers (F8):** this run, SHA-256 x2 339.9 ms vs x4 404.5 ms; XXH3 x2 63.0 vs x4 65.5. §10's run: x2 ≤ x4 too
  (285.4 / 292.9, 52.5 / 53.5).
- Six XXH3 files at once: pipelined 549.8 ms, direct x4 401.1 ms, direct x2 390.5 ms (medians).

## 5. Tests

- Engine, `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` on the fixes head: **771
  passed**, 0 failed, 122 ignored (unit; 769 + the two new tests), plus 6 and 14 passed (integration).
- Python (`python3 -m unittest discover -s tests -p 'test_*.py'`): 371 tests, OK after this note exists (5 skipped).
- New tests: `queue_pins_on_in_flight_stores_count_toward_the_cap`, `a_direct_read_piece_failure_ends_the_read_cleanly`
  (`src/prefix_restore_tests.rs`).

## 6. GPU gates

Plan round 3 as written, plus:

| # | Gate | Why |
|---|---|---|
| G1 | Hashes equal across C / D / Q and pass 1 (the plan's identity rows) | Same bytes is the claim |
| G2 | `prefix_restore_direct.failed` = 0 and `fallbacks` = 0 on every boot; no "prefix direct read" log line | ext4 on `/home` supports `O_DIRECT` |
| G3 | `prefix_queue_pin.held` = 0 at the end; `capped` reported per boot | F1: in-flight pins now count; a non-zero `capped` with six 404k agents means stores were still in flight at queue time |
| G4 | **Pin exercised**: C's and D's `prefix_restore_async.sync_reads` (row added to the plan) | Q's "0 synchronous fallbacks" proves nothing if C and D had none |
| G5 | D at `WW_PREFIX_RESTORE_HASH_THREADS=2` as a runtime flip on the held D boot (one extra pass-2 sample) | F8: 2 workers ≤ 4 in both bench runs |
| G6 | Host: `MemAvailable` ≥ 34 GiB, and `compact_stall` in `/proc/vmstat` before / after each arm | F9: THP direct compaction |
| G7 | C6 decode guard within ±3 % (plan) | 24 read workers beside the CPU-expert pools |
