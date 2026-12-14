<!-- status: record
conclusion: MERGE-with-fixes. Review of fix/prefix-async-eviction (f35c282a; fix b47428e2), the fixes of prefix review findings P2, P3, P5, P6 and P10. P2 (reader generations), P10 (reader panics), P3 (RAM-hit disk touch) and P5 (RAM-only tracking, durable upgrade without re-encode) are correct as written; the P2 and P10 tests fail on the old code. One medium finding in P6: a persist the pool refused stayed RAM-only with no retry (only a later durable store of the same key wrote it, which next turns do not make), so it was lost on RAM eviction and at exit, and forget_share_point could drop it as a share point. Fixed: refused persists are retried from their RAM bytes at every land, flushed at exit, and kept from share-point forgets (persist_deferred_written / _dropped). Two low fixes: the checksum is computed before the directory lock (two workers had no effect), durable_upgrades counts only real writes. Merged with fix/prefix-durability (P1, P4): conflicts only in CONFIGURATION.md and the review note; the persist pool keeps trim_disk_in under the lock and every temp file is created under it, so a trim never removes an in-flight write. Engine cargo test on the fixes branch: 808 + 6 + 14 passed. GPU gates: restore fixture with queue pins, six-agent cold burst with the persist counters, forced refusals, identity against pass 1.
link: code-review-prefix-2026-12-13.md
-->
# Review: prefix tier fixes P2, P3, P5, P6, P10 (2026-12-13)

Independent CPU-only review of `origin/fix/prefix-async-eviction` (head `f35c282a`, fix `b47428e2`) for whoever
merges it or runs its GPU gates. Findings under review: [code-review-prefix-2026-12-13.md](code-review-prefix-2026-12-13.md).

**Verdict: MERGE-with-fixes** (branch `review/prefix-async-fixes`: the feature branch, `origin/main`, then
`origin/fix/prefix-durability` merged in, then the fixes). The new flags keep their defaults; the GPU gates in
[section 7](#7-gpu-gates) decide the persist budget.

## 1. Findings

| # | Severity | Finding | Failing scenario | Status |
|---|---|---|---|---|
| R1 | Medium | A durable store the persist pool refused stays RAM-only with no retry: lost on RAM eviction, at exit, and by a share-point forget of the same key ([details](#r1-refused-persists)) | Six cold ~401k prompts finish together: 12 images of ~0.72 GB against a 2048 MiB budget; some refused checkpoints are evicted before any write | Fixed ([details](#r1-refused-persists)) |
| R2 | Low | `WW_PREFIX_PERSIST_THREADS=2` had no effect: the checksum was computed after the directory lock was taken, so the second worker only waited on the lock | Two stores in quick succession: the second image's hash starts only after the first write ends | Fixed: hash before the lock (the existing-file check runs before and after it). The lock is now held for trim and write only, which also shortens the `discard` wait of P7 |
| R3 | Low | `durable_upgrades` counted every durable store of a RAM-only key, also when nothing was written (no disk tier, file already present, image over the disk limit) | Share points without a disk tier inflate the counter | Fixed: counted only when a write is submitted |
| R4 | Low | A RAM-only store over an existing file (a share point at a key a previous boot wrote) is marked RAM-only although a disk copy exists, so `touch_disk` skips its RAM hits: the P3 fix misses that key | A shared system-prompt share point served from RAM all day; its older file ages out of the disk LRU | Open: one `exists()` per RAM-only store fixes it. Safe direction: `forget_share_point` drops only the RAM copy |
| R5 | Low | A key evicted from RAM while its write is still pending is encoded again and queued a second time by a later store of that key (double budget use; the second write finds the file and skips) | Burst with a small RAM tier | Open: track the pending keys in `DiskIo` |
| R6 | Info | Write order: two workers may write different keys out of submission order (no LRU effect). Two writes of one key carry identical bytes: the first wins, the second skips under the lock. A queued write whose entry left RAM is still written, as it should be: the disk tier holds evicted entries | — | Sound |
| D1 | Doc | The fix's note text says a refused store "is written by a later durable store of the same key"; true but rare (R1) | — | Section 5.3 of the review note now points here; CONFIGURATION.md text updated |

### R1: refused persists

- **Before the fix.** A refused store was marked RAM-only and kept in RAM. Only a later durable store of the **same
  key** wrote it (the P5 path); a conversation's next turn stores deeper keys, not that one.
- **Losses.**
  - The RAM tier (6 GiB, about 8 images of ~0.72 GB) evicts refused entries under the later stores of the burst; the
    agent's next turn restores a shallower checkpoint and prefills the rest cold.
  - At exit nothing wrote them; the old per-store threads were joined at exit, so every store used to reach disk.
  - The entry sits in `ram_only`, so `forget_share_point` drops it when a leader's share point at the same key is
    superseded: the P5 failure, back through the refusal path.
- **Fix.**
  - Refused keys go on `DiskIo::deferred` and are retried from their RAM bytes (`Bytes` clones, no extra memory) at
    every `land` (each step, every lookup and store) while the pool has room (`Persister::fits`, no refusal counted).
  - `Drop` writes the remaining deferred entries beyond the bounds (their bytes are resident), then joins the pool.
  - `forget_share_point` skips deferred keys.
  - Counters: `persist_deferred_written`, and `persist_deferred_dropped` for an entry that left RAM before its retry.
- **Tests.** `a_refused_persist_is_retried_from_ram_and_kept_from_share_point_forgets` (retry without a second store,
  forget skips it, eviction counted as dropped) and `a_refused_persist_is_written_at_exit`.

## 2. P2 and P10: reader generations and panics

Every path that touches a slot, checked against the fixed code (`src/prefix_restore.rs`):

| Path | Slot | `reading` | `staged` / bytes |
|---|---|---|---|
| `start`, thread spawned | new slot, `gen = ++next_gen` | +1 | — |
| `start`, spawn fails | lands `Err` at once (`State::land`) | +1 then −1 | +1 (dropped with the ticket) |
| reader ends, own slot present | fills it | −1 | +1, +bytes |
| reader ends, slot gone or another generation | untouched, bytes dropped, `stale` +1 | −1 | — |
| reader panics | caught, lands as `Err`, `panicked` +1 | −1 | +1 |
| `take` | result moved out | — | −1, −bytes |
| last ticket drops, landed and not taken | removed, `unused` +1 | — | −1, −bytes |
| last ticket drops, read in flight | removed, `unused` +1; the reader then takes the stale row | — | — |

- **ABA.** Generations come from a `u64` counter that never wraps; a dropped slot's generation is never reissued.
- **Key and generation.** A live ticket's generation always equals its key's current slot: a slot is removed only
  when its last ticket drops. The landing compares both. A different prompt with the same key gets the same bytes
  (the key binds the token prefix and the namespace), so joining it is correct.
- **`take` is keyed by key only.** A job's `restore_at` may take a staged shallower key that another job's ticket
  names. This predates the branch and is harmless: the bytes go into the RAM tier and the other job's admission
  finds them there.
- **Queue pins** (`WW_PREFIX_QUEUE_PIN=1`, production) hold RAM entries and never enter the reader pool, so they do not
  interact with generations. The scheduler's `RestoreHold` polls `ready()` of its own generation.
- **Tests fail on the old code** (read, not run on the old tree): `a_re_read_after_a_cancelled_read_...` asserts
  `!j2.ready()` after the old reader ends, which the old key-only landing made true. The P10 tests wait for `ready()`
  after a panic, which the old code never reached (10 s timeout).

## 3. P3: RAM-hit touch

- **Cost.** At most one `open` + `futimens` + `close` per key per `WW_PREFIX_DISK_TOUCH_S` (60 s), on the scheduler
  thread; the interval is per key (`DiskIo::touched`, pruned past 4096 keys).
- **Missing file.** `open` fails, nothing is counted or returned, and the key waits a full interval before the next
  try. A restore never fails because of a touch.
- **No lock.** The touch races with a trim harmlessly: the trim reads mtimes and deletes; a touch of a deleted file
  fails silently.
- Gap: R4.

## 4. P5: RAM-only entries and the durable upgrade

- **Same file as the normal path.** `make_durable` hands the RAM entry's `Bytes` to the same persist closure: magic of
  `checksum_now()`, key, digest, payload. A RAM-only target image and a durable one both come from
  `encode_snapshot(pos)`, and sidecars from the same draft bytes, so the file is byte-identical to a normal store.
- **Through evictions, supersession and pins.** Marks may outlive their RAM entry (pruned in `save`); a stale mark is
  harmless: such a key has no disk copy, a later durable `save` clears it, and `retry_deferred` drops a deferred key
  that left RAM. Pins are checked before the mark in `forget_share_point`.
- **`forget_share_point`.** Drops only RAM-only entries that are not deferred durable stores, as the review's
  suggested fix and the share-point design (share points are a leader's RAM-only extras) intend.
- **Refused upgrade.** `make_durable` clears the mark even when the pool refuses; with R1's fix the key is deferred
  instead of forgotten.

## 5. P6: the persist pool

| Property | Verdict |
|---|---|
| Queue and byte accounting on success, error, panic | Released in `run` on every end (`catch_unwind`); the done channel disconnects on panic too |
| Directory lock per write, not per queue | Yes: each job takes `lock_dir` for its trim and write |
| One oversized image alone | Accepted when nothing is pending (`pending > 0` guard) |
| Spawn failure | Another worker picks the job up; with no worker the caller writes inline |
| Shutdown | `Drop` lands in-flight stores, flushes deferred writes (R1 fix), then `finish` waits for every accepted write and joins the workers: the old join behaviour |
| Runtime bounds | Read at each store; a lower bound applies as pending writes finish |

**Default budget (2048 MiB).**

- The pool holds `Bytes` clones of RAM-tier entries. A pending image costs memory beyond `WW_PREFIX_RAM_MIB` only
  after the RAM tier dropped it, so 2048 MiB is the worst case of extra RSS, not the steady cost.
- Write speed: buffered writes measured 7.6–8.7 GB/s and SHA-256 2.6 GB/s ([session Z](../../benchmarks/reports/session-z-20261213.md));
  production writes XXH3. An image of ~0.72 GB therefore drains in well under a second (estimate).
- Volume: a six-session `udc6` run wrote 8.70–12.68 GB of snapshots ([PCIe and NVMe audit, row 12](pcie-nvme-bandwidth-audit-2026-12-13.md)).
- With R1's retry, a refusal loses nothing unless the entry leaves RAM before the pool has room
  (`persist_deferred_dropped`). Raising the budget to 4096–6144 MiB would cost at most 2–4 GiB more RSS in that case,
  against the host's 32 GiB OS reserve.
- Recommendation: keep 2048 MiB and read `persist_refused`, `persist_deferred_dropped` and
  `peak_persist_pending_bytes` in the six-agent gate. Raise to 4096 MiB only if `persist_deferred_dropped` is above 0.

## 6. Merge with `fix/prefix-durability`, and tests

- `origin/main` (`beed8edf`) did not yet contain `fix/prefix-durability`; the branch was merged directly after `main`.
- Textual conflicts: `CONFIGURATION.md` (regenerated) and the review note's tail (the two status sections combined
  into section 5 of [the review note](code-review-prefix-2026-12-13.md#5-fix-status-appended-2026-12-13)).
  `src/prefix.rs` merged without conflict.
- **Temp files and the pool.** `trim_disk_in` now removes `.tmp*` files. The guarantee that it never removes an
  in-flight write holds:
  - every persist creates its `NamedTempFile` after `lock_dir` and renames it before the lock drops (the temp file is
    dropped before the lock on the error path);
  - every `trim_disk_in` caller holds the lock: the persist job and `open_disk` at boot;
  - the lock is a `flock` on `.cache.lock`, so it also serialises a second engine on the same directory;
  - the live swap tier uses anonymous `O_TMPFILE` files in its own subdirectory (`/prefix/live`), and the trim skips
    directories. `WW_SWAP_DIR` must not be the tier directory itself.
- The task description mentions `open_disk(disk_optional)`; the durability branch at review time has `open_disk()`
  without a parameter.
- Engine cargo test (`--release --locked --features recipe-prefill,flashinfer-prefill`) on the fixes branch (2026-12-13): **808 + 6 + 14 passed**, 0 failed (802 on the feature branch, plus the durability branch's 3 and main's tests, plus the 2 new R1 tests). The R1 tests fail on the unfixed code by reading: without the retry the file never appears after `land`, and `forget_share_point` drops the refused entry.

## 7. GPU gates

Run on a scratch tier: P1 changes the namespace, so the first boot misses every stored snapshot.

| Gate | Fixture | Pass |
|---|---|---|
| Restore with pins | Six cached ~401k contexts ([context-restore note](context-restore-400k-2026-12-13.md)), `WW_PREFIX_QUEUE_PIN=1`, `WW_PREFIX_RESTORE_ASYNC=1` | Restore time flat against session Y (0.82 s for six); `prefix_restore_async.stale` and `panicked` 0; `sync_reads` not above the reference |
| Persist pool under a cold burst | Six-agent cold burst (`six400`-style, six cold ~401k prompts) | `persist_refused`, `persist_deferred_written`, `persist_deferred_dropped`, `peak_persist_pending_bytes` recorded; `prefix_tier` RAM counters; every agent's next turn restores its own last checkpoint (no cold prefill); `persist_deferred_dropped` = 0 at 2048 MiB, else repeat at 4096 |
| Forced refusals | Same burst with `WW_PREFIX_PERSIST_MIB=1` and `WW_PREFIX_PERSIST_QUEUE=1` through `/admin/flags` | Writes still complete through the retry; restores from disk after a RAM wipe (restart) return the same bytes |
| Identity | Pass 2 against pass 1 on every arm | Hash-identical greedy outputs |
| Touch | A hot shared prefix restored from RAM for over 60 s | `disk_touches` rises about once per minute per hot key |

## 8. GPU gates run (appended 2026-12-13, [session AD](../../benchmarks/reports/session-ad-20261213.md))

| Gate (§7) | Result |
|---|---|
| Restore with pins | pass: pass-2 last TTFT 0.85 s (session Y 0.82 s, session AC 0.77 / 0.83 s with the pin), `stale` 0, `panicked` 0, `sync_reads` 0 |
| Persist pool, cold burst | six new ~401k contexts: `persist_refused` 0, `deferred_written` 0, `deferred_dropped` 0, peak pending 1.46 GB; every agent's next turn restored (TTFT 1.88–1.95 s) |
| Forced refusals (`WW_PREFIX_PERSIST_MIB=1`, `_QUEUE=1` at runtime) | pass: 4 refused, 4 written through the retry, 0 dropped, nothing pending after 30 s; the restart-and-restore half not run |
| Identity | pass 2 = pass 1 per client; C6 = the r82 digests |
| Touch | not run |
