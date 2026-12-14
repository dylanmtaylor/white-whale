<!-- status: record
conclusion: Read-only code review of the prefix tier, restores, swap and disk I/O on main adeeecf6 (CPU only, no build). No restore hands back bytes under the wrong key: the header binds the key, the magic names the checksum, every payload is verified, files appear only by rename. One high finding is a namespace gap: the snapshot key does not cover the engine build or the prompt-path flags outside namespace_with, so an image roll or flag change without the manual wipe restores KV computed by other arithmetic. Five medium: the async reader pool leaks a staged slot when a key is re-read after its tickets dropped (reads degrade to the scheduler thread for good); the disk LRU ignores RAM hits; killed persists leave .tmp files that are never trimmed or counted; a RAM-only entry suppresses the durable store of the same key; persist threads are unbounded and hold image bytes outside the RAM budget. Seven low. No fixes made.
link: context-restore-400k-2026-12-13.md
-->
# Code review: prefix tier, restores, swap and disk I/O (2026-12-13)

A read-only review of the prefix tier for whoever fixes or extends it. Each finding has a failing scenario, the evidence
and a bounded fix. Nothing was changed in the code.

- Scope: `src/prefix.rs`, `src/prefix_evict.rs`, `src/prefix_store.rs`, `src/prefix_restore.rs`,
  `src/prefix_direct.rs`, `src/prefix_direct_io.rs`, `src/prefix_share.rs`, `src/swap.rs`, and the tier calls in
  `src/model.rs` and `src/api/scheduler.rs`.
- Base: `main` `adeeecf6`. CPU only: no `cargo build`. `python3 -m unittest discover -s tests -p 'test_prefix*.py'`:
  29 tests OK.
- Production settings read from `deploy/profiles/tp2-prefill.yml` and `compose.yml`:
  - RAM tier 6144 MiB, disk tier 65536 MiB;
  - `WW_PREFIX_EVICT=chain`, protect off;
  - `WW_PREFIX_RESTORE_ASYNC=1`, `WW_PREFIX_STORE_ASYNC=1`, `WW_PREFIX_SHARE=1`;
  - queue pin off, pending pin off (no arrival order);
  - swap tier in `/prefix/live`.
- Labels: **verified** = the failing path was traced in the code; **suspected** = the mechanism was traced, but its
  frequency or size in production was not measured.

## 1. Summary

| Id | Severity | Finding | File:line | Trigger | Label |
|---|---|---|---|---|---|
| P1 | High | The snapshot key does not cover the engine build or most prompt-path flags: stale KV restores after an image roll or flag change without the manual wipe | `src/prefix.rs:170-246`; `docs/operate.md:57` | New image or a changed `WW_H_BF16` / `WW_Q_BF16` / `WW_GPU_ROUTER` / ... with the old tier | verified (mechanism), process-dependent |
| P2 | Medium | Reader pool: a re-read of a key whose tickets dropped mid-read lets the old thread fill the new slot; the second landing overwrites the result and leaks `staged` for good | `src/prefix_restore.rs:300`, `:363-381` | Job cancelled during its read, same prompt re-queued before the old read ends | verified |
| P3 | Medium | Disk LRU is file mtime; RAM hits never touch it, so an entry served from RAM for a long time is the first one trimmed from disk | `src/prefix.rs:1476-1530`, `:1745-1765`, `:1968-1977` | Hot prefix (shared system prompt, re-sent context) restored from RAM while 64 GiB of newer files land | verified (mechanism), suspected (frequency) |
| P4 | Medium | Killed persists leave `.tmpXXXXXX` files in the tier; neither boot nor `trim_disk_in` removes or counts them, and the documented wipe deletes `*.kv` only | `src/prefix.rs:2237`, `:1480-1495`; `docs/operate.md:62` | SIGKILL, OOM kill, abort or a stop timeout during a write | verified |
| P5 | Medium | A durable store is skipped when its key is already in RAM as a RAM-only entry (share point, replay image); `forget_share_point` then drops the only copy | `src/prefix.rs:1968-1977`, `:1018-1021`, `:903-920`; `src/model.rs:3378-3384` | A non-following session's own checkpoint equals a leader's share point | verified (mechanism), suspected (frequency) |
| P6 | Medium | Persist threads are unbounded: one thread per disk store, all queued on one `flock`, each holding its image `Bytes` outside the RAM budget | `src/prefix.rs:2222-2255` | Stores arrive faster than the disk writes (burst of cold long prompts, slow or throttled disk) | suspected |
| P7 | Low | An unreadable file stalls the scheduler thread: up to three full reads, and the discard waits for the directory lock that a persist holds during a whole write | `src/prefix.rs:1694-1704`, `:1767-1818`, `:2232-2242` | Corrupt or truncated file (no `fsync` before rename, so likely after a power loss) | verified |
| P8 | Low | `remember(..., durable = true)` is passed when no disk copy exists; the kept-out rule then drops the only copy | `src/prefix.rs:2215-2258`, `:1137-1149` | No disk tier, image over the disk limit, persist failure (ENOSPC, read-only), file trimmed while being read | verified |
| P9 | Low | Pin caps are per kind (pending 3/4, queue 3/4, share 1/2) with no combined cap: the RAM tier can be fully pinned and RAM-only stores are then silently dropped | `src/prefix.rs:1379-1383`, `:944-948`, `:1920` | Pending pins and queue pins both on (opt-in) | verified |
| P10 | Low | A panic in an async reader thread never lands its slot: the job stays blocked in the waiting list and the slot is lost | `src/prefix_restore.rs:362-385`; `src/api/scheduler.rs:387-389` | Any panic in `read_target` (none found by reading) | suspected |
| P11 | Low | `chain_store` supersedes the shallower entries and moves protection before the deeper store exists; it also protects a sidecar key that never lands | `src/prefix.rs:1253-1298`, `:1985-1990`, `:2192-2195` | Async store fails, or a store is declined; no drafter (protect on) | verified |
| P12 | Low | `restore_at` reads a deeper disk file synchronously on the scheduler thread even when a staged async read of a shallower key is ready | `src/prefix.rs:1745-1818` | A deeper checkpoint of the same prompt was stored to disk between queue and admission | verified |
| P13 | Low | Every key lookup re-hashes the whole prompt (SHA-256 from the domain state): prefetch, restore, sidecar read, pin, store and `chain_store` each hash ~1.6 MB at 400k tokens on the scheduler thread | `src/prefix.rs:1057-1088` | Every long admission and store point | verified (code), cost estimated |
| P14 | Low | A swap spill writes and `fsync`s a multi-GB image on the scheduler thread | `src/swap.rs:216-222`; `src/model.rs:2781` | Live swap RAM (48 GiB) full | verified |

Checked and found sound (no finding):

- **Key binding.** The header holds the key (`header[8..40] == key`) and the magic names the checksum
  (`Checksum::of_magic`), so SHA-256, BLAKE3 and XXH3 files cannot be confused. The payload is verified on every path:
  buffered, pipelined and `O_DIRECT`.
- **Key domains.** Target, sidecar (`draft_key_of`), own-output (`own_key`), turn-step and derived keys hash disjoint
  domain prefixes. Grid and legacy files differ in identity and in file name.
- **Atomic visibility.** Files appear only by `NamedTempFile::persist` (rename), under the directory `flock`. A
  truncated or zero-filled file fails the size or checksum check and is discarded.
- **Trim versus open readers.** On Linux an unlinked file stays readable through an open descriptor. A reader that
  opens after the unlink falls back to a shallower candidate.
- **RAM accounting.** Every removal from `ram` adjusts `ram_bytes`. The debug `check_invariants` matches the code.
- **Disk budget.** Persists are serialised by the `flock`, and each trims to the limit before writing. Only the
  orphaned files of P4 escape the budget.
- **Swap images.** Anonymous `O_TMPFILE` files die with the process; size and checksum are checked on read; every
  error returns the reservation.

## 2. High and medium findings

### P1. The namespace misses the engine build and most prompt-path flags (High)

- **Failing scenario.**
  1. Production runs image A and stores 400k snapshots.
  2. Image B changes a prompt-path kernel, or an operator sets `WW_Q_BF16=1`.
  3. B boots on the same tier without the manual wipe.
  4. Every restore returns A's KV: the bytes are intact for their key, but they differ from what B's cold prefill
     computes.
  5. Greedy outputs then depend on cache state: restored ≠ cold. Benchmark identity gates on production can pass or
     fail for the wrong reason.
- **Evidence.**
  - `namespace_with` (`src/prefix.rs:170-246`) hashes `MAGIC`, four base switches, eleven named prefill switches,
    the chunk, the tokenizer, `config.json`, the index and the shard metadata. It hashes no build identity.
  - `docs/operate.md:57` states the gap: the key does not cover the engine binary or flags such as `WW_H_BF16`,
    `WW_Q_BF16`, `WW_PROMPT_INDEX_V2` and `WW_GPU_ROUTER`. The wipe is a manual rollout step.
  - The runtime-flags audit ([runtime-flags-2026-12-11.md](runtime-flags-2026-12-11.md)) lists 44 B4 prompt-path
    flags. The CHANGELOG records several image rolls per day this week.
  - `build.rs:36` already exports `WHITE_WHALE_GIT_REVISION`.
- **Suggested fix (bounded).**
  - Hash a `PROMPT_PATH_EPOCH` constant and the parsed values of every B4 flag into `namespace_with`.
  - Add a CPU test that hashes the prompt-path sources (`native/` prefill kernels, `src/attention*.rs`,
    `src/moe*` prompt files) and fails until the epoch is bumped or the hash is acknowledged.
  - Cheaper alternative: write the git revision into a `TIER` marker file. At boot, ignore or delete `.kv` files of
    another revision, unless `WW_PREFIX_KEEP_ACROSS_IMAGES=1` is set for a declared bit-identical roll.
- **Tests to add.** `namespace_covers_every_prompt_path_flag`: set each B4 flag in turn and assert the identity
  changes. The existing `checkpoint_and_tokenizer_bind_prefixes_to_their_target` covers only the checkpoint and the
  tokenizer.

### P2. The reader pool leaks a staged slot on a re-read after drop (Medium)

- **Failing scenario** (`WW_PREFIX_RESTORE_ASYNC=1`, production):
  1. Job J1 queues; `Pool::start(K)` creates slot S1 and thread T1 (`reading = 1`).
  2. The client disconnects. J1's ticket drops and `Ticket::drop` removes S1 (`src/prefix_restore.rs:300`). T1
     keeps running.
  3. The client retries the same prompt. `join(K)` finds no slot, so `start(K)` creates slot S2 and thread T2
     (`reading = 2`).
  4. T1 ends. It looks the slot up by key (`:367`), finds S2 and fills it: `staged = 1`, `result = R1`.
  5. J2 is now runnable, but admission is busy. T2 ends before J2's admission and fills S2 again: `staged = 2`,
     `staged_bytes = 2n`, and R1 is overwritten without its counters being adjusted (`:380-381`).
  6. J2's admission `take`s once (`staged = 1`). The ticket drop finds `result = None` and decrements nothing.
     `staged = 1` is leaked for good.
  7. After `WW_PREFIX_RESTORE_READERS` (6) such events, `has_room` is false for good. Every prefetch returns `Full`
     (`RestoreHold::Retry`), and every disk restore is read on the scheduler thread again: the 2.46 s path the flag
     removed ([context-restore note §9](context-restore-400k-2026-12-13.md#9-session-y-measured-2026-12-13)).
     `/metrics` `staging_bytes` also over-reports.
- **Evidence.** The reader closure keys its landing by `key` alone (`:367`), not by the slot it was started for. The
  dropped-slot case (`else if result.is_err()`) assumes no new slot for the key exists.
- **Suggested fix.**
  - Give each slot a generation number. The reader fills only the slot with its generation; otherwise it drops its
    bytes as for a removed slot.
  - Alternatively, keep a dropped slot with `refs = 0` while its thread runs, so that `start` re-attaches to it
    instead of starting a second read. This also saves a duplicate read of up to 0.7 GB.
- **Test to add** (`src/prefix_restore_tests.rs`, `gated` readers):
  1. Start K with gate A and drop the ticket.
  2. Start K with gate B.
  3. Release A, then B.
  4. `take`, drop the ticket, and assert `counts() == (0, 0, 0, 0)`.

  `the_pool_holds_at_most_its_limit_of_reads_and_staged_images` drops a ticket mid-read but never re-starts the
  same key.

### P3. The disk LRU ignores RAM hits (Medium)

- **Failing scenario.**
  1. An agent harness's shared 25k prefix is stored once (`g1-<key>.kv`, mtime t0).
  2. Every new conversation restores it from RAM. The RAM hit path (`src/prefix.rs:1745-1765`), the
     `needs_encode` "already in RAM" path (`:1968-1977`) and `save` on an existing file (`:2222`) never touch the
     file.
  3. Over hours, 64 GiB of newer snapshots are written. Six cold 400k prompts write about 18 GB (estimate: about
     3 GB of geometric checkpoints each).
  4. `trim_disk_in` deletes by oldest mtime (`:1505-1518`), so the hottest prefix's file goes first.
  5. Under `chain`, the shared prefix is superseded as soon as any conversation stores deeper, and so it is the first
     RAM victim. The next lookup then misses both tiers and prefills cold.
- **Evidence.** `set_modified(SystemTime::now())` exists only in the disk read paths (`:1612`, `:1666`).
- **Suggested fix.** Touch the file when a durable entry leaves RAM (in `remember`'s eviction loop) or on a RAM hit,
  at most once per entry per N seconds. One `utimensat` per event, off the hot path if needed.
- **Test to add.** A tier with a 1-entry RAM and a 2-file disk budget:
  1. Store A, then restore A from RAM five times.
  2. Store B and C.
  3. Assert that A's file survives the trim and that B's goes.

  `concurrent_writers_and_lru_keep_the_disk_budget` and `disk_lru_corruption_and_cross_branch_restore` run with
  `ram_limit: 0`, so RAM hits are never exercised.

### P4. Orphaned temp files are never trimmed or counted (Medium)

- **Failing scenario.**
  1. The engine is killed with SIGKILL, by the OOM killer, by an abort on a CUDA fault, or by a `docker stop`
     timeout during a persist.
  2. `NamedTempFile` never runs its drop, so `.tmpXXXXXX` (up to ~0.8 GB at 400k tokens) stays in the tier
     directory.
  3. `trim_disk_in` skips every name that is not `<64 hex>.kv` (`src/prefix.rs:1480-1495`). The boot path
     (`PrefixCache::new` → `trim_disk(0)`) does the same.
  4. `DISK_BYTES` does not count the file, and the documented wipe (`find ... -name '*.kv' -delete`,
     `docs/operate.md:62`) leaves it.
  5. Each crash adds at most one file (the write happens under the lock), but the files accumulate without bound.
- **Context.** A graceful stop joins the persists (`Drop for PrefixCache`, `src/prefix.rs:655-661`). Only abnormal
  ends leak. This host has seen oomd kills and GPU-fault crashes.
- **Suggested fix.**
  - At boot, under the directory lock, delete `.tmp*` files in the tier directory: no other writer can hold one,
    since writers take the lock first.
  - Alternatively, create temps with a recognisable prefix (`Builder::new().prefix(".ww-persist-")`) and delete
    those.
  - Extend the operate.md wipe to `.tmp*`.
- **Test to add.** Create `.tmpabc123` in a tier directory, open a `PrefixCache` on it, and assert that the file is
  gone and that `boot_line` counts only `.kv` files.

### P5. A RAM-only entry suppresses the durable store of the same key (Medium)

- **Failing scenario** (`WW_PREFIX_SHARE=1`):
  1. Leader L inserts a share point at chunk multiple e (not one of its own points). `needs_encode(ram_only = true)`
     stores key K in RAM only.
  2. Session G has the same prefix and does not follow (it arrived after the window, or fell back). e is one of G's
     own checkpoints, for example its `last_compute`.
  3. At G's store point, `needs_encode(ram_only = false)` finds K in RAM and returns `None` (`src/prefix.rs:1968-1977`).
     No disk file is written. `write_draft_keyed` skips the sidecar in the same way (`:1018-1021`).
  4. L stores higher. `prefix_share::superseded` names e, and `forget_share_point(K)` drops K from RAM
     (`src/model.rs:3378-3384`, `src/prefix.rs:903-920`). Its doc comment assumes "share points are RAM-only, so
     nothing is on disk", but K is also G's checkpoint.
  5. G's next turn restores its previous `last_compute`, finds K nowhere and prefills from a shallower point.
- **Same path for replay images.** An idle replay image (RAM-only, exact domain) at a key that a later foreground
  prompt would store durably goes the same way.
- **Suggested fix.** In `needs_encode`, a durable store whose key is in RAM as a RAM-only entry should still persist
  it. Track `durable` per RAM entry, a `HashSet<Key>` of disk-backed keys. `forget_share_point` should skip keys that
  another session stored as its own checkpoint, or simply skip durable entries.
- **Test to add.**
  1. `insert_for_tests` a RAM-only entry at K.
  2. Store K durably and assert that the file exists.
  3. `forget_share_point(K)` and assert that a restore at K still succeeds from disk.

### P6. Persist threads are unbounded (Medium, suspected)

- **Mechanism** (`src/prefix.rs:2222-2255`).
  - Each disk store spawns a thread holding a `Bytes` clone of the image.
  - The threads serialise on the directory `flock` (trim scan, then a full write).
  - `self.persists` only prunes finished handles; nothing bounds the queue.
  - When the RAM tier evicts or keeps out the entry, its bytes stay alive in the waiting thread, outside the 6 GiB
    budget and outside `/metrics` `ram_bytes`.
- **Scenario** (estimate, not measured).
  1. Six cold 400k prompts finish together, each storing `last_compute` and `last_prefix` of ~0.72 GB.
  2. That makes 12 images, ~8.6 GB, queued behind one writer.
  3. If the disk throttles (dirty-page limits, a degraded drive, the swap tier spilling to the same file system),
     host RSS grows by the queue. The sibling 32 GiB OS reserve rule then applies.
- **Suggested fix.**
  - Use one persist worker with a bounded channel and a byte cap: for example 2 images or the RAM-tier size. When
    the cap is reached, skip the disk store with a counter, or block the store.
  - Count the queued bytes in `/metrics` `prefix_tier`.
- **Test to add.** With a `gated` persist hook, queue N stores and assert that the queued bytes never exceed the cap
  and that the skip counter rises.

## 3. Low findings (short)

- **P7. Stalls on an unreadable file.**
  - With async on, a failed reader is followed by a synchronous re-read on the scheduler thread (`:1788-1818`).
  - `discard` then takes the directory `flock` (`:1696`), which a persist holds through its trim scan and a full
    write of up to ~0.8 GB (`:2232-2242`). It then reads the file a third time, buffered.
  - Persists never `fsync` before the rename, so after a power loss many files can be zero-filled and each costs this
    stall once.
  - Fix: reuse the first verification error instead of re-reading. Unlink with a by-name check (rename-to-trash)
    that needs no full re-read. Optionally `sync_data` before `persist`.
- **P8. `durable = true` without a disk copy.**
  - `save` passes `true` even when `self.dir` is `None`, the image exceeds the disk limit, or the persist later fails
    (`:2215-2258`).
  - The kept-out rule (`:1137-1149`: superseded under `chain`, a shallower newcomer under `burst`) then drops the only
    copy.
  - Fix: pass `durable = self.file(&key).is_some() && fits`. A failed persist cannot be undone, so P6's worker could
    report the failure and re-insert the entry.
- **P9. No combined pin cap.**
  - Pending pins (3/4, `pin_cap`), queue pins (3/4, `:1920`) and share pins (1/2, `:944`) are capped separately.
  - Together they can pin the whole tier; `remember` then returns without inserting (`:1133-1136`). That drops
    RAM-only share points and replay images.
  - Both pin kinds are opt-in today. Fix: one cap over the union of pinned keys.
- **P10. Reader panic hangs the job.**
  - The reader closure in `Pool::start` (`src/prefix_restore.rs:362-385`) has no `catch_unwind`. A panic leaves
    `landed = false`, so `RestoreHold::blocks` (`src/api/scheduler.rs:387`) holds the job until the client times out,
    and `reading` stays at +1.
  - The 2026-12-13 restore-direct review fixed the same pattern inside the `O_DIRECT` workers only. No panic source
    was found in `read_target`.
  - Fix: wrap `read()` in `catch_unwind` and land an error.
- **P11. `chain_store` acts before the store exists.**
  - `needs_encode` calls `chain_store` (`:1985-1990`) before the image is encoded or landed. If the async image then
    fails (`land`, `:2192-2196`), the shallower entries are already superseded and unprotected, although nothing
    deeper exists.
  - Protection on: the sidecar key is pushed even without a drafter (`:1286-1292`). Every protected prompt then takes
    2 of the 64 slots.
  - Fix: apply supersession in `save` when the entry lands. Protect the sidecar key in `write_draft_keyed`.
- **P12. Synchronous deeper read beside a ready staged read.**
  - `restore_at` walks the keys deepest first and reads any present file on the scheduler thread (`:1788-1818`)
    before it reaches the shallower key whose verified bytes are staged.
  - Deeper is usually worth it, but the async design's "no read on the scheduler thread" no longer holds. `/metrics`
    `sync_reads` counts it.
  - Fix: at admission, if a deeper file appeared after the prefetch, prefer the staged key when the row gain is below
    a threshold, or start a reader and hold the job.
- **P13. Repeated full-prompt hashing.**
  - `keys_at` (`:1057-1088`) hashes every token from the domain state on each call.
  - At 400k tokens that is ~1.6 MB of SHA-256: about 1 ms with SHA-NI (estimate, not measured), repeated by
    `prefetch_with`, `restore_at`, `read_draft`, `pin_pending`, `needs_encode` and `chain_store`.
  - Fix: cache the per-64-token chain states of a session's prompt (one pass at admission) and key from them.
- **P14. Swap spill on the scheduler thread.**
  - `SwapStore::write` (`src/swap.rs:216-222`) writes and `sync_data`s a disk image on the caller, the inference
    thread (`src/model.rs:2781`).
  - It runs only when the 48 GiB live RAM is full, but then stalls every session for the write.
  - Fix: spill on a worker and keep the session's device KV until the write lands.

## 4. Coverage of the existing tests

| Area | Covered by | Missing |
|---|---|---|
| Checksums, header tag, flipped byte, `O_DIRECT` equality, piece failure | `every_checksum_verifies_plain_and_pipelined_and_refuses_a_flipped_byte`, `a_direct_read_*` | — |
| Reader pool bounds, failed reads, queue pins and their cap | `src/prefix_restore_tests.rs` | P2 re-read after drop, P10 reader panic |
| Disk LRU and budget, concurrent writers | `concurrent_writers_and_lru_keep_the_disk_budget`, `disk_lru_corruption_and_cross_branch_restore` | P3 RAM hits (both tests use `ram_limit: 0`), P4 temp files |
| Pins, share pins, chain, protect, replay images | `share_pins_*`, `pins_*`, `chain_*`, `protect_last_*`, `test_prefix_tier_replay.py` | P5 RAM-only versus durable key, P9 combined pins, P11 failed store |
| Namespace | `checkpoint_and_tokenizer_bind_prefixes_to_their_target`, `prefix_grid_has_its_own_namespace`, turn and own-output namespace tests | P1 B4 flags and engine build |
| Swap | the four `swap.rs` tests | P14 (thread placement, not a unit property) |

## 5. Fix status (appended 2026-12-13)

| Id | Status | Branch | Change |
|---|---|---|---|
| P1 | fixed 2026-12-13 | `fix/prefix-durability` | Prompt-path epoch and prompt-numerics flags in the key ([5.1](#51-p1-the-epoch-and-the-flags-in-the-key)) |
| P4 | fixed 2026-12-13 | `fix/prefix-durability` | Orphaned temp files removed at boot and at every trim, counted ([5.2](#52-p4-orphaned-temp-files)) |
| P2 | fixed 2026-12-13 | `fix/prefix-async-eviction` | Generation-checked reader slots ([5.3](#53-p2-p3-p5-p6-and-p10)) |
| P3 | fixed 2026-12-13 | `fix/prefix-async-eviction` | RAM hits touch the disk file's mtime ([5.3](#53-p2-p3-p5-p6-and-p10)) |
| P5 | fixed 2026-12-13 | `fix/prefix-async-eviction` | RAM-only entries tracked; durable upgrade ([5.3](#53-p2-p3-p5-p6-and-p10)) |
| P6 | fixed 2026-12-13 | `fix/prefix-async-eviction` | Bounded persist pool ([5.3](#53-p2-p3-p5-p6-and-p10)) |
| P10 | fixed 2026-12-13 | `fix/prefix-async-eviction` | Reader panics land as failed reads ([5.3](#53-p2-p3-p5-p6-and-p10)) |

P7–P9 and P11–P14 are open.

### 5.1 P1: the epoch and the flags in the key

- **What the key covers now** (`namespace_with`, `src/prefix.rs`):
  - `PROMPT_PATH_EPOCH` (set to **1**), a constant bumped by hand in every change that alters prompt-chunk
    arithmetic; the rule and the checklist are in [CONTRIBUTING.md](../../CONTRIBUTING.md#prefix-tier-epoch);
  - the raw boot value of every flag in `PROMPT_NUMERICS_FLAGS` (unset and empty hash alike);
  - everything it covered before (the switches hashed by name, chunk, grid, tokenizer, config, index, shards).
- **Not hashed:** the git revision. A docs-only or decode-only image roll keeps the tier warm; a prompt-path change
  must bump the epoch.
- **Behaviour:** a snapshot of another epoch or other flag values is a miss; nothing is deleted, and the old files
  age out of the LRU. The manual wipe ([operate.md](../operate.md#prefix-tier-and-live-swap)) is needed only to free
  space, or after a rollback to an image built before this change.
- **One-time cost:** the first boot of an image with this change misses every stored snapshot (the namespace gained
  the new fields), so each conversation prefills cold once.
- **Tests:** `prompt_path_epoch_and_flags_partition_the_tier` (two tiers on one directory: another epoch, another
  `WW_Q_BF16` or `WW_GPU_ROUTER` value miss, the same values hit, both files stay; every listed flag at `1` and at
  `0` gives its own namespace) and `prompt_numerics_flags_are_registered_and_the_runtime_ones_listed`.

The flags folded into the key (87), from the runtime-flags audit's B4 list
([runtime-flags-2026-12-11.md](runtime-flags-2026-12-11.md)) and the attention, dense and expert flags that select a
prompt-path kernel, precision, row split or placement. The list is inclusive: a dispatch-only flag in it costs one
cold tier when it changes.

- **Attention and index:** `WW_BATCH_TOPK`, `WW_CP_INDEX`, `WW_CP_INDEX_BACKOFF`, `WW_CP_INDEX_BLOCK`, `WW_CP_INDEX_MIN_ROWS`, `WW_FAST_ATTN`, `WW_FAST_ATTN_V2`, `WW_FAST_ATTN_V3`, `WW_FAST_ATTN_V3_MIN_ROWS`, `WW_FLASHINFER_PREFILL`, `WW_FLASH_ROT`, `WW_GPU_COMPRESS`, `WW_GPU_INDEX`, `WW_GROUP_ATTN`, `WW_GROUP_ROT`, `WW_GROUP_WIN`, `WW_HEAD_PARALLEL_MIXED`, `WW_HEAD_PARALLEL_PREFILL`, `WW_INDEX_SCORE_EPILOGUE`, `WW_INDEX_SELECT_BATCH`, `WW_INDEX_SELECT_RADIX`, `WW_O_BF16`, `WW_PACKED_INDEX`, `WW_PREFILL_BATCHED_MQA`, `WW_PREFILL_GPU_POOL_PAIRS`, `WW_PREFILL_INDEX_FP8`, `WW_PREFILL_INDEX_MMA`, `WW_PREFILL_SAMPLED_TOPK`, `WW_PROMPT_INDEX_V2`, `WW_PROMPT_INDEX_V2_MIB`, `WW_QKV_PREP_FUSE`, `WW_Q_BF16`, `WW_TP2_INDEX`.
- **Dense, residual and precision:** `WW_DENSE_GROUPED`, `WW_DOT_TILE`, `WW_EXPAND_PREPARE_V2`, `WW_FAST_RMS`, `WW_FUSED_GEMV`, `WW_FUSE_RESIDUAL`, `WW_HEAD_ROW_TILES`, `WW_HEAD_TOKEN_TILES`, `WW_H_BF16`, `WW_MOVE_BF16`, `WW_PACKED_DENSE`, `WW_PREFILL_BLAS`, `WW_PREFILL_LT`, `WW_PREFILL_MX_TILES`, `WW_REUSE_QUANT`, `WW_STABLE_DOT_WS`, `WW_STABLE_DOT_WS_R`, `WW_STABLE_DOT_WS_TB`, `WW_TP_DENSE`, `WW_TP_DENSE_BF16_WIRE`, `WW_Y_BF16`.
- **Experts and routing:** `WW_COLD_CTAS`, `WW_COLD_PLAN`, `WW_COLD_PROMPT`, `WW_COLD_RESIDENT_FIRST`, `WW_CPU_EXPERTS`, `WW_CPU_EXPERTS_PREC`, `WW_EXPERT_EPILOGUE_FUSE`, `WW_EXPERT_FLAT`, `WW_FULL_TAIL_ROWS`, `WW_FUSED_FINISH`, `WW_GPU_PROMPT_DESC`, `WW_GPU_ROUTER`, `WW_GPU_ROUTER_FULL`, `WW_MOE_FUSED`, `WW_PARALLEL_PREFILL_ROUTER`, `WW_PEER_REDUCE`, `WW_PREFILL_ROUTER_BOUNDS`, `WW_PROMPT_GROUPS`, `WW_PROMPT_PEER_WORK`, `WW_RECIPE_PREFILL`, `WW_ROUTE_TOPK_V2`, `WW_TP2_GROUP_ROWS`, `WW_TP2_HITS_FIRST`, `WW_TP2_MIN_ROWS`, `WW_TP2_PACKED_INPUT`, `WW_TP2_PREFILL`, `WW_WHOLE_GROUPS`.
- **Chunk schedule:** `WW_OVERLAP_PREFILL_ENGRAM`, `WW_PIPELINE_PREFILL`, `WW_PREFILL_BOUNDED_REPLAY`, `WW_PREFILL_DECODER_PRUNE`, `WW_PROMPT_LANES`, `WW_PROMPT_ORDER`.

Left out, with the reason:

| Flags | Why not in the key |
|---|---|
| `WW_COLD_RING`, `WW_EARLY_STAGE`, `WW_EXPERT_PREAD`, `WW_FULL_PREAD`, `WW_RECIPE_ASYNC_META`, `WW_STAGE_FULL`, `WW_TP2_PARALLEL_STAGE`, `WW_TP2_SHARD_FROM_FULL`, `WW_TP2_STAGE_WEIGHTS`, `WW_WIDE_STAGE`, `WW_PREFILL_COPY_HIDE` | I/O, staging and copy placement: the same bytes reach the same kernels |
| `WW_TP2_PREFILL_EXPERT_GIB`, `WW_TP2_PRELOAD_LAYERS`, `WW_PREFILL_SHARD_SHARE`, `WW_PREFILL_SHARD_MIN_REMAINING` | Memory budgets and eviction choices |
| `WW_PROMPT_THREADS` | Host threads only |
| `WW_MMA_HEAD`, `WW_SPLIT_ARGMAX`, `WW_PDL`, `WW_DECODE_*`, `WW_HOP_FUSION*`, `WW_SPEC_*` | Logits, sampling or decode only: no prompt-chunk KV |
| `WW_PREFIX_*` other than `WW_PREFIX_GRID`, `WW_TOKENIZER` | Tier behaviour; the exact tokenizer gives the same ids (the tokenizer file is hashed) |

Runtime-switchable flags that change prompt numerics (`RUNTIME_PROMPT_NUMERICS`, a design smell: the key holds
only their boot value, so a runtime flip stores snapshots under the boot value's key):
`WW_COLD_RESIDENT_FIRST`, `WW_DENSE_GROUPED`, `WW_EXPAND_PREPARE_V2`, `WW_EXPERT_EPILOGUE_FUSE`, `WW_EXPERT_FLAT`,
`WW_FAST_ATTN_V2`, `WW_FAST_ATTN_V3`, `WW_FAST_ATTN_V3_MIN_ROWS`, `WW_HEAD_PARALLEL_MIXED`, `WW_HEAD_PARALLEL_PREFILL`,
`WW_HEAD_ROW_TILES`, `WW_HEAD_TOKEN_TILES`, `WW_INDEX_SCORE_EPILOGUE`, `WW_INDEX_SELECT_BATCH`, `WW_INDEX_SELECT_RADIX`,
`WW_PROMPT_ORDER`, `WW_QKV_PREP_FUSE`, `WW_ROUTE_TOPK_V2`, `WW_STABLE_DOT_WS`, `WW_STABLE_DOT_WS_R`,
`WW_STABLE_DOT_WS_TB` (21). Options, not done here: key the runtime value too, or refuse these flips while the
disk tier is on. Until then, flip them only on a scratch tier (the harness's private tiers already are).

### 5.2 P4: orphaned temp files

- `trim_disk_in` runs only under the directory lock, and every writer creates its temp file under that lock, so a
  `.tmp*` file it finds belongs to a persist a killed process left. It removes it; a file it can not remove counts
  against the disk limit.
- At boot (`open_disk`) the removal is logged once (`prefix tier: removed N temp files left by interrupted disk
  stores`). Every removal is counted in `/metrics` `prefix_tier.tmp_files_removed` ([API.md](../../API.md)).
- The documented wipe now also deletes `.tmp*` ([operate.md](../operate.md#prefix-tier-and-live-swap)).
- **Test:** `opening_the_tier_removes_temp_files_of_interrupted_stores` (two planted temp files removed and counted,
  the snapshot, a `.tmp` directory and other files stay, the boot line counts only `.kv`, a later temp file goes at
  the next trim).

### 5.3 P2, P3, P5, P6 and P10

Fixed on branch `fix/prefix-async-eviction` (CPU tests only; no GPU run). Each fix has a test that fails without it.
Independent review and merge with P1/P4: [prefix-async-2026-12-13-review.md](prefix-async-2026-12-13-review.md).

| Id | Fix | Test |
|---|---|---|
| P2 | Each reader slot carries the generation of the read that created it. A reader lands only in its own slot; otherwise it drops its bytes (`/metrics` `prefix_restore_async.stale`). Its thread count is released on every path | `a_re_read_after_a_cancelled_read_lands_its_own_bytes_and_leaks_no_slot` (`src/prefix_restore_tests.rs`): seven cancel-and-requeue rounds at the default 6 readers, counters back to zero, reads still on a reader thread |
| P10 | A panic inside a read is caught and lands as a failed read: the job is admitted and reads synchronously, the slot is released (`prefix_restore_async.panicked`) | `a_panicking_read_lands_as_a_failure_and_releases_its_slot`, `a_panicking_reader_falls_back_to_the_synchronous_restore` |
| P3 | A RAM hit (target restore, DSpark sidecar, own-output parent) and a durable store of a snapshot already on disk touch the file's mtime, at most once per `WW_PREFIX_DISK_TOUCH_S` (default 60 s, 0 = off) per key (`prefix_disk_io.disk_touches`) | `a_ram_hot_snapshot_survives_the_disk_trim` (`src/prefix.rs`, RAM tier on; with the touch off the hot file goes first) |
| P5 | The tier tracks its RAM-only entries. A durable store of a key held RAM-only writes the RAM bytes to disk (`prefix_disk_io.durable_upgrades`), the sidecar likewise; `forget_share_point` drops only RAM-only entries | `a_durable_store_of_a_ram_only_key_is_written_and_survives_forget` |
| P6 | One persist pool (`src/prefix_persist.rs`): `WW_PREFIX_PERSIST_THREADS` workers (default 2), at most `WW_PREFIX_PERSIST_QUEUE` writes pending (default 8) and `WW_PREFIX_PERSIST_MIB` of image bytes (default 2048; one larger image alone is accepted). A store that does not fit stays RAM-only and is counted (`prefix_disk_io.persist_refused`). The directory lock is unchanged | `the_persist_queue_and_budget_are_bounded_and_released`, `a_large_image_alone_is_accepted_and_a_panic_releases_its_slot` (`src/prefix_persist_tests.rs`), `a_full_persist_pool_keeps_the_store_in_ram_only` |

- P6 behaviour change: at ~401k tokens an image is ~0.72 GB, so the default budget holds two pending writes. A burst
  beyond that keeps the extra checkpoints in RAM only; a later durable store of the same key writes it (P5 path).
  Whether production should raise the budget is not measured.
- All four new variables are runtime flags (`/admin/flags`).
