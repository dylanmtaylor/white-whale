<!-- status: record
conclusion: Second read-only review of the prefix tier on main ff5bfeef (CPU only; cargo test of the prefix, swap, registry and runtime-flag tests 195 passed). Every first-pass fix (P1-P6, P10) and fix-review fix (R1-R3) does what its status claims, and the merges (save(), open_disk(disk_optional), the flag registry) are clean. Five new medium findings, no high: the key misses two gating flags (WW_TP2_PEER_BOUNDARY gates WW_MOVE_BF16, WW_MOE_OVERLAP_ROUTER gates WW_GPU_ROUTER); deferred and in-flight persists stay RAM-only while the server idles and are lost on the coming fault exit; queue pins (now production) plus share pins can pin the whole RAM tier, so refused persists are dropped at once; persist write failures are silent and final; an in-flight RAM-only store swallows a durable store of the same key. No fixes made.
link: code-review-prefix-2026-12-13.md
-->
# Code review, pass 2: prefix tier after the 2026-12-13 fixes

A second read-only review of the prefix tier for whoever fixes or extends it next. It checks the first-pass fixes
on the merged `main`, then looks for faults between the new mechanisms. Nothing in the code was changed.

- First pass and its fix status: [code-review-prefix-2026-12-13.md](code-review-prefix-2026-12-13.md) (P1–P14).
- Fix review: [prefix-async-2026-12-13-review.md](prefix-async-2026-12-13-review.md) (R1–R6).
- Base: `main` `ff5bfeef`. Scope: `src/prefix*.rs`, `src/swap.rs`, their tests, and the tier calls in
  `src/model.rs` and `src/api/scheduler.rs`. The fault-exit path read from `origin/fix/api-liveness` `b1494aaf`.
- Tests run (2026-12-13, CPU): `cargo test --release --locked --features recipe-prefill,flashinfer-prefill --
  prefix swap env_registry runtime_flags` through `tools/ww_build.sh`: 195 passed, 0 failed, 4 ignored.
  `gen_configuration.py --check` and `gen_notes_index.py --check` pass.
- Production settings read from `deploy/profiles/tp2-prefill.yml` and `compose.yml`: RAM tier 6144 MiB, disk tier
  65536 MiB, `WW_PREFIX_EVICT=chain` (protect off), `WW_PREFIX_RESTORE_ASYNC=1`, `WW_PREFIX_STORE_ASYNC=1`,
  `WW_PREFIX_SHARE=1`, **`WW_PREFIX_QUEUE_PIN=1`** (off at the first pass), live swap in `/prefix/live`.
- Labels: **verified** = the failing path was traced in the code; **suspected** = the mechanism was traced, its
  frequency was not measured.

## 1. First-pass fixes: verification

| Id | Claimed | Verified | Note |
|---|---|---|---|
| P1 | Epoch and 87 prompt-numerics flags in the key | Yes, with a gap | `hash_prompt_path` (`src/prefix.rs:229-246`) hashes the epoch and each raw value, called from `namespace_with` (`:296`). 87 names, sorted, registered (test passes). Gap: two gating flags are not keyed ([N1](#n1-the-key-misses-two-gating-flags)) |
| P2 | Generation-checked reader slots | Yes | `State::land` fills only `slot_mut(key, gen)` (`src/prefix_restore.rs:288-312`); `Ticket::drop` releases only its own generation (`:352-373`); `join` refuses a taken slot (`:391`) |
| P3 | RAM hits touch the disk file | Yes | `touch_disk` (`src/prefix.rs:2590-2611`) is called on the target RAM hit (`:1975`), sidecar RAM hit (`:1158`), `fetch` (`:2347`), `save` of an existing file (`:2463`) and a durable re-store (`:2198`). R4 (RAM-only over an existing file) stays open |
| P4 | Orphaned temp files removed at boot and every trim | Yes | `trim_disk_in` removes `.tmp*` regular files (`:1678-1690`); every caller holds `lock_dir`; `open_disk` keeps the lock guard alive for the boot trim (`:921-937`) |
| P5 | RAM-only entries tracked; durable upgrade | Yes, for keys in RAM | `needs_encode` upgrades a RAM-only key in RAM (`:2187-2196`); `write_draft_keyed` the sidecar (`:1208-1211`). A key still in flight is not covered ([N5](#n5-an-in-flight-ram-only-store-swallows-a-durable-store)) |
| P6 | Bounded persist pool | Yes | `Persister::submit` refuses on queue or bytes (`src/prefix_persist.rs:200-204`); `run` releases on every end with `catch_unwind` (`:293-306`) |
| P10 | Reader panics land as failed reads | Yes | `catch_unwind` around the read (`src/prefix_restore.rs:430-444`); a spawn failure lands at once (`:450-454`) |
| R1 | Refused persists retried from RAM, flushed at exit, kept from forgets | Yes, while the entry stays in RAM and the server steps | `retry_deferred` (`src/prefix.rs:2543-2572`) runs only in `land`; `Drop` flushes (`:797-806`); forgets skip deferred keys (`:1095`). Gaps: [N2](#n2-deferred-and-in-flight-stores-are-not-written-while-idle-or-on-a-fault-exit), [N3](#n3-queue-pins-and-share-pins-can-pin-the-whole-ram-tier) |
| R2 | Checksum before the directory lock | Yes | `digest` before `lock_dir`, `exists` checked before and after (`:2487-2495`) |
| R3 | `durable_upgrades` counts real writes | Yes | Counted only inside the `!p.exists()` branch (`:2527-2530`) |
| Merge: `save()` | P5 and P6 edits combined | Yes | One `save` (`:2438-2469`): RAM-only store, refused persist, existing file, durable store. P8 (durable without a disk copy) still open |
| Merge: `open_disk(disk_optional)` | M9 boot check and P4 boot scan combined | Yes | `check_disk_dir` then `open_disk(disk_optional)` (`:839`, `:905`); an unusable tier fails the boot unless optional. Two doc comments stacked on `open_disk` (low, [section 4](#4-noted-out-of-scope)) |
| Merge: flag registry | Persist and touch flags runtime-switchable; prompt flags registered | Yes | `runtime_flags.rs:723-726`, `:1224-1229`; `prompt_numerics_flags_are_registered_and_the_runtime_ones_listed` passes; CONFIGURATION.md matches its generator |

Every named fix test exists and passed in the run above (P2 `a_re_read_after_a_cancelled_read_...`, P10 both, P3
`a_ram_hot_snapshot_survives_the_disk_trim`, P5, the three P6 tests, both R1 tests, P1 both, P4, M9).

## 2. New findings

| Id | Severity | Finding | File:line | Trigger | Label |
|---|---|---|---|---|---|
| N1 | Medium | The key hashes `WW_MOVE_BF16` and `WW_GPU_ROUTER` but not the flags that switch them off: two boots with different prompt arithmetic share one key | `src/prefix.rs:191-210`; `src/runtime.rs:2771-2777`; `src/moe.rs:9282-9288` | `WW_TP2_PEER_BOUNDARY=0` or `WW_MOE_OVERLAP_ROUTER=0` on the production tier | verified |
| N2 | Medium | Deferred persists and landed-but-unpublished stores are written only inside a scheduler step or at a graceful exit: an idle server keeps them RAM-only, and the coming fault exit loses them | `src/prefix.rs:2423-2425`; `src/model.rs:3651-3658`; `src/api/scheduler.rs:911-920`; liveness branch `src/api.rs:1641-1643` | Burst ends, server idles; then a GPU fault exit, OOM kill or stop timeout | verified (mechanism) |
| N3 | Medium | Queue pins (3/4) and share pins (1/2) are capped apart and can pin the whole RAM tier; a refused persist then never enters RAM and is dropped at once | `src/prefix.rs:2132`, `:1131`, `:1323-1326`, `:2454-2460`, `:2547-2552` | More queued jobs than slots while a leader holds share points; a burst of refused persists | suspected |
| N4 | Medium | A failed disk write (ENOSPC, EROFS, EIO, a trim error) is only logged: no counter, no retry, and the key is already marked durable | `src/prefix.rs:2496`, `:2506-2508`, `:2466-2467`, `:1726`; `src/prefix_persist.rs:362-385` | `/home` full (the live swap tier shares it), read-only remount, an unremovable oldest file | verified |
| N5 | Medium | `needs_encode` skips any key already in flight, so a durable store is dropped when a RAM-only store of the same key is still in flight; `forget_share_point` then removes the only copy | `src/prefix.rs:2202-2204`; `src/model.rs:3446`, `:3622-3641` | A non-following session stores its checkpoint at a leader's share point within a step or two of it | verified (mechanism), suspected (frequency) |

No new finding is high: every one loses a checkpoint (a cold prefill later) except N1, which needs a non-default flag
override on a shared tier. No new O(n)-per-request cost was found: `retry_deferred` stops at the first entry that
does not fit, `touch_disk` is one `open` + `futimens` per key per minute, and `chain_store`'s `live_keys` is bounded by
the RAM tier. P13 (repeated key hashing) is unchanged.

## 3. Medium findings

### N1. The key misses two gating flags

- **Failing scenario.**
  1. Production (profile: `WW_TP2_PEER_BOUNDARY=1`, `WW_MOVE_BF16=1`) stores snapshots. The residual streams cross
     the layer-20 hand-off rounded to BF16.
  2. An operator or a debugging session sets `WW_TP2_PEER_BOUNDARY=0` in `models/.env` (compose.yml's own default
     is 0) and boots on the same `WW_HOST_PREFIX_DIR`.
  3. `move_activation_bf16` now takes the plain FP32 move (`src/runtime.rs:2774-2778`), but the key still says
     `WW_MOVE_BF16=1` and does not name the boundary flag: every restore returns KV of the BF16-rounded arithmetic.
  4. The same holds for `WW_MOE_OVERLAP_ROUTER=0`: `use_gpu_router` requires `cache.overlap_router`
     (`src/moe.rs:9282-9288`), so `WW_GPU_ROUTER=1` then routes on the CPU, whose weights differ in the last bits
     (CONFIGURATION.md, `WW_GPU_ROUTER`), under the GPU router's key.
- **Evidence.** Neither `WW_TP2_PEER_BOUNDARY` nor `WW_MOE_OVERLAP_ROUTER` is in `PROMPT_NUMERICS_FLAGS`
  (`src/prefix.rs:191-210`); the P1 list was built from flags that select arithmetic, not from flags that disable
  them. Not checked further: `WW_EXPERT_PARALLEL` (splits a backbone layer's experts across GPUs outside TP2
  prompt layers; the sum order may change).
- **Suggested fix.** Add both flags to `PROMPT_NUMERICS_FLAGS` (one cold tier on the next boot, as P1 had). Then
  audit every precondition of a listed flag: grep each listed flag's read site for the other conditions it is ANDed
  with, and key those.
- **Test to add.** A table test beside `prompt_path_epoch_and_flags_partition_the_tier`: for each (gate, gated)
  pair, `prompt_path_identity` with the gated flag at 1 and the gate at 0 versus 1 must differ. Keep the pairs in a
  const next to the list so the next gate is added in one place.

### N2. Deferred and in-flight stores are not written while idle or on a fault exit

- **Failing scenario.**
  1. Six agents finish a cold burst together; the pool (2048 MiB) accepts two ~0.72 GB images and defers the rest
     (R1). The answers are short tool calls, so every session ends within a few steps.
  2. The scheduler has no active or waiting job and blocks in `jobs.recv()` with no timeout
     (`src/api/scheduler.rs:911-920`). `retry_deferred` runs only at the end of `land` (`src/prefix.rs:2423-2425`),
     and `land` runs only inside steps and lookups (`Model::finish_store_copies`, `src/model.rs:3651-3658`).
  3. The deferred checkpoints stay RAM-only until the next request, with the disk idle. Async stores whose image
     became ready after the last step sit in `inflight`, not even in the RAM tier.
  4. Any non-graceful end in that window loses them: the liveness branch's fault exit returns from `serve` without
     joining the inference thread (`origin/fix/api-liveness` `src/api.rs:1641-1643`), so `Drop for PrefixCache`
     (flush and `finish`) never runs; an OOM kill or the 4-minute stop timeout behaves the same.
  5. After the restart each agent's next turn restores a shallower checkpoint or prefills cold (~40 s at 400k
     tokens, estimate from the restore note's cold TTFT).
- **Why the fault exit can flush.** The persist workers and the deferred bytes need no GPU; only the inference
  thread may be stuck. Before P6 every store had its own thread writing at once, so only in-flight writes were
  exposed.
- **Suggested fix.**
  - Idle: when `prefix.has_deferred()` or `inflight` is non-empty, give the idle wait a timeout (as
    `idle_tool_delay` does) and call `land(false)` on wake.
  - Fault exit: expose a process-wide `persist::drain(timeout)` (the pool's `Shared` behind a `OnceLock`, like its
    stats) and call it, bounded at a few seconds, before `exit_result` returns. To cover deferred entries too, move
    the deferred queue into the pool as `Bytes` clones (no extra memory while the entry is in RAM; drop the clone
    when the tier evicts it).
- **Tests to add.** `deferred_persists_are_written_without_a_further_store`: refuse with a gated pool, release the
  gate, call only the idle hook, assert the file exists. In the liveness tests: a fault exit with a pending persist
  ends with the file written (or, at the bound, counted as abandoned).

### N3. Queue pins and share pins can pin the whole RAM tier

- **Mechanism.**
  - `queue_pin` caps queue pins at 3/4 of the tier counting queue pins only (`src/prefix.rs:2132`);
    `set_share_pins` caps share pins at 1/2 counting share pins only (`:1131`). Their union can reach the whole
    tier. This is first-pass P9, which was low while both were opt-in; `WW_PREFIX_QUEUE_PIN=1` is now production.
  - When every RAM entry is pinned, `remember` returns without inserting (`:1323-1326`).
  - A refused persist is marked deferred and then remembered (`:2454-2460`); not in RAM, it is dropped by the
    same `land`'s `retry_deferred` (`:2547-2552`, `persist_deferred_dropped`). The checkpoint exists on neither
    tier.
  - Short of a full pin, the unpinned quarter holds about two ~0.72 GB images, and deferred entries are ordinary
    victims (`chain_victim`, `:1377-1400`): a burst of refusals evicts its own deferred entries.
- **Failing scenario.** Six sessions prefill a shared 400k prefix (a leader's share points pinned, up to 3 GiB), six
  more agents queue behind them with RAM hits pinned (up to 4.5 GiB). The sessions finish and store; the pool
  refuses all but two images; the refused ones get no RAM and are dropped.
- **Suggested fix.**
  - One cap over the union of pinned keys (pending, queue, share), as P9 proposed.
  - A refused persist that `remember` cannot place must not be dropped: submit it beyond the pool bounds (its bytes
    are already in hand), or block on the pool for durable checkpoints.
- **Test to add.** Pin 3/4 with queue pins and 1/2 with share pins, refuse a persist with a gated pool, then assert
  that the checkpoint ends on disk (and that `pinned bytes <= ram_limit` holds as an invariant in
  `check_invariants`).

### N4. Persist write failures are silent and final

- **Mechanism.**
  - The persist job logs an error and returns (`src/prefix.rs:2506-2508`). `/metrics` `prefix_disk_io` has
    `persist_finished` and `persist_panicked`, but no failure count (`src/prefix_persist.rs:362-385`).
  - The key was marked durable at submit: `save` removes the RAM-only mark and remembers with `durable = true`
    (`src/prefix.rs:2466-2467`); `retry_deferred` and `make_durable` do the same. Nothing retries it, and
    `forget_share_point` and the kept-out rule treat it as backed by disk (P8).
  - A trim error fails the persist before the write (`:2496`); `trim_disk_in` returns the first unlink error of
    the LRU pass (`:1726`). While that file is the oldest, every later persist fails the same way.
- **Failing scenarios.**
  1. `/home` fills: the live swap tier spills up to 128 GiB on the same file system (`WW_SWAP_DIR=/prefix/live`),
     and `trim_disk_in` counts only the prefix tier's files against its 64 GiB, not free space. Every persist
     during that time fails with ENOSPC; RAM still holds the images, so `/metrics` looks normal until they are
     evicted.
  2. The file system is remounted read-only after an I/O error: every persist fails at `lock_dir`, for the rest
     of the boot, with one log line each.
  3. The oldest `.kv` cannot be unlinked (EIO, an immutable attribute): the disk tier stops accepting writes.
- **Suggested fix.**
  - Count `persist_failed` with the last error kind in `prefix_disk_io`.
  - Send failed keys back on a channel the tier drains in `land`: re-mark them RAM-only and defer them with a
    backoff while they stay in RAM.
  - In `trim_disk_in`, skip a file that cannot be removed (count it against the limit, as `.tmp*` files already
    are) instead of failing the persist.
- **Tests to add.** Make the tier directory read-only after `open_disk` (skip under root), store durably, and assert
  `persist_failed == 1`, the key RAM-only and deferred, and the file written after the mode is restored. A second
  test plants an unremovable oldest file (a non-empty directory named `<64 hex>.kv` fails `remove_file`) and asserts
  the next persist still writes.

### N5. An in-flight RAM-only store swallows a durable store

- **Failing scenario** (`WW_PREFIX_SHARE=1`, `WW_PREFIX_STORE_ASYNC=1`, both production):
  1. Leader L reaches share point e and stores it RAM-only (`ram_only = session.share.points.contains(..)`,
     `src/model.rs:3446`) through the async path: the key K is in `inflight` until its image lands.
  2. Session G, prefilling the same prefix without following (a fallback, or the other lane), reaches e as one of
     its own checkpoints before K lands. `needs_encode` returns `None` for any key in flight
     (`src/prefix.rs:2202-2204`), whatever its `ram_only`, so G's durable store and its sidecar are skipped.
  3. K lands RAM-only. L stores higher; `forget_share_point(K)` drops it (`:1089-1107`). G's next turn finds K on
     neither tier. This is P5 through the in-flight path, which the P5 fix (`:2189-2198`) does not cover.
- **Same gap, earlier stage.** Between `needs_encode` and `push_inflight` the key sits in `Model::store_pending`
  (`src/model.rs:3640-3641`), which `needs_encode` does not see. Two stores of one key in the same step are both
  issued; at landing the second `save` pushes a second RAM entry with the same key (`remember` does not deduplicate;
  `check_invariants` does not test uniqueness). Cost: one image of duplicate RAM until LRU.
- **Suggested fix.** In `needs_encode`, when an in-flight entry with the key is RAM-only and this store is durable,
  set that entry's `ram_only = false` (and run `chain_store`) instead of returning `None`. Have `save` replace an
  existing RAM entry of the same key instead of pushing a second one.
- **Test to add.** `issue` a RAM-only async store of K (a RAM-only variant of `issue_for_tests`), then
  `store_for_tests(K, durable)`, land with bytes, and assert that the file exists and that `forget_share_point(K)`
  keeps the entry; a second test lands two in-flight stores of one key and asserts one RAM entry.

## 4. Noted, out of scope

Low items, no analysis:

- R4 and R5 of the fix review remain open; P7–P9 and P11–P14 of the first pass remain open (P9 is now N3).
- `WW_COLD_PLAN` is keyed by its path, not the plan file's content (session AC found a plan change kept identical
  prompt hashes, so this is cost-only).
- An existing but truncated file (no `fsync` before the rename, P7) is trusted by `save`, `make_durable` and
  `retry_deferred` (`exists()` only), and P3 touches keep it young until a restore discards it.
- `boot_line` counts files of every epoch and flag set, so after an epoch bump or a keyed flag change a full tier
  that misses every lookup looks warm.
- Two stacked doc comments on `open_disk` (`src/prefix.rs:913-920`) after the merge.
- The boot `lock_dir` blocks without a bound if another process holds `.cache.lock`.
- `WW_SWAP_DIR` equal to the tier directory is documented as unsupported but not rejected; on a file system
  without `O_TMPFILE`, `tempfile_in`'s named fallback could meet a concurrent `.tmp*` trim.
- `retry_deferred` is FIFO, so superseded shallower checkpoints use the pool before the deepest ones.
- `Persister::finish` in `Drop` waits without a bound for a hung write.

## 5. Interactions checked and found sound

- **Trim versus in-flight writes, across processes.** Every temp file is created after `lock_dir` and renamed before
  the guard drops; the lock is a `flock` on one file, so a second engine on the directory is serialised too.
- **Readers, generations and chain supersession.** A deeper store landing while a shallower key is read makes the
  staged bytes unused; the ticket drop frees the slot (`unused`). A trim unlinking a file under an open reader is
  harmless (Linux keeps the inode); a reader that opens after the unlink fails and the admission falls back.
- **Queue pins versus generations.** Queue pins hold RAM entries and never enter the reader pool.
- **Touch versus trim and read-only files.** A touch of a removed or read-only file fails silently and counts
  nothing; it never fails a restore.
- **Epoch misses ageing out.** Old-epoch files are never read or touched, so they leave first under the mtime LRU.
- **Swap tier.** Anonymous `O_TMPFILE` images in `/prefix/live`; the trim skips directories. Its budget is its own
  (the free-space interaction is N4).
- **Graceful shutdown order.** `Drop for PrefixCache`: land every in-flight store, flush deferred writes beyond the
  bounds, then wait for every accepted write and join the workers. The store workers are host-only after
  `finish_store_copies`, so `land(true)` cannot wait on a faulted GPU.

## 6. Fix status (appended 2026-12-13)

All five medium findings are fixed on branch `fix/prefix-pass2` (base `main` `f64c21e5`, with the liveness merge).
Each fix has a test that fails with the fix reverted (checked by reverting all five at once: 9 new tests failed).

| Id | Status | Change |
|---|---|---|
| N1 | fixed 2026-12-13 | Seven more flags in the key, gate pairs listed and tested ([6.1](#61-n1-gates-in-the-key)) |
| N2 | fixed 2026-12-13 | Idle tick on the scheduler; host-only flush at a stuck fault exit ([6.2](#62-n2-idle-tick-and-fault-exit-flush)) |
| N3 | fixed 2026-12-13 | One cap over every pin kind; refused stores without RAM go to an overflow budget ([6.3](#63-n3-one-pin-cap-and-the-overflow-budget)) |
| N4 | fixed 2026-12-13 | Failures counted and handed back; RAM-only retry with backoff; trim skips unremovable files ([6.4](#64-n4-write-failures)) |
| N5 | fixed 2026-12-13 | A durable store makes an in-flight or issued RAM-only store durable; one RAM entry per key ([6.5](#65-n5-in-flight-upgrade)) |

### 6.1 N1: gates in the key

- `PROMPT_NUMERICS_FLAGS` gains `WW_TP2_PEER_BOUNDARY`, `WW_MOE_OVERLAP_ROUTER`, `WW_EXPERT_PARALLEL`,
  `WW_EXPERT_STAGED`, `WW_WIDE_STAGE`, `WW_HOME` and `WW_HALF_COLLECT` (94 names). The audit of every listed flag's
  read site found the gates below; adding names changes every key, so `PROMPT_PATH_EPOCH` stays 1 (one cold tier on
  the first boot of the new image, as with P1).

| Gate | Gated | Read | Label |
|---|---|---|---|
| `WW_TP2_PEER_BOUNDARY` | `WW_MOVE_BF16` | `move_activation_bf16` needs `peer_prefill_boundary` | verified |
| `WW_MOE_OVERLAP_ROUTER` | `WW_GPU_ROUTER`, `WW_GPU_ROUTER_FULL` | `use_gpu_router` ends with `cache.overlap_router` | verified |
| `WW_EXPERT_PARALLEL`, `WW_EXPERT_STAGED`, `WW_WIDE_STAGE` | `WW_PEER_REDUCE` | `reduce` needs `stage_copy = parallel && staged && !wide_prefill` | verified |
| `WW_HOME` | `WW_PEER_REDUCE` | the home picks the expert parity the peer pre-sums (`swapped_roles`) | suspected |

- `WW_HALF_COLLECT` is no gate: it selects FP16 peer sums on the prompt reduce path and was missing from the list.
- Correction to the first pass ([code-review-prefix-2026-12-13.md](code-review-prefix-2026-12-13.md), P1 table):
  `WW_WIDE_STAGE` is listed there as staging only; it also switches the peer reduce off for wide prompt batches.
- Considered and left out: `WW_GPU_SLOT_TABLE` and `WW_EXPERT_STATS` (conditions of `WW_GPU_PROMPT_DESC`, which
  is bit-identical by its own record), decode-only and copy-placement flags.
- `PROMPT_NUMERICS_GATES` (`src/prefix.rs`) holds the pairs; the rule is in
  [CONTRIBUTING.md](../../CONTRIBUTING.md#prefix-tier-epoch).
- Test: `prompt_numerics_gates_partition_the_tier` (every gate keyed; gated flag on, gate 0, 1 or unset: three
  different keys).

### 6.2 N2: idle tick and fault-exit flush

- **Idle tick.** `BatchEngine::prefix_idle_work` / `prefix_idle_tick` (`Model` → `PrefixCache::idle_work` /
  `idle_tick`). While the tier has in-flight stores, parked writes, pending persists or uncollected failures, the
  idle scheduler's wait also ends after `PREFIX_IDLE_TICK` (1 s) and runs `land(false)`; otherwise it sleeps until
  the next request as before.
- **Parked writes.** A refused persist's write is parked in the persist pool with its bytes (`Persister::park`;
  `Bytes` clones, so no extra memory while the entry stays in RAM) instead of being rebuilt from RAM at the retry.
- **Fault exit.** When the inference thread is still busy after `FLUSH_WAIT` (30 s), `src/api.rs` calls
  `persist::flush_process(PERSIST_FLUSH_WAIT)` (20 s): it queues every parked write beyond the bounds on fresh
  threads and waits for every pending write. The log line says how many were written or abandoned
  (`prefix_disk_io.persist_abandoned`). A thread that finishes in time flushes through `Drop` as before.
- **Left open:** a store whose image lands after the thread stuck is still in `inflight` on that thread; the idle
  tick shortens that window to at most 1 s while idle.
- Tests: `the_idle_scheduler_ticks_the_prefix_tier_while_it_has_work` (two ticks, the first within 2 s, none after
  the work is done), `deferred_persists_are_written_on_the_idle_tick`,
  `a_fault_exit_writes_parked_persists_without_the_inference_thread` (the tier is never dropped; a write still
  blocked is reported as left), `the_stuck_fault_exit_reports_the_prefix_flush`.

### 6.3 N3: one pin cap and the overflow budget

- **One cap.** `pinned_total_bytes` sums the pending, share and queue pins, each key once (in-flight queue pins at
  their bound). `pin_key`, `set_share_pins` and `queue_pin` each refuse a pin that would take the total over 3/4 of
  the RAM tier (`prompt_order.prefix_pins_total_capped`); the per-kind caps stay. A fixed rule, no new flag; it is
  stated in the notes of `WW_PREFIX_PENDING_PIN`, `WW_PREFIX_SHARE` and `WW_PREFIX_QUEUE_PIN`.
  `check_invariants` asserts it.
- **Overflow budget.** A refused store that `remember` cannot place, or a deferred entry that the LRU evicts, has
  its parked write submitted beyond the pool bounds, within a second budget of `WW_PREFIX_PERSIST_MIB`
  (`prefix_disk_io.persist_overflow`). Only with that full too is it dropped (`persist_deferred_dropped`, logged
  once).
- Tests: `pins_of_every_kind_share_one_cap_and_a_refused_persist_reaches_disk` (the P9 scenario: share pins at 1/2,
  a second queue pin refused at 3/4, the refused persist evicts an unpinned entry and reaches disk),
  `a_refused_persist_without_ram_goes_to_the_overflow_budget` (written; dropped and counted when the budget is
  full). The R1 test now expects the evicted deferred entry on disk.

### 6.4 N4: write failures

- **Count and hand back.** A failed write returns its error and bytes to the pool (`Failure`);
  `prefix_disk_io.persist_failed` counts it. The tier collects failures at every `land`: the key is RAM-only again
  (not durable), its bytes re-enter RAM if they had left, and its write is parked for a retry after 1, 2 and 4 s.
- **Give up.** After four failed writes the key stays RAM-only (`persist_given_up`, one log line). Failure lines
  are rate-limited to one per 10 s with a count of the quiet ones.
- **Trim.** A snapshot file the trim cannot remove is skipped (counted against the limit, `trim_skipped`) and
  remembered, so later trims skip it without a retry; the persist goes on with the next oldest file.
- Tests (faults injected with `test_faults`, so they also run as root): `a_failed_disk_write_is_counted_kept_in_ram_and_retried`
  (ENOSPC), `a_disk_write_that_keeps_failing_is_given_up_after_max_attempts` (EIO),
  `an_unremovable_oldest_file_does_not_stop_later_writes` (EIO on unlink).

### 6.5 N5: in-flight upgrade

- **Correction to the scenario.** G's store was not dropped outright: on `None` the asynchronous path fell back to
  the synchronous store, whose `land(true)` waited for every in-flight image (a host stall) and then took the P5
  upgrade. A store issued in the same step (in `Model::store_pending`, not yet in flight) was not seen at all: it
  was encoded a second time and its RAM-only landing re-marked the durable key RAM-only, with a second RAM entry.
- **Fix.** `needs_encode` sets `ram_only = false` on an in-flight or issued store of the key when the new store is
  durable (`prefix_disk_io.inflight_durable_upgrades`); the model records issued stores (`note_issued`, applied in
  `push_inflight`). A covered asynchronous store returns without the synchronous fallback unless it adds a DSpark
  sidecar the pending store lacks. `remember` keeps one entry per key.
- Tests: `a_durable_store_over_an_in_flight_share_point_makes_it_durable` (in flight and issued; the file is
  written and `forget_share_point` keeps the entry), `two_landed_stores_of_one_key_keep_one_ram_entry`.

### 6.6 Verification

- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` through `tools/ww_build.sh`
  (2026-12-13, CPU): 879 + 6 + 17 + 9 passed, 0 failed, 131 ignored (GPU and pack tests).
- With the five fixes reverted in place: the 9 new tests of N1–N5 above fail (the tier-level idle-tick test and the
  overflow test pass there, since `land` already retried and `save` spills directly; the scheduler and fault-exit
  tests cover N2).
- Python suite (`python3 -m unittest discover -s tests -p 'test_*.py'`): 429 tests, OK (5 skipped). Docs checks pass.
- Not run: a GPU session. The fixes change no prompt arithmetic; the key change makes the first boot of the new
  image miss the existing tier once.

### 6.7 GPU run (appended 2026-12-13, [session AD](../../benchmarks/reports/session-ad-20261213.md))

On `white-whale:4c1fe9e`, scratch tiers: no persist failure, give-up, overflow, panic or abandoned write in any boot
(essays, C6, two cold bursts); the forced-refusal burst wrote its 4 refused persists through the retry. The first
boot on each scratch tier was cold by construction, so the epoch's one-time miss was not observed separately; the
production tier was not touched.
