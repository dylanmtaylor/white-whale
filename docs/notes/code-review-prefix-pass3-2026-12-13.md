<!-- status: record
conclusion: Third read-only review of the prefix tier on main 441b4e88 (CPU only; cargo test of the prefix, swap, registry, runtime-flag, scheduler and liveness tests 224 passed). Every pass-2 fix (N1-N5) does what its fix status claims, and the merge introduced no regression. No new High or Medium finding: the idle tick, the fault-exit flush, the one pin cap, the overflow budget, the failure retries and the in-flight upgrade compose without a lost-checkpoint path that lacks a counter. Eleven Lows noted. No fixes made.
link: code-review-prefix-pass2-2026-12-13.md
-->
# Code review, pass 3: prefix tier after the pass-2 fixes

A third read-only review of the prefix tier, for whoever fixes or extends it next. It checks the pass-2 fixes on the
merged `main`, then looks for faults where the new mechanisms meet each other and the fault path. Nothing in the code
was changed.

- Earlier passes: [pass 1](code-review-prefix-2026-12-13.md) (P1–P14), [fix review](prefix-async-2026-12-13-review.md)
  (R1–R6), [pass 2](code-review-prefix-pass2-2026-12-13.md) (N1–N5 and their fix status, its section 6).
- Base: `main` `441b4e88` (merge of `fix/prefix-pass2` `229f6750`). Scope: `src/prefix*.rs`, `src/swap.rs`, the
  scheduler's idle tick (`src/api/scheduler.rs`), the fault-exit flush (`src/api.rs`, `src/api/liveness.rs`) and the
  store paths in `src/model.rs`.
- Tests run (2026-12-13, CPU): `cargo test --release --locked --features recipe-prefill,flashinfer-prefill --
  prefix swap env_registry runtime_flags scheduler liveness` through `tools/ww_build.sh`: 224 passed, 0 failed,
  4 ignored. Every pass-2 fix test named in its section 6 is among them.
- Labels: **verified** = the path was traced in the code; **suspected** = the mechanism was traced, its frequency
  was not measured.

## 1. Pass-2 fixes: verification

| Id | Claimed (pass 2, section 6) | Verified | Evidence |
|---|---|---|---|
| N1 | 94 keyed flags; gate pairs in `PROMPT_NUMERICS_GATES`, tested | Yes | 94 names, sorted, no duplicate (counted from `src/prefix.rs:191-217`); `PROMPT_NUMERICS_GATES` `:219`; `hash_prompt_path` hashes every name and raw value (`:253-270`); `prompt_numerics_gates_partition_the_tier` (`:4961`) asserts each gate keyed and three distinct keys. Spot check of read sites (`WW_CPU_EXPERTS_PREC`, `WW_H_BF16`, `WW_PEER_REDUCE`): no unkeyed precondition found |
| N2 idle | 1 s idle tick while the tier has work | Yes | `tier_work` decides the timer arm (`src/api/scheduler.rs:1017-1021`), `TimedOut` runs `prefix_idle_tick` (`:1026-1029`); `Model::prefix_idle_work` / `prefix_idle_tick` (`src/model.rs:3691-3699`); `PrefixCache::idle_work` covers in-flight, deferred, pending and uncollected failures (`src/prefix.rs:2935-2942`, `src/prefix_persist.rs:373-376`) |
| N2 parked | Refused persists parked in the pool with their bytes | Yes | `defer` parks the job (`src/prefix.rs` `defer`, `src/prefix_persist.rs:347`); the job holds a `Bytes` clone of the RAM entry (`write_job`) |
| N2 fault | Host-only flush, at most 20 s, when the thread is still busy after 30 s | Yes | `src/api.rs:1693-1704`; `flush_process` upgrades the registered pool (`src/prefix_persist.rs:470-473`, registration `src/prefix.rs:1032`); `drain_shared` queues every parked write, starts detached workers and waits on the condvar to its deadline (`src/prefix_persist.rs:439-462`). It touches only the pool's own mutex, never the tier |
| N3 cap | One cap (3/4) over pending, share and queue pins, each key once | Yes | `pinned_total_bytes` (`src/prefix.rs:1718-1732`); checked in `set_share_pins` (`:1257-1261`), `pin_key` (`:1749-1768`) and `queue_pin` (`:2323-2328`); asserted in `check_invariants` (`:3149`). Pin sizes only shrink after the check (an in-flight queue pin counts at its bound), so the invariant holds between checks |
| N3 overflow | A refused store without RAM, or an evicted deferred entry, spills within a second `WW_PREFIX_PERSIST_MIB` | Yes | `save` spills when `remember` placed nothing (`:2693-2705`); every eviction path of `remember` calls `left_ram` (`:1436`, `:1482`); `spill` (`:2803`); `Admit::Overflow` (`src/prefix_persist.rs:305`); `run` releases `overflow_bytes` on every end (`:499-522`) |
| N4 | Failures counted, handed back, retried after 1, 2, 4 s, given up at 4; trim skips unremovable files | Yes | `run` pushes keyed failures (`src/prefix_persist.rs:515`); `collect_failures` (`src/prefix.rs:2875-2922`) marks RAM-only, re-enters the bytes, parks a new write with the backoff, gives up at `MAX_ATTEMPTS` (`:813`, `:2888`); the trim skip (`:1888-1905`) |
| N5 | A durable store upgrades an in-flight or issued RAM-only store; one RAM entry per key | Yes | `needs_encode` (`:2400-2420`); `note_issued` / `push_inflight` merge (`:2588-2600`); `Model::store_prefill_async` returns without the synchronous fallback when the pending store already carries what it would add (`src/model.rs:3641-3648`); `remember` keeps one entry (`src/prefix.rs:1423-1430`). Every other insert into `ram` is a remove-then-push of an existing entry, and `store_own` removes before it saves |

The merge regressed nothing found: `store_own`, the share forget, the restore of an undecodable entry and the
synchronous store path keep their behaviour; the R1 test now expects the evicted deferred entry on disk, as N3
intends.

## 2. New findings

| Id | Severity | Finding | File:line | Label |
|---|---|---|---|---|
| — | — | No new High or Medium finding | — | — |

The checks behind that result are in [section 3](#3-interactions-checked-and-found-sound); the Lows are in
[section 4](#4-noted-low).

## 3. Interactions checked and found sound

- **Idle tick cost.** One tick is `land(false)`, failure collection and `retry_deferred`. It does no GPU work unless
  `Model::store_pending` is non-empty, and then it does what the next step would do. `retry_deferred` stops at the
  first write that does not fit. A request that arrives mid-tick waits in the channel for that much host work, and
  nothing is lost.
- **Idle tick correctness.** The tick runs only in the idle branch (no active, no waiting job), so it never
  interleaves with a step. While the engine is down the scheduler waits without a tick, and the thread leaves its
  loop when the job queue closes, so `Drop for PrefixCache` flushes as before.
- **Fault flush beside a thread that still owns the tier.** `flush_process` takes the pool's `parked` map and waits
  on its condvar. The tier's own code treats a missing parked write as written: `retry_deferred` and `spill` drop the
  key without a second write. Both mutexes it takes (`PROCESS`, the pool's state) recover from poisoning
  (`unwrap_or_else(into_inner)`) and are never held across I/O or GPU work. A thread that finishes during the flush
  runs `Drop`, finds nothing parked and waits for the same pending writes.
- **Overflow accounting.** `overflow_bytes` rises only at an `Overflow` admission and falls in `run` however the job
  ends (panic included). Exit flushes admit with `overflow: false`. The overflow jobs also count in `pending`, so the
  bounded pool refuses more while they run (cost only).
- **One RAM entry per key.** A second landing of a key keeps the first entry (same key, same snapshot bytes). Share
  points, replay images and turn clips all reach RAM through `save` → `remember`. An own-output image replaces its
  key explicitly. No path pushes a key that is already in RAM.
- **Neither tier without a counter.** Each way a checkpoint can end on neither tier is counted:
  - a failed image: `prefix_store_failed`;
  - a panicking write: `persist_panicked`;
  - four failed writes: `persist_given_up`;
  - a full overflow budget: `persist_deferred_dropped`;
  - an exit-flush timeout: `persist_abandoned`.

  Share points, replay images and turn clips are RAM-only by design. A durable checkpoint larger than the disk tier
  stays RAM-only (P8, still open).
- **Pin cap and refused persists.** With every pin kind within 3/4, a refused persist of up to a quarter of the RAM
  tier always finds an unpinned victim. A larger one spills to the overflow budget.

## 4. Noted (Low)

Low items, no analysis:

| Id | Low | File:line |
|---|---|---|
| L1 | A durable store covered by an in-flight store of the same key no longer takes the synchronous fallback; if that in-flight image then fails, the checkpoint is lost (counted only as `prefix_store_failed`). The old fallback re-encoded it | `src/model.rs:3641-3648` |
| L2 | With production queue pins near 3/4, the one cap refuses a leader's share pins (`prefix_pins_total_capped`); unpinned RAM-only share points can then be evicted before a follower restores them (a follower prefill, no data loss) | `src/prefix.rs:1257-1261` |
| L3 | `drain_shared` only logs uncollected failures (their bytes are in hand, not resubmitted); if no worker can be spawned it writes inline on the exit thread without the 20 s bound | `src/prefix_persist.rs:439-462` |
| L4 | A `retries` entry outlives a successful retry, so a later failure of the same key continues the count and gives up early | `src/prefix.rs:2833-2870`, `:2882` |
| L5 | `Admit::Overflow` has no single-job exception (`Bounded` admits one oversized job into an empty pool): an image larger than `WW_PREFIX_PERSIST_MIB` never spills and is dropped (counted) | `src/prefix_persist.rs:301-306` |
| L6 | `flush_parked` starts one worker per call, so a graceful exit with no running worker writes the parked images one at a time | `src/prefix_persist.rs:328-334` |
| L7 | A failure re-enters its bytes into RAM even for an entry removed on purpose (undecodable with a pending write, chain-superseded), and ahead of fresher entries | `src/prefix.rs:2898-2902` |
| L8 | `UNREMOVABLE` is per process and permanent: one transient unlink error excludes that file from every trim of the boot (the disk tier shrinks by its size) | `src/prefix.rs:1888-1905` |
| L9 | `forget_share_point` checks `inflight` but not `issued`: a share point forgotten in the step that issued it lands later and stays until the LRU (RAM only) | `src/prefix.rs:1212-1216` |
| L10 | While a write hangs or an in-flight image never arrives, the idle tick wakes every second for the rest of the boot (cost only) | `src/api/scheduler.rs:1017-1029` |
| L11 | Earlier Lows stay open: P7–P9 (P9 fixed as N3), P11–P14, R4, R5 and the pass-2 section 4 items (unbounded `Persister::finish` in `Drop`, FIFO `retry_deferred`, `WW_COLD_PLAN` keyed by path) | [pass 2, section 4](code-review-prefix-pass2-2026-12-13.md#4-noted-out-of-scope) |
