<!-- status: rejected
conclusion: Persistent peer-collect buffers (F1) and cached free-memory accounting (F3); neither promoted then (meminfo caching later live via c6-host-path).
link: ../../benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md
-->
# Persistent peer-collect buffers (F1) and cached free-memory accounting (F3), 2026-12-05

Levers F1 and F3 from [E0 on r68c](../../benchmarks/reports/e0-r68c-c1-20261205.md) §C (TODO item 1). Branch
`experiment/peer-output-buffers`, cut from `main` at `9b3ad83`. **Status (2026-12-06): measured on GPUs 1 and 2 and merged into `main` default-off; neither
lever is promoted** ([report](../../benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md)). F1: the ordering test passes
after the test fixes in step 0 below, and outputs are identical. But coding gained only +1 % (step −0.8 to −1.2 ms),
fills rose ×1.13, the 25k VRAM floor fell, and the ring holds 72–90 MiB instead of the ~16 MiB estimated below.
F3: rejected as built, because the verify boot found a 442 MiB in-step overestimate on device 0 (an untracked
~450 MiB transient at a coding-wave tail). The sections below are the original design.
Both are off unless set: `WW_PEER_OUTPUT_RING=<slots>` (F1) and `WW_MEMINFO_CACHE=1` (F3). With both unset, the only
change on the production path is one cached-bool branch in the native `cudaMalloc`/`cudaFree` wrappers and one in
`capacity()`.

## What the profile says

Per 404k coding step on r68c (light trace, step ~80 ms traced, ~71 ms untraced):

- `res_launch` 10.3 ms, of which `cudaMalloc` 4.5 ms (34.8 calls, p50 98 µs) and `cudaFree` 3.8 ms (5.5 calls, p50
  720 µs). They all sit between the last expert kernel and the peer-collect copy: the `rt.pooled_buffer(remote.len() *
  HIDDEN)` in `forward_resident`. The next layer's `capacity()` reclaims it again (most of `res_acquire`'s 56 frees).
- `cudaMemGetInfo` 1.25 ms per step (36.5 calls, 0.74 ms of it waiting on the GPU), all from `capacity()` on miss
  layers.

## F1: the buffer sites

Every `pooled_buffer` call in `src/moe.rs` (line numbers on the branch):

| Site | Function | Path | Size | Written by | Read by | F1 |
|---|---|---|---|---|---|---|
| `moe.rs:4286` | `forward_resident` (host-routed resident decode, production) | decode | `remote.len()` rows × 5120 f32 | `ds_moe_peer_collect` → `peer_collect_copy` | `scatter_peer` (same call) | **ring** |
| `moe.rs:4506` | `resident_nowait_layer`, sync-free (`WW_SYNC_FREE=1`, CPU-published) | decode | `batch × K` rows (upper bound) | `ds_moe_peer_collect_dev_n` | `scatter_peer_dev_n` | **ring** |
| `moe.rs:4796` | `resident_nowait_layer`, fix-up after misses (`WW_RESIDENT_NOWAIT=1`) | decode | `peer_rows` | `ds_moe_peer_collect_dev` | `scatter_peer_dev` | **ring** |
| `moe.rs:6267` | `forward` (general path: `forward_resident` returned `None`, e.g. no slot table yet, not fused, CUDA-graph decode, peer not staged, plain decode batch > 1) | decode and prompt | `remote.len()` or `batch` (reduce) | `ds_moe_peer_collect`; prompt: reduced / sliced / fused-finish collects | scatter kernels; prompt: finish kernels | **ring in decode** (`!target_prefill`), pooled for prompts |
| `moe.rs:3050` | `forward_prompt_device` | prompt only | `batch` rows | `ds_moe_peer_collect_reduced_dev` on the marked transfer stream | finish | unchanged (pooled) |
| `moe.rs` `forward_two_homes` `w`, `x`, `recv` | two-home exchange | decode, two homes | rows × K × 5120 | both homes | both homes | unchanged (pooled) |

The peer's own buffers (`PeerEvents::staging`, `routes`, `x_early`, metadata) are already persistent and grow-only
(`grow_peer_buffer` drains both devices before freeing). The peer's expert kernels write `staging`, never the
primary's `compact`. So the only per-layer allocation that receives peer data is `compact`, at the four decode sites
above. The arena-v2 note's "`compact` sites 2975/4106/4325/4610/6080" are these lines on `main`.

## F1: design

`src/moe/peer_ring.rs`.

- `WW_PEER_OUTPUT_RING=<slots>` (1–8, default 0 = unchanged; 2 = layer parity). Each device's `DeviceCache` owns a
  `PeerRing`: `slots` buffers (`Option<Dev>`), a `RingBook` (per-slot size and the stream of its last reader) and
  per-slot join events (created only if a join ever fires).
- **Selection**: round-robin per device, advanced only by requests the ring serves. With two slots and one collect
  per layer this is layer parity.
- **Sizing**: grow-only. A request larger than the slot replaces it by one rounded up to 2 MiB, capped at
  `WW_PEER_OUTPUT_RING_MAX_MIB` (default 64). Requests above the cap take the pooled path (`fallbacks`). The warm-up's
  widest verifications (lookup 128 on one session, ~390 peer rows ≈ 7.6 MiB) normally size the slots before the first
  request, so steady state has no growth. The 404k step's largest observed collect was 6.5 MB.
- **Allocation**: `Runtime::pooled_buffer`, i.e. the normal plain-scratch path with its reservation, preflight and
  OOM recovery. Held slots are used VRAM: the pool cannot reclaim them, and `capacity()` sees them as not free. The
  replaced buffer at a growth is parked in `retired_collect`, exactly like a pre-ring destination, and returns to the
  pool at this device's next router read.
- **`ring_bytes` is the requested size, not the allocation.** A pool hit can hand out a larger idle buffer (the pool's
  fit rule accepts up to ~1.25× the request), so `ring_bytes` may understate the held VRAM by up to ~25 %. The VRAM-floor
  gate below allows for that.
- **Pressure**: `release_pressure(Plain)` drops every slot not currently taken by a collect (they go to the
  transient pool, which the same pass reclaims). The next decode collect re-grows the slot. A slot's `Dev` is moved
  out of the ring for the duration of a collect, so the pressure path can never drop a buffer that a collect is about
  to write.
- **Prompt layers** keep the pooled path (`collect_dest` checks `rt.target_prefill`).
- **Refusal list** (logged at boot, ring off): `WW_MOE_CUDA_GRAPH`, `WW_HOMES_THREADS`, `WW_DECODE_PIPELINE`,
  `WW_DEFER_FINISH` set to anything other than unset/`0`.
- **Counters** (`/metrics` → `peer_output_ring`, present whenever the variable is set): `ring_bytes` and
  `device_ring_bytes`, `hits`, `grows`, `fallbacks`, `slot_waits`, `releases`, `stale_marks_cleared`.
  `slot_waits` is structurally 0 today (see "Consumed join"); `stale_marks_cleared` counts ring collects that found
  and cleared a live transfer-stream mark on the link (expected 0; non-zero means a prompt layer marked and failed
  before its collect, and the ring kept the decode copy on the legacy stream).

## F1: ordering proof

The hazard is write-after-read on a slot. The collect copy of a later layer must not land in the slot before every
reader of the slot's earlier contents has executed.

1. **Who writes the slot.** Only `peer_collect_copy` (`native/moe.cu:1610` on 5af917a; the function moves with later edits), called from the four collect functions.
   It has two branches:
   - If the link is marked (`compact_marked`, set only by `ds_moe_peer_mark_compact`), the copy runs on the link's
     transfer stream `xfer`, after `done` and `compact_ready`.
   - Otherwise it is `cudaMemcpyPeerAsync(dst, primary, src, peer, bytes, ds_stream())`: an operation **in the
     primary's legacy stream**. The copy engine that executes it does not matter; CUDA orders stream operations by
     stream, not by engine. "The peer's copy engine writes it" was the reason given for keeping `compact` out of the
     arena, but the copy is still ordered on the primary's stream.
2. **Marks only exist on prompt paths.** `forward_prompt_device` (prompt) and `forward` with `target_prefill &&
   batch >= 128` mark the link. A mark is cleared by the next `peer_collect_copy`. The only way a mark can reach a
   decode collect is a prompt layer that marked and then failed before its collect. The ring therefore calls
   `ds_moe_peer_unmark_compact(link)` (`CollectDest::prepare`) right before every ring-served collect. **Every
   ring-slot write is on the primary's legacy stream.**
3. **Who reads the slot.** The scatter kernels `scatter_peer`, `scatter_peer_dev` and `scatter_peer_dev_n`
   (`moe.cu:2099/2147/2162`), launched in the same native call on `ds_stream()`. No other code receives the
   pointer: `retired_collect` is not used for ring slots, `WW_DEFER_FINISH` (deferred finish slices) is refused, and
   the reduced/sliced/fused-finish collects are prompt-only and stay pooled. `ds_stream()` is the legacy stream
   because no graph capture is active in this build (`ds_capture_streams[]` is never set, as in the arena-v2 proof),
   and `WW_MOE_CUDA_GRAPH` is refused.
4. **One issuing thread per device.** The scheduler thread enqueues every decode collect (`WW_HOMES_THREADS` is
   refused). The host program order of the collect calls is therefore the enqueue order on the legacy stream.
5. **Conclusion.** For slot *s* reused at layer L+n (n = slots), the write is enqueued on the primary's legacy stream
   after layer L's scatter, which was enqueued on the same stream. Stream order runs layer L's readers before layer
   L+n's write. This holds for one slot. Parity (two slots) adds nothing to correctness; it was requested as the arm
   to test and would matter only for an off-stream writer.

**The `ready` event from `ds_moe_peer_begin` is not what orders the slot.** It orders the peer's legacy stream after
the primary's state when the link opens: the routes, staging and activation copies, the peer's builders and the
peer's expert kernels. It says nothing about when the primary's scatter of the previous layer has run, and it is not
needed for the slot. What orders the slot is that the copy itself is a primary-stream operation (point 1).

**Consumed join (explicit, for any off-stream writer).** `RingBook` records the stream of each slot's last reader.
If the next writer's stream differs, `plan` returns `join_from`, and `collect_dest` calls `ds_peer_ring_join`: it
records the slot's event on the reader's stream *at the time of the write* (later in host order than the reader, so
the event covers it) and makes the writer's stream wait on it. That join is counted as a `slot_wait`. Every collect
site passes `Legacy` as both writer and reader, so the join never fires and `slot_waits` is 0 by construction; it is
not evidence of anything. The path is kept (and exercised by the GPU test's `side-joined` mode) so that a future change
that moves the collect copy off-stream (for example re-enabling `xfer` for decode) is ordered and visible in the
counter. The live signal is `stale_marks_cleared`: `ds_moe_peer_unmark_compact` reports whether it cleared a mark.

**Decode paths covered.**

| Path | Collect | Copy stream | Reader | Covered |
|---|---|---|---|---|
| Resident, host routes (production) | `ds_moe_peer_collect` | legacy (unmarked) | `scatter_peer` on legacy | yes |
| `WW_RESIDENT_NOWAIT=1` fix-up | `ds_moe_peer_collect_dev` | legacy | `scatter_peer_dev` | yes |
| `WW_SYNC_FREE=1` CPU-published | `ds_moe_peer_collect_dev_n` (upper bound; the destination is taken before the builders and handed back unused if no CPU job was published) | legacy | `scatter_peer_dev_n` | yes |
| General `forward` decode (`forward_resident` returned `None`; `WW_MOE_STATS=1` does **not** route here, it only disables the NOWAIT branch inside `forward_resident`) | `ds_moe_peer_collect` | legacy (decode never marks) | `scatter_peer` | yes |
| Prompt chunks | all | `xfer` when marked | finish / reduce kernels | not used: pooled |

**Sync-free-only behavioural differences** (`WW_SYNC_FREE=1`, not in production), both with `WW_PEER_OUTPUT_RING`
unset as well:

- *Sizing*: `collect_dest` asks for `rows.max(1) × 5120`, where the old code asked for `max_rows × 5120`. Identical
  whenever `max_rows ≥ 1`, which decode always has (`batch × K`). The other sites already used `.max(1)` or had
  non-empty rows.
- *Drop point*: the upper-bound destination is taken before the builders. When no CPU job was published it used to be
  dropped at the function's return, after the fix-up collect. It is now handed back (`give_back_collect`; a pooled
  buffer is dropped) right after the published branch, before the fix-up, so the fix-up's own collect can reuse the
  ring slot. A pooled destination therefore returns to the pool a little earlier. Its only uses were none (it was not
  written), so this changes allocation timing only.

Error paths: a `?` between `collect_dest` and `retire_collect` drops the `CollectDest`, and with it the slot's `Dev`
into the pool. This is the same drop a pooled destination gets today. The book keeps the slot's size, and the next
plan re-grows a slot whose buffer is missing.

**Interaction with arena v2.** Ring slots come from `pooled_buffer`, which bypasses both arenas. Arena-v2 slices
never alias a ring slot. Arena v2's audited-flag list is unaffected: the ring is not an arena allocation.

## F3: the `cudaMemGetInfo` call sites and what each decides

| Call | Where | Decides | Calls per 404k step today | F3 |
|---|---|---|---|---|
| `ds_moe_cache_bytes` | `DeviceCache::capacity` (`moe.rs:1727`), on every miss layer under `WW_LAZY_CAPACITY=1`, per device; also the promote paths and the NOWAIT fix-up | How many expert slots may be resident: `(resident + free − headroom).min(limit) / slot`. Evicts down to it; uploads within it | ~36 | **estimated** inside decode steps |
| `ds_moe_cache_bytes` | `reclaim_rank_headroom`, after a pool reclaim freed something | Re-measure after the reclaim | rare | real; also invalidates the estimator |
| `ds_moe_free_bytes` / `ds_moe_transient_bytes` | `reserve_storage` (transient reservation) | Whether to reclaim or evict before a plain allocation | 0 (`WW_RESERVE_ON_FAIL=1` in production) | unchanged (real) |
| `cudaMemGetInfo` | scratch preflight (`scratch_preflight.rs`), allocation-pressure pass (`drained_physical_free`), `sample_physical_free` (traces) | OOM recovery and large-scratch safety | only on ≥ 64 MiB scratch or OOM | unchanged (real); preflight drains and pressure passes invalidate the estimator |
| `ds_moe_free_bytes` | `tp2.rs` | Prompt-time rank budget | prompt only | unchanged |

Only the first row is on the decode hot path. It is the one F3 replaces.

## F3: accounting model and resync rule

`src/moe/meminfo.rs`, native `ds_meminfo_sample` (`moe.cu:609`) and the `ds_meminfo` block in
`native/release_trace.cuh`.

In production (`WW_ASYNC_TRANSIENTS=0`, `WW_POOL_SLACK_FREE` unset), `ds_moe_cache_bytes` returns the driver's free
bytes. Between two real queries that number moves only through:

1. **Plain `cudaMalloc`/`cudaFree`**: pooled transients, arena chunks, ring slots, kernel scratch, descriptors,
   attention storage, peer buffers. Every native call site, and the Rust sites through `ds_trace_cuda_malloc`/`_free`,
   goes through the `release_trace.cuh` wrappers. Once the Rust side has accepted `WW_MEMINFO_CACHE=1` (at
   `Runtime::open`, before the first device allocation; it then calls `ds_meminfo_enable(1)`), they keep a pointer →
   (device, bytes) map and a per-device atomic net byte count. A refused or invalid setting never arms it, so its only
   cost is a relaxed atomic load per `cudaMalloc`/`cudaFree`. Each allocation is charged rounded up to 2 MiB, the
   driver's page granularity for these sizes. Deferred `ds_free`s are counted when the real `cudaFree` runs, which is
   when the driver's free bytes change.
2. **The slot mempool** (`cudaMallocAsync`, release threshold 256 MiB): the driver sees the pool's *reserved* bytes,
   not its used bytes. `ds_meminfo_sample` reads `cudaMemPoolAttrReservedMemCurrent` from the cached default-pool
   handle. That is a host query: no device sync and no device switch. Pool growth and trims are therefore followed
   exactly, and frees into the pool (which do not change the driver's number) change nothing.
3. **What the engine cannot see** (untracked):
   - the cuBLAS workspace (allocated inside libcublas per handle/stream on first use);
   - cuBLASLt workspaces (prompt-only paths);
   - lazy module loading and per-kernel local-memory growth (first launch of a kernel, or a kernel needing more local
     memory than any before);
   - a plain (`cudaMalloc`) block freed with `cudaFreeAsync`: not counted at the call, because the driver releases it
     only when the stream reaches the free; the estimate stays low (safe direction) until the next resync, and the
     stale map entry is retired when the address is handed out again;
   - allocations made before `Runtime::open` armed the count (their later frees leave the estimate low, safe);
   - other processes.

`estimate = free_at_sync − (plain_net − plain_net_at_sync) − (pool_reserved − pool_reserved_at_sync)`. Classes 1 and 2
are exact (unit test `tracked_churn_is_exact`: 50 steps × 40 layers of slot churn, transient churn, attention growth
and pool trims, every served estimate equal to the simulated driver value). Class 3 is the model's error.

**Resync rule.** `capacity()` queries the driver (and resyncs) when any of these holds:

- outside the decode scope (prompt chunks, prompt-only steps): always real;
- no sync yet, or the last one was invalidated: after a `capacity()` reclaim, a scratch-preflight drain, or any
  allocation-pressure pass (OOM recovery);
- **the first check of each device in each decode step** (the step counter is bumped by `set_decode_arena_scope(true)`).
  Estimates are therefore only ever served within the step that measured them;
- `WW_MEMINFO_CACHE_EVERY` (8) estimates since the last real query;
- more than `WW_MEMINFO_CACHE_DRIFT_MIB` (64 MiB) of tracked change (|Δplain| + |Δpool|) since the last real query;
- the estimate is below half the expert headroom (512 MiB at the production 1 GiB). This catches only *tracked*
  consumption that drives the estimate down (for example a large transient burst within the drift limit). It **cannot**
  catch untracked use: untracked allocations do not move the estimate at all. Untracked use is bounded only by the
  first-check-per-step and every-8 real queries;
- `ds_meminfo_sample` failed: the driver answers and the anchor is dropped (`capacity()` never fails because of the
  accounting).

After each real query the sample is taken again. If the accounting moved during the driver query (another thread
allocating on the device, e.g. under `WW_HOMES_THREADS`), the anchor is dropped instead of set (`resync_races`).

Expected real queries per 404k step: 2 per step-start (one per device), plus one per 8 further checks per device. At
~36 checks that is ~6–8 real queries instead of ~36.

**Safety argument.** Untracked allocations are bounded only by the real queries at each device's first check of a step
and after every 8 estimates; within that window the estimate cannot see them. At every in-step resync the estimator
compares its estimate with the driver's value. The
largest overestimate (estimate above the driver, the unsafe direction) per device is kept in `/metrics`
(`max_overestimate_bytes`) and logged in 16 MiB steps. The capacity decision can overshoot the real value by at most
that discrepancy, divided by the 13.3 MB slot size, and only for ≤ 8 checks inside one step. OOM recovery is
unchanged: allocation failures still run the same reservation/physical recovery against real measurements, and every
recovery invalidates the estimator. The 1 GiB headroom is weakened by at most `max_overestimate_bytes`. The validation
gate below requires that to stay ≤ 64 MiB (≤ 5 slots), and expects ~0.

`WW_MEMINFO_CACHE_VERIFY=1` serves no estimate: every check queries the driver. It still keeps the anchor for up to
`EVERY` checks (resyncing only where the normal rules would), and compares each would-be estimate with the driver, so
it measures exactly the up-to-8-check drift a served estimate would have had. The first check of each step is also
compared against the previous step's anchor when nothing invalidated it; those cross-step comparisons are kept apart
(`compared_cross_step`, `max_cross_step_*`), since no estimate is ever served across a step boundary.

**Refusals** (logged, F3 off): `WW_ASYNC_TRANSIENTS=1` (transients from a stream-ordered pool the wrappers do not
count) and `WW_POOL_SLACK_FREE=1` (the real query then adds pool slack, which the model does not follow).

**Counters** (`/metrics` → `meminfo_cache`, present whenever the variable is set): `queries_skipped`, `queries_real`,
`real_by_reason` (out_of_scope, no_sync, new_step, periodic, drift, low_water, verify, sample_failed), `compared`,
`compared_cross_step`, `invalidations`, `resync_races`, `max_overestimate_bytes[]`, `max_underestimate_bytes[]`,
`max_cross_step_overestimate_bytes[]`, `max_cross_step_underestimate_bytes[]`.

## Expected effect (estimates, not measurements)

- **F1**: removes the ~35 `cudaMalloc` (4.5 ms traced) and ~5.5 × 720 µs `cudaFree` (3.8 ms traced) per step from
  `res_launch`, plus the `capacity()` reclaim of the destination that drives most of `res_acquire`'s 56 frees (part of
  1.8 ms). The collect is issued earlier, and the owner's finish waits on it. Untraced estimate **−3 to −6 ms per 404k
  coding step** (E0's ranking), less at 25k where the destination is smaller and more often a pool hit. Cost: ring
  bytes (2 slots × ≤ 8 MiB typical, ≤ 2 × 64 MiB worst case) per device, held permanently, i.e. ~1 expert slot of
  cache room per device at the typical size.
- **F3**: removes ~28–30 of ~36 `cudaMemGetInfo` per step (1.25 ms traced, 0.74 ms of it waiting on the GPU). Untraced
  estimate **−0.5 to −1 ms per 404k step**. New host cost: one `ds_meminfo_sample` (atomic load plus a mempool
  attribute query) per check, and one mutex-guarded map update per plain `cudaMalloc`/`cudaFree` (≲ 40 per step once
  F1 is on).
- Removing host time can expose GPU waits (E0: the freed host time of arena v2 partly became route read-back wait),
  so the wall-clock gain may be smaller than the API time removed.

## GPU validation plan

For the agent that owns GPUs 1 and 2. Nothing in this change ran on a GPU.

**Setup.** Build an image from `experiment/peer-output-buffers` with the production Dockerfile. Use the
`e0-r68c-c1-20261205` runners (`arm.sh`) with `production.env` (r68c), `NO_RESTORE=1`, 600 W per GPU,
`WW_STEP_TIMING=1`, GPU core dumps on. `gen_override.py`/`override.yml` pass the new variables through. Snapshot
`/metrics` after the prime, after the coding waves and at the end; take per-phase deltas of `peer_output_ring`,
`meminfo_cache` and `decode_arena.decode_expert_fills`. 2-sample cap: `long_decode.py --rounds 2`,
`edit_scaling.py --waves 2`.

**0. Model-free two-GPU ordering test (before any boot).**

```bash
cd /tmp/ds4-peer-buf
WW_TEST_DEVICE=0 WW_TEST_PEER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
  nice -n 19 env CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
  cuda_peer_output_ring_orders_reuse_after_the_combine -- --ignored --nocapture
```

`cuda_peer_output_ring_orders_reuse_after_the_combine` (`src/moe/peer_ring.rs`, `#[ignore]`) adapts the arena-v2
peer-side-stream test to the ring. A one-slot `RingBook` and one real slot are used. Layer A's collect
(`ds_moe_peer_collect`: the peer copy of `0x3f` rows into the slot plus the scatter "combine" reading it) is queued on
the owner's legacy stream behind a host-function gate. Layer B then writes the slot with `0x7f` rows, three ways:

- `legacy`: the production path (`peer_begin`/`peer_end`, unmark, `ds_moe_peer_collect`). The plan must report no
  join. Layer A's combine must read `0x3f`, the slot must end as `0x7f`, and the owner stream is still pending while
  the gate holds.
- `side-unjoined` (negative control): `cudaMemcpyPeerAsync` on a non-blocking owner stream without the join, synced
  before the gate opens. Layer A's combine must read `0x7f`. This proves the harness sees a premature write.
- `side-joined`: the plan must report `join_from = Legacy`; `ds_peer_ring_join` then runs the same side copy. The
  side stream must still be pending 50 ms into the hold, and layer A's combine must read `0x3f`.

Run on 2026-12-06 (GPUs 1 and 2), the test as first written failed twice before it reached its assertions, both times
as harness artefacts, and was corrected in the branch:

- *Lazy module loading.* The first `ds_moe_peer_collect` behind the gate blocked the test thread for the whole 5 s
  hold: the first launch of a lazily loaded kernel (`scatter_peer`) synchronizes the context. With
  `CUDA_MODULE_LOADING=EAGER` the legacy mode passed. The test now runs one ungated collect before the loop.
- *Peer copies serialize.* A `cudaMemcpyPeerAsync` on a non-blocking owner stream, queued after a peer copy that is
  waiting on the held legacy stream, does not run until the gate opens (3.0 s in a standalone probe). Same-device
  copies and memsets on the side stream are not serialized, and neither is a side peer copy when no legacy peer copy
  is queued. A peer-copy side writer can therefore neither show the race nor exercise the join on this driver. The
  side writer is now a same-device copy from an owner-resident buffer of `0x7f` rows.
- *Observable window.* The fused collect writes and reads the slot in one call, so an unjoined write that lands
  before layer A's gated copy is simply overwritten by it. In the side modes the slot is filled by a real (ungated)
  layer-A collect, and layer A's combine is a legacy-stream read of the slot queued behind the gate: the
  reader/writer pair the consumed join orders. The legacy mode keeps the real collect pair behind the gate.

Result after the corrections (4 runs, default lazy loading): `legacy` combine A read `0x3f3f3f3f`, slot `0x7f7f7f7f`,
B pending while held; `side-unjoined` combine A read `0x7f7f7f7f` (race detected); `side-joined` combine A read
`0x3f3f3f3f`, slot `0x7f7f7f7f`, B pending while held. The production path itself (legacy) passed unchanged once the
kernels were loaded.

**0b. Estimator check (one boot, before the A/B).** `WW_MEMINFO_CACHE=1 WW_MEMINFO_CACHE_VERIFY=1`: prime, 2
coding waves, 2 × 25k C6 waves. Pass if `compared` > 1000, `max_overestimate_bytes` ≤ 64 MiB on both devices (expected
~0), hashes equal A1, no Xid. Any overestimate > 64 MiB: stop and look at the log lines (they name the device) before
running F3 arms.

**1. A/B/A arms on the 404k coding fixture** (cold prime `six_streams.py --seed 26611502719397 --input 404000 --output
128`; `long_decode.py --histories …/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2`;
C1 404k `--clients 1 --rounds 2`; 25k C1 and C6 `edit_scaling.py --waves 2`):

| Arm | Settings |
|---|---|
| A1 | production (r68c) |
| R | `WW_PEER_OUTPUT_RING=2` |
| M | `WW_MEMINFO_CACHE=1` |
| RM | `WW_PEER_OUTPUT_RING=2 WW_MEMINFO_CACHE=1` |
| A2 | production |

Optional: `R1` = `WW_PEER_OUTPUT_RING=1` (the proof says one slot suffices and saves the second slot's VRAM), and
one light nsys capture of RM (`nsys-light.yml`) to confirm `res_launch` `cudaMalloc`/`cudaFree` ≈ 0 and
`cudaMemGetInfo` ≈ 6–8 per step.

**Gates.**

| Gate | Pass |
|---|---|
| Bit identity | every `rows[*].sha256` in R, M and RM equals A1, A2 and the A1 hashes of the gap report (coding 6×2 + C1), 25k rows identical |
| Speed | `WW_STEP_TIMING` forward ms and `res_launch`/forward host ms down against the mean of A1/A2; report coding C6, C1 and 25k tok/s either way |
| Expert fills | `decode_expert_fills` per committed token ≤ 1.05× the controls (coding and 25k) |
| 25k C6 | within 3 % of the controls' mean |
| VRAM floor | minimum free per phase (`.vram`) not lower than the controls' minimum by more than 1.25 × `peer_output_ring.ring_bytes` per device (pool fit, see above) + 100 MiB noise; no `recovery=exhausted` |
| Ring behaviour | `grows` ≤ 2 × slots per device after warm-up (0 during coding waves), `fallbacks` = 0 in coding, `slot_waits` = 0 (structural), `stale_marks_cleared` = 0, `hits` ≈ collects (~40 per step) |
| Estimator | `queries_skipped` / (`skipped` + `real`) ≥ 0.7 in coding; `max_overestimate_bytes` ≤ 64 MiB |
| Faults | Xid count unchanged, no CUDA error, no `Could not retire`, no fatal line |

Ship order if both pass: RM as the default in `production.env`/Compose (per the leave-on-best-config rule), else
whichever single arm passed.

## Implementation

- `src/moe/peer_ring.rs` (new): config, refusal list, `RingBook` (selection, grow-only sizing, last-reader stream,
  joins), `PeerRing` (buffers, events, `release_idle`), counters and `/metrics` stats. CPU tests: parsing, refusals,
  parity selection and grow-only growth, one slot for 40 layers, oversize fallback, a fake stream/event model
  (same-stream reuse needs no join; a side writer is joined on every reuse; without the join the model detects the
  race), release. Ignored GPU test above.
- `src/moe/meminfo.rs` (new): config, refusals, the per-device `Model` (decide/resync/invalidate), counters and stats.
  CPU tests against a simulated allocator (plain allocations, a slot mempool with a 256 MiB release threshold, and
  untracked allocations): tracked churn exact, an untracked 40 MiB allocation served for exactly `EVERY` checks and
  reported as a 40 MiB overestimate at the periodic resync, every resync trigger, and pool trims/growth followed.
- `src/moe.rs`: `CollectDest`, `collect_dest`, `retire_collect`, `give_back_collect`; the four decode collect sites;
  `DeviceCache::{peer_ring, meminfo}`; `cache_free_bytes` in `capacity()`; invalidation on reclaim and pressure; ring
  release in `release_pressure`; `/metrics` accessors.
- `src/moe/scratch_preflight.rs`: invalidate the estimator after a drain.
- `src/decode_arena.rs`: decode-step counter and `scope_step()`.
- `native/moe.cu`: `ds_moe_peer_unmark_compact`, `ds_peer_ring_join`, `ds_meminfo_sample`.
- `native/release_trace.cuh`: the `ds_meminfo` plain-allocation accounting in the `cudaMalloc`/`cudaFree` wrappers
  (off unless `WW_MEMINFO_CACHE=1`).
- `src/api.rs`: `peer_output_ring` and `meminfo_cache` blocks.
- `docs/engine.md` flag rows; `benchmarks/harness/gen_override.py` + `override.yml` pass the new variables through.
