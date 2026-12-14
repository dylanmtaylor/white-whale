<!-- status: rejected
conclusion: Session AD (2026-12-13, section 10): GPU gates 1-4 pass (premise, padding -0.0 us, identity with forced misses incl. hop, 12-minute forced-eviction stress), but every host-served route costs ~1.0-1.2 ms (the in-pass PCIe read of the expert): planning C1 T = 1 step +3.88 / +4.07 ms (seeds 1000 / 20261210), C6 404k +34 ms, C1 404k +7.5 ms per step; rejected, kept off. Before: Built, not measured (branch feature/resident-dispatch, CPU only). WW_RESIDENT_DISPATCH=1 (runtime, idle-only, default off) removes the per-layer route read-back from the decode critical path: the host enqueues the router, both builders, both expert passes, a P2P peer gather and the finish without waiting; the builder decides residency on the device from the slot table and serves a missing expert from its pinned cold-plan copy over PCIe in the same pass (unified addressing), so every route is computed by the same kernels from the same bytes (bit-exact by construction). The host reads each layer's mapped report later for the LFU touches and starts a promotion per host-served expert. Blocking host round trips per planning step 52 -> 12. Replay of session Z's NT2 (GPU_SCALE 0.825 / 0.92): -0.31 / -0.48 ms alone and -0.70 / -0.83 on top of the fusion groups at zero device cost, -0.25 / -0.40 and -0.59 / -0.69 at 2 us per expert projection (the upper-bound grid). CPU evidence: builder model = waiting plan (4,500 cases), source identity with the fast builder, LFU bookkeeping identical when resident, 438 existing kernels SASS-identical; engine cargo test 790 passed. Left: the GPU tests (UVA premise, kernel identity, padding cost, end-to-end with forced misses), then the held bracket.
link: ../../benchmarks/harness/plans/resident-dispatch.md
-->
# Resident dispatch: the decode MoE layer without the route read-back (2026-12-13)

Design, identity argument and build record of step 9 of the planning-gap round 2 ("optimistic resident dispatch"),
for whoever runs its [GPU plan](../../benchmarks/harness/plans/resident-dispatch.md) or reviews the branch.
Background: [round-2 note §2.5 and §3(c)](planning-gap-round2-2026-12-13.md#c-route-read-back-elimination-for-miss-free-layers),
the [decode-graph note](decode-graph-50k-2026-12-12.md) and the r68 F2 / F2b entries of the
[ledger](../../benchmarks/experiment-ledger.md).

**Built, not measured.** Branch `feature/resident-dispatch` from `main` `bccab1e8`; no GPU used.

## 0. Answer first

| | Today (waiting path) | `WW_RESIDENT_DISPATCH=1` |
|---|---|---|
| Host waits per decode layer | 1: `res_wait` (`cudaEventSynchronize` on the routes) | 0 |
| Who decides residency | the host, after the read-back (`acquire_routed`) | the builder kernel, from the device slot table |
| A routed expert without a slot | the host uploads it (fetch stream), then a late pass computes it | the same expert pass reads it from its pinned cold-plan copy over PCIe |
| LFU touches, uploads into the cache | before the layer's kernels | later, from a mapped per-layer report (no CUDA call); misses become promotions |
| Blocking host round trips per planning step | ~52 (+14 trivial) | ~12 (+14 trivial) |
| Output | — | bit-identical by construction (same kernels, rows, order and bytes) |

**Modelled** (replay of session Z's NT2 capture, planning C1 T = 1; [raw](../../benchmarks/results/agents/resident-dispatch-20261213/)):

| Device-side cost per expert projection (`R_EXPERT_US`) | 0 | 1 µs | 2 µs | 4 µs |
|---|---:|---:|---:|---:|
| Alone (`PR` − `P`), `GPU_SCALE` 0.825 / 0.92 | −0.31 / −0.48 | −0.28 / −0.44 | −0.25 / −0.40 | −0.20 / −0.31 |
| On top of the fusion groups (`PGR` − `PG`) | −0.70 / −0.83 | −0.65 / −0.76 | −0.59 / −0.69 | −0.47 / −0.55 |
| Fusion groups + dispatch against today (`PGR` − `P`) | −1.49 / −1.23 | −1.44 / −1.16 | −1.38 / −1.09 | −1.26 / −0.95 |

ms per step. The device-side cost is the upper-bound grid (§5.1); the GPU plan measures it first.

## 1. The layer today (production flags)

Per decode layer, on the owner (primary) and the peer (`forward_resident`, src/moe.rs):

| # | Host | Owner stream | Peer stream |
|---:|---|---|---|
| 1 | launch | router GEMV, top-k into the packed routes; D2H copy of the routes + event | |
| 2 | launch | shared expert | |
| 3 | launch | staging push (hop fusion) | staging poller |
| 4 | **waits** for the route event (`res_wait`) | | |
| 5 | parses the routes, LFU-touches every routed expert, uploads misses (fetch stream), table updates | | |
| 6 | launch | builder (device slot table), expert pass at the host's exact job count | builder, expert pass |
| 7 | launch (miss layers) | fetch join, late builder, late pass | the same |
| 8 | launch | collect (hop fusion: poller + scatter), finish | push of the peer rows |

Step 4 resets the host's lead every layer: at ~50k the host issues the next layer's attention only after the GPU
has reached this layer's router ([round-2 §2.2](planning-gap-round2-2026-12-13.md#22-per-layer--40): < 10 µs of
lead in 71 % of layer-steps). Removing it at zero device cost is `PR`: −0.31 to −0.48 ms
([session Z](../../benchmarks/reports/session-z-20261213.md)).

## 2. The dispatched layer

| # | Host | Owner stream | Peer stream |
|---:|---|---|---|
| 1 | launch (no read-back copy) | router, top-k | |
| 2 | launch | shared expert | |
| 3 | launch | staging push | staging poller |
| 4 | reads earlier layers' published reports (mapped memory); lands finished promotions | in-stream table writes of landed promotions | the same |
| 5 | launch | `build_decode_descriptors_dispatch`: residency from the slot table, missing experts from the cold table; counts and the report | the same (staged rows, destinations) |
| 6 | launch | expert pass at the upper-bound grid | expert pass at the upper-bound grid |
| 7 | launch | waits the peer's `done` event; `gather_peer_dev_n` reads the peer's rows in place (P2P); finish | |

The host never waits. Later (step 4 of a later layer, or any waiting layer) it does this layer's bookkeeping from
its report: the waiting path's touches for every routed expert (same experts, order and clock), and for each expert
that was served from host memory a promotion: a copy into a slot on the promotion stream, ordered after all queued
work, landed by a later layer.

- **What moves:** a layer's touches can now come after a later layer's KV reservations or a draft layer's acquires,
  and a miss becomes resident a few layers later than today's synchronous upload. Residency only: no output bit
  depends on it (§4); the bracket's fill gate (G5) watches the miss rate.

### 2.1 What runs where

| Piece | Where | New |
|---|---|---|
| Residency decision | builder, thread e = expert e: `slots[e] != 0` ? slot : `cold[e]` (0 = neither: left out, counted) | the cold branch, `counts[3]`, the report |
| Cold-copy table | per device, `EXPERT_KEYS` pointers in the slot table's indexing, built once at boot from the cold plan | `ds_dispatch_cold_table` |
| Report | per device, a ring of 64 reports in mapped pinned memory: sequence word (stored last after `__threadfence_system`), missing, cold routes, the routed experts (owner only) | `ds_dispatch_ring` |
| Expert pass | `ds_moe_run_resident` (the no-wait path's padded grid) | none |
| Peer rows | `gather_peer_dev_n`: rows `r < counts[0]` of the peer's compact output to `weighted[dest[r]]`, float4 P2P reads | new kernel |
| Bookkeeping | `dispatch::drain` / `bookkeeping` (src/moe/dispatch.rs) | new |

## 3. Host round trips per planning step

From [round-2 §2.5](planning-gap-round2-2026-12-13.md#25-host-round-trips-per-step-blocking):

| Round trip | Today | Dispatch |
|---|---:|---:|
| Route read-back (`res_wait`) | 40 | 0 |
| Drafter route read-backs (draft layers keep the waiting path) | 3 | 3 |
| Select: draft ids, confidence logits | 2 | 2 |
| Commit / verify read-back | 1 | 1 |
| T = 1 draft-id read-back | 1 | 1 |
| Layer-19 hand-off | 2 | 2 |
| Engram unpack | 2 | 2 |
| Report waits (ring full: more than 63 unread layers) | — | 0 in a step (40 layers; the next step reads them) |
| **Total** (+ ~14 trivial event syncs) | **~52** | **~12** |

## 4. Identity argument

The layer's output is `finish(weighted, shared)`: the K rank slots of each token summed in rank order, plus the
shared expert. Every rank slot holds one route's row: `rotate_output` writes the owner's rows, the gather the peer's.

1. **Every route is computed exactly once.** The builder counts each expert's routes on its side (the fast
   builder's statements); an expert with a slot or a cold copy keeps all of them; one with neither is left out and
   counted, and the host fails the step on a non-zero count (§6). Coverage is checked before a layer is dispatched.
2. **Same rows, jobs and outputs.** The dispatch builder is the fast builder plus marked lines (test
   `dispatch_builder_is_the_fast_builder_plus_marked_lines`): expert-major, token-ascending rows, rank = the token's
   experts with a lower index, f16-rounded weights, jobs of 16 rows. Its descriptors equal the waiting path's plan
   after its acquires with only the pointer of a cold-served expert changed
   (`dispatch_builder_decides_residency_like_the_waiting_path`, 4,500 cases).
3. **Same bytes.** A slot is filled from the cold copy (`ds_moe_copy_h2d_async` / `ds_promote_copy`, a straight
   copy of `SLOT_BYTES`) or from the checkpoint parts, which the cold plan validated against the same tensors when it
   loaded. The kernel reads the bytes through `job.expert`; the address space is not visible to the arithmetic.
4. **Same kernels and order.** `project_tile_at` computes a row from its input row, its expert's tiles and its K
   split only; the row's place in a job and the grid do not enter (padded jobs exit before any tile; `launch_fused`'s
   comment on the fitted grid). The split-K partials are summed in split order by the same `prepare_down` /
   `rotate_output`.
5. **Same collect.** The gather copies the peer's row r to `dest[r]`: the values the copy plus `scatter_peer_dev`
   write. Fused-collect and event-collect layers already produce the same `weighted`.
6. **Same finish.** Unchanged.

The waiting path's fetch split (resident experts first, the fetched ones in a late pass) relies on points 2–4
already.

### 4.1 Residency consistency without a generation counter

A descriptor holds a slot address the builder read from the table at its stream position. It stays valid if
nothing rewrites that slot's memory before the pass reads it, and the table only names a slot whose bytes are the
named expert's. Every writer is stream-ordered on the slot's device:

| Writer | Ordering | Hazard for a queued dispatched layer |
|---|---|---|
| Table entry cleared (eviction) | `ds_slot_table_set` on the legacy stream | builders queued earlier still saw the old entry, and their pass precedes any refill (next rows) |
| Evicted slot refilled in place by a promotion | `ds_promote_copy`: the promotion stream waits for an event recorded after all queued work | none: the refill runs after every queued pass |
| Refilled by a waiting-path miss | `ds_moe_copy_h2d_async` (legacy stream) or `ds_fetch_copy_h2d` (fetch stream forked after all queued work) | none |
| `WW_FETCH_EARLY` copy | after the layer-start mark, which follows every earlier layer's pass | none |
| Slot freed | `ds_slot_free` fences the free against every stream | none |
| Landed promotion published | in-stream table write once its copy has completed | none |
| Prompt-lane pair (`WW_PROMPT_LANES=2`) | two lanes write one table | declined |

So the stream order is the generation: a builder sees exactly the table state that the slots hold when its pass
runs. Pinned (hot) slots and cold copies never change after boot.

## 5. What the device pays

### 5.1 The upper-bound grid

The host no longer knows the job count when it launches the pass, so the grid is `batch × K` jobs per device (the
no-wait path's bound); padded jobs exit after loading their descriptor. At planning C1 (~3.4 rows, ~8 real jobs per
device against a bound of ~20) that is ~14,600 empty CTAs per device per layer (gate/up 36 × 16 per job, down
80 × 8 per job).

- Estimate (untested): if all of F2b's ~50 µs per layer at 404k C6 (builders included, not traced) came from its
  padded CTAs (~240k per device at ~44 rows, estimated), an empty CTA costs at most ~0.2 ns of grid time: ≤ 3 µs per
  device per layer here, partly hidden behind the real CTAs. `R_EXPERT_US` ~1–2 µs is the central guess.
- Measure first: `cuda_resident_dispatch_padding_cost` (plan step 1) times the padded against the fitted grid.
- If it is above ~2 µs per projection: launch the pass from a device-side launcher with the exact grid (dynamic
  parallelism; needs relocatable device code, which changes every kernel of the unit, so a separate unit), not built.

### 5.2 Misses read over PCIe

A cold-served expert's tiles are read by its CTAs from pinned host memory (~12.7 MiB per expert, 2/3 in the gate/up
projection, 1/3 in the down projection). Today the copy engine moves the same bytes in ~235 µs on the fetch stream
while the first pass runs, then a late pass computes the rows.

- Estimate (untested): SM-issued 96-byte reads reach 40–55 GB/s on PCIe 5 x16, so a miss layer takes +0 to +95 µs
  more than today. At 3.4 uploads per step (session Z), +0 to +0.3 ms per step in the worst case.
- A promotion then copies the expert again (copy engine, off the path); it competes for the link with a later miss.
- The plan's miss-heavy arm measures it; the kill rule covers it.

### 5.3 The rest

| Item | Change |
|---|---|
| Builder | 1,224 → 1,416 instructions (counted on the SASS; +1 load of `cold[e]`, the report stores, one `MEMBAR.SYS`) |
| Collect | the fused collect (push, poller, scatter) becomes an event pair plus one gather kernel (P2P reads of the real rows only) |
| Host per layer | the read-back copy, event and wait go; the report read and the bookkeeping (~16 touches) move later; `capacity()` may run `cudaFree` (an implicit device sync) when a promotion needs a slot: host lead lost, no deadlock |

## 6. Failure modes

| Mode | Handling |
|---|---|
| A route with neither slot nor cold copy | impossible on a covered layer (every expert pinned on its device or in the cold plan); otherwise the device leaves it out, the report counts it, the host fails the step (`resident_dispatch_unserved_routes`) |
| A stale table | impossible by §4.1; prompt lanes declined |
| A miss discovered late | none: the device decides at build time and serves it in the same pass; the host only learns of it afterwards for the promotion |
| A device that cannot read pinned host memory through its address | the CUDA runtime maps every `cudaHostAlloc` allocation into every unified-addressing device at its host address, whatever the flags (Runtime API, "Unified Addressing"; `ds_cold_alloc`'s "not mapped" comment predates this path). Checked at boot for every cold copy (`cudaPointerGetAttributes`); otherwise the path is not prepared and every layer declines |
| Report ring full | the host waits for the oldest report; the GPU always gets there (no kernel waits for the host), with a 60 s error bound |
| Flag switched off with unread reports | the next layer of either path reads them |
| An error after the builders | the step fails as any CUDA error does; unread reports stay in the ring |

## 7. Alternatives considered

| Design | Verdict |
|---|---|
| Speculative pass on the previous step's routes | not exact without verifying the routes, and verifying is the read-back: rejected |
| §3(c)'s late pass spinning on a host-written job count | every blocking host call (attention syncs, the layer-19 hand-off, `cudaFree`) can deadlock against a spinning pass, and the host still reads every layer's routes before it can release it: rejected |
| F2b (`WW_RESIDENT_NOWAIT`) | moves the wait to a counts mirror every layer; +2.0 ms at 404k: superseded here (no wait at all) |
| Copy misses into spare slots on the device | needs reserved VRAM (1.0–1.2 GiB free at planning contexts, session AA) and an overflow path: not built |
| Exact grids from a device-side launcher | the padded grid's cost first (§5.1) |

## 8. Built (2026-12-13)

| Piece | Where |
|---|---|
| `WW_RESIDENT_DISPATCH=0\|1` | runtime through `/admin/flags`, idle-only until the GPU identity tests pass, default off; read per decode layer; `CONFIGURATION.md`, harness override, TP2 profile pass-through |
| Decision, bookkeeping, layer | src/moe/dispatch.rs (`decide`, `drain`, `bookkeeping`, `layer`); three hooks in `forward_resident` |
| Kernels | native/moe.cu: `build_decode_descriptors_dispatch`, `gather_peer_dev_n`, the ring, the cold table, the mapping check, the preload |
| Boot | `dispatch::init` after the hot set: cold tables, rings, kernels, peer access both ways; a failure only leaves the path unprepared |
| `/metrics` | `decode_moe.resident_dispatch_*`: layers, miss layers and routes, promotions, unserved routes, blocking drains, declines by reason ([API.md](../../API.md#metrics)) |
| Declines | decode-graph recording or entry; draft layers, expert stats, `WW_MOE_STATS`, dispatch verify, prefetch, the lookahead probe, CPU experts, expert balance with a plan, prompt lanes; > 384 routes; an uncovered layer |
| Arena v2 | allow-listed (`Either`): the same slices on the same streams; the gather reads only persistent peer buffers |

**Exactness evidence (CPU):**

| Test | What |
|---|---|
| `dispatch_builder_decides_residency_like_the_waiting_path` | a statement-by-statement model of both builders over 4,500 cases (1–9 tokens, parity −1 / 0 / 1 staged, residency 0 / 70 / 100 %, cold coverage 0 / 90 / 100 % of the rest): descriptors = the waiting plan with the cold pointer; missing and cold counts exact; = the fast builder on the acquired table |
| `dispatch_builder_is_the_fast_builder_plus_marked_lines` | the kernel source minus its 18 `// dispatch` lines equals the fast builder minus its 5 replaced lines |
| `bookkeeping_matches_the_waiting_touches` | 3,000 resident layers: clock, stamps, LFU counts and eviction order equal to the waiting path's touches; misses go to `promote` after the touches, ascending, guarded by the group start |
| `promotions_never_evict_the_layer_they_serve` | 4,000 layers with misses: no victim among the layer's experts or the pinned set; every missed expert resident afterwards |
| report, sequence, decision tests | the native layout, sequence 0 never issued, an older report never read as new, the decline order |
| SASS (`tools/sass_diff.py --base origin/main`) | all 438 existing functions of the six units byte-identical; 3 new ([sass_diff.txt](../../benchmarks/results/agents/resident-dispatch-20261213/sass_diff.txt)) |
| `resident_dispatch_switches_at_runtime_on_an_idle_engine` | runtime value = boot parse, 409 with sessions, reset, 400 on invalid values |

**Tests run (2026-12-13, no GPU):**

| Suite | Result |
|---|---|
| Engine `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (host lock) | 790 passed, 127 ignored; integration 6 + 14 passed ([cargo-test.txt](../../benchmarks/results/agents/resident-dispatch-20261213/cargo-test.txt)) |
| of which new | the 8 CPU tests of `moe::dispatch::tests` above, `resident_dispatch_switches_at_runtime_on_an_idle_engine`; 3 GPU tests ignored; the extended PDL static check, arena allow-list and flag-registry tests |
| `python3 -m unittest discover -s tests -p 'test_*.py'` | 371 OK (5 skipped) |
| Docs checks (`check_links`, `check_names`, `gen_configuration --check`, `gen_notes_index --check`) | clean |

**GPU tests (written, not run):** `cuda_resident_dispatch_kernels` (the unified-addressing premise, the pass with
cold-served experts bit-identical to an all-VRAM pass, PDL off / on, the left-out branch, the gather),
`cuda_resident_dispatch_padding_cost` (the §5.1 cost), `cuda_resident_dispatch_identity` (end to end, arms off / on /
on with forced misses / off with forced misses / on with every fusion group / off). Commands:
[tools/test_gpu.sh](../../tools/test_gpu.sh), resident dispatch section.

**What is left:** the GPU tests, then the [plan](../../benchmarks/harness/plans/resident-dispatch.md)'s held bracket.

## 9. Review corrections (2026-12-13)

From the [review](resident-dispatch-2026-12-13-review.md) (fixes on `review/resident-dispatch-fixes`). The sections
above stay as built; these rows correct or extend them.

| Where | Correction |
|---|---|
| §4.1, "Slot freed" | `ds_slot_free` fences every stream only with the pooled transients or inside a prompt-lane pair. Production (`WW_SLOT_ASYNC_ALLOC=1`) frees with `cudaFreeAsync` on the device's legacy stream; without it `cudaFree` syncs the device. Both follow every queued dispatched reader, which all run on that stream. Same for the frees of `capacity()`, allocation recovery and `reserve` |
| §6, new failure mode | A promotion was landed only by a dispatched layer. A key acquired on another path while its copy ran got a second slot (review H1). `acquire_for_group` now lands it first (stream wait on the copy) |
| §6, report ring | Full when the oldest unread report is 63 sequence numbers back, not when 63 are queued: a layer that failed after taking its number left a gap (review L1) |
| §8, declines | Also declined: `WW_HOMES_THREADS=1` and `WW_DECODE_PIPELINE=1` (one issuing thread per device, as `WW_FETCH_EARLY`) |
| §8, `WW_FETCH_EARLY` | A dispatched layer no longer records the layer-start mark or counts in `fetch_early_layers` |
| §8, GPU identity test | Adds an arm on with forced misses and `WW_DECODE_FUSE=hop` (production). Checks the host residency map after every arm (`residency_consistent_for_test`) |

## 10. Measured: rejected (2026-12-13, [session AD](../../benchmarks/reports/session-ad-20261213.md#7-resident-dispatch-ww_resident_dispatch-round-2-item-9-in-the-reviews-gate-order))

On `white-whale:4c1fe9e` (this branch merged with the review fixes).

| Step | Result |
|---|---|
| Premise (`cuda_resident_dispatch_kernels`) | pass on both devices |
| Padding cost | −0.0 µs per pass at 3 tokens, parity 0 (+0.5 to +2.7 µs at 2–9 tokens, +5.0 µs at 1) |
| Identity (`cuda_resident_dispatch_identity`, `WW_TEST_PDL_TOKENS=2400`) | every arm equal, forced misses incl. `WW_DECODE_FUSE=hop`; residency map consistent |
| 12-minute C6 stress, `WW_MOE_CACHE_GIB=70`, two idle flips | unserved 0, no `missing LRU slot`, no growth past budget, every wave = the r82 digests |
| Planning C1 T = 1, `DH` (dispatch + production hop) against the control average | +3.88 / +4.07 ms (seeds 1000 / 20261210) per step, identical texts |
| Guards (harness arms `C A C`) | C6 404k step 41.1 → 75.4 ms, C1 404k 18.8 → 26.4 ms, `plan1` 194.8 → 150.9 tok/s |

- **Cause: the miss read, not the padding or the host.** Δ step / host-served routes per step is 1.0–1.2 ms in
  every regime (C6 29.5 routes, C1 6.1, planning 3.9–4.6). §5.2 estimated +0 to +95 µs per miss *layer*; the expert
  pass reading a 12.7 MiB expert from pinned host memory runs at about 12 GB/s, and the waiting path's copy-engine
  upload hid that time. The C6 step's host wait (`finish`) grew +33 ms per step, the enqueue only +7 ms.
- **What did work:** the route read-back is gone (blocking drains 0) and expert-cache misses per step fell
  (3.72 / 3.74 against 3.90 / 3.92, promotions instead of uploads). The ~4 host-served routes per planning step outweigh the
  modelled −0.31 to −0.48 ms by ~4 ms.
- **Reopen trigger:** a miss path that keeps the expert off the in-pass PCIe read (an upload into a slot on the copy
  engine before the pass, or a host-served route count near zero at the target context); measure the per-route cost
  first (target ≤ 0.05 ms).
