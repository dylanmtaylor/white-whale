<!-- status: promoted
conclusion: Early route/x staging (`WW_EARLY_STAGING`, N1); promoted in r69.
link: ../../benchmarks/reports/r69-early-staging-fetch-split-20261206.md
-->
# Early route/x staging before the shared expert (`WW_EARLY_STAGING=1`, lever N1, 2026-12-06)

> **Result 2026-12-06 (r69): passed every gate and promoted** (`WW_EARLY_STAGING=1` live on `tp2-r69-20261206`, with `WW_FETCH_SPLIT=1`). Alone: C1 404k +4.7 % (step 27.85 → 26.60 ms), C6 `forward_ms` −1.4 ms, 25k +3.1 %, outputs identical, poison boot clean. nsys: copies end 33 / 22 µs after the top-k (C6 / C1), the owner build's implicit binding is gone, doubt 1 not confirmed (shared expert end +0.5 µs). [Report](../../benchmarks/reports/r69-early-staging-fetch-split-20261206.md)

CPU-only implementation of lever **N1** from the [idle attribution](idle-attribution-2026-12-06.md) (§6 C1 item 3, §8 N1). No GPU, container or harness was touched. Branch `experiment/early-staging` (on `main` + `docs/idle-attribution`). Default off; with the flag unset or `0` the decode MoE entry issues exactly the calls it issued before, in the same order.

## 1. What the ledger found

Per decode layer, after the owner's router top-k (`route_topk_kernel`), the resident path (`forward_resident`) issued:

1. the router read-back start (D2H of the packed routes);
2. the **shared expert** (`w1`, `w3` projections, `shared_swiglu`, `w2`: 46 µs at C1, 71 µs at C6, p50);
3. only then the peer link (`ds_moe_peer_begin`: event `ready` on the owner's legacy stream, the peer's legacy stream waits on it) and the two staging copies `ds_moe_peer_routes` + `ds_moe_peer_stage`, both `cudaMemcpyPeerAsync` on the **peer's legacy (NULL) stream**.

Two costs follow:

- The peer's descriptor build and expert pass wait for the copies, which wait for the shared expert although they do not read its output. Copies end 62 µs (C1) / 98 µs (C6) after the top-k.
- CUPTI shows those peer copies executing on an internal stream of the **source** context. A kernel on the owner's legacy stream issued after them waits for them (legacy default-stream semantics): the owner's own `build_decode_descriptors_fast` binds on the staging copies once per layer, 2.3–2.7 µs (p50) after the copy ends (ledger §1, "Legacy NULL-stream implicit dependencies"; 39.5–39.9 builds per C1 step, 32–33 per C6 step). This matches the old `WW_STAGE_STREAM` finding on the prompt path: "a peer copy on the peer's legacy null stream also held the owner's null stream".

Ledger bound: owner build start −16.7 µs p50 per layer at C1 (≤ 0.91 ms per step), −31 µs at C6 (≤ 1.24 ms per step); the peer gains more (−42 / −55 µs), but both passes have to move for the step to move.

## 2. Mechanism

`WW_EARLY_STAGING=1` changes two things, both in the decode resident MoE entry only:

1. **Order.** `moe_entry_plan` (`src/moe.rs:4651`) returns `[Router, Staging, Shared]` instead of `[Router, Shared, Staging]`. `forward_resident` (`src/moe.rs:3956–4061`) walks the plan; the three arms are the old code blocks, unchanged in content. With a decode-graph entry (`WW_DECODE_GRAPH`, router and shared expert already replayed) the plan is `[Staging]` in both modes, as before.
2. **Stream.** The staging uses the new `ds_moe_peer_stage_decode` (`native/moe.cu:2015`): the same two copies (same sources, destinations, sizes and capacity checks as `ds_moe_peer_routes` + `ds_moe_peer_stage`) on the link's own **non-blocking stage stream** (`PeerEvents::stage_stream`, created through `ds_create_stream`, so it is a tracked reader stream for the pool lifetime fence), ordered only by events:
   - `stage_free` recorded on the peer's legacy stream → the stage stream waits (every earlier peer reader/writer of `p->routes` / `p->staging` is done);
   - `stage_src` recorded on the owner's legacy stream → the stage stream waits (the router top-k wrote `packed`, earlier kernels wrote `x`);
   - routes copy, x copy;
   - `stage_done` recorded on the stage stream → the peer's legacy stream waits (its build and expert pass read the staged bytes).

   No copy is issued on either legacy stream, so neither legacy stream is implicitly held by them: the shared expert and the owner's build no longer queue behind the copies.

The reorder alone (copies still on the peer's legacy stream) is not offered: the copies would then hold the owner's legacy stream and the shared expert would start only after them, moving the dependency instead of removing it (the ledger's "risk" note). The flag therefore takes `0` or `1` only; anything else is a startup error on the first resident layer.

### Stream order, one decode layer (owner P, peer Q)

Before (`WW_EARLY_STAGING` unset):

```
P legacy : route_topk | readback D2H | shared w1 w3 swiglu w2 | rec ready ........(implicit wait on copies)... build_P | experts_P ...
Q legacy :                                                     wait ready | routes copy | x copy | build_Q | experts_Q ...
                                                                            ^^^^^^^^^^^^^^^^^^^^^ executed on P's internal
                                                                            copy stream; P's legacy stream waits for them
```

After (`WW_EARLY_STAGING=1`):

```
P legacy : route_topk | readback D2H | rec ready, rec stage_src | shared w1 w3 swiglu w2 | build_P | experts_P ...
Q stage  :                             wait stage_free, wait stage_src | routes copy | x copy | rec stage_done
Q legacy : rec stage_free | wait ready |                               wait stage_done | build_Q | experts_Q ...
```

The copies (~10–25 µs including the copy-engine start) now overlap the shared expert. `build_Q` can start once the copies land and its host launch arrives; `build_P` depends only on the shared expert (same stream) and its host launch.

Expected (ledger): owner −0.6 / −0.8 ms per step (C1 / C6), conditional on the stage-stream copies not keeping the legacy implicit dependency (§5, doubt 1).

## 3. Exactness

- **Same bytes in.** The copies read `packed` (persistent per-device descriptor storage, written only by `route_topk` earlier on P's legacy stream) and `x` (the FFN input, read-only in this function). Both are final when `stage_src` is recorded (after the top-k on P's legacy stream), exactly as when `ready` was recorded after the shared expert: the shared expert writes neither.
- **The shared expert does not write anything the staging reads.** `shared()` (`src/moe.rs:5423`) runs three `linear_dev` projections into fresh `rt.buffer` outputs plus `ds_moe_shared_swiglu` in place on its own `gate` output. `ds_project` takes `x` as `const float *` (`native/dense.cu:753`) and keeps its scratch in the dense context (`c->partial`, counters), not in `x`. The shared weights (2304 × 5120 = 11.8 M elements) are below the tensor-parallel threshold (`rows × cols ≥ 32 M`, `src/parallel_dense.rs:97`), so the shared expert never runs on, or copies to, the peer. **No overlap between the shared expert's buffers and the staging sources or destinations, so the reorder is valid for both copies.**
- **Same bytes out.** Destinations are the link's persistent `p->routes` and `p->staging` (not pooled), the same pointers the legacy pair returns (asserted in the mock test and in the GPU identity test). The staging block allocates nothing pooled or from the arena (`prepare_peer`, `ensure_resident_scratch`, `desc_storage` are persistent storage), so moving it ahead of the shared expert leaves the shared expert's pool/arena allocations, and every later address, unchanged.
- **Same kernels, same arithmetic order.** No kernel, launch shape or reduction changes; only the host issue order and the stream that carries two copies.
- `WW_MOE_STATS`, `WW_EXPERT_STATS`, `WW_GPU_DISPATCH_VERIFY`, `WW_GPU_DISPATCH_SYNC`: unchanged semantics. The no-wait vetoes are evaluated after the entry as before; the `dispatch_sync` sites keep their labels (they fire in plan order).

### Lifetimes and joins (arena v2)

- `x` is an arena slice under `WW_DECODE_ARENA=2`. Its new reader is the peer's stage stream. The join is the same as for the legacy copy: Q's legacy stream waits `stage_done`, then records `done` in `ds_moe_peer_end` (`native/moe.cu:2081`), and P's legacy stream waits on `done` before `forward_resident` returns (explicit `ds_moe_peer_end` calls at `src/moe.rs:4420`, `:4920`, `:5127`, and `PeerWork::drop` at `src/moe.rs:1151` on every error path). The caller drops `x` only after the return. `WW_EARLY_STAGING` is allow-listed for v2 as `Audited::Either` (`src/decode_arena_v2.rs:134`) with this argument.
- Later overwrites of `packed` (next layer's top-k) are on P's legacy stream after that join.
- Destination growth (`grow_peer_buffer`, `native/moe.cu:1647`) runs `cudaDeviceSynchronize` on both devices, which drains the stage stream.
- A failed copy or event call inside `ds_moe_peer_stage_decode` drains the stage stream before returning (`UnjoinedTransfer`), like the existing transfer-stream copies; the Rust caller's `PeerWork` drop then joins the peer.
- `ds_moe_peer_free` synchronizes and destroys the stage stream on the peer and its events (`native/moe.cu:1946–1950`).
- No new host synchronization on the success path.

## 4. Failure modes

| Mode | Symptom | Guard |
|---|---|---|
| Stage stream not ordered after the router | stale or partial routes on the peer → wrong descriptors, wrong output | `stage_src` recorded on P's legacy stream after the top-k; mock test (`tests/moe_pressure.cu:477`) checks that both copies are issued at a clock ≥ the owner's; GPU identity test writes the sources asynchronously right before staging |
| Stage copy overwrites a buffer the peer still reads (previous layer's build/experts) | corrupted peer expert input | `stage_free` on Q's legacy stream; mock test round 2 (peer readers later than the sources) |
| Peer consumes before the copies land | wrong peer output | Q's legacy stream waits `stage_done`; mock test checks Q's clock ≥ the copies |
| `x` slice reused before the copy read it | arena corruption (silent) | join via `ds_moe_peer_end`; arena allow-list entry; run the A/B X arm once with `WW_DECODE_ARENA_POISON=1` if in doubt |
| Copy error mid-staging | copy running into a buffer after an error return | `UnjoinedTransfer` drains; mock test (`fail_push`) checks one drain and the device restored |
| Legacy implicit dependency survives on the stage stream | no gain: the shared expert starts ~2.5 µs after the copies end instead of after the top-k | nsys gate (§6); see doubt 1 |
| Host issue delay | shared-expert launch now follows ~10–20 µs of staging API calls; if the owner GPU is issue-bound after the top-k it idles | nsys: owner gap between `route_topk` end and the first shared `mx_project` start |
| Invalid flag value | startup error on the first resident layer (`WW_EARLY_STAGING must be 0 or 1`) | `parse_early_staging` unit test |

## 5. Doubts

1. **Does a peer copy on a non-blocking stream of the destination device still implicitly order against the source device's legacy stream?** The ledger attributes the binding to CUPTI running the peer copy on the source context's internal stream. The prompt-path precedent (`WW_STAGE_STREAM=1`, deployed round 30, −0.8 %) indicates that moving the copy to a non-blocking peer stream removed the owner hold there, but nobody measured the per-kernel lag. If the hold survives, the shared expert waits for the copies (~10–25 µs per layer at C1) and the owner gains little. The nsys gate settles it. Fallbacks, in order: issue the copies on a non-blocking stream of the **owner** (source) device; or replace them with a P2P store kernel on a side stream (R4-9 territory).
2. The owner build gain at C6 is bounded by the host: C6 means are host-bound (acquisition, allocator), so expect the p50 gain, not the mean.
3. Allocation-recovery corner case: on a VRAM-pressure layer, `prepare_peer`'s and `desc_storage`'s OOM recovery now runs before the shared expert's `rt.buffer` allocations instead of after. Which slot gets evicted could differ, which affects residency (speed) but not results.
4. The mock harness `tests/run_moe_pressure.sh` did not compile on `main` (`ds_release_trace_exit` undefined: the archive's translation units are built with `-include native/release_trace.cuh` by `build.rs`, the test object was not). Fixed by passing the same `-include` (one line). All existing cases pass again together with the new one.

## 6. A/B plan (2-sample cap)

Arms: **C** = production (`benchmarks/harness/production.env`, image under test), **X** = production + `WW_EARLY_STAGING=1`. Order **C / X / C**, fresh boot per arm, each run two rounds/waves after the warm-up, C6 before C1 on each boot.

0. **Identity first** (GPU agent, both inference GPUs, no server running):
   ```sh
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
     cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
     cuda_early_staging_copies_match_legacy -- --ignored --nocapture
   ```
   Stop if it fails.
1. Workloads per arm (through the harness drivers, `WW_STEP_TIMING=1 WW_MOE_STATS=0`):
   - six-client 404k coding: `tools/long_decode.py --clients 6 --output 768 --rounds 2`;
   - one client 404k: `tools/long_decode.py --clients 1 --output 768 --rounds 2`;
   - 25k C6: `tools/edit_scaling.py --clients 6 --waves 2 --vary 7`.
   X adds `WW_EARLY_STAGING=1` to the run environment (override.yml passes it through; it is in `gen_override.py` EXTRA). Check the boot log for `decode MoE entry: route/x staging before the shared expert, on the link's stage stream (WW_EARLY_STAGING=1)` and that arena v2 stayed enabled.
2. **Gates:**
   - identical `rows[*].sha256` in every arm and workload;
   - expert fills ≤ 1.05× of C;
   - no Xid (kernel log before/after), no fatal line or core;
   - primary metric: C6 404k `forward_ms` per step, expected −0.5 to −0.8 ms beyond the C–C spread; C1 step −0.4 to −0.6 ms; 25k within noise or better. Quote the ±8 % noise band.
3. **nsys gate** (one light-trace boot of X, `nsys-light.yml` with `WW_NVTX=1`, C6 404k as in GB/E0, plus one C1 capture), analysed with
   ```sh
   python3 benchmarks/harness/analysis/nsys_idle_ledger.py /tmp/X.sqlite --layers --top 16 --json X.idle-ledger.json
   ```
   against `GB-c6` / `GB-c1`:
   - the peer's **res_acquire** idle ("waiting for routes and inputs before its experts", 7.42 / 8.18 ms per GPU per C6 step, 2.70 / 2.84 at C1) shrinks;
   - MoE entry per layer: "staging copies end" moves below "shared expert end" (C1 61.9 → ~15–25 µs; C6 97.5 → ~20–30 µs), "owner/peer start gain if staged early" → ~0;
   - validation line "legacy-stream implicit dependency binding N kernels per step" drops from ~33–40 to ~0 for the builds; **if instead the shared expert's first kernel now binds on the staging copies** (`LEDGER_DEBUG` on the moe_entry phase, start lag ~2.5 µs after the copy), doubt 1 is confirmed and the stream fallback is the next step;
   - critical path: owner moe_entry hops/copies (C1 0.44 + 0.14, C6 0.28 + 0.37) shrink.
4. **Promotion rule:** C6 better beyond the C–C spread, C1 and 25k flat or better, all gates green. Then production.env + compose env, per the usual flow (not part of this branch).

## 7. Tests run (CPU only)

- `CUDA_VISIBLE_DEVICES= cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: **231 passed, 0 failed, 67 ignored** (new: `early_staging_parses_its_values_and_rejects_others`, `early_staging_moves_only_the_staging_ahead_of_the_shared_expert`; ignored GPU test `cuda_early_staging_copies_match_legacy` compiles). The arena allow-list test now covers `WW_EARLY_STAGING` (`2` and `yes` refuse v2).
- `env -u SHELLOPTS bash tests/run_moe_pressure.sh <target>/out/libds4.a` (mocked CUDA runtime, no device opened): all cases pass, including the new `early-staging` case. A deliberately wrong assertion in the new case aborted the harness (negative control).

## 8. REVIEW-CHECKLIST (self-audit)

- [x] Default path unchanged: plan `[Router, Shared, Staging]` (`src/moe.rs:4651–4658`); the arms at `src/moe.rs:3964–4057` are the old blocks, the legacy calls `ds_moe_peer_routes` / `ds_moe_peer_stage` are still issued in the old order when the flag is off (`src/moe.rs:3999–4003`, `:4030–4041`).
- [x] Sources final before the copies: `stage_src` recorded on the owner's legacy stream inside the staging call, which is issued after the top-k (`native/moe.cu:2035`).
- [x] Destination readers done: `stage_free` recorded on the peer's legacy stream, waited by the stage stream (`native/moe.cu:2031–2032`).
- [x] Peer consumers wait: `stage_done` (`native/moe.cu:2043–2044`).
- [x] No copy on a legacy stream in the new path (`native/moe.cu:2041–2042`; mock test `tests/moe_pressure.cu:497–513`).
- [x] Capacity checks identical to the legacy pair, before anything is issued (`native/moe.cu:2021`; mock test `:514–521`).
- [x] Error drains: `UnjoinedTransfer` (`native/moe.cu:2040`; mock test `:522–528`).
- [x] Destinations persistent, not pooled: `p->routes`, `p->staging` (`native/moe.cu:2041–2042`, growth `:1647`).
- [x] Shared expert writes nothing the copies read (`src/moe.rs:5423`, `native/dense.cu:753`, `src/parallel_dense.rs:97`).
- [x] Arena v2 audit entry (`src/decode_arena_v2.rs:129–134`); join at `ds_moe_peer_end` (`native/moe.cu:2081`) and `PeerWork::drop` (`src/moe.rs:1151`).
- [x] Stage stream torn down in `ds_moe_peer_free` (`native/moe.cu:1946–1950`); created through `ds_create_stream` (tracked, `native/pool_lifetime.cuh:92`).
- [x] No new host sync on the success path; no new pooled allocation.
- [x] `WW_MOE_STATS` / no-wait vetoes untouched (evaluated after the entry as before).
- [x] Flag in `gen_override.py` EXTRA, `override.yml` regenerated by the script; `docs/engine.md` row.
- [x] `git diff --cached | grep -n 'sk-'`: no secrets.
