<!-- status: measured
conclusion: After r71: owner-attention gaps, the step tail and the collect router/shared rise, sized from traces.
link: ../../benchmarks/reports/r71-collect-rows-20261206.md
-->
# C1 next levers after r71: owner-attention gaps, the step tail, the collect "router/shared" rise (2026-12-06)

CPU-only analysis and design. No GPU, container or harness was touched. Branch `docs/c1-next-levers` from `main` `fae6d6b` (production r71: C1 404k 23.03 ms per step, 275 tok/s; C6 `forward_ms` 53.76).

**Inputs.** The r71 report ([r71-collect-rows](../../benchmarks/reports/r71-collect-rows-20261206.md)) and its ledgers in `benchmarks/results/agents/r71-20261206/`. The read-only SQLite exports in `/tmp/r71-nsys` (`GCC-c1` = C1-only control, `GX1C-c1` = C1-only collect, `GX1-c6` = C6 collect). [Idle attribution](idle-attribution-2026-12-06.md), [C1 levers](c1-levers-2026-12-06.md), [R4-9 §10.12](r4-9-hop-fusion-2026-12-06.md), [F9 stage B/C](decode-graph-stage-bc-2026-12-06.md), [drafter host time](drafter-host-time-2026-12-05.md). Code: `src/attention.rs`, `src/moe.rs`, `src/draft.rs`, `native/{attention,dense,moe,hop,sample}.cu`.

**Tools (committed on this branch).**

- `benchmarks/harness/analysis/nsys_idle_ledger.py --pairs`, a new section, default output unchanged:
  - on-path back-to-back gaps keyed by (waiter phase, producer → waiter, dependency type, stream switch, launch state);
  - the same keys for per-GPU idle;
  - on-path host time by layer;
  - whole-step kernel time by (device, phase, name), which separates "a kernel got slower" from "the path moved onto it".
- `benchmarks/harness/analysis/nsys_c1_next.py`, new:
  - `tail`: the step tail split into five sub-phases, with busy time, both-idle time, kernels, host API and both-idle gaps;
  - `balance`: per layer, which side of the collect hop is late, with a per-layer max model of chain shortening, and the host-gated part of the gaps on the MoE chain.
- Outputs: `benchmarks/results/agents/c1-next-levers-20261206/{GCC-c1,GX1C-c1,GX1-c6}.{idle-ledger-pairs,c1-next}.{txt,json}`.

All figures below are traced (light nsys, ms or µs per step). The traced C1-only step is 24.73 ms; the untraced r71 step is 23.03 ms.

## 0. Answers in brief

1. **The owner-attention gaps.**
   - **They are not ~20 gaps of 20 µs.** The ledger counts one "occurrence" per (layer, step) block (`nsys_idle_ledger.py:642`). So "20.2 per step × 19.9 µs" means about 20 µs per owner layer, made of 12–15 small gaps.
   - **They are device-side, not host-side.** Every on-path gap in owner attention has its launch already issued (`launch issued`, 0 µs launch-API lateness). The host runs ~140 µs ahead there. All gaps are on the same stream: there is no stream switch, no `cudaMemGetInfo` and no allocator call between the kernels.
   - **The cause is copies on the legacy stream.** Each owner layer puts three small pinned H2D uploads on the legacy stream between its kernels: rotary angles, `FastTok` descriptors and window-ring pairs. Each one costs a kernel → copy-engine → kernel transition of 3–6 µs. **That is 0.418 of the 1.43 ms of on-path back-to-back time at C1 (0.61 at C6).**
   - **The fix is lever L1.** Upload these from a per-step device slab through a non-blocking copy stream. It is exact. Expected **−0.30 to −0.40 ms at C1** and −0.4 to −0.6 at C6.
   - **The rest is not this lever's.** The route read-back D2H on the legacy stream between `route_topk` and the shared expert accounts for 0.28 ms, and it is mostly not real at C1 (Q3). The kernel → kernel launch latency of 0.2–0.4 µs per pair accounts for ~0.35 ms; it is inherent and only graphs or fusion remove it. F9's −0.33 ms is stale: hop fusion and the HC side stream both refuse graphs.
2. **The step tail is 2.33 ms per C1 step** (traced, layer-39 `finish` → next `gather_embed`). Device 1 is busy 1.91 ms of it, device 0 0.69 ms (plus 0.54 ms of spinning poller), and **both GPUs are idle 0.36 ms**.
   - **The 1.62 ms drafter forward dominates.** Its pieces: drafter `mx_project` 0.55 on device 1 + 0.36 on device 0, the expert `project` 0.28, `attend` 0.15.
   - **The head is next**, 0.32 ms: two TP halves of 230–238 µs each, then a **2.3 MB logits P2P copy (41 µs, both GPUs idle)**.
   - **The tail is serial by data dependence.** The drafter needs this step's sampled token. The next step needs the proposals and their confidence truncation (row count).
   - **Bit-exact-safe overlap:**
     - split the argmax across the TP halves (`best()` is associative). This removes the logits copy: −0.04 ms at C1 for the target head, −0.05 more if the drafter head's Markov select can be split; **−0.19 ms at C6**;
     - move position-only next-step uploads into the drafter window (L1 infrastructure).
   - **Not exact-safe:** starting step N+1's layer 0 (or the committed row) before the proposals are on the host. It changes the batch geometry.
3. **The router/shared/staging rise with collect (1.74 → 2.30 ms on the C1 path) is not a slowdown.** Every owner `moe_entry` kernel has the same duration in the control and in collect (`mx_project` 9.95 / 9.84 µs, router `stable_dot` 12.66 / 12.61, `route_topk` 10.62 / 10.58, `shared_swiglu` 1.76 / 1.76). The staging push even got faster (7.34 → 5.38 µs on device 0).
   - **The +0.56 ms is exactly the shared expert** (`mx_project` +0.446, `mx_sum` +0.060, `prepare` +0.031, `shared_swiglu` +0.027) **entering the walked path**. The collect poller sits behind the owner's own `rotate_output`, so the walker now always goes through the owner chain (route_topk → read-back D2H → shared expert → build → owner pass). It books the peer's remaining lateness as "flag wait" (0.89 ms).
   - **Half accounting artefact, half real exposure.** Without the copy-event hop the peer's rows now arrive before the owner finishes in **44 % of C1 layers (29 % at C6), by 34 µs on average: 0.60 ms per step of owner lateness**. So the owner chain is now critical in about half the layers.
   - **Fix:** none for the kernels. The owner chain's real gate in those layers is host issue in `res_acquire`/`res_launch`: `build → rotate_input` is 6.2 µs host-gated per pass, and the peer's `build` waits 10.5 µs for the host after its staging lands. Levers L1b and L4 below.

## 1. Owner-attention back-to-back gaps

### 1.1 What the 1.43 ms is

`--pairs` on GX1C-c1, on-path back-to-back gaps (1.49 ms of launch/back-to-back latency, of which 1.43 is back-to-back), grouped:

| Class | C1 control (GCC) | C1 collect (GX1C) | C6 collect (GX1) | Mechanism |
|---|---:|---:|---:|---|
| **Owner-attention small H2D uploads** (kernel → copy → kernel) | 0.414 | **0.418** | **0.626** | three pinned `cudaMemcpyAsync` per owner layer on the legacy stream (`ds_pinned_h2d`, `native/dense.cu:680`) |
| Route read-back D2H on the legacy stream (`route_topk → D2H → prepare`) | 0.219 | 0.280 | 0.246 | `ds_moe_router_start` queues the D2H on `ds_stream()` (`native/moe.cu:1446`) ahead of the shared expert |
| Kernel → kernel, owner attention (`prepare→mx_project`, `mx_project→mx_sum`, …, 0.2–0.4 µs each, ~10 per layer) | 0.133 | 0.135 | 0.483 | device launch latency on an in-order stream |
| Kernel → kernel around hop kernels (`mx_sum→hop_poll`, `hop_poll→interleave`, `hop_push→prepare`) | 0.109 | 0.118 | 0.126 | same |
| Kernel → kernel, MoE entry / expand / res_* | 0.235 | 0.075 | 0.291 | same |
| Tail (head/drafter) | 0.027 | 0.026 | 0.233 | see §2 |
| pairs < 0.01 ms each (long tail) | 0.48 | 0.42 | 0.68 | mostly kernel → kernel |

Per pair on GX1C-c1 (ms per step, occurrences per step, µs each). All are `same stream` and `launch issued`, with 0.0 µs launch-API lateness:

| Pair (owner attention) | ms | n | µs | Upload site |
|---|---:|---:|---:|---|
| `normalize_rows → small H2D` | 0.141 | 41.6 | 3.4 | rotary angles, `src/attention.rs:2558` (2,048–2,560 B: rows × 64 floats) |
| `small H2D → transform_heads` | 0.069 | 41.6 | 1.7 | same |
| `transform_heads → small H2D` | 0.077 | 32.1 | 2.4 | `FastTok` descriptors, `src/attention.rs:2688` (160–800 B) |
| `chronological_ids → small H2D` | 0.014 | 7.9 | 1.7 | same, on index layers |
| `small H2D → fast_keys_g` | 0.025 | 38.2 | 0.7 | same |
| `fast_pv_g → small H2D` | 0.069 | 38.3 | 1.8 | window-ring pairs, `src/attention.rs:2722` |
| `small H2D → window_rows` | 0.023 | 38.3 | 0.6 | same |
| **sum** | **0.418** | | | rotary 0.210, `FastTok` 0.116, pairs 0.092 |

The upload copies themselves add 0.07 ms on the path ("small H2D" under copies on the path). At C6 the same pairs total 0.61: rotary 0.267, `FastTok` 0.255, pairs 0.088.

**Why a 0.6 µs copy costs 3–6 µs.** A sample owner layer (GX1C-c1, device 0, `fast_keys_g` #1500, `/tmp` timeline):

- `normalize_rows` ends at −10.6 µs; the 2,048 B H2D runs −9.5 to −8.7; `transform_heads` starts at −7.4;
- `transform_heads` ends at −3.4; the 640 B H2D runs −1.0 to −0.6; `fast_keys_g` starts at 0.0.

The host had issued both copies about 138 µs earlier. The host then sits in `res_wait` for 147 µs. Each switch from the SM queue to the copy engine and back is a completion-signal round trip, and an in-order stream pays it twice per upload.

### 1.2 Gap classes and their fixes

| Class (the brief's list) | Present? | Evidence | Fix | Expected C1 / C6 |
|---|---|---|---|---|
| Host launch latency, host behind | **Not in owner attention after layer 0.** Yes at the step start and the layer-20 handoff | 100 % `launch issued` in owner attention. On-path host by layer: layer 0 0.39 ms (`host issue` attn 0.161 + between ranges 0.117 + moe entry 0.087 + `res_acquire` 0.023), layer 19/20 0.13 (sync `cudaMemcpy` 0.028 + wake-up 0.041 + attn issue 0.058), Engram layers 13/14 0.05 | L7 (step-start pre-issue or graph): structural | −0.2 to −0.4 / −0.3 |
| cudaMemcpy/D2H/event between kernels | **Yes, the dominant class** | above | **L1**: per-step device slab + copy stream; **L1b**: route read-back D2H on the copy stream | **−0.30 to −0.40 / −0.4 to −0.6**; L1b −0.02 to −0.08 / −0.05 to −0.15 |
| Stream switch (legacy ↔ TP transfer ↔ HC side) | No (every pair `same stream`) | `--pairs` dependency column | – | – |
| Tiny grid, then a dependent launch | The kernels are small, but this is kernel time, not gap time | `normalize_rows` 1 block per row (2.8–6 µs); `route_topk` 1–2 blocks at **10.6 µs**, on the path every layer (0.405 ms per step) | **L2**: `route_topk` latency fix (exact) | −0 to −0.08 / −0.2 to −0.35 |
| `cudaMemGetInfo` / allocator between kernels | No | 2.3 `cudaMemGetInfo` and 1.8 `cudaMalloc` per step, none inside owner attention (0.07 + 0.02 ms on the path elsewhere) | – | – |
| Kernel → kernel device latency | Yes, inherent (0.2–0.4 µs × ~600 per step) | ~0.35 ms on the path | graphs or fusion only | ≤ −0.15 |

**F9 (−0.33 ms) is stale.** F9 was measured at r68c (26.6 ms). Its stage B/C gain came from two things:

- the rotary and descriptor uploads moved into fixed device tables (part of what L1 does);
- launch latency.

Production cannot run it now:

- hop fusion refuses `WW_DECODE_GRAPH` (sequence numbers are kernel arguments, [R4-9 §5.4](r4-9-hop-fusion-2026-12-06.md));
- the HC side stream is ineligible under graphs ([c1-levers §2.3](c1-levers-2026-12-06.md)).

Reviving graphs needs device-side hop counters plus a graph branch for the HC tail, about 2 weeks. What a graph would add beyond L1 is the kernel → kernel launch latency (≤ 0.15 ms) and the layer-0 host issue (L7).

## 2. The drafter/head tail

### 2.1 Breakdown (GX1C-c1, 103 steps; µs per step; `nsys_c1_next.py tail`)

| Sub-phase | Wall | Dev 0 busy | Dev 1 busy | Both idle |
|---|---:|---:|---:|---:|
| T1 head + sampling (layer-39 `finish` → sample read-back) | 325 | 232 | 260 | **56** |
| T2 host commit + drafter state update (→ drafter `gather_embed`) | 167 | 35 | 92 | **61** |
| T3 drafter forward: 3 MTP stages + drafter head (→ first `markov_parts`) | 1,625 | 961 (536 is spinning `hop_poll`) | 1,383 | **206** |
| T4 drafter select + proposal read-back | 191 | 0 | 173 | 18 |
| T5 plan / `begin_verify` (→ next target `gather_embed`) | 19 | 0 | 0 | 19 |
| **Tail** | **2,326** | 1,228 | 1,909 | **360** |

C6 (GX1-c6): tail 7,998 µs, both idle 1,424. The largest pieces are T2 (454, the per-session commit read-backs) and T3 (547).

**Per kernel:**

- **T1:** head `mx_project` 238 (device 1) / 230 (device 0): the 129,280-row vocabulary GEMV split by TP, near bandwidth. Then:
  - head norm `prepare` 10.4 (9 blocks);
  - hidden P2P to device 0, 184 KB, 4 µs;
  - **logits P2P 2.33–2.59 MB, 41–46 µs, both GPUs idle**;
  - `interleave` 2.0, `score_parts` 4.3, `finish_parts` 1.6;
  - the 36 B D2H, which the host awaits in a synchronous `cudaMemcpy`.
- **T2:** drafter state update for the accepted tokens. Drafter `mx_project` 42 + 33 (TP), `normalize_rows` 30 (one call takes **22 µs** with 8 blocks; the same kernel takes 2.8–6 µs elsewhere; open item), `transform_heads` 7.5, three `store`s. Host: 60 µs of launches, read-backs, the seed upload.
- **T3:** drafter `mx_project` 553 (device 1) + 363 (device 0 TP halves), expert `project` 281, `attend` 154 (3 × 51), `prepare` 97, router `stable_dot` 50, `mx_sum` 40 + 51, `normalize_rows` 26, `transform_heads` 21, `gather_embed` 20. Its both-idle 206 µs:
  - drafter expert misses: 13.3 MB synchronous H2D + `slot_table_set`, 83 + 8 µs per step at 0.2 per step;
  - **the drafter head's 2.33 MB logits P2P before `markov_parts`, 52 µs**;
  - the three drafter router read-back gates (`router_wait`), 28 µs;
  - the seed H2D before the drafter embed, 14 µs.
- **T4:** `markov_parts` 143 (9 positions × 16 µs, sequential by construction), `finish_parts` 20, `confidence` 9, then the synchronous read-back.

### 2.2 What can overlap, and what is exact

| Item | Serial with both GPUs idle? | Overlap / removal | Exact? | C1 / C6 |
|---|---|---|---|---|
| Target logits P2P (2.3 MB; 10.9 MB at C6, 193 µs) + `interleave` | yes (T1 56 µs both-idle) | **L3**: each half runs `score_parts` on its own columns with global ids; ship 8 B × parts (~10 KB); `finish_parts` on device 1 over all parts | **yes**: `best()` (`native/sample.cu:9`) is a total order (value, then smaller id; −1 absorbing), so any partition gives the same winner. Gumbel sampling keys Philox on the global column, so it is identical too | **−0.04 / −0.19** |
| Drafter head logits P2P (2.3 MB) before `markov_parts` | yes (52 µs) | the same split for the Markov select, if `markov_parts` reduces with the same `best` (it takes the embedding and the Markov head as inputs; needs the Markov table on device 0, 66 MB) | yes if it is an argmax over a per-column score (check `native/sample.cu:75`) | −0.05 / −0.1 |
| Drafter expert misses (0.2 per step × 13.3 MB synchronous H2D) | yes (91 µs) | pinning the drafter's experts (`WW_PIN_DRAFTS=owner`) was rejected (C6 target uploads 22 → 34 per pass) | yes (residency only) | −0.08 / – (rejected for C6) |
| Drafter router gates (3 per step: read-back → host top-k → expert launch) | partly (28 µs) | the shared expert is already issued before `router_wait` and covers most of it; GPU routing for the drafter changes proposals on near-ties | output-identical, **not** proposal-identical | −0.03 |
| Drafter expert pass on device 1 only (`project` 281) while device 0 idles | device 0 idle | `WW_EXPERT_PARALLEL_DRAFT=1` splits it (exists, default 0); needs the drafter experts resident on device 0 | yes (same per-expert math, rank-order sum) | −0.1 / ? (VRAM) |
| Commit read-backs per session (T2) | yes (61 µs; **454 at C6**) | batch the per-session sample read-backs in `finish_decode` (listed "not built" in drafter-host-time) | yes | −0.02 / −0.3 |
| T2 `normalize_rows` 22 µs per call | no (one GPU) | find out why (8 blocks, 22 µs against 2.8 elsewhere: width or a cold gamma); exact only with the same reduction tree | – | −0.02 / −0.12 |
| Start step N+1 (layer 0 or the committed row) before the proposals | – | the batch geometry (rows, ids, positions) depends on the proposals and their confidence truncation, and the row count enters split counts | **no** | – |
| Next-step position-only work (rotary table, slab descriptors) during T3/T4 | – | issue it on L1's copy stream while the host would block in the proposal read-back | yes | included in L1 |

The bit-exact-safe total in the tail is ≈ −0.1 ms at C1 (L3 target + drafter split) and ≈ −0.3 to −0.6 at C6 (L3 + batched commit read-backs). The tail's remaining 1.9 ms on device 1 is drafter GPU work. Only kernel work reduces it, or moving drafter work onto device 0, which idles ~0.5 ms of T3.

## 3. The router/shared/staging rise with collect

### 3.1 Same-state comparison (GCC-c1 against GX1C-c1, C1-only boots)

**Whole-step kernel time is unchanged.** This counts every kernel, not only on-path ones (µs each):

| Kernel (owner `moe_entry`) | GCC | GX1C |
|---|---:|---:|
| `mx_project` (shared expert w1/w3/w2) | 9.95 | 9.84 |
| `stable_dot` (router GEMM) | 12.66 | 12.61 |
| `route_topk_kernel` | 10.62 | 10.58 |
| `shared_swiglu` | 1.76 | 1.76 |
| `mx_sum` | 1.20 | 1.20 |
| `prepare` | 0.71 | 0.70 |
| staging `hop_push_kernel` (device 0) | 7.34 | **5.38** |

The router GEMM shows no PCIe-contention slowdown, and the staging push did not wait behind anything: it got faster, because the collect wire copies left the link.

**What moved on the walked path** (`kernels_by_phase_name`, ms per step):

| Item | GCC | GX1C | Δ |
|---|---:|---:|---:|
| owner `moe_entry` `mx_project` | 0.647 | 1.093 | **+0.446** |
| owner `moe_entry` `mx_sum` / `prepare` / `shared_swiglu` | 0.201 | 0.319 | +0.118 |
| owner `res_launch` `project` | 3.292 | 5.231 | +1.939 |
| owner `res_launch` `hop_poll_kernel` (flag wait) | 0 | 0.892 | +0.892 |
| peer `res_launch` `project` | 2.585 | 0 | −2.585 |
| owner `res_acquire` build | 0.087 | 0.148 | +0.061 |

The +0.56 ms on "router/shared/staging" is exactly the shared expert, and the peer's expert pass left the path in exchange.

**Mechanism.** In the control the owner's collect wait was an event wait on the collect *copy*, so the walk went copy → peer pass → staging → `route_topk`, around the owner's shared expert. With the push the owner's legacy stream runs `rotate_output → hop_poll_kernel → scatter_peer`, and the poller's start is bound by the owner's own pass. The walker therefore always traverses the owner chain (`route_topk → read-back D2H → shared expert → build → owner pass`) and books the peer's remaining lateness as the poller span. That part is an accounting artefact (r70 deviation 9 already counts the poller span as kernel time).

### 3.2 Is the owner chain really critical now?

**About half the time** (`nsys_c1_next.py balance`):

- collect poller span on GX1C-c1: p10 1.4, p25 1.5, p50 6.7, p75 37.2, p90 66.0 µs. In **48 %** of layers it is under 5 µs: the flag was already set and the owner is the late side;
- u = owner pass end − peer collect push end: p50 −5.9 µs, **owner late in 44.2 % of layers by 33.8 µs mean (0.60 ms per step)**. At C6 the owner is late in 28.7 % of layers, by 48.4 µs (0.56 ms per step);
- before collect the copy-event hop added ~37 µs (p50 22) on the peer side, which made the peer late almost always. That is why the shared expert was off the path then ([c1-levers §1.2](c1-levers-2026-12-06.md)).

**Verdict: not a slowdown; an artefact of where the walker goes, plus a real exposure** of the owner chain in ~44 % of C1 layers. The kernels need no fix.

**What the exposure is worth** (per-layer max model, ms per step at C1 / C6):

| Shorten by d | owner chain only | peer chain only | both chains |
|---|---:|---:|---:|
| 5 µs | −0.084 / −0.055 | −0.106 / −0.141 | −0.200 / −0.200 |
| 10 µs | −0.159 / −0.106 | −0.204 / −0.277 | −0.400 / −0.400 |

Moving d µs from the owner to the peer always loses (d = 37, the whole shared expert: +0.91 / +1.01). The per-layer oracle gains at most −0.17 / −0.15, which confirms the [c1-levers](c1-levers-2026-12-06.md) rejection of "shared expert on the peer".

**At C1 the MoE chain is host-gated, so GPU-side shortening of the owner chain converts poorly.** Same-stream gaps on the MoE chain, with the part where the launch API returned after the predecessor ended:

- `build → rotate_input`: 7.3 µs, of it **6.2 host-gated** (80.7 per step);
- peer `hop_poll (staging) → build`: 12.4 µs, of it **10.5 host-gated** (39.6 per step);
- owner `mx_sum → build`: 0.6 µs, so the owner build is GPU-gated by a hair.

In the sample layer the host launches the 10 shared-expert kernels at 2.3 µs each. It reaches `res_wait` ~29 µs after `route_topk` ended, though the read-back had landed 1 µs after it; then `res_acquire` takes 12.5 µs. The levers that convert at C1 therefore cut host work between `route_topk` and the expert launches (L4), or make both chains shorter at once (L2, which converts mainly at C6, where the host waits 33.9 ms per step in `res_wait`).

## 4. Ranked levers

Score = expected C1 ms × likelihood / days. All are exact (bit-identical outputs) unless noted.

| # | Lever (flag) | Mechanism | C1 ms (expected) | P | Days | Score | C6 |
|---|---|---|---:|---:|---:|---:|---|
| **1** | **L1 `WW_UPLOAD_STREAM=attn`** | per-step device slab for the rotary table + per-layer `FastTok`/window pairs, written by a non-blocking copy stream; the legacy stream waits an already-completed event (§5) | **−0.30 to −0.40** (ceiling 0.49 = 0.418 pairs + 0.07 copies) | 0.7 | 3 | **0.08** | −0.4 to −0.6 |
| 2 | L1b `WW_UPLOAD_STREAM=attn,route` | the router read-back D2H on the same copy stream, after a `topk_done` event; the shared expert follows `route_topk` directly | −0.02 to −0.08 (7–8 µs on the owner chain, partly absorbed by host gating) | 0.5 | +0.5 | 0.05 | −0.05 to −0.15 |
| 3 | L6 collect push grid | 64 → 128 CTAs for pushes above 256 KB (`native/hop.cu:221` `grid_for`); at C1 a push moves ~400 KB in 11–14 µs (~30 GB/s), on the peer chain in 56 % of layers | −0.03 to −0.06 | 0.4 | 0.5 | 0.03 | ~0 (C6 pushes already ~55 GB/s) |
| 4 | L2 `route_topk` latency | `route_topk_kernel` takes 10.6 µs with 1–2 blocks (one warp per token, 12 dependent global loads per lane inside a data-dependent insertion loop, `native/moe.cu:1376`); preload the 12 logits (and bias) into registers, then run the same insertion in the same order. Needs an ncu look first | −0 to −0.08 (C1 MoE entry host-paced) | 0.5 | 1 | 0.02 | **−0.2 to −0.35** (both chains, GPU-gated) |
| 5 | L3 split argmax (`WW_SPLIT_ARGMAX`) | target head: `score_parts` per TP half on global ids, ship parts instead of logits; then the drafter's Markov select if separable | −0.04 (−0.09 with the drafter) | 0.8 | 1.5 | 0.02 | **−0.19** (+drafter) |
| 6 | L4 MoE-entry host gate | issue the shared expert after the routed build/pass launches, on a side stream (or as one captured 10-node graph without hop kernels): the host reaches `res_wait` ~20 µs earlier, the peer build stops waiting 10.5 µs for the host | −0.1 to −0.2 (peer chain −10 µs: model −0.20) | 0.35 | 4 | 0.013 | ± (owner pass and shared expert contend for bandwidth) |
| 7 | L8 drafter tail | drafter EP split (`WW_EXPERT_PARALLEL_DRAFT=1` with drafter experts on device 0), the 22 µs `normalize_rows`, batched commit read-backs | −0.1 | 0.3 | 3 | 0.01 | −0.3 to −0.5 |
| 8 | L7 step-start host issue | the layer-0 issue after the proposal read-back (0.39 ms on the path) + the layer-20 handoff (0.13): graphs with device-side hop counters, or pre-issue | −0.2 to −0.4 | 0.25 | 10+ | 0.006 | −0.3 |

Also seen, not ranked: one burst of synchronous attention-buffer growth uploads in the C1-only captures. It is 3 × 118 MB + 1 × 236 MB + 1 × 53 MB synchronous H2D and 40 × 130 KB synchronous uploads, all inside one 120 ms window. It amortizes to ~0.19 ms per step in a 100-step capture and is booked as "H2D expert fetch" on the path (the > 4 MB rule). Check whether steady-state production hits it (`WW_LAZY_CAPACITY` growth) before treating it as a lever.

**Recommended order:**

1. L1 (+ L1b as a sub-flag on the same infrastructure);
2. L2 and L3 together (one day each; C6 is the main beneficiary);
3. L6 as a one-line A/B arm;
4. L4 only after an nsys capture of L1 shows the MoE host gate still binding.

**Expected r72 after L1 + L1b + L2 + L3:** C1 ≈ 22.5–22.7 ms (+1.5–2.5 %); C6 `forward_ms` −0.8 to −1.3 ms.

## 5. Top lever: implementation plan for L1 (`WW_UPLOAD_STREAM`)

### 5.1 Flag

| Value | Behaviour |
|---|---|
| unset, empty, `0` | today's path (no stream, no slab, no event) |
| `attn` | the three owner-attention uploads go through the slab |
| `attn,route` | also L1b |

Anything else is a startup error. There is a boot line `upload stream: attn[,route] (slab <n> KiB per GPU, 2 parities)` and `/metrics` counters `upload_stream_copies`, `upload_stream_waits`, `upload_stream_fallbacks`.

### 5.2 Mechanism

**Boot (`native/dense.cu`, next to `ds_pinned_h2d` at `:680`).** Per device:

- a non-blocking stream from `ds_create_stream(&up, cudaStreamNonBlocking)` (a tracked reader stream, as the hop side stream at `native/hop.cu:277`);
- a device slab from `cudaMalloc` (never pooled, freed or arena-managed);
- a pinned host mirror from `cudaHostAlloc`;
- events.

**Layout per parity** (2 parities, i.e. steps alternate):

| Region | Size |
|---|---|
| rotary table, plain and compressed bases | `2 × ROWS_MAX × GRAPH_FREQ_ROW` floats, reusing F9's `attention::graph_freqs` (`src/attention.rs:3103`; tested by `graph_freqs_rows_and_padding`, `:4297`) |
| per layer: `FastTok` region | `SESS_MAX × size_of::<FastTok>()` |
| per layer: window-pair region | `ROWS_MAX × 2` u64 |

Each region is 256-byte aligned. With ROWS_MAX = the hop row bound (48) this is ≈ 0.2 MiB per GPU. A step whose rows or sessions exceed the bound falls back per layer to today's `rt.to_device` and counts `upload_stream_fallbacks`.

**Step start.** The first decode layer of each device (layers 0 and 20), on the host:

1. `cudaEventSynchronize(host_free[parity])`: the copies of two steps ago have read the pinned mirror. This has long completed.
2. Write the rotary table for this step's `(pos, rows)` per span into the mirror.
3. `cudaStreamWaitEvent(up, dev_free[parity])`: write-after-read guard on the device slab. `dev_free[parity]` is recorded on the legacy stream after the device's last attention consumer of that parity (end of its layer 19 / 39).
4. `cudaMemcpyAsync(slab, mirror, …, up)`, then record `rot_ready` on `up`.
5. `cudaStreamWaitEvent(legacy, rot_ready)` once, before the device's first rotation.

**`forward_group` (`src/attention.rs:2549–2591`).** With the flag on, `freqs` is the slab pointer plus `rotary_compressed(layer) ? ROWS_MAX × GRAPH_FREQ_ROW : 0`, instead of `rt.to_device(&host)` at `:2558`. The host loop that builds `host` is skipped. The row order is the span order, which `graph_freqs` uses as well.

**`FastTok` (`:2688`) and window pairs (`:2722`).** Write the words into the mirror's (parity, layer, kind) region; `cudaMemcpyAsync` on `up`; record `ev[kind]` on `up`; `cudaStreamWaitEvent(legacy, ev[kind])` immediately before the consumer launch (`ds4_attn_sparse_fast_group` / `ds4_attn_window_rows`). The consumer receives the slab pointer.

- **Why the wait is free.** The host is ~140 µs ahead of the legacy stream in attention (§1.1), and the copy engine is otherwise idle. So the copy has finished long before the legacy stream reaches the wait.
- **Ordering of a slow copy.** If the copy is ever slow, the wait orders it correctly; this is the negative-control case in the tests.

**End of each device's attention part of the step.** Record `dev_free[parity]` on the legacy stream and `host_free[parity]` on `up`.

**L1b, `route` (`native/moe.cu:1446` `ds_moe_router_start`, called from `src/moe.rs:6791`):**

1. Record `topk_done` on `ds_stream()`.
2. `cudaStreamWaitEvent(up, topk_done)`.
3. D2H on `up`.
4. Record `ready` on `up`, the event the host already waits on (`ds_moe_router_wait`).

The capacity-growth path keeps its `cudaEventSynchronize(ready)`. **Lifetime:** the logits slice is now read off the legacy stream. It must not return to the arena before `ready` completes. `RouterRead` holds the slice's `Dev` until `router_wait` has returned on the host, which every decode path does before `res_acquire`, i.e. before the slice could drop. Add an arena v2 allow-list entry `WW_UPLOAD_STREAM` (`Audited::Either`) with that argument, and keep the poison run.

**Exclusions.** The flag applies only to resident decode. It is off for:

- prompt chunks (`target_prefill`);
- `WW_DECODE_GRAPH` (startup refusal; its tables already do this);
- the TP attention path (`forward_group_tp`, `:3135`, `:3171`, `:3335`, `:3370`);
- the drafter's attention (`draft_attention.rs:57`, a later extension);
- non-grouped spans;
- layers whose spans fail the `rotations` predicate (`:2539`).

**Teardown.** `Runtime::drop` synchronizes `up` before freeing the slab and the mirror.

### 5.3 Exactness

- **Same bytes before the reader runs.** The consumer kernels read device bytes identical to today's: the same host vectors (`FastTok` words, pair words) or `graph_freqs` rows (F9 verified them bit-exact against the per-span `rotary_freqs` in its identity boots). These are written before the consumer runs: event order on `up`, then the legacy wait.
- **Nothing else changes.** Kernels, launch shapes, grids, the order of all compute and every reduction stay the same; only the address of three small read-only inputs changes. `FastTok` *contents* (cache pointers, spans) are unchanged.
- **The write-after-read cases.**
  - Device slab: a parity region is rewritten only after `dev_free[parity]`, recorded behind its last reader.
  - Pinned mirror: rewritten only after `host_free[parity]`.
  - Arena: the slab is outside it; L1b is covered by the host-side `router_wait` argument above.
- **Legacy-stream implicit synchronization** does not apply (`cudaStreamNonBlocking`), so no hidden ordering is added or removed.

### 5.4 Tests

**CPU (no GPU):**

- the flag parse (unset/0/`attn`/`attn,route`, others refused);
- slab layout (alignment, no overlap between parity × layer × kind, the bound and the fallback decision);
- the `rotations` gating;
- arena allow-list entry test;
- `graph_freqs` row-order equality with the per-span loop at random positions, mixed compressed/plain (pure host).

**Mock CUDA (`tests/moe_pressure.cu` + `run_moe_pressure.sh`, new case `upload-stream`):**

- the copy is issued on `up`, after `dev_free[parity]`;
- the legacy stream waits before each consumer launch;
- no H2D goes on the legacy stream when the flag is on;
- refusals and fallbacks issue the legacy path;
- the route D2H is issued after `topk_done` on `up`, and `ready` is recorded on `up`;
- a deliberately wrong assertion aborts (negative control).

**GPU identity test (ignored, one inference GPU, no server):** `cuda_upload_stream_matches_legacy`.

- Run `forward_group` on layers 0 (plain), 2 (index + compressed) and 20 for 1 and 6 spans at 404k-like positions with the flag off and on, alternating, four runs. All outputs, KV ring writes and window rows must be bit-identical.
- Negative control: a `hop_spin_kernel` (`native/hop.cu:216`) holds `up` for 2 ms and the legacy wait is skipped. The test must see stale slab contents (poisoned to NaN first).
- For L1b: route ids and weights identical over 200 layers.

### 5.5 A/B (2-sample cap)

The r71 protocol. One boot per arm, order **C / X1 / X2 / D** in one session at 600 W, fresh prefix tier, `WW_STEP_TIMING=1 WW_MOE_STATS=0`:

- C and D = production r71;
- X1 = `WW_UPLOAD_STREAM=attn`;
- X2 = `attn,route`.

Workloads per boot:

- prime (1);
- C6 404k `tools/long_decode.py --clients 6 --output 768 --rounds 2` (2 measured waves);
- C1 404k `--clients 1 --rounds 2` (2 waves);
- 25k `tools/edit_scaling.py --clients 6 --waves 2 --vary 7` (1 wave).

Before the bracket, run one poison boot of X2 (`WW_DECODE_ARENA_POISON=1`, cold prime + one C6 wave). Afterwards, one nsys light capture of X1 or X2 at C1 and C6.

**Gates:**

- hashes identical in every arm and phase;
- poison clean;
- no Xid, core or fatal line; fills ≤ 1.05×;
- the boot line present, `upload_stream_fallbacks` 0 at C1 after warm-up;
- **C1 step −0.25 ms or better beyond the C–D spread** (r71 spread 0.01 ms);
- C6 `forward_ms` flat or better (quote the ±8 % wave band for C6 tok/s);
- 25k flat;
- nsys `--pairs`:
  - the owner-attention `small H2D` pairs fall from 0.418 to < 0.05 ms per step;
  - new `cudaStreamWaitEvent`-bound pairs average ≤ 1 µs;
  - no `small H2D` copies on the path;
  - L1b: `route_topk → prepare` ≤ 1.5 µs and no `route read-back D2H` pairs.

**Promotion:** the keep-gains rule. Take X2 if it is not worse than X1 anywhere, else X1. Production then follows the usual flow: `production.env`, `gen_override.py` EXTRA → production key, `override.yml`, the profile, `engine.md`, the `~/llm` template plus `sync` ×2.

## 6. Not verified / caveats

- **All numbers are traced.** The C1 figures come from C1-only boots (GCC/GX1C; traced 25.40 / 24.73 ms against 23.75 / 23.03 untraced).
- **Conversion to untraced time is assumed ~0.8** for device-side gap removal. Launch-API costs are inflated under nsys (2.23 µs per `cudaLaunchKernel`), which overstates host gating in §3.2.
- **The per-layer max model (§3.2) ignores host gating**, which caps the owner-chain gains at C1. It pairs each owner poller with the latest peer collect push before it, a heuristic matched on the shared trace clock.
- **L2's cause is a hypothesis** (load latency) until an ncu profile confirms it.
- **L3's drafter half depends on `markov_parts`' reduction**, not audited here.
- The attention-buffer growth burst may be specific to C1-only boots.
