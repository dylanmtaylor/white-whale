<!-- status: measured
conclusion: Exact per-cause, per-layer-phase idle ledger (`nsys_idle_ledger.py`); budget by critical-path idle; re-sized the round-4 levers.
link: ../../benchmarks/experiment-ledger.md#open-items-2026-12-09
-->
# Idle attribution: where each GPU's idle time goes, per cause, per layer phase (2026-12-06)

CPU-only analysis of existing light-trace captures. No GPU, container or harness was touched. Direction from the user: "we should focus on reducing GPU idles". The round-4 design ([vllm-gap-round4](vllm-gap-round4-2026-12-06.md)) sized its levers from several partial scripts (`nsys_families.py`, `nsys_wait_split.py`, `nsys_owner_phase.py`, `nsys_graph_gate.py`). This note replaces those partial views with one exact ledger and re-sizes every round-4 idle lever from it.

**New tool:** [`benchmarks/harness/analysis/nsys_idle_ledger.py`](../../benchmarks/harness/analysis/nsys_idle_ledger.py), next to the other `nsys_*.py` scripts. Standard library only; it opens the SQLite export read-only.

**Outputs:** [`benchmarks/results/agents/idle-attribution-20261206/`](../../benchmarks/results/agents/idle-attribution-20261206/), one `.idle-ledger.txt` and `.idle-ledger.json` per capture. The per-step, per-layer CSVs (~11 MB each) are not committed; `--csv` regenerates them.

Device 0 is host GPU 1 and owns layers 0–19. Device 1 is host GPU 2 and owns layers 20–39. All figures are traced ms per step.

## 0. Summary

**1. The ledger closes exactly.** Every idle nanosecond gets exactly one cause:

- attributed idle = step window − kernel-busy time, per device, to 0.01 ms in all 10 captures;
- the critical-path walk reproduces the step interval to within 0.1–0.2 ms in every capture (C1 26.77 against 26.76; C6 80.03 against 79.90).

**2. It reproduces the published numbers** (§2):

| Quantity | Published | Ledger |
|---|---:|---:|
| C6 step | 80.0 | 80.04 |
| Both GPUs busy | 17.9 | 17.85 |
| GPU 1 alone / GPU 2 alone | 20.1 / 24.5 | 20.14 / 24.50 |
| Both GPUs idle | 17.5 | 17.55 |
| Route read-back (`res_wait`) | 33.9 | 33.91 |
| Owner idle inside `res_wait` | 9.8 | 9.95 |
| Idle per GPU at C6 (R3-2's figure) | ~40 | 42–43 / 37–38 |
| C1 both idle | 5.7 | 5.69–5.72 |

The ledger also corrects one published label. The "P2P expert fetch 1.15 ms" in E0's owner-idle split is really the **collect wire** (1.13 ms). Those copies are the 450 KB peer outputs launched in `res_launch`; the 13.3 MB expert fetches are only 0.05 ms of it.

**3. Per-GPU idle overstates what can be won. The critical path is the right budget.** Each GPU idles 42–43 / 37–38 ms of an 80 ms C6 step, but only **29.9 ms of the C6 step** and **7.9 ms of the C1 step** are on the critical path while no kernel runs there. The rest of each GPU's idle is time it waits while the other GPU is on the path.

| Critical path per step (traced) | C1 (26.77 ms) | C6 (80.03 ms) |
|---|---:|---:|
| Kernels on the path | 18.90 | 50.20 |
| Copies on the path | 2.05 | 12.22 |
| Host on the path | 1.05 | 10.95 (7.36 of it allocator, inflated by tracing) |
| Cross-device hop latency | 3.10 | 3.80 |
| Same-device back-to-back gaps and launch latency | 1.66 | 2.87 |

- **At C1, idle removal alone cannot reach vLLM.** The kernels on the path already sum to 18.9 ms, against vLLM's 18.4 ms step. Removing every on-path idle block takes C1 from 26.8 to ~18.9 ms (≈ vLLM's step at +18 % more tokens per step), but no further. That would already be +40 % tok/s.
- **At C6 the on-path idle splits into four blocks:** expert fetches 6.4, allocator and host 10.9 (traced), TP-dense detour 5.0, hops and gaps ~6.7. The untraced step is ~9 ms shorter, mostly host time.

**4. Where the idle sits** (top blocks, §6):

- **(i) The peer has nothing to do during the owner's attention.** This is 16.4 / 13.7 ms per GPU at C6 and 5.6 / 5.4 at C1. It is off the path except for the TP-dense detour.
- **(ii) The peer waits for routes and x at MoE entry.** This is 7.4 / 8.2 ms per GPU at C6 and 2.7 / 2.8 at C1. Part of it is caused by the order in which the owner issues work (new lever N1).
- **(iii) The step tail (head, sampling, drafter).** GPU 1 idles 6.5 ms per C6 step there, and 9.3 ms of the C6 path is the tail.
- **(iv) Expert fetches with the compute stream blocked.** GPU 2 loses 5.2 ms per C6 step, because its P2P fetches run on its own compute stream.
- **(v) Allocator calls on the host** (C6, traced).

**5. Ranking** by idle ms removable × likelihood ÷ days (§9). Weighted ms = C6 ms + 2.67 × C1 ms, as in round 4.

| Rank | Lever | Ledger: on-path idle removable, C1 / C6 (ms) | Expected net, C1 / C6 (ms) | p | Days | Score |
|---:|---|---|---|---:|---:|---:|
| 1 | **R4-1** `WW_TP_DENSE=0`, with the XT (`UPTO=48`) arm | 2.61 / 4.96 (+0.29 / 1.16 in the tail if the drafter is split) | −0.9 / −2.5 | 0.35 | 0.6 | **2.9** |
| 2 | **N1 (new)** issue the route/x staging before the shared expert | ≤ 0.91 / ≤ 1.24 | −0.6 / −0.8 | 0.55 | 0.8 | **1.6** |
| 3 | R4-6 head-split attention, C1 screen | 0.67 of hops, plus ~1.1 of kernels halved | −1.2 / gated off | 0.25 | 0.7 | 1.1 |
| 4 | R4-7 fetch hiding (+ fetch on a copy stream) | 0.63 / 6.43 | −0.3 / −3.0 | 0.45 | 2.5 | 0.7 |
| 5 | N3 (new) cheaper wire starts | 3.10 / 3.80 of hops (1.16 / 1.85 if R4-1 lands) | −0.4 / −0.5 | 0.3 | 1.5 | 0.4 |
| 6 | R4-9 hop fusion (staging + collect) | 1.46 / 2.85 | −0.8 / −1.0 | 0.3 | 4 | 0.2 |
| 7 | N4 (new) load-aware miss placement | 0.92 / 3.60 of owner waiting on the later peer | −0.1 / −1.0 | 0.3 | 2 | 0.2 |
| 8 | R4-10 two session groups | off-path 16 / 14 ms per GPU at C6; on the path only via R4-1 | 0 (TP on) / −4.5 (TP off) | 0.3 after R4-1 | 11.5 | 0.1 |
| 9 | R4-11 host-free resident MoE | **0.20** / 1.8 (traced) | −0.2 / −0.7 | 0.15 | 20 | 0.01 |

- **Rejected by the ledger** (≈ 0 on the path, §8):
  - double-buffering the route read-back across layers;
  - reordering the peer's TP half ahead of its expert tail;
  - computing the peer's expert tail earlier.
- **Overlapping the drafter with the peer** stays dropped: nothing runs on the peer during the tail to overlap with.

## 1. Method

**Inputs:**

- the r3-kernels in-image control gate **GB** (flags off, production env): `GB-c1`, `GB-c6`;
- the F9 control **G0**: `G0-c1`, `G0-c6`;
- the E0 r68c captures `NS-coding404k` (wave 2) and `-w4` (wave 4);
- the R3 arms `GX64-c{1,6}` (R3-2) and `GX3b-c{1,6}` (R3-4), used to test whether the ledger predicts conversion.

All are `nsys launch -t cuda,nvtx` with `WW_NVTX=1`. They were read from the SQLite exports already on the workstation (gitignored, as before). The tool opens them read-only; nothing was exported into the repository.

**Per-GPU ledger.**

- **Busy** = a kernel runs on the device. Copies and memsets are not busy: they are what an idle device waits on. Idle = everything else inside the device's full steps (`gather_embed` to `gather_embed`).
- Each idle gap [a, b) is explained by the critical path of the kernel K that starts at b. K's constraints are:
  - its launch call;
  - the previous op on its logical and physical stream;
  - the producer of every `cudaStreamWaitEvent` issued on its stream since that op. The producer is the last op issued on the recorded stream before the matching `cudaEventRecord`, following wait→record chains through streams that carry no op.
- The constraint satisfied **last** binds:
  - [binding time, b) is latency: hop latency if the producer is cross-device or a peer copy, else launch-to-start or back-to-back;
  - [a, binding time) is charged to the binding constraint. A host launch is classified by what the engine thread was doing (API call and NVTX range). A running producer gets its class. A not-yet-started producer is explained recursively, as an iterative walk.
- **Taxonomy:**
  - **(a) other GPU:** a kernel of the other GPU by phase, a peer wire copy (TP-dense, route/x staging, collect, tail) or a P2P expert fetch, plus hop latency;
  - **(b) host:**
    - b1 blocked in the route read-back;
    - b2 acquisition and launch decision;
    - b3 allocator and meminfo;
    - b4 other blocking calls;
    - b5 step tail and drafter host;
  - **(c) issue-bound:** host launch gaps in attention / expand / MoE entry, launch-to-start latency, back-to-back gaps after a same-device op;
  - **(d) copy-engine only:** a copy on the device's own stream (H2D expert fetch, P2P expert fetch landing on GPU 2's compute stream, small H2D/D2H, memset);
  - **(e) both idle:** a cross-cut column for every cause, plus a separate both-idle ledger. Each both-idle instant is charged to the device that resumes first.
- **Layer and phase** come from the NVTX ranges at K's launch: attn, expand, moe_entry, res_acquire, res_launch, res_finish, tail; the role is owner or peer for that layer.

**Critical path.** Each step is walked backward from the next step's `gather_embed` on device 0, with the same binding rule:

- a binding producer continues the path on that op;
- a binding host launch keeps the engine thread on the path back to the end of its last blocking call that actually blocked (`cudaEventSynchronize` or a synchronous `cudaMemcpy` whose awaited op ended after the call began); the path then continues on the awaited op.

This splits the step exactly into kernels, copies, host, hop latency and back-to-back latency, each with phase and class. Removing an on-path block shortens the step until a near-critical path takes over. Removing an off-path block does not shorten it.

**Heuristics and caveats (explicit):**

- **Peer copies.** CUPTI reports `cudaMemcpyPeerAsync` on an internal stream of the source context (s11 / s18), while the engine records and waits on its copy streams (22–27) or the peer's NULL stream. Each copy's logical stream is taken from the `cudaEventRecord` issued right after the copy call, or else from the stream wait right before it. Copies that could not be mapped:
  - 0 in GB-c1 and in NS-w4;
  - 36–100 per C6 capture and 213 in G0-c1: CUPTI dropped some `CUDA_EVENT` rows. That is < 0.5 % of copies.
- **Legacy NULL-stream implicit dependencies.** The engine issues compute on each context's legacy NULL stream (`TARGET_INFO_CUDA_CONTEXT_INFO.nullStreamId` = 7 / 15). The tool models the implicit ordering between a NULL stream and the copy streams of the same device, and drops any dependency whose producer ended after the op started (tolerance 1 µs).
  - The implicit dependencies that do bind are **once per layer**: the owner's `build_decode_descriptors_fast` waits for the route/x staging copies (39.5–39.9 per C1 step, 32–33 per C6 step).
  - Start lag after the copy ends: p50 2.3–2.7 µs, p90 4.6–7.8 µs. That is a tight, real dependency, not a coincidence.
- **Traced numbers.** Host-API time is inflated under nsys, most of all `cudaFree`: ~720 µs per call in the trace, and the F1 ring converted at ~0.15. C6 host-on-path figures are upper bounds; C1 barely changes under tracing (26.6 ms untraced against 26.8 traced).
- **Classes.** Expert fetches are copies > 4 MB (13.3 MB each). A kernel class comes from its name and its launch phase. For example, a kernel launched in `attn_q` on the non-owner is "peer TP-dense half"; the `EXPERT` pattern also covers `finish` and `scatter_peer`.

## 2. Validation

| Published figure (source) | Published | Ledger, same capture | Agreement |
|---|---:|---:|---|
| C6 step, light trace (E0 `NS-coding404k`) | 80.0 | 80.04 (families window), 80.15 (full steps), critical path 80.29 | yes |
| Both GPUs busy / GPU 1 alone / GPU 2 alone (E0) | 17.9 / 20.1 / 24.5 | 17.85 / 20.14 / 24.50 | yes |
| Both GPUs idle, kernels only (E0) | 17.5 | 17.55 (families window); 17.52 (ledger, full steps) | yes |
| `res_wait` host time (E0, `nsys_route_readback.py`) | 33.9 (w4 35.2) | 33.91 (w4 35.19) | exact |
| Owner idle inside `res_wait` (E0, `nsys_wait_split.py`) | 9.8 | 9.95 (the ledger counts the owner's own small copies, 0.15, as idle) | yes |
|   of which the peer runs experts | 2.25 | 2.23 | yes |
|   peer TP-dense half | 1.86 | 1.82 | yes |
|   TP wires | 1.65 | 1.64 | yes |
|   "P2P expert fetch" | 1.15 | **collect wire 1.13**, P2P fetch 0.05 | relabelled: E0's copies were launched in `res_launch` (450 KB collect), not 13.3 MB fetches |
|   nothing running | 2.86 | back-to-back 1.63 + hop latency 1.22 = 2.85 | yes |
| Both-idle at C6, copy engine busy (E0) | 5.59 | wires in flight 4.23 + fetches 1.70 = 5.93 | ~yes (different charging rule) |
| Both-idle at C6, event waits + launch latency (E0) | 4.86 + 0.86 | hop 2.40 + back-to-back 2.67 + launch 0.39 = 5.46 | ~yes |
| Both-idle at C6: `cudaFree` / `cudaMalloc` / meminfo (E0) | 2.25 / 0.43 / 0.49 | 2.12 / 0.43 / 0.42 | yes |
| C1 both idle (F9 G0; round-4 §2) | 5.7 | 5.72 (G0), 5.69 (GB) | yes |
| C1 both-idle split: launched waiting on cross-device events 3.59; copy engine busy 1.30 (G0) | 3.59 / 1.30 | hop 2.01 + back-to-back 1.65 = 3.66; copies in flight 1.35 | yes |
| C1 idle per GPU (G0 graph gate, copies counted busy) | 13.20 / 11.64 | 14.01 / 12.75 kernels-only (families: 13.97 / 12.74) | yes (definitions differ by copy-only time) |
| "Each GPU idles ~40 ms of the ~79 ms C6 step" (R3-2) | 38–43 | GB 43.06 / 37.97; G0 41.82 / 37.51; GX64 42.89 / 38.38; GX3b 41.67 / 37.13 | yes |
| Closure: attributed idle = window − kernel-busy | — | exact (0.01 ms) in all 10 captures | yes |

**Does the critical path predict conversion?** The two R3 arms are a natural test.

| Arm | GPU time removed (R3 report) | On the path in the ledger (vs GB) | Traced step vs GB | Untraced A/B |
|---|---|---|---|---|
| R3-4 multi-row scorer (GX3b) | 1.15 GPU-ms (scoring) | owner attention/indexer −1.11 | −1.40 (C6), −0.14 (C1) | −0.95 forward (C6), −0.21 (C1): converts |
| R3-2 one-tile dense (GX64) | owner −1.47, peer −1.37 GPU-ms | peer TP half −1.43; the owner's halves were **off the path** (−0.17) | −1.14 (C6; capture spread GB/G0 ~1 ms) | +0.25 / −0.5: did not convert |

- The ledger correctly says that the owner-side half of R3-2 (1.3 of its 2.84 GPU-ms) could not convert at all: the owner half runs beside the peer half and the join waits on the peer.
- The peer-side half was on the traced path but did not show untraced. On-path figures for the TP join are therefore **upper bounds**, which is why R4-1 gets p = 0.35.
- Scorer-type changes on the owner's serial chain convert at ~0.85.

## 3. C1 ledger (GB-c1, 404k coding, 1 session, 95 steps, 26.76 ms)

**Idle per GPU by cause (ms per step; "both" = the part during which the other GPU is idle too):**

| Cause | GPU 1 (dev 0) | both | GPU 2 (dev 1) | both |
|---|---:|---:|---:|---:|
| Kernel-busy | 12.80 | | 14.05 | |
| **Idle total** | **13.96** | 5.69 | **12.71** | 5.69 |
| **(a) waiting on the other GPU** | **11.70** | 3.91 | **10.14** | 3.70 |
|   hop latency (cross-device signal) | 3.33 | 2.80 | 3.25 | 2.68 |
|   other GPU runs owner attention/indexer | 1.75 | — | 1.60 | — |
|   other GPU runs owner router/shared expert/staging | 1.08 | — | 1.07 | — |
|   other GPU runs owner attention dense | 0.88 | — | 0.93 | — |
|   other GPU runs residual/hc/Engram | 0.86 | — | 0.89 | — |
|   other GPU runs expert pass | 0.99 | — | 0.61 | — |
|   other GPU runs peer TP-dense half | 0.63 | — | 0.53 | — |
|   other GPU runs head/sampling/drafter | 0.92 | — | 0.10 | — |
|   wires in flight: TP-dense / collect / staging / tail | 0.56 / 0.38 / 0.13 / 0.06 | 0.98 | 0.56 / 0.35 / 0.13 / 0.09 | 1.01 |
|   P2P expert fetch | 0.12 | 0.12 | 0 | 0 |
| **(b) waiting on the host** | **1.02** | 0.71 | **0.79** | 0.60 |
|   b5 step tail / drafter host | 0.42 | 0.23 | 0.10 | 0.09 |
|   b1 route read-back | 0.11 | 0.04 | 0.10 | 0.04 |
|   b2 acquisition / launch decision | 0.17 | 0.16 | 0.13 | 0.11 |
|   b3 allocator / meminfo | 0.23 | 0.19 | 0.22 | 0.19 |
|   b4 synchronous `cudaMemcpy` | 0.08 | 0.08 | 0.23 | 0.16 |
| **(c) issue-bound** (back-to-back 0.85 / 0.92, launch 0.07 / 0.08, host issue 0.10 / 0.13) | **1.02** | 0.91 | **1.12** | 1.00 |
| **(d) copy-engine only** (GPU 2's own-stream P2P fetch 0.45; H2D fetch 0.12 / 0.09; small H2D 0.09) | **0.23** | 0.16 | **0.65** | 0.40 |

**By the layer phase the idle GPU is waiting to enter (ms per step, GPU 1 / GPU 2):**

| Phase | Idle |
|---|---|
| Peer attn (the peer during the owner's attention) | 5.64 / 5.43 |
| Peer res_acquire (the peer waiting for routes and x before its expert pass) | 2.70 / 2.84 |
| Owner attn | 1.86 / 1.66 |
| Tail | 1.49 / 0.53 |
| Owner res_launch (the owner waiting for the peer's collect) | 1.11 / 0.79 |
| Owner res_acquire | 0.43 / 0.74 |
| Owner moe_entry, expand, res_finish, pre | ≤ 0.23 each |

**Both idle: 5.69 ms.**

- Hop latency 2.03, back-to-back 1.63, launch 0.09.
- Wires in flight 1.06, fetches 0.31.
- Host (acquire, allocator, synchronous copies, tail) ~0.5.

**Critical path (26.77 ms):**

| Block | ms per step |
|---|---:|
| Kernels | 18.90 |
|   expert pass | 6.42 |
|   owner attention/indexer | 3.32 |
|   router + shared expert + staging | 2.19 |
|   residual/hc/Engram | 1.90 |
|   owner attention dense | 1.77 |
|   head/sampling/drafter | 1.65 |
|   **peer TP-dense halves** | **1.65** |
| Copies | 2.05 |
|   TP wires | 0.67 |
|   P2P / H2D fetches | 0.44 / 0.18 |
|   collect | 0.37 |
|   staging / tail | 0.13 / 0.12 |
| Host | 1.05 (no item above 0.17) |
| **Hop latency** | **3.10** |
| Back-to-back / launch | 1.59 / 0.07 |

Hop latency on the C1 path, one row per hop type:

| Hop | Count per step | µs each | ms per step |
|---|---:|---:|---:|
| TP-dense wire start after its producer | 156 | 8.0 | 1.25 |
| Consumer start after the TP wire | 156 | 4.4 | 0.69 |
| Route/x staging wire start | 73 | 6.0 | 0.44 |
| Collect wire start | 40 | 7.3 | 0.29 |
| Consumer after collect / after staging | — | 3.0 / 2.9 | 0.12 / 0.11 |
| Tail wires | — | — | 0.17 |

By phase:

| Phase | Kernels | Copies | Host | Hops | Back-to-back / launch |
|---|---:|---:|---:|---:|---:|
| Owner attn | 5.09 | 0.32 | — | 0.99 | 0.69 |
| Peer attn (the TP-dense detour) | 1.65 | 0.43 | — | 0.95 | 0.04 |
| Peer res_launch | 3.22 | 0.37 | — | 0.29 | 0.03 |
| Owner res_launch | 3.01 | — | — | 0.12 | 0.03 |
| Owner moe_entry | 2.19 | 0.14 | — | 0.44 | 0.38 |
| Owner expand | 1.81 | 0.02 | — | — | 0.21 |
| Tail | 1.65 | 0.19 | 0.15 | 0.17 | 0.12 |
| Host in res_acquire / attn / expand | — | — | 0.37 / 0.21 / 0.17 | — | — |

**What C1 pays for.**

- Not the host: host on the path is 1.05 ms, and the 9.7 ms `res_wait` is entirely off the path.
- **Hops: 3.10 ms**, ~240 cross-device hops per step at 3–8 µs each, 63 % of them the TP-dense joins.
- **The TP-dense detour: 4.26 ms in total** (peer half 1.65 + wires 0.67 + hops 1.94).
- **The MoE entry chain:** the router, then the shared expert (46 µs), then the staging copies, then the expert passes (§8 N1).

## 4. C6 ledger (GB-c6, 404k coding, 6 sessions, 75 steps, 79.9 ms; the E0 NS capture agrees within 0.5 ms on every line)

**Idle per GPU by cause:**

| Cause | GPU 1 | both | GPU 2 | both |
|---|---:|---:|---:|---:|
| Kernel-busy | 37.91 | | 41.85 | |
| **Idle total** | **43.06** | 18.16 | **37.97** | 17.87 |
| **(a) waiting on the other GPU** | **27.48** | 7.95 | **22.97** | 7.93 |
|   other GPU runs owner attention/indexer | 6.81 | — | 6.04 | — |
|   hop latency | 4.22 | 3.44 | 3.97 | 3.32 |
|   other GPU runs expert pass | 3.68 | — | 1.95 | — |
|   other GPU runs head/sampling/drafter | 2.78 | — | 0.46 | — |
|   wires in flight: TP-dense / collect / staging / tail / expand | 2.52 / 1.71 / 0.36 / 0.36 / 0.07 | 4.37 | 2.50 / 1.58 / 0.37 / 0.21 / 0.10 | 4.25 |
|   other GPU runs owner attention dense / router-shared-staging / residual / peer TP half | 1.58 / 1.08 / 1.05 / 1.10 | — | 1.83 / 1.45 / 1.14 / 0.95 | — |
|   P2P expert fetch (cross-device) | 0.13 | 0.13 | 0.37 | 0.37 |
| **(b) waiting on the host** | **10.95** | 7.20 | **6.79** | 5.53 |
|   b3 allocator: `cudaFree` / meminfo / `cudaMalloc` / other | 3.02 / 0.85 / 0.51 / 0.10 | 3.27 | 2.34 / 0.68 / 0.51 / 0.09 | 3.18 |
|   b5 step tail / drafter host | 3.32 | 1.90 | 0.73 | 0.68 |
|   b2 acquisition / launch decision | 1.69 | 1.47 | 1.18 | 1.03 |
|   b1 route read-back | 1.17 | 0.28 | 0.69 | 0.19 |
|   b4 synchronous `cudaMemcpy` | 0.27 | 0.26 | 0.54 | 0.42 |
| **(c) issue-bound** (back-to-back 1.33 / 1.61, launch 0.28 / 0.29, host issue 0.21 / 0.26) | **1.82** | 1.66 | **2.15** | 1.96 |
| **(d) copy-engine only** | **2.80** | 1.35 | **6.06** | 2.45 |
|   GPU 2's own-stream P2P expert fetch | 0 | | **5.20** | 1.59 |
|   H2D expert fetch | 2.53 | 1.08 | 0.54 | 0.54 |
|   small H2D / D2D / D2H / memset | 0.28 | | 0.31 | |

**By the layer phase the idle GPU is waiting to enter (GPU 1 / GPU 2):**

| Phase | Idle |
|---|---|
| **Peer attn** | **16.38 / 13.74** |
| **Peer res_acquire** | **7.42 / 8.18** |
| Tail | 6.50 / 3.31 |
| Owner res_acquire (mostly fetches on the device's own stream: d 4.21 summed over both GPUs) | 3.12 / 4.85 |
| Owner res_launch (waiting for the peer's pass and collect) | 3.93 / 3.26 |
| Owner attn | 3.60 / 3.34 |
| Pre | 1.22 / 0 |
| Peer expand | 0.12 / 0.78 |

**Both idle: 17.87 ms.**

| Cause | ms per step |
|---|---:|
| Back-to-back | 2.68 |
| Hop | 2.42 |
| `cudaFree` | 2.14 |
| TP wires in flight | 2.04 |
| Collect wires in flight | 1.70 |
| Acquisition | 1.50 |
| H2D fetch | 0.92 |
| Tail host | 0.60 |
| GPU 2's own-stream P2P fetch | 0.53 |
| `cudaMalloc` | 0.48 |
| Meminfo | 0.47 |
| Launch | 0.42 |
| Staging wires | 0.37 |
| P2P fetch | 0.37 |

**Critical path (80.03 ms):**

| Block | ms per step |
|---|---:|
| Kernels | 50.20 |
|   expert pass | 18.75 |
|   owner attention/indexer | 12.75 |
|   head/sampling/drafter | 5.73 |
|   router + shared expert | 3.34 |
|   owner attention dense | 3.37 |
|   **peer TP halves** | **3.26** |
|   residual | 2.96 |
| Copies | 12.22 |
|   **P2P fetch** | **4.03** |
|   **TP wires** | **3.01** |
|   **H2D fetch** | **2.25** |
|   collect | 1.69 |
|   staging | 0.34 |
|   tail wires | 0.33 |
|   other | 0.56 |
| Host | 10.95 |
|   `cudaFree` | 5.58 |
|   acquisition | 1.73 |
|   meminfo | 1.07 |
|   tail host | 0.88 |
|   `cudaMalloc` | 0.58 |
|   route read-back wake-up | 0.07 |
| Hops | 3.80 |
|   TP | 1.95 |
|   tail wires (73 per step, 6.7 + 4.6 µs) | 0.83 |
|   collect | 0.45 |
|   staging | 0.37 |
|   fetch | 0.15 |
| Back-to-back / launch | 2.59 / 0.26 |

By phase:

| Phase | Kernels | Copies | Host | Hops | Back-to-back / launch |
|---|---:|---:|---:|---:|---:|
| Owner attn | 16.11 | 1.26 | — | 0.94 | 1.34 |
| Peer res_launch | 10.67 | 1.69 | — | 0.29 | 0.06 |
| Tail | 5.71 | 1.29 | 0.91 | 0.85 | 0.52 |
| Owner res_launch | 7.68 | — | — | 0.16 | 0.02 |
| Peer attn (the TP detour) | 3.25 | 1.99 | — | 1.01 | 0.04 |
| Owner moe_entry | 3.34 | 0.37 | — | 0.28 | 0.36 |
| Peer / owner res_acquire (fetch copies) | 0.20 / 0.15 | 3.13 / 2.24 | — | 0.13 / 0.09 | 0.08 / 0.07 |
| Owner expand | 2.70 | 0.14 | — | — | 0.22 |
| Host in res_acquire / res_launch | — | — | 4.54 / 4.34 | — | — |

**MoE entry per layer at C6** (µs after the owner's `route_topk` ends; p50, with the mean in brackets):

| Event | p50 µs | Mean µs |
|---|---:|---:|
| Shared expert ends | 71.5 | |
| Staging copies end | 97.5 | |
| Owner build launched | 31 | 124 |
| Peer build launched | 113 | 174 |
| Owner build starts | 105 | 269 |
| Peer build starts | 176 | 282 |

- The means include the layers where acquisition hits the allocator, and are host-bound.
- Own expert passes are balanced on average (520 / 519 µs). Per layer, though, **the owner waits 3.60 ms per step for a later peer** (3.12 ms the other way).

## 5. Per layer

From the `--layers` tables, causes a / b / c / d, ms per step per layer.

**C1 is flat:**

- each GPU idles 0.15–0.25 ms per layer, almost all of it (a) at 0.09–0.18;
- no layer stands out except the tail (GPU 1 0.65 / 0.08 / 0.01 / 0, GPU 2 0.28 / 0.07 / 0.12 / 0.07) and pre (GPU 1 b 0.22).

**C6 has structure:**

| Layers | Owner | What happens | Peer idle (a) per layer |
|---|---|---|---:|
| Ordinary layers 0–19 | GPU 1 | | GPU 2: 0.61–0.67 |
| Indexer layers 2, 8, 14 (404k scoring) | GPU 1 | | GPU 2: **1.85–1.89**, ~+1.2 ms extra per indexer layer |
| Layer 20 (indexer layer and stage switch) | GPU 2 | | GPU 1: **3.13** |
| Filtered indexer layers 24, 28, 32, 36 | GPU 2 | | GPU 1: 0.95–1.02, against 0.59–0.73 on other layers |
| Tail | | | GPU 1: **4.21**, plus b 2.19 |

- The owner's own idle per layer is small and even (0.2–0.5).
- Host idle (b) is spread at 0.05–0.4 per layer (acquisition and allocator on miss layers).
- So the indexer layers and the tail are where one GPU waits longest in a single block. The context-parallel index split (F8 stage 1a) was aimed at exactly this and measured flat. The ledger shows why: the indexer half it moved was not the binding part of the path at C6, because the owner phase's TP joins and selection chain were.

## 6. Top 5 idle blocks and their mechanism

**C6 (per-GPU idle, ms per step, GPU 1 + GPU 2):**

1. **The peer idles during the owner's attention/indexer: 30.1** (16.38 + 13.74).
   - The peer has no work in the owner phase except its TP-dense halves. The rest is waiting for the owner's attention (12.9), the owner's dense (3.4), hops (3.6) and TP wires (2.8).
   - Off the critical path, except the TP detour (peer attn on the path: 6.3 ms).
   - Only new peer work can fill it: R4-10, which is NO-GO with TP on, or head-split attention (R4-6), which is C1-only.
2. **The peer idles at MoE entry: 15.6** (7.42 + 8.18).
   - Its descriptor build waits for the route/x staging copies. Those queue behind the owner's shared expert (the staging event is recorded after the shared-expert launches), and then for the host's acquisition and launch.
   - On the path through owner moe_entry (4.4) and the res_acquire copies.
   - Levers: N1, R4-9, R4-11 (host part).
3. **The tail: 9.8** (GPU 1 6.50, GPU 2 3.31). On the path: 9.28.
   - Head, sampling and the drafter run mostly on GPU 2 (5.73 of path kernels: drafter `mx_project` 2.13, drafter experts 0.93, drafter attention 0.84, Markov parts 0.55).
   - The drafter also pays 73 peer-wire hops per step (1.16 ms), its host routing (0.91) and fetches (0.36).
   - Levers: R4-1 if the drafter's projections are TP-split (§7), R4-8.
4. **Expert fetches: 8.2 of copy-engine-only idle** (GPU 2's own-stream P2P 5.20, GPU 1's H2D 2.53, plus 0.5 cross-device). On the path: 6.43.
   - P2P fetches into GPU 2 are issued on GPU 2's compute NULL stream, so GPU 2 cannot compute while they land.
   - Lever: R4-7, with the fetch moved to a copy stream.
5. **Host allocator calls: 8.1 per GPU summed** (`cudaFree` 5.36, meminfo 1.53, `cudaMalloc` 1.02). On the path: 7.36 traced.
   - The peer-collect destination's `cudaMalloc`/`cudaFree` and the per-miss `cudaMemGetInfo`.
   - Levers: R4-5 (F1 capped ring) and F3. Trace-inflated: F1 measured −0.8 to −1.2 ms untraced.

Next, at 8.2, comes **hop latency** (4.22 + 3.97; on the path 3.80).

**C1:**

1. **The peer idles during the owner's attention: 11.1** (5.64 + 5.43; owner attention/indexer 3.35, hops 2.83, owner dense 1.77). On the path only as the TP detour: 3.07.
2. **Hop latency: 6.6** per GPU summed (3.33 + 3.25). On the path: 3.10. That is ~240 hops per step at 3–8 µs, 156 of them TP-dense.
3. **The peer idles at MoE entry: 5.5** (2.70 + 2.84). Owner router/shared/staging 2.15, hops 1.42, host 0.59.
   - Per layer: the staging copies end 61.9 µs after `route_topk`, behind the 46.3 µs shared expert. The peer's build is launched at 34 µs but starts at 79 µs; the owner's build starts at 76 µs although its shared expert ends at 46 µs (the legacy implicit dependency on the staging copies).
4. **The owner waits for the peer's collect: 1.9** (1.11 + 0.79). Per-layer pass imbalance: 0.92 ms per step owner-waits-peer.
5. **The tail: 2.0** (1.49 + 0.53). On the path: 2.28.

## 7. Round-4 idle levers against the ledger

All values are ms per step from GB (C1 / C6): on-path idle the lever removes, then the expected net after any work it adds.

**R4-1, `WW_TP_DENSE=0`.**

- **Removes from the path:**
  - TP wires 0.67 / 3.01;
  - TP hops 1.94 / 1.95 (156 joins per step at ~8.0 µs start + ~4.5 µs consume);
  - the peer TP half kernels 1.65 / 3.26;
  - total 4.26 / 8.22, of which **idle 2.61 / 4.96**.
- **Adds:** the full projection runs serially on the owner. Today the owner's own half runs beside the peer's half and is off the path (GX64 confirmed it), so the new path cost is 2 × half ≈ 3.30 / 6.52 at four tiles. With the XT arm (`WW_VERIFY_MX_TILES_UPTO=48`, one tile) it is ≈ 3.4 at C6.
- **Net:** C1 **−0.96**; C6 **−1.7** (four tiles) or **−4.8** (XT).
- **Tail upside, unverified:** the tail carries 73 peer-wire hops per C6 step (15 at C1). If those are the drafter's TP-split projections (TP eligibility is by matrix size in `runtime.rs` at upload, not by caller), R4-1 also removes up to 0.29 / 1.16 of tail wires and hops. Check this with the XT arm's nsys gate.
- **Conversion risk:** R3-2 moved 1.43 ms of peer-TP time off the traced path without an untraced gain. Expected −0.9 / −2.5, p 0.35.
- **Gate the claim** with an nsys capture of the X arm. The TP rows in §3/§4 should vanish, and owner attention dense should grow by ~1.65 / 3.3 (four tiles).

**R4-6, head-split TP attention (C1 screen).**

- On-path pieces it touches at C1:
  - the attention core (`fast_qk_g` 0.60, `fast_pv_g` 0.48, `fast_keys_g` 0.24, `fast_softmax_g` 0.11 = 1.43): halved, −0.72;
  - `wo_a`: halved, ~−0.4;
  - roughly one TP join per layer removed (the `wq_b` return): 0.67 of the 2.61 ms of TP join idle.
- Upper bound ≈ −1.8. Expected **−1.2** after the merge and mirror append. C6 is negative (mirror), so it stays gated.
- **If R4-1 lands first, the hop part (0.67) is already gone,** and R4-6 is worth ~−1.1 of kernel halving only.

**R4-7, fetch hiding.**

- On the path: P2P fetch 0.44 / 4.03, H2D fetch 0.18 / 2.25, fetch hops 0.01 / 0.15. **Total 0.63 / 6.43** (NS: 5.88).
- Per GPU: GPU 2 idles 0.45 / **5.20** behind P2P fetches on its own compute stream, and GPU 1 0.12 / 2.53 behind H2D fetches.
- What can be hidden per miss layer is min(fetch ~230–320 µs, resident pass ~500 µs at C6), minus a second launch (~15 µs). Expected **−0.3 / −3.0** at conversion 0.5.
- **Implementation note from the ledger:** the P2P fetch must move off GPU 2's NULL stream (the design already asks for the copy stream). Otherwise the resident-first launch on GPU 2 still serialises behind it.

**R4-9, hop fusion (staging + collect).**

- On the path: staging copies 0.13 / 0.34 + staging hops 0.55 / 0.37 + collect copies 0.37 / 1.69 + collect hops 0.41 / 0.45. **Total 1.46 / 2.85.**
- Fusion removes the hops (0.96 / 0.82) and the copy launch; the bytes still move, through SM stores. Expected **−0.8 / −1.0**.
- **N1 takes part of the staging share more cheaply.** Extending the fusion to the TP wires (an "R4-9b") would add the 1.94 ms of TP hops. That only matters if R4-1 is not promoted.

**R4-10, two session groups.**

- The idle it targets is the largest block in the ledger: peer idle during the owner's attention, 16.4 / 13.7 ms per GPU at C6. **But that idle is off the critical path.** The path runs through the owner's attention phase: 19.7 ms at C6 (kernels 16.1, copies 1.3, hops 0.9, back-to-back 1.3).
- Splitting helps only to the extent that the other group's expert work can be overlapped under that phase without lengthening it.
- The ledger agrees with the stage-0 model: with TP on, the TP detour (6.3 ms on the C6 path) is exactly what group B would queue behind. Expected **0 with TP on; −3.5 to −5.5 with TP off** (stage 0), still at 11.5 days.

**R4-11, host-free resident MoE.**

- **At C1 the host round trip is not on the critical path.** Host on the path in all MoE phases is 0.44 ms (acquisition and launch decision 0.17, route read-back wake-up 0.03, the rest allocator calls), because the owner's shared expert and the staging chain cover the host's read-back, acquisition and launch.
- So R4-11's C1 value is **≤ 0.2–0.45**, not the −2 assumed in round 4.
- At C6 the non-allocator host on the path is 1.8 (traced; acquisition 1.73, wake-up 0.07). Expected **−0.2 / −0.7**.

## 8. New levers from the ledger

**N1: issue the route/x staging before the shared expert.** Lossless, ~0.3 day of code.

- **Today**, after `route_topk` the owner launches the shared expert (3 × `mx_project` + `shared_swiglu` + sums: 46 µs at C1, 71 at C6), and only then records the event the staging copies wait on.
- **Consequences:**
  - the peer's build cannot start before the copies land: 62 µs at C1, 98 at C6;
  - because the copies run on the source context's internal stream, and the engine computes on the legacy NULL stream, **the owner's own `build_decode_descriptors_fast` also waits for them**. This is the implicit dependency binding once per layer, with a start lag of p50 2.4–2.7 µs.
- **Fix:** record the staging event right after `route_topk` (x and routes are final there; the shared expert writes only its own output), and launch the shared expert after the copies are issued.
- **Ledger estimate** (`MoE entry` section; build start had the staging been early):
  - owner −22.7 µs mean / −16.7 µs p50 per layer at C1 (**≤ 0.91 ms per step**), peer −42 µs (1.68);
  - at C6, p50 owner −31 µs, peer −55 µs (**≤ 1.24 ms per step**; the means are host-bound).
  - Both passes have to move for the step to move, so the owner's gain is the bound.
- **Risk:** under legacy semantics the copies now run ahead of the shared expert and may delay it by the copy time (~5–10 µs). Expected **−0.6 / −0.8**.
- A cleaner variant moves compute to non-blocking streams, which removes every legacy edge (0.3 / 0.75 ms on the path). It is larger and riskier: event discipline for every buffer, and the arena v2 audit.
- **Bit-identical:** the same data, the same kernels, the same arithmetic order.

**N3: cheaper wire starts.**

- The copy engine starts each peer copy 6–8 µs after its producer kernel ends: TP 8.0, staging 6.0, collect 7.3–8.3, tail 6.7. The consumer starts 3–4.5 µs after the copy ends. That is 3.10 / 3.80 ms on the path, ~240 / ~470 hops per step.
- **Before any code,** a model-free two-GPU microbenchmark should test whether issuing the peer copy in-stream on the producer's stream, rather than copy stream + record/wait, removes the start latency:
  - for the return wires on the peer, which has nothing queued behind them;
  - for the staging and collect copies.
- Expected **−0.4 / −0.5**, p 0.3, 1.5 days. If R4-1 lands, the remaining hops are 1.16 / 1.85.

**N4: load-aware miss placement.**

- Own expert passes are balanced on average but not per layer. The owner waits for a later peer 0.92 / 3.60 ms per step, and the reverse is 0.84 / 3.12.
- C6 has ~33 fetches per step (15 into the peer's GPU, 18 into the owner's). Fetching each miss onto whichever GPU's pass is lighter for that layer (known on the host right after the route read-back) cuts the max side without new kernels.
- Expected **−0.1 / −1.0**, p 0.3, 2 days. Risks: LFU slot accounting per GPU, and the 25k regime.

**Checked and rejected (≈ 0 on the critical path):**

- **Double-buffer the route read-back across layers.** On the path the read-back costs only the sync wake-up (0.03 / 0.07) and the D2H (≤ 0.03). The host's 9.7 / 33.9 ms in `res_wait` is all off the path. Nothing to win.
- **Issue the peer's TP-dense half before it waits for the owner / ahead of its expert tail.** The path never goes from a peer expert pass into a peer TP half: transition "expert pass → peer TP-dense half" is 0.00 in every capture. Peer halves wait for the owner's input wire ("TP wire → peer TP half" 0.23 / 1.03). The owner idle that E0 attributed to "peer runs experts" (2.23 at C6) is off the path.
- **Make the peer compute its expert tail before the owner's attention finishes.** The tail already precedes the next layer's attention on the path; the gap that remains is peer idle *during* attention, which needs new peer work (R4-10).
- **Overlap the drafter with the peer's phase.** During the tail GPU 1 idles 6.5 ms per C6 step, but no target work exists to give it: the drafter needs the verified tokens. Only splitting the drafter's own work across both GPUs could use that idle, and the owner-pinned drafter already lost 3.5 %. Its TP wires fall under R4-1, and its host routing under R4-8 (0.92 / 0.15 of tail host on the path).

## 9. Ranking

Score = weighted expected ms × p ÷ days; weighted = C6 ms + 2.67 × C1 ms (round-4 convention). The on-path figures are traced upper bounds (§1). R4-5 (F1 capped ring) and R4-8 are listed for completeness: the ledger puts 7.36 ms of allocator host time on the traced C6 path, but untraced it converted at ~0.15.

| Rank | Lever | On-path removable, C1 / C6 | Expected, C1 / C6 | Weighted | p | Days | Score |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | R4-1 TP-dense off (+ XT arm) | 2.61 / 4.96 idle (+ tail 0.29 / 1.16) | −0.9 / −2.5 | 4.9 | 0.35 | 0.6 | **2.9** |
| 2 | **N1** staging before the shared expert | ≤ 0.91 / ≤ 1.24 | −0.6 / −0.8 | 2.4 | 0.55 | 0.8 | **1.6** |
| 3 | R4-6 head-split attention, C1 screen | 0.67 of hops + ~1.1 of kernels | −1.2 / (gated) | 3.2 | 0.25 | 0.7 | 1.1 |
| — | R4-5 F1 capped ring (reference) | 0.12 / 6.16 (traced `cudaFree` + `cudaMalloc`) | 0 / −1.0 (measured) | 1.0 | 0.35 | 0.4 | 0.9 |
| 4 | R4-7 fetch hiding + fetch on a copy stream | 0.63 / 6.43 | −0.3 / −3.0 | 3.8 | 0.45 | 2.5 | 0.7 |
| 5 | **N3** cheaper wire starts | 3.10 / 3.80 of hops | −0.4 / −0.5 | 1.6 | 0.3 | 1.5 | 0.3 |
| — | R4-8 GPU-routed drafter MoE (reference) | 0.15 / 0.92 of tail host | −0.1 / −0.8 | 1.1 | 0.5 | 2 | 0.3 |
| 6 | R4-9 hop fusion (staging + collect) | 1.46 / 2.85 | −0.8 / −1.0 | 3.1 | 0.3 | 4 | 0.2 |
| 7 | **N4** load-aware miss placement | 0.92 / 3.60 owner-waits-peer | −0.1 / −1.0 | 1.3 | 0.3 | 2 | 0.2 |
| 8 | R4-10 two session groups | off-path target 16.4 / 13.7 per GPU; on the path only with TP off | 0 / 0 (TP on), −4.5 (TP off) | 4.5 | 0.3 (after R4-1) | 11.5 | 0.1 |
| 9 | R4-11 host-free resident MoE | **0.20** / 1.8 | −0.2 / −0.7 | 1.2 | 0.15 | 20 | 0.01 |

**What the order says.**

- **R4-1 stays first.** The ledger sizes its C6 upside larger than round 4 did: −4.8 with one-tile full projections, because the TP detour is 8.2 ms of the traced C6 path, against the 5.0 ms of joins round 4 used. Its p stays low because of the R3-2 non-conversion.
- **N1 is new, cheap and exact.** It should ride in the same GPU session as R4-1: it touches the MoE entry, R4-1 touches the attention phase, so their gains add.
- **R4-11 drops to the bottom.** At C1 the host round trip is hidden behind the shared expert and the staging copies.
- **After R4-1 and N1, re-run this tool** on their gate captures before choosing between R4-7 and R4-6. R4-7 is the largest remaining C6 block; R4-6 is the largest remaining C1 block (attention core and dense kernels on the owner's chain).

**What idle removal can and cannot do.**

- **C1:** all on-path idle is 7.9 ms. Removing all of it leaves 18.9 ms of on-path kernels, against vLLM's 18.4 ms step. Beyond the idle levers, C1 parity needs on-path kernel time:
  - expert pass 6.4;
  - attention/indexer 3.3;
  - shared expert and router 2.2;
  - residual 1.9.
- **C6:** on-path idle is 29.9 ms traced (perhaps ~21 untraced), of which the levers above address ~12–15 ms. Fetches, the TP detour, allocator calls and hops are the four blocks.

## 10. Reproduce

```bash
# exports stay in /tmp or the gitignored results dirs: they contain the container env (API key)
nsys export --type sqlite -o /tmp/X.sqlite X.nsys-rep            # only if no export exists yet
python3 benchmarks/harness/analysis/nsys_idle_ledger.py /tmp/X.sqlite --layers --top 16 \
    --json out.idle-ledger.json --csv /tmp/out.csv             # ~10-20 s per capture
LEDGER_DEBUG="c back-to-back" python3 .../nsys_idle_ledger.py X.sqlite   # print example gaps of one cause
```

**Sections of the output:**

- idle per GPU by cause, with a both-idle column;
- by first-hop dependency;
- by (role, phase);
- the (role, phase) × cause matrix;
- the top idle blocks;
- per layer (`--layers`);
- the both-idle ledger;
- the critical path: groups, hops with counts and µs each, segment → waiter transitions, phase × group;
- MoE entry per layer;
- validation (the families window, `res_wait`, owner idle in `res_wait`, legacy-dependency lag, closure).
