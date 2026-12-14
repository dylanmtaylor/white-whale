<!-- status: open
conclusion: Session AC (2026-12-13, section 13): g1 promoted (WW_COLD_PLAN=/plans/cold-planning.json: planning C1 T = 1 measured misses per step -44.5 / -42.0 %, step -0.53 / -0.52 ms, identical texts and prompt hashes, C6 coding misses 98.4 -> 70.5 per step); WW_DRAFT_BATCH_SELECT=1 -0.009 ms per step at both seeds, kept off. Session AB (2026-12-13, section 11): WW_DECODE_FUSE=hop promoted (planning C1 T = 1 step -0.24 / -0.17 ms at seeds 1000 / 20261210, identical texts, C6 / 25k flat); prep rejected (+0.89 / +0.94 ms), entry flat (-0.04 / +0.05 ms), all GPU gates and the forward-progress stress passed. Section 10 (2026-12-13, CPU, session Z trace): the drafter's 0.59 ms select is 0.31 ms of the forward's GPU tail plus a 0.28 ms device span (0.22 ms kernels, 0.043 ms round-trip idle); the device-side gate (b4) is worth at most -0.045 ms traced (-0.018 of it already in WW_DRAFT_BATCH_SELECT) and was not built; the drafter gap to vLLM is in the forward (1.50 ms on device), so b1 ranks above b4. Session AA (2026-12-13, section 8): WW_SPEC_VERIFY_PREFETCH=8 promoted (planning C1 T = 1 step -0.20 / -0.15 ms at seeds 1000 / 20261210, identical texts; hoist -0.12 / -0.10 ms, not promoted); g2 killed by the room probe (1.0-1.2 GiB free per GPU, room -1 to -2 GiB); g1 hold-out 35.1 % (screen passes, boot B pending), two-seed cold-planning.json committed. Round 2 of the planning C1 T = 1 gap after PDL and the split verify (ours 168.8 / 166.7 tok/s at 15.77 / 16.35 ms and 2.66 / 2.73 tokens per step, session U; vLLM 188 at 16.9 ms, 3.17 tokens, 6 rows). Closing it at our tokens per step needs a 14.2 ms step (-1.6 ms). Replay of the session H capture with PDL in force: host and launch floor -1.0 ms, of which the per-layer route read-back reset is -0.44; expert-miss fetches on the critical path -0.57 (not in the round-1 ledger; vLLM computes misses on the CPU instead of fetching); exact launch fusion of 1,203 launches per step only -0.21 (PDL already took the gaps; markov fusion -0.002; a fused GEMV loses above 0.55 us of serial sum per projection); the three together -1.30 (model over-predicted PDL by 1.4x on this capture). Ranked: (1) traces first: vLLM per kernel (nsys on its graph replay, <= 25 min, harness added) and our post-PDL step; (2) the split verify's normaliser (q fold hoisted off the path, loads prefetched; exact, T = 1 only, -0.1 to -0.2); (3) expert misses at planning contexts (5.6 per step: planning-aware plan, adaptive capacity; exact, -0.2 to -0.4); (4) exact launch-fusion groups (-0.15); then the drafter dense split, the shared expert on the idle card, a device-side gate; the optimistic resident dispatch (R) after the misses are down; TP decode parked. Section 11 (2026-12-13, CPU, session Z trace): the drafter forward is 1.50 ms on the device clock, device B busy 1.34 ms: routed experts 0.30, the vocabulary head 0.24 (already split), attention core 0.16, wq_b and wo_b 0.13 (already split: WW_TP_DENSE splits every dense matrix of >= 32M elements, drafter included), unsplit dense projections 0.22 (wo_a, shared expert, wq_a, wkv); a split costs 14-25 us of device-B time beyond its half, more than any unsplit half saves; replay ceiling of halving them all for free -0.046 / -0.059 ms (GPU scale 0.825 / 0.92; the shared expert hides the route read-back), with the measured hop cost +0.16 ms: b1 stopped, not built. Section 10 (2026-12-13, CPU, session Z trace): the drafter's 0.59 ms select is 0.31 ms of the forward's GPU tail plus a 0.28 ms device span (0.22 ms kernels, 0.043 ms round-trip idle); the device-side gate (b4) is worth at most -0.045 ms traced (-0.018 of it already in WW_DRAFT_BATCH_SELECT) and was not built; the drafter gap to vLLM is in the forward (1.50 ms on device), so b1 ranks above b4. Session AA (2026-12-13, section 8): WW_SPEC_VERIFY_PREFETCH=8 promoted (planning C1 T = 1 step -0.20 / -0.15 ms at seeds 1000 / 20261210, identical texts; hoist -0.12 / -0.10 ms, not promoted); g2 killed by the room probe (1.0-1.2 GiB free per GPU, room -1 to -2 GiB); g1 hold-out 35.1 % (screen passes, boot B pending), two-seed cold-planning.json committed. Round 2 of the planning C1 T = 1 gap after PDL and the split verify (ours 168.8 / 166.7 tok/s at 15.77 / 16.35 ms and 2.66 / 2.73 tokens per step, session U; vLLM 188 at 16.9 ms, 3.17 tokens, 6 rows). Closing it at our tokens per step needs a 14.2 ms step (-1.6 ms). Replay of the session H capture with PDL in force: host and launch floor -1.0 ms, of which the per-layer route read-back reset is -0.44; expert-miss fetches on the critical path -0.57 (not in the round-1 ledger; vLLM computes misses on the CPU instead of fetching); exact launch fusion of 1,203 launches per step only -0.21 (PDL already took the gaps; markov fusion -0.002; a fused GEMV loses above 0.55 us of serial sum per projection); the three together -1.30 (model over-predicted PDL by 1.4x on this capture). Ranked: (1) traces first: vLLM per kernel (nsys on its graph replay, <= 25 min, harness added) and our post-PDL step; (2) the split verify's normaliser (q fold hoisted off the path, loads prefetched; exact, T = 1 only, -0.1 to -0.2); (3) expert misses at planning contexts (5.6 per step: planning-aware plan, adaptive capacity; exact, -0.2 to -0.4); (4) exact launch-fusion groups (-0.15); then the drafter dense split, the shared expert on the idle card, a device-side gate; the optimistic resident dispatch (R) after the misses are down; TP decode parked.
link: ../../benchmarks/harness/plans/planning-gap-round2.md
-->
# The planning-decode gap to vLLM, round 2: what is left after PDL and the split verify (2026-12-13)

Where the remaining ~11 % between White Whale and vLLM on planning C1 decode at temperature 1 sits, per component, and
which levers close it. For whoever runs the [round-2 plan](../../benchmarks/harness/plans/planning-gap-round2.md).
Round 1: [planning-gap ledger](planning-gap-ledger-2026-12-12.md) (its §0–§11 are not repeated here).

CPU-only design study: no cargo, no container, no GPU. Branch `design/planning-gap-r2` from `main` `9d1ee96e`.

**Inputs**

- Speed: [session U](../../benchmarks/reports/session-u-20261213.md) (PDL promoted), [session Q](../../benchmarks/reports/session-q-20261212.md)
  (split verify promoted, decode graphs killed), the [vLLM planning reference](../../benchmarks/reports/vllm-planning-reference-20261211.md).
- Traces: session O's T = 1 capture NT ([results](../../benchmarks/results/agents/session-o-20261212/trace/): ledger,
  launch, drafter, overlap and replay text outputs; its SQLite was not kept) and session H's greedy captures N2
  (3.04 rows) and N7 (8.01 rows), whose SQLite exports were still on this host (`/tmp/vrc/`, image `79e7cbe`).
- Tools: `nsys_host_replay.py` with three new scenario letters (`G` fusion groups, `X` miss-free, and the post-PDL
  combinations `P…`), the new `nsys_vllm_step.py` (per-step families of a graph-replay capture), and three small
  query scripts beside the raw data.
- Raw outputs: [results/agents/planning-gap-r2-20261213/](../../benchmarks/results/agents/planning-gap-r2-20261213/).

**Units.** "Traced" = inside an nsys capture (slower host). "Modelled" = the replay model, untraced-calibrated
(`GPU_SCALE` 0.97 on N2, 0.985 on N7). Deltas are against scenario `P` (PDL on the converted chains,
`PDL_SET` of session O's `NT.replay-pdl-chains.txt`), i.e. against today's production. On N2 that `P` predicts
−0.42 ms where session U measured −0.30 (on NT it predicted −0.30): **read N2 deltas as upper bounds, ~1.4× high.**

## 0. Answer first

| | White Whale (session U, P arms) | vLLM (reference) |
|---|---|---|
| tok/s, seed 1000 / 20261210 | 168.8 / 166.7 | 188.2 / 187.7 |
| Tokens per step | 2.662 / 2.725 | 3.173 / 3.193 |
| Step ms | 15.77 / 16.35 | 16.86 / 17.01 |
| Verify rows per step | ~3.4 (session O: 3.44) | 6 |

- **What closes the gap at our tokens per step:** a 14.15 ms step at seed 1000, **−1.6 ms**. At equal rows (6) our
  step would be ~18.3 ms (T = 1 row 1.00 ms), 1.4–1.5 ms above vLLM's.
- **Where the 1.6 ms is** (modelled on N2 with PDL in force, upper bounds):

| Component | ms per step | Kind |
|---|---:|---|
| Host and launch floor (`freeP`: host infinitely fast) | 1.02 | of which the per-layer route read-back reset (`PR`) 0.44 |
| Expert-miss fetches on the critical path (`PX`) | 0.57 (N7 at 8 rows: 0.84) | **new in this round**: 5.6 misses per planning step; vLLM computes misses on its CPU experts |
| Sampling path remainder after the split | ~0.25–0.35 (estimate) | the split's serial normaliser fold; the id read-back |
| Drafter tail | 1.85 traced, GPU-bound on device B | device A idles ~1.4 ms of it |
| Host floor and misses together (`freePX`) | 1.67 | |

- **Launch fusion is a small lever now.** Joining 1,203 launches per step (34 %) into their neighbours, exactly,
  buys −0.21 ms (modelled). PDL already removed the gaps; the host's lead is reset by the route read-back in every
  layer, so fewer launches mostly wait sooner. Fused with the read-back removed it is −0.67; with misses gone too,
  −1.30.
- **Top three levers after the traces** (ms per step at planning C1 T = 1, modelled):

| # | Lever | ms per step | Identity | Effort |
|---:|---|---:|---|---|
| 1 | Split-verify normaliser: q fold hoisted off the critical path, loads prefetched in the fold | −0.1 to −0.2 (T = 1) | bit-exact (same fold order) | 1–2 d |
| 2 | Expert misses at planning contexts: planning-aware cold plan, then an adaptive cache cap | −0.2 to −0.4 (ceiling −0.57) | bit-exact decode (placement only); prompt hashes gated | 2–5 d |
| 3 | Exact launch-fusion groups (`prepare` into `mx_project`, pollers into consumers, signals into producers, sum into the router / mix / qkv consumers) | −0.15 to −0.21 (−0.45 to −0.67 with the optimistic dispatch, §3c) | bit-exact | 4–6 d |

- **The vLLM trace comes first** ([plan](../../benchmarks/harness/plans/planning-gap-round2.md) step 1):
  nsys on vLLM's planning C1 T = 1 decode, its CUDA graph traced per node, ≤ 25 min of GPU time with the new
  `VLLM_EXTRA_COMPOSE=nsys-vllm.yml` and `vllm_nsys_arm.sh`; `nsys_vllm_step.py` gives its per-component table.
  Our own post-PDL step is captured in the same session (≤ 15 min): NT's SQLite is gone, and every number above
  comes from pre-PDL captures with PDL modelled.

## 1. The gap after PDL and the split

tok/s = tokens per step ÷ step time.

| Δ against vLLM | Seed 1000 | Seed 20261210 |
|---|---:|---:|
| tok/s | −10.3 % | −11.2 % |
| Tokens per step | −16.1 % | −14.7 % |
| Step | −6.5 % (ours shorter) | −3.9 % |

- **Our step is shorter, vLLM's is fuller.** vLLM verifies 6 rows every step; our gate verifies ~3.4 and gets
  0.5 fewer tokens per step. The gate is right on our cost curve (round 1 §2: `cap:5` −4.7 %); it is the cost curve
  that differs.
- **Per-step fixed cost** (step − rows × row cost):

| | Step | Rows | Row cost | Fixed part |
|---|---:|---:|---:|---:|
| White Whale, T = 1 | 15.77 | 3.44 | 0.93–1.00 (session H) | **12.3–12.6 ms** |
| vLLM, T = 1 | 16.86 | 6 | 0.87–0.93 (assumed; never measured) | **11.3–11.6 ms** |

  The fixed part is 0.7–1.3 ms above vLLM's, and every row costs 0.0–0.13 ms more. At our tokens per step the fixed
  part has to fall by ~1.6 ms; a lower fixed part also moves the gate deeper (more rows pay off), which this note
  does not model.
- **Acceptance per position is not the gap** (session K: identical on identical text). The head (code vs released)
  and T = 1 acceptance stay round 1's 8 % + 5 % residual.

## 2. Per-step ledger of our planning T = 1 step after PDL and the split

### 2.1 Method

- **Structure and GPU time per component:** N2 (greedy, 3.04 rows), every kernel classified by the NVTX phase of its
  launch ([`comp.py`](../../benchmarks/results/agents/planning-gap-r2-20261213/comp.py), 60 steps). The layer
  sequence ([`N2.layer-sequence.txt`](../../benchmarks/results/agents/planning-gap-r2-20261213/N2.layer-sequence.txt),
  layers 5 and 25) is the per-layer launch order used for §2.6.
- **Host per phase and the critical path:** session O's NT (T = 1, 3.44 rows, pre-PDL, pre-split) launch ledger and
  idle ledger.
- **After PDL and the split:** NT's untraced replay step 16.36 ms − 0.30 (PDL, session U) − 0.36 (split, session Q)
  = **15.70 ms**, against session U's measured 15.73–15.80 (seed 1000). PDL is charged to host/launch and back-to-back
  gaps, the split to `spec_verify_rows`.

### 2.2 Per layer (× 40)

GPU µs per layer are summed over both devices (traced, N2, 3.04 rows); "owner" = the device that holds the layer
(layers 0–19 device A, 20–39 device B), "peer" = the other.

| Component | Kernels | GPU µs / layer | Launches / layer | Runs on | On the critical path (NT, traced ms / step) |
|---|---|---:|---:|---|---:|
| Norm / QKV prep | `normalize_rows_v2`, `qkv_prep` | 5.6 | 2.0 | owner | in "owner attention" below |
| Attention core / indexer / compressor | `fast_keys/qk/softmax/pv_g2`, indexer, compressor | 25.6 | 6.3 | owner | 0.39 |
| Attention tail | `window_out_rot` | 1.9 | 1.0 | owner | (above) |
| Dense projection + split-K sum, attention | 7 × `prepare → mx_project → mx_sum`: `wq_a`, `wq_b` (TP halves), `wkv`, `wo_a`, `wo_b` (TP halves) | 127 | 22.1 | owner, peer for the TP halves | 0.98 |
| Residual / hyper-connections (×2) | `expand_prepare_v2`; side stream `stable_dot → mx_sum → mix_update` | ~28 | 8 | owner | 0.21 |
| Router + route read-back | `stable_dot → mx_sum → route_topk`, push of x and routes to the peer | 9.0 | 2.0 + 1 push | owner | 0.40 with the shared expert |
| Route read-back wait (host) | `cudaEventSynchronize` in `res_wait` | — | — | host | host blocked 24 µs per layer (0.96 ms per step); < 10 µs in 71 % of layer-steps |
| Shared expert | 3 × `prepare → mx_project → mx_sum`, `shared_swiglu` | 36 | 11 | owner | (in the 0.40) |
| Descriptors | `build_decode_descriptors_fast` per device | 6.0 | 2.3 | both | — |
| Expert pass | `rotate_input`, `project` (gate/up), `prepare_down`, `project` (down), `rotate_output` per device | 167 (~84 per device) | 10.6 | both (EP by parity) | 1.39 kernels + **0.82 flag waits** (one half waits for the other) |
| Collect epilogue | `scatter_peer`, `finish` | 1.8 | 2.0 | owner | — |
| Hop push / poll / signal / interleave | `hop_*` | 158, mostly poller spin | 15.0 | both | 0.12 push wire + 0.14 flag waits (attention) + 0.07 hop latency |
| Expert-miss fetches | H2D and P2P copies ≥ 8 MiB (~235 µs each) | — | — | copy engines | **0.81** (P2P 0.49, H2D 0.32); N2 0.53, NG 0.71 |
| **Host issue, traced** | attention 181 µs (41 launches), expand 23 (4), MoE entry 63 (15), `res_wait` 24, `res_acquire` 17 (2.5), `res_launch` 44 (14), `res_finish` 3 (1), between 33 (4.6) | | **82.6** | host | **10.78 ms per step** by the walker (attention issue 5.05, MoE entry 1.84, between 1.39, launch decisions 0.99, acquire 0.45) |

- **The layer is host-paced.** 391 µs of host per layer (traced) × 40 = 15.6 ms of the 18.84 ms traced step. The
  walker's host share overstates the lever (when the host is free, the GPU chain binds); the replay prices it (§2.4).
- **After PDL:** 2,452 launches per step carry the PDL attribute (session U): the dense, hop, residual and
  attention entry/tail chains above. Per layer that is ~0.3 µs of gap per edge and the drain/fill overlap:
  −0.30 ms per step measured. Launch counts are unchanged (3,560 per step).

### 2.3 Per step: the tail

Traced (NT, 3.44 rows), and the post-split estimate.

| Part | Traced ms | After the split (estimate) | Host round trips |
|---|---:|---:|---|
| Head: target logits halves, split argmax / scores | GPU 0.26 (A) + ~0.32 (B) | same | — |
| `spec_verify` | 0.617 (`spec_verify_rows`) | ~0.25–0.30 (`spec_verify_norm/part/finish`; session Q saved 0.32–0.40) | — |
| Head end → verify read-back returned | 0.664 | ~0.30 | 1 (verify read-back, 2 × rows floats) |
| Drafter forward: 3 MTP stages + drafter head | 1.255 (device B busy 1.13; `mx_project` 0.54 in 25 launches, experts 0.27, attention 0.16) | same | 3 (drafter route read-backs, `router_wait` 0.32 ms host) |
| Select: 9 sequential `markov_parts` (16 µs each) + `finish_parts`, confidence | 0.597 (device B busy 0.47, idle 0.12) | same | 2 (ids, confidence logits; 6 blocking copies in the window) |
| T = 1 draw: `markov_rows_batch`, `score_draft_rows`, `finish_draft_rows` | 0.048 kernels | same | — |
| Draft-id read-back and upload (pre-forward) | 0.117 (greedy 0.031) | same (device feed −0.02 to −0.04, not promoted) | 1 |
| Step tail host before layer 0 | 0.065 | same | — |
| **Drafter window total** | **1.85** (device A busy 0.45 + 0.49 poller spin) | same | |

- **The drafter window is GPU-bound on device B.** Device B idles 0.12 ms in forward and 0.12 ms in select;
  device A has ~1.4 ms of idle in the window. The `D` scenario (drafter host free) is −0.03 ms (round 1).

### 2.4 Step total, untraced, after PDL and the split

| Part | ms | Source |
|---|---:|---|
| GPU dependency chain | 13.9–14.4 | NT `freeSRP` 14.23 − the split 0.36 = 13.9; built up: zero-row greedy chain ~10.9 (NG intercept, round 1 §3.6.1) + 3.44 rows × 0.92 + ~0.3 of T = 1 sampling kernels after the split = 14.4 |
| + host and launch remainder after PDL | 1.1–1.8 | NT `freeSRP` 2.13 − PDL's 0.30 = 1.8; N2 `freeSRP` with PDL in force 1.12 |
| = step | **15.7** | measured 15.73–15.80 (seed 1000) |

### 2.4.1 What the host and the misses are worth with PDL in force (replay, N2 and N7)

[`N2.replay-r2.txt`](../../benchmarks/results/agents/planning-gap-r2-20261213/N2.replay-r2.txt),
[`N7.replay-r2.txt`](../../benchmarks/results/agents/planning-gap-r2-20261213/N7.replay-r2.txt); Δ against `P`.

| Scenario | N2 (3.04 rows) Δ ms | N7 (8.01 rows) Δ ms | Meaning |
|---|---:|---:|---|
| `P` (today) | 15.030 ms | 19.704 ms | untraced 15.446 / 20.131 |
| `freeP` | **−1.02** | −1.15 | host infinitely fast: the host and launch floor |
| `freeSRP` | −1.12 | | + async in-layer copies, no route wait |
| `PR` | **−0.44** | −0.50 | no route read-back wait, GPU unchanged |
| `PX` | **−0.57** (H2D only −0.23, P2P only −0.33) | **−0.84** | every expert fetch free |
| `PT` | −0.14 | | step-tail host free |
| `PE` | −0.23 | | launches 0.5 µs cheaper |
| `SP` | −0.15 | | async Engram unpack + layer-19 hand-off |
| `AP` | −0.42 | | attention/dense/router graphs at 12 µs per replay (measured +1.5 ms in session Q: killed) |
| `PG` (exact groups, §3a) | **−0.21** | −0.16 | 1,203 launches per step joined |
| `PGR` | −0.67 | | |
| `PGRX` | **−1.30** | −1.60 | |
| `freePX` | −1.67 | | |

- **Misses are the largest single item.** NT carried more fetch on the path than N2 (0.81 against 0.53 ms traced),
  so the T = 1 value can be above N2's −0.57.
- **Fusion and the read-back stack:** `PG` + `PR` = −0.65 against `PGR` −0.67. Both are capped by the same host
  floor.

### 2.5 Host round trips per step (blocking)

[`N2.roundtrips.txt`](../../benchmarks/results/agents/planning-gap-r2-20261213/N2.roundtrips.txt) (greedy, deduplicated
by correlation id) plus the T = 1 additions of round 1 §10.1.

| # per step | Round trip | Host blocked (traced) | Why it exists | Removable by |
|---:|---|---:|---|---|
| 40 | Route read-back, `res_wait` (`cudaEventSynchronize`) | 0.33 ms (+ lead reset every layer) | host acquires (LFU touch, uploads misses), fits the expert grids | §3c optimistic dispatch |
| 3 | Drafter route read-back (`router_wait`, one per MTP stage) | 0.32 ms | host decides the drafter's expert groups | device-side drafter dispatch (GPU-bound window: ≤ −0.03) |
| 2 | Select: draft ids and confidence logits (36 B each) | 0.48 ms (mostly waiting for the GPU) | host gate fixes L | §3b device gate (merges into one) |
| 1 | Commit / verify read-back (12 B greedy; 2 × rows floats at T = 1) | 0.26 ms | host commits tokens, schedules | no (it ends the step) |
| 1 | T = 1 draft-id read-back (128 B) | in the 0.117 ms pre-forward | verify forward's ids from the host | device feed (built, −0.02 to −0.04) |
| 2 | Layer-19 → 20 hand-off (245 KB D2H + 288 B) | 0.13 ms | `move_activation` synchronous | `S` (async hand-off) |
| 2 | Engram unpack H2D at layers 0 and 13 (10 KB, pageable) | 0.16 ms | synchronous pageable copy | `S` (pinned ring + async) |
| ~14 | Event syncs on completed events (tail 5, attention 7, layer 19 2) | 0.02 ms | bookkeeping | not worth it |
| **~52** (+14 trivial) | | | | |

### 2.6 Launch groups that could be one launch

From the layer sequence (layer 5, owner A; the 61-launch indexer layers add compressor and indexer kernels):

| Group (same stream, adjacent) | Per layer | Exact fusion | Modelled (`PG`, one group alone) |
|---|---:|---|---:|
| `prepare → mx_project` (BF16 rounding of the input) | 10 | yes: `mx_project`'s `Fused` B path already rounds the FP32 input on the fly | −0.09 (453 launches) |
| `mx_project → mx_sum` (split-K sum in the last CTA) | 10 | yes (`WW_FUSED_GEMV`, ordered) but **slower** if the serial sum costs > 0.55 µs per projection (1 µs: +0.13 ms; 2026-11-30: −4–5 % at C4/C6) | −0.15 at 0 µs, −0.02 at 0.5 µs |
| `stable_dot → mx_sum` (router, HC) | 3 | yes, same serial-sum caveat (`WW_STABLE_DOT_WS` uses `mx_sum`) | −0.04 |
| `hop_poll → hop_interleave_split / prepare / scatter_peer` (the consumer spins first) | 5 | yes (no arithmetic) | −0.07 with the next row (428 launches) |
| `mx_sum / normalize_rows_v2 / rotate_output → hop_push / hop_signal` (producer publishes) | 5 | yes (last-CTA release) | (above) |
| `mx_sum → route_topk / mix_update / qkv_prep / normalize_rows_v2` | 4 | yes if the consumer's row reduction runs in the last CTA of the sum | −0.05 (157) |
| 9 × `markov_parts → finish_parts` (drafter select) | 0.45 | yes (grid-wide barrier, same per-position code) | **−0.002**: GPU-bound, 9 × 16 µs of L2-bound head reads |
| Expert pass, 5 → 1 per device | 4 | not proven: cooperative phases as `WW_FETCH_LATE_ONE` (rejected: +0.5 / +0.8 % alone) | −0.15 (389) |
| Attention core, 5 → 1 | 4 | no (block decompositions change) | −0.06 (121) |
| **Exact set** (`prepare`, dot, hop, entry, markov) | **~30** | | **−0.21** (1,203 launches, 34 %) |

## 3. Candidate levers

Each with mechanism, modelled ms per planning C1 T = 1 step, identity class, effort, risk and how to measure it.

### (a) Launch fusion on the decode path

- **Mechanism:** §2.6. Build order by value per day: (i) `prepare` into `mx_project` (a `RoundB` template flag on
  the plain kernel; the `Fused` instantiation already reads FP32 and rounds per element), (ii) pollers that spin
  inside their consumer and producers that publish in their last CTA (hop wires), (iii) the sum's consumers.
- **Modelled:** −0.21 ms all exact groups (N2 upper bound; ~−0.15 at the PDL calibration), −0.45 to −0.67 if the
  route read-back goes too (§3c). Launch removal is worth ~0.17 µs per launch here, against the 0.5 µs per launch of
  a 1.75 ms / 3,560 average: PDL already took the same-stream gaps, and the per-layer route wait re-synchronises the
  host.
- **Not worth building:** the `markov_parts` chain (−0.002) and a fused GEMV with a serial last-CTA sum (break-even
  0.55 µs per projection; re-measure only with a parallel ordered sum, round-1 owner-phase item E).
- **Identity:** bit-exact (same arithmetic, order and data; only launch boundaries move). **Effort** 4–6 d.
  **Risk** low–medium (hop flag protocol inside kernels; the PDL static check must cover the new kernels).
- **Measure:** runtime flag `WW_DECODE_FUSE=prep,hop,entry`; `plan1` greedy hash; T = 1 identical text; `/metrics`
  launches per step (new counter) must drop by ≥ 1,000.

### (b) The drafter tail (1.85 ms traced per step for ~2.7 tokens)

| Item | Mechanism | Modelled | Identity | Effort / risk |
|---|---|---:|---|---|
| b1 Drafter dense split over both cards | `mx_project` on device B is 0.54 ms in 25 launches; N-split the large MTP projections like the target's `wq_b`/`wo_b` (each output on one card, same K order), one gather hop each | −0.15 to −0.25 (estimate: half of 0.54 minus 3–6 hops of ~8 µs) | bit-exact (N-split) | 5–8 d / medium |
| b2 Overlap with the next step | Not possible: the next proposal needs this step's verified tokens and target taps | 0 | | |
| b3 Weight prefetch on the idle card | Device A idles ~1.4 ms in the window: prefetch layers 0–1's dense weights into its 128 MB L2 (a read-only kernel on a side stream, no copy) | −0.02 to −0.05 (estimate) | bit-exact | 1–2 d / low; microbench first |
| b4 Device-side gate | The policy (`fixed:0.4+survival:0.2`) runs on device after the confidence kernel; the T = 1 draw takes L from device memory; the host reads ids, L and the sampled chain in **one** copy after the draw instead of three round trips | −0.05 to −0.10 (device B idle in select 0.12 + pre-forward 0.09) | bit-exact only if the device sigmoid equals the host's f32 `1/(1+exp(-x))` for every finite f32 (an exhaustive 2³² GPU test, ~1 s); greedy text never depends on L; else a T = 1 output class | 2–3 d / medium |
| b5 Fuse the 3-stage chain | Each MTP stage is a full layer (attention, MoE with a route read-back); stages are sequential by construction | ~0 (GPU-bound) | | |
| b6 `markov_parts` fusion | §2.6 | −0.002 | | drop |

- **What vLLM's DSpark costs per step:** unknown. Its whole step minus 6 rows at our slope (0.93–1.00) leaves
  10.9–11.3 ms for target fixed cost + drafter + sampling; ours is 12.3–12.6. vLLM presumably runs the drafter inside
  the decode graph on both cards (TP2). Plan step 1 measures it.

### (c) Route read-back elimination for miss-free layers

- **Value at zero GPU cost:** `PR` −0.44 ms (N2), −0.50 (N7); with fusion −0.67, with misses gone too −1.30.
- **Why F2b lost +2.0 ms at 404k** (r68, `WW_RESIDENT_NOWAIT`):
  - **No lead to win there.** At 404k the host waited 91 µs per layer at the read-back: the read-back was already
    hidden behind long attention. Any device-side cost was pure loss.
  - **It still synchronised.** The path waited on a counts mirror every layer (`ds_desc_counts_wait`), then read the
    routes and acquired: the round trip moved, it did not go away.
  - **It added GPU latency before the experts.** Device builders ran before the expert kernels on fixed-geometry
    grids: ~50 µs per layer measured in total (not traced).
- **At 50k the premise differs:** the host lead is < 10 µs in 71 % of layers, so the read-back is on the path. The
  lever pays only if the device path adds ≤ ~5 µs per layer.
- **Design (optimistic dispatch, "fetch-split without the wait"):**
  1. After `route_topk` the owner stream runs `build_decode_descriptors_fast` straight away (it already reads the
     device slot table; `WW_GPU_SLOT_TABLE=1`), marking slot-less routes as late.
  2. The expert pass launches on upper-bound grids (rows × 6 jobs per device, empty CTAs exit; `WW_EXPERT_GRID_FIT`
     today fits the grid from the host's routes).
  3. A late pass is always enqueued and spins on a host-written job count (0 when nothing missed); the host reads the
     routes asynchronously, LFU-touches every routed expert (F2b's bookkeeping), uploads misses and publishes the late
     jobs. This is today's `WW_FETCH_SPLIT` late pass, with the first pass no longer waiting for the host.
  4. Collect and finish sum per route slot in the fixed order, whichever pass computed a row: bit-exact.
- **The miss rate decides it:** each miss layer pays the fetch either way, but the late pass's spin keeps the GPU
  waiting on the host there. At 11.5 % of layers with a miss (NT: 4,510 of 39,200 layer-steps) the optimistic path is
  the common case, but lever (g) should come first.
- **Identity:** bit-exact if the slot order and the collect order are kept (F2b's CPU bookkeeping test extends).
  **Effort** 8–12 d. **Risk** high (F2 / F2b history; spin-on-host-flag kernels; arena-v2 audit).
- **Measure:** first a trace of the F2b path at 50k on the post-PDL image (`WW_RESIDENT_NOWAIT=1` is merged
  default-off and boot-only: one cold traced arm) to attribute its per-layer cost. Build only if the device-side cost
  per layer in that trace is ≤ 10 µs.

### (d) Two-GPU overlap

Traced NT step 18.84 ms: both cards working 4.87, A alone 4.37, B alone 6.22, neither 3.38 (pollers' spin counted as
waiting).

| Item | Mechanism | Modelled | Identity | Effort / risk |
|---|---|---:|---|---|
| d1 Cross-layer pipelining under today's split | The next layer's first work (`wq_a` on the owner, then the peer's `wq_b` half) needs this layer's full output after collect and finish: nothing independent to start early except weight reads | ~0 (weight prefetch only, §b3) | — | — |
| d2 Shared expert on the idle card | The peer idles from its MoE-entry poll to its expert pass while the owner runs the shared expert (36 µs per layer) and the host reads routes. Run it on the peer from the x it already receives; return its output as a separate block in the collect; `finish` sums in today's order | −0.10 to −0.25 (on-path router/shared/staging 0.40 ms; host-paced layers absorb part) | bit-exact | 3–5 d / low–medium |
| d3 EP flag waits (0.82 ms on the path) | Expert balance (session Q: exact, within noise) | — | | closed |
| d4 Head-parallel decode attention | Attention core is 25.6 µs per layer at 50k; the r4-6b design adds ~26 µs of host per layer | ≥ 0 at 50k (host-bound) | exact | parked (round 1) |
| d5 vLLM-style TP decode (every dense split, experts TP, all-reduces) | Halves the single-card dense/attention/residual time (~5.4 ms traced alone) but adds ~80 all-reduces per step and ~25 launches per layer on a host-bound step | −0.5 to −1.5 only with the host cost of fused groups or graphs; ≥ 0 today | new output class (all-reduce order) unless N-split + gathers | 4–8 weeks / high; parked |

### (e) Sampling path remainder (~0.25–0.35 ms after the split)

- **Where it is (inferred, plan step 1 measures it):** `spec_verify_norm` runs 8 warps × {p, q} × rows blocks of
  32 threads (~55 warps at 3.4 rows). Each lane folds `max_sum` over 505 entries in order, with one load and two
  `expf` per entry on a loop-carried dependency. With one warp per SM the loads are latency-bound: ~0.15–0.2 ms,
  which matches the 0.15–0.25 ms the split did not deliver (session Q).
- **e1 Hoist the q normaliser.** The q rows exist after the drafter's draw, ~13 ms before the verification. Run
  `spec_verify_norm`'s q half on a side stream of device B right after the draw (event-joined before
  `spec_verify_part`). Same kernel, same order: bit-exact. Removes half the norm from the path.
- **e2 Prefetch inside the fold.** Load 8–16 entries ahead into registers, then fold them in the same order. Same
  operations: bit-exact. Halves to quarters the p half.
- **e3 Device feed** (built, `WW_SPEC_SAMPLING_DEVICE`): −0.02 to −0.04, below its bar; keep off.
- **Modelled:** −0.1 to −0.2 ms per T = 1 step. **Effort** 1–2 d. **Risk** low. **Measure:** the existing
  `spec_verify_split_kernel_matches_the_single_block` GPU test (every output float equal) plus T = 1 identical text.

### (f) The vLLM kernel-level trace (first in the plan)

- **Never done.** Every vLLM entry in both rounds is its configuration or its step time.
- **How:** `vllm_reference.sh` with `VLLM_EXTRA_COMPOSE=benchmarks/harness/nsys-vllm.yml` (the recipe's entrypoint
  under `nsys launch --cuda-graph-trace=node`) and one arm `vllm_nsys_arm.sh` (planning half A, T = 1, seed 1000; a
  4 s capture 90 s into the first task). ≤ 25 min of GPU time; production restored by the driver's exit trap.
- **Analysis:** `nsys_vllm_step.py` (new; self-tested on N2 with `STEP_KERNEL=^gather_embed$`: it reproduces
  `nsys_overlap.py`'s both / alone / neither split to 0.03 ms,
  [`N2.vllm-step-selftest.txt`](../../benchmarks/results/agents/planning-gap-r2-20261213/N2.vllm-step-selftest.txt)).
  Per device and step: target-graph and eager kernels, kernel families (all-reduce, router, fused MoE / EXL3,
  attention, GEMM, norm, sampling, DSpark), copies, the largest idle gaps (CPU-expert waits show there), and the
  both / one / neither split.
- **What it settles:** vLLM's all-reduce cost, its MoE time at 6 rows (its row cost), its drafter, its idle and
  CPU-expert waits per step. Each of our components in §2.2–§2.3 then gets a measured counterpart.

### (g) New: expert-miss stalls at planning contexts

- **Measured (NT `/metrics`, 980 steps):** 5,455 misses, 5,551 evictions, 4,510 fetch-split layers: **5.6 misses
  per step, 11.5 % of layer-steps fetch**. The cache is full (12,806 of 12,902 slots; `WW_MOE_CACHE_GIB=80` per
  card); the static hot set (`WW_HOT_PIN=1`, 10,460 experts) comes from earlier, coding-dominated routing counts, and
  the rest is an LFU region that churns on planning prose.
- **On the path:** 0.81 ms per step traced (NT), modelled −0.57 (N2) / −0.84 (N7, 8 rows) if every fetch were free.
  The early-copy variant (`WW_FETCH_EARLY`, session M) moved 92 % of H2D copies earlier and gained 0.02 ms: the copy
  duration, not its start, is on the path.
- **vLLM:** has no fetch stall in this form: its misses run on the CPU experts (`EXL3_CPU_EXPERTS=1`) while the GPU
  continues.
- **Options:**

| Item | Mechanism | Modelled | Identity | Effort / risk |
|---|---|---:|---|---|
| g1 Planning-aware cold plan | `WW_EXPERT_STATS` on planning runs (T = 1, both seeds) + the coding stats → `tools/make_plan.py` with planning weight; same hot-set size | −0.1 to −0.3 (if misses halve) | decode bit-exact (residency only); prompt path: gate the prime and `plan1` hashes (cold-plan experts take the ring path in prompts) | 1–2 d + 1 stats session / low |
| g2 Adaptive cache cap | Let the LFU region grow above 80 GiB while the live contexts are short (VRAM free above the headroom), evict back on KV growth through the existing capacity path; all 15,360 experts need +2,458 slots, ~+15.6 GiB per card at ~12.7 MiB per expert | −0.2 to −0.5 (most misses gone at C1) | bit-exact (residency only) | 3–5 d / medium (C6 404k VRAM floor: 100–500 MiB) |
| g3 Run a P2P miss where the expert lives | 0.33 ms of the modelled 0.57 is P2P fetches: compute on the card that holds the slot, return the rows in the collect | ≤ −0.33 | exact if the collect order holds | 3–5 d / medium; needs the fetch source attributed first |
| g4 CPU experts for misses (vLLM's way) | `WW_CPU_EXPERTS` exists (lost on six 404k contexts) | unknown at C1 | exact if the CPU kernel's arithmetic matches; it does not today | large |

- **Measure:** `/metrics` `expert_cache.misses` and `decode_moe.fetch_split_layers` per step on planning T = 1, plus
  the critical-path fetch time in the step-1 trace. Kill if misses per step do not fall by ≥ 40 %.

### Summary

| Lever | ms per step (planning C1 T = 1) | Identity | Effort | Risk | Rank |
|---|---:|---|---|---|---:|
| f vLLM trace + our post-PDL trace | measurement | — | 1 GPU session | low | 1 |
| e1 + e2 split-verify normaliser | −0.1 to −0.2 (T = 1) | bit-exact | 1–2 d | low | 2 |
| g1 planning-aware cold plan | −0.1 to −0.3 | bit-exact decode | 1–2 d | low | 3 |
| a exact launch-fusion groups | −0.15 to −0.21 | bit-exact | 4–6 d | low–medium | 4 |
| g2 adaptive cache cap | −0.2 to −0.5 | bit-exact | 3–5 d | medium | 5 |
| d2 shared expert on the idle card | −0.10 to −0.25 | bit-exact | 3–5 d | low–medium | 6 |
| b1 drafter dense split | −0.15 to −0.25 | bit-exact | 5–8 d | medium | 7 |
| b4 device-side gate, one read-back | −0.05 to −0.10 | exact if the sigmoid matches (exhaustive test) | 2–3 d | medium | 8 |
| c optimistic resident dispatch | −0.3 to −0.44 (−0.67 with a, −1.30 with a + g) | bit-exact | 8–12 d | high | 9 (after g) |
| g3 miss on the holding card | ≤ −0.33 | exact | 3–5 d | medium | after the trace |
| b3 L2 prefetch on the idle card | −0.02 to −0.05 | bit-exact | 1–2 d | low | optional |
| d5 TP decode | −0.5 to −1.5 with a host fix, ≥ 0 today | new output class | weeks | high | parked |
| `markov_parts` fusion, fused GEMV (serial sum), drafter graph | ~0 or worse | | | | dropped |

**Program arithmetic (modelled, seed 1000, 2.662 tokens per step):**

| Set | Δ ms | Step | tok/s |
|---|---:|---:|---:|
| Today | — | 15.77 | 168.8 |
| Ranks 2–4 (cheap, exact) | −0.35 to −0.7 | 15.1–15.4 | 173–177 |
| + ranks 5–8 (rank 5 adds only what rank 3 left of the −0.57 miss ceiling) | −0.75 to −1.6 | 14.2–15.0 | 177–188 |
| + rank 9 (`PGR` − `PG`: −0.3 to −0.46 more, capped by the host floor) | −1.05 to −2.0 | 13.8–14.7 | 181–193 |

These are upper-bound-leaning (the replay over-predicted PDL 1.4× on N2). A cheaper step also lets the gate go
deeper, which is not in the table.

## 4. C3 (aggregate 255 against 322, provisional)

- **Every lever here is per step** and C3 steps are longer (~25–27 ms): host and launch removal is worth more per C3
  step (round 1: `free` −1.75 at C3).
- **Misses grow with sessions:** distinct experts per layer go 19 → 40 from C1 to C3 (session D); lever g is worth
  more there, and c's fix-up share rises with it.
- **The shared expert and the drafter split** apply per step unchanged; the sampling remainder scales with sampled
  sessions per step.

## 5. Open questions this study could not close

- **vLLM's per-component step:** plan step 1.
- **Our post-PDL step:** NT's SQLite is gone; every N2 delta is pre-T = 1 and pre-PDL-calibrated. Plan step 1
  re-captures and the replay is re-run with the new scenarios.
- **The P2P expert fetches' source** (> 4 MiB peer copies in decode; ~3.9 per step on device B): the step-1 trace
  attributes them (call stacks) before g3 is designed.
- **The split normaliser's real cost:** inferred from session Q's shortfall, not traced.

## Raw data

[results/agents/planning-gap-r2-20261213/](../../benchmarks/results/agents/planning-gap-r2-20261213/), all from
session H's N2 / N7 SQLite exports (not committed: they embed the target environment):

| File | Contents |
|---|---|
| `run_replays.sh` | Re-runs everything below (~4 min, CPU) |
| `N2.replay-r2.txt`, `N7.replay-r2.txt` | `nsys_host_replay.py` scenarios with PDL in force (§2.4.1) |
| `N2.replay-groups.txt` | `PG` per fusion group, the fused-sum penalty sweep, `PX` by copy kind (§2.6) |
| `N2.components.txt` (`comp.py`) | GPU µs and launches per component per device (§2.2) |
| `N2.roundtrips.txt` (`syncs.py`) | Blocking host calls per step by phase and layer (§2.5) |
| `N2.layer-sequence.txt` (`seq.py`) | Kernel order of layers 5 and 25 (§2.6) |
| `N2.vllm-step-selftest.txt` | `nsys_vllm_step.py` on N2 (`STEP_KERNEL=^gather_embed$`) |

## g1 and g2 built (2026-12-13)

Branch `feature/planning-cold-plan`: the plan tool, a cache simulator, a provisional planning-weighted plan and the
adaptive cap (default off). CPU only, no GPU run. Plan: [planning-cold-plan](../../benchmarks/harness/plans/planning-cold-plan.md).
Raw data: [results/agents/planning-cold-plan-20261213/](../../benchmarks/results/agents/planning-cold-plan-20261213/)
(`run_sim.sh` re-runs everything below in ~1 min; output `sim.txt`).

### What the recorded counts show

- **Provenance of `plans/cold-local.json`:** `tools/make_plan.py` on
  [`nov29-coding-expert-stats.json`](../../benchmarks/results/agents/e0-e2-20261205/nov29-coding-expert-stats.json)
  (4,900 cold) reproduces it exactly, so that file is the production plan's source (the
  [balance note](expert-balance-2026-12-12.md) took it for lost).
- **Planning routing on the production plan:** session Q's stats boot
  ([`S4stats/runs/expert-stats.json`](../../benchmarks/results/agents/session-q-20261212/S4stats/runs/expert-stats.json),
  planning T = 1, halves A + B, seed 1000 only) puts **20.5 %** of planning decode routings on cold-plan experts
  (coding: 0.17 %).
- **Measured misses (session U, `/metrics` deltas per planning half):**

| Seed | Misses per step | Fetch layers per step | Distinct experts per layer pass | Free VRAM per GPU (`/metrics gpu`) |
|---|---:|---:|---:|---|
| 1000 (halves A / B) | 6.3–6.6 / 5.7–6.4 | 5.0–5.2 / 4.7–5.2 | 16.0 / 15.7 | 1.0–1.4 GiB |
| 20261210 (halves A / B) | 7.2–7.3 / 5.8–6.0 | 5.6–5.7 / 4.9–5.0 | 16.3 / 16.0 | 1.0–1.3 GiB (one sample 2.4 / 1.9) |

Source: `metrics-t1-*-before/after.json` in
[session U's runs](../../benchmarks/results/agents/session-u-20261213/U/runs/), C and P arms without the discarded W pass (PDL changes no residency; the repeated arms replay the same text,
and the misses do not fall on repeat: the LFU region is too small for planning's cold working set, not cold).

### g1: the plan tool and the planning-weighted plan

- **`tools/make_plan.py`** takes `stats[:weight] ... <cold count>`. With several files each file's scores are divided
  by the file's total first, so the weights are shares; one file gives the old output.
- **`plans/cold-planning.json` (provisional):** coding stats × 1 + planning stats (seed 1000) × 1, 4,900 cold, hot set
  5,223 / 5,237 per GPU (production 5,219 / 5,241).

| Cold share of decode routings | `cold-local` | `cold-planning` |
|---|---:|---:|
| Planning (session Q, seed 1000) | 20.53 % | 2.89 % |
| Coding (Nov 29 stats) | 0.17 % | 1.18 % |

### The cache simulation (`tools/expert_cache_sim.py`)

- **Model:** the pinned hot set per GPU, the LFU region (80 GiB = 6,451 slots per GPU, minus the hot set, minus
  `--draft-slots` drafter experts on GPU 1), lifetime counts, one touch per distinct expert per layer pass, no eviction of
  a slot touched in the same pass. No per-step routing traces exist, so each step draws independent rows from the
  per-layer decode frequencies (no locality between tokens: an upper bound on misses).
- **Calibration:** 2.85 rows per pass gives 15.85 distinct experts per pass (measured 15.7–16.3). The drafter's share of
  GPU 1's slots is not recorded; 288 slots puts the production plan at 6.34 misses per step (measured 6.3–6.6, seed 1000).
- **Run:** 2,000 coding steps, then 4,000 planning steps; misses per step over the planning phase's second half.

| Setting | `cold-local` | `cold-planning` | Fewer misses |
|---|---:|---:|---:|
| Drafter 384, 2.85 rows (seed 1 / seed 2) | 7.57 / 7.62 | 4.54 / 4.63 | 40.0 % / 39.2 % |
| Drafter 384, 3.4 rows | 8.91 | 5.43 | 39.1 % |
| **Drafter 288 (calibrated)** | **6.34** | **4.11** | **35.2 %** |
| Drafter 192 / 0 | 5.33 / 4.02 | 3.74 / 3.05 | 29.8 % / 24.1 % |
| Planning weight 0.5 / 2 / 4 (drafter 384) | 7.57 | 4.57 / 4.49 / 4.47 | 39.6 / 40.6 / 40.9 % |
| Coding fixture after planning (drafter 384) | 0.54 | 1.15 | −113 % (more misses) |

- **Verdict (predicted, in-sample):** 24–41 % fewer planning misses, 35 % at the calibrated point: **at or below the
  kill line (40 %)**. The plan is built from the same seed it is scored on, so the hold-out (seed 20261210) can only be
  lower. Coding misses roughly double (0.54 → 1.15 per step, ~+0.06 ms per coding step at ~0.1 ms per miss).
- **Why it saturates:** with the hot set fixed at 10,460 experts the LFU region holds ~2,050 cold experts; planning's
  cold mass beyond them is a broad tail (the best 2,400 cold experts of `cold-local` carry 20.0 of its 20.5 %). A better
  hot set moves the tail, it does not shrink it. A per-GPU skew of the cold set (larger LFU on GPU 1) changed nothing
  (35.3 %).
- **What the GPU decides:** the simulation has no token locality, so it is a screen, not the verdict. The plan's
  session collects the seed-20261210 stats first and runs g1 only if the hold-out simulation stays at 30 % or more.

### g2: more slots matter more than a better plan

| Extra GiB per GPU (drafter 384) | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| `cold-local` misses per step | 7.57 | 6.13 | 4.88 | 3.10 | 1.22 | 0.14 |
| `cold-planning` misses per step | 4.54 | 3.93 | 3.41 | 2.46 | 1.08 | 0.14 |

- +4 GiB per GPU alone removes 59 % of the modelled misses, more than g1; +8 GiB removes 84 %.
- **The room is the open number.** In session U's planning arms the GPUs had 1.0–1.4 GiB physically free (after the
  six-404k prime, sessions resident), about the 1 GiB headroom. The cache's own view adds pooled slot slack, which
  `/metrics` did not report. The new `expert_cache.capacity_free_mib` reports it; the plan reads it in its control arms
  before any g2 arm.

**Built (runtime flags, default off; [CONFIGURATION.md](../../CONFIGURATION.md)):**

| Piece | What |
|---|---|
| `WW_MOE_CACHE_ADAPTIVE=0\|1` | Full slots may grow above `WW_MOE_CACHE_GIB` into VRAM free beyond headroom + reserve |
| `WW_MOE_CACHE_MAX_GIB` | Upper bound per GPU in whole GiB (unset = VRAM only) |
| `WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB` (2048) | Kept free beyond `WW_MOE_HEADROOM_MIB` for allocations that do not reserve first |
| `/metrics expert_cache.above_budget`, `.capacity_free_mib` | Slots above the budget; the free VRAM the last full-slot capacity check saw |
| Code | `src/moe/adaptive_cap.rs` (rule + unit tests); one hook in `DeviceCache::capacity` |

**Hook points and why retreat comes first:**

- **Growth** happens only in `DeviceCache::capacity` for full slots: `capacity = max(today's capacity, slots_above_budget(resident, free before reclaim))`.
  `slots_above_budget` never returns a count that leaves less than headroom + reserve free (unit test over a grid).
- **Retreat** uses the existing paths, all of which run before the allocation they serve:
  - `MoeCache::reserve` / `reserve_transient` (KV prepare in `attention.rs`, dense uploads, peer index, TP2 rank I/O)
    evict LFU slots before allocating;
  - the scratch preflight and `recover_scratch` evict before a large plain allocation;
  - the next full-slot capacity check evicts down to what fits, and while slots above the budget are resident it does
    so instead of reclaiming pooled transients (`reclaim_allowed`);
  - TP2 prompt rank-shard checks use the plain budget, so a long prompt's first MoE layer returns the cache to 80 GiB.
- **Why the six-404k floor is untouched:** with less than headroom + reserve free, `slots_above_budget` returns nothing
  and the capacity rule is today's. Growth never pushes free VRAM below headroom + reserve, which is above today's
  long-context floor (the headroom alone).
- **Remaining risk:** the first prompt after a period above the budget evicts those slots synchronously (one-time fills
  and frees, watched by the C6 guard and the 25k wave), and decode steps that share a scheduler step with a TP2 prompt
  chunk regrow and lose slots per chunk (bounded by the misses they would have had anyway).
- **Identity:** residency only; every expert's arithmetic is unchanged, so decode is bit-exact. The prompt path does
  not change either (rank shards keep the budget; full-slot prompt groups read the same bytes from a slot).

## 6. Built: the split-verify normaliser levers e1 + e2 (2026-12-13)

**Built, not measured.** Branch `feature/verify-normaliser` from `main` `a97e1dda`; no GPU used. Lever (e) of §3, rank
2. GPU plan: [verify-normaliser.md](../../benchmarks/harness/plans/verify-normaliser.md). The flag names replace the
round-2 plan's placeholder `WW_SPEC_VERIFY_NORM=hoist,prefetch`.

| Flag (runtime, default off) | Lever | Mechanism |
|---|---|---|
| `WW_SPEC_VERIFY_HOIST_Q=0\|1` | e1 | The draw (`Runtime::markov_sample_batch`) launches the q half of the normalisers per session on a side stream of the drafting GPU; the verification runs only the p half and joins the side launch before `spec_verify_part` |
| `WW_SPEC_VERIFY_PREFETCH=0\|8\|16` | e2 | Each normaliser lane loads its next 8 or 16 entries (ids v, v + 256, …) into registers, then folds them in the plain order; the last < D entries take the plain loop |

Both act only while `WW_SPEC_VERIFY_SPLIT` is on. Registered in `/admin/flags`, CONFIGURATION.md, the harness
override and the TP2 profile (pass-through).

**Kernels (`native/sample.cu`):**

- New template `spec_verify_norm_x<Which, Prefetch>`: Which −1 = both halves (the plain grid), 0 = p only, 1 = q only
  (grid y = rows). The store address and the bonus-row rule are `spec_verify_norm`'s.
- The plain `spec_verify_norm`, `spec_verify_part` and `spec_verify_finish` are untouched. Compiled with build.rs's
  flags for sm_120f, all 20 functions of the old `sample.o` have byte-identical SASS in the new one; the 8 new
  instantiations are additions.
- At depth 8 the new kernel issues the 8 loads back to back (`LDG` at offsets 0x0–0x1c00); the plain loop issues one
  load per folded entry.
- `ds4_spec_verify_split` now calls `ds4_spec_verify_split_ex` with prefetch 0 and no hoist: the same three launches.

**Streams (e1):**

| Step | Stream | Action |
|---|---|---|
| Hoist | current (`ds_stream()`) | records `drawn` behind the draw's kernels |
| Hoist | side (per device, non-blocking, `ds_create_stream`) | waits `drawn`, runs the q half, records `done[slot]` (64 slots per device) |
| Verify | current | runs the p half, waits `done[slot]` (event wait, no host sync), then part and finish |

- The verify and draw kernels are plain launches, and event waits are full dependencies: the `ww_launch` PDL chains
  are untouched.
- Declined (the verification computes both halves): under a capture or prompt-lane stream, during a decode-graph
  recording, or with every slot held. Counted in `/metrics` `spec_sampling` `verify_hoist_declined`.
- A round dropped unverified still joins: `HoistedNorm`'s `Drop` makes the current stream wait the event before the
  buffer and the round's q rows (declared after it) return to the pool.

**Exactness evidence (CPU, 2026-12-13):** CPU models in `src/spec_verify_split/tests.rs`, run in a standalone crate
built from the same sources (the engine `cargo test` waits for the host build lock):

| Test | Cases | Result |
|---|---:|---|
| `prefetch_lane_visits_the_plain_ids_in_order` | 2,048 lane walks (36 vocabularies around the loop bounds, depths 8 / 16) | every walk = the plain walk |
| `hoisted_and_prefetched_normalisers_match_the_plain_launch_bit_for_bit` | 369 warp-state buffers (rows 1–9, 17, 64, 70; three temperature pairs; −inf, +inf, NaN entries; hoisted at every depth pair) | bit-identical to the plain launch |
| `split_with_normaliser_levers_matches_the_single_block` | 432 (case, row, arm, block count) results | equal to the single block bit for bit |

- The bit tests see the order: folding each prefetched block in reverse (a mutation of the model) fails all three.

**Remaining for the GPU session:** the two GPU tests with the new arms (`spec_verify_split_kernel_matches_the_single_block`,
`cuda_spec_sampling_verify_split_matches`), then the held bracket of the plan (promotion bar −0.08 ms per step at
both seeds with identical text).

## 7. Measured: the two traces of plan step 1 (2026-12-13, session Z)

[Session Z](../../benchmarks/reports/session-z-20261213.md) ran plan step 1 on `white-whale:7e6a429` (PDL + split) and the
vLLM recipe under `nsys-vllm.yml`. Raw outputs: [`trace/`](../../benchmarks/results/agents/session-z-20261213/trace/).
The text above stays as written; this section corrects §0 and §2 where the traces disagree.

**vLLM's step, per component (traced 16.58 ms; untraced 16.86, so node tracing does not distort):**

| Part | ms per step |
|---|---:|
| Target graph (1,418 kernels), span | 14.96 |
| of which GPU compute | 12.0–12.5 |
| of which Engram NVMe gather (host node, once per step) | 1.35–1.75 |
| of which CPU-expert waits (7.3–7.5 per step) | 1.14–1.19 |
| DSpark drafter graph (3 stages, 5 draws), both cards | 1.07 |
| Eager kernels + host between replays | 0.55 |
| Both GPUs working / one alone / neither | 12.77 / 1.08 / 2.80 |

**§2 checked against our post-PDL capture (NT2, traced 18.63, untraced 15.79 at `GPU_SCALE` 0.825):**

| §2 number | Then | NT2 | Verdict |
|---|---|---|---|
| Host and launch floor (`freeP`) | −1.02 (N2) | −2.41 to −2.96 | refuted: larger at T = 1 after PDL |
| Expert-miss fetch on the path | 0.81 traced (NT), `PX` −0.57 | 0.39 traced, `PX` −0.40 to −0.42; 3.4 uploads per step | refuted: about half |
| Drafter tail | 1.85 | 1.79 (forward 1.19, select 0.59) | confirmed |
| Verify after the split | ~0.25–0.30 | 0.217 traced | confirmed (low end) |
| Fusion groups `PG` | −0.21 | −0.48 to −0.90 | refuted: 2–4× larger |
| Route read-back `PR` | −0.44 | −0.31 to −0.48 | confirmed |
| P2P expert fetches (D6) | ~3.9 per step | none: the ≥ 8 MiB "PtoP" copies on device B are uploads from portable pinned host memory | the "miss on the holding card" item has no target |

- **Calibration:** `untraced` lands on the measured 15.77 ms only at `GPU_SCALE` 0.825 (earlier captures: 0.92–0.97).
  - PDL overlap is visible in the trace: 0.81 ms per step of same-stream overlap.
  - Every replay delta is therefore given at 0.825 and at 0.92.
- **vLLM's drafter** is 0.72 ms cheaper than our window. Our forward (1.19) is only 0.12 above vLLM's whole drafter;
  the rest is our select phase (9 `markov_parts`, 6 blocking copies). So the device gate (b4, plan step 8) moves
  above the dense split (b1, step 7).
- **vLLM's miss handling costs more than ours:** CPU experts 1.14–1.19 ms against our 0.40. Its step is shorter
  because:
  - its TP keeps both cards busy 77 % of the step (ours 26 %);
  - it verifies 6 rows;
  - two graph launches replace our ~3,530 launches.
- **Re-ranked plan steps:**
  1. 2 (normaliser, merged `e107106a`);
  2. 4 (fusion groups, −0.5 to −0.9);
  3. 3 (cold plan, ≤ −0.4);
  4. 9 (optimistic dispatch: `PR` precondition met, `PGR` −1.4 to −1.7 with step 4);
  5. 8;
  6. 7;
  7. 6;
  8. 5 (the miss ceiling of 0.40 leaves little after step 3).

## 8. Built: the exact launch-fusion groups (2026-12-13)

**Built, not measured.** Branch `feature/decode-fuse` from `main` `3e03ef82`; no GPU used. Lever (a) of §3, plan step 4
(ranked up by session Z, §7). GPU plan: [decode-fuse.md](../../benchmarks/harness/plans/decode-fuse.md).

`WW_DECODE_FUSE=<comma list of prep, hop, entry>` (runtime through `/admin/flags`, default off, empty = off). Read
once per decode step in the same window as `WW_PDL` (`Model::decode_group`'s target forward: no drafter, sampling
tail or prompt chunk); `src/decode_fuse.rs`, kernels and protocol in `native/decode_fuse.cuh`.

| Group | Joins (same stream, adjacent) | New kernel (an overload; the old kernel is unchanged) | Per layer | Per step, NT2 trace |
|---|---|---|---:|---:|
| `prep` | `prepare -> mx_project` in every plain packed projection (modes 4, 7) | `mx_project(FuseRound, ...)`: the `Fused` B path (FP32 input rounded per element), plain partials | 10 | 413 |
| `hop` | TP-input poller -> the peer's first projection launch; TP-return poller -> `hop_interleave_split`; collect poller -> first `scatter_peer`; `mx_sum ->` the direct TP return's `hop_signal` | `prepare(FuseSpin)`, `mx_project(FuseRound, Spin)`, `hop_interleave_split(FuseSpin)`, `scatter_peer_spin`, `mx_sum(FusePublish)` | 7 | 286 |
| `entry` | `mx_sum ->` q norm (`normalize_rows_v2`), router top-k, the two HC mix updates | `normalize_rows_v2(FuseSum)`, `route_topk_kernel(FuseSum)`, `mix_update(FuseSum)` | 4 | 156 |
| all | | | 21 | 855 |

- **Counts:** "per layer" from the layer sequence ([`N2.layer-sequence.txt`](../../benchmarks/results/agents/planning-gap-r2-20261213/N2.layer-sequence.txt),
  layers 5 and 25, the same pair rules as the built sites; test `counted_pairs_match_the_built_sites`). "Per step":
  the replay's `prep`, `hopb`, `entryb` groups on session Z's NT2 capture restricted to the 40 target layers
  (`FUSE_LAYERS=1`); over the whole step (head, drafter) the trace has 454 / 306 / 157 such pairs, which the armed
  window does not reach.
- **Not joined:** the hop pushes (`normalize_rows_v2 -> hop_push`, `wo_a`'s `mx_sum -> hop_push`, the collect push:
  their producers would have to store remotely, a different data path), the staging poller (its consumer comes after
  the route read-back, not adjacent), `mx_sum -> qkv_prep` (195 CTAs: a last-CTA consumer would serialise them), the
  signals of the opt-in direct modes other than the TP return (TP input, staging, collect; not production).

**Mechanism:**

| Group | How the launch boundary moves |
|---|---|
| `prep` | `project_impl` (native/dense.cu) skips `prepare` and launches the `RoundB` projection when the path is the plain packed one, the input is 8-byte aligned and `cols % 16 == 0` |
| `hop`, waits | `ds_hop_wait_take` does `ds_hop_wait`'s bookkeeping (pending check, sequence number) and hands the poller's arguments (`HopSpin`) to the consumer; every CTA's thread 0 runs the poller's loop on the same flag word (`ld.acquire.sys`, cyclic `>=`, backoff, timeout), then `__syncthreads` |
| `hop`, signal | `ds_hop_signal_take` assigns the sequence number as `ds_hop_signal` does; the peer's last `mx_sum` publishes with `hop_push_kernel`'s last-CTA pattern (system fence per CTA, counter, system fence, `st.release.sys`) |
| `entry` | The consumer's `*_tail` entry point registers it before the projection; `ds_project` launches the fused kernel instead of its plain `mx_sum` when the shape matches; the caller skips the consumer (`Tail::finish`) |

- **Entry geometry (no serial rows):**
  - q norm: a row is 5 whole CTAs of the sum (1280 / 256), the last of the 5 normalises it: one block per row, as before;
  - router: the last CTA runs 8 warps, one per token, as the separate kernel's single block (registered up to 8 tokens);
  - mix: one CTA of 64 × tokens threads, group t updates token t, as the separate kernel's block t (up to 16 tokens).
- **Fallbacks keep the stream position:** a wait the consumer cannot take runs as the plain poller before the first
  launch, a signal as the plain signal after the last (`ds_project_fused`), an unclaimed tail as the separate consumer.
- **Residency bound:** a spin-folded consumer keeps half of the device's resident threads free (`ds_hop_spin_fits`); a
  spinning consumer may wait for the other GPU, whose producer can need an SM here (the hop side-stream push). The
  one-CTA poller never held more than one block slot. Above the bound the plain poller runs (counted).
- **Declines** (`/metrics` `decode_fuse_declined_*`): decode-graph recording (every group: no fused launch is
  captured), grid (the residency bound), path (cuBLAS, `WW_FUSED_GEMV`, head GEMV, an entry batch above its cap, an
  unclaimed tail).
- **Boot:** `decode_fuse::init` allocates the entry counters (per device: 3 sites × 2 streams × 4,096 rows) and loads
  every fused instantiation (lazy module loading would otherwise load one inside a decode step, while a poller spins).

**PDL (`ww_launch`):** every fused kernel is launched through `ww_launch` with both instantiations.

| Fused kernel | Wait (first statement) | Trigger | As the parts |
|---|---|---|---|
| `mx_project(FuseRound)` | `ww_pdl_wait<Pdl, !Spin>` | last | `prepare` and `mx_project` both wait first and trigger last; with `Spin` the poller's `<Pdl, false>` (no check-mode early trigger) |
| `prepare(FuseSpin)`, `hop_interleave_split(FuseSpin)`, `scatter_peer_spin` | `ww_pdl_wait<Pdl, false>` | last | the poller waits, spins, triggers; the consumer's own wait is subsumed (the fused kernel already waited) |
| `mx_sum(FusePublish)` | `ww_pdl_wait<Pdl>` | last | `mx_sum` and `hop_signal_kernel` |
| `normalize_rows_v2(FuseSum)`, `route_topk_kernel(FuseSum)` | `ww_pdl_wait<Pdl>` | last | `mx_sum`'s |
| `mix_update(FuseSum)` | `ww_pdl_wait<Pdl>` | right after the wait | `mix_update`'s early trigger (`EARLY_TRIGGER`) |

- The static check (`pdl_wait_placement_static_check`) covers them: `scatter_peer_spin` joined `CONVERTED`, the wait
  list gained `ww_pdl_wait<Pdl, !Spin>();`, and a preload may name an overload through `static_cast<...>(`.

**Exactness evidence (CPU, 2026-12-13).** Tests in `src/decode_fuse_tests.rs`; SASS from build.rs's flags
(`-O3 -arch=sm_120f`), per-kernel instruction counts in
[`sass-evidence.txt`](../../benchmarks/results/agents/decode-fuse-r2-20261213/sass-evidence.txt).

- **Old kernels unchanged:**
  - `tools/sass_diff.py --base origin/main`: all 402 functions of the six units it compiles have byte-identical SASS
    (instructions, encodings, resource usage); 36 functions are new;
  - `parallel_dense.cu`'s 5 kernels: identical instruction text;
  - the tool now collapses whitespace runs: cuobjdump re-aligns every operand column when a longer instruction
    appears elsewhere in the object.
- **Shared bodies:** `mx_sum` and `prepare` now call `fuse_sum_elem` and `prepare_body`, which the fused kernels call
  too (their SASS stayed identical). `route_topk_kernel` and `update_mix` stay untouched: routing their bodies through
  a shared function changed their register allocation, so the fused kernels use verbatim copies, compared as text.
- **`prep`:**
  - `prep_rounding_is_bit_identical_for_every_f32`: all 2^32 FP32 inputs, both NaN rules. Rounding a BF16-exact value
    again is the identity, so `prepare`'s two roundings and the fused path's one give the same BF16;
  - `prep_b_operand_words_match_the_stored_copy`: the packed B words agree for every token, tile and lane;
  - SASS: the new kernel keeps the plain `mx_project`'s 5 `HMMA.16816.F32.BF16`, 20 weight unpacks and 4 partial
    stores; its B operand comes from 15 `LDG.E.64` and 10 `F2FP.BF16.F32.PACK_AB` (the `Fused` path's convert)
    instead of 10 BF16 loads.
- **`hop`:**
  - `hop_spin_and_publish_are_the_poller_and_push_protocols`: the spin's statements are the poller's; the publish is
    `hop_publish` token for token;
  - SASS of `hop_interleave_split(FuseSpin)`: the poller's 2 `LDG.E.64.STRONG.SYS`, 4 `CCTL.IVALL` (the acquire's L1
    invalidation), 2 `MEMBAR.SC.SYS` and `NANOSLEEP`, then `BAR.SYNC` and the plain kernel's 2 loads and 2 stores;
  - SASS of `mx_sum(FusePublish)`: `mx_sum`'s 29 loads and 1 store, then `hop_push_kernel`'s publish (`ATOMG` add
    and exchange, 2 `MEMBAR.SC.SYS`, `MEMBAR.ALL.SYS`, `STG.E.64.STRONG.SYS`);
  - `hop_spin_model_every_thread_reads_the_published_payload`: a threaded model (one acquiring thread per CTA, then a
    barrier), 300 rounds.
- **`entry`:**
  - `fused_kernels_run_the_separate_kernels_bodies`: the same `fuse_sum_elem`, `norm_row` and (copied) `update_mix`
    bodies at the separate launches' geometry;
  - `entry_router_rows_are_verbatim_copies_of_the_kernels`: both top-k row bodies equal the kernels' as text;
  - `entry_last_cta_schedule_matches_the_separate_launches`: the q norm's per-row last-CTA schedule, CTAs finishing
    in scrambled order, bit-equal to the separate launches.

**Not measured:** the replay keeps GPU work unchanged, but the fused kernels add some: each spinning CTA polls (the
poller polled once), the router and mix consumers wait for the whole sum, and `prep` moves two FP32 loads per B word
into the projection (the `WW_FUSED_GEMV` caveat of 2026-11-30, without its serial sum).

| `GPU_SCALE` | `prep` | `hop` | `entry` | all | all + `PR` |
|---|---:|---:|---:|---:|---:|
| 0.825 | −0.47 | −0.39 | −0.24 | −0.79 | −1.49 |
| 0.92 | −0.25 | −0.21 | −0.14 | −0.40 | −1.23 |

ms per planning step against `P`; raw: [`decode-fuse-r2/`](../../benchmarks/results/agents/decode-fuse-r2-20261213/).

**Tests run (2026-12-13, no GPU):**

| Suite | Result |
|---|---|
| Engine `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (host lock, commit `64bfa490`) | 774 passed, 124 ignored; integration 6 + 14 passed |
| of which new | 9 in `decode_fuse::tests` (the GPU one ignored), `decode_fuse_switches_at_runtime_and_is_read_per_step`, the extended `pdl_wait_placement_static_check` and arena allow-list test |
| `python3 -m unittest discover -s tests -p 'test_*.py'` | 371 OK (5 skipped) |
| Docs checks (`check_links`, `check_names`, `gen_configuration --check`, `gen_notes_index --check`) | clean |

**Remaining for the GPU session:** the four GPU tests of the plan (`cuda_decode_fuse_kernels`, the TP-wire and collect
hop tests with the fused arms, `cuda_decode_fuse_identity`), then the held bracket (promotion per group at −0.1 ms or
better at both seeds with identical text).

**Review correction (2026-12-13, [review](decode-fuse-2026-12-13-review.md)):**

- `prep_rounding_is_bit_identical_for_every_f32` checks an emulation, one NaN rule per run. `prepare` rounds with
  two different instructions (`F2F.BF16.F32`, then `F2FP.BF16.F32.PACK_AB`), the fused path with one `F2FP`; "both
  NaN rules" does not cover a mix of the two. `cuda_decode_fuse_kernels` now also feeds special inputs (subnormals,
  signed zeros, ties, infinities, NaN payloads) to both paths on the GPU.
- Under `hop`, a poller timeout counts once per timed-out CTA (`hop_fusion_timeouts`), not once per wait; the step
  still fails and fusion still turns off at the first one.
- The GPU plan gained a forward-progress stress step (1b: the cold six 404k prime and ~10 min of C6 decode, all
  groups on) before the bracket.

## 9. Measured: the normaliser bracket, the room probe and the g1 hold-out (2026-12-13, session AA)

Record: [session AA](../../benchmarks/reports/session-aa-20261213.md), image `white-whale:3e03ef8`.

- **Step 2 (e1 + e2), promoted as prefetch 8:**
  - GPU identity tests pass: split kernel 0 / 6,720 rows differ; end to end every arm equals the control,
    `verify_hoist_declined` 0.
  - Held bracket, planning C1 T = 1, Δ step ms against the control average at seed 1000 / 20261210:

    | Arm | Seed 1000 | Seed 20261210 |
    |---|---:|---:|
    | hoist (e1) | −0.121 | −0.097 |
    | prefetch 8 (e2) | **−0.204** | **−0.147** |
    | prefetch 16 | −0.208 | −0.148 |
    | hoist + prefetch 16 | −0.232 | −0.145 |

  - Texts and `spec_sampling` counters identical per seed. The prefetch carries the gain; the hoist adds nothing
    measurable on top of it.
  - Measured −0.15 to −0.20 ms against the 0.22 ms traced normaliser (session Z): most of the kernel's time was load
    latency.
  - Production: `WW_SPEC_VERIFY_PREFETCH=8` (the tie rule's simplest arm). Reopen the hoist with a trace that shows
    the normaliser above 0.15 ms per step after the prefetch.
- **Step 5 (g2), killed:** `capacity_free_mib` 1,039–1,215 MiB per GPU in 11 of 12 planning control halves (2,048 in
  one), room beyond headroom + reserve −1.0 to −2.0 GiB per GPU, `above_budget` 0 (review finding 2 confirmed).
- **Step 3 (g1), screen passed, measurement pending:**
  - the seed-1000 plan scores 35.1 % fewer misses on the seed-20261210 hold-out (in-sample 35.2 %);
  - `plans/cold-planning.json` is now the two-seed plan (simulated −35.2 / −35.0 %, coding 0.38 → 0.64 misses per
    step);
  - boot B (measured misses, kill below 40 % at either seed) did not fit the session;
  - the simulation overstates today's misses: 7.0–7.6 per step against 5.8–6.5 measured in the bracket's controls.

## 10. Measured: the drafter's select phase; the device-side gate not built (2026-12-13)

CPU only: session Z's NT2 capture (`white-whale:7e6a429`, planning C1 T = 1, traced), 219 drafter windows, through
the new [`nsys_select_phase.py`](../../benchmarks/harness/analysis/nsys_select_phase.py). Output:
[`NT2.select_phase.txt`](../../benchmarks/results/agents/session-z-20261213/trace/NT2.select_phase.txt). Plan step 8
(lever b4) asked for this measurement before any build.

### 10.1 What the 0.59 ms "select" is

Session Z's 0.594 ms is host clock: from the host's launch of the first `markov_parts` to the last read-back. Traced
µs per step, means (p10–p90 where given):

| Part | µs |
|---|---:|
| **The forward's GPU tail:** device B still runs the drafter forward when the host launches `markov_parts` | **311** (292–335) |
| **Device select span** (first `markov_parts` start → last copy end) | **279** (245–318) |
| of which kernels: `markov_parts` 144, `finish_parts` 20, `confidence` 9, T = 1 draw 48 (2.41 rows) | 222 |
| of which copies (3 × D2H, 36 + 36 + 126 B) | 1.5 |
| of which idle, copy 1 → copy 2 (ids, then confidence logits: the second round trip) | 17.9 |
| of which idle, copy 2 → first draw kernel (host gate, chain setup, draw launches) | 25.1 |
| of which idle, other (launch gaps, confidence → copy 1, draw → copy 3) | 12.1 |
| Copy 3 return to the host | ~4 |

- **The select phase is kernel-bound, not round-trip-bound.** On device B it is 279 µs: 222 µs of kernels and 43 µs
  of idle that the round trips cause.
- **Three synchronous copies per select, not six.** nsys records backtraced calls twice with one correlation id.
  `nsys_drafter.py` counted both rows until this change; it now keeps one
  ([`NT2.drafter-dedup.txt`](../../benchmarks/results/agents/session-z-20261213/trace/NT2.drafter-dedup.txt)). The
  same fix halves the forward's `cudaEventSynchronize` to 0.314 ms in 5 calls.
- **Host blocked per copy:** copy 1 443 µs, of which 439 waiting for the GPU to reach it; copy 2 8.8; copy 3 38.9, of
  which 34.6 waiting for the draw.
- **The first Markov position is 3× the others:** `markov_parts` position 1 42.7 µs, positions 2–9 12.4–13.1 µs
  (all 219 windows). This fits a 66 MB Markov head (129,280 × 256 BF16) read from DRAM once, then from L2.

### 10.2 Correction to §7: the drafter gap is in the forward

| Drafter (traced, device clock) | White Whale | vLLM (§7) |
|---|---:|---:|
| Forward (drafter `gather_embed` start → `markov_parts` start) | 1.50 ms | |
| Select (device span) | 0.28 ms | |
| Whole drafter | 1.78 ms | 1.07 ms (both cards) |

- §7 read "our forward is 0.12 ms above vLLM's whole drafter; the rest is select" from host-clock spans. On the
  device the forward is 0.43 ms above vLLM's whole drafter, and the select is 0.28 ms.
- So the drafter levers rank b1 (dense split; `mx_project` is 0.534 ms in 25 launches on device B) above b4 again.

### 10.3 What a device-side gate could remove

| Item | Traced µs | Note |
|---|---:|---|
| Copy 1 → copy 2 | 17.9 | Already removed, exactly, by `WW_DRAFT_BATCH_SELECT=1` (one read-back of ids and logits; r68, 2026-12-05: flat on the 404k coding fixture, not promoted) |
| Copy 2 → draw | 25.1 | b4's own part |
| Confidence → copy 1 | 3.9 | Replaced by the gate kernel (~2 µs) |
| **Ceiling** | **~45** | Traced. Untraced lower: the gaps hold traced API calls (`GPU_SCALE` 0.825 on this capture) |
| Cost: the draw with L on the device | +13 to +40 (estimate) | `ds4_markov_sample_batch` launches three kernels per drawn position. With L on the device the host must enqueue all 9 positions (2.41 used on average), so ~20 empty launches; or the draw becomes one kernel with a grid barrier per position (the shape of the dropped `markov_parts` fusion, §2.6) |

- **Net:** about −0.02 ms per step beyond `WW_DRAFT_BATCH_SELECT` (estimate), and at most −0.045 ms with it.
  - The plan's step-8 gate is −0.05 ms and its kill line −0.03 ms; this lever's promotion bar was −0.08 ms.
  - **Not built**, as the plan's measure-first rule says.
- **The free part:** add `WW_DRAFT_BATCH_SELECT=1` as an arm in the next held planning bracket (≤ −0.018 ms traced,
  exact). It is boot-only today; it reads its value per draft call through a `OnceLock`, so making it runtime is small.

### 10.4 The design, kept for a reopen

- **Fixed, depth, ramp:** `policy::as_traced` is strictly monotone in the f32 score. So `as_traced(s) < t` holds
  exactly when `s < b(t)`, where b(t) is the smallest f32 whose traced value is ≥ t.
  - The host computes b per position when it publishes the policy (a binary search over f32 bit patterns).
  - The kernel compares in f32, with no decimal conversion.
- **Survival:** needs the f64 product of `as_traced(s)` on the device, i.e. the shortest round-trip decimal of each
  score.
  - Two candidates per digit count k, from an exact `fma` two-product; then N / 10^k, one correctly rounded division
    for k ≤ 22.
  - That covers s ≥ 1e-13. A smaller factor ends the chain whenever C ≥ 1e-12; below that, decline.
- **The sigmoid cannot be bit-identical on every host.** The host computes f32 `1 / (1 + exp(-v))` through the
  platform libm: glibc's `expf` is not correctly rounded (≤ 0.502 ulp) and has FMA and non-FMA variants.
- **So exactness comes by construction instead:**
  - the one read-back after the draw also carries the confidence logits;
  - the host recomputes L with today's code;
  - on a mismatch it discards the device draw and draws again with the host's L (one extra round trip, counted in
    `/metrics`).
  - With a correctly rounded device `expf`, a mismatch needs a score within one ulp of a gate boundary.
- **Declines:** graph recording, the budget allocators, `WW_GATE_MIN_CHAIN`, the low-confidence tree and the probes;
  `WW_SPEC_SAMPLING=0` (no draw to fold into).
- **Reopen trigger:** the draw becomes one launch for another reason, or a capture shows the copy 2 → draw gap above
  0.06 ms per step.

### 10.5 Next for the drafter

1. **b1, the drafter dense split (plan step 7):** the forward is the gap (§10.2). **Done in §11 (2026-12-13): not
   built;** the large projections are already split.
2. **`WW_DRAFT_BATCH_SELECT=1`:** an arm in the next held bracket (§10.3).
3. **Markov head into L2 before the select (part of b3):** position 1 costs ~30 µs more than the others. This is a
   candidate of at most −0.03 ms, and device B is busy in the forward. Screen it with a microbenchmark first.

## 11. Measured: the drafter forward per kernel; the dense split (b1) not built (2026-12-13)

CPU only: session Z's NT2 capture (`white-whale:7e6a429`, planning C1 T = 1, traced, 219 drafter windows of 9 rows),
through the new [`nsys_drafter_forward.py`](../../benchmarks/harness/analysis/nsys_drafter_forward.py) and a new
`W` scenario of [`nsys_host_replay.py`](../../benchmarks/harness/analysis/nsys_host_replay.py). Raw outputs:
[`drafter-split-20261213/`](../../benchmarks/results/agents/drafter-split-20261213/) (`run_replay.sh` re-runs them,
~2 min). Plan step 7 (lever b1, §3(b)) asked for this breakdown before any design.

**Answer first:** the large drafter projections are already split over both cards, and what is left on device B is
not worth splitting. Stopped; nothing built.

### 11.1 The forward per operation

Device clock, from the drafter's `gather_embed` start to the first `markov_parts` start: 1,499 µs per window (all
219 windows; §10.2's 1.50 ms). Device B (d1) is busy 1,338 µs of it. GPU µs per window, all windows:

| Operation | Device B | Device A | Launches B / A | Kind |
|---|---:|---:|---:|---|
| Vocabulary head (BF16, 129,280 × 5,120; **split**) | 239.3 | 232.5 | 3 / 3 | weight read, one half per card |
| Routed experts (EXL3 3-bit, 5–14 distinct per stage) | 301.9 | 0 | 21 / 0 | weight read, ~1.2 TB/s |
| Attention core (`attend`, 64 heads × 9 rows) | 157.5 | 0 | 3 / 0 | attention, 52 µs per stage |
| Hops and gathers (push, poll, signal, interleave, the head's 2.3 MB peer copy) | 92.0 | 537.0 | 20 / 13 | device A: 490 µs of it is `hop_poll_kernel` waiting |
| `wq_b` (FP8, 32,768 × 1,280; **split**) | 64.5 | 104.1 | 9 / 9 | weight read; device A's sum also writes its half to device B |
| `wo_b` (FP8, 5,120 × 8,192; **split**) | 62.1 | 64.6 | 9 / 9 | weight read |
| Shared expert `w1`, `w3` (FP8, 2,304 × 5,120 each) and SwiGLU | 74.4 | 0 | 21 / 0 | weight read |
| `wo_a` (FP8, 8 groups, 8,192 × 4,096) | 73.3 | 0 | 9 / 0 | weight read, 1.49 TB/s |
| Hyper-connection (pre dots, mix, expand, readout) | 73.1 | 0 | 25 / 0 | small kernels |
| Attention norms and RoPE | 47.6 | 0 | 15 / 0 | small kernels |
| Expert uploads (H2D, ≥ 1 MiB; 0.1 per window) | 44.7 | 0 | 0.1 / 0 | drafter expert misses |
| Shared expert `w2` (FP8, 5,120 × 2,304) | 35.3 | 0 | 9 / 0 | weight read |
| `wq_a` (FP8, 1,280 × 5,120) | 24.2 | 0 | 9 / 0 | weight read, 1.09 TB/s |
| Embedding | 21.9 | 0 | 3 / 0 | |
| `wkv` (FP8, 512 × 5,120) | 15.5 | 0 | 9 / 0 | weight read |
| Router (gate dots, sum, route read-back) | 15.5 | 0 | 9 / 0 | |
| **Total** | **1,343** | **938** | | |

- Projections include their `prepare` (input rounding) and `mx_sum` (split sum) launches.
- Achieved weight-read rates on device B (FP8 weights): 0.94–1.49 TB/s per GEMV call (`wkv` 2.8 µs, `wq_a` 6.0,
  shared `w1` / `w3` / `w2` 9.5 / 10.2 / 10.0, `wo_a` 22.5; modal sequence in `NT2.drafter_forward.txt`).
- Launch-bound work is small: the hyper-connection, norm and RoPE kernels are 121 µs in 40 launches. The forward is
  weight reads (~0.9 ms on device B) plus the attention core.

### 11.2 What is already split

- **`wq_b`, `wo_b` and the vocabulary head run one output half per card today.** `WW_TP_DENSE=1` (production)
  splits every dense matrix with one group and at least 32M elements at load (`parallel_dense::eligible`, called
  from the dense upload in `src/runtime.rs`). The drafter's own projections pass the same rule, so b1's "large MTP
  projections" are already split the way it proposed.
- **Correction to §3(b) and §10.2:** "`mx_project` on device B is 0.54 ms in 25 launches" counts those halves: 0.36 ms
  of it is the device-B half of split projections (head 0.237, `wq_b` 0.060, `wo_b` 0.055).
  - Device A is not idle in the window: 0.45 ms of its 0.94 ms busy is split work, 0.49 ms is a poller waiting.
- **Unsplit on device B, all below the 32M-element threshold:** `wo_a` (grouped), the shared expert, `wq_a`, `wkv`.
  Together 222.7 µs: 17 % of device B's 1,343 µs.

### 11.3 What a split costs on device B

Per call, from the push that feeds the peer to the end of the merge that lands its half (all windows, µs):

| Split | Half GEMV | Push | Poll (waiting for the peer) | Merge | Idle in block | Block span on device B | One card (2 × half + sum, estimate) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `wq_b` | 20.0 | 3.0 | 12.1 | 1.2 | 7.1 | 44.8 | ~41.5 |
| `wo_b` | 18.9 | 7.9 | 3.8 | 0.8 | 1.3 | 34.5 | ~39.8 |
| Head | 236.8 | — | — | 2.1 | 61.5 | 302.2 | ~475 |

- A split costs ~14–25 µs of device-B time beyond its half: the push, the wait for the peer's half (for `wq_b`, device
  A's 13.8 µs sum that writes 590 KB over the link) and the merge.
- It pays only for large matrices: the head saves ~170 µs and `wo_b` ~5 µs; `wq_b` costs ~3 µs more than one card
  would (estimates against the last column).
- Every unsplit projection's half is smaller than that overhead: `wo_a` would save 11.3 µs, `w1` / `w3` / `w2` ~5 µs
  each, `wq_a` 3 µs, `wkv` 1.4 µs per call.

### 11.4 Modelled saving (replay, scenario `W`)

`W` replays the capture with the matching drafter kernels on device B at a factor of their GPU time plus a fixed
cost. Read against `untraced` at the same `GPU_SCALE` (ms per planning step):

| Scenario | `GPU_SCALE` 0.825 | 0.92 |
|---|---:|---:|
| `untraced` (calibration: 15.77 ms measured) | 15.787 | 16.701 |
| Ceiling: every unsplit dense projection halved, no hop cost (18 kernels per step) | **−0.046** | **−0.059** |
| The same, each with `wo_b`'s measured split cost (13.8 µs) | +0.165 | +0.161 |
| Only `wo_a` and the shared expert, with that cost | +0.095 | +0.091 |
| Not b1, for the record: the attention core halved (head-parallel), no hop cost | −0.065 | −0.072 |

- The ceiling is about half of the 111 µs of GPU time removed, because the shared expert hides the router read-back:
  - the router's sum ends; the shared expert ends 39.1 µs later (mean);
  - the host launches the first routed kernel 24.6–35.0 µs after the sum (p10–p90);
  - the routed pass starts 37.2–40.9 µs after the sum (p10–p90).
  - A shorter shared expert (or one moved to device A) turns into device-B idle until the routed launch arrives.
- **Decision (stop rule):** the forward is not dominated by splittable projections. The ceiling (−0.05 to −0.06 ms)
  is below the −0.10 ms bar even with free hops, and the measured hop cost makes it a loss. Not built: no
  `WW_DRAFT_SPLIT`, no GPU plan.

### 11.5 What else the breakdown shows

| Candidate | Ceiling (ms per step, 0.825 / 0.92) | Why not now | Reopen trigger |
|---|---:|---|---|
| Head-parallel drafter attention (each card attends its half of the heads, `wo_a` by its groups) | −0.065 / −0.072 without hops | below −0.10 before any hop; needs the drafter's KV window mirrored on device A | a hop below ~5 µs, or a drafter attention above 0.25 ms per step |
| Drafter routed experts on both cards (`WW_EXPERT_PARALLEL_DRAFT=1`: exists, boot-only, refuses decode arena v2) | not modelled; 302 µs on device B | the MoE decode path is another branch's work; needs the drafter experts resident on device A (VRAM) | after the route read-back work lands |
| Shared expert on device A (d2, for the drafter) | ~0 | it hides the route read-back today (§11.4) | the route read-back removed: then up to ~37 µs per stage |
| `wq_b` unsplit in the drafter | ~−0.01 (estimate: 44.8 → ~41.5 µs, 3 per step) | below every bar; the split weights are loaded at boot | — |

- **Not modelled: C6.** Six sessions draft ~36 rows per step (r68), so each GEMV reads the same weights for 4× the
  rows and every hop carries 4× the bytes. No C6 trace of the drafter exists.
- **Interplay, for a reopen:**
  - a new split adds pushes and pollers to the drafter window, which `WW_DECODE_FUSE=hop` (§8) does not fold: it arms
    only the 40 target layers;
  - its kernels need the PDL template and the static check;
  - graph recording must decline it.



## 12. Measured: the launch-fusion groups (2026-12-13, session AB)

Record: [session AB](../../benchmarks/reports/session-ab-20261213.md), image `white-whale:6d2b492`; plan
[decode-fuse.md](../../benchmarks/harness/plans/decode-fuse.md), gates in the
[review](decode-fuse-2026-12-13-review.md)'s order.

- **Gates:** every GPU identity test passes (kernels with the special inputs, both TP-wire modes, collect, end to end
  at 2k and 34k). The forward-progress stress (all three groups from boot, cold six 404k prime, ~7 min of fused C6)
  passes: 0 timeouts, 0 order violations, r82 digests, window p95 +2.9 %.
- **Held bracket**, planning C1 T = 1, Δ step ms against the control average at seed 1000 / 20261210:

  | Group | Seed 1000 | Seed 20261210 | Decision |
  |---|---:|---:|---|
  | `prep` | +0.893 | +0.936 | rejected |
  | `hop` | **−0.241** | **−0.171** | promoted |
  | `entry` | −0.037 | +0.049 | off (flat) |
  | all three | +0.846 | +0.972 | – |

- Texts, `spec_sampling` counters and launches saved per step (414 / 284 / 155, the §8 counts) as planned.
- **Against the model:** the replay predicted −0.25 to −0.47 (`prep`), −0.21 to −0.39 (`hop`), −0.14 to −0.24 ms
  (`entry`) with GPU work unchanged.
  - `hop` lands at the low end of its range;
  - `entry` gains nothing;
  - `prep` costs +0.9 ms and C6 throughput (stress −3.5 % with all three, probe −4.6 % alone).
  - Hypothesis for `prep` (not traced): the fused projection reads the FP32 activation and rounds it in every CTA,
    where `prepare` rounded it once.
- **Review F3** (every spinning CTA polls a system-scope flag) costs less than the launches `hop` saves: `hop` is
  the best group, and C6 / 25k are flat with it (+0.25 % / +1.0 %).
- Production: `WW_DECODE_FUSE=hop`. Reopen `prep` with a projection that rounds the activation once per tile column
  plus a trace showing `prepare` on the critical path; `entry` with step 9 (optimistic dispatch), as the plan says.

## 13. Built: the resident dispatch, step 9 (2026-12-13)

**Built, not measured.** Branch `feature/resident-dispatch` from `main` `bccab1e8`; no GPU used. Design, identity
argument, failure modes and evidence: [resident-dispatch note](resident-dispatch-2026-12-13.md); GPU plan:
[resident-dispatch.md](../../benchmarks/harness/plans/resident-dispatch.md).

- **Changed from §3(c):** no late pass spinning on a host-written count. The builder decides residency on the
  device and computes a missing expert from its pinned cold-plan copy in the same pass (read over PCIe), so no kernel
  ever waits for the host and no blocking host call can deadlock against one.
- **Round trips:** the 40 route read-backs per planning step go (~52 → ~12 blocking).
- **Replay of NT2** (`GPU_SCALE` 0.825 / 0.92), ms per step:

  | Device-side cost per expert projection | 0 | 2 µs |
  |---|---:|---:|
  | `PR` − `P` | −0.31 / −0.48 | −0.25 / −0.40 |
  | `PGR` − `PG` (on top of the fusion groups) | −0.70 / −0.83 | −0.59 / −0.69 |

- **Costs not in the replay:** the upper-bound grid's empty CTAs (the 2 µs column is a guess; a GPU test measures
  it) and PCIe-read misses, +0 to +95 µs per miss layer against today's copy (estimate).

## 14. Measured: the planning-weighted cold plan (g1) and the drafter batch select (2026-12-13, session AC)

[Report](../../benchmarks/reports/session-ac-20261213.md), image `white-whale:a6c6072`.

| Lever | Seed 1000 | Seed 20261210 | Decision |
|---|---|---|---|
| g1, `WW_COLD_PLAN=/plans/cold-planning.json` (boot B against boot V's controls) | misses per step 6.274 → 3.482 (−44.5 %), step −0.531 ms, +3.52 % tok/s | 6.438 → 3.734 (−42.0 %), −0.524 ms, +3.35 % | promoted |
| `WW_DRAFT_BATCH_SELECT=1` (held engine, `W C S C`) | −0.0094 ms | −0.0087 ms | kept off (bar −0.01) |

- **g1 against the model:** the simulation predicted 24–41 % fewer misses (35 % at the calibrated point) and coding
  misses about doubling. Measured: 42–45 % fewer planning misses, and after planning the C6 coding fixture misses
  *fewer* experts per step (98.4 → 70.5). The simulation's independent-rows assumption ignores token locality. The
  step gain (−0.52 to −0.53 ms) is about what item 3 estimated for the full miss ceiling (−0.57 ms).
- **g1 identity:** prime, coding prime, C1 404k, `plan1` and the four-task planning greedy digest `c72046787758` are
  unchanged with the new plan, so cold-plan experts taking the ring path in prompts changes no prompt output.
- **Batch select:** half the traced −0.018 ms and, at seed 1000, inside the control spread (0.08 ms). The b4
  device-side gate (net ~−0.02 ms) is the only reopen.
- **What it means for item 9 (resident dispatch):** its controls now miss ~3.5 experts per planning step instead of
  ~6.3, so the part of its modelled gain that comes from misses is smaller.

