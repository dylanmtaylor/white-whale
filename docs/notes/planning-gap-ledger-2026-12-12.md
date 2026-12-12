<!-- status: open
conclusion: Closed accounting of the planning C1 T = 1 gap (vLLM 188.0 vs 161.8 tok/s, session H P): 43 % the T = 0 per-step cost at equal rows (~1.0 ms), 36 % the T = 1 speculative-sampling path (~0.9 ms), 7 % vLLM's own T = 1 step drop, 8 % the head, 5 % rest; chain policy, lookup and text ~0. The solo planning step is host-bound (res_wait < 10 us in 82 % of layers, one GPU alone 57 % of the traced step): host and launch cost is 1.75 ms of the 12.6 ms intercept (replay model), so PDL, async copies and decode graphs are worth 2-3x their 404k value here (SABTP -1.51 ms). Ranked: sampling-path diet, async copies, PDL, EP balance, graphs; lookup is +-1 %; a per-content head switch is <= +2 % and parked.
link: ../../benchmarks/harness/plans/planning-gap-round.md
-->
# The planning-decode gap to vLLM: a closed ledger (2026-12-12)

What separates White Whale's planning C1 decode at temperature 1 from vLLM's, component by component, and which exact
levers close it. For whoever runs the [planning-gap round](../../benchmarks/harness/plans/planning-gap-round.md).

CPU-only design study: no cargo, no container, no GPU. Branch `design/planning-gap` from `main` `2bac6a53`.

**Inputs**

- Speed: the [vLLM planning reference](../../benchmarks/reports/vllm-planning-reference-20261211.md), sessions
  [H](../../benchmarks/reports/session-h-20261211.md), [I](../../benchmarks/reports/session-i-20261211.md),
  [K](../../benchmarks/reports/session-k-20261211.md) and [M](../../benchmarks/reports/session-m-20261212.md), the
  [spec-sampling note](spec-sampling-2026-12-10.md) (session C).
- Traces: session H's nsys captures N2 (`cap:2`, 3.04 verify rows per step) and N7 (`cap:7`, 8.01 rows), greedy solo
  planning on `white-whale:79e7cbe`, ~3.7k tokens into the first task. Their `.nsys-rep` files were kept locally and
  exported to SQLite for this study. Session D's C3 capture (`white-whale:31c2377`, greedy) for the C3 rows only.
- Tools, all existing except `nsys_overlap.py` (new): `nsys_idle_ledger.py`, `nsys_launch_ledger.py`,
  `nsys_drafter.py`, `nsys_host_replay.py` ([C1 launch removal §1.7](c1-launch-removal-2026-12-08.md)).
- Raw outputs and the two session scripts: [results/agents/planning-gap-20261212/](../../benchmarks/results/agents/planning-gap-20261212/).

All trace figures are **traced** ms per step unless marked untraced. Untraced figures come from the replay model,
calibrated to the measured untraced step (§3.1).

## 0. Answer first

| Component (planning C1, T = 1) | ms per step | Share of the log gap | tok/s | Kind | Source |
|---|---:|---:|---:|---|---|
| Per-step cost at T = 0, equal rows (fixed cost + slope) | 0.96–1.09 | **43 %** | 11.3 | measured both sides, vLLM slope assumed | H fit; vLLM 6-row step |
| T = 1 speculative-sampling path (ours only) | ~0.9 | **36 %** | 9.4 | measured (C/X/C) | session C |
| vLLM's T = 1 step below its own T = 0 step, net | ~0.17 | 7 % | 2.0 | residual | vLLM reference |
| Head: code vs released at the gate's depth | — | 8 % | 2.2 | modelled from session I | session I |
| Rest: T = 1 acceptance residual, text, noise | — | 5 % | 1.3 | residual | — |
| Rows per step × acceptance (the chain policy) | — | 0 | 0 | measured | session H |
| Lookup drafting | — | 0 (±0.5 %) | 0 | modelled from logs | §5 |
| Text (sampled continuation) | — | 0 (±1 %) | 0 | measured per task | §7 |
| **Total: 161.8 → 188.0 tok/s** | | **100 %** | **26.2** | | |

- **The gap is step cost, not drafting.** At vLLM's cost per step our production gate would run ~184 tok/s
  (modelled). 87 % of the gap is step time; 13 % is tokens per step at equal cost.
- **The solo planning step is host-bound.** At ~50k context the host has no lead in 82 % of layers (`res_wait`
  < 10 µs; at 404k it waits 91 µs per layer). The replay model prices host and launch cost at **1.75 ms** of the
  untraced 15.45 ms step, about 2–3 times the 404k value of the same levers.
- **The two GPUs mostly take turns.** In the traced 17.13 ms step both GPUs run work for 4.77 ms, one alone for
  9.69 ms and neither for 2.67 ms. vLLM's TP2 splits every layer and replays one CUDA graph per step.
- **Top three exact levers** (modelled, planning C1 T = 1):
  1. the speculative-sampling path diet, −0.3 to −0.6 ms;
  2. host and launch removal: async in-layer copies −0.15, PDL −0.24 to −0.58, decode graphs −0.31 to −0.60
     (all of them together −1.51);
  3. GPU expert balance at decode, −0.2 to −0.4.
- **All of them together:** −2.0 to −2.5 ms → 14.7–15.2 ms → **183–189 tok/s** (modelled; vLLM 188). Without the
  graph work: 170–178 tok/s.
- **Lookup** is ±1 % on planning prose: its rounds are 0.3–0.5 % of rounds. A runtime bracket settles the sign (§5).
- **Head switch:** ≤ +2 %, 0.66 GiB of VRAM for the second head's non-expert weights. Parked (§6).

## 1. The gap in two numbers

tok/s = tokens per step ÷ step time.

| Engine | T | tok/s | Tokens / step | Verify rows / step | Step ms | Source |
|---|---:|---:|---:|---:|---:|---|
| vLLM | 0 | 203.5 | 3.513 | 6 | 17.26 | vLLM reference |
| vLLM | 1 | 188.2 / 187.7 | 3.173 / 3.193 | 6 | 16.86 / 17.01 | vLLM reference (seeds 1000 / 20261210) |
| White Whale P | 0 | 196.2 | 3.278 | 4.41 | 16.71 | session H §1 |
| White Whale P | 1 | 160.9 / 162.7 | 2.746 / 2.806 | 3.88 / 3.95 | 17.07 / 17.25 | session H §2 |

- **T = 0:** −3.6 %. **T = 1:** −13.9 % (mean 161.8 against 188.0).
- **From T = 0 to T = 1:** vLLM's tokens per step fall 9.4 % and its step gets 0.32 ms *shorter*. Ours fall 15.3 % and
  the step gets 0.45 ms *longer* at 0.5 fewer rows.
- **The T = 1 penalty is ours:** the step surcharge of the sampling path, and a gate that proposes 2.85–2.90 drafts
  per round at T = 1 against 3.25 at T = 0 (it is tuned on the greedy chain; [spec sampling §3](spec-sampling-2026-12-10.md)).
- Other White Whale T = 1 references: 167.3 (P1) and 160.7 (P2) in the [planning set](../../benchmarks/reports/app-planning-20261210.md);
  session M controls 154.9–163.2 on half sets. Session H's P is used here because it ran both seeds on one boot.

## 2. Accounting method (deliverable a)

A chain of counterfactuals from our step to vLLM's, each a ratio of step times or tokens per step. Shares are log
shares of ln(188.0 / 161.8) = 0.1498. The order of the chain moves no share by more than 1 tok/s.

**Step cost at our 3.92 rows (17.16 ms) against vLLM's cost at the same rows.** vLLM always verifies 6 rows, so its
slope is not measurable from its own data. It is taken as 0.87–0.93 ms per row (ours: 0.929, session H). Its step at
3.92 rows is then 16.94 − b × 2.08 = **15.01–15.13 ms** at T = 1 and 15.33–15.45 ms at T = 0.

| Step | From → to (ms) | ln | Share | Evidence |
|---|---|---:|---:|---|
| S: remove our sampling path | 17.16 → 16.26 | 0.0539 | 36 % | Session C: +0.9 ms implied per C1 step, C/X/C on one boot, same seeds ([note §7–8](spec-sampling-2026-12-10.md)). Session H: our T = 1 step sits 0.70 / 0.81 ms above the greedy fit at equal rows, `cap:5` 0.85 / 1.00 |
| F: our T = 0 cost at equal rows → vLLM's | 16.26 → 15.24 | 0.0648 | 43 % | H fit 12.77 + 0.929 × 3.92 = 16.41 against vLLM's 15.33–15.45: Δ 0.96–1.09 ms |
| V: vLLM's T = 1 step below its T = 0 step | 15.24 → 15.07 | 0.0112 | 7 % | vLLM 17.26 → 16.94 at 6 rows (−0.32 ms), net of the part already inside S. Cause not known (text, shorter contexts) |
| Head at the gate's depth | 2.776 → 2.811 tokens / step | 0.0125 | 8 % | Released +0.06 accepted per round at depth 5, same sign at T = 0 and both seeds (session I). Assumed +0.035 at depth ~2.9 (estimate) |
| Rest | 184.2 → 188.0 tok/s | 0.0074 | 5 % | T = 1 acceptance at equal settings (session I R5: −0.12 / −0.18 per round, not teacher-forced at T = 1), text, noise |

- **Chain policy (rows per step × acceptance): 0.** On our cost curve the production gate beats every fixed chain
  (session H: `cap:5` −4.7 / −4.6 %). On vLLM's modelled curve the gate still wins: `cap:5` would give 2.95–3.01
  tokens per step at ~16.98 ms (174–177 tok/s) against the gate's 184.
- **Acceptance per position on identical text: 0.** Session K's teacher-forced replay gave 2.618 against 2.617 per
  round. That replay was greedy: the T = 1 q path (Markov-biased q rows, min(1, p/q)) has not been compared on
  identical text. It sits in "rest" with at most 5 %.
- **The intercept in the brief.** Session H's fixed-chain fit gives 12.77 ms (12.58 over all six passes); 12.9 ms is
  the gated undrafted step S of the [tree note](tree-speculation-lowconf-2026-12-09.md). vLLM's ~12.0–12.1 ms
  intercept (17.26 − 6 × 0.87) assumes the slope; no vLLM row sweep exists.

## 3. Our solo planning step, decomposed (deliverable b)

### 3.1 Captures and calibration

| Capture | Rows / step | Traced step | Replay `untraced` | Measured untraced (session H) | `GPU_SCALE` |
|---|---:|---:|---:|---|---:|
| N2 (`cap:2`) | 3.04 | 17.13 ms | **15.45 ms** | 15.53 / 15.40 at 3.15 rows (K2, K2b) | 0.97 |
| N7 (`cap:7`) | 8.01 | 20.98 ms | **20.13 ms** | 20.31 at 8.14 rows (K7) | 0.985 |

- The two replays give 15.45 + 0.942 × (rows − 3.04): intercept **12.59 ms**, slope 0.94. Session H's untraced fit is
  12.58–12.77 + 0.93–0.95. The model reproduces the measured step line.
- Both captures are greedy. The production T = 1 step adds the sampling path (§3.6), which no capture has seen yet:
  step 1 of the [plan](../../benchmarks/harness/plans/planning-gap-round.md) captures it.
- Image `79e7cbe` against production `a4421c3`: the later changes touch prompt steps only (session M: C1 flat).

### 3.2 Who works when: the two GPUs mostly take turns

`nsys_overlap.py` (new; `hop_poll_kernel` spins count as waiting, not work), traced ms per step:

| | N2, 3.04 rows | N7, 8.01 rows | Δ for +5 rows |
|---|---:|---:|---:|
| Both GPUs run work | 4.77 | 7.72 | +2.95 |
| One GPU alone (dev0 + dev1) | 9.69 (4.28 + 5.41) | 10.69 (4.79 + 5.90) | +1.00 |
| Neither runs work | 2.67 | 2.57 | −0.10 |
| Step | 17.13 | 20.98 | +3.85 |
| Kernels per step (dev0 / dev1) | 1,681 / 1,860 | 1,699 / 1,881 | |

- **The verify rows add parallel work** (expert-parallel GEMV on both cards). **The fixed cost is serial:** single-GPU
  phases and gaps where neither card works.
- **Single-GPU time at 3.04 rows, by kernel family** (both devices summed, ms per step):

| Family | Alone ms | What it is |
|---|---:|---|
| Dense `mx_project` / `mx_sum` | 4.34 | Owner-only projections per layer (`wq_a`, `wkv`, compressor, indexer, `wo_a`), the drafter's dense (~0.9) and the target head |
| Expert GEMV | 1.76 | Expert-parallel imbalance: one card's half finishes first; the drafter's MoE on device 1 (0.30) |
| Residual / hyper-connections | 0.97 | Owner residual stream |
| Attention: core, prep, MLA, indexer | 1.43 | Owner-only at decode (0.59 core, 0.45 prep, 0.15 MLA, 0.24 indexer) |
| Hop push / signal / interleave | 0.78 | TP and collect wires |
| Other MoE, descriptors, router, Engram, head | 0.87 | |

### 3.3 Host and launches: the step is host-bound at ~50k

`nsys_launch_ledger.py` and `nsys_idle_ledger.py` on N2:

| Quantity | N2 (planning, ~50k, 3 rows) | r77 C1 404k ([C1 launch removal](c1-launch-removal-2026-12-08.md) §1) |
|---|---:|---:|
| Launches per step (per layer) | 3,541 (82.0) | 3,525 (81.6) |
| Host issue per layer (traced) | 352 µs | 331 µs |
| Host lead at the route read-back (`res_wait` mean) | **16.5 µs**; < 10 µs in **82 %** of layer-steps | 91 µs |
| Engine thread: API time / blocking syncs | 11.58 / 1.86 ms | 7.78 / 5.35 ms |
| Critical path: kernels / copies / host / hop latency / launch gaps / unresolved | 4.56 / 0.60 / **11.01** / 0.06 / 0.29 / 0.61 | 16.58 / 0.75 / 2.20 / 0.07 / 0.82 / – |

- At 404k the attention kernels are long enough to hide host issue. At ~50k they are not, so the host's launches
  pace the GPUs in almost every layer.
- The walker's 11.0 ms of host on the path overstates the lever, as at 404k: when the host is free, the GPU chain
  binds. The replay model (§3.4) prices it.
- On-path host by phase: attention issue 5.23, MoE-entry issue 1.96, between ranges 1.41, expert launch decisions
  1.04, acquire 0.45, step tail 0.40 ms (traced).

### 3.4 What host and launch removal is worth (replay model, untraced)

Scenario definitions: [C1 launch removal §1.7](c1-launch-removal-2026-12-08.md). Δ against `untraced`.

| Scenario | N2, 3.04 rows | N7, 8.01 rows | C3 (session D, deltas only) | 404k C1 (r77, same note) |
|---|---:|---:|---:|---:|
| `free`: host infinitely fast | −0.93 | −1.09 | −1.75 | −0.73 |
| `freeSRP`: floor of everything host- and launch-related | **−1.75** | **−1.84** | −2.61 | −1.48 |
| `P`: PDL everywhere (ideal / half) | −0.58 / −0.30 | −0.61 | −0.63 | −0.63 / −0.32 |
| `P`, dense + hop + MoE chains (ideal / half) | −0.47 / −0.24 | | | −0.52 / −0.26 |
| `P`, dense family only | −0.32 | | | −0.31 |
| `S`: async Engram unpack and layer-19 hand-off | −0.15 | −0.17 | | −0.10 |
| `E`: launches 0.5 µs cheaper | −0.20 | −0.18 | | −0.15 |
| `A`: attention + dense + router graphs (12 / 25 µs per replay) | −0.38 / −0.31 | −0.41 | −0.59 | −0.14 |
| `AB`: + expert-pass graph (12 / 25 µs) | −0.60 / −0.32 | −0.70 | −0.87 | −0.33 |
| `ABTP`: + tail host free + PDL (12 / 25 µs) | −1.43 / −1.14 | −1.55 | −1.89 | – |
| `SP` / `SABTP` | −0.73 / −1.51 | | | – / −1.16 |
| `R`: no route read-back wait, zero GPU cost | −0.42 | −0.47 | −0.43 | −0.33 |
| `T` / `D`: step-tail host / drafter host free | −0.14 / −0.03 | −0.18 / – | | −0.075 / −0.015 |
| `C`: 3 : 1 / 1.5 : 1 kernel fusion, launch side only | −0.84 / −0.44 | −0.84 | | −0.75 |

- **The intercept splits into a GPU chain and a host part.** `freeSRP` leaves 13.70 / 18.29 ms: a GPU dependency
  chain of 10.9 + 0.92 × rows. The host and launch part is 1.75 / 1.84 ms and does not grow with rows.
- **So the 12.6 ms intercept is ~10.9 ms GPU chain + ~1.75 ms host and launches** (modelled).
- The GPU chain at zero rows: ~1.6 ms of step tail (head, sampling, drafter; §3.5) and ~230 µs per layer of serial
  layer work (owner attention and dense, TP hops, router, the slower expert half, collect).
- **The C1 launch-removal note's reopen trigger is met.** It kept graphs off "unless a later capture shows the host
  back on the path". At planning contexts it is on the path, and `A` is worth 2.7 times its 404k value.

### 3.5 The drafter in the step tail (`nsys_drafter.py`, N2)

| Quantity | Value |
|---|---|
| Window per step | 1.73 ms: forward 1.19 (3 MTP stages + drafter head), select 0.54 (9 sequential `markov_parts` + confidence + read-backs) |
| GPU busy in the window | device 1: 1.53 ms; device 0: 0.94 ms, of which 0.49 is `hop_poll` spin |
| Kernels | `mx_project` 0.53 (dev1, 25 launches) + 0.35 (dev0); expert `project` 0.30; `attend` 0.15; `markov_parts` 0.145 (9 × 16 µs) |
| Launches / blocking calls | 220 launches; 10 `cudaEventSynchronize` (0.64 ms, `router_wait` 0.33); 4 blocking `cudaMemcpy` in select (0.96 ms) |
| Device-1 idle gated by the host | 0.20 ms (forward 0.10, select 0.10) |
| On the critical path | head / sampling / drafter kernels 1.58 ms (dev1 1.12, dev0 0.46) |

- **Batched across steps? No.** One grouped drafter call per step, batched across the step's sessions. The next
  step's proposal needs this step's verified tokens and hidden taps, so steps cannot overlap.
- **CUDA graph? No.** It would not help: the drafter is GPU-bound (the `D` scenario frees its host for −0.03 ms).
- **Its levers are kernels:** one fused launch for the 9 sequential `markov_parts` (≤ −0.1 ms), and the drafter's dense
  split over both cards (unmodelled, −0.2 to −0.3 ms estimated). Grouping its expert launches was measured in r77:
  +0.09 ms ([engine](../engine.md), `WW_DRAFT_EXPERT_GROUP`).

### 3.6 The T = 1 sampling path (not yet traced)

At T = 1 a learned round runs the greedy chain (gate) and then draws the chain it verifies
([spec sampling §3](spec-sampling-2026-12-10.md); `src/draft.rs` `sample_chains`, `src/runtime.rs`
`markov_sample_batch` / `spec_verify`):

| Part | Cost (estimate) | Why it is on the path |
|---|---|---|
| `ds4_markov_sample_batch`: 3 launches per drafted position (row, score, reduce), each reading the 66 MB Markov head | ~0.05–0.07 ms per position, ~0.15–0.2 ms at 2.9 positions | Serial tail, after the greedy select |
| Its id read-back (`to_host`) | one blocking round trip, plus the lost host lead at layer 0 | The verify forward's input tokens are read on the host |
| q rows written: 517 KB per position | in the kernels above | |
| `ds4_split_gather`: sampled rows leave the split-argmax path, ~260 KB per row over the link | ~0.05–0.1 ms at ~4 rows | Before verification |
| `ds4_spec_verify` + its 2 × rows read-back | ~20–40 µs kernel; the read-back replaces the greedy commit's | |

- Measured total: ~0.9 ms per step (session C), 0.70–1.00 ms (session H at equal rows). The parts above sum to
  ~0.3–0.5 ms of kernels and copies. The rest is likely the extra sync in a host-bound step. Unverified: step 1 of the
  plan traces it.
- The per-position part also explains why a T = 1 row costs 1.00–1.02 ms against 0.93 greedy (session H): +0.07 ms
  per drafted position.

### 3.6.1 Measured: the T = 1 step traced (session O, 2026-12-12)

[Session O](../../benchmarks/reports/session-o-20261212.md) captured the production T = 1 step (NT, seed 1000) and a
greedy step (NG) on one boot of `white-whale:a4421c3`, 120 s into solo planning runs, 3.44 and 3.49 verify rows.
The table above is an estimate; these are the measured parts (traced ms per step):

| Part | Estimate above | Measured | Note |
|---|---|---:|---|
| `ds4_markov_sample_batch` (3 kernels per position) | ~0.15–0.2 ms at 2.9 positions | 0.048 at 2.39 positions | `markov_rows_batch` 16.8 µs, `score_draft_rows` 1.8, `finish_draft_rows` 1.6 per position |
| Its id read-back and the host gap to the verify forward | one round trip | +0.086 over greedy (select read-back → target `gather_embed`: 117 against 31 µs) | includes the kernels above; +~20–25 µs per extra position |
| `ds4_split_gather` | ~0.05–0.1 | 0.019 | peer copy of the logits halves (1.29 MB) 0.018, `split_interleave` 0.001 |
| `ds4_spec_verify` | ~20–40 µs | **0.617** | `spec_verify_rows<<<rows, 256>>>`: one block per row over 129,280 entries, two passes, `expf` / Philox / `logf` per entry |
| Head end → commit read-back returned | | 0.664 (greedy 0.031) | |
| Step at equal rows, T = 1 − greedy | ~0.9 (session C) | **+0.90** | `tail_head` +0.637, drafter window +0.098, `res_wait` +0.083, other +0.09 |

- **The total held; its composition did not.** ~70 % of the surcharge (85 % of the sampling path itself) is one GPU
  kernel, `spec_verify_rows`, not host synchronisation. The host-bound part of the step is unchanged by T = 1 (host
  on the critical path 10.78 ms in both captures).
- **Rank 1 re-targeted:** a split verification (several blocks per row, fixed-order reduction) is worth −0.5 to
  −0.6 ms; device-resident ids and one launch per position triple ≤ 0.09 ms together.
- **Everything else in §3.3–§3.5 held at T = 1:** host lead < 10 µs in 70.8 % of layer-steps (NG 73.1 %), `free`
  −1.31 ms, `freeSRP` −2.13 (host and launch cost; NG −1.87, model 1.75), GPU chain at zero rows 10.86 ms (NG; model
  ~10.9), drafter window 1.75–1.85 ms, 3,552–3,570 launches per step, `flag wait (res_launch)` 0.82 ms on the path.
  The graph scenarios are worth more than modelled on NT: `A` −0.56 to −0.63, `AB` −0.60 to −0.90, `SABTP` −1.62 to
  −1.89 ms.
- Raw data: [results/agents/session-o-20261212/trace/](../../benchmarks/results/agents/session-o-20261212/trace/).

### 3.7 What vLLM does not have, or does cheaper

vLLM's planning step was never traced. Every vLLM entry below is its configuration, not a measurement.

| Item | White Whale (measured) | vLLM (as served) |
|---|---|---|
| Host on the path | 1.75 ms of host and launch cost at 3 rows (model); 3,541 launches per step | `FULL_DECODE_ONLY` CUDA graphs: one replay per step |
| Per-layer host sync | Route read-back every layer (`res_wait`; host expert residency and fetches) | Routing stays on the device inside the graph |
| Layer parallelism | Owner attention: one card alone for 57 % of the traced step | TP2 of attention, dense and every expert; two all-reduces per layer (cost unmeasured) |
| Expert placement | Expert-parallel; the slower half binds (`flag wait (res_launch)` 0.57 ms on the N2 path) | TP experts: no imbalance |
| Drafter | Same DSpark drafter, mostly on device 1, 3 router waits and 4 blocking copies | Inside the decode graph (presumed TP2) |
| T = 1 | Greedy chain for the gate, then a second sampled chain, extra read-back and row gather: ~0.9 ms | Probabilistic draft at k = 5 inside the graph; its T = 1 step is 0.32 ms shorter than its T = 0 step |
| TP hop latency | 0.06 ms on the path (4 hops per step at ~6 µs after fusion) | NCCL / custom all-reduce |

- **The 18.9 ms figure in the brief is from r68** (404k, a 26.8 ms step, [idle attribution](idle-attribution-2026-12-06.md)).
  At r77 404k the path held 16.58 ms of kernels (traced). At planning contexts it holds 4.56 ms of kernels and
  11.0 ms of host (traced).

## 4. Levers, ranked (deliverable c)

Modelled ms per step at planning C1 T = 1 (17.16 ms, 3.92 rows), untraced, from §3.4 unless noted. Replay deltas do
not add; combined scenarios are quoted where they exist.

| Rank | Lever | Planning C1 | C3 | 404k C1 | Effort | Exact? | Kill rule |
|---:|---|---:|---:|---:|---|---|---|
| 1 | **Sampling-path diet (T = 1 only):** sampled ids stay on the device (no read-back before the verify forward); one launch per position triple; split verification on the halves | −0.3 to −0.6 (estimate, §3.6) | likely similar per step | 0 (greedy fixtures) | 4–7 d | Greedy untouched. T = 1: same draws if arithmetic is unchanged; the split verify must keep the reduction order or pass the distribution gate | Step-1 trace shows < 0.25 ms of sampling path on the critical path |
| 2 | **Async in-layer copies** (`S`: Engram unpack, layer-19 hand-off) | −0.15 | | −0.10 | 2–3 d | Bit-exact (same copies, stream-ordered) | < −0.08 ms on `plan1` |
| 3 | **PDL on the hot same-stream chains** (dense, hop, MoE) | −0.24 to −0.47 (all chains −0.30 to −0.58) | −0.63 (ideal) | −0.26 to −0.52 | 5–9 d | Bit-exact by construction | GPU probe: the attribute is ignored on the legacy NULL stream (`ds_stream()` = 0), or < −0.1 ms on the dense family |
| 4 | **EP expert balance at decode** (O5; placement only) | −0.2 to −0.4 (estimate: 0.57 ms of `res_launch` flag waits on the N2 path) | −0.3 to −0.5 ([C3 note](multi-session-c3-2026-12-11.md)) | small | 3–5 d + study | Bit-exact per the C3 note (placement only); the collect order must be checked | Flag waits on the path fall < 30 % in a trace |
| 5 | **Decode graphs at planning** (F9 stage B/C revived, then the expert pass) | `A` −0.31 to −0.38, `AB` −0.32 to −0.60; with tail and PDL `ABTP` −1.14 to −1.43 | `A` −0.59, `AB` −0.87 | −0.14 / −0.33 | 10–12 d (`A`) + 8–12 d (`B`) | Exact (F9 design: fixed addresses, device tables, fingerprints) | After PDL: a fresh replay shows `A` < −0.25 ms on top of `P` (N2: `AP` −1.03 against `P` −0.58) |
| 6 | **Cheaper launches** (`E`: `cudaLaunchKernelEx`, argument buffers) | −0.20 | | −0.15 | 3–5 d | Bit-exact | < −0.1 ms |
| 7 | **Drafter kernels:** fused `markov_parts`, drafter dense split over both cards | −0.1 (fusion); −0.2 to −0.3 (split, unmodelled) | larger (grouped drafter) | same | 2 d / 5–8 d | Fusion exact; the split needs the split-K rule of R4-6 §0.2 | < −0.05 / < −0.15 ms |

**Program arithmetic (modelled).**

| Set | Δ ms | Step at 3.92 rows | tok/s at 2.776 tokens / step |
|---|---:|---:|---:|
| Today | – | 17.16 | 161.8 |
| 1 + 2 + 3 + 4 (no graphs; `SP` −0.73) | −1.2 to −1.7 | 15.5–16.0 | 174–179 |
| 1 + 2–6 (`SABTP` −1.51) + 4 | −2.0 to −2.5 | 14.7–15.2 | 183–189 |
| `freeSRP` floor + 1 + 4 | −2.25 to −2.75 | 14.4–14.9 | 186–193 |

**Not levers at planning contexts, or parked:**

| Item | Why | Reopen when |
|---|---|---|
| Hop latency | 0.06 ms on the N2 path after hop fusion (R4-9) | A trace shows > 0.3 ms |
| r4-6b host-light head split | Attention core is 0.59 ms alone per step at ~50k; the design adds ~26 µs per layer of host issue (+1.0 ms traced) on a host-bound step | Graphs (rank 5) land and absorb its host cost |
| Route read-back removal (`R`) | −0.42 at zero GPU cost, but the device-side resident path (F2b) measured +2.0 ms per step at 404k | A cheaper device-side acquire |
| Verify-row kernels (O1 / O2) | Rejected in session M | – |
| Fixed longer chains | Rejected in session H | Row cost ≤ 0.6 ms |
| Drafter graph | GPU-bound; `D` −0.03 ms | – |

## 5. Lookup drafting on planning prose (deliverable d)

From session H's P and K5 server logs (`speculative source=` lines, windowed per run; [lookup-rounds.txt](../../benchmarks/results/agents/planning-gap-20261212/lookup-rounds.txt)):

| Run (production gate P) | Lookup rounds | Share of rounds | Proposed / round | Accepted / round | Tokens / lookup step |
|---|---:|---:|---:|---:|---:|
| Planning greedy | 193 | 0.7 % | 26.9 | 10.7 | 11.7 |
| Planning T = 1, seed 1000 | 113 | 0.5 % | 21.7 | 7.6 | 8.6 |
| Planning T = 1, seed 20261210 | 101 | 0.3 % | 22.6 | 6.7 | 7.7 |
| Default (code) T = 1, seed 20261210 | 492 | 2.1 % | 38.6 | 22.1 | 23.1 |

**Is lookup a net win on planning prose?** Modelled, it is between −0.6 % and +0.6 %.

- **Per round, a lookup step is more productive than a learned step:** ~8.6 tokens in ~31–33 ms (no drafter, ~23
  rows at ≤ 0.93 ms) against 2.8 tokens in 17.1 ms. Taking it away costs ~2 s of 367 s (+0.6 %) if learned rounds
  would draft those positions at their average.
- **They would not draft them at their average.** Lookup takes the easy rounds. Session K's lookup-off run raised the
  learned average from 2.505 to 2.547 per round on the same greedy text, and with it tokens per step overall.
- **The only same-text pair is greedy, `cap:5`, released head:** lookup on (session I R5) 3.574 tokens per step at
  18.81 ms, 190.0 tok/s; lookup off (session K W) 3.547 at 18.55 ms (derived: tokens per step ÷ tok/s), 191.2 tok/s. Lookup off is +0.6 %, one sample
  each on two boots with different images and tracing: inside the ±1 % band.
- **What lookup costs is rows:** +0.11–0.22 rows per step on average. Its host search per step is not separately
  visible in N2 (no NVTX range of its own); the whole next-step prologue range is 0.06 ms traced.
- **The question is settled by a runtime bracket**, not by more modelling: `WW_PROMPT_LOOKUP`, `WW_OUTPUT_LOOKUP` and
  `WW_ADAPTIVE_LOOKUP` are runtime flags since session J. Plan step 2: control, all lookup off, output lookup off,
  control, on planning T = 1 halves at both seeds, ~1.5 h. This replaces the boot-only premise of the
  [lookup A/B plan](../../benchmarks/harness/plans/app-lookup-ab.md).
- **Any gain stays content-scoped.** Lookup is 2.1 % of rounds and 23 tokens per lookup step on the default set, and
  turning prompt lookup off cost 17 % on 25k edits ([draft blend note](draft-blend-2026-12-08.md)). A global switch
  is out.

- **Measured (session O, 2026-12-12, [report §2](../../benchmarks/reports/session-o-20261212.md#2-lookup-runtime-bracket-plan-step-2)):**
  runtime arms on one held engine, planning T = 1 at both seeds and the code set at seed 20261210.
  - All lookup off (L0): +1.7 to +3.4 % on planning against all four neighbouring controls, through tokens per step
    on different sampled text (the step is not faster). On the code set it is −0.3 / −3.4 %. Not promoted; content
    scope only.
  - Output lookup off: within ±1 % on planning.
  - `WW_ADAPTIVE_LOOKUP=0`: −14 % on planning (≈ 120-token proposals, 2–4 accepted). The adaptive rule is
    load-bearing.

## 6. A per-request or per-content head switch (deliverable e)

**VRAM.** The code head differs from the released head only in its non-expert weights: 65 tensors plus 25 FP8 scales
in the three MTP layers. The routed drafter experts are identical (overlay README in the pack).

- Measured from the overlay's safetensors headers: non-expert 0.664 GiB, experts 4.762 GiB.
- A resident second head costs ~0.66 GiB at the pack's FP8 storage (more if the engine keeps a dequantized copy;
  not checked), on the drafter's device.
- That is a quarter of the two-home duplication (2.5 GiB) that cost −37 % at C6 through expert-cache fills
  (E3 / E4). Expect a few percent at C6 404k until measured.

**Switch rule and value.**

- Released vs code at equal depth: +0.06 per round on planning (session I, both seeds and T = 0), about +2 % tokens
  per step at depth 5. At the gate's depth ~2.9: +1–2 % (estimate). The code head wins on code; the default set
  includes 79–85 % thinking and still favours the code head (session C, vLLM reference).
- So "thinking vs visible" is not the content split. A rule needs the request's kind (planning vs coding). The client
  does not send it, and the system prompt and tools look the same for both sets.
- **Drafter windows are head-specific.** The prefix tier keys draft windows by drafter mode (`src/prefix.rs`, "DS4
  draft window 1" + mode). A switch on a restored prefix starts that head's window cold.
- **Concurrency:** sessions on different heads need two grouped drafter calls per step (estimate: +~1.2 ms per
  multi-session step when mixed, the forward part of §3.5).

**Identity.**

- **T = 0: no change.** Greedy commits do not depend on the head: session I's R5 and C5 boots gave the production
  hashes, and session H held `2bb91304ddcd` from 2 to 7 drafts per round. The brief's "changes text at T = 0" does
  not hold.
- **T = 1: the head changes the sampled text** for the same seed (q enters the accept and residual draws). Both are
  valid samples of p. A seeded run stays reproducible only if the choice is a function of the request and its own
  committed tokens, never of other sessions, timing or acceptance history.

**Verdict: parked.** At most ~2 tok/s on planning, a VRAM cost on the fixture where White Whale leads, and no
request-level signal for the rule. A cheap check exists: one cold boot with `WW_DRAFTER=released` at the production
gate (plan step 2b, optional, ~45 min). Reopen if released gains ≥ 2 % on planning T = 1 at both seeds.

## 7. Text: how much of 188 against 162 is the sampled continuation

Per task, both seeds ([per-task.txt](../../benchmarks/results/agents/planning-gap-20261212/per-task.txt)):

| Task | vLLM tok/s (s1000 / s20261210) | White Whale P tok/s | Ratio | Thinking tokens (vLLM / WW) |
|---|---|---|---|---|
| `plan-configurator-state` | 181.8 / 175.3 | 158.9 / 152.1 | 0.87 / 0.87 | 16.7k, 16.5k / 10.0k, 24.6k |
| `plan-fastapi-review` | 187.2 / 187.6 | 162.2 / 160.9 | 0.87 / 0.86 | 22.7k, 16.7k / 18.1k, 27.3k |
| `plan-rust-async` | 194.7 / 197.0 | 169.2 / 179.1 | 0.87 / 0.91 | 18.8k, 16.9k / 10.8k, 16.9k |
| `plan-dashboard-spec` | 188.7 / 189.3 | 156.0 / 165.8 | 0.83 / 0.88 | 11.6k, 9.7k / 18.1k, 22.4k |
| Set | 188.2 / 187.7 | 161.0 / 162.7 | 0.86 / 0.87 | 69.9k, 59.9k / 57.0k, 91.1k |

- **The gap is uniform:** every task-run is 0.83–0.91 of vLLM's.
- **Length does not drive speed:** our seed 20261210 wrote 60 % more thinking than seed 1000 and ran 1 % faster.
- **Two seeds agree within 0.3 % (vLLM) and 1.1 % (ours).** The same-task spread across seeds is 0.2–6 %.
- **So text is noise, not a component:** ±1 % on the set (~±2 tok/s). At T = 1 both engines sample the same target
  distribution; nothing makes one engine's text systematically harder.

## 8. C3 (306 against 240 tok/s aggregate)

The [C3 note](multi-session-c3-2026-12-11.md) splits that gap: 69 % the C1 tokens-per-step line, 25 % prefill
overlap, 10 % the multi-side gate. The C1 levers carry over:

- Host and launch levers are worth more per C3 step (session D C3 replay: `free` −1.75, `ABTP` −1.89 ms of ~25 ms).
- EP balance is the C3 note's rank 4: `hop_poll` grows +1.57 ms per GPU from C1 to C3.
- The sampling-path diet applies per step and batches across the step's sampled sessions.

## 9. Open questions this study could not close

- **vLLM's step split** (all-reduce cost, drafter cost, its slope): never traced. Its 6-row step is the only data point.
- **The T = 1 sampling path on the critical path:** plan step 1.
- **T = 1 acceptance on identical text** (q rows, not argmax): a teacher-forced comparison of Σ min(p, q) needs
  dumped p and q rows from both engines; it can only move the 5 % "rest".

## 10. Built: the split verification and device-resident draft ids (2026-12-12)

Lever 1, re-targeted after session O's trace (§3.6.1). Branch `feature/sampling-diet` from `main` `544ceb5c`. CPU
only: built and unit-tested, no GPU run yet. Two runtime flags, both default off, both bit-identical to today:

| Flag | What | Measured cost it attacks (§3.6.1) | Modelled saving |
|---|---|---:|---:|
| `WW_SPEC_VERIFY_SPLIT=<blocks per row>` (primary) | `ds4_spec_verify` spread over many blocks per row | 0.617 ms (`spec_verify_rows`) | −0.5 to −0.58 ms |
| `WW_SPEC_SAMPLING_DEVICE=1` | the sampled draft ids stay on the GPU until the host needs them | 0.086 ms (id read-back and the host gap) | −0.03 to −0.08 ms |

### 10.1 As is: one sampled step (C1, `WW_SPEC_SAMPLING=1`, split logits)

Device B holds layers 20–39, the drafter and the head's owner half; device A holds layers 0–19 and the head's peer
half. Times are session O's NT capture (3.44 rows, 2.39 drafted positions; traced).

| # | Where | Work | Host waits? | Measured |
|---:|---|---|---|---:|
| 1 | B | Drafter forward, greedy Markov chain, confidence gate | **Blocking read-back** of ids + confidences: the gate fixes L on the host | in the drafter window |
| 2 | B | `ds4_markov_sample_batch`: per position `markov_rows_batch` (the Markov head, a 517 KB q row), `score_draft_rows`, `finish_draft_rows` | | 0.048 ms (20 µs per position) |
| 3 | B | **Draft-id read-back** (`to_host`, 128 B): a `cudaMemcpy` that drains B's stream behind step 2 | **Blocking**; nothing is issued meanwhile | +0.086 ms to the verify forward's first kernel (incl. 2) |
| 4 | A | Verify forward: ids uploaded from the host (pinned ring), `ds_hc_gather_embed`; at layer 0 the host hashes the Engram n-grams from the host history | | |
| 5 | A → B | `ds4_split_gather`: the peer halves of every row cross the link, `split_interleave` | | 0.019 ms (1.29 MB) |
| 6 | B | Draft ids uploaded again; `ds4_spec_verify`: `spec_verify_rows<<<rows, 256>>>`, one block per row over 129,280 entries, two passes (normalisers; residual or bonus draw: `expf`, Philox, `logf` per entry) | | **0.617 ms** |
| 7 | B | **Verify read-back** (2 × rows floats) | **Blocking**, in place of the greedy commit's | head end → returned 0.664 ms (greedy 0.031) |

- Blocking host round trips per sampled step: 3 (1, 3, 7); greedy has 2.
- **Decode graphs (`WW_DECODE_GRAPH`, off in production):** none of this is inside a captured segment. The embedding
  runs before the per-layer segments adopt `h`; the head, the draw and the verification are eager. Neither flag
  touches a capture (the feed is refused while one records), so no re-capture is needed when either flips.
- **The gate's read-back (1) stays:** L must be chosen on the greedy chain, never on the sampled tokens
  ([spec sampling §3](spec-sampling-2026-12-10.md)).

### 10.2 `WW_SPEC_VERIFY_SPLIT`: the verification over many blocks per row

`ds4_spec_verify_split` (`native/sample.cu`), three launches instead of one:

| Kernel | Grid | Work |
|---|---|---|
| `spec_verify_norm` | 8 warps × {p, q} × rows, 32 threads each | Lane l of warp w folds `max_sum` over ids 32 w + l, + 256, … (the single block's thread 32 w + l), then the warp's shuffle-down tree; stores the warp state |
| `spec_verify_part` | N parts × rows, 256 threads | Folds the 8 warp states in order (`block_max_sum`'s thread-0 loop) into a and b, then the residual (draft rows) or bonus (last row) draw over a contiguous 1/N of the ids, `block_best` |
| `spec_verify_finish` | rows, 256 threads | Reduces the N winners with `best`, repeats the 8-warp fold, and runs the single block's thread-0 acceptance (P(x), Q(x), the (row, 0, 2, 0) uniform, the empty-residual and invalid-id rules) |

**Why the outputs are bit-identical** (same `out` floats for every row, every N):

- **Normalisers.** Float sums depend on order, so the split keeps it: each of the single block's 256 per-thread folds
  runs unchanged (same ids, same order), each warp's shuffle tree is the same code over the same lanes, and the 8 warp
  states are folded in the same order. The kernel reads p and q exactly as before; only which SM runs a warp changes.
  (Combining two per-half partial sums would not be exact: §10.5.)
- **Draws.** Per entry the expressions are copied verbatim from `spec_verify_rows` and get the same a, b, keys and
  seed, so every entry value is the same. The winner is reduced with `best`, a total order (value desc, id asc, an
  invalid id absorbs): any partition of the ids gives the same winner.
- **Acceptance and token:** the single block's thread-0 code with the same inputs.
- The RNG is counter-based (Philox keyed by id, row and seed); nothing is consumed in sequence, so the split changes
  no draw. The session rng is not touched.
- CPU proof (`src/spec_verify_split/tests.rs`): models of both kernels in their own index arithmetic agree bit for bit
  (normaliser bits, winner bits, acceptance, token) on 48 rows × draft and bonus × N ∈ {1, 2, 3, 7, 32, 64, 256},
  including −inf entries, a NaN, a peaked target, P = Q and an invalid id. GPU proof: `spec_verify_split_kernel_…`
  compares the two kernels' output floats bit for bit; `cuda_spec_sampling_verify_split_matches` compares committed
  tokens per step on the checkpoint (§10.6).

**Cost model (unmeasured).** The single block is ~0.6 ms because one SM does all 129,280 entries of a row. Split:
`spec_verify_norm` is a serial fold of 505 entries per lane (latency-bound, ~15–30 µs); `spec_verify_part` at N = 32
and ~3.4 rows is ~110 blocks of 1/32 of the draw work (~10–20 µs); `spec_verify_finish` ~3 µs; two more launches
(~5 µs host in a host-bound step). Kernel 0.617 → ~0.03–0.06 ms: **−0.5 to −0.58 ms per sampled step**, about +3 to
+3.5 % planning T = 1 tok/s. N is the bracket's knob (16, 32, 64); scratch is rows × 128 B + rows × N × 8 B.

### 10.3 `WW_SPEC_SAMPLING_DEVICE`: device-resident draft ids

| As is | With the flag |
|---|---|
| 3: blocking 128 B read-back | Async D2H into a pinned ring slot plus an event behind the draw (`ds_spec_feed_read`); the proposal carries placeholder tokens of the drawn length L |
| 4: ids from the host | Host ids uploaded as before, then one scatter on A overwrites the L drafted rows: A's stream waits for B's draw, peer-copies the 128 B and converts float ids to the u32 bits the gather reads (`ds_spec_feed_scatter`) |
| 4: Engram hash from the host history | The host waits for the event there, after layer 0's attention is issued, and hashes a window with the drawn tokens in place |
| After the forward | `Model::resolve_feed` writes the drawn tokens into the history and the stored chain before `finish_decode` |
| 6: draft ids uploaded | `ds4_spec_verify` (either form) reads them from the draw's buffer on B |

- Blocking round trips per sampled step 3 → 2. Added: one event pair, a 128 B peer copy, one scatter launch.
- Worth at most the measured 0.086 ms (`device_feed_stalls` counts steps where the host still waited at the Engram
  point). Kept because it was built before the trace; it is independent of the split.
- **Fallback (`device_feed_eager`):** two-home steps, the pipelined decode lanes (`WW_DECODE_PIPELINE=1`), the host
  embedding (`WW_GPU_EMBED=0`) or a decode-graph recording resolve before the forward.
- **Runtime switch:** read once per step at the draw; a stored round resolves and verifies by what it stored.

### 10.4 Exactness of the device feed

- **Draws and RNG:** the same kernels, keys and session rng draws (the draw key in `draft_sampling`, the
  verification seed in `verify_sampled`; the flag is an input of neither). CPU test
  `rng_consumption_and_rounds_do_not_depend_on_the_feed` (3,000 reference rounds: same keys, rounds, final rng state).
- **Embedding and Engram:** the scatter writes the draw's ids (`feed_id` equals the read-back's conversion for every
  valid id; a failed chain embeds 0 and fails that session's round at `resolve_feed`). The Engram window reproduces
  every (row, look-back) token of the patched history (`engram_window_equals_the_patched_history`).
- **Greedy:** no sampled chain, no pending feed; the flag is read only inside `sample_chains` after its early return.

### 10.5 The per-half verification: not built

The lever table's original second half ("verify per GPU half, exchange the accept decision or the residual"):

- **The normaliser is order-dependent.** Combining two per-half partial sums rounds differently from the kernel's
  per-thread order; continuing the owner's 256 thread states on the peer (2 KiB per row, one serial hop) is exact
  (`the_normaliser_needs_the_thread_order_not_two_partial_sums`).
- **The residual needs q on the peer half,** and only the drafter's device has q: the same ~258 KB per row would cross
  the link as today's p gather (0.019 ms measured in total). Nothing to win; the split verification (§10.2) is the
  exact form of "more parallel verification".

### 10.6 Tests and the bracket

- CPU (`cargo test --release --locked --features recipe-prefill,flashinfer-prefill`): `src/spec_verify_split/tests.rs`
  (the two kernel models bit for bit, the normaliser order, the flag), `src/spec_feed/tests.rs` (scatter map, Engram
  window, id conversion, rng consumption), the runtime-switch tests of both flags in `src/runtime_flags/tests.rs`.
- GPU (ignored; commands in [tools/test_gpu.sh](../../tools/test_gpu.sh), "Split verification and device feed"):
  `spec_verify_split_kernel_matches_the_single_block` (40 cases, 4,096 and 129,280 entries, N ∈ {1, 7, 32, 64, 256},
  every output float equal), `spec_sampling_device_kernels_match_the_read_back`, and
  `cuda_spec_sampling_verify_split_matches` (checkpoint, seeded T = 1: control, split 32, split 7, feed, split + feed,
  control; one session with ≥ 200 decode steps, then two concurrent sessions; every step's committed tokens and the
  `spec_sampling` counters equal the control's).
- Bracket: [planning-gap round](../../benchmarks/harness/plans/planning-gap-round.md), step 3.
- `/metrics` `spec_sampling`: `verify_split_rounds`; `host_roundtrips`, `device_feed_steps`, `device_feed_stalls`,
  `device_feed_eager` ([API.md](../../API.md), Sampling).

## 11. Measured: session Q (2026-12-12)

[Session Q report](../../benchmarks/reports/session-q-20261212.md), image `white-whale:cc596d8`, one held boot with
production settings (turn steps on). Identical committed text in every arm of a group (T = 1 per-task hashes and the
`spec_sampling` counters equal).

| Lever (§10) | Modelled | Measured (step ms against the two controls) | Verdict |
|---|---:|---|---|
| `WW_SPEC_VERIFY_SPLIT` 16 / 32 / 64 (half A, seed 1000) | −0.5 to −0.58 | −0.28 / −0.33 / −0.36 (control mean) | 64 best |
| `WW_SPEC_VERIFY_SPLIT=64`, halves A + B | −0.5 to −0.58 | seed 1000 −0.40 / −0.32 (+2.47 / +1.99 %); seed 20261210 −0.39 / −0.36 (+2.32 / +2.13 %) | **promoted** (≥ +1.5 % at both seeds) |
| `WW_SPEC_SAMPLING_DEVICE=1` on top | −0.03 to −0.08 | −0.042 (seed 1000), −0.020 (seed 20261210) | not promoted (bar −0.03 at both seeds) |

- Planning C1 T = 1 on this boot: 160.9 → 164.5 tok/s (seed 1000), 159.4 → 163.0 (seed 20261210), against vLLM 188.
- About 0.15–0.25 ms of the modelled saving did not appear: the remaining cost of the split is unmeasured (no trace);
  the normaliser's serial 505-entry fold per lane is the plan's suspect. N above 64 was not tried.
- Lever 5 (decode graphs at planning contexts) was measured in the same session and killed: +1.5 ms per step
  ([decode-graph note §9](decode-graph-50k-2026-12-12.md#9-measured-session-q-2026-12-12)).

## Raw data

[results/agents/planning-gap-20261212/](../../benchmarks/results/agents/planning-gap-20261212/):

| File | Contents |
|---|---|
| `N2.ledger.txt` | `nsys_idle_ledger.py --pairs` on N2 |
| `N2.launch.txt` | `nsys_launch_ledger.py` on N2 |
| `N2.drafter.txt` | `nsys_drafter.py` on N2 |
| `N2.overlap.txt`, `N7.overlap.txt` | `nsys_overlap.py` |
| `N2.replay-097.txt`, `N2.replay-variants.txt`, `N7.replay-0985.txt`, `C3.replay-097.txt` | `nsys_host_replay.py` at the stated `GPU_SCALE` (C3: session D capture, deltas only) |
| `per-task.txt`, `pertask.py` | §7 table |
| `lookup-rounds.txt`, `lookup_log.py` | §5 table (run from `session-h-20261211/part2`) |

The SQLite exports (~0.2 GB each) are not committed: they embed the target environment.
