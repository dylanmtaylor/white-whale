<!-- status: open
conclusion: Measured 2026-12-11 (session K, K2): G4 (multi = solo side) rejected (+2.1 % / 0.0 %, control spread 2.5 %); the C3 verify row costs 0.94 ms (D5 32.81 ms at ~17.8 rows, inside the model's 32.7-33.2; vLLM 27.75), so the multi gate stays and the row cost (O1 + O2) is the C3 lever; turn steps at C3 cut overlap 35 % / 24 % but per client +5.8 % / -0.5 %: no C3 gain. Design-time summary: The C3 planning gap to vLLM (per client 90.8 vs 114.8 tok/s at T = 1) is 69 % the C1 tokens-per-step gap (2.70 vs 3.17, session I's line), 25 % prefill overlap (others prefilling 7.2 % of each client's decode time vs 2.6 %: our turns compute ~7.2k tail rows, vLLM ~1.0k), 10 % the stricter multi-side gate (tokens per round 2.70 -> 2.65; vLLM flat at 3.19) and -5 % pure decode step (ours 26.6 ms at ~10 rows vs vLLM 26.9 ms at 18 rows). The decode step grows the same on both engines from C1 to C3 (+58 % vs +60 %); vLLM buys 12 more rows with it, so its edge is the cheaper verify row (the C1 lever), not a per-session cost. Cross-home batched drafting is moot in production (all sessions share one home, one grouped drafter call); the multi-side gate is at its modelled optimum (-0.4 to +1.3 %); interleave and chunk size do not cut overlap rows. Ranked: turn-boundary tail steps (built, +2.5 to +4 % at C3), flat expert grid + fetch-miss path (+3 to +6 % at C3 if both land, ~1 ms per step), EP balance, step-tail host. Runtime bracket: plans/c3-runtime-bracket.md.
link: ../../benchmarks/harness/plans/c3-runtime-bracket.md
-->
# The C3 planning gap: what grows per added session, and what vLLM does differently (2026-12-11)

CPU-only design study: code, raw data and counters already in the repo. Nothing was built, booted or run on a GPU
(a GPU session was running). Branch `design/c3-gap` from `main` `9d8ca5f4`. Plan:
[c3-runtime-bracket.md](../../benchmarks/harness/plans/c3-runtime-bracket.md).

**Inputs** (all under `benchmarks/results/agents/`):

| Source | What it gives |
|---|---|
| Session D ([report](../../benchmarks/reports/session-d-20261210.md), `session-d-20261210/`) | Greedy planning C1 / C3 on one held boot: `step-timing` windows, `speculative` lines, `/metrics`, the `WW_MOE_STATS` boot, nsys light captures of C1 and C3 (idle ledger, kernel families) |
| Session G ([report](../../benchmarks/reports/session-g-20261211.md), `session-g-20261211/{AS,AL}/`) | Planning C3 at T = 1, seed base 1000, on production `79e7cbe` (two boots, share on / off) with engine logs and `/metrics` pairs |
| vLLM planning reference ([report](../../benchmarks/reports/vllm-planning-reference-20261211.md), `vllm-planning-20261211/`) | vLLM C1 and C3 at T = 1 (`plan-t1-s1000`, `plan-c3-t1-s1000`): per-request rows and `prom-*` counter dumps |
| B2 trace boot (`app-planning-20261210/app/trace.server.log.gz`) | 24,711 greedy planning rounds traced at width 9 with the gate off (`WW_CONFIDENCE_TRACE=1`): the input of the gate replay in §4 |
| [Verify-row cost note](verify-row-cost-2026-12-11.md), [session H](../../benchmarks/reports/session-h-20261211.md), [session I](../../benchmarks/reports/session-i-20261211.md) | Cost of one verify row (0.93 ms untraced, 0.455 ms expert-weight floor), the exact row levers O1–O5, the equal-depth acceptance gap |

**New tool:** [`benchmarks/harness/analysis/c3_split.py`](../../benchmarks/harness/analysis/c3_split.py) splits a
multi-client `app_build.py` run into:

- per-client tok/s and per-task hashes;
- prefill overlap (session D's 10 ms grid) and TTFT;
- solo vs multi learned rounds from the `speculative` lines;
- step per client, also with the overlap removed;
- `step-timing` windows with ≥ 2.5 sessions;
- `/metrics` verify rows per batch step.

Every "ours" number below that is not quoted from a report comes from it. To reproduce:
`python3 -I benchmarks/harness/analysis/c3_split.py --jsonl <run>.jsonl --log <server log> --m0 <before> --m1 <after>`.
The vLLM counter deltas come from the `prom-plan-*-{before,after}.txt` pairs.

**Second new tool:** [`benchmarks/harness/analysis/c3_gate_model.py`](../../benchmarks/harness/analysis/c3_gate_model.py)
replays multi-side gate policies at C3 from a gate-off trace (§4).

## 0. Answers in brief

1. **Our C3 step on identical text** (session D, greedy, client 0: 17.2 → 27.1 ms) grows like this (§2):
   - expert GEMV +3.5 ms per GPU (distinct experts per layer 19 → 40);
   - peer waits (`hop_poll`) +1.6;
   - dense +0.8, other (MoE helpers, residual, head, drafter kernels) +0.85, attention +0.3, idle +0.8.
   - On the host clock, draft +1.8 ms: one grouped drafter call for all sessions at 0.137 ms per drafted position,
     9 → 20.6 positions.
   - Host time on the critical path *falls* (4.94 → 1.50 ms); launch gaps grow only +0.25 ms.
   - **vLLM at C3:** 3.186 tokens per step per session (C1: 3.173) and **27.75 ms per client step with 18 verify
     rows**, against our 29.1 ms with ~10 rows at T = 1.
2. **Where vLLM's smaller per-session loss comes from** (§1, §3). Per client, C3 is 61.0 % of C1 on vLLM and 56.5 % on
   ours. In log shares, our extra 4.5 points split into:
   - **~77 % prefill overlap:** other clients prefill during 7.2 % of each client's decode time, against 2.6 % on
     vLLM. Our turns compute ~7.2k tail rows per request, vLLM's ~1.0k.
   - **~31 % tokens per step:** our multi-side gate keeps fewer drafts, 2.70 → 2.65 tokens per round; vLLM's fixed
     k = 5 keeps 3.19.
   - **−10 % decode step:** our step grows slightly less than vLLM's.

   The decode step itself grows the same on both engines:
   - ours +58 % (16.8 → 26.6 ms, overlap removed), vLLM's +60 % (16.86 → 26.9);
   - but vLLM's growth pays for **+12 verify rows** (6 → 18), ours for **+6.6** (3.8 → 10.4).

   So vLLM's edge is the **cheaper verify row**, the C1 line, not a smaller per-session cost:
   - its drafter is batched like ours;
   - expert dedup across sessions is the same physics;
   - its CUDA graphs remove launch cost, which at C3 is not on our critical path anyway.
3. **Levers, ranked** (expected gain per client at C3; §4):

   | Rank | Lever | Gain at C3 | Status |
   |---:|---|---:|---|
   | 1 | Turn-boundary tail steps (`WW_PREFIX_TURN_STEPS`): cuts the overlap rows | +2.5 to +4 % | Built, runtime (idle only) |
   | 2 | Cheaper verify rows, O1 flat expert grid + O2 fetch-miss path: their per-row part saves 2.7× more ms at C3 than at C1 | +3 to +6 % if both land (~+2.5 % likelihood-weighted) | Designed, exact |
   | 3 | Multi-side gate re-sweep (runtime) | −0.4 to +1.3 % (model) | Keep unless the bracket's measured row slope is ≤ 0.6 ms |
   | 4 | EP balance (O5): `hop_poll` waits grow +1.6 ms per GPU | +1 to +2 % | Not designed for decode |
   | 5 | Per-session step-tail host (+0.56 ms on dev0) | ≤ +1 to +2 % | Not designed |

   Killed:
   - cross-home batched drafting, and "one drafter call for all sessions": already one grouped call in production;
   - multi width K5 / K6: +0.3 to +0.4 % net, boot-only;
   - interleave and prompt chunk size: overlap costs rows, not scheduling;
   - launch count per layer: ≤ 0.25 ms of growth;
   - the dedup / share path: no decode-path work, measured flat.
4. **Next GPU session:** [c3-runtime-bracket.md](../../benchmarks/harness/plans/c3-runtime-bracket.md). One held boot
   of a main image ≥ `9d8ca5f4`; every arm is a runtime flip; ~80 min, plus ~35 min if Part B triggers.
   - **Part A, gate and row slope** (greedy planning half H1 at C3, same text; 2 samples):
     - control;
     - G4: multi side = solo side;
     - D5: multi side `cap:5`, a diagnostic that measures our step at vLLM's 18 rows.
   - **Part B:** T = 1 seeds 1000 / 20261210, only if G4 gains ≥ 1.5 %.
   - **Part C, turn steps at C3:** first-pass on halves H1 and H2, flag off vs on.

   Then the engineering item: O1 with a C3 gate.

## 1. The gap, decomposed (T = 1, seed base 1000, planning set C3)

| | White Whale C1 | White Whale C3 | vLLM C1 | vLLM C3 | Source |
|---|---:|---:|---:|---:|---|
| Per-client decode tok/s | 160.7 | **90.8** (AS 91.5, AL 90.0) | 188.2 | **114.8** | P2, session G, vLLM report |
| % of own C1 | 100 | 56.5 | 100 | 61.0 | |
| Tokens per round, per session (1 + accepted) | 2.70 | 2.645 (multi rounds 2.60) | 3.173 | 3.186 | `speculative` lines; `vllm:spec_decode_*` |
| Proposed per round (multi) | 2.79 | 2.40–2.43 | 5 | 5 | same |
| Step per client, ms (tokens per round / tok/s) | 16.80 | 29.1 | 16.86 | 27.75 | derived |
| Others prefilling during a client's decode | — | **7.2 %** (6.4–8.0) | — | **2.6 %** (2.2–3.0) | `c3_split.py`, 10 ms grid |
| Step with the overlap removed (1.2× its share) | 16.80 | **26.6** | 16.86 | **26.9** | derived |
| Verify rows per step when three sessions decode | 3.8 | ~10.4 (9.2–9.5 per batch step at 2.66–2.74 sessions) | 6 | 18 (15.7 per iteration at 2.61) | `/metrics`; `vllm:iteration_tokens`, drafts |
| Prompt rows computed per request | — | 7,355 / 7,137 | — | **1,035** (89,044 over 86) | app rows; `vllm:request_prefill_kv_computed_tokens` |
| TTFT mean | — | 1.22 / 1.28 s | — | 0.41 s | app rows |

**Per-client gap to vLLM at C3** (90.8 / 114.8 = 0.791):

| Factor | Ratio | Share of the log gap |
|---|---:|---:|
| Tokens per step, C1 part (2.70 / 3.173) | 0.851 | **69 %** |
| Tokens per step, C3 part ((2.645 / 2.70) / (3.186 / 3.173)) | 0.976 | 10 % |
| Prefill overlap (1 − 1.2 × 7.2 %) / (1 − 1.2 × 2.6 %) | 0.943 | **25 %** |
| Decode step with the overlap removed (26.9 / 26.6) | 1.011 | −5 % |

**Per-added-session part** (C3 as % of C1: 56.5 against 61.0):

| Factor | Share |
|---|---:|
| Prefill overlap | ~77 % |
| Tokens per step (multi gate, K7) | ~31 % |
| Decode step growth (ours +58 %, vLLM +60 %) | ~−10 % |

Notes:

- **The overlap factor.** 1.2× is session D's measured cost of overlap (clients 0/1 gained +6.8 / +6.1 % when their
  overlap fell by 5 points on identical text). In the session G and vLLM bins (requests with ≥ 10 % overlap against
  < 10 %), the factor is 0.8–1.1 for both engines. With 1.0× our excess loss is 4.6 % instead of 5.5 %; the ranking
  holds.
- **vLLM's acceptance does not move with concurrency.** Per position (accepted over drafts):

  | Position | 1 | 2 | 3 | 4 | 5 |
  |---|---:|---:|---:|---:|---:|
  | C3 | 0.784 | 0.563 | 0.389 | 0.266 | 0.184 |
  | C1 | 0.785 | 0.561 | 0.386 | 0.264 | 0.178 |

  Its k is fixed, so its tokens per step stay at C1's.
- **Why our turns compute 7× more prompt rows.** The [turn-TTFT note](turn-ttft-sub-grid-2026-12-11.md): cold
  prefill runs `[last_compute, last_prefix)` as one step, so the next turn restores at the last grid point and
  recomputes ~7.5k rows. vLLM hits its prefix cache to the 64-token block. At C3 those rows run as prompt chunks in the
  same scheduler steps as the other sessions' decode (`step_batch` runs `prefill_step` before `decode_group`,
  `src/model.rs:2155-2240`), so each tail stalls two decoders for ~0.7 s.
- **Greedy confirms the same split** (session D, C3 M1, `c3_split.py`). Client 2 computed 8,597 rows per request.
  Clients 0 and 1, which restored their whole prompts, saw 5.8–6.4 % overlap and ran 109.8–114.9 tok/s. On the M3
  boot (overlap 1.1–1.3 %) they ran 116.6–121.4.

## 2. Our C3 step on identical text (session D, greedy, client 0)

Step 17.2 → 27.1 ms per request (tokens per step 3.283 → 3.112).

**Host clock** (`step-timing`, windows ≥ 2.5 sessions; C1 extrapolated in the report):

| Part | C1 | C3 | Δ | Note |
|---|---:|---:|---:|---|
| Draft | ~1.7 | 3.54 | +1.84 | One grouped `propose_many` call for all sessions (below); 9 → 20.6 drafted positions, **0.137 ms per position** |
| Forward | ~15.4 | 22.28 | +6.9 | |
| Finish | ~0.47 | 0.73 | +0.26 | Accept, sample, bookkeeping per session |
| Host window | ~17.6 | 26.56 | +9.0 | Per-request step 27.09: the rest is prefill overlap and steps with fewer sessions |

**Device clock** (nsys light captures, kernel ms per step, mean of the two GPUs, `session-d-20261210/nsys/`):

| Family | C1 | C3 | Δ | What grows |
|---|---:|---:|---:|---|
| Expert GEMV (`project*`) | 3.96 | 7.45 | **+3.49** | Distinct experts 19.5 → ~40 per layer (§3.4 of the report), ~116 new (layer, expert) per added row |
| `hop_poll` (spin waits on the peer) | 3.51 | 5.08 | **+1.57** | Each card waits for the other's added work. EP parity imbalance grows with jobs (verify-row note §2: mean Δjobs 2.9 → 3.9) |
| Dense `mx_project` / `mx_sum` / `stable_dot` | 4.51 | 5.32 | +0.82 | Mostly the split-K reduce `mx_sum` and router dots (bytes ∝ rows); `mx_project` is flat |
| Other (MoE helpers, residual, head, drafter, hop push) | 2.24 | 3.08 | +0.85 | Epilogues with grid ∝ rows × 6, hop push bytes ∝ rows, drafter kernels |
| Attention / indexer | 0.44 | 0.74 | +0.30 | One grouped launch for all sessions (`attention::forward_group`) |
| Idle (step − busy) | 3.86 | 4.62 | +0.77 | Of it: step tail / drafter host +0.56 ms on dev0 (0.78 → 1.34), launch/back-to-back +0.25 |
| **Step** | 18.16 | 25.79 | +7.63 | |

- **TP hop:** the cross-device signal latency is 0.05–0.09 ms of idle in both captures. The hop's real cost is the
  `hop_poll` waits, which depend on what the other card does: imbalance and the peer's own expert growth.
- **Host / launch:**
  - host on the critical path: 4.94 → 1.50 ms;
  - launch-to-start plus back-to-back gaps: 0.66 → 0.91 ms.

  At C3 host issue hides behind longer kernels. The per-session host items are attention issue (0.38 ms) and
  `res_acquire` (0.09 ms), both < 0.5 ms (session D kill rule 5).
- **Drafter: one call for all sessions.** Production does not set `WW_HOMES`, so `Runtime::home_for` returns `None`
  for every session (`src/runtime.rs:2077`). `learned_proposals` therefore never takes its per-home serial branch
  (`src/model.rs:2956-2970`); it runs `draft::propose_many` once over all sessions (`WW_BATCH_DRAFT=1`), and the
  spec-sampling draw is one batched launch triple (`sample_chains`).
  - The serial-home premise of the multi-session note's lever 2 holds only with `WW_HOMES=2`.
  - The draft growth is the grouped forward's rows: 0.137 ms per drafted position, 7 per session at K7.
- **Prefill overlap:** session D measured ~1.2× its time share. G and the vLLM bins give 0.8–1.1× (§1).

**vLLM's C3 step from its counters** (`prom-plan-c3-t1-s1000-*`):

- 27,677 engine iterations; 72,252 drafts, i.e. 2.61 sessions per iteration;
- 753 s wall, i.e. 27.2 ms per iteration including prefill and idle;
- request decode time 2,007 s;
- per client step 27.75 ms with all three decoding (18 rows);
- prefill: 89,044 computed tokens, 26.4 s in total.

vLLM's per-step split is not measurable from the counters: no `step-timing` equivalent, no nsys of vLLM.

## 3. Why vLLM's step carries 18 rows in the time ours carries ~10

The same physics on both engines:

- the expert weight bytes per distinct expert;
- the ~116 new distinct experts per added row: the session D table gives 2.9 per layer per row between 10 and 14
  rows, the same as solo, and 2.3 between 14 and 19;
- cross-session dedup.

What differs (verify-row note §3, recipe README):

| vLLM has | Effect at C3 | Usable here? |
|---|---|---|
| **CPU host experts:** 5,296 of 15,360 experts (34 % by count, the cold ones) computed on the CPU pool beside their weights, captured in the decode graph | Removes those experts' bytes from the GPU step. Cold experts are exactly the ones extra rows add, so the share h is larger at 18 rows than at 6 (h not measured, likely 5–10 % of selections at C1) | **No**: output-class change, `WW_CPU_EXPERTS` rejected (ledger; 0–4 of 36 responses identical) |
| Flat persistent fused MoE (`xmoe`) | No wave tails, no per-launch fixed cost; scales with jobs | **Yes:** O1, bit-exact |
| TP experts (half of every expert on each card) | No EP imbalance, so none of our growing `hop_poll` waits | Output class; the exact alternative is O5 balance |
| No expert upload on the critical path (CPU serves misses) | Our C3 misses are 1.2 % of selections, twice C1's: 145–330 MiB per step, 1.69 ms of copies on the path | **Yes:** O2, bit-exact |
| `FULL_DECODE_ONLY` CUDA graphs | Removes launch cost | Not a C3 item: ours is 0.91 ms and hidden behind kernels |

**What the C3 point adds to the verify-row question.** The note had one vLLM point (17.3 ms at 6 rows); this gives a
second (27.75 ms at 18 rows, three sessions).

- **If vLLM's per-session non-row cost equals ours** (~1.6–2.4 ms per added session, the residual of our own growth
  after 0.93 ms per row): its row costs **~0.57–0.65 ms** at C3.
- **If it is near zero:** its row costs ~0.84 ms.

Either way, our row at C3 (~0.85–0.93 ms, distinct-expert slope unchanged) is the most expensive part of the picture.
Part A's D5 arm measures our C3 row directly (plan).

## 4. Levers, ranked

Gains are per client at C3 on the planning fixture, against today's ~27–29 ms step. Identity risk is for greedy
hashes.

| # | Lever | Mechanism and evidence | Expected at C3 | Identity | Effort | Status |
|---:|---|---|---:|---|---|---|
| 1 | **Turn-boundary tail steps** (`WW_PREFIX_TURN_STEPS=1`, gap 1024) | Turns restore at the previous request's last block: tail 7,518 → ~2.6k rows (the note's fit 0.316 s + 0.0966 ms per row at its modelled 0.57 s), TTFT 1.03 → 0.57 s ([note](turn-ttft-sub-grid-2026-12-11.md)). Overlap share scales with the others' prompt time: 7.2 % → ~4 % | **+2.5 to +4 %** (3.2 points of overlap × 0.8–1.2) | Changes multi-turn greedy hashes by design (new cold steps); quality co-gate in the [turn-TTFT plan](../../benchmarks/harness/plans/turn-ttft-bracket.md) | Built, merged on main, runtime (idle only) | Part C of the plan, unless the turn-TTFT bracket decides it first |
| 2 | **Cheaper verify row:** O1 flat expert grid, then O2 fetch-miss path ([verify-row note](verify-row-cost-2026-12-11.md) §4) | Both act per row and per step. At C3: ~10.4 rows instead of 3.8, and fills per selection double (1.2 % vs 0.6 %). O1: 0.03–0.05 ms per row + 0.2–0.3 base ≈ −0.5 to −0.8 ms. O2: 0.03–0.05 per row + 0.1–0.3 base ≈ −0.4 to −0.8 ms | **+3 to +6 %** if both land (−0.9 to −1.6 ms; at C1 −0.6 to −1.0 ms, also +3 to +6 %); ~+2.5 % likelihood-weighted | Bit-exact | O1 2–3 d, O2 1–3 d | Planned: [verify-row kernel plan](../../benchmarks/harness/plans/verify-row-kernel-bracket.md) Parts B–C. Add a C3 gate (plan here, §"After the bracket") |
| 3 | **Multi-side gate policy** (runtime, `WW_CONFIDENCE_POLICY` multi side) | Replay below: flat optimum around `fixed:0.4`–`0.5`; production sits in it | −0.4 to +1.3 % | None (gate changes speed only; greedy is batch-invariant) | 0 | Part A of the plan; its real output is the measured C3 row slope (D5) |
| 4 | **EP balance at decode** (O5) | `hop_poll` +1.57 ms per GPU from C1 to C3. The imbalance part (~0.5–0.6 ms per step fixed + 0.02–0.03 per row at C1) grows with jobs; static parity placement (`WW_OWNER_DIV`) | +1 to +2 % (−0.3 to −0.5 ms) | Bit-exact (placement only) | 3–5 d + study | Ledger open item "EP expert balance" (prefill); needs a decode study |
| 5 | **Per-session step-tail host** | Idle "step tail / drafter host" on dev0 0.78 → 1.34 ms (both-idle part 0.30 → 0.64); finish 0.47 → 0.73 ms | ≤ +1 to +2 % | None (host order) | Unknown: needs a host breakdown (`nsys_host_replay.py` on the C3 capture) | Not designed |

**Killed or moot, with the reason:**

| Lever | Why |
|---|---|
| (b) Cross-home batched drafting | Moot. Production has one home (`WW_HOMES` unset → `home_for` = `None`), so the drafter already runs once for all sessions. Session D's +0.9 ms per session is the grouped forward's 7 extra drafted positions |
| (c) One drafter call for all sessions | Already the case (`propose_many`, one batched spec-sampling draw) |
| Narrower multi width (K5 / K6) | Replay: cap 6 / cap 5 at multi lose 1.1 / 2.8 % tokens; the drafter saves 0.41 / 0.82 ms (+1.5 / +3.1 %). Net +0.4 / +0.3 %, and `WW_SPEC_K` is boot-only |
| (d) Launch count per layer | C3 launch/back-to-back idle +0.25 ms. Attention is already one grouped launch; `WW_DENSE_GROUPED` was flat (r77). `WW_FAST_ATTN_V3_MIN_ROWS` below 16 loses at 7–10 rows (r79) |
| (e) Interleave / smaller chunks while decoding | The overlap cost is the rows computed, not their placement. `WW_PREFILL_INTERLEAVE` (layer slices) measured −0.5 % on C3 (session F). The chunk size is boot-only (`--chunk-size`), changes prefill numerics and does not reduce rows. Only fewer rows (lever 1) helps |
| Idle tool prefill at C3 | Runs only when no session is active or waiting (`src/api/scheduler.rs:655-690`), never at C3. The 32,768 cap also excludes the ~40k planning sessions; 65,536 was rejected (session F) |
| (f) Dedup / share path | `share_pass` returns at once for steps without a prefilling follower. `prefix_share` only gates prompt chunks (`src/model.rs:2163-2230`); no decode-path work. Measured: session G planning C3 −0.3 % (share inactive), C6 404k step 42.55 vs 42.27–42.75 ms |

**Multi-side gate replay** ([`analysis/c3_gate_model.py`](../../benchmarks/harness/analysis/c3_gate_model.py) on the B2 trace, defaults = this table):

- **Inputs:**
  - 24,711 greedy planning rounds with full width-9 curves, truncated to the multi width 7;
  - each round treated as one session's multi round, three sessions per step;
  - step = 27.1 ms (session D C3, same text) + row_ms × (rows − 11.4), where 11.4 is the production multi side's
    modelled rows (measured: 10.37 per batch step at 2.69 sessions = 11.1 at 3).
- **Breakeven.** A row is worth keeping when its acceptance exceeds row_ms × aggregate tokens per ms:
  - C3: 0.93 × 9.19 / 27.1 = **0.32**;
  - C1: 0.93 × 3.33 / 16.6 = 0.19.

  The multi side must be stricter than solo: one row slows three sessions.

| Multi side | Proposed / accepted per round | Rows per step | Δ per client at 0.70 / **0.93** / 1.10 ms per row |
|---|---|---:|---|
| `fixed:0.5+survival:0.2` (production) | 2.80 / 2.064 | 11.40 | 0 |
| `fixed:0.45+survival:0.2` | 3.03 / 2.145 | 12.08 | +0.9 / **+0.3** / −0.1 % |
| `fixed:0.4+survival:0.2` (= solo side, arm G4) | 3.18 / 2.196 | 12.55 | +1.3 / **+0.3** / −0.3 % |
| `fixed:0.3+survival:0.2` | 3.31 / 2.232 | 12.94 | +1.4 / **+0.2** / −0.7 % |
| `fixed:0.55+survival:0.2` | 2.54 / 1.958 | 10.62 | −1.5 / **−0.8** / −0.3 % |
| `fixed:0.6+survival:0.2` | 2.25 / 1.824 | 9.76 | −3.8 / **−2.3** / −1.3 % |
| `fixed:0.5+survival:0.2+cap:5` (≈ K5) | 2.58 / 1.910 | 10.74 | −3.4 / **−2.8** / −2.4 % (before the drafter's +3.1 %) |
| `cap:5` (vLLM's chain, arm D5) | 5.00 / 2.264 | 18.00 | −9.0 / **−13.2** / −16.0 % |
| `none` (all 7) | 7.00 / 2.518 | 24.00 | −13.4 / **−19.8** / −24.0 % |

- The optimum is flat (±0.3 % between 0.4 and 0.5 at 0.93 ms) and does not move unless the C3 row is well below
  0.7 ms. So `fixed:0.5` is still right now that the row cost is known.
- At T = 1 there is no trace (the B2 trace boot was greedy). Session G's multi rounds keep 2.40 drafts and accept
  1.60 (0.67 per kept draft) against solo P2's 2.79 / 1.70 (0.61). The same flatness is expected; Part B checks it
  only if Part A shows a gain.
- **`cap:5` at C3 predicts 32.7–33.2 ms per step** at 18 rows (row 0.85–0.93 ms). vLLM runs 18 rows in 27.75 ms.
  The arm measures this gap directly.

## 5. Kill rules

1. **Turn steps at C3 (Part C):** per-client tok/s < +1 % on both pairs, or overlap share down < 30 % → C3 is no reason
   to promote. The turn-TTFT bracket still decides on TTFT, and it owns the quality co-gate and the identity gates.
2. **Multi-side gate:** G4 < +1.5 % against both neighbouring controls in Part A → close the lever with the measured
   numbers; no Part B. Any Part A greedy hash ≠ the session's first control → stop (the gate must not change greedy
   text).
3. **Row slope (D5):**
   - measured C3 slope ≥ 0.8 ms per row → the multi gate stays and the C3 work is O1 / O2;
   - ≤ 0.6 ms per row → re-run the §4 replay at the measured slope and bracket its best multi side (runtime).
4. **O1 / O2 at C3:** the [verify-row kernel plan](../../benchmarks/harness/plans/verify-row-kernel-bracket.md)'s kill
   rules apply. Add: C3 H1 greedy step −0.4 ms or more, else the C3 claim of rank 2 is wrong.
5. **The whole line:** if levers 1 + 2 land and C3 per client stays < 60 % of C1 at T = 1, the remaining per-session
   cost needs a decode-side EP-balance study (rank 4) before any further C3 work.

## 6. Measured: the runtime bracket (2026-12-11, [session K](../../benchmarks/reports/session-k-20261211.md) K2)

Greedy H1 at C3 on one held boot of `white-whale:a56ac98`, every arm a runtime flip. Gates 1 and 2 pass (P1 = solo
hashes; every gate arm = P1).

| Run | Per-client mean tok/s | Step (≥ 2.5 sessions) | Multi proposed / accepted per round |
|---|---:|---:|---|
| C-1 / C-2 / C-3 | 113.5 / 110.7 / 113.0 | 25.61 / 26.27 / 25.72 ms | 2.56–2.58 / 1.81–1.82 |
| G4-2 (G4-1 discarded: memory episode) | 113.0 | 27.12 ms | 2.970 / 1.961 |
| D5 | 99.5 | 32.81 ms | 4.999 / 2.148 |

- **Kill rule 2: G4 closed.** +2.1 % against C-2, 0.0 % against C-3, with a control spread of 2.5 %. The replay's
  +0.3 % was right: +8 % accepted per multi round costs +1.1 ms per step.
- **Kill rule 3: row slope 0.94 ms** (D5 against C-1 / C-2: +6.87 ms for +7.3 rows), and 0.95 ms from G4.
  - It equals the solo row (0.93 ms, session H).
  - D5's 32.81 ms at ~17.8 rows sits inside the §3 model (32.7–33.2 at 18). vLLM: 27.75 ms.
  - The multi gate stays; O1 / O2 are the C3 lever (kill rule 4's C3 gate applies).
- **Kill rule 1: turn steps give no C3 gain.**
  - Overlap 6.8 → 4.4 % (H1 first pass) and 8.5 → 6.5 % (H2, histories restored).
  - Computed rows per request 12.2k → 9.5k and 6.3k → 3.1k.
  - Per client +5.8 % and −0.5 %: the clean pair (H2) is flat.
  - The rows the flag removes are not where the other sessions' decode time goes at this overlap level. §4's
    +2.5 to +4 % did not materialise.
  - The flag also changes greedy text at C3: a clip changes a cold prompt's chunk boundaries.
- **The prefill-overlap share** (25 % of the gap in §1, T = 1) was 6.8–8.5 % on the greedy first passes here. The
  repeat-regime runs (A) had 0.6 %, so Part A measures pure decode.

## Sources

Code: `src/model.rs` (`learned_proposals` 2947–2999, `step_batch` 2075– (prompt chunks before decode: 2155–2240), `share_pass` 2483–2530, idle tool
prefill 1904–1990), `src/runtime.rs` (`homes` / `home_for` 2066–2079), `src/draft.rs` (`propose_many`,
`sample_chains`), `src/api/scheduler.rs` (idle branch 655–690). Data and tools: listed under Inputs;
`benchmarks/harness/analysis/c3_split.py` and `c3_gate_model.py` (new; the latter reuses `confidence_replay.py`'s
policy grammar).
