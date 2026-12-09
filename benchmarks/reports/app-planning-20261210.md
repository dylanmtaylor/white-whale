# Planning-heavy app set: the speculation regime of live planning sessions (session B2)

This was GPU session B2, the follow-up to [session B](app-baseline-20261209.md). Session B's fixture drafted its
"thinking" at ~2.6 accepted per step because that thinking was mostly code. The live omp session (Vite/Three.js
planning, thinking auto, T = 1 via the LiteLLM deepseek route, ~50k context) ran at ~130 tok/s and **1.07** accepted
per step. B2 adds a planning-heavy task set to `tools/app_build.py` and measures that regime with the spec probe at
T = 0 and T = 1, then replays the gate levers on a trace boot.

The run used host GPUs 1 and 2 (GPU 0 was not used) on `white-whale:da0c298`, the production image, which carries the
probe. It ran 05:53–06:42 PST by the host clock (2026-12-09). The CPU part is on branch `perf/app-planning` from `main`
f50ed35e. Raw files are in [results/agents/app-planning-20261210/](../results/agents/app-planning-20261210/).

**Verdicts:**

- **Identity:** pass. Greedy pass 1, pass 2 and the trace boot have the same session hash, `2bb91304ddcd`. Per task:
  configurator `bd69ad3e1899`, fastapi-review `f2c88bd52bba`, rust-async `2c10e19dcca4`, dashboard `276dd8351570`.
  These are the planning set's reference.
- **The regime is reproduced.** The prose part of the planning set matches the live session. Requests whose
  reasoning is under 15 % code draft at **1.26 accepted per step and 136 tok/s at T = 1**, against ~1.07 and ~130
  live. At T = 0 the same bucket gives 1.73 and 163 tok/s. The whole set mixes in code (models still write code in
  the reasoning). It runs at 2.28 per step at T = 0 and 1.69 at T = 1; session B's fixture ran at 3.27.
- **The gate is not where the regime loses.** In this regime the confidence gate empties only **2.7–2.8 % of solo
  steps (2.1–2.2 % of decode time)**. That is about 4× session B's 0.53 %, but 97 % of solo steps still draft. The low
  acceptance comes from drafted rounds that propose ~2.5–3 drafts and accept ~1.3–1.7. Rounds the gate gives up on
  are not the cause.
- **Tree speculation:** rejected on the planning set. The parity-limited model gives **+0.36 % / +0.23 %** at T = 0
  and +0.25 % / +0.12 % at T = 1 (row cost 0.75 / 1.5 ms), against the +8 % bracket bar. Reaching +8 % would need
  f ≥ 44 % at T = 0 and ≥ 64 % at T = 1 (0.75 ms). The tree bracket was not run, and no image was built from main.
- **Gate levers:** all killed by the replay (< +3 %). M gives +0.08 %, M2 +0.03 %, S −0.44 % and B −0.32 % at
  `--step-ms 16.64`. The warm bracket was not run.
- **Sampling cost:** on the planning set, T = 1 costs **−18 %** decode tok/s (160.9 against 197.2) and −18 % tokens
  per step. On the default set's three session-B tasks it costs −13 % (208.7 against 239.0). The T = 1 output differs
  in content (threejs thinking share 0.35 against 0.78), so that figure mixes content and acceptance.
- **Promoted:** nothing. Production stays on `white-whale:da0c298` (`67f042ce7048`). It was healthy at the end and
  the LiteLLM smoke answered `pong`.
- **Tool fix found on the way:** the segment split counted a request that never leaves its reasoning (a length stop at
  8,192 thinking tokens) as *visible*. It is now all thinking (`segment_steps`, test added). With the fix, session B's
  thinking segment is **3.22** drafted accepted per drafted step, not the 2.50 its report gives (re-derived from its
  raw c1-1 records: `app/sessionB-c1-1.reseg.jsonl`). The tables below use the fix (`scripts/resegment.py`).

Xid 519 → 519 → 519 (before / after the probe boot / after the trace boot).

## Minutes per step

| Step | Wall (PST, host clock) | Minutes | Result |
|---|---|---:|---|
| 1–3 CPU: planning set, `--temperature`, report table, tests | 05:46–05:53 | 7 | `687f8d72` pushed on `perf/app-planning` |
| 4a probe boot (`WW_SPEC_PROBE=1`) + precheck | 05:53:46–05:55:15 | 1.5 | probe block present |
| 4b planning greedy pass 1 (first pass) | 05:55–06:04 | 8.7 | reference hashes |
| 4c planning greedy pass 2 (repeat) | 06:04–06:12 | 8.0 | identity pass |
| 4d planning T = 1 | 06:12–06:21.5 | 9.6 | measurement |
| 4e default set T = 1 | 06:21.5–06:30 | 8.6 | measurement |
| 5a trace boot (gate off, tracing, probe) + 1 greedy pass | 06:30–06:41.5 | 11.4 | hashes = 4b: valid trace |
| 5b CPU `gate_lever_replay.py` | 06:43 | 1 | all arms < +3 % |
| 5c brackets | — | 0 | not run (lever and tree rules) |
| 6 production restore (harness EXIT trap: `model-cli switch white-whale`) | 06:41.5–~06:44 | ~2 | healthy, LiteLLM `pong` |

## The planning set (`--tasks planning`)

There are four tasks of three turns each. Every turn asks for architecture, trade-off or design reasoning before any
code, as specified in the brief:

- `plan-configurator-state`: data model and state management for a Three.js sofa configurator. Three options are
  weighed (store and reducers, signals, ECS); the model picks one and then scaffolds.
- `plan-fastapi-review`: a concurrency review of a 1,776-token FastAPI inventory module embedded in the prompt
  (`FASTAPI_INVENTORY`), then planning the fix.
- `plan-rust-async`: planning a sync → tokio migration of a Rust CLI, listing risks and ordering the steps.
- `plan-dashboard-spec`: the technical plan for a fleet dashboard (components, data flow, testing), then a start on
  the code.

The setup is otherwise the same as the default set: v2 defaults (40k frozen history, 8,192 max tokens, 4 requests per
turn, 0.5 s tool delay, thinking on) and the same canned tool results. `--tasks default` keeps the five original tasks
and remains warm_bracket's `app` phase. `--temperature` defaults to 0; only T = 0 hashes are an identity gate, and the
summary has `identity_gate`. The task definitions are frozen by a sha in `tests/test_app_build.py`.

**Fixture behaviour.** The planning turns make the model think long. At T = 0, 10 of 21 requests stop at 8,192 tokens
inside the reasoning; the first two turns of every task do. Their reasoning is still 0–63 % code by a line heuristic
(`app/requests.md`). Even when asked to plan, the model drafts code in its head. The fastapi review's first turn is the
purest planning prose: 8,192 tokens with 0 % code.

## Step 4: speed, acceptance and probe (C1)

| Pass | Wall s | Out tok | Requests | Decode tok/s | Tokens/step | Step ms | Thinking share | Thinking acc/prop per drafted step | Log acc/prop per round | Session sha |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| planning T0 pass 1 (first pass) | 522.1 | 91,905 | 21 | 193.0 | 3.277 | 16.98 | 0.973 | 2.31 / 3.47 | 2.28 / 3.42 | `2bb91304ddcd` |
| planning T0 pass 2 (repeat) | 479.2 | 91,905 | 21 | **197.2** | 3.281 | **16.64** | 0.973 | 2.31 / 3.47 | 2.28 / 3.42 | `2bb91304ddcd` |
| planning T1 | 573.2 | 84,996 | 28 | **160.9** | 2.681 | 16.66 | 0.968 | 1.74 / 3.08 | 1.69 / 2.99 | (sampled) |
| default T1 (5 tasks) | 515.4 | 86,125 | 50 | 204.8 | 3.587 | 17.50 | 0.772 | 2.37 / 3.85 | 2.60 / 4.18 | (sampled) |
| default T1, session-B tasks only | — | 52,595 | — | 208.7 | 3.771 | — | 0.708 | — | 2.79 / 4.44 | — |
| *session B c1-1, default 3 tasks, T0* | 238.1 | 52,180 | 27 | 239.0 | 4.267 | 17.85 | 0.914 | 3.22 / 4.59 (fixed split) | 3.27 / 4.66 | `f734cd21075a` |
| trace boot (gate off), planning T0 | 595.6 | 91,905 | 21 | 167.0 | 3.686 | 22.07 | 0.973 | 2.66 / 9.11 | 2.69 / 9.13 | `2bb91304ddcd` |

The step is decode seconds over batch steps (C1). The thinking acc/prop columns come from the probe
(`drafted_accepted` and `drafted_proposed` over drafted steps in the thinking segment). The log acc/prop columns are
the engine's per-request `speculative` lines (learned + lookup rounds). Pass-to-pass noise is 2.2 % on decode tok/s
(193.0 against 197.2; pass 1 is the first-pass regime, with 6.5 % prefill share against 0.3 %).

### Per task

| Pass | Task | Decode tok/s | Tokens/step | Thinking share | Thinking acc/prop | Log acc/prop | Gated steps / time | p | q | top-4 | Tree (2) free @0.75/1.5 | Tree (2) parity-limited @0.75/1.5 | Length stops |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---|---|---:|
| T0 (pass 2) | configurator-state | 181.3 | 3.071 | 0.987 | 2.14 / 3.24 | 2.07 / 3.13 | 3.35 / 2.66 % | 0.285 | 0.203 | 0.590 | +0.59 / +0.42 % | +0.38 / +0.27 % | 2 |
| T0 | fastapi-review | 179.6 | 2.912 | 0.984 | 1.95 / 3.03 | 1.91 / 2.98 | 1.84 / 1.45 % | 0.339 | 0.268 | 0.653 | +0.38 / +0.29 % | +0.27 / +0.20 % | 2 |
| T0 | rust-async | 217.9 | 3.754 | 0.992 | 2.80 / 4.14 | 2.76 / 4.08 | 1.53 / 1.13 % | 0.314 | 0.214 | 0.588 | +0.26 / +0.19 % | +0.17 / +0.13 % | 3 |
| T0 | dashboard-spec | 205.3 | 3.349 | 0.941 | 2.34 / 3.44 | 2.35 / 3.45 | 3.89 / 2.97 % | 0.316 | 0.183 | 0.591 | +0.68 / +0.49 % | +0.43 / +0.31 % | 3 |
| T0 | **all** | **197.2** | 3.281 | 0.973 | 2.31 / 3.47 | 2.28 / 3.42 | **2.72 / 2.10 %** | **0.311** | **0.206** | 0.601 | +0.49 / +0.36 % | **+0.32 / +0.23 %** | 10 |
| T1 | configurator-state | 167.1 | 2.829 | 0.994 | 1.88 / 3.24 | 1.83 / 3.15 | 2.64 / 2.02 % | 0.209 | 0.159 | 0.529 | +0.33 / +0.22 % | +0.15 / +0.10 % | 3 |
| T1 | fastapi-review | 144.6 | 2.356 | 0.901 | 1.39 / 2.73 | 1.36 / 2.66 | 2.42 / 1.93 % | 0.239 | 0.154 | 0.463 | +0.34 / +0.23 % | +0.18 / +0.12 % | 1 |
| T1 | rust-async | 165.5 | 2.757 | 0.985 | 1.82 / 3.19 | 1.76 / 3.09 | 2.99 / 2.28 % | 0.210 | 0.168 | 0.403 | +0.38 / +0.26 % | +0.18 / +0.12 % | 2 |
| T1 | dashboard-spec | 165.1 | 2.751 | 0.975 | 1.80 / 3.11 | 1.76 / 3.02 | 3.27 / 2.53 % | 0.222 | 0.177 | 0.464 | +0.46 / +0.31 % | +0.24 / +0.16 % | 2 |
| T1 | **all** | **160.9** | 2.681 | 0.968 | 1.74 / 3.08 | 1.69 / 2.99 | **2.80 / 2.17 %** | **0.219** | **0.165** | 0.472 | +0.37 / +0.25 % | **+0.18 / +0.12 %** | 8 |
| default T1 | threejs | 213.5 | 4.346 | 0.355 | 2.50 / 3.97 | 3.37 / 5.32 | 1.72 / 1.13 % | 0.231 | 0.060 | 0.446 | +0.15 / +0.09 % | +0.05 / +0.03 % | 0 |
| default T1 | fastapi-todo | 230.7 | 3.815 | 0.772 | 2.56 / 4.07 | 2.83 / 4.41 | 0.87 / 0.65 % | 0.186 | 0.200 | 0.512 | +0.11 / +0.08 % | +0.06 / +0.04 % | 2 |
| default T1 | rust-cli | 185.3 | 3.310 | 0.975 | 2.34 / 3.88 | 2.32 / 3.84 | 0.92 / 0.67 % | 0.208 | 0.316 | 0.604 | +0.16 / +0.12 % | +0.11 / +0.08 % | 2 |
| default T1 | nextjs-dashboard | 173.3 | 3.104 | 0.897 | 2.07 / 3.58 | 2.12 / 3.67 | 1.24 / 1.11 % | 0.250 | 0.100 | 0.400 | +0.19 / +0.13 % | +0.11 / +0.08 % | 1 |
| default T1 | pandas-pipeline | 212.3 | 3.443 | 0.862 | 2.35 / 3.75 | 2.45 / 3.89 | 1.65 / 1.22 % | 0.241 | 0.118 | 0.455 | +0.20 / +0.13 % | +0.09 / +0.06 % | 2 |
| default T1 | **all** | 204.8 | 3.587 | 0.772 | 2.37 / 3.85 | 2.60 / 4.18 | 1.29 / 0.96 % | 0.227 | 0.147 | 0.477 | +0.17 / +0.11 % | +0.09 / +0.06 % | 7 |

Pass 1 and pass 2 have identical probe counters, apart from the timing columns. Columns: p = top-1 / gated;
q = top-2 / (gated − top-1); f = gated share of solo decode time (probe removed). The tree models are those of
session B: parity-free G with g = (1+h) S / (S + 2r) − 1, and parity-limited per tree note §3.1, φ = 1/(2−h),
F = 0. Probe cost is 0.455 ms per gated step. The gated step S is 12.98 ms at T = 0 and 12.87 ms at T = 1; the
drafted step is 16.9 / 16.75 ms. The committed-token probability mean on gated steps is 0.18 at T = 0 and 0.13 at
T = 1.

**By segment** (planning, all tasks). Thinking: gated 2.73 % of steps / 2.11 % of time, p 0.312, q 0.207 at T = 0;
2.79 / 2.16 %, p 0.217, q 0.166 at T = 1. The visible segment is ~3 % of tokens and is dominated by lookup-drafted
tool arguments (6.2 accepted per drafted step at T = 0). Its gated share is 1.7 % of steps at T = 0 and 3.2 % at
T = 1.

**Confidence histogram of the gated steps** (0.1 buckets, all scores in 0.0–0.4). T = 0: 5 / 24 / 153 / 579, with
top-1 hits 0 / 5 / 39 / 193. T = 1: 1 / 18 / 142 / 725, with top-1 hits 0 / 5 / 26 / 163. Default set T = 1:
0 / 10 / 52 / 246, with top-1 hits 0 / 0 / 5 / 65. As in session B, the 0.3–0.4 bucket dominates.

### Planning prose against code in the reasoning (per request, thinking segment)

`scripts/requests.py`: code share of each request's reasoning, measured by a line heuristic over the transcript. Only
requests with ≥ 200 thinking tokens are counted. Full per-request rows are in `app/requests.md`.

| Pass | Bucket | Requests | Thinking tokens | Thinking tok/s | Drafted acc/prop per step | Gated share (steps / time) |
|---|---|---:|---:|---:|---|---|
| T0 | prose (< 15 % code) | 4 | 12,752 | 163 | 1.73 / 2.76 | 2.49 / 1.97 % |
| T0 | mixed (15–50 %) | 8 | 61,568 | 186 | 2.24 / 3.34 | 3.14 / 2.40 % |
| T0 | code (≥ 50 %) | 2 | 14,740 | 242 | 3.52 / 5.09 | 0.76 / 0.54 % |
| T1 | prose (< 15 % code) | 7 | 18,135 | **136** | **1.26 / 2.55** | 2.98 / 2.40 % |
| T1 | mixed (15–50 %) | 8 | 63,501 | 169 | 1.89 / 3.24 | 2.77 / 2.11 % |

### Regime comparison

| Source | Content | T | Accepted per step | tok/s (C1) | Gated share of time |
|---|---|---:|---:|---:|---:|
| Live omp session (BENCHMARKS.md, live probes) | Vite/Three.js planning, thinking auto, ~50k | 1 | ~1.07 | ~130 | unmeasured |
| Live probes, 2026-12-10 (brief; 400–500-token requests) | planning, thinking on / off | 0 | 1.43 / 2.81 | — | — |
| Same | same | 1 | 1.10 / 2.30 | — | — |
| Same | prose essay | 0 / 1 | 0.79 / 0.59 | — | — |
| Session B, default fixture (3 tasks) | code-in-thinking | 0 | 3.27 (thinking 3.22) | 239.0 | 0.53 % |
| **B2 planning set, prose requests** | planning prose | 0 | 1.73 | 163 | 1.97 % |
| **B2 planning set, prose requests** | planning prose | 1 | **1.26** | **136** | 2.40 % |
| B2 planning set, all | prose + code in thinking | 0 / 1 | 2.28 / 1.69 | 197.2 / 160.9 | 2.10 / 2.17 % |
| B2 default set, all 5 | code-in-thinking | 1 | 2.60 | 204.8 | 0.96 % |

The prose requests at T = 1 land within ~0.2 accepted per step and ~5 % tok/s of the live session. The fixture now
covers that regime. In that regime the gate empties only ~3 % of solo steps, so whatever is lost there is lost in
drafted rounds. A drafted round in the T = 1 prose bucket proposes 2.55 and accepts 1.26.

## Step 5: trace boot and gate-lever replay

The trace boot used `WW_SPEC_PROBE=1 WW_CONFIDENCE_POLICY=none/none WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1`
with one greedy planning pass. It wrote 24,934 trace lines and gated 0 steps. Its hashes equal step 4's, so the trace
is valid. The replay command was `gate_lever_replay.py trace.server.log --policy
fixed:0.4+survival:0.2/fixed:0.5+survival:0.2 --step-ms 16.64` (the measured planning C1 step, pass 2). The 0.75 and
1.5 ms row costs were run with `--cost all=16.64:R`.

| Arm | Config | Tokens/step | Rows/step | Skip % | Forced (acc/forced) | Lost / recovered | Δ @1.0 ms | Δ @0.75 | Δ @1.5 | Kill rule |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---|
| M | min chain 1 | 3.330 | 4.499 | 0 | 669 (0.300) | 0 / 0 | +0.08 % | +0.12 % | +0.00 % | dropped |
| M2 | min chain 2 | 3.334 | 4.526 | 0 | 669 (0.433) | 0 / 0 | +0.03 % | +0.11 % | −0.13 % | dropped |
| S | draft skip | 3.276 | 4.394 | 3.2 | — | 1,150 / 73 | −0.44 % | −0.56 % | −0.21 % | dropped |
| B | both | 3.291 | 4.434 | 2.5 | 647 (0.297) | 965 / 64 | −0.32 % | −0.38 % | −0.21 % | dropped |

The replay's 669 gated rounds and p = 0.300 are close to the probe's 761 gated steps and 0.311. All arms are below
+3 %, so the warm bracket `C <arm> C` did not run. The tree model is far below its +8 % bracket bar (best: +0.43 %
parity-limited on dashboard-spec), so the tree identity tests and bracket did not run, and no image was built from
main.

**What the f bar means here.** At the measured h (0.453 at T = 0, 0.348 at T = 1) and S ≈ 12.9 ms, the parity-limited
tree reaches +8 % only at f ≥ 44 % (T = 0, r = 0.75 ms) or f ≥ 64 % (T = 1). The parity-free tree needs f ≥ 32 % and
43 %. The bar for +15 % is f ≥ 77 % (T = 0) and is unreachable at T = 1. The measured f is 2.1–2.4 %, even on pure
prose. The tree note's reopen condition (f ≥ 30 %) is not met in the regime it was written for.

## Step 6: production

No bracket ran, so nothing was promoted. The harness EXIT trap ran `model-cli switch white-whale`. Container
`white-whale` came up healthy on `white-whale:latest` = `white-whale:da0c298` (`67f042ce7048`). A LiteLLM
`DeepSeek V4.1 Flash (Rust TP2)` chat on :4000 answered `pong`. The model-cli template, `production.env` and the tags
are unchanged.

## What this suggests (not measured here)

- In the live planning regime, the loss sits in **drafted rounds with short accepted chains**: ~1.3 accepted of
  ~2.5 proposed at T = 1. Gated rounds do not explain it, so levers that act only on gate-emptied rounds (tree, min
  chain, draft skip) cannot reach it. The candidates that remain are drafter quality on prose (a retrain is "not
  recommended" in the ledger: 7–12 days) and cheaper or shorter proposals on low-acceptance rounds. The latter could
  be screened on CPU first with `confidence_replay.py` on this trace (greedy only).
- T = 1 costs a further 18 % against T = 0 on the same prompts. Sampled verification accepts fewer drafts (p 0.22
  against 0.31). The live probes show the same gap (1.43 → 1.10).
- `WW_SPEC_SAMPLING` (exact speculative sampling, default off, merged into main during this session; not in
  `da0c298`) targets this T = 1 gap directly. Its bracket would use `--tasks planning --temperature 1` as the fixture,
  with the prose bucket of `scripts/requests.py` as the regime check.

## Not done

- Tree identity tests and bracket: not reached (model ≤ +0.43 % against +8 %).
- Lever warm bracket: killed by the replay.
- A production probe boot during a real omp session. The planning set's T = 1 prose bucket now stands in for it
  (1.26 against ~1.07). A live f measurement would still confirm the ~2–3 % gated share.
