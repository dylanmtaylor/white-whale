# App-building baseline with the speculation probe, gate-lever replay (session B, 2026-12-09)

This was GPU session B of the [app baseline plan](../harness/plans/app-baseline-session.md) and the
[gate-levers plan](../harness/plans/gate-levers-bracket.md). It ran 04:10–05:40 PST on host GPUs 1,2 (GPU 0 was not
used). The engine was `main` da0c298, built as `white-whale:da0c298` from a clean worktree (`/tmp/ww-main-b`, since
removed). Raw files are in [results/agents/app-baseline-20261209/](../results/agents/app-baseline-20261209/).

**Verdicts:**

- **Identity:** pass. All r82 digests are equal.
- **Tree speculation for low-confidence steps:** rejected on the numbers. The confidence gate empties only **0.74 %**
  of solo steps on the app fixture (0.53 % of decode time). The modelled tree (2) gain is **+0.13 %** without the
  parity limit and **+0.10 %** with it. The +15 % bar needs 52–70 % of decode time in gated steps.
- **Gate levers:** all three arms (M, S, B) fail the replay kill rule (< +3 %). M gives +0.02 %, S −0.38 % and
  B −0.34 %. The GPU bracket did not run.
- **Promoted:** `white-whale:da0c298`, which is bit-identical and carries the probe, levers and prefix grid
  default-off. It is now `white-whale:latest` = `ds4-flash-rs:ww-env-latest`. No flag changed.
- **Fixture against the live session:** the fixture does *not* reproduce the live omp session's regime. Its planning
  prose drafts at ~2.6 accepted per step, against ~1.07 in the live session (BENCHMARKS.md, live probes, C1 at
  ~130 tok/s), and its C1 decode is 239 tok/s. So the tree verdict holds for this fixture. The live regime's gated
  share is unmeasured; the next step is a probe boot during a real session.
- **Concurrency:** at C3 each agent gets **127–147 tok/s**, 53–62 % of C1. That is below the plan's 70 % threshold.

Xid 519 → 519 (before / after the probe boot / after the trace boot / end).

## Minutes per step

| Step | Wall (PST) | Minutes | Result |
|---|---|---:|---|
| 0 worktree + `build-image.sh host white-whale:da0c298` | 04:10–04:12 | 2 | built; image `67f042ce7048`; nothing else retagged |
| 1 identity `warm_bracket.sh C C`, cold prime, `PHASES=c6,c1,25k,needle` | 04:13–04:24 | 11 (+7 checking) | pass |
| 2 app baseline (probe boot) | 04:32–05:23 | 51 | done. The first attempt failed the precheck: harness bug, fixed (below) and rerun at 04:34 |
| 3 trace boot + CPU replay | 05:23–05:35 | 12 | trace valid (hashes = step 2), all arms killed |
| 4 warm lever bracket | — | 0 | not run (kill rule) |
| 5 promotion | 05:33–05:40 | 7 | `white-whale:da0c298` in production, healthy |
| 6 records | 05:40– | — | this report |

**Harness bug found in step 2.** `WW_SPEC_PROBE` and `WW_CONFIDENCE_TRACE` were missing from `gen_override.py`
`EXTRA`, so `override.yml` never passed them to the container. The first probe boot therefore had no `spec_probe`
block, and `--require-probe` stopped it as designed. Both names are now in `EXTRA` (with `override.yml` regenerated).
`WW_SPEC_PROBE` had meanwhile also reached main through the perf/tree-lowconf merge; `WW_CONFIDENCE_TRACE` had not.
Before this fix, the trace boot that the gate-levers plan prescribes would also have produced no trace lines.

## Step 1: identity (cold prime, two warm controls)

| Phase | C1 | C2 | r82 reference |
|---|---|---|---|
| prime (six 404k), cold 188.3 s | `50f2bb3e38a0` | — | `50f2bb3e38a0` |
| prime-coding / prime-25k | `eed032bedf26` / `c0203cd51cd1` | — | same |
| C6 404k (18 rows) | `998fc871fe10` | `998fc871fe10` | `998fc871fe10` |
| C1 404k (3 rows) | `8dfdab7eb628` | `8dfdab7eb628` | `8dfdab7eb628` |
| 25k (2 × 6) | `83501200f849` | `83501200f849` | `83501200f849` |
| 100k needle | `bca8b3906203` | `bca8b3906203` | `bca8b3906203` |

These numbers are a sanity check, not a gate: C1 step 18.78 / 18.70 ms; C6 forward 37.50 / 37.83 ms; C6 step 43.05 / 42.61 ms;
25k 750.7 / 747.6 tok/s; cold prime 442.9 s in total; boot 78 s. Control spread was 0.43 % / 0.88 % / 0.41 %. All of
this is within noise of 013676d (18.75 / 37.50 / 742.5). The merged default-off code is a no-op.

## Step 2: app fixture, C1, probe on

Setup: the fixture had the v2 defaults (40k history, 8,192 max tokens, 4 requests per turn, 0.5 s tool delay,
thinking on, greedy). The tasks were `threejs-configurator,fastapi-todo,rust-cli`. The boot was `production.env` +
`WW_SPEC_PROBE=1`, and the harness container was `white-whale-bench`. Each pass made 27 requests, wrote
52,180 output tokens and used 12,228 batch steps.

### Speed and identity

| Pass | Regime | Wall s | Decode tok/s | Wall tok/s | Tokens/step | Accepted/proposed per step | Thinking tok/s | Visible tok/s | Session sha |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| prime | first-pass | 273.6 | 232.5 | 190.8 | 4.255 | 3.275 / 4.655 | 227.8 | 300.6 | `f734cd21075a` |
| c1-1 | repeat | 238.1 | 239.0 | 219.1 | 4.267 | 3.275 / 4.655 | 234.4 | 303.9 | `f734cd21075a` |
| c1-2 | repeat | 238.1 | 239.1 | 219.2 | 4.267 | 3.275 / 4.655 | 234.5 | 303.9 | `f734cd21075a` |
| trace boot (gate off, tracing) | first-pass | 299.1 | 208.8 | 174.5 | 4.668 | 3.692 / 9.319 | 203.6 | 288.5 | `f734cd21075a` |

Pass-to-pass noise is 0.04 % on decode tok/s (c1-1 against c1-2). The prime, both repeats and the trace boot have
identical task hashes: threejs `d7b7935bc768`, fastapi `01931410526d`, rust-cli `7502603b8f6b`. These are this
3-task set's reference. The warm-bracket `app` phase runs all five tasks, so it keeps its per-session prime-app
reference. `EST["app"]` in `warm_bracket.py` is revised from 810 s to 410 s (5 tasks at the measured ~80–90 s per task).

The measured C1 step is **17.85 ms**: decode 218.2 s over 12,228 steps, which equals the probe's
drafted-step mean of 17.89 ms.

| Task (c1-1) | Wall s | Out tok | Decode tok/s | Thinking share | Tokens/step | Mean / max TTFT s (prime) | Prefill / decode share (prime) | Length stops |
|---|---:|---:|---:|---:|---:|---|---|---:|
| threejs-configurator | 72.8 | 14,950 | 223.7 | 0.775 | 3.98 | 1.53 / 3.93 | 14.1 % / 79.0 % | 1 |
| fastapi-todo | 97.3 | 20,255 | 231.6 | 0.960 | 4.05 | 0.94 / 2.71 | 10.3 % / 81.5 % | 2 |
| rust-cli | 67.5 | 16,975 | 265.1 | 0.982 | 4.89 | 1.09 / 1.26 | 9.9 % / 86.2 % | 2 |
| **all** | 238.1 | 52,180 | 239.0 | 0.914 | 4.27 | — | 11.4 % / 82.0 % (prime), 0.8 % / 91.7 % (repeat) | 5 |

Thinking segment: 2.88 tokens per step (2.50 drafted accepted per drafted step). Visible segment: 3.49 drafted
accepted per drafted step.
*Correction (session B2, [report](app-planning-20261210.md)):* the segment split counted the five requests that stopped at 8,192 tokens inside the reasoning as visible. Re-derived with the fix, the thinking segment is 3.22 drafted accepted per drafted step (4.59 proposed).

**What the "thinking" is.** The 91 % thinking share is mostly *code written inside the reasoning*. The long
reasoning blocks (up to ~29k characters, 8,192-token length stops) draft whole files before the `write_file` call.
That is why they decode at 210–270 tok/s. Short planning-prose reasoning in the prime pass (14–800 tokens per
request) ran at 107–215 tok/s, mostly 140–190.

Fixture artefact: the canned `read_file`/`run` results make the model conclude that "the workspace is empty" and
rewrite whole projects. This inflates the code-in-thinking share compared with a real session.

**Planning prose versus long code-in-thinking** (per-request `thinking_probe`, thinking segment only):

| Run | Requests | Thinking tokens | Thinking tok/s | Drafted accepted per step | Gated share (steps / time) | p | q |
|---|---:|---:|---:|---:|---|---:|---:|
| default, short (< 1,000 thinking tokens: planning prose) | 20 | 2,606 | 168 | 2.58 | 0.55 / 0.39 % | 0.50 | 0.33 |
| default, long (≥ 1,000: mostly code in the reasoning) | 7 | 45,094 | 240 | 2.42 | 1.21 / 0.90 % | 0.27 | 0.18 |
| effort low, short / long | 18 / 7 | 1,904 / 37,616 | 163 / 246 | 2.74 / 3.37 | 0.37 / 0.55 % (steps) | 0.33 / 0.19 | 0.50 / 0.40 |
| effort max, short / long | 16 / 8 | 2,164 / 52,136 | 166 / 227 | 3.12 / 2.73 | 0.41 / 1.02 % (steps) | 0.25 / 0.13 | 0.67 / 0.15 |

The fixture's planning prose drafts at 2.6–3.1 accepted per drafted step. The live omp session's long thinking request
drafted at ~1.07 (BENCHMARKS.md, "Live probes"). The fixture therefore under-represents the low-acceptance regime the
tree work was aimed at. The verdict below holds for the fixture. For the live regime, a production probe boot
(`WW_SPEC_PROBE=1`, boot-only) during one real agent session would measure f directly.

### TTFT and restores (prime pass only; first-pass regime)

All 27 requests restored exactly at `predicted_restore`: 0 above and 0 below, so the prefix tier does what
`checkpoints()` says. TTFT by restore distance:

| Case | Requests | Restored / prompt | TTFT s |
|---|---:|---|---|
| first request of the session (nothing stored) | 1 | 0 / 37,827 | 3.93 |
| restore within ~3k of the prompt end | 9 | 36,864 / 37.8–40k; 49,152 / 50–53k | 0.41–0.78 |
| restore 6–12k short (the previous turn's output crossed no stored checkpoint) | 15 | 36,864 / 43.7–48.7k | 0.97–1.37 |
| restore at an earlier grid point (prompt changed below the last chunk) | 2 | 24,576 / 49.7k, 52.6k | 2.71, 3.03 |

This last-turn gap of 6–12k recomputed rows is the case the prefix grid and idle tool prefill target. Idle prefill
cannot fire here: the prompts are above the 32,768 cap.

### p, q and gated share (probe)

Columns: p = top1 / gated; q = top2 / (gated − top1); f = gated share of solo decode time (probe removed); S = gated
step ms (probe removed). Tree (2): h = p + (1−p) q, g = (1+h) S / (S + 2r) − 1, G = 1 / ((1−f) + f/(1+g)) − 1. The
**parity-limited** column uses the tree note's §3.1 model, because trees fire only at odd anchor positions: φ = 1/(2−h),
g = (1 + φh) S / (S + 2φr) − 1, with fixed cost F = 0 (F = 0.65 ms takes off another ~0.01 point). Probe cost:
0.47 ms per gated step.

| Run | Task | Solo steps | Gated | Gated share (steps / time) | p | q | top-4 | S ms | h | g @0.75 / @1.5 | G parity-free @0.75 / @1.5 | G parity-limited @0.75 / @1.5 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|
| default | threejs | 3,749 | 29 | 0.77 / 0.55 % | 0.345 | 0.211 | 0.621 | 12.73 | 0.483 | +32.6 / +20.0 % | +0.14 / +0.09 % | +0.10 / +0.07 % |
| default | fastapi | 4,987 | 41 | 0.82 / 0.61 % | 0.317 | 0.179 | 0.610 | 13.01 | 0.439 | +29.0 / +16.9 % | +0.14 / +0.09 % | +0.10 / +0.06 % |
| default | rust-cli | 3,465 | 20 | 0.58 / 0.40 % | 0.350 | 0.385 | 0.650 | 12.78 | 0.600 | +43.2 / +29.6 % | +0.12 / +0.09 % | +0.10 / +0.07 % |
| default | **all** | 12,201 | 90 | **0.74 / 0.53 %** | **0.333** | **0.233** | 0.622 | 12.87 | 0.489 | +33.3 / +20.7 % | **+0.13 / +0.09 %** | **+0.10 / +0.07 %** |
| effort low | all | 11,364 | 56 | 0.49 / 0.36 % | 0.232 | 0.349 | 0.625 | 13.62 | 0.500 | +35.1 / +22.9 % | +0.09 / +0.07 % | +0.07 / +0.05 % |
| effort max | all | 14,345 | 117 | 0.82 / 0.59 % | 0.248 | 0.261 | 0.598 | 13.14 | 0.444 | +29.6 / +17.6 % | +0.13 / +0.09 % | +0.10 / +0.06 % |

The per-task rows for effort low and max are in `scripts/go.py`'s output (all are below +0.15 %). The c1-2 counters
equal c1-1's. Confidence histogram of the gated steps (default): every score falls in 0.1–0.4 (2 / 17 / 71). Top-1
hits per bucket were 1 / 6 / 23.

**GO computation.** G ≥ +15 % needs f ≥ 52 % of decode time at the measured h and r = 0.75 ms (76 % at 1.5 ms).
With the parity limit it needs 70 % at 0.75 ms and more than 100 % at 1.5 ms. Even a perfect tree (h = 1) needs f ≥ 29.5 %. The measured
f is 0.53 %, so the go bar is about 100× away. The step gain g on a gated step is as modelled (+33 %), but such steps
are rare. The review's q ≥ 0.68 condition (at p = 0.25) is moot: f, not q, is the binding term. The measured q (0.23)
is also well below the 0.48–0.50 the note assumed.

### Effort (1 pass each, first-pass regime; default = the prime pass)

| Effort | Wall s | Out tok | Thinking share | Decode tok/s | Tokens/step | Wall vs default |
|---|---:|---:|---:|---:|---:|---:|
| low | 255.7 | 54,924 | 0.720 | 313.3 | 4.81 | −6.6 % |
| default (75) | 273.6 | 52,180 | 0.914 | 232.5 | 4.26 | — |
| max | 302.8 | 60,963 | 0.891 | 239.8 | 4.23 | +10.7 % |

Effort low does not shorten the session in tokens. It moves code out of the reasoning into visible output: rust-cli
thinking share is 0.51, at 454 tok/s. Per-token speed depends on content, not on effort. The per-task hashes differ
between effort levels, as expected.

**Quality at effort low** (`quality.sh`, thinking on at low; the needles ran at the engine default):

| Check | Effort low | Engine baseline (r68c gate, default) | Recipe |
|---|---|---|---|
| GSM8K-200 | 193/200 = 96.5 % | 197/200 = 98.5 % | 98.5 % |
| HumanEval-164 | 159/164 = 97.0 % | 159/164 | 96.3 % |
| needles 100k / 400k / 100k at 2k tokens | 4/5, 5/5, 5/5 | 4/5, 5/5, 5/5 | — |

Recommendation: keep the default effort for agents. The wall gain (−6.6 %) is not clear, and GSM8K drops 2 points.

### Concurrency (1 pass each)

| Clients | Session wall s | Aggregate tok/s | Per-client decode tok/s | Per-client thinking tok/s | Per client vs C1 (239.0) |
|---|---:|---:|---|---|---|
| 1 | 238.1 | 219.1 | 239.0 | 234.4 | 100 % |
| 2 | 408.9 | 285.8 | 150.9 / 187.7 | 147.9 / 175.8 | 63 / 79 % |
| 3 | 472.1 | 340.6 | 126.8 / 147.1 / 133.0 | 123.6 / 136.8 / 129.1 | 53 / 62 / 56 % |

Client 0 runs the same prompts as C1 and produces the same task hashes at C2 and C3. Client 1's hashes are equal at
C2 and C3. Batching therefore leaves greedy outputs unchanged at these widths. TTFT under concurrent prefill: client
means 0.17–1.98 s, maximum 5.74 s at C2 and 4.50 s at C3.

**C3 per-client decode is 53–62 % of C1, below the plan's 70 % threshold.** Per the plan's decision rule, the next
round targets multi-session decode steps at ~50k, since the six-stream work was tuned at 404k. The C2/C3 thinking
rates (124–176 tok/s) are close to the ~130 tok/s of the live omp session. That is a coincidence, not an
explanation: the live session ran at C1 with ~1.07 accepted drafts per step and a ~15 ms step, and temperature was
ruled out (BENCHMARKS.md, live probes).

## Step 3: trace boot and gate-lever replay

The trace boot used `WW_SPEC_PROBE=1 WW_CONFIDENCE_POLICY=none/none WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1`
on one pass of the same three tasks: 11,204 trace lines; 0 gated steps, as expected. Its hashes equal step 2's, so
the trace is valid. The replay ran `gate_lever_replay.py trace.server.log --policy fixed:0.4+survival:0.2/fixed:0.5+survival:0.2
--step-ms 17.85` with rows at the default 1.0 ms and at 0.75 / 1.5 ms (`--cost all=17.85:R`).

| Arm | Config | Tokens/step | Rows/step | Skip % | Forced (acc/forced) | Lost / recovered | Δ @1.0 ms | Δ @0.75 | Δ @1.5 | Kill rule |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---|
| ref | gate as production | — | — | — | — | — | — | — | — | — |
| M | min chain 1 | 4.336 | 5.775 | 0 | 89 (0.326) | 0 / 0 | +0.02 % | +0.03 % | −0.01 % | dropped |
| M2 | min chain 2 | 4.338 | 5.783 | 0 | 89 (0.528) | 0 / 0 | +0.01 % | +0.03 % | −0.04 % | dropped |
| S | draft skip | 4.277 | 5.677 | 3.0 | — | 631 / 33 | −0.38 % | −0.51 % | −0.12 % | dropped |
| B | both | 4.285 | 5.693 | 2.7 | 84 (0.333) | 575 / 31 | −0.34 % | −0.45 % | −0.13 % | dropped |

The replay's 89 gated rounds and p = 0.326 agree with the probe's 90 and 0.333. Draft skip *loses*: after four empty
rounds, the skipped rounds would have accepted drafts 631 times. All arms are below +3 %, so step 4 (the warm
bracket `C M S B C`) did not run.

## Step 5: production

`docker tag white-whale:da0c298 white-whale:latest`, then `deploy/tag-alias.sh white-whale:da0c298
ds4-flash-rs:ww-env-latest`. All three tags resolve to `67f042ce7048`; rollback is `white-whale:013676d`
(`eb3404a99dcb`). Then `model-cli stop && model-cli switch white-whale`.

The container `white-whale` came up healthy on `67f042ce7048` with `prefix tier: /prefix (523 snapshots, 65004 MiB ...)`.
The tier was kept: the legacy namespace is unchanged (`namespace_with(..., grid=false)`) and the prompt path is
bit-identical (step 1).

A LiteLLM `DeepSeek V4.1 Flash (Rust TP2)` chat on :4000 answered `pong`. No flag changed, so the model-cli template
and `production.env` are untouched. Note: main has since moved to caac6f2 (perf/tree-lowconf and /metrics v2 merged
during this session), so production = da0c298, not the current main.

## Not done

- Step 4 bracket: killed by the replay.
- Prefix-grid bracket ([plan](../harness/plans/prefix-grid-bracket.md)): not run. It needs four cold boots plus a
  driver that re-sends grid-restored prompts cold on fresh boots, and that driver does not exist yet. The
  restore-distance table above sizes its target: 15 of 27 requests recompute 6–12k rows (TTFT 1.0–1.4 s).
- Step 7 (idle-cap A/B): optional, not run.
