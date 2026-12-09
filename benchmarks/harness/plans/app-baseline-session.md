# App fixture: baseline session B (plan, 2026-12-09)

**Outcome (2026-12-09):** run as session B on `white-whale:da0c298`. All steps ran except 7 (optional). Measured times
were prime 4.5 min, a C1 pass 4.0 min, effort low 4.3 min, effort max 5.0 min, C2 6.8 min, C3 7.9 min, quality 10.6 min
and trace boot 6.6 min (including boot). [Report](../../reports/app-baseline-20261209.md).


The first GPU session on the v2 app fixture (`tools/app_build.py`, harness README "App phase"): ~40k-token frozen
history, 8,192 tokens and 4 round trips per user turn, a 0.5 s tool delay, thinking on. Goal: numbers for the regime
the user's real session was in (~50k context, thinking on, planning at ~130 tok/s) before any optimisation arm. Nothing
here has run on a GPU yet; the minutes are estimates (stated assumptions below), to be replaced by the measured ones.

## Assumptions behind the estimates

- One task: ~3.3 user turns, ~8–10 requests, ~25k output tokens at ~180 tok/s (planning ~130, code faster) ≈ 140 s of
  decode, plus prefill (the first request of a cold pass: ~45k tokens at ~13k tok/s ≈ 4 s; later requests restore all
  but the last turn) and ~25 tool calls × 0.5 s. About **2.7 min per task**, **~8 min per 3-task pass**.
- Tasks: `threejs-configurator,fastapi-todo,rust-cli` (TypeScript, Python, Rust). `T=threejs-configurator,fastapi-todo,rust-cli`
  below.
- Image: `white-whale:<sha>` built from merged main (the probe is on main by then; the production image predates it,
  and an engine ignores unknown flags silently, so a production boot with `WW_SPEC_PROBE=1` would give no
  `spec_probe` block and no p / q). `production.env`; one boot for steps 1–5 with `WW_SPEC_PROBE=1` (boot-only,
  measurement only: outputs unchanged, ~0.1–0.3 ms per gated solo step, reported as `probe_ms`). The probe costs every
  timing in steps 1–5 the same small amount, so they compare with each other, not with a probe-free boot.
- Regimes: step 1 (the prime pass) is the only **first-pass** run: its prompts are new to the tier, so its prefill
  share, TTFT and restored-vs-`predicted_restore` are the real-session regime. Steps 2–4 resend byte-identical prompts
  (same history seed, greedy outputs), so the tier restores them from step 1 and `restored` exceeds `predicted_restore`
  (which only knows the current process's prompts): their prefill share and TTFT are the **repeat regime**, not the
  real-session regime. The tool prints the label (`regime` in the summary); decode numbers are valid in both.
- Idle tool prefill: production's cap (`WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768`) is below the fixture's prompts, so it
  cannot fire here (the tool prints a note; `idle_eligible` is false and `idle_prefill_tokens` stays 0). That is the
  production behaviour being measured. A cap A/B is step 7 (optional).

## Steps

Build and boot (once; from a checkout of merged main, repo root):

```bash
env -u SHELLOPTS bash deploy/build-image.sh host          # -> white-whale:<short sha> (WW_FLASHINFER_DIR set)
export WW_IMAGE=white-whale:$(git rev-parse --short HEAD) WW_BENCH_OUT=benchmarks/results/agents/app-baseline-$(date +%Y%m%d)
env -u SHELLOPTS bash -c 'source benchmarks/harness/lib.sh && server_up WW_SPEC_PROBE=1'
LOG="docker logs -t --since {since} white-whale-bench"   # the harness container (lib.sh SERVICE)
O=$WW_BENCH_OUT
# precheck: the probe must be there, else stop (no p / q would be measured)
python3 tools/app_build.py --require-probe --tasks rust-cli --history 0 --max-tokens 16 --requests-per-turn 1 \
  --tool-delay 0 > /dev/null || { echo "engine has no spec_probe counters: wrong image"; exit 1; }
```

Every probe-on command below also passes `--require-probe` (exit 2 with "engine has no spec_probe counters" when the
block is missing). A log command that fails (wrong container name) is reported as `log_error`, never parsed.

| # | Step | Command | Est. min | Decides |
|---|---|---|---|---|
| 0 | Cold boot | above | 1.5 | — |
| 1 | Prime pass (first-pass regime; also compiles first-use kernels and stores the prompts) | `python3 tools/app_build.py --require-probe --tasks $T --log-cmd "$LOG" --transcripts $O/tr0 > $O/prime.jsonl` | 8 | The real-session prefill numbers: prefill share, TTFT, restored vs `predicted_restore` per request (does the tier restore where `checkpoints()` says; judge this **only** here); its hashes are the session's reference |
| 2 | Long fixture C1, 2 passes (probe on; repeat regime) | `for i in 1 2; do python3 tools/app_build.py --require-probe --tasks $T --log-cmd "$LOG" --transcripts $O/tr$i > $O/c1-$i.jsonl; done` | 16 | The decode baseline: tok/s overall and per segment (thinking vs visible), thinking share, decode share, accepted per step per segment, p / q and the modelled tree (2) gain (go rule below), the pass-to-pass noise band, hash identity (pass 1 = pass 2 = prime). Prefill share and TTFT here are the repeat regime (labelled), not the real session |
| 3 | Effort low vs max (default = step 2), 1 pass each | `for e in low max; do python3 tools/app_build.py --require-probe --tasks $T --effort $e --log-cmd "$LOG" > $O/effort-$e.jsonl; done` | 16 (low ~6, max ~10) | How far effort moves thinking length and share, and wall time per task; whether per-token speed depends on effort (it should not: same steps); input for an agent default |
| 4 | Concurrency, 1 pass each | `for c in 2 3; do python3 tools/app_build.py --tasks $T --clients $c --log-cmd "$LOG" > $O/c$c.jsonl; done` | 22 (C2 ~10, C3 ~12) | Per-client stream tok/s (`clients_summary`) and the aggregate (`aggregate_tok_s` = session output tokens / wall) vs C1 at ~50k; TTFT under concurrent prefill; whether 2–3 real agents keep the per-agent speed users see |
| 5 | Quality at effort low | `EFFORT=low SERVER=external env -u SHELLOPTS bash benchmarks/harness/quality.sh effort-low` | 20 | Whether effort low keeps GSM8K-200 / HumanEval-164 near the recipe's 98.5 % / 96.3 %; with step 3 it decides whether low is a usable agent default. `EFFORT` reaches only the quality probe: `needles.py` sends no effort, so the 100k / 400k needles in this step run at the engine default (75), not at low |
| 6 | Cold trace boot on the long fixture (not a timing run) | see below | 14 (boot 1.5 + 1 pass, tracing slows decode) | Only for the gate-lever replay (confidence-policy screens on the CPU): every learned round drafted and verified at full width, with its confidence curve and true accepted length. With the gate off nothing is emptied, so the probe sees **0 gated steps** here: no p / q from this step |
| 7 | Optional: idle-cap A/B | boot with `WW_IDLE_TOOL_PREFILL_MAX_TOKENS=131072`, rerun step 2 once with `--idle-cap 131072` | 10 | Whether idle tool prefill would help in this regime: `idle_prefill_tokens`, restored tokens and TTFT of the request after a tool call vs step 2 |

Step 6 (after step 5; restores nothing on its own, the prefix tier is fresh):

```bash
env -u SHELLOPTS bash -c 'source benchmarks/harness/lib.sh && server_up WW_SPEC_PROBE=1 \
  WW_CONFIDENCE_POLICY=none/none WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1'
python3 tools/app_build.py --tasks $T --log-cmd "$LOG" --transcripts $O/trace-tr > $O/trace.jsonl
docker logs -t white-whale-bench > $O/trace.server.log 2>&1
```

`WW_CONFIDENCE_POLICY=none/none` empties both sides of the production policy (`src/confidence_policy.rs`: a side is
`none` or rules), so threshold 0 applies and nothing is truncated. Greedy verification commits the target's argmax
whatever is proposed, so the task hashes must equal step 2's; a difference is a defect (mark the trace invalid).

End (always): `env -u SHELLOPTS bash -c 'source benchmarks/harness/lib.sh && server_down && restore_production'`.

Total: ~100 min without step 7 (~110 with it).

## What to write down

- Per step: the summary record's `regime`, `segments` (shares, thinking share, tok/s per segment, tokens per step per
  segment), `decode_tok_s`, `wall_tok_s`, `probe_rates`; for step 1 also the per-request `restored` /
  `predicted_restore` / `prefix_line` columns (a mismatch there is a prefix-tier finding; in steps 2–4 restored >
  predicted is expected, see Regimes).
- Freeze the step-2 hashes as the app fixture's reference (as `A1` / `NEEDLE_REF` in `warm_bracket.py`) if pass 1 =
  pass 2 = prime; then the warm bracket can drop its per-session prime-app reference.
- Revise `EST["app"]` / `EST["prime-app"]` in `warm_bracket.py` from the measured pass time.

## Decision rules

- Tree speculation (low-confidence note): go to the engine branch only if step 2's modelled tree (2) phase gain is
  ≥ +15 % at an **assumed** extra-row cost of 0.75 ms (and report it at 1.5 ms, the pessimistic bound; the 404k value
  is ~1.0 ms). This session does not measure the row cost at ~50k: `WW_SPEC_K_SOLO` is boot-only, so a k vs k+1
  step-time comparison needs two boots; it is the first measurement of the tree branch itself. Otherwise the next lever
  is the learned drafter on planning text.
- Effort default: recommend `low` for agents only if step 3 shows a clear wall-time gain per task **and** step 5 is
  within the recipe's quality band.
- Concurrency (proposed threshold): if C3 per-client decode drops below ~70 % of C1, the next round targets multi-session steps at ~50k
  (the six-stream work was tuned at 404k).
