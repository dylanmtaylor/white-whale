# App fixture: baseline session B (plan, 2026-12-09)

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
- Production image and `production.env`; one boot for steps 1–5 with `WW_SPEC_PROBE=1` (boot-only, measurement only:
  outputs unchanged, ~0.1–0.3 ms per gated solo step, reported as `probe_ms`). The probe costs every timing in steps
  1–5 the same small amount, so they compare with each other, not with a probe-free boot.
- Idle tool prefill: production's cap (`WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768`) is below the fixture's prompts, so it
  cannot fire here (the tool prints a note; `idle_eligible` is false and `idle_prefill_tokens` stays 0). That is the
  production behaviour being measured. A cap A/B is step 7 (optional).

## Steps

Boot (once; `WW_IMAGE` = the production image, run from the repo root):

```bash
export WW_IMAGE=<production image> WW_BENCH_OUT=benchmarks/results/agents/app-baseline-$(date +%Y%m%d)
env -u SHELLOPTS bash -c 'source benchmarks/harness/lib.sh && server_up WW_SPEC_PROBE=1'
LOG="docker logs -t --since {since} dsv41-flash-exl3"
O=$WW_BENCH_OUT
```

| # | Step | Command | Est. min | Decides |
|---|---|---|---|---|
| 0 | Cold boot | above | 1.5 | — |
| 1 | Warm prime: one uncounted pass (compiles first-use kernels, stores the history prefix) | `python3 tools/app_build.py --tasks $T --log-cmd "$LOG" > $O/prime.jsonl` | 8 | Nothing; its hashes are the session's reference for step 2 |
| 2 | Long fixture C1, 2 passes (probe on) | `for i in 1 2; do python3 tools/app_build.py --tasks $T --log-cmd "$LOG" --transcripts $O/tr$i > $O/c1-$i.jsonl; done` | 16 | The baseline: decode tok/s overall and per segment (thinking vs visible), thinking share, prefill / decode / tool share of wall, accepted per step per segment, restored vs `predicted_restore` per request (does the prefix tier restore where `checkpoints()` says), p / q and the modelled tree (2) gain (go if ≥ +15 %, tree note §7), the pass-to-pass noise band, hash identity (pass 1 = pass 2 = prime) |
| 3 | Effort low vs max (default = step 2), 1 pass each | `for e in low max; do python3 tools/app_build.py --tasks $T --effort $e --log-cmd "$LOG" > $O/effort-$e.jsonl; done` | 16 (low ~6, max ~10) | How far effort moves thinking length and share, and wall time per task; whether per-token speed depends on effort (it should not: same steps); input for an agent default |
| 4 | Concurrency, 1 pass each | `for c in 2 3; do python3 tools/app_build.py --tasks $T --clients $c --log-cmd "$LOG" > $O/c$c.jsonl; done` | 22 (C2 ~10, C3 ~12) | Per-client and aggregate decode tok/s (`clients_summary`, `aggregate_decode_tok_s`) vs C1 at ~50k; TTFT under concurrent prefill; whether 2–3 real agents keep the per-agent speed users see |
| 5 | Quality at effort low | `EFFORT=low SERVER=external env -u SHELLOPTS bash benchmarks/harness/quality.sh effort-low` | 20 | Whether effort low keeps GSM8K-200 / HumanEval-164 near the recipe's 98.5 % / 96.3 % and needles at 100k / 400k; with step 3 it decides whether low is a usable agent default |
| 6 | Cold trace boot on the long fixture (not a timing run) | see below | 14 (boot 1.5 + 1 pass, tracing slows decode) | Feeds the CPU replays (confidence-policy, tree and lookup screens) with app-regime rounds: every learned round drafted and verified at full width, with its confidence curve and accepted length |
| 7 | Optional: idle-cap A/B | boot with `WW_IDLE_TOOL_PREFILL_MAX_TOKENS=131072`, rerun step 2 once with `--idle-cap 131072` | 10 | Whether idle tool prefill would help in this regime: `idle_prefill_tokens`, restored tokens and TTFT of the request after a tool call vs step 2 |

Step 6 (after step 5; restores nothing on its own, the prefix tier is fresh):

```bash
env -u SHELLOPTS bash -c 'source benchmarks/harness/lib.sh && server_up WW_SPEC_PROBE=1 \
  WW_CONFIDENCE_POLICY=none/none WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1'
python3 tools/app_build.py --tasks $T --log-cmd "$LOG" --transcripts $O/trace-tr > $O/trace.jsonl
docker logs -t dsv41-flash-exl3 > $O/trace.server.log 2>&1
```

`WW_CONFIDENCE_POLICY=none/none` empties both sides of the production policy (`src/confidence_policy.rs`: a side is
`none` or rules), so threshold 0 applies and nothing is truncated. Greedy verification commits the target's argmax
whatever is proposed, so the task hashes must equal step 2's; a difference is a defect (mark the trace invalid).

End (always): `env -u SHELLOPTS bash -c 'source benchmarks/harness/lib.sh && server_down && restore_production'`.

Total: ~100 min without step 7 (~110 with it).

## What to write down

- Per step: the summary record's `segments` (shares, thinking share, tok/s per segment, tokens per step per segment),
  `decode_tok_s`, `wall_tok_s`, `probe_rates`, and the per-request `restored` / `predicted_restore` / `prefix_line`
  columns (a mismatch between restored and predicted is a prefix-tier finding, not a fixture bug).
- Freeze the step-2 hashes as the app fixture's reference (as `A1` / `NEEDLE_REF` in `warm_bracket.py`) if pass 1 =
  pass 2 = prime; then the warm bracket can drop its per-session prime-app reference.
- Revise `EST["app"]` / `EST["prime-app"]` in `warm_bracket.py` from the measured pass time.

## Decision rules

- Tree speculation (low-confidence note): go to the engine branch only if step 2's modelled tree (2) phase gain is
  ≥ +15 % at the measured row cost; otherwise the next lever is the learned drafter on planning text.
- Effort default: recommend `low` for agents only if step 3 shows a clear wall-time gain per task **and** step 5 is
  within the recipe's quality band.
- Concurrency (proposed threshold): if C3 per-client decode drops below ~70 % of C1, the next round targets multi-session steps at ~50k
  (the six-stream work was tuned at 404k).
