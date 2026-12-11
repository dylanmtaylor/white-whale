# Verify-row cost and a longer solo chain (plan, session H, 2026-12-11)

**Outcome (session H, [report](../../reports/session-h-20261211.md)):** the plan ran as written, except that `cap:4`
was not run (see the report, §2).

- **Row cost:** 0.93 ms per verified row (greedy, fixed-chain fit), 0.89 ms of it target forward; 1.00–1.02 ms at
  T = 1. About 70 % of it is expert GEMV.
- **`cap:5` rejected:**
  - planning T = 1: −4.7 / −4.6 %;
  - default T = 1: −18 %;
  - C1 404k: −14 %.
- **Break-even:** 0.58 ms per row at the head's measured acceptance.
- **Identity:** greedy `2bb91304ddcd` in every arm.
- **Xid:** 519 → 519.

Source: [vLLM planning reference](../../reports/vllm-planning-reference-20261211.md), ledger open item "Solo verify
cost per extra row". vLLM verifies 5 drafts every step in the same ~17 ms in which White Whale verifies ~4 rows; per
proposed position the acceptance curves are equal. White Whale's solo gate (`fixed:0.4+survival:0.2`) cuts chains at
~2.85 proposed (planning T = 1) because an extra verify row was estimated at ~0.9 ms (B2 trace boot, tracing on: an
upper bound). The report's model: a fixed 5-draft solo chain pays at T = 1 only if a row costs < ~1.1 ms.

Questions: (1) what is the marginal cost of one verified row at production settings, tracing off, and what is it made
of; (2) does `WW_CONFIDENCE_POLICY_SOLO=cap:5` (or `cap:4`) beat the production gate on planning T = 1.

## 1. Mechanics (read from the code)

- `WW_CONFIDENCE_POLICY_SOLO` is **boot-only** (`src/confidence_policy.rs` `configured()` is a `OnceLock`; not in the
  `/admin/flags` set, `src/runtime_flags.rs`). Every arm is a **cold boot** (79 s) of `white-whale:79e7cbe` with a
  fresh private prefix tier. No warm-bracket HOLD.
- `cap:L` alone keeps `min(L, drafted)` positions: a fixed-length chain (the drafter drafts the solo width 9 on every
  learned round; the gate only truncates). The confidence kernel still runs (`gated = !side.is_none()`), as in
  production, so drafter + confidence cost is the same in every arm and **only the verify side changes**.
- Multi-session steps keep the production multi side (`fixed:0.5+survival:0.2`): the solo override replaces only the
  solo side.
- Lookup rounds are not gated: their rows are in the measured rows per step (same greedy text in every arm, so the
  lookup share is nearly constant; the per-source split comes from the engine's `speculative source=` lines).
- Greedy verification commits the target's argmax whatever is proposed, so the planning greedy hash must equal
  `2bb91304ddcd` in **every** arm. A hash change is a defect: stop and report.

## 2. Counters

| Quantity | Source |
|---|---|
| Steps | `/metrics` `batch_steps` delta (app_build `metrics_delta`) |
| Rows per step | 1 + `draft_proposed` delta / steps (learned + lookup) |
| Tokens per step | `generated_tokens` delta / steps |
| Step ms | decode seconds (output tokens / app_build `decode_tok_s`) / steps, as app_build computes it |
| Forward ms (target forward of the step, host wall) | `step_time_ms.forward_ms_p50`, ring of the last 256 decode steps, needs `WW_STEP_TIMING=1` (host `Instant` only, no sync); sampled every 5 s by a poller during the greedy pass |
| Step ring | `step_time_ms.mean` / `p50` from the same samples |

`WW_STEP_TIMING=1` is on in every arm (host timers only, as every warm-bracket boot; same in all arms). The cumulative
`step_timing` draft/forward/finish split counts only steps with two or more sessions, so for C1 the draft + finish +
host share is step − forward.

## 3. Arms (driver `benchmarks/harness/verify_rows.sh`)

| Arm | `WW_CONFIDENCE_POLICY_SOLO` | Runs (C1 unless noted) |
|---|---|---|
| P | unset (production `fixed:0.4+survival:0.2`) | greedy planning; planning T 1 seeds 1000, 20261210; default T 1 seed 20261210; planning C3 T 1 seed 1000 |
| K5 | `cap:5` | same as P |
| K2 | `cap:2` | greedy planning |
| K3 | `cap:3` | greedy planning |
| K7 | `cap:7` | greedy planning |
| K4 | `cap:4` (only if the slope puts the optimum below 5) | same as P |

Commands (one GPU job, production stopped by the driver and restored by its EXIT trap):

```bash
WW_IMAGE=white-whale:79e7cbe STOP_PRODUCTION=1 WW_BENCH_OUT=benchmarks/results/agents/session-h-20261211/<part> \
  ARMS="P=prod@f K5=cap:5@f" env -u SHELLOPTS bash benchmarks/harness/verify_rows.sh
ARMS="K2=cap:2@g K3=cap:3@g K7=cap:7@g" ...            # slope arms
ARMS="N2=cap:2@n N7=cap:7@n" ...                        # attribution: nsys captures (WW_NVTX=1, nsys.yml)
```

Per run, app_build: `--tasks planning` (greedy: `--temperature 0`), `--temperature 1 --seed-base S`,
`--tasks default --temperature 1 --seed-base 20261210`, `--tasks planning --clients 3 --temperature 1 --seed-base 1000`;
always `--log-cmd 'docker logs -t --since {since} white-whale-bench'`, `/metrics` before and after.

**Slope fit:** least squares of step ms on rows per step over P, K2, K3, K5, K7 (greedy pass, identical text); the
slope is the marginal row cost. The same fit on forward ms gives the verify (target forward) part; step − forward is
drafter + confidence + finish + host and should be flat across arms.

**Attribution (≤ 25 min):** two short nsys captures (`nsys.yml`, `WW_NVTX=1`, 4 s of solo planning decode ~2 min
into the greedy pass) on `cap:2` and `cap:7` boots; `analysis/nsys_families.py` per capture; per-family GPU ms per
step difference over the rows difference = per-family row cost (attention, experts, dense, head/drafter, idle).
Profiled boots are never used for speed numbers.

## 4. Gates and verdict

- **Identity:** greedy planning sha `2bb91304ddcd` in every arm (including the nsys boots, where they finish). Any
  difference: stop, restore production, report.
- **Xid** 519 at start; any new Xid or fatal engine line (`prefix_grid.py scan`): stop, restore, report.
- **Speed verdict (planning T 1 C1, two seed bases):** promote the cap if both seeds gain beyond **+3 %** over P, the
  default-set C1 T 1 does not regress beyond −3 %, planning C3 is not worse beyond the band, and the guards are flat.
  Otherwise reject and record the slope and the break-even.
- **Guards** (on a promotion candidate): `warm_bracket.sh C` with `PRIME=cold PHASES=c6,c1,25k,needle`
  `BOOT_ENV=WW_CONFIDENCE_POLICY_SOLO=cap:N`: prime / C6 / C1 404k / 25k / needle hashes = r82 digests; C1 404k step
  ms and 25k tok/s against session G's controls (C1 18.70–18.74 ms, 25k 748.4–751.3 tok/s, C6 forward 37.23–37.77
  ms; ±8 % band). C1 404k and 25k can move (solo steps); C6 and the prime should not.
- **Promotion** (if it wins): `benchmarks/harness/production.env`, `deploy/profiles/tp2-prefill.yml`,
  `~/llm/model-cli/templates/models/white-whale.yml` + `go run . sync` + `go test ./...`, `model-cli stop && model-cli
  switch white-whale`.

## 5. Two-sample rule and noise

- T 1 arms: two seed bases (1000, 20261210); one sample each (C1 seeded T 1 is deterministic per seed).
- Greedy arms: one pass each (deterministic text; step-time noise ~2 % pass to pass, app-planning B2).
- C3 and the default set: one sample each, reported against the ±3 % band (no verdict from them alone).

Budget: P + K5 ≈ 2 × 70 min, slope arms 3 × 12 min, nsys 2 × 8 min, guard ≈ 12 min, K4 70 min if run.
