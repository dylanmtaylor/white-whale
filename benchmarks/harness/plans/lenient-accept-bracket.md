# Lenient (typical) acceptance: warm bracket (plan, 2026-12-09)

For `WW_SPEC_ACCEPT=typical` on branch `feature/lenient-accept` (`src/spec_accept.rs`, kernel `ds4_spec_typical` in
`native/sample.cu`, API.md "Lenient acceptance (opt-in)"). Nothing here has run on a GPU. All three flags
(`WW_SPEC_ACCEPT`, `WW_SPEC_ACCEPT_EPS`, `WW_SPEC_ACCEPT_DELTA`) are runtime-switchable, so every arm is a warm flip on
one held engine. **Opt-in by design:** the verdict reports numbers; the user decides whether it is ever enabled. The
default stays `exact`.

Why: planning/thinking text decodes at ~160 tok/s (T = 1) vs ~440 on code at ~50k because the code-tuned drafter
lands ~1.8 of ~2.8 proposed tokens per step on prose (`benchmarks/reports/app-planning-20261210.md`). Typical
acceptance accepts a draft the target finds plausible (P(x) > min(eps, delta · exp(−H))) instead of only the target's
own token, so high-entropy prose should keep more of each chain. The price: outputs are no longer the model's own
distribution.

## Image under test

`white-whale:lenient-<sha>`, built from the head of `feature/lenient-accept` (the combined branch, with
`feature/thinking-temperature` merged) with an explicit tag so production's `white-whale:latest` does not move:

```bash
env -u SHELLOPTS bash deploy/build-image.sh host white-whale:lenient-$(git rev-parse --short HEAD)
export WW_IMAGE=white-whale:lenient-$(git rev-parse --short HEAD)
```

Every section below runs on this image (`WW_IMAGE=$WW_IMAGE` for the harness).

## 0. Before the bracket (GPU, ~10 min, same image)

A failure stops here.

```bash
# kernel vs the CPU reference (<= 1 % of rows may differ at the threshold) and own tokens == ds4_argmax/ds4_sample
env -u SHELLOPTS bash tools/test_gpu.sh spec_accept_kernel -- --nocapture
```

Expected: `spec_typical vs reference (4096 x 120, 129280 x 12): N/792 rows differ` with N ≤ 7, `own token vs exact path: 0 differ`, lenient
acceptances > 0.

**Exact identity (hard gate):** the standard warm bracket at T = 0 with the flag explicitly `exact` must reproduce
every reference hash (the `exact` path is today's code; any change is a defect):

```bash
WW_IMAGE=$WW_IMAGE STOP_PRODUCTION=1 PHASES=app,c1,25k,needle \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C X:WW_SPEC_ACCEPT=exact C
```

## 1. Arms (one pass each, same seeds, on `$WW_IMAGE`)

| Arm | Flags (on top of `production.env`, `WW_SPEC_SAMPLING=1` as promoted) | What it tests |
|---|---|---|
| **E1** | `WW_SPEC_ACCEPT=exact` | control (production: sampled drafts at T = 1) |
| **G** | `WW_SPEC_ACCEPT=exact`, `WW_SPEC_SAMPLING=0` | control with greedy drafts at T = 1 |
| **T9** | `WW_SPEC_ACCEPT=typical`, `EPS=0.09`, `DELTA=0.3` | Medusa defaults |
| **T5** | `WW_SPEC_ACCEPT=typical`, `EPS=0.05`, `DELTA=0.2` | more lenient |
| **E2** | `WW_SPEC_ACCEPT=exact` | closing control |

The typical arms pause `WW_SPEC_SAMPLING` drafting (they verify greedy drafts, as Medusa does), so at T = 1 they
differ from E1 in two ways: the drafts and the rule. **G** isolates the rule: typical vs G is the effect of lenient
acceptance on the same greedy drafts; typical vs E1/E2 is the effect against production. Report both comparisons
explicitly. (At T = 0 G equals E1: greedy sessions never sample.)

```bash
KEY=...   # LiteLLM master key from ~/llm/lite-llm/.env; never paste it into the plan or a commit
flip() { curl -s -X POST localhost:8001/admin/flags -H "Authorization: Bearer $KEY" \
           -H 'content-type: application/json' -d "{\"set\": $1}"; echo; }
metrics() { curl -s localhost:8001/metrics -H "Authorization: Bearer $KEY" | jq -c '{spec_accept, spec_sampling, generated_tokens}'; }
run() {  # $1 = arm label, $2 = task set, $3 = temperature
  metrics > "$OUT/$1-$2-t$3.before.json"
  python3 tools/app_build.py --tasks "$2" --temperature "$3" $( [ "$3" != 0 ] && echo --seed-base 1000 ) \
      --transcripts "$OUT/$1-$2-t$3" --log-cmd 'docker logs -t white-whale --since {since}' > "$OUT/$1-$2-t$3.json"
  metrics > "$OUT/$1-$2-t$3.after.json"
}
arm() {  # $1 = label, $2 = flags JSON
  flip "$2"
  run "$1" planning 1; run "$1" planning 0; run "$1" default 1
}
arm E1 '{"WW_SPEC_ACCEPT":"exact"}'
arm G  '{"WW_SPEC_ACCEPT":"exact","WW_SPEC_SAMPLING":"0"}'
arm T9 '{"WW_SPEC_ACCEPT":"typical","WW_SPEC_ACCEPT_EPS":"0.09","WW_SPEC_ACCEPT_DELTA":"0.3","WW_SPEC_SAMPLING":""}'
arm T5 '{"WW_SPEC_ACCEPT":"typical","WW_SPEC_ACCEPT_EPS":"0.05","WW_SPEC_ACCEPT_DELTA":"0.2"}'
arm E2 '{"WW_SPEC_ACCEPT":"exact","WW_SPEC_ACCEPT_EPS":"","WW_SPEC_ACCEPT_DELTA":""}'
```

The planning set (T = 1 and greedy) is the measurement; the default set at T = 1 is the code regression guard. Greedy
typical hashes differ from exact by design (new outputs, not a defect); keep them only as a reproducibility check of
the typical arm itself.

## 2. Metrics (per arm and task set)

- **decode tok/s** (thinking and visible segment rates), **tokens per step**, **accepted / proposed** (the
  `speculative source=` lines; plus `spec_accept.accepted / spec_accept.proposed` for the typical arms);
- `spec_accept.typical_accepted / spec_accept.accepted`: the share of accepted drafts the exact rule would have
  rejected (how lossy the arm actually is);
- `spec_accept.exact_fallbacks` (expected 0 with `WW_TREE_LOWCONF` off; nonzero only from a sampled chain proposed
  right before the flip);
- thinking tokens per task and wall per task (a lenient rule that makes the model think longer loses on wall time);
- **tool-call validity** (gate, every arm and set): app_build's `tool_call_errors` (per row: unknown tool, arguments
  not a JSON object, a required argument missing or not a string; summed per task and in the summary next to
  `tool_calls`), plus DSML parse failures, which fail the request: the run's `errors` records, the `/metrics`
  `request_errors` / `errors.http_5xx` deltas, and `grep -c DSML` in the engine log for the arm's window. Exact arms
  are expected at 0; **typical is rejected if it introduces any** tool-call error or DSML failure the exact arms (E1,
  G, E2) do not have.

## 3. Quality gates (same held engine, `SERVER=external`, flag set per arm with `flip`)

```bash
for a in exact:'{"WW_SPEC_ACCEPT":"exact"}' typical:'{"WW_SPEC_ACCEPT":"typical"}'; do
  flip "${a#*:}"
  SERVER=external THINKING=1 TEMP=1 SEED=1000 env -u SHELLOPTS bash benchmarks/harness/quality.sh accept-${a%%:*}
done
```

Run the typical gate at the arm the speed numbers favour (T9 by default; repeat for T5 if it is the faster arm).

- GSM8K-200 at T = 1, thinking ON (fixed per-item seeds): typical within **±5 points** of exact;
- needles 100k / 400k (greedy, `quality.sh`): 5/5 at both (typical changes greedy retrieval answers too);
- HumanEval-164 (the probe runs it unless `SKIP_HE=1`): not more than 3 points below exact;
- readability spot check: read three planning outputs of the typical arm (`$OUT/T9-planning-t1/*.json`, final
  assistant messages and one thinking block each) against the same tasks under exact; record in the report whether
  they are coherent, complete and free of repetition loops or garbled tokens (quote any defect).

## 4. Verdict

Report: tok/s and tokens/step per arm and set, the lenient share, the quality numbers and the readability read. No
automatic promotion: the rule changes outputs, so whether to enable it (and for which harness) is the user's call. A
regression of the default set at T = 1 beyond the controls' spread, a quality gate failure, a readability defect, or
any tool-call / DSML error introduced by typical (section 2) is reported as a blocker for that arm.

## 5. Estimated time

Boot + prime ~6 min; section 0 ~15 min; per arm planning T1 ~5 min + greedy ~5 min + default T1 ~3 min ≈ 13 min, 5
arms ≈ 65 min; quality per arm ≈ 25 min (GSM8K thinking + HumanEval + needles) × 2 ≈ 50 min. Total ≈ 2 h.
