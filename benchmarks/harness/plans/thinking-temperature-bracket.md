# Thinking temperature at request temperature 1: warm bracket (plan, 2026-12-09)

For `WW_THINKING_TEMPERATURE` on branch `feature/thinking-temperature` ([API.md, Thinking temperature](../../../API.md#thinking-temperature)).
Nothing here has run on a GPU. The flag is runtime-switchable (read by the scheduler between steps), so every arm is a
warm flip on one held engine. Harnesses send temperature 1 for everything; the question is how much decode speed a
cooler thinking segment buys and what it costs in answers.

Motivation (measured before this branch): planning/thinking text decodes at 194 tok/s greedy against ~160 tok/s at
temperature 1 (~160–165 with `WW_SPEC_SAMPLING=1`), because draft acceptance falls under sampling.

## 0. Gates before the bracket (same image, ~10 min)

A failure stops here; it is a defect, not noise.

- **Identity, flag unset:** the standard warm bracket at temperature 0 (greedy hashes) must match a control image
  built from `origin/main`: `WW_IMAGE=<image> STOP_PRODUCTION=1 PHASES=app,c1,25k,needle env -u SHELLOPTS bash
  benchmarks/harness/warm_bracket.sh C C`, hashes equal to the last production bracket.
- **Identity, flag 0 at request temperature 0:** the same bracket with the flag flipped on,
  `C T0:WW_THINKING_TEMPERATURE=0 C`: every hash equals the controls (greedy reasoning at T = 0 is the greedy path).
- **Switch sanity:** `POST /admin/flags {"set":{"WW_THINKING_TEMPERATURE":"0.3"}}` answers `applied`; `/metrics`
  `requests[].thinking_temperature` shows 0.3 on a thinking request and null on one with thinking off; a request with
  `"thinking_temperature": 3` answers 400.

## 1. Arms (on top of `production.env`, i.e. with `WW_SPEC_SAMPLING=1`)

| Arm | `WW_THINKING_TEMPERATURE` | What it tests |
|---|---|---|
| **U** | unset (`""`) | control: thinking at the request temperature 1 |
| **T6** | `0.6` | mildly cooler reasoning |
| **T3** | `0.3` | cool reasoning |
| **T0** | `0` | greedy reasoning (spec sampling sits out the thinking steps: greedy chain) |
| **U** | unset | closing control |

One pass per arm, the same `--seed-base` in every arm (the sampled visible segment then differs only through what the
reasoning committed). Order U T6 T3 T0 U; a second session, if run, reverses it (U T0 T3 T6 U).

## 2. Session (held engine, runtime flips)

```bash
KEY=...   # the master key from ~/llm/models/.env; never paste it into the plan or a commit
flip() { curl -s -X POST localhost:8001/admin/flags -H "Authorization: Bearer $KEY" \
           -H 'content-type: application/json' -d "{\"set\": {\"WW_THINKING_TEMPERATURE\": \"$1\"}}"; echo; }
metrics() { curl -s localhost:8001/metrics -H "Authorization: Bearer $KEY" \
              | jq -c '{generated_tokens, reasoning_tokens, draft_proposed, draft_accepted, spec_sampling}'; }
run() {  # $1 = arm label
  metrics > "$OUT/$1.before.json"
  python3 tools/app_build.py --tasks planning --temperature 1 --seed-base 20261209 --transcripts "$OUT/$1" \
      --log-cmd 'docker logs -t white-whale --since {since}' > "$OUT/$1.json"
  metrics > "$OUT/$1.after.json"
}
flip ""    && run U1
flip 0.6   && run T6
flip 0.3   && run T3
flip 0     && run T0
flip ""    && run U2
```

## 3. Metrics (per arm, from `app_build`'s report and the `/metrics` deltas)

| Metric | Source |
|---|---|
| decode tok/s (decision metric), thinking-segment and visible-segment tok/s | `segments` |
| accepted drafts per step, thinking and visible separately | `segments` (C1 per-segment tokens/step) |
| thinking share of output tokens, output tokens per task | `thinking_share`, `reasoning_tokens` / `generated_tokens` deltas |
| `spec_sampling.steps` delta | should fall with the thinking value (T0: thinking steps run the greedy chain, so only visible steps count) |
| task completion, tool-call parse failures, repetition loops, truncations | transcripts |

A cooler thinking segment may also change the thinking *length*: report tok/s and wall time per task, not only tok/s.

## 4. Quality signal

Cooler reasoning can change conclusions, so the speed number alone decides nothing.

- **GSM8K-200, thinking on, request temperature 1**, flag unset against flag 0 (and the recommended value, if
  different), the same per-item seeds in both arms (`SEED=20261209`, item seed = SEED + index):

  ```bash
  EVALDATA=$HOME/dsv41-evaldata API_KEY=$KEY PORT=8001 SERVED_MODEL=deepseek-flash TEMP=1 SEED=20261209 \
    THINKING=1 MAX_TOKENS=8192 SKIP_HE=1 N_GSM=200 CONC=4 OUT=$OUT/gsm-<arm>.jsonl \
    python3 ~/llm/patches/dsv41-bench/quality_probe_sandboxed.py > $OUT/gsm-<arm>.log 2>&1
  ```

  Expected within ±3 points; a drop beyond that at a candidate value rules the value out.
- **Needles** (`tools/needles.py`, 100k and 400k as in `quality.sh`): `needles.py` sends temperature 0, so the flag at
  0 must reproduce the greedy answers exactly (identity), and at 0.3/0.6 it makes the reasoning *warmer* than the
  request; run them for the chosen value only to confirm no retrieval miss appears (all found, as the controls).

## 5. Recommendation and promotion

This is a user-visible sampling policy, not a speed-only lever: the bracket **recommends** a default, **the user
decides**. The recommendation is the lowest-risk value that gives:

- planning set tok/s ≥ +10 % against both neighbouring controls (U1, U2);
- GSM8K within ±3 points of U, no needle misses, no new truncations or loops in the transcripts;
- task wall time not worse than U (a shorter or longer thinking segment counts).

Only after the user picks a value does it go into the model-cli template (`templates/models/white-whale.yml`,
`WW_THINKING_TEMPERATURE=<value>`) and the harness `production.env`; until then production stays unset (identical to
the pre-feature engine). Results go to the experiment ledger and a dated report under `benchmarks/reports/`.
