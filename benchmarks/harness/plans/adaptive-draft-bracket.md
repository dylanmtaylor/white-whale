# Adaptive draft at temperature 1: held-engine bracket (plan, 2026-12-10)

For `WW_SPEC_SAMPLING_ADAPTIVE_TAU` on branch `perf/adaptive-draft`
([note](../../../docs/notes/spec-sampling-2026-12-10.md), "Adaptive draft"). Nothing here has run on a GPU.

- **The lever:** with `WW_SPEC_SAMPLING=1` (production), each learned draft position whose drafter max probability
  max q ≥ τ drafts the argmax (q row stored one-hot: the position accepts with p(argmax), the greedy draft's rate);
  other positions sample from q as now.
- **Exact by construction:** the choice reads only q, so no quality gate beyond the distribution check below (run
  once, for the most aggressive arm).
- **Runtime-switchable:** every arm is a warm flip on one held engine (no reboot between arms).

## 0. Before the bracket (GPU, ~10 min, same image)

A failure stops here.

```bash
env -u SHELLOPTS bash tools/test_gpu.sh spec_sampling_kernels -- --nocapture
```

Expected, besides the existing lines:

- `adaptive draft: N argmax positions, M sampled` with every row and draw equal to the reference (the spiked positions
  take the argmax, the others sample, the stored row is exactly one-hot in f32);
- `device one-hot row: committed vs p chi2 < 29.88, acceptance ≈ P(x)` (±0.015).

## 1. Arms (one held engine, T = 1, production flags)

| Arm | Flip | What it tests |
|---|---|---|
| **C** | `{"WW_SPEC_SAMPLING_ADAPTIVE_TAU": ""}` | control: pure sampled draft (production) |
| **X0.9** | `{"WW_SPEC_SAMPLING_ADAPTIVE_TAU": "0.9"}` | argmax only where the drafter is very sure (code) |
| **X0.7** | `{"WW_SPEC_SAMPLING_ADAPTIVE_TAU": "0.7"}` | more argmax positions |
| **C** | `{"WW_SPEC_SAMPLING_ADAPTIVE_TAU": ""}` | closing control |

- 1 pass per arm and task set (planning, default), C1.
- The same seeds in every arm: `--seed-base` (fixed per-request seeds, identical request for request).

## 2. Run

```bash
KEY=...   # LiteLLM master key from ~/llm/lite-llm/.env; never paste it into the plan or a commit
flip() { curl -s -X POST localhost:8001/admin/flags -H "Authorization: Bearer $KEY" \
           -H 'content-type: application/json' -d "{\"set\": $1}"; echo; }
metrics() { curl -s localhost:8001/metrics -H "Authorization: Bearer $KEY" | jq -c '{spec_sampling, generated_tokens}'; }
run() {  # $1 = arm label
  for set in planning default; do
    metrics > "$OUT/$1-$set.before.json"
    python3 tools/app_build.py --tasks "$set" --temperature 1 --seed-base 1210 --transcripts "$OUT/$1-$set" \
        --log-cmd 'docker logs -t white-whale --since {since}' > "$OUT/$1-$set.json"
    metrics > "$OUT/$1-$set.after.json"
  done
}
flip '{"WW_SPEC_SAMPLING_ADAPTIVE_TAU":""}'    && run C1
flip '{"WW_SPEC_SAMPLING_ADAPTIVE_TAU":"0.9"}' && run X0.9
flip '{"WW_SPEC_SAMPLING_ADAPTIVE_TAU":"0.7"}' && run X0.7
flip '{"WW_SPEC_SAMPLING_ADAPTIVE_TAU":""}'    && run C2
```

## 3. Metrics (per arm and set)

- **decode tok/s** (the decision metric);
- **accepted drafts per step** (app_build's per-segment drafted proposed/step; thinking and answer separately) and
  `spec_sampling.accepted / spec_sampling.proposed` from the `/metrics` deltas;
- **`spec_sampling.adaptive_argmax_positions` / `adaptive_sampled_positions`** deltas (the share of positions the
  threshold took; 0 / 0 in the controls). Expected: high share on the default set (code), low on planning prose;
- `fallback_resamples` must stay **0** (anything else means the exact path is being skipped).

## 4. Distribution gate (once, X0.7)

`tools/spec_dist_gate.py`, the same protocol as the spec-sampling bracket §2d (1,000 seeds, tokens 2–4, chi-square
homogeneity, p > 0.01 at every position):

```bash
python3 tools/spec_dist_gate.py collect --label c --set '{"WW_SPEC_SAMPLING": "1"}' --out dist-c.jsonl
python3 tools/spec_dist_gate.py collect --label x07 \
    --set '{"WW_SPEC_SAMPLING": "1", "WW_SPEC_SAMPLING_ADAPTIVE_TAU": "0.7"}' --out dist-x07.jsonl
uv run --with tokenizers==0.22.2 python3 tools/spec_dist_gate.py test dist-c.jsonl dist-x07.jsonl
```

A failure is a defect (the rule is exact), not noise: stop and go back to the code.

## 5. Decision (net-benefit rule)

Promote the best τ (`WW_SPEC_SAMPLING_ADAPTIVE_TAU: "${WW_SPEC_SAMPLING_ADAPTIVE_TAU:-<τ>}"` in the production profile,
`production.env`, `gen_override.py`) if:

- tok/s on one set is better than both neighbouring controls beyond the C1/C2 spread;
- the other set is within that spread (not worse than both controls);
- §4 passes; `fallback_resamples` is 0.

Otherwise:

- both τ flat: keep off (the code stays; record the counter shares, they bound what the lever can do);
- a regression on either set: keep off and record it.

One pass per arm: a promotion on a gain inside ±8 % is not decided here; repeat C/Xτ/C once for that τ first.
