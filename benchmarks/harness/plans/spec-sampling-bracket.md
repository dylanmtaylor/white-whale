# Speculative sampling at temperature 1: warm bracket (plan, 2026-12-10)

For `WW_SPEC_SAMPLING` on branch `perf/spec-sampling` ([note](../../../docs/notes/spec-sampling-2026-12-10.md)).
Nothing here has run on a GPU. Both flags (`WW_SPEC_SAMPLING`, `WW_SPEC_SAMPLING_DRAFT_TEMP`) are runtime-switchable,
so every arm is a warm flip on one boot. Needs `tools/app_build.py --tasks planning --temperature 1` from
`perf/app-planning` (merge it first, or run `app_build.py` from that branch's checkout against this image).

## 0. Before the bracket (GPU, ~10 min, same image)

A failure stops here.

```bash
# kernels vs the CPU reference: verify rows, the device committed-token histogram, the sampled Markov chain
env -u SHELLOPTS bash tools/test_gpu.sh spec_sampling_kernels -- --nocapture
```

Expected: `spec_verify vs reference: N/500 rows differ` with N ≤ 5 (float ULPs only), device chi2 < 29.88, chain rows
within 1e-3 and every draw equal to the reference.

## 1. Arms

| Arm | Flags (on top of `production.env`) | What it tests |
|---|---|---|
| **C** | none (`WW_SPEC_SAMPLING` unset) | control (plain rule, greedy drafts) |
| **X** | `WW_SPEC_SAMPLING=1` | sampled drafts, exact rule, draft temperature × 1 |
| **C** | none | closing control |
| (**X5**) | `WW_SPEC_SAMPLING=1,WW_SPEC_SAMPLING_DRAFT_TEMP=0.5` | only if X regresses the code guard (§3) |

## 2. Sessions (two samples, A/B/A, second session reversed where it has more than one X arm)

**2a. Greedy identity arm (hard gate, first):** the standard warm bracket at temperature 0 with the flag flipped on.
Greedy sessions never sample, so every hash must equal the controls:

```bash
WW_IMAGE=<image built from perf/spec-sampling> STOP_PRODUCTION=1 PHASES=app,c1,25k,needle \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C X:WW_SPEC_SAMPLING=1 C
```

Any hash change in X is a defect (a greedy path touched), never noise; stop and go back to the code. Timing of X here
must be flat too (nothing runs for greedy sessions beyond one flag read per step).

**2b. Temperature 1 (the measurement):** the warm bracket has no T = 1 app phase yet, so drive the flips by hand on
the same warm server (`SERVER=external`, or keep the 2a server up):

```bash
KEY=...   # LiteLLM master key from ~/llm/lite-llm/.env; never paste it into the plan or a commit
flip() { curl -s -X POST localhost:8001/admin/flags -H "Authorization: Bearer $KEY" \
           -H 'content-type: application/json' -d "{\"set\": $1}"; echo; }
metrics() { curl -s localhost:8001/metrics -H "Authorization: Bearer $KEY" | jq -c '{spec_sampling, generated_tokens}'; }
run() {  # $1 = arm label
  for set in planning default; do
    metrics > "$OUT/$1-$set.before.json"
    python3 tools/app_build.py --tasks "$set" --temperature 1 --transcripts "$OUT/$1-$set" \
        --log-cmd 'docker logs -t white-whale --since {since}' > "$OUT/$1-$set.json"
    metrics > "$OUT/$1-$set.after.json"
  done
}
flip '{"WW_SPEC_SAMPLING":""}'  && run C1
flip '{"WW_SPEC_SAMPLING":"1"}' && run X
flip '{"WW_SPEC_SAMPLING":""}'  && run C2
```

Second session: the same order (C/X/C is symmetric). With X5: C X X5 C, then C X5 X C.

## 3. Metrics and kill criteria

Per arm and task set (from `app_build`'s report and the `/metrics` deltas):

- **decode tok/s** (the decision metric) and **accepted drafts per step** (app_build's per-segment drafted
  proposed/step; thinking and answer segments separately);
- **acceptance ratio** = `spec_sampling.accepted / spec_sampling.proposed` (X) against the control's learned
  accepted/proposed (the per-request `speculative source=learned` lines); `residual_resamples / steps` (should be
  ≈ 1 − accepted ratio at the first position) and `fallback_resamples` (must be **0**: anything else means the exact
  path is being skipped);
- step time with `WW_STEP_TIMING=1` once (draft_ms should rise by ≈ L × 0.05 ms, finish_ms flat or lower).

**Quality at T = 1:** `quality.sh` runs greedy (no temperature knob), so it serves only as a T = 0 regression check
here. For T = 1: compare the two arms' app transcripts for sanity (no truncation, no repetition loops, tool calls
parse, tasks complete) and, if a T = 1 GSM8K/HumanEval run is wanted, run the sandboxed probe with temperature 1 on
both arms (needs a temperature option in `quality_probe_sandboxed.py`; equal scores within ±2 points expected, since
the committed tokens are p-distributed in both arms).

**Promote** (`WW_SPEC_SAMPLING=1` into the production profile) only if, in both sessions:

- 2a identity holds (all hashes) and X is flat at T = 0;
- planning set at T = 1: tok/s ≥ +10 % against both neighbouring controls (goal +20–25 %);
- default set at T = 1: not worse than both controls (code-heavy answers are the risk: §2 of the note);
- `fallback_resamples` = 0 and the T = 1 sanity checks pass.

**Kill** if the planning set gains < +5 % in both sessions with X and X5, or if the default set regresses beyond the
controls' spread with both draft temperatures. Record the measured acceptance ratio either way: if Σ min(p, q) turns
out below the greedy rate, the drafter is mis-calibrated at T = 1 and the next step is a draft temperature sweep
(0.3/0.5/0.7), not a promotion.

## 4. Estimated time

Boot + prime ~6 min; 2a ≈ 3 arms × ~3.5 min ≈ 11 min; 2b per arm planning ~4 min + default ~3 min ≈ 7 min, 3 arms ≈
21 min per session; two sessions ≈ 55 min (≈ 75 min with X5).
