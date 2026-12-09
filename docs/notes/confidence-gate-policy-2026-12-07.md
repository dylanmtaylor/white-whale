<!-- status: promoted
conclusion: Confidence-gate policies as engine flags (`WW_CONFIDENCE_POLICY`); the r76 policy is live.
link: ../../benchmarks/reports/r76-gate-policy-contexts-20261207.md
-->
# Confidence-gate policies as engine flags (2026-12-07, `experiment/confidence-gate-policy`)

Stage 1 of the [speculation acceptance study](speculation-acceptance-study-2026-12-07.md) (section 4), after the r74
trace boot and replay ([report](../../benchmarks/reports/r74-trace-scorer-alloc-20261207.md), Job 1). The replay ranked
gate policies on a threshold-0 trace. This branch lets the engine run any of them, so stage 2 can A/B the top three.
CPU-only work: the flags are default-off and nothing here has been measured on the GPUs.

## 1. Flags

| Flag | Default | Meaning |
|---|---|---|
| `WW_CONFIDENCE_POLICY` | unset | A policy in `confidence_replay.py` notation. `SOLO/MULTI` gives both sides; one side alone serves both. |
| `WW_CONFIDENCE_POLICY_SOLO` | unset | One side (no `/`), used on solo steps. It overrides the solo side of `WW_CONFIDENCE_POLICY`. |

With both unset (the default), the gate is today's code path. `Gate::side` is `None`, `Gate::select` returns the old
`select(logits, threshold)` result, and the CUDA calls and read-backs are unchanged. The only addition is one
`OnceLock` lookup per `Gate::configured`.

**Grammar** (identical to `parse_side` / `Policy.parse` in `confidence_replay.py`):

- A side is `none` (or empty), or components joined by `+`.
- Each component returns the index of the first position it rejects, i.e. the length it keeps. Combined components
  keep the minimum, so every component must pass.

| Component | Cut at |
|---|---|
| `fixed:T` | the first j with `s_j < T` |
| `depth:T1,T2,...` | the first j with `s_j < T[min(j, n-1)]` (the last threshold repeats) |
| `ramp:T0,D` | the first j with `s_j < T0 + D*j` |
| `survival:C` | the first j where the running product `s_0*...*s_j < C` (the product starts at 1.0) |
| `cap:L` | `min(L, K)` |

- **Solo or multi.** The solo side applies when exactly one session verifies in the step
  (`concurrent_sessions <= 1` in `Gate::configured`, which is the trace's `sessions` field and the replay's
  `is_solo`). Two or more verifying sessions use the multi side. This is the same session count the legacy batch
  delta uses. The solo side does not depend on `WW_SPEC_K_SOLO`, but in production a solo step is also a K=9 step.
- **Stricter than Python.** The engine refuses `nan`/`inf` numbers and a negative `cap`, which Python would accept.
  An invalid value fails the boot: `Model::open` calls `policy::configured()` and prints the boot line.

## 2. The batch-delta decision

**A configured policy side replaces the threshold + batch-delta rule entirely on the steps it covers.**

| Set | Solo steps | Multi-session steps | Trace / boot name |
|---|---|---|---|
| neither | `WW_CONFIDENCE_THRESHOLD` (legacy) | threshold + `WW_CONFIDENCE_BATCH_DELTA` (legacy) | no `policy=` field, no boot line |
| `WW_CONFIDENCE_POLICY=A/B` | A | B | `A/B` |
| `WW_CONFIDENCE_POLICY=A` | A | A | `A/A` |
| `WW_CONFIDENCE_POLICY_SOLO=S` only | S | **legacy** threshold + delta | `S/fixed:<threshold+delta>` (or `S/none` at threshold 0) |
| both | `_SOLO` | `WW_CONFIDENCE_POLICY`'s multi side | `S/B` |

- The batch delta is never added to a policy: `fixed:0.5` means 0.5 on every step it covers. To keep
  production's multi rule explicitly, write `fixed:0.5` on the multi side (`0.4 + 0.1`).
- When only `_SOLO` is set, multi-session steps run the old f32 code unchanged. The trace names that side
  `fixed:{t:?}`, where `t` is the f32 threshold the legacy rule uses. The replay of that name is exact (section 3).
- A policy cannot be combined with the budget allocators (`WW_ADAPTIVE_DRAFT_BUDGET=1`,
  `WW_BATCH_DRAFT_BUDGET_PER_REQUEST`). Those set the per-request threshold to 0 and truncate across requests
  afterwards, and a third rule on top has no defined meaning. The boot refuses the combination.
- `none/none` with tracing off skips the gate altogether: no confidence head runs, as with threshold 0.

## 3. Equivalence with the replay tool

- **Code.** `Rule::stop`, `Side::keep` and `Policy::parse` in `src/confidence_policy.rs` mirror `Fixed/Depth/Ramp/
  Survival/Cap.stop`, `Policy.keep` and `Policy.parse` in the replay tool. The f64 operations run in the same order
  (`t0 + d * j`, `p *= s`, strict `<`), so for equal inputs the results are bitwise equal.
- **Inputs.** The engine evaluates the policy on `as_traced(s)`: the f32 sigmoid score, formatted with `{:?}` (the
  text the trace prints) and parsed as an f64. That is the value Python's `float()` gets from the trace line. Without
  this step, f32-to-f64 widening would differ from the replay at the last bit (0.4f32 = 0.4000000059604645), and
  survival products or ties could disagree.
- **Cost.** The conversion runs on at most 16 positions per learned round. It is host-only, with no device work.
- **Legacy names replay exactly.** Shortest round-trip decimals are strictly monotone in the f32 value, so
  `s < t` in f32 ⟺ `as_traced(s) < f64(text of t)`. Two tests check this:
  `fixed_policy_on_traced_scores_equals_the_f32_threshold` (20,000 random curves, ties at the threshold's logit, and
  exact f32 neighbours of 0.3, 0.4, 0.5, 0.55). The same argument makes the replay's `fixed:0.4/fixed:0.5` reference
  equal to production's f32 0.4 / 0.5 gate.
- **Shared fixture.** `tests/confidence_policy_cases.json` holds 480 cases written by
  `tests/gen_confidence_policy_cases.py` (seed 20261207) with `confidence_replay.Policy`:
  - the three arms, production, `none`, all 82 sweep candidates, and random combinations of every component;
  - solo and multi sides;
  - 240 cases of engine-like f32 scores (shortest f32 decimals of sigmoids, including 0 and 1);
  - 240 cases of decimal scores that land exactly on grid thresholds;
  - 12 empty curves and 49 with K = 1;
  - kept lengths from 0 to 16.
- **Fixture tests.**
  - Rust `matches_the_python_replay_fixture` asserts the same kept length for every case. For the f32 cases it also
    checks that the engine path (`as_traced` of the parsed f32) gives the same values and kept length.
  - Python `tests/test_confidence_policy_cases.py` asserts the fixture still matches the replay tool, so a change on
    either side fails a test.
- **Self-check on a trace.** With `WW_CONFIDENCE_TRACE=1` and a policy set, every line ends `policy=SOLO/MULTI`.
  `confidence_replay.py` reads the field and prints `policy check: N learned rounds, M where kept != ...` (JSON:
  `policy_check`). M must be 0. Older parsers ignore the extra field; it comes after `committed`.

## 4. Exactness and host cost

- **Outputs.** The gate only truncates a proposal the Markov chain has already drafted at the step's width
  (`proposed.truncate(keep)` in `Gate::evaluate` / `finish_host`). Verification walks the proposal front to back and
  commits the target's argmax, so any prefix of the proposal gives the same greedy tokens. Other sessions' row counts
  change expert traffic and step time, but not any argmax (the outputs are batch-invariant on this engine: identical
  hashes across K7/K9/gate arms). Greedy `rows[*].sha256` must therefore be identical in every arm.
- **No new host sync.**
  - Per request, `Gate::evaluate` already does one `to_host` of all `width` confidence logits, and
    `WW_DRAFT_BATCH_SELECT` reads every request's logits in its single copy.
  - A policy reads the same vector: `Gate::select` gets the whole curve, and the trace's `scores` are every drafted
    position.
  - No policy needs a position that is not read back, so there is no new transfer and no new kernel.
- **Gate existence.** The only device-side difference a policy can make is this. With threshold 0 and no trace, the
  gate did not exist, so a policy that is not `none` now runs the confidence head and its read-back. That is the cost
  production already pays at 0.4 / 0.5.

## 5. Tests (all CPU)

| Test | File | Checks |
|---|---|---|
| `parser_accepts_the_replay_grammar` | `src/confidence_policy.rs` | every component; whitespace; `none`/empty; `a/`; `/b`; 14 malformed specs rejected |
| `names_round_trip_through_the_parser` | same | trace names reparse to the same policy |
| `evaluator_edge_cases` | same | empty scores; all above / all below; K = 1; strict `<` at equality; survival with 0 and 1 scores and C = 0 / 1; combined; sides |
| `env_values_define_sides_and_name` | same | the section 2 table, including the legacy-multi name and `/` refused in `_SOLO` |
| `traced_scores_are_the_printed_decimal` | same | `as_traced` |
| `matches_the_python_replay_fixture` | same | 480 shared cases (section 3) |
| `default_gate_keeps_the_old_rule` | `src/confidence.rs` | 20,000 random curves: with no policy, `Gate::select` / `finish_host` keep what the pre-policy rule kept, and the curve is unchanged |
| `fixed_policy_on_traced_scores_equals_the_f32_threshold` | same | legacy f32 threshold = `fixed:{t:?}` on traced scores |
| `a_policy_side_replaces_the_threshold` | same | `survival:0.25` overrides a 0.9 threshold; the trace still keeps the whole curve |
| `policy_name_follows_committed` | `src/round_trace.rs` | the `policy=` field; the existing test pins the line without it |
| `test_confidence_policy_cases.py` | `tests/` | fixture = replay tool; f32 texts are shortest; edge coverage; `policy=` parsed and `policy_mismatches` |

## 6. A/B plan (stage 2; GPU, for whoever owns GPUs 1 and 2)

- **Image.** Build one image from this branch (default-off: the controls and the X arms share it):
  ```bash
  cd /tmp/ds4-gate-policy
  cargo build --release --locked --features recipe-prefill,flashinfer-prefill
  docker build --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" \
      -t ds4-flash-rs:tp2-r74-gatepolicy-$(git rev-parse --short HEAD) .
  ```
  The Dockerfile copies `target/release/ds4-flash-rs`: build without `CARGO_TARGET_DIR`, or copy the binary there.
  `WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff`.
- **Arms.** `abx` kind (prime, C6 404k ×2 rounds, C1 404k ×2 rounds, 25k C6 ×2 waves). Every arm runs production.env
  (r74) plus `WW_STEP_TIMING=1 WW_MOE_STATS=0`, with core dumps, the watchdog, a fresh prefix tier and an env check.
  The cap is 2 samples, in the order C, X1, X2, X3, C:

  | Arm | Env on top of production | Boot line must read |
  |---|---|---|
  | C1 | none | no `confidence policy:` line |
  | X1 | `WW_CONFIDENCE_POLICY=survival:0.25/fixed:0.5` | `confidence policy: survival:0.25/fixed:0.5` |
  | X2 | `WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2` | `... fixed:0.4+survival:0.2/fixed:0.5+survival:0.2` |
  | X3 | `WW_CONFIDENCE_POLICY=fixed:0.55` | `... fixed:0.55/fixed:0.55` |
  | C2 | none | none |

  Using the r74 driver (copy `arm.sh`/`session.sh`/`check.py`/`watchdog.sh`/`core-compose.yml` from
  `benchmarks/results/agents/r74-20261207/` into a new run directory and point `WW_BENCH_OUT` at it):
  ```bash
  A="WT=/tmp/ds4-gate-policy WW_IMAGE=ds4-flash-rs:tp2-r74-gatepolicy-<sha> WW_STEP_TIMING=1"
  env -u SHELLOPTS bash arm.sh GC1 abx $A
  env -u SHELLOPTS bash arm.sh GX1 abx $A WW_CONFIDENCE_POLICY=survival:0.25/fixed:0.5
  env -u SHELLOPTS bash arm.sh GX2 abx $A WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2
  env -u SHELLOPTS bash arm.sh GX3 abx $A WW_CONFIDENCE_POLICY=fixed:0.55
  env -u SHELLOPTS bash arm.sh GC2 abx $A
  ```
  - `session.sh` splits arguments at `,`. None of these three policies contains a comma; `depth:`/`ramp:` arms
    would need quoting changes.
  - `X1` could also be written `WW_CONFIDENCE_POLICY_SOLO=survival:0.25` (multi stays legacy 0.4 + 0.1, traced
    `fixed:0.5`). The single-variable form is used so that the env check shows the whole policy.
- **Replay predictions to compare against.** Calibrated as in r74: costs `c1=22.48:1.24 c6=61.27:1.51
  25k=61.97:1.33`, trace `r74-20261207/T.server.log.gz`. Step-ms deltas are rows × row cost, so they carry over to the
  r74 base (C1 22.23 ms). Reproduce with:

  ```bash
  python3 benchmarks/harness/analysis/confidence_replay.py \
      benchmarks/results/agents/r74-20261207/T.server.log.gz --phases benchmarks/results/agents/r74-20261207/T.meta \
      --cost c1=22.48:1.24 --cost c6=61.27:1.51 --cost 25k=61.97:1.33 \
      --policy fixed:0.4/fixed:0.5 --policy survival:0.25/fixed:0.5 \
      --policy fixed:0.4+survival:0.2/fixed:0.5+survival:0.2 --policy fixed:0.55/fixed:0.55
  ```

  | Arm | C1 tokens / step | C1 rows / step | C1 step ms vs C | C1 tok/s | C6 | 25k | C1 rounds cut below accepted |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | C (production `fixed:0.4/fixed:0.5`) | 6.34 | 8.41 | 0 | — | — | — | 21 / 357 |
  | X1 | 6.08 | 7.22 | −1.48 | +2.65 % | +0.27 % | +0.01 % | 72 |
  | X2 | 6.14 | 7.44 | −1.21 | +2.32 % | +1.40 % | +1.16 % | 54 |
  | X3 | 6.00 | 7.09 | −1.64 | +1.99 % | +1.80 % | +2.01 % | 78 |

- **Gates** (per arm, against the bracket mean of C1/C2):

  | Gate | Pass |
  |---|---|
  | Hashes | identical `rows[*].sha256`: prime 6/6, C6 18/18, C1 3/3, 25k 2/2 (`check.py`) |
  | C1 tokens/step and step ms | match the replay prediction within noise: the tokens/step delta and the step-ms delta from the table above, ±0.1 tokens and ±0.3 ms. The table's tokens/step are approximations wherever rounds are cut below the accepted length. A shortfall in tokens/step with matching rows means the replay's "conservative" assumption was wrong, which is itself a finding. |
  | C1 tok/s | above both controls |
  | C6 404k and 25k | ≥ −0.5 % against the controls. For C6 use `draft_ms + forward_ms` per step as the steadier metric; the wave tok/s band is ±8 %. |
  | Fills | C1 expert fills per committed token ≤ 1.05× the bracket mean (fewer tokens per step shifts reads per token) |
  | Faults | no Xid change, core, fatal line or `recovery=exhausted`; arena v2 counters clean |

- **Optional.** A short trace boot of the winner with `WW_CONFIDENCE_TRACE=1`. The replay's `policy check` must
  report 0 mismatches. This is not a timing run.
- **Promotion** (not on this branch). Set the winning `WW_CONFIDENCE_POLICY` in `production.env`,
  `deploy/profiles/tp2-prefill.yml` and the model-cli template, and update `docs/engine.md`. No image change is
  needed beyond the merge.

## 7. REVIEW-CHECKLIST

- [ ] Default path. Both flags unset gives `side: None`, `Gate::select` = old `select`, the same `then_some`
      condition (`gated` = `threshold > 0.`), no trace field, no boot line. `default_gate_keeps_the_old_rule` and the
      unchanged `line_keeps_the_legacy_prefix_and_appends_attribution` cover it.
- [ ] Grammar parity with `parse_side` / `Policy.parse`, including `a/` (multi = solo) and whitespace handling.
- [ ] f64 order of operations in `Rule::stop` matches Python (`t0 + d * j`, `p *= s; p < c`, strict `<`).
- [ ] `as_traced` is applied in the engine path (`policy_keep`) and nowhere else. The trace `scores` stay f32 `{:?}`.
- [ ] Solo means `concurrent_sessions <= 1`, the same count as the trace's `sessions` and the legacy delta.
- [ ] The policy replaces threshold + delta (section 2); legacy multi is used only when `_SOLO` is set alone.
- [ ] A policy combined with the budget allocators is refused at boot.
- [ ] No new `to_host`, kernel or allocation on the policy path. The curve is the existing read-back.
- [ ] `WW_CONFIDENCE_TRACE` line: `policy=` comes after `committed`, only when a policy is set; the replay reads it
      and checks it.
- [ ] `gen_override.py` EXTRA has both keys (sorted), and `override.yml` was regenerated, not hand-edited.
- [ ] Fixture regenerates byte-identically: `python3 tests/gen_confidence_policy_cases.py && git diff --exit-code tests/`.

## 8. Doubts

- **The replay is approximate where policies cut below the accepted length**: 54–78 of 357 C1 rounds for the three
  arms. The C1 tokens-per-step prediction is therefore the least certain number in the gate. The replay assumes the
  cut tokens are re-drafted with the same success in the next round.
- **Row cost.** The predicted gains depend on the r74 boot-calibrated row cost (C1 1.24 ms). At the study's 1.0 ms the
  best C1 gain is +1.47 %.
- **Winner's curse.** C1 is 119 distinct rounds (×3 repetitions), and the top of a 60-policy grid was selected on it.
- **X3 changes the multi side** (0.55 instead of 0.5), so it is the arm most likely to move C6/25k step time and expert
  fills, in either direction.
