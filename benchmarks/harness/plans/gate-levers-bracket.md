# Gate levers: forced minimum chain and drafter skip (plan, 2026-12-09)

Two small, default-off, runtime-switchable speculation levers for the thinking-heavy coding regime, where the
confidence gate empties most solo steps (about one accepted draft per step on planning text). Code:
`src/gate_levers.rs` (branch `perf/gate-levers`). Nothing here has run on a GPU yet.

## 1. The levers

| | Flag | Effect on a step |
|---|---|---|
| **A** forced minimum chain | `WW_GATE_MIN_CHAIN=1` or `2` | A solo step (one verifying session) whose gate kept 0 drafts verifies the drafter's first N chain tokens instead of committing only the target token. Stage 0b of the [tree note](../../../docs/notes/tree-speculation-lowconf-2026-12-09.md) §3: chain k=1 is +10/+5 % per gated step at p = 0.15 and +19/+14 % at p = 0.25 (row cost 0.75/1.5 ms, 15 ms step). |
| **B** drafter skip | `WW_DRAFT_SKIP=1`, `WW_DRAFT_SKIP_AFTER=k` (4), `WW_DRAFT_SKIP_PROBE_EVERY=m` (8) | After k consecutive solo learned rounds that accepted nothing, the session's solo steps run without the learned drafter (target-only, saving the ~1.9 ms kernels + 0.6 ms host of [acceptance study](../../../docs/notes/speculation-acceptance-study-2026-12-07.md) §1.4, ~17 % of a 15 ms step). Every m-th such step probes with the drafter; a probe or any learned round that accepts a draft, or a lookup round that accepts one, ends the skip. Expected +2 to +5 % on thinking phases. |

Both flags are in the runtime set (`FLAGS` in `src/runtime_flags.rs`, now 30). `WW_CONFIDENCE_POLICY` is boot-only
(parsed once into a `OnceLock`), so lever A is its own switchable flag rather than a `min:N` policy component; it
applies on top of whatever policy side serves the step.

Hook points:

- A: `Gate::select` -> `Gate::lever_keep` (`src/confidence.rs`) calls `gate_levers::gated_action(keep, width, solo,
  tree_fires, N)`, the single decision for a gated-empty solo round. `Keep` / `MinChain(n)` / `Tree`: the tree lever
  (perf/tree-lowconf) plugs its predicate into `gate_levers::tree_fires()` and wins, so the two never fire on one
  round (`gated_action_is_exclusive_between_tree_and_min_chain`). The gate marks the forced round; `finish_decode`
  takes the mark for the counters and the trace.
- B: `Model::step_batch` (`src/model.rs`), after the lookup proposal: `SkipState::decide` only on steps that would run
  the learned drafter; a skip turns the round into a target-only round. `finish_decode` feeds every verified round to
  `SkipState::observe`. The drafter's `observe()` runs for every source, so a skipped step keeps the drafter's
  attention ring exactly as without the lever (as lookup rounds do).

Identity: greedy verification commits the target's argmax whatever is proposed, so committed tokens (and hashes) are
unchanged by either lever. Checked on the CPU by a fake engine over 1,000 random steps per configuration
(`levers_keep_committed_tokens_identical_over_random_steps`). With sampling (temperature > 0) each verified row draws
its own target sample, so outputs differ in realisation (same distribution), as with any draft-width change.

Counters: `/metrics` `gate_min_chain {steps, verified, accepted}` and `draft_skip {steps_skipped, probe_steps,
recoveries}` (present while a lever is on or has counted); the per-request `speculative source=learned` line gains
`min_chain_*` / `draft_skip_*` fields only when a lever acted. `WW_CONFIDENCE_TRACE=1` lines gain `min_chain=N`
(kept is then N; `confidence_replay.py`'s policy check accounts for it), `draft_skip=skip|probe`, and, with
`WW_SPEC_PROBE=1`, `probe_rank=R` on gated rounds. The warm bracket keeps the `gate_min_chain.*` / `draft_skip.*`
deltas in each phase's `counters`.

## 2. CPU replay first

`benchmarks/harness/analysis/gate_lever_replay.py LOG --phases META` replays both levers on a trace boot:

- Lever A is **exact** on a threshold-0 trace (`confidence_trace_boot.sh`: every learned round verifies its full
  width, so the accepted length of the first N drafts is known) and on rounds with `probe_rank` for N = 1 (a trace
  with `WW_CONFIDENCE_TRACE=1 WW_SPEC_PROBE=1` on this branch, production gate). N = 2 on probed rounds estimates the
  second draft with the measured first-position rate p. Rounds with neither are counted `unknown` (rejected, lower
  bound).
- Lever B needs only kept/accepted per round in session order (any attributed trace). Skipped rounds that would have
  accepted are reported as `lost`.
- Cost: `S_ref + row_ms * Δrows/step - draft_ms * skipped steps/step` (`--draft-ms`, default 2.5).

Kill before any GPU time if the replay predicts < +3 % on the app phase for both levers.

## 3. GPU bracket (warm, one boot)

```bash
PHASES=c1,25k,app WW_IMAGE=<perf/gate-levers image> STOP_PRODUCTION=1 \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
  C M:WW_GATE_MIN_CHAIN=1 S:WW_DRAFT_SKIP=1 B:WW_GATE_MIN_CHAIN=1,WW_DRAFT_SKIP=1 C
```

- Verdict phase: `app` (the long app-building fixture, C1, thinking-heavy). Guards: `c1` (404k code, C1) and `25k`
  (C6 edits; multi-session steps are untouched by both levers, so 25k must be flat by construction).
- Two samples (run the bracket twice, or two rounds per phase), A/B/A with the controls at both ends; quote the
  controls' spread as the noise band (±8 % per measurement at most).
- Optional fourth arm if M wins: `M2:WW_GATE_MIN_CHAIN=2`.
- Per arm, read `gate_min_chain.accepted / gate_min_chain.steps` (measured p) and `draft_skip.steps_skipped /
  batch_steps` from the phase counters, and compare with the replay.

## 4. Kill criteria

- Replay < +3 % on app for a lever: do not run it on the GPU.
- `c1` or `25k` worse than both neighbouring controls by more than the control spread: no-go.
- **Any hash change** (app against the prime-app pass, c1 rows against A1, 25k signatures): a defect, stop the session.
- App gain within the control spread on both samples: no-go (keep default off).

A win becomes the production default immediately (compose + profile + `production.env`), per the
leave-on-best-config rule.
