# Gate levers: forced minimum chain and drafter skip (plan, 2026-12-09)

**Outcome (2026-12-09, session B, [report](../../reports/app-baseline-20261209.md#step-3-trace-boot-and-gate-lever-replay)):**
the replay (§2) ran on a valid trace boot of the app fixture (3 tasks, hashes = the probe passes), with
`--step-ms 17.85` (measured app C1 step) and the production policy. M (min chain 1) +0.02 %, M2 +0.01 %, S (draft skip)
−0.38 % (631 acceptances lost in skipped rounds), B −0.34 %. Row cost 0.75 / 1.5 ms moves these by < 0.4 point. **All
arms are below the +3 % kill rule, so the GPU bracket (§3) was not run.** The cause: the gate empties only 89 of 11,142
solo rounds (0.8 %) on this fixture. Both levers stay default-off.

**Outcome (session B2, planning set, [report](../../reports/app-planning-20261210.md#step-5-trace-boot-and-gate-lever-replay)):**
the replay ran on a valid trace boot of `--tasks planning`, the live low-acceptance regime, with `--step-ms 16.64`.
It gives M +0.08 %, M2 +0.03 %, S −0.44 % (1,150 acceptances lost) and B −0.32 %, with 669 gated rounds out of 24,891
solo rounds (2.7 %). All arms are killed and the bracket was not run.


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
  (perf/tree-lowconf) passes its predicate (`Gate::tree_fires`: eligible at this anchor position and path, session
  ready, first score within `WW_TREE_LOWCONF_MAX_CONF`, decided before the gate by `spec_tree::plan`) and wins, so
  the two never fire on one round, and a round the tree cannot take (even position) keeps the min chain
  (`gated_action_is_exclusive_between_tree_and_min_chain`, `min_chain_yields_only_to_a_tree_that_fires`). The gate marks the forced round; `finish_decode`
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

## 2. CPU replay first (before any GPU time)

Input: the cold trace boot of the app baseline session B (`benchmarks/harness/plans/app-baseline-session.md`, step
6, on branch `perf/app-fixture-long`): production image with `WW_CONFIDENCE_POLICY=none/none`
`WW_CONFIDENCE_THRESHOLD=0` `WW_CONFIDENCE_TRACE=1` `WW_SPEC_PROBE=1`, one pass of the long app fixture, server log
saved as `trace.server.log`. Every learned round there drafts and verifies its full width, so lever A is exact on it.
The replay runs **before** the bracket; the bracket runs only the arms that survive it.

```bash
python3 benchmarks/harness/analysis/gate_lever_replay.py $O/trace.server.log \
  --step-ms <measured app C1 step, ~15 ms at ~50k> --config 1:0 --config 2:0 --config 0:1 --config 1:1
```

- Lever A: exact on that trace (the accepted length of the first N drafts is known). On a trace taken with the
  production gate, rounds with `probe_rank` (`WW_CONFIDENCE_TRACE=1 WW_SPEC_PROBE=1` on this branch) are exact for
  N = 1; N = 2 there assumes the second draft is accepted independently at the measured p, most likely an
  under-estimate (chain acceptances correlate). Rounds with neither are counted `unknown` (rejected, lower bound).
- Lever B needs only kept/accepted per round in session order. Skipped rounds that would have accepted are reported
  as `lost`.
- Cost: `S_ref + row_ms * Δrows/step - draft_ms * skipped steps/step`. `--step-ms` is required: pass the measured
  app C1 step (session B step 2 step timing), not the 404k value (23 ms).

**Replay kill rule: drop any single arm (M = 1:0, S = 0:1, B = 1:1) whose predicted app gain is < +3 %.** If all three
are dropped, the bracket does not run.

## 3. GPU bracket (warm, one boot): the surviving arms

```bash
PHASES=c1,25k,needle,app WW_IMAGE=<perf/gate-levers image> STOP_PRODUCTION=1 \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
  C M:WW_GATE_MIN_CHAIN=1 S:WW_DRAFT_SKIP=1 B:WW_GATE_MIN_CHAIN=1,WW_DRAFT_SKIP=1 C
```

(Leave out the arms §2 dropped.) The four flags are also in `gen_override.py` `EXTRA`, so a cold boot can set them
through the harness.

- Verdict phase: `app` (the long app-building fixture, C1, thinking-heavy). Guards: `c1` (404k code, C1), `25k`
  (C6 edits; multi-session steps are untouched by both levers, so 25k must be flat by construction) and `needle`
  (long-context retrieval hashes).
- Two samples (run the bracket twice, or two rounds per phase), A/B/A with the controls at both ends; quote the
  controls' spread as the noise band (±8 % per measurement at most).
- Optional fourth arm if M wins: `M2:WW_GATE_MIN_CHAIN=2`.
- Per arm, read `gate_min_chain.accepted / gate_min_chain.steps` (measured p) and `draft_skip.steps_skipped /
  batch_steps` from the phase counters, and compare with the replay. Compare arms on tokens per step and tok/s from
  `/metrics` (see §5 c), never on the `speculative` line's accept rate.

**GPU identity gate (every arm, M explicitly):** `rows[*].sha256` equal on prime, C6 (if run), C1 404k, 25k, needle,
and app against the prime-app pass. Why M needs it even though greedy verification commits the target's argmax:
lever A moves most thinking positions from the 1-row decode path to the multi-row verify path
(`rt.verification = items.len() > 1 || items[0].rows > 1` in `decode_group` selects the prefill/dense-tile modes), so
the target's logits for those positions come from different kernels. Today's gate already varies 1–10 verify rows
per step with identical hashes, M stays at <= 3 rows (below `WW_FAST_ATTN_V3_MIN_ROWS=16`), and cuBLAS paths start
only above 128 rows, so no new kernel family is involved; the gate confirms it.

## 4. Kill criteria

- Replay (§2) < +3 % on app for an arm (M, S or B): that arm does not run on the GPU.
- `c1`, `25k` or `needle` worse than both neighbouring controls by more than the control spread: no-go for that arm.
- **Any hash change** (the identity gate above): a defect, stop the session.
- App gain within the control spread on both samples: no-go (keep default off).

A win becomes the production default immediately (compose + profile + `production.env`), per the
leave-on-best-config rule.

## 5. Behaviour notes

- (a) `empty_run` counts consecutive **solo learned rounds with 0 accepted**, whether the gate emptied them or every
  verified draft was rejected (with lever A on, a rejected forced draft counts). It is **not** reset by lookup misses,
  target-only rounds or multi-session rounds (those neither count nor reset); any learned or lookup round that accepts
  a draft resets it (and ends a skip).
- (b) During a skip the adaptive prompt lookup still sees the drafter as ready (`ready = true`), so short matches
  (< 16 tokens) stay suppressed exactly as without the lever: lookup proposals are identical on and off. Letting the
  lookup take those short matches while the drafter is skipped is possible gain left on the table; follow-up flag
  proposal (not implemented): `WW_DRAFT_SKIP_LOOKUP_SHORT=1`, passing `ready = false` to the lookup on skipped steps.
- (c) Under skip, skipped steps become `target` rounds, so the per-request `speculative source=learned` line's
  accepted/proposed per round rises (the empty rounds leave the learned count). Cross-arm comparisons must use
  tokens/step and tok/s from `/metrics` (`batch_steps`, phase tokens), not that line.
- (d) Lever B changes only the timing of drafter expert reads, i.e. the LFU expert-cache residency pattern (fewer
  drafter MoE passes); with CPU experts off in production there is no CPU-pool effect. Outputs are unaffected.
