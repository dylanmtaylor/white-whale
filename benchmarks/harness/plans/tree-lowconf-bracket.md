# Low-confidence tree speculation: warm bracket (plan, 2026-12-09)

**Outcome (2026-12-09):** not run, and not recommended. Session B measured the inputs on the app fixture: gated share
0.53 % of decode time, p 0.333, q 0.233, modelled app gain +0.10 % parity-limited
([report](../../reports/app-baseline-20261209.md#p-q-and-gated-share-probe), tree note §3.2). Even a perfect tree cannot
reach the +8 % bar at f = 0.53 %. Run only the identity tests (§0) if the default-off code is to be kept.

**Outcome (session B2, planning set):** not run. In the live low-acceptance regime the modelled gain is +0.32 % (T = 0)
and +0.18 % (T = 1) parity-limited at 0.75 ms, against the +8 % bar. The gate empties only 2.1–2.2 % of decode time
([report](../../reports/app-planning-20261210.md#step-5-trace-boot-and-gate-lever-replay), tree note §3.3).


Stage 4 of the [tree plan](../../../docs/notes/tree-speculation-lowconf-2026-12-09.md) (§5), for the implementation on
branch `perf/tree-lowconf` (§8 of the note). Nothing here has run on a GPU. All four `WW_TREE_LOWCONF*` flags are
runtime-switchable, so every arm is a warm flip on one boot (harness README, "Warm bracket mode").

## 0. Before the bracket (GPU, ~15 min, same image)

The identity gate comes first; a failure stops here (no timing is worth anything without it).

```bash
# kernels (tree rows bit-identical to the per-path chain kernel, v1-v3, + masked-mean oracle; copy/remap helpers)
# and the drafter's candidates (checkpoint)
env -u SHELLOPTS bash tools/test_gpu.sh cuda_tree_
# end to end: ~2k and ~34k prompts, control and tree arms on one model: same tokens, same attention and drafter
# snapshots, every tree arm fires with a later branch winning (the production decode flags are listed in the
# header of tools/test_gpu.sh)
env -u SHELLOPTS bash tools/test_gpu.sh cuda_e2e_tree_lowconf -- --nocapture
```

## 1. Arms

| Arm | Flags (on top of `production.env`) | Rows per tree round | What it tests |
|---|---|---:|---|
| **C** | none (`WW_TREE_LOWCONF` unset = off) | 1 (gated step) | control |
| **T21** | `WW_TREE_LOWCONF=1` | 3 | the note's shape (2): candidate 1 + runner-up |
| **T22** | `WW_TREE_LOWCONF=1,WW_TREE_LOWCONF_DEPTH=2` | 5 | shape (2,1): each candidate plus its greedy child |
| **T31** | `WW_TREE_LOWCONF=1,WW_TREE_LOWCONF_WIDTH=3` | 4 | a third sibling (top-3 of the Markov row) |
| **C** | none | 1 | closing control |

`WW_TREE_LOWCONF_MAX_CONF` stays unset (fire on every gated solo round the path allows). A follow-up arm with a bound
(e.g. `0.2`) only if the `spec tree` block shows hits concentrated in low score buckets (run with `WW_SPEC_PROBE=1` in
`BOOT_ENV` once to get the histogram; the probe adds ~0.1–0.3 ms per gated step, so not in the timed session).

## 2. Sessions (two samples)

Two sessions, the arm order reversed in the second, so every tree arm has a control on each side twice
(A/B/A brackets; the two-samples rule, ±8 % noise band per single measurement):

```bash
WW_IMAGE=<image built from perf/tree-lowconf> STOP_PRODUCTION=1 PHASES=app,c1,25k,needle \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
  C T21:WW_TREE_LOWCONF=1 T22:WW_TREE_LOWCONF=1,WW_TREE_LOWCONF_DEPTH=2 T31:WW_TREE_LOWCONF=1,WW_TREE_LOWCONF_WIDTH=3 C
# second sample (reversed)
WW_IMAGE=<same image> STOP_PRODUCTION=1 PHASES=app,c1,25k,needle \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
  C T31:WW_TREE_LOWCONF=1,WW_TREE_LOWCONF_WIDTH=3 T22:WW_TREE_LOWCONF=1,WW_TREE_LOWCONF_DEPTH=2 T21:WW_TREE_LOWCONF=1 C
```

Phases: `app` (the decision metric, C1 app-building fixture with thinking), guards `c1` (404k coding, C1: trees can
fire there on gated steps), `25k` (C6 edits: multi-session, trees never fire, must be flat) and `needle` (100k, identity
only). `c6` is not needed (trees never fire on multi-session steps); add it once if any guard moves. Dry-run first:
`... warm_bracket.sh --dry-run ...` (or `--mock`: the mock engine accepts the four flags).

Estimated time (warm, `EST` in `warm_bracket.py`): boot + prime ~6 min, then per arm flip 20 s + app ~120 s + c1 12 s
+ 25k 45 s + needle 25 s ≈ 3.7 min; 5 arms ≈ 25 min per session, ~50 min for both.

## 3. Gates, measurements and the promotion rule

This is a **measurement bracket**: with the parity limit (note §3.1) the modelled app gain at p = 0.25, q = 0.5 is
+7–14 %, so the note's original +15 % bar is out of reach unless q ≥ 0.68 or p ≥ 0.52.

**Identity (hard gate, any arm):** app task hashes equal the session's prime-app pass and both controls; c1 rows equal
`A1`; 25k signatures equal the e0–e2 reference; needle hashes equal `NEEDLE_REF`. The tree commits the target's
argmax at the root and follows only a branch the target itself names, so any hash change is a defect (note §8.4 lists
where it could come from), never noise. A hash change stops the arm's evaluation and goes back to the GPU tests.

**Record per tree arm** (the `spec tree` block and the step timing; into the note §8 and the ledger):

- the fired share of gated solo rounds (compare with φ = 1 / (2 − h) and 0.5) and the skips by reason;
- the cost per tree round: tree step ms − gated step ms at equal context (step timing or the probe's gated step ms of
  the control), split into rows (n r) and fixed (F) by comparing T21 (2 rows) with T31 (3 rows);
- c1 / c2 / later / child hit rates (c1 ≈ the probe's p, c2 / (1 − c1) ≈ q);
- the **realised gain** (app tok/s vs the neighbouring controls) and the **modelled gains** of note §3.1 at the
  measured p, q, f, S, r, F: with the measured fired share and **parity-free (φ = 1)**. The parity-free number is the
  value of the even-position follow-up (note §8.6).

**Promote one shape to the production profile** only if all hold, in both sessions:

- **app tok/s ≥ +8 %** against both neighbouring controls;
- **c1 404k, 25k and needle flat**: within the session's control spread (needle: hashes), never "worse than both".
  c1 is the guard at risk: its gated rounds pay the 404k selection cost (§5);
- identity as above.

Between shapes, prefer the fewest rows that clear the bar (T21 before T31 before T22). Whatever the outcome, write the
even-position design (note §8.6) up as the follow-up with its value computed from the measured p, q, r, F: build it only
if the parity-free model clears +8 % (or +15 % for a shape that already passes), and keep the tree default-off with its
record otherwise.

## 4. What to read from the report

Per arm, the `spec tree <arm>` block (app phase, overall and per task): fired share of gated solo rounds (the rest:
`skipped parity` = even anchors, 27–50 % expected, note §3.1; `other` = score bound, short context, width), root-hit rates c1 / c2 /
later, child hits (T22), extra tokens and rows per tree round, drafting ms per round. Sanity checks:

- c1 rate × fired should match the probe's p and c2 its q (note §7) within sampling noise; if c2 ≈ 0 the runner-up
  path is broken (or q is tiny: then the tree cannot pay).
- extra tokens per tree round ≈ c1 + c2 (+ child) for T21; the tokens-per-step of the app phase should rise by about
  `extra_per_fired × fired / steps`.

## 5. Expected per-step overhead (estimate, not measured)

Per tree round, on top of the extra target rows (row cost r, ~0.75–1.5 ms at ~50k per the note, unknown):

| Item | T21 | T22 | T31 |
|---|---:|---:|---:|
| Candidates (drafter side) | `ds4_markov_tree` 2 launches + 12-byte read-back ≈ 0.03–0.05 ms | 4 launches ≈ 0.05 ms | `markov_row` + 517 KB read-back + host top-k ≈ 0.1–0.3 ms |
| Index selection: one select per branch instead of one per step (8 index layers; unbatched `device_select`) | +8 passes ≈ 0.4–0.6 ms at ~50k | ≈ 0.5–0.7 ms | ≈ 0.8–1.2 ms |
| Anchor group off the batched radix select (unbatched sampled path) | ≈ 0.1–0.2 ms | ≈ 0.1–0.2 ms | ≈ 0.1–0.2 ms |
| 1-row branch selections lose score mode 5's shared key tiles (widths ≥ 16,384, i.e. ≥ 32k positions) | ≈ 0.6 ms per extra branch at 404k | (2-row groups keep mode 5) | ≈ 1.2 ms at 404k |
| Key swap / restore / pick remap (5 ratio-1 layers; + 3 ratio-2 layers at depth 2) | ~20 small launches ≈ 0.05–0.1 ms | ~32 ≈ 0.1 ms | ~25 ≈ 0.1 ms |
| Commit move when a later branch wins (window slots, compressed rows, pending pair row, drafter features) | ≈ 0.05 ms × P(c2) | ≈ 0.08 ms × P(c2) | ≈ 0.05 ms × P(c2 + c3) |
| Rotary tables, Engram per-path n-grams, walk | < 0.03 ms | < 0.03 ms | < 0.03 ms |
| **Fixed total F (≈), ~50k / 404k** | **0.5–0.8 / 1.2–1.5 ms** | **0.7–1.0 / ~1.5 ms** | **1.0–1.7 / ~2.5 ms** |

At a ~15 ms gated step each 0.5 ms is ≈ −3 % of the affected step (note §3). Only odd anchors fire, so the affected
share is φ = 1/(2 − h) of the gated rounds on runs of gated steps, 0.5 at random parity (note §3.1). **The c1 404k
guard is at risk**: its gated rounds become trees too, at the 404k fixed cost (~1.2–1.5 ms on a ~23 ms step) for the
same hit rates, so a flat c1 is not a given; if c1 drops while app gains, the next experiment is a context cap on the
trigger (not a flag today), not a wider tree.
