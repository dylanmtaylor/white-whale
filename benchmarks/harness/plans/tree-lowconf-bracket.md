# Low-confidence tree speculation: warm bracket (plan, 2026-12-09)

Stage 4 of the [tree plan](../../../docs/notes/tree-speculation-lowconf-2026-12-09.md) (§5), for the implementation on
branch `perf/tree-lowconf` (§8 of the note). Nothing here has run on a GPU. All four `WW_TREE_LOWCONF*` flags are
runtime-switchable, so every arm is a warm flip on one boot (harness README, "Warm bracket mode").

## 0. Before the bracket (GPU, ~15 min, same image)

The identity gate comes first; a failure stops here (no timing is worth anything without it).

```bash
# kernels: tree rows bit-identical to the per-path chain kernel (v1-v3) + masked-mean oracle; copy/remap helpers
env -u SHELLOPTS bash tools/test_gpu.sh cuda_tree_
# drafter candidates (checkpoint)
env -u SHELLOPTS bash tools/test_gpu.sh cuda_tree_lowconf_candidates
# end to end: control / 2x1 / 2x2 / 3x1 / control on one model, same tokens, every tree arm fires
# (the production decode flags are listed in the header of tools/test_gpu.sh)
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

## 3. Gates and the go rule

**Identity (hard gate, any arm):** app task hashes equal the session's prime-app pass and both controls; c1 rows equal
`A1`; 25k signatures equal the e0–e2 reference; needle hashes equal `NEEDLE_REF`. The tree commits the target's
argmax at the root and follows only a branch the target itself names, so any hash change is a defect (§8.4 of the note
lists where it could come from), never noise. A hash change stops the arm's evaluation and goes back to the GPU tests.

**Go (promote one shape to the production profile):** the note's bar (§5):

- **app tok/s ≥ +15 %** against both neighbouring controls, in both sessions;
- **c1 404k and 25k flat**: within the control spread of the session (and never "worse than both");
- identity as above.

Anything less stays default-off with its record (ledger, note §8 measured numbers). Between shapes, prefer the
fewest rows that clear the bar (T21 before T31 before T22 at equal gain).

## 4. What to read from the report

Per arm, the `spec tree <arm>` block (app phase, overall and per task): fired share of gated solo rounds (the rest:
`skipped parity` ≈ half, even positions, see §5; `other` = score bound, short context, width), root-hit rates c1 / c2 /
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
| Index selection: one select per branch instead of one per step (8 index layers; unbatched `device_select`) | +8 select passes ≈ 0.4–0.6 ms GPU | +8 ≈ 0.5–0.7 ms | +16 ≈ 0.8–1.2 ms |
| Key swap / restore / pick remap (5 ratio-1 layers; + 3 ratio-2 layers at depth 2) | ~20 small launches ≈ 0.05–0.1 ms | ~32 ≈ 0.1 ms | ~25 ≈ 0.1 ms |
| Commit move when a later branch wins (window slots, compressed rows, pending pair row, drafter features) | ≈ 0.05 ms × P(c2) | ≈ 0.08 ms × P(c2) | ≈ 0.05 ms × P(c2 + c3) |
| Rotary tables, Engram per-path n-grams, walk | < 0.03 ms | < 0.03 ms | < 0.03 ms |
| **Fixed total (≈)** | **0.5–0.8 ms** | **0.7–1.0 ms** | **1.0–1.7 ms** |

At a ~15 ms gated step each 0.5 ms is ≈ −3 % of the affected step (note §3), so the model's step gain
g = (1 + h) S / (S + n r + F) − 1 loses ~3–5 points for T21. Only odd positions fire (ratio-2 compressed pairs must
stay inside a branch), so the affected share f is about half of the probe's gated share: the modelled phase gain is
roughly halved against the note's §3 table. The bar is still +15 % on the measured app phase; if T21 lands below it with
c2 hits in line with the probe, the next lever is firing on even positions too (an extra pooled pair per branch, §8.6
of the note), not a wider tree.
