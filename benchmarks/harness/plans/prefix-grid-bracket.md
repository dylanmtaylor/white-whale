# Bracket plan: `WW_PREFIX_GRID` (2026-12-09)

Design and identity argument: [docs/notes/prefix-grid-2026-12-09.md](../../../docs/notes/prefix-grid-2026-12-09.md). The flag is boot-only (it changes the snapshot namespace), so `warm_bracket.sh` cannot flip it. Every arm is a fresh boot with an empty private prefix tier (`WW_BENCH_OUT/prefix-scratch/`). Two samples per arm, order L G G L (L = legacy, `WW_PREFIX_GRID` unset; G = `WW_PREFIX_GRID=1`). `WW_PREFIX_GRID` is in `gen_override.py` `EXTRA`, so it reaches the container as an `ENV=VAL` argument.

## Preconditions

- Image built from `perf/prefix-grid` (or its merge), production settings from `production.env`: no `WW_PIPELINE_PREFILL`, `WW_PREFILL_BOUNDED_REPLAY=1`, `WW_FULL_TAIL_ROWS=524288`, chunk 12,288.
- The G boot log shows `prefix grid: on (...)`, not `requested but inert`. `/metrics` has `prefix_grid.active=true`.
- `tools/app_build.py` with the per-turn TTFT log (from its own branch).

## Per boot

1. **App fixture**: all five tasks, greedy. Record per-turn prompt length, TTFT, the `prefix grid restore=` and `prefix tier=` lines, output sha256, and the `/metrics` `prefix_grid` delta.
2. **Identity probe** (G boots only): for every turn that restored at a grid-only point (`restore=grid`), re-send its exact prompt on the next fresh G boot before anything else (cold) and on an L boot (cold). All three hashes must be equal. Target crossing ranges: 37–49k and 61–98k prompt tokens. If the fixture does not reach them, extend the task with canned tool output.
3. **Guards**: C1 404k coding and C6 25k coding (the r82 hash sets) plus tok/s.

## Verdict

- **Stop**: any hash difference in step 2 or step 3, or an Xid.
- **Promote candidate**: identity holds, guards within ±8 % of both L neighbours, and mean TTFT of crossing turns lower on both G samples (expected −0.9 to −2.8 s per crossing turn; `rows_saved / restores_grid` ≈ 12k–37k).
- **Follow-up arm** (after a pass, separate bracket): G + `WW_IDLE_TOOL_PREFILL_MAX_TOKENS=65536`, the same steps plus round 45's p95 of six unrelated foreground requests.
