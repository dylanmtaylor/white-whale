# Bracket plan: `WW_PREFIX_GRID` (2026-12-09)

Design and identity argument: [docs/notes/prefix-grid-2026-12-09.md](../../../docs/notes/prefix-grid-2026-12-09.md). The flag is boot-only (it changes the snapshot namespace), so `warm_bracket.sh` cannot flip it. Every arm is a fresh boot with an empty private prefix tier (`WW_BENCH_OUT/prefix-scratch/`). Two samples per arm, order L G G L (L = legacy, `WW_PREFIX_GRID=0`, the same as unset but `/metrics` then shows `prefix_grid.active=false`; G = `WW_PREFIX_GRID=1`). `WW_PREFIX_GRID` is in `gen_override.py` `EXTRA`, so it reaches the container as an `ENV=VAL` argument.

## Preconditions

- Image built from `perf/prefix-grid` (or its merge), production settings from `production.env`: no `WW_PIPELINE_PREFILL`, `WW_PREFILL_BOUNDED_REPLAY=1`, `WW_FULL_TAIL_ROWS=524288`, chunk 12,288.
- The G boot log shows `prefix grid: on (...)`, not `requested but inert`. `/metrics` has `prefix_grid.active=true`.
- `tools/app_build.py` with the per-request TTFT, restore and output-hash fields (on `main`) and the driver
  `benchmarks/harness/prefix_grid.sh` (README, "Prefix-grid bracket").
- The disk tier is shared: grid boots write `g1-*.kv` beside the legacy `*.kv` under one LRU. Use the harness's private prefix tier per boot (as below) so arms do not evict or reuse each other.

## Command

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 env -u SHELLOPTS bash benchmarks/harness/prefix_grid.sh
```

One unattended session (`--dry-run` prints it): L1 G1 G2 L2 I1, then three cold boots K1 (grid) K2 (legacy) K3 (grid)
for the identity probe, then the guard (`warm_bracket.sh C`, `PRIME=cold PHASES=c1,25k`, grid boot), then the report
(`<out>/report.md`, `summary.json`) and production restored. `SHORT=1` adds the same-block pair S0/S1,
`COLD_MODES=both` sends every cold request on a grid and a legacy boot, `GUARD=both` adds a legacy guard boot.

Expected minutes: 4 cold boots × (boot ~1.5 + first pass ~15) ≈ 66, I1 ≈ 16.5, cold boots 3 × ~3 ≈ 9, guard ≈ 11
(boot, cold 404k prime, c1, 25k): **~102 min** by default (`SHORT=1` +33, `COLD_MODES=both` +9, `GUARD=both` +11).

## Per boot

1. **App fixture**: all five tasks, greedy. Record per-turn prompt length, TTFT, the `prefix grid restore=` and `prefix tier=` lines, output sha256, and the `/metrics` `prefix_grid` delta.
2. **Identity probe**: per-request output hashes of every request must be equal across L1 G1 G2 L2 (and I1). In
   addition, `COLD_TURNS` (3) requests whose predicted grid restore lies beyond the legacy one (confirmed
   `restore=grid` in G1 first) are re-sent with G1's exact messages as the first request of a fresh boot each
   (alternately grid and legacy), so they prefill cold (`restored` = 0 is checked). All hashes must be equal. Target crossing ranges: 37–49k and 61–98k prompt tokens. If the fixture does not reach them, extend the task with canned tool output.
3. **Guards** (one grid boot, `warm_bracket.sh`): the cold 404k prime, C1 404k coding and C6 25k coding against the r82 hash sets, plus tok/s (`GUARD=both`: a legacy guard boot too, tok/s within ±8 %).

## Idle-producer arm (separate boots, G only)

With the production cap (32,768) and chunk 12,288 the grid idle replay can only store at 12,288, 24,576 and the turn's last 64-token block. To exercise the idle producer at chunk multiples, boot with `WW_IDLE_TOOL_PREFILL_MAX_TOKENS=131072` (boot env, `ENV=VAL` argument). Add a short-turn fixture whose tool results are under 64 tokens, so the next prompt ends in the same 64-token block and restores the idle store at `last` (`restore=last_prefix`). Check identity as in step 2 on every turn whose restore followed an idle replay: the `idle_restores_*` deltas are non-zero and the `prefix grid restore=` lines follow `prefill tokens=` lines of the replay. Driver: I1 (default `IDLE=1`; a second sample with `ARMS="L1 G1 G2 L2 I2"`) runs the default fixture and is held to the main arms' per-request hashes; `SHORT=1` adds S0 (grid, idle cap 0) and S1 (grid, cap 131,072), both with `app_build.py --tool-results short` (every tool result `ok`), S1 held to S0. The p95 of six unrelated foreground requests is recorded but is not a gate here (round 45's question; see the follow-up arm).

## Verdict

- **Stop**: any hash difference in step 2 or step 3, or an Xid.
- **Reject** (driver verdict `reject`): any per-request hash difference across L1 G1 G2 L2 (I1; S0/S1) or a cold re-send differing; `stop` on an Xid or fatal line.
- **Promote candidate**: identity holds, guard hashes equal (tok/s within ±8 % with `GUARD=both`), non-crossing requests within +8 %, and mean TTFT of crossing turns lower on both G samples than on both L samples (expected −0.9 to −2.8 s per crossing turn; `rows_saved / restores_grid` ≈ 12k–37k).
- **Follow-up arm** (after a pass, separate bracket): G + `WW_IDLE_TOOL_PREFILL_MAX_TOKENS=65536`, the same steps plus round 45's p95 of six unrelated foreground requests.
