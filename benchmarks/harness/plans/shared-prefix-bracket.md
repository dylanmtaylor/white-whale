# Bracket plan: `WW_PREFIX_SHARE` (2026-12-10)

Design and identity argument: [docs/notes/shared-prefix-dedup-2026-12-10.md](../../../docs/notes/shared-prefix-dedup-2026-12-10.md). The flag is boot-only, so every arm is a **cold boot** with an empty private prefix tier (`lib.sh server_up` empties `$WW_BENCH_OUT/prefix-scratch`). `WW_PREFIX_SHARE`, `WW_PREFIX_SHARE_WINDOW_MS` and `WW_PREFIX_SHARE_MIN_TOKENS` are in `gen_override.py` `EXTRA`, so they reach the container as `ENV=VAL` arguments. No driver script yet: the arms below are plain `server_up` + client runs (or a copy of `prefix_grid.sh` with these arms, the first step of the session if it is to run unattended).

## Preconditions

- Image built from `perf/shared-prefix-dedup` (CPU suite green), production settings from `production.env` (`WW_PREFIX_GRID=1`, chunk 12,288, `WW_PREFIX_RAM_MIB=6144`, `WW_FULL_TAIL_ROWS=524288`, prompt order round robin, no pipeline prefill, one prompt lane).
- S boots log `prefix share: on (...)`, not `requested but inert`; `/metrics` has `prefix_share.active=true`. L boots set `WW_PREFIX_SHARE=0` (then `/metrics` shows `prefix_share.active=false`, so both arms carry the block).
- Host rule as for every GPU session: no other `white-whale-bench`, production stopped by the harness (`STOP_PRODUCTION=1`) and restored at the end.

## Arms

Seven cold boots in all: **L1 S1 S2 L2** (L = `WW_PREFIX_SHARE=0`, S = `WW_PREFIX_SHARE=1`; window and min tokens at their defaults), then **A-S A-L** (app fixture) and **G-S** (guards). Each of L1 S1 S2 L2 runs, in this order:

0. **Warm-up**: one short unrelated request (for example a 64-token chat request, as `final.sh` does) right after `serving`, so wave 0 does not carry the first-request penalty (kernel first use) on either arm.
1. **Six-prompt fixture** (the final comparison's `final25k` C6 phase, `benchmarks/results/agents/final-vllm-20261209/final.sh`): `python3 tools/edit_scaling.py --clients 6 --waves 2 --vary 7` against the fresh boot. Wave 0 is the measured case (six cold 25,625-token prompts, common module, distinct instructions); wave 1 restores at admission on both arms (a control).
2. **C1 to close the boot**: `python3 tools/edit_scaling.py --clients 1 --waves 2 --vary 7` (the C1 half of `final25k`).
3. `/metrics` before and after each client run, and `docker logs` filtered to `prefix share`, `prefix tier=`, `prefill tokens=`.

Then on one S boot and one L boot (fresh, A-S and A-L, same warm-up): **app fixture regression** `python3 tools/app_build.py --clients 3` (v2 defaults, all five tasks, greedy). The three clients are distinct projects (`variant()`), so share should not trigger: `prefix_share.followers` delta 0.

Then the **guards** on one S boot (G-S): `warm_bracket.sh C` with `PRIME=cold PHASES=c1,25k` and `BOOT_ENV=WW_PREFIX_SHARE=1` (the cold six-client 404k prime, C1 404k coding, 25k C6/C1), hashes against the r82 references. If the six 404k prime prompts share at least one chunk (`six_streams.py` seeds them; check the `prefix_share` delta after the prime), read `prefix_share` there for the churn bound: `followers`, `restores`, `pinned` back to 0 at the end, `dropped`, and `/metrics` `prefix_tier.ram_bytes` staying within `WW_PREFIX_RAM_MIB`; record the prime's TTFT against the r82 numbers either way.

## Metrics

| Metric | Source | Expectation (S vs L) |
|---|---|---|
| First token per request, wave 0 (`rows[].first_s`), slowest and median | `edit_scaling.py` | slowest 12.4 s → ~2.6–3.5 s |
| Wave 0 total (`latest - earliest`) and tok/s | `edit_scaling.py` | lower by the saved prefill (~10 s) |
| Output identity: `content_sha256`, `reasoning_sha256` per start function, both waves | `edit_scaling.py` | identical to the L arms, request by request |
| `prefix_share` delta: `leaders` 1, `followers` 5, `restores` 5, `rows_saved` 122,880, `chunks_shared` 10, `fallbacks` 0 | `/metrics` | wave 0 only; 0 in wave 1 |
| `prefix share restore tokens=24576 ... waited_ms=` lines | engine log | five in wave 0 |
| `prompt_tokens` (`/metrics`) delta in wave 0 (share-restored rows count as restored since the review fix: `share_restores` in the scheduler) | `/metrics` | ~30,870 vs ~153,750 |
| `prefix_reused_tokens` delta in wave 0; final usage `cached_tokens` per follower | `/metrics`, `edit_scaling.py` `usage` | +122,880 on S; 24,576 per follower on S, 0 on L |
| Wave 1 and C1 | `edit_scaling.py` | flat (admission restores on both arms) |
| App `--clients 3`: per-request hashes, TTFT, `aggregate_tok_s` | `app_build.py` | hashes identical, followers 0, tok/s within ±8 % |
| Guards: prime/C1/25k hashes, tok/s | `warm_bracket.sh` | r82 hashes, tok/s within ±8 % |

## Gate

- **Determinism of the control**: L1 and L2 hashes equal request by request first (cold prefill is deterministic, r82); if they differ, the session cannot judge identity and stops.
- **Identity (stop on failure)**: every wave 0 and wave 1 output hash on S1/S2 equal to L1/L2. A difference goes to a round-55-style trace: re-send the differing prompt cold on a fresh boot (`restored` 0), then restore it at 24,576 on an S boot with a single client, to separate the share path from batch effects.
- **Faults**: an Xid change or a fatal engine line stops the session at once (lib.sh `faulted`).

## Promotion (net-benefit rule)

Promote `WW_PREFIX_SHARE=1` to production (template, `production.env`, profile default, live) if identity holds, the slowest wave 0 first token is lower on both S samples than on both L samples by more than the ±8 % band, wave 1, C1, the app fixture and the guards stay within ±8 %, and `fallbacks` is 0 on the fixture. A regression elsewhere outside the band rejects it.

## Follow-ups (not in the first session)

- `WW_PREFIX_SHARE_WINDOW_MS=500` arm: the window only matters when a leader stalls (masked, backpressured); measure with a slow-reading leader client.
- A long shared prefix (for example six 100k prompts over a common 98k context): `chunks_shared` 7 per follower, rows saved ~430k.
- `WW_PROMPT_ORDER=arrival` with share (the leader is the earliest arrival; deferred followers restore when their turn comes).

## Expected minutes

7 cold boots × ~1.5 min + four fixture boots × ~1–1.5 min of waves + app 2 × ~15 min + guard ~11 min + warm-ups and metric snapshots: **~65–75 min**.
