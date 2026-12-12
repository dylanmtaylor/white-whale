# Decode expert balance: replica stats, identity, warm bracket (plan, 2026-12-12)

**Status: run in [session Q](../../reports/session-q-20261212.md) (2026-12-12): exact; job share 0.111 / 0.131; speed gate missed at seed 1000 (−0.13 / −0.14 ms): not promoted.** Built on `feature/expert-balance` (CPU tests only, flags default off). Design, measurements and
the kill rule: [expert-balance note](../../../docs/notes/expert-balance-2026-12-12.md).

**What is known.**
- Session O planning C1: the two GPUs' expert chains end 49 µs apart per layer pass (1.93 ms per traced step); the
  owner waits on the peer for 1.22 ms of it. 79 % of the per-pass job spread is per step.
- Every hot expert lives on one GPU (parity split), so nothing can move today. `WW_BALANCE_PLAN` replicates chosen
  hot experts on both GPUs; `WW_EXPERT_BALANCE=1` places the replicas present in a pass on the lighter GPU.
- Modelled: −0.11 / −0.20 / −0.34 ms per traced step at a 5 / 10 / 20 % movable job share (untraced 0.55–0.9 × that).
  The share is unknown until step 1 records `WW_EXPERT_STATS`.

**Constraints.**
- One GPU job at a time (`WW_GPU_LOCK`); never beside a CPU build. `env -u SHELLOPTS bash` for every script.
- Every command < 10 min; T = 1 planning runs are half sets (half A = `plan-configurator-state,plan-rust-async`,
  half B = `plan-fastapi-review,plan-dashboard-spec`), seed bases 1000 and 20261210 (two samples).
- Greedy identity: `plan1` = `2bb91304ddcd` with `WW_PREFIX_TURN_STEPS=0` (the harness pins it).
- Leave production on its current image and settings at the end (the bracket's exit trap).

## 0. Image (CPU, ~15 min)

- `env -u SHELLOPTS bash deploy/build-image.sh host` on the branch; note the tag (`white-whale:<sha>`).
- Kill check before GPU time: `cargo test` and the Python suite green on the branch.

## 1. Routing stats and the plan (~40 min GPU)

- Boot held, flag off, stats on (no plan yet):
  `STOP_PRODUCTION=1 HOLD=1 PRIME=none BOOT_ENV="WW_EXPERT_STATS=/prefix/expert-stats.json" WW_IMAGE=<tag> env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh`.
- Against the held engine: planning T = 1 half A and half B at seed 1000, then one 25k C6 wave
  (`tools/edit_scaling.py`, 6 clients). The engine writes the counts every 60 s.
- Copy the stats file out of the prefix tier (root-owned: through a container), release the hold.
- Build the plan:
  `python3 tools/make_balance_plan.py <stats> --cold plans/cold-local.json --gib-per-device 1 --per-layer 8 --out plans/balance-planning.json`.
- **Kill:** `covered_share` < 0.10 at 1 GiB per device: stop, record the share in the note and the ledger. Optional
  second point: `--gib-per-device 2 --per-layer 16` (only if the VRAM headroom check of step 3 allows 2 GiB).

## 2. GPU identity test (~30 min, production stopped)

- Exports: the production decode flags of the tree test (`tools/test_gpu.sh` header, balance section) plus
  `WW_HOT_PIN=1 WW_COLD_PLAN=$PWD/plans/cold-local.json WW_COLD_PROMPT=1 WW_BALANCE_PLAN=$PWD/plans/balance-planning.json`.
- `env -u SHELLOPTS bash tools/test_gpu.sh cuda_expert_balance_identity -- --nocapture`.
- Pass: ~2k and ~34k prompts, arms off / on / on bias −2 / off, identical tokens over ≥ 200 steps, identical attention
  and drafter snapshots, moved jobs > 0 in every "on" arm.
- **Kill:** any difference is a defect: stop and locate it before step 3.

## 3. Warm bracket (one boot, runtime arms, ~2.5 h)

**Boot:** `BOOT_ENV="WW_BALANCE_PLAN=/plans/balance-planning.json"`, `PRIME=warm`, production otherwise.
- Read the boot line `balance plan: N hot experts replicated ...` and `/metrics` `expert_cache` (slots, headroom) and
  `nvidia-smi` free VRAM after the prime. Headroom below production's minus 1.2 GiB per GPU: stop (memory risk).

**Arms:** `C B:WW_EXPERT_BALANCE=1 C B2:WW_EXPERT_BALANCE=1,WW_EXPERT_BALANCE_BIAS=0 C`.

| # | Phase | Arms | Approx. min |
|---:|---|---|---:|
| 1 | `plan1` greedy identity (hash `2bb91304ddcd`) | every arm | 5 × 3 |
| 2 | Planning T = 1 half A + half B, seed 1000, C1 | C, B, C, B2, C | 5 × 9 |
| 3 | Same at seed 20261210 | C, B, C, B2, C | 5 × 11 |
| 4 | Planning T = 1 C3 (half A, 3 clients), seed 1000 | C, B, C | 3 × 8 |
| 5 | Guards: `c1` (404k), `c6` (404k), `25k` | C, B, C | 3 × 25 |
| 6 | Counters only: `WW_EXPERT_BALANCE_TIMING=1` with B, one planning half | B | 5 |

**Read per arm** (`/metrics` deltas): step ms (decode s / `batch_steps`), tok/s, accepted per step;
`decode_moe.expert_jobs_dev0/1`, `expert_balance_movable_jobs`, `expert_balance_moved_jobs` (movable share =
movable / all jobs); from row 6, `expert_ms_dev0/1` and `hop_wait_ms` per pass.

**Gate:**
- **Promote** when B (or B2) is at or below −0.15 ms per step, or at or above +1.5 % tok/s, against the adjacent
  controls on **both** seeds at C1, with every `plan1` hash equal and the guards flat (net-benefit rule).
- **Reject** on any hash difference, or a clear regression on C1 404k, C6 404k or 25k.
- Report the C3 result either way (the C3 note expects −0.3 to −0.5 ms).
- The controls run with the replicas loaded: compare them with production's last numbers (session O/H) to see what
  the replica VRAM costs (fewer LFU slots for cold-plan experts at 404k).

## 4. Records

- Session report, ledger entry and open-item update, note status (`measured` or `promoted`), raw data under
  `benchmarks/results/agents/<session>/`. A promotion also sets `WW_BALANCE_PLAN` and `WW_EXPERT_BALANCE=1` in
  `deploy/profiles/tp2-prefill.yml` and `production.env`, commits the plan file under `plans/`, and adds a CHANGELOG
  entry.
