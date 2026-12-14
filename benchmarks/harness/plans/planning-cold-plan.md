# Expert misses at planning contexts: stats, planning-weighted plan (g1), adaptive cache cap (g2) (plan, 2026-12-13)

**Status: step 3 (boot B) run in [session AC](../../reports/session-ac-20261213.md) (2026-12-13): measured planning misses per step −44.5 / −42.0 %, step −0.53 / −0.52 ms, identical texts and prompt hashes, C6 coding misses 98.4 → 70.5 per step; g1 promoted (`WW_COLD_PLAN=/plans/cold-planning.json`).** Earlier: steps 1 and 2.1 run in session AA (2026-12-13, [report](../../reports/session-aa-20261213.md)): hold-out screen 35.1 % (g1 continues; two-seed `plans/cold-planning.json` committed), room probe −1.0 to −2.0 GiB per GPU (g2 killed); boot B (step 3) not run. Earlier: not run.** Built on `feature/planning-cold-plan` (CPU tests only; the flags default off, the plan file is
provisional). Design, simulation and kill rules:
[round-2 note, "g1 and g2 built"](../../../docs/notes/planning-gap-round2-2026-12-13.md#g1-and-g2-built-2026-12-13).

**What is known.**
- Planning C1 T = 1 misses 5.7–7.3 experts per step (session U); 20.5 % of planning decode routings land on cold-plan
  experts of `plans/cold-local.json` (coding: 0.17 %).
- Simulated (no token locality, in-sample): the planning-weighted plan cuts misses by 24–41 %, 35 % at the calibrated
  point: at or below the 40 % kill line. Coding misses about double.
- Simulated: +4 GiB of cache per GPU cuts misses by 59 %, +8 GiB by 84 %. Whether that VRAM exists at planning C1 with
  sessions resident is unknown: session U saw 1.0–1.4 GiB physically free per GPU.

**Constraints.**
- One GPU job at a time; never beside a CPU build. `env -u SHELLOPTS bash` for every script; every command < 10 min.
- T = 1 planning runs are half sets (half A = `plan-configurator-state,plan-rust-async`, half B =
  `plan-fastapi-review,plan-dashboard-spec`) at seed bases 1000 and 20261210 (two samples), each seed opened with a
  discarded control pass; held-engine driver as session U's [`hold.sh`](../../results/agents/session-u-20261213/hold.sh).
- Greedy identity: `plan1` = `2bb91304ddcd` with `WW_PREFIX_TURN_STEPS=0` (the harness pins it).
- Leave production on its current image and settings at the end (the bracket's exit trap).

## 0. Image (CPU, ~15 min)

- `env -u SHELLOPTS bash deploy/build-image.sh host` on the branch; note the tag (`white-whale:<sha>`).
- Kill check before GPU time: `cargo test` (both features) and the Python suite green on the branch.

## 1. Stats session first (~30 min GPU)

The seed-1000 planning counts exist (session Q,
[`S4stats/runs/expert-stats.json`](../../results/agents/session-q-20261212/S4stats/runs/expert-stats.json)); the
seed-20261210 counts are the hold-out and the second half of the final plan.

- Boot held, stats on, no prime (as session Q's stats boot):
  `WW_IMAGE=<tag> STOP_PRODUCTION=1 HOLD=1 PRIME=none BOOT_ENV="WW_EXPERT_STATS=/prefix/expert-stats.json" env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh`.
- Against the held engine: planning T = 1 half A and half B at seed **20261210** (`tools/app_build.py --tasks <half>
  --temperature 1 --seed-base 20261210`), then wait 70 s (the file is written at most every 60 s).
- Copy the stats file out of the prefix tier (root-owned: through a container, as session Q's
  [`s4_stats.sh`](../../results/agents/session-q-20261212/s4_stats.sh)) to `<session>/planning-s20261210-stats.json`;
  release the hold.

**CPU, right after:**
- Hold-out screen: rebuild the seed-1000-only plan
  (`python3 tools/make_plan.py <coding>:1 <s1000>:1 4900 --out /tmp/p1000.json`) and replay seed 20261210:
  `python3 tools/expert_cache_sim.py --plan local=plans/cold-local.json --plan p=/tmp/p1000.json --phase <coding>:2000 --phase <s20261210>:4000 --rows 2.85 --draft-slots 288`.
- **Skip g1 (steps 2–3, boot B)** if the hold-out reduction is below 30 %; record it in the note and the ledger.
- Otherwise build the final plan from both seeds (planning weight 1 split over the two files):
  `python3 tools/make_plan.py <coding>:1 <s1000>:0.5 <s20261210>:0.5 4900 --out plans/cold-planning.json --report <coding>`
  and commit it with the stats file.

`<coding>` = `benchmarks/results/agents/e0-e2-20261205/nov29-coding-expert-stats.json` (the source of
`plans/cold-local.json`).

## 2. Boot A: control plan, g2 runtime arms (~1.5 h)

**Boot:** production settings, `PRIME=warm`, phases `c1,plan1` in the bracket (session U's form), then the held
driver. The flags are runtime: `G` = `G:WW_MOE_CACHE_ADAPTIVE=1` (reserve 2048 MiB, no max).

1. **Room probe (control arm, before any G arm):** after each planning half read `/metrics`
   `expert_cache.capacity_free_mib` (summed over both GPUs) and `gpu[].mem_used`.
   - Room per GPU = `capacity_free_mib` / 2 − 1024 (headroom) − 2048 (reserve).
   - **Kill g2** if the room is below 1 GiB per GPU in every control half (fewer than ~80 extra slots: the simulation
     gives < 20 % fewer misses). Record the room and stop g2; go to boot B.
2. **Planning T = 1:** per seed W, then C G C G C, halves A + B each.
3. **Guards on G vs C:** `c6` (six 404k) and `25k` once each, with the harness `.vram` sampler.

## 3. Boot B: planning-weighted plan (g1) (~1.5 h)

**Boot:** `BOOT_ENV="WW_COLD_PLAN=/plans/cold-planning.json"`, `PRIME=cold` (the prompt path must run with the new
plan: cold-plan experts take the pinned ring in prompts), phases `c6,c1,25k,plan1`.

1. **Identity (prompt path):** prime hashes = `PRIME_REF`, coding prime = `A1_TURN1` (boot with the production
   `WW_PREFIX_TURN_STEPS`) or `A1`, `plan1` = `2bb91304ddcd`. Any difference stops g1 (a defect, not a result).
2. **Planning T = 1:** per seed W, then C G C (C = the new plan, adaptive off; G as boot A, only if g2 passed its room
   probe). Per-task T = 1 hashes equal boot A's control hashes at the same seed (decode is bit-exact).
3. **Guards:** `c1`, `c6`, `25k` from the bracket against boot A's control (cold-plan experts in coding).

## Metrics per arm

| Metric | Source | Per |
|---|---|---|
| Misses per step | `expert_cache.misses` delta / `batch_steps` delta | planning half |
| Fetch layers per step | `decode_moe.fetch_split_layers` delta / `batch_steps` delta | planning half |
| Step ms, tok/s, tokens per step | decode s / `batch_steps`, the `app_build.py` summary | planning half |
| Slots above the budget, room | `expert_cache.above_budget`, `capacity_free_mib` at the half's end | planning half |
| VRAM floor | `.vram` sampler minimum free per GPU | `c6`, `25k` phases |
| Recovery | `MoE allocation OOM ... recovery=` lines, `/metrics` `scratch_recoveries`, `errors.oom_retries` | every phase |

## Gates

| Lever | Promote | Kill |
|---|---|---|
| g1 (boot B vs boot A controls) | Misses per step ≥ 40 % lower at **both** seeds, step ≤ −0.1 ms at both seeds, identity gates equal, `c1` / `c6` / `25k` flat (net-benefit rule) | < 40 % fewer misses at either seed; any hash difference; a clear coding regression |
| g2 (G vs adjacent C, same boot) | Step ≤ −0.15 ms against the average of the neighbouring controls at both seeds and better than each; T = 1 texts identical; `c6` VRAM floor ≥ control − 100 MiB and ≥ 100 MiB absolute at the 498k peak; no `recovery=exhausted`; `c6` / `25k` tok/s flat | Room < 1 GiB per GPU (step 2.1); any OOM recovery that fails a request; floor below the bar; a hash difference |

A promoted g1 sets `WW_COLD_PLAN=/plans/cold-planning.json` in `deploy/profiles/tp2-prefill.yml` and
`production.env` (a boot change; no prefix-tier wipe when the identity gate of step 3.1 shows the prompt path unchanged); a promoted g2 sets
`WW_MOE_CACHE_ADAPTIVE=1` (runtime). Both add a CHANGELOG entry.

## Time budget

| Step | GPU time |
|---|---:|
| 1 Stats boot | ~30 min |
| 2 Boot A (prime warm, two seeds × 5 arms × 2 halves, guards) | ~1.5 h |
| 3 Boot B (prime cold, identity, two seeds × 3 arms, guards) | ~1.5 h |

## Records

Session report, ledger entry and open-item update (round-2 items 3 and 5), the note's status line, raw data under
`benchmarks/results/agents/<session>/` (stats files, `/metrics` deltas, `.vram` files).
