<!-- status: rejected
conclusion: Measured 2026-12-15 (session cmp-1214, section 6): flat, not promoted. On the 1214 pack the drafter missed 0.04-0.10 times per planning C1 T = 1 step, 0.25 per C1 404k step and 1.49 per C6 404k step (stats boot). The draft plan (128 experts, 1.59 GiB pinned) cut pageable drafter uploads by ~95 % in planning and the coding guard and by 63-69 % in the C1 / C6 arm phases, outputs identical, but every step time stayed within 0.04 ms of the two control boots' mean (planning +0.01 / +0.02 ms, C1 404k -0.015, C6 404k -0.04). The default stays cold-planning-1214.json; cold-planning-1214-draft.json is bundled and unused. Reopen if the drafter's miss rate rises (a wider drafter, a smaller cache) or an nsys capture shows the host-sync cudaMemcpy on the critical path.
link: pcie-nvme-bandwidth-audit-2026-12-13.md
-->
# Pinned drafter experts (audit lever C, 2026-12-15)

Design and CPU build of lever C of the [PCIe and NVMe bandwidth audit](pcie-nvme-bandwidth-audit-2026-12-13.md#3-levers-for-the-under-used-paths):
give the drafter's most-missed routed experts a pinned host copy. For whoever runs the GPU bracket (§5) or reopens the
lever.

- Branch `feature/pinned-draft-experts` from `main` `23c09607`. Nothing ran on a GPU; no engine was booted.
- Status: **built, GPU validation pending.** The production default (`WW_COLD_PLAN=/plans/cold-planning-1214.json`)
  is unchanged.
- 2026-12-15 (review B1): `tools/make_plan.py --draft-budget-mib` defaults to 0, so a plan built from new stats
  files carries no draft list unless asked; pass `--draft-budget-mib 1626` (128 experts) for the bracket
  ([review](review-transient-floor-and-draft-pinned-2026-12-15.md#b1-medium-make_planpy-adds-a-draft-list-by-default)).

## 1. Mechanism

| Path | Before | With a `draft` list |
|---|---|---|
| Backbone cold-plan expert miss | One asynchronous copy from its pinned copy (`upload_slot`, `cold_upload_pinned`) | Unchanged |
| Drafter expert miss (`Layer::Draft(n)`) | `ds_moe_upload_parts`: two synchronous pageable `cudaMemcpy` (13,271,040 + 44,544 bytes) from the mmapped checkpoint; the engine thread blocks | Listed experts: the same asynchronous pinned copy as a cold expert (fetch stream under `WW_FETCH_SPLIT`, else the device's stream). Unlisted experts: as before |

- **Plan format.** The cold plan gains an optional object keyed like `Layer::Draft(n)`:
  `{"cold": {"<layer>": [ids]}, "draft": {"<drafter stage>": [ids]}}`. The drafter has three stages (`mtp.0`–`mtp.2`)
  of 128 routed experts each (top-3).
  - Absent: nothing is pinned and every path runs as before.
  - Strict: a stage outside 0–2, an id outside 0–127, a duplicate or a non-integer fails the boot.
- **Loading** (`load_cold_plan` → `src/moe/draft_pinned.rs`): one portable pinned allocation per stage
  (`ds_cold_alloc`), filled with `ds_moe_stage_full_fill` from the checkpoint tensors, exactly like the backbone cold
  experts. Boot log: `cold plan: draft list: N drafter experts (X GiB host RAM, stages ...) pinned in T s from ...`.
- **Reader.** Only the slot upload reads the drafter copies (`pinned_copy` → `draft_pinned::pick`). The backbone
  cold table, which also steers the prompt ring, the CPU experts, promotions and resident dispatch, does not gain the
  drafter keys. So the drafter's dispatch is unchanged; only the copy into its slot is faster.
- **Identity.** The slot receives the same bytes either way: `ds_moe_stage_full_fill` writes the layout of
  `ds_moe_upload_parts` (the backbone cold path relies on the same equality). Tests:
  - `moe::draft_pinned::tests::pinned_copy_layout_matches_the_pageable_upload` (CPU): the staged copy equals the
    upload layout byte for byte, for 1 and 8 fill pieces;
  - `moe::draft_pinned::tests::cuda_pinned_draft_experts_match_pageable` (GPU, `#[ignore]`, not run): drafter MoE
    outputs of stages 0 and 2 at 1, 3 and 6 rows, expert parallel off and on, with a two-slot budget (every pass
    misses), pageable against pinned, bit for bit; the counters must show which path ran.
- **No prefix-tier epoch bump:** decode-side copy path only; the KV bytes a prompt chunk writes do not change
  ([CONTRIBUTING, Prefix-tier epoch](../../CONTRIBUTING.md#prefix-tier-epoch)).
- **No new flag.** The list lives in the boot-only plan file; `WW_COLD_UPLOAD_PINNED=0` (diagnostic) turns the
  drafter copies off too.

## 2. Counters and statistics

| Where | Field | Meaning |
|---|---|---|
| `/metrics` `decode_moe` | `draft_pinned_experts`, `draft_pinned_bytes` | Pinned drafter experts and their host RAM |
| `/metrics` `decode_moe` | `draft_uploads_pinned`, `draft_uploads_pageable` | Drafter slot uploads by source (every phase) |
| `WW_EXPERT_STATS` file | `draft_stages`, `draft_experts`, `draft_misses` | Drafter slot uploads per (stage, expert): the input of the draft list |

- `tools/make_plan.py` reads `draft_misses`: the `--draft-budget-mib` (default 0 = no draft list; 1626 MiB = 128 experts, passed explicitly) most-missed
  drafter experts with at least one miss become the `draft` list. Several stats files are normalised and weighted as
  for the cold list.
- `--base PLAN` keeps a plan's `cold` lists and other fields verbatim and adds only the draft list (with
  `draft_source` and `draft_summary`, which the engine ignores).
- Stats files written before this change hold no `draft_misses`; they give plans without a draft list, as before.

## 3. Opportunity on the 1214 pack: not in the recorded data

The 1214 drafter is the released DSpark head (`WW_DRAFTER=released`, `WW_SPEC_K_SOLO=6`;
[session pack-1214](../../benchmarks/reports/session-pack-1214-20261214.md)).

- **The drafter miss rate cannot be taken from the recorded 1214 sessions.**
  - Expert statistics (boot ST, `WW_EXPERT_STATS`): the engine recorded backbone layers 0–39 only
    (`expert_stats::record` was called for `Layer::Backbone` alone).
  - `/metrics` `expert_cache.misses` counts every full-slot miss: backbone and drafter, decode and narrow prompt
    steps. No other counter separates the drafter.
  - No nsys capture was taken on 1214, so the idle ledger's `b4 host sync cudaMemcpy` line does not exist either.
- **Upper bound from the boot ST `/metrics` snapshots** (all full-slot misses per batch step;
  [`ST/runs/`](../../benchmarks/results/agents/session-pack-1214-20261214/ST/runs/)):

| Fixture (boot ST, `WW_EXPERT_STATS` on) | Steps | All misses | Per step |
|---|---:|---:|---:|
| Planning C1 T = 1, seed 1000, halves A / B | 7,086 / 15,563 | 24,634 / 44,318 | 3.48 / 2.85 |
| Planning C1 T = 1, seed 20261210, halves A / B | 9,197 / 12,793 | 40,701 / 37,165 | 4.43 / 2.91 |
| App fixture (C1 greedy) | 8,631 | 102,626 | 11.89 |
| Coding: six cold 404k prompts + C6 decode | 1,463 | 51,285 | 35.05 |

- C1 404k was not run on the stats boot. Session pack-1214-inv recorded no expert statistics.
- **On the 1017 pack** (code head, `K_SOLO` 9) the drafter missed 0.10–0.49 times per C1 step (nsys `NT`, `NG`, `N2`,
  `N7`) and 0.08 per planning step (session Z `NT2`)
  ([audit §2 row 2, §7](pcie-nvme-bandwidth-audit-2026-12-13.md#2-transfer-paths-achieved-against-achievable)).
  The 1214 head and width differ, so these are no estimate for 1214.
- The new counters measure it directly: `draft_uploads_pageable` per step on any boot of this build, and
  `draft_misses` per expert on a stats boot (§5, stage S).

## 4. Cost and expected effect

| Item | Value | Source |
|---|---|---|
| Host RAM per pinned drafter expert | 13,315,584 bytes (12.70 MiB) | `SLOT_BYTES` |
| Default draft list (128 experts) | 1.70 GB (1.59 GiB) pinned | audit lever C |
| All 384 drafter experts | 5.11 GB (4.76 GiB) | not proposed |
| Boot time | + ~1 s (128 experts at the cold plan's 2.8 GB/s load rate; estimate) | audit row 14 |
| Per miss, pageable today | 443 µs (trace), 344–365 µs (micro), host-blocking | audit §2, §7 |
| Per miss, pinned | 232 µs, asynchronous | audit §7 |

- **Expected effect (modelled, 1017 rates):** −0.01 to −0.2 ms per C1 step, i.e. C1 +0.1 to +1 %; at session Z's
  0.08 misses per planning step ~0.01–0.03 ms. The `b4 host sync cudaMemcpy` line on GPU B (0.10–0.11 ms per step in
  `NT` / `NG`) is the upper bound of the host-sync part.
- The gain scales with the drafter miss rate and with the share of misses the list covers
  (`draft_summary.inputs.*.covered_share`). Coding C6 loads the expert cache hardest, so its drafter misses may be
  higher than planning's.
- Host RAM: the 1.59 GiB comes out of the host's free memory beside the 4,900-expert cold plan (~61 GiB pinned);
  keep the 32 GiB reserve for the OS in mind before raising the budget.

## 5. GPU plan (not run)

The plan file is read at boot only, so one held engine cannot compare the arms: two boots, control plan against draft
plan, on an image built from this branch.

| Stage | What | Gate |
|---|---|---|
| S. Stats | One boot, production settings + `WW_EXPERT_STATS=/prefix/expert-stats.json`, `PRIME=none` (the [g1 recipe](planning-gap-round2-2026-12-13.md#g1-and-g2-built-2026-12-13), as boot ST): planning C1 T = 1 seeds 1000 and 20261210, C6 coding; snapshot the stats file after each | `draft_misses` non-zero; `/metrics` `draft_uploads_pageable` per step per fixture: **this is the 1214 opportunity** |
| P. Plan | `python3 tools/make_plan.py --base plans/cold-planning-1214.json <coding>:1 <planning-s1000>:0.5 <planning-s20261210>:0.5 --draft-budget-mib 1626 --out plans/cold-planning-1214-draft.json`; add it to the [bundled plans](../setup.md#bundled-plans) table | `cold` lists equal to the base; covered share reported |
| T. Test | `tools/test_gpu.sh cuda_pinned_draft_experts_match_pageable` (production stopped, `WW_COLD_PLAN` without a draft list) | 0 differing elements; counters as asserted |
| B1. Control boot | `WW_COLD_PLAN=/plans/cold-planning-1214.json`: C1 404k, planning C1 T = 1 seeds 1000 and 20261210, C6; two samples each | Identity: planning greedy `61da3309f2d4` and the `warm_bracket.py` references |
| B2. Draft boot | `WW_COLD_PLAN=/plans/cold-planning-1214-draft.json`: the same fixtures and samples; one nsys capture of planning C1 T = 1 through `nsys_idle_ledger.py` and `nsys_memcpy.py` | Same identity references; `draft_uploads_pageable` per step ≪ control; idle ledger `b4 host sync cudaMemcpy` on GPU B ~0 |

- **Success:** `b4` on GPU B ~0 in the draft boot and tok/s not worse on any fixture (net-benefit rule; quote the
  noise band). A gain inside the noise with `b4` gone is "flat": promote only if the 1.59 GiB of host RAM is
  acceptable, else keep the plan bundled and off.
- **Stop:** any identity difference (the bytes are equal by construction, so a difference is a defect), or a stats
  boot that shows fewer than ~0.05 drafter misses per step on every fixture (below ~0.01 ms per step).
- Time (estimate): the stats boot ~30 min (boot ST took 27 min), the test ~10 min, the two plan boots ~40 min each with two samples.

## 6. Measured (2026-12-15, session cmp-1214)

Record of the GPU bracket of §5, run in [session cmp-1214](../../benchmarks/reports/final-native-vs-vllm-20261215.md#part-1-pinned-drafter-experts)
on `white-whale:6e82f9a` (`origin/main` `6e82f9a4`). Stages S, P, T, B1 / B2 as planned, plus a second control boot
(A/B/A); the nsys capture of B2 was not run.

- **Stage S (stats boot):** drafter misses per batch step (`/metrics` pageable uploads):

  | Fixture | Per step |
  |---|---:|
  | Planning C1 T = 1, seed 1000, halves A / B | 0.099 / 0.048 |
  | Planning C1 T = 1, seed 20261210, halves A / B | 0.063 / 0.043 |
  | C1 404k (three rounds, the first after a cold 404k prompt) | 0.246 |
  | C6 404k (four rounds after five cold 404k prompts) | 1.49 |

- **Stage P:** `plans/cold-planning-1214-draft.json` (128 experts: stages 43 / 44 / 41), cold lists equal to the
  base; covered share of the recorded drafter misses 78.7 % (C6), 100 % (C1), 84.6 / 92.9 % (planning).
- **Stage T:** `cuda_pinned_draft_experts_match_pageable` passes (94 drafter uploads pageable, then 94 pinned, bit
  for bit). The test cannot run with the production cold plan through `tools/ww_build.sh`: the 61 GiB of pinned
  cold experts exceed the wrapper's 32 GiB memory cap (the first try was killed); it ran with `WW_COLD_PLAN` unset.
- **B1 / B2 (three boots C1 / D1 / C2):** identical outputs; pageable drafter uploads per step 0.083 → 0.003
  (planning s1000), 0.068 → 0.004 (s20261210), 1.48 → 0.015 (coding guard), 0.167 → 0.052 (C1 arm), 0.65 → 0.24
  (C6 arm); step times within 0.04 ms of the controls' mean on every fixture (planning +0.01 / +0.02 ms, C1 −0.015, C6 −0.04); 25k and the coding guard inside the control
  spread.
- **Decision: not promoted** (flat; the pageable path does not reach ~0 in the C1 / C6 arm phases; 1.59 GiB of pinned
  host RAM for no measurable gain). The modelled effect of §4 (−0.01 to −0.2 ms per C1 step) is below what three boots
  resolve.

