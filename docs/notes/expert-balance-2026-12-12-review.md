<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/expert-balance (e879ac42 on 544ceb5c), merged with main 70dfce51 as review/expert-balance-rebased (merge ef9bc1e7, fix 5802a2da). Exactness: confirmed in code for the production decode path. The decode combine is per row, not per device: the primary writes each row into its rank slot, the peer's rows cross as fp32 rows (copy or hop push, then scatter_peer or finish_gather), and the finish adds the K slots in rank order. Nothing pre-reduces the peer's rows in decode (WW_PEER_REDUCE and WW_HALF_COLLECT act only on prompt batches of 128 rows and more). Both devices get the same fp32 x and routes and run the same launcher with the same splits; the replica is a Full slot loaded by the same acquire. One fix: WW_EXPERT_BALANCE_BIAS is now idle-only like the switch, since it also moves experts. Main risks before promotion: (1) the bracket cannot see what the replicas cost in VRAM, because its controls also boot with the plan, so it needs a no-plan production control for the 404k guards; (2) the identity test exports neither the fetch split nor the fused hop collect, and runs one session only; (3) the kill rule measures a route share, but the model needs a job share. A decode-only owner swap does not dominate: mirroring the parity rule needs the moved experts on both devices (that is replication), and a role swap would move attention and KV. Cargo (main merge, 2026-12-11): 683 passed, 0 failed + 6 + 14; Python 338 OK (5 skipped) at review, 339 OK (8 skipped) after the merge.
link: expert-balance-2026-12-12.md
-->
# Review: decode expert balance (`WW_BALANCE_PLAN`, `WW_EXPERT_BALANCE`), 2026-12-12

Independent CPU-only review of `feature/expert-balance`, for whoever runs the GPU plan or merges the branch.

- Design: [expert-balance note](expert-balance-2026-12-12.md).
- Plan: [plans/expert-balance.md](../../benchmarks/harness/plans/expert-balance.md).

## 1. Verdict and branches

**MERGE-with-fixes.** The fix is pushed. Exactness holds in code, so no finding blocks the identity test. Findings M1–M3
change how the GPU plan should run (section 6); they do not change the code.

| Branch | Commit | Content |
|---|---|---|
| `feature/expert-balance` | `e879ac42` | Reviewed (base `544ceb5c`) |
| `review/expert-balance-rebased` | merge `ef9bc1e7` | `origin/main` `70dfce51` merged. Conflicts in `runtime_flags/tests.rs` and `gen_override.py` (union of both sides), `FLAGS` resized 69 → 72, `CONFIGURATION.md`, `override.yml` and the notes index regenerated |
| | `5802a2da` | Fix L1 (bias idle-only) |
| `review/expert-balance` | this note | On top of the rebased branch |

## 2. Exactness of moving a decode job between GPUs

**Answer: bit-exact on the production decode path.** The decode combine is a fixed rank-ordered sum over per-row slots.
The peer never sends a partial sum of its own jobs, so moving a job does not regroup any addition.

| Question | Code | Finding |
|---|---|---|
| (a) Where do the peer's rows go? | `forward_resident` (src/moe.rs); `ds_moe_peer_collect`, `ds_moe_peer_collect_fused`, `scatter_peer`, `finish`, `finish_gather` (native/moe.cu) | The primary's chain writes each row into `weighted[token*K + rank]` (builder `dest`, `rotate_output`). The peer's builder numbers its rows sequentially (`staged`, expert-major, token-ascending) into its compact output. Production (`WW_HOP_FUSION=…,collect`) moves those fp32 rows with `hop_push` (integer moves) into the owner's landing, and `scatter_peer` copies each row bit for bit into its rank slot. Without fusion: `cudaMemcpyPeerAsync`, then `scatter_peer` or `finish_gather`. `finish` / `finish_gather` add slots 0..K−1 from `0.f` with `__fadd_rn`, then the shared output, then round to BF16 |
| (a) Any per-token pre-reduce in decode? | `reduce_rows`, `reduce_rows_h`, `ds_moe_peer_reduce*`, `finish_peer` | **None.** The reduce runs only on the prompt path (`stage_copy && rt.target_prefill && batch >= 128 && peer_reduce()`). `WW_HALF_COLLECT=1` (production) affects only those reduced sums, never the decode collect |
| (b) Same fp32 input on both GPUs? | `ds_moe_peer_stage` (fp32 `cudaMemcpyPeerAsync`); residual `expand_prepare*` (`remote[...] = v`, the same `v` as `out[d]`); top-k remote store (the same `(e, w)`) | Yes: x and the packed routes/weights reach the peer as the same fp32 bits. The half-precision staging (`ds_f32_to_half`) belongs to S8B prompt groups only |
| (c) Same kernels and splits? | `ds_moe_run_resident_grid` for both sides; `plan_for` | The same launcher, `splits = 8`, the same `fused` (taken from the primary's `packed_decode`), `mcg = 0`. The epilogue-fusion switch depends on `grid_jobs <= EPI_JOBS` (1024), above any decode grid, so a moved job cannot change a device's kernel family. The grid-fit grid size changes no block's arithmetic. A job (one expert's rows, in token order) is built by the same per-expert builder loop on either device. The only owner/peer difference in the chain is the output destination |
| (c) Fetch split (production) | `FetchPlan`, `split_collect_order` | Movable experts must be resident on both devices (`balance_pass`), so they always run in the first pass on either side. The late pass and its collect order are unchanged |
| (d) Replica bytes and layout | `load_hot_set` replica loop | The same `cache.acquire` writes the same `SlotFormat::Full` layout as the hot set. (Minor: `WW_HOT_VERIFY` does not sample replicas; see L6) |
| Host and device agree on the split | `balance::side_mask`, `side_zero`, `parities` | The mask bit (side 0) is `on primary != swapped` for pass experts and `on_primary(e)` (equal to native `owner_expert(e, div)`, invert included) for the rest. Both builders (`build_decode_descriptors{,_fast}`, also through `fetch_split_build`) read it, and it matches the host's `local` / `remote` split under swapped roles too |

**Conditions:** both cards the same model (the engine already requires it). Layers that run CPU experts, the no-wait
path and drafter layers do not balance. The CPU test `expert_balance_keeps_the_rank_slot_combine` is a host model of
the slot algebra; it does not exercise the native builders. Only the GPU test proves the claim end to end.

## 3. Placement rule, hops, runtime flags

- **When and where:** on the host, after the waiting path's route read-back (`router.scores`) that already exists, and
  before the acquires and builds. The routes hold both devices' experts, so the peer's job count is known without an
  extra sync or hop.
- **Deterministic:** movable experts sort by (jobs descending, expert id), and ties go to the primary (`p − bias <= q`).
  The inputs are the routes, the plan, the pinned residency and the bias, so two runs with the same inputs place the
  same way. (Exactness does not depend on this anyway.)
- **Hop payloads:** the collect push length is `remote.len()` rows on the host, and the peer's builder emits the same
  rows because the mask equals the host split. Capacity is sized for `batch × K` rows on each side. A pass with no peer
  rows (or no primary rows) already happens today (batch 1, all six experts of one parity) and takes the existing
  path. There is no size handshake that could deadlock a poller; a host/device mismatch would corrupt data, not hang.
- **Runtime flag:** the registry enforces `WW_EXPERT_BALANCE` as idle-only (`Outcome::Busy`, tested). It is read per
  layer pass, which is equivalent to once per step because it cannot change while a session is resident. The prompt
  path builds with the parity rule. The mask is armed only inside `forward_resident`, which `forward_dev` enters only
  with `!rt.target_prefill`, and it is disarmed on drop. No CPU test covers this; the GPU test does.

## 4. Findings, ranked

| # | Severity | Where | Finding and failing scenario | Action |
|---|---|---|---|---|
| M1 | Medium | plan §3 | **The bracket cannot measure what the replicas cost.** `WW_BALANCE_PLAN` is boot-only and the controls (C) boot with the plan, so the 404k guards compare B against C with 1 GiB per GPU pinned on both sides. The replicas take LFU slots from cold-plan fills (19.5 % cold routes at 404k), and pinned slots cannot be evicted for scratch recovery at the 404k peak. A C6 404k regression caused by the replicas is invisible in B vs C | Add a no-plan production boot to the same session, with C1 and C6 404k and 25k, against the plan boot's C arm (section 6) |
| M2 | Medium | `tools/test_gpu.sh` balance section; `cuda_expert_balance_identity` (src/model.rs) | **The identity test does not run the production collect path, and runs one session.** The exports lack `WW_FETCH_SPLIT=1`, `WW_HOP_FUSION=staging,tp,collect` (+ `_MODE=flag`, `_TP_RETURN=direct`), `WW_EARLY_STAGING=1` and `WW_DRAFTER=code`, so the test uses the event collect, not `ds_moe_peer_collect_fused` with `split_collect_order`. One request at a time never builds a job whose rows come from two sessions (C3/C6) | Run the test a second time with those exports. Add a two-concurrent-session arm (~2k + ~34k together, ≥ 200 steps). The bracket's `plan1` hash covers the production path only at C1 greedy |
| M3 | Medium | `tools/make_balance_plan.py`, plan §1 kill | **The kill rule measures route share, the model needs job share.** `covered_share` counts routes. The model's f counts jobs, and a hot expert routed by several verify rows in one pass is one job, so route share overstates f exactly for the experts chosen. The stats also come from the seed-1000 fixtures the bracket then measures (in sample) | Apply the kill on the engine's own share, `expert_balance_movable_jobs / (expert_jobs_dev0 + expert_jobs_dev1)`, read after bracket phase 1. Keep the route-share line only as a pre-check |
| L1 | Low (fixed) | src/runtime_flags.rs | `WW_EXPERT_BALANCE_BIAS` changed the placement of a balanced pass but was switchable while busy, against the stated reason for making the switch idle-only ("no session mixes two placements") | Now idle-only. Test and `tools/configuration.toml` note updated |
| L2 | Low | note §4, plan §1 | **Expected value.** 1 GiB per GPU is 80 replicas per device, about 4 per layer, against ~250 hot experts per layer. Covering 10 % of a layer's routes needs its top 4 experts at ~2.5 % each, roughly 10× uniform. The hot-set shape (65 % of experts carry 99.8 % of routes) points to moderate skew, so the 1 GiB point is likely to hit the kill. 2 GiB (8 per layer) is acceptable only if the M1 no-plan control shows C1 and C6 404k flat at 1 GiB, and the 404k headroom has at least 2 GiB of evictable LFU slots per GPU | Record the share; try 2 GiB only under that condition |
| L3 | Low | note §4 (iii) | **A decode-only owner swap does not dominate.** The model's "owner swap" swaps the two job counts per layer, i.e. mirrors the parity rule. A decode-only mirror needs the moved experts resident on the other device: that is replication of the whole layer's hot half (~250 × 12.7 MiB). The VRAM-free variant is a *role* swap (the combine runs on the other device, as `swapped_roles` does for homes). It is exact, but it moves the layer's attention, KV and residual stream, so it cannot be chosen per layer and per step. Both static options reach only the 21 % systematic part, and the in-sample bound is −0.09 ms, below the kill line. Option (i′) is the only exact lever on the 79 % per-step part | None |
| L4 | Info | `forward_dev` gate (`!rt.target_prefill`) | Confirmed: prompt forwards (`target_prefill`) never reach `forward_resident`, so they never read a replica. Rows the scheduler runs as decode or verification steps (e.g. `WW_PREFIX_TURN_STEPS` tails, if they take this path) are balanced. They stay exact by the same argument (per-row slots, no pre-reduce) | None |
| L5 | Low | `harvest_balance_spans`, `ds_balance_span_*` | With `WW_EXPERT_BALANCE_TIMING=1`, an error between a span's begin and its end leaves the span open. Harvest stops at the first open span, so every later span is dropped. Observability only, and only after an error | None now |
| L6 | Low | `load_hot_set` | Replicas are not sampled by `WW_HOT_VERIFY`, so a byte check of the second copy needs the identity test | Optional: sample replicas with the same stride |
| L7 | Low | `make_balance_plan.py` | `replica_device` hard-codes `WW_OWNER_DIV=2` without invert (the engine follows both), so the per-device budget is wrong under other settings. The stats file is dumped only on a record at least 60 s after the last dump, so the final minute is lost unless traffic continues | Document, or read the divisor; let traffic run one more minute before copying |
| L8 | Info | `forward_resident` | Inactive on the no-wait / sync-free paths and on CPU-expert layers. Production uses neither today. If either is enabled later, `expert_balance_passes` stays 0 | None |

Host cost per step: `balance_pass` does at most two `HashMap` lookups per plan expert present, plus a 384-bit mask per
layer and two arms. That is an estimated ≤ 20 µs per step against a 0.1–0.2 ms target; `WW_STEP_TIMING` in the bracket
shows it.

## 5. Tests

| Suite | Result |
|---|---|
| `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (rebased + fix) | cargo test --release --locked --features recipe-prefill,flashinfer-prefill on the main merge (2026-12-11, expert balance + decode graphs on f1568577): 683 passed, 0 failed (119 ignored) + 6 + 14 (1 ignored); ww-top 21 + 39 + 10; Python 339 OK (8 skipped) |
| `python3 -m unittest discover -s tests` | 338 tests OK (5 skipped) |
| `tools/gen_configuration.py --check`, `tools/gen_notes_index.py --check` | clean |

**CPU test quality:**
- `rule_balances_synthetic_loads` is meaningful. It checks optimality against exhaustive search, that fixed experts
  never move, and order independence.
- `side_mask_follows_roles` covers the role swap.
- Plan parsing and its errors are covered.
- `expert_balance_keeps_the_rank_slot_combine` checks the host slot algebra only (see section 2).

**GPU test:** ~2k and ~34k prompts, four arms, ≥ 200 steps, tokens plus both snapshots, moved > 0. Missing: the
production collect flags and concurrency (M2).

## 6. GPU test order

1. **Identity, synthetic plan** (`--synthetic 8`), production stopped:
   - First as documented in `tools/test_gpu.sh`.
   - Again with `WW_FETCH_SPLIT=1 WW_HOP_FUSION=staging,tp,collect WW_HOP_FUSION_MODE=flag WW_HOP_FUSION_TP_RETURN=direct WW_EARLY_STAGING=1` added.
   - If it is added, the two-session arm.
   - Any difference: stop.
2. **Stats boot and plan** (plan §1). Pre-check on route share only.
3. **Plan boot, phase 1** (`plan1` hash on every arm). Read the job share from the counters: kill below ~10 %.
4. **No-plan production boot** in the same session: C1 404k, C6 404k and 25k. These are the replica-cost controls
   for M1.
5. **Plan boot, speed arms** (plan §3 phases 2–6), gated as written. The 404k guards are judged against step 4 as
   well as against the C arm.
