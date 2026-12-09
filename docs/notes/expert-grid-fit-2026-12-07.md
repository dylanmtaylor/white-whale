<!-- status: promoted
conclusion: Expert grid fit (`WW_EXPERT_GRID_FIT`); live.
link: ../../benchmarks/reports/r75-kernel-levers-20261207.md
-->
# Expert grid fit (`WW_EXPERT_GRID_FIT`, 2026-12-07)

Kernel-roofline item "expert grid padding" ([kernel-roofline-r73 §1 row 1, §3, §4 rank 6](kernel-roofline-r73-2026-12-07.md)). CPU-only work: no GPU, container or harness was touched. Branch `experiment/expert-grid-fit` from `candidate/r75` (`1118885`). Default off. Built, **not measured**.

## 1. Today's grid

The resident decode expert pass is five launches (`launch_fused`, `native/moe.cu`): `rotate_input`, `project<Gate, paired>` (gate + up), `prepare_down`, `project<Down>`, `rotate_output`. In `candidate/r75`:

- `native/moe.cu:377` / `:379`: `project` grid = `dim3(I/64, n_jobs, 2*splits)` and `dim3(H/64, n_jobs, splits)`. `n_jobs` is `max_jobs` from `ds_moe_run_resident` (`:1392`).
- `src/moe.rs:4348`: `let max_jobs = max_rows;` with `max_rows = batch * K` (`:4347`). Every waiting-path first pass (`:5039` primary, `:5067` peer) and the no-wait passes (`:5912`, `:5934`) launch at that bound.
- `src/moe.rs:5456` `late_rows`: the fetch-split late pass's bound, the layer's routes whose expert was fetched (`:5112`, `:5146`).
- The device builder (`build_decode_descriptors_fast`, `native/moe.cu:1281`) writes `total_jobs` real jobs at `0..total_jobs-1` and fills `total_jobs..max_jobs-1` with count-0 jobs (`:1323`); `project` returns at once on those (`:103`).

So grid.y = `batch × 6`: 222 at C6 (37 rows) for ~46 real jobs, 60 at C1 for ~14 (4.3–4.8×). Each job slot is (2·36 + 80) × 8 = **1,216 CTAs**, so at C6 a pass launches ~214k empty CTAs. Round 31 measured the padding at +2–6 % of the pass; the roofline puts it at −0.5 ms (C6) / −0.2 ms (C1) untraced.

## 2. What the host knows, and the exact count

On the waiting path (production: `WW_RESIDENT_NOWAIT` and `WW_SYNC_FREE` unset) the host reads every layer's routes back **before** the builds (`res_wait` → `routes_from_gpu`), partitions them into `local` / `remote` by `primary_has`, and acquires each device's distinct experts. The builders run after the acquires and the expert passes after the builders. So when the host enqueues a pass it already holds exactly the route set that pass's builder consumes:

| Pass | Builder input | Host route set (`pass_jobs`) |
|---|---|---|
| Single pass, primary | parity `primary_parity` (−1 if not parallel), full table, `skip_missing = skip_cold` | `local` |
| Single pass, peer | parity `peer_code`, staged, full table | `remote` |
| Fetch split, first | same parity, view with fetched experts zeroed, `skip_missing = 1` | part minus fetched experts |
| Fetch split, late | same parity, view with only fetched experts, `skip_missing = 1` | part's fetched experts |

The builder emits, per expert `e` it owns, `ceil(c_e / 16)` jobs, where `c_e` counts every (token, k) pair routed to `e` (0 if `skip_missing` and `e` has no slot in its table/view). The host count is the same formula over the same pairs (`decode_job_count`, `src/moe.rs:5577`; `pass_jobs`, `:5588`):

- **Parity:** the builder's `owner_expert(e, device_div())` and `parities()` give the same split as `primary_has` (`on_primary` with `owner_div` / `owner_invert`), which `local` / `remote` already use.
- **CPU routes:** `local` / `remote` exclude them; the builder skips them via `skip_missing` (`skip_cold = 1` whenever there are CPU routes) because their experts have no slot. Every route of a cold expert is a CPU route, so no expert is half in.
- **Fetch split:** `ds_fetch_split_view` zeroes (first) or keeps only (late) the experts of `plan.mask`; `pass_jobs` filters by `plan.fetched(e) == late`. A whole expert goes to one pass, so the halves' jobs sum to the single pass's.
- **Duplicates:** several tokens on one expert are `c_e` pairs → `ceil(c_e/16)` jobs, as on the device. `routes_from_gpu` keeps one `Route` per packed pair (no dedup), so even a token repeating an expert (not produced by the router) would count the same.

If the host ever counted *more* than the device, the extra blocks would read count-0 padding (still ≤ the bound, still exact). Only a host count below the device count would drop real jobs; the derivation above and the GPU test's `counts[1] == pass_jobs` assertion are what exclude it. The grid is `needed.clamp(1, bound)`.

## 3. Mechanism per pass

| Pass | Mechanism | Covered |
|---|---|---|
| Waiting path, single pass (primary + peer) | (c) exact host count, zero device cost | yes |
| `WW_FETCH_SPLIT=1` first pass (primary + peer, production) | (c) | yes |
| `WW_FETCH_SPLIT=1` late pass (primary + peer) | (c); bound was already `late_rows` | yes |
| No-wait / sync-free (`resident_nowait_layer`, off) | the host has no routes before the launch; the counts mirror arrives after it. Keeps the bound (option (a), today's early exit). Counted against `counts[1]` in the metrics | no |
| Two-home FFN (`WW_HOMES`, off) | keeps the bound (not in scope) | no |
| TP-dense passes | not this launch helper (`mx_project` in `dense.cu`) | n/a |
| Prompt/host-descriptor paths (`launch_ffn`, graph path) | pass `n_jobs` explicitly: host-built descriptors are already exact | unchanged |

Options (b) (device-side grid size) and (d) (tight device bound) are not needed: on every production pass the host has the exact count.

Native change: `launch_fused` takes `grid_jobs` (default = `n_jobs`) and uses it for the two `project` grids only. The row kernels keep `rows`: `rotate_input` strides its paired output by `gridDim.y` and `rows` is the partials' stride, so they must not shrink. New entry point `ds_moe_run_resident_grid(..., grid_jobs)` (`native/moe.cu:1373`) validates `1 ≤ grid_jobs ≤ max_jobs`; `ds_moe_run_resident` forwards with `grid_jobs = max_jobs`, so the default path's launches are unchanged.

## 4. Exactness

- `project` maps `blockIdx.y` → `jobs[blockIdx.y]` directly. No grid-stride loop, no use of `gridDim` anywhere in the kernel, no shared-memory or atomic reduction across blocks or jobs. Each (job, column block, split) writes its own partial rows `split * rows + job.begin + r`.
- Dropping grid.y ≥ `total_jobs` drops only count-0 padding, which returned before any load or store. The partial buffer, `prepare_down`, `rotate_output` and every output word are therefore identical; the launched blocks run the same instructions on the same data.
- The arithmetic (decode, MMA order, split-K reduction in `rotate_output`) is untouched; `project`'s SASS is unchanged (no kernel source change).

## 5. Counters

`/metrics` `decode_moe` (with `WW_STEP_TIMING=1`; 0 otherwise): `expert_grid_fit` (flag), `expert_grid_passes`, `expert_grid_blocks_launched`, `expert_grid_blocks_needed` (`project` CTAs = jobs × 1,216 at 8 splits). Cumulative: divide deltas by the decode steps for a per-step figure. Flag off: launched/needed ≈ 4.3–4.8 on waiting passes; flag on: launched == needed. No-wait passes count launched = bound against the builder's `counts[1]`. Without `WW_STEP_TIMING` and without the flag, `pass_jobs` is not evaluated (no host cost).

## 6. Tests (run here)

- **CPU:** `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 298 + 10 passed, the new GPU test listed as ignored. `python3 -m unittest discover -s tests -p 'test_*.py'`: 38 OK.
  - `expert_grid_fit_counts_match_the_builder`: random router outputs (batch 1, 2, 6, 7, 36, 48; pools of 1, 8, 24 and 384 experts, so single experts carry up to 288 routes = many jobs; distinct and repeated experts per token) through the real `routes_from_gpu`, for parity −1 / 0 / 1 at `div` 2, 3 and inverted 3, with and without slot-less CPU experts, and three random fetch-split plans each. `pass_jobs` must equal the job list of `model_builder_jobs` (a host transcription of the CUDA builder: parity, `skip_missing`, views, 16-row jobs); first + late = single; late ≤ `late_rows`. >1,000 cases. A mutation (ignoring the fetch-split filter) fails it.
  - `expert_grid_fit_grid_rule`: bound without the flag; `clamp(needed, 1, bound)` with it; 1,216 CTAs per job.
- **Mock harness:** `env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>` passes (exit 0, all scenarios). New case `expert-grid-fit`: records every launch grid; `ds_moe_run_resident` launches `project` at grid.y = the bound; `ds_moe_run_resident_grid` at the needed count (5 of 36 for a canned route list incl. a 20-route expert), row kernels at 36, for fused 1 and 2; grid 0, −1 and bound + 1 rejected with no launch.
- **GPU (ignored, not run here):** `cuda_expert_grid_fit_matches`. 20 synthetic experts, batch 1, 6, 36, 48; single pass, parity 0 / 1 staged, fetch-split first and late (late at its `late_rows` bound). Per pass: device `counts[1]` must equal `pass_jobs`; output words of the fitted launch must equal the padded launch's bit for bit (output poisoned before each run).

## 7. A/B plan (GPU owner; r73 protocol, 2-sample cap)

1. **Identity test first** (one inference GPU, no server):
   ```bash
   cd /tmp/ds4-expert-grid
   export CARGO_TARGET_DIR=/tmp/ds4-expert-grid-target CUDA_HOME=/usr/local/cuda \
     WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
   WW_FAST_BUILD=1 cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
     cuda_expert_grid_fit_matches -- --ignored --nocapture
   ```
2. **Image:** `cargo build --release --locked --features recipe-prefill,flashinfer-prefill && docker build -t ds4-flash-rs:tp2-egfit-20261207 .` With the flag unset the image runs today's launches, so C is production on the candidate image.
3. **Bracket C / X / C2**, one boot each, in this order, at 600 W. Each boot: fresh prefix tier, `WW_STEP_TIMING=1 WW_MOE_STATS=0`, then prime; C6 404k `tools/long_decode.py --clients 6 --output 768 --rounds 2`; C1 404k `--clients 1 --rounds 2`; 25k `tools/edit_scaling.py --clients 6 --waves 2 --vary 7`. With r73's `session.sh` / `check.py` copied into a new results directory `$O`:
   ```bash
   W=/tmp/ds4-expert-grid; IMG=ds4-flash-rs:tp2-egfit-20261207
   C="WT=$W,WW_IMAGE=$IMG,WW_STEP_TIMING=1"
   env -u SHELLOPTS bash $O/session.sh "C:abx,$C,$K" "X:abx,$C,WW_EXPERT_GRID_FIT=1,$K" "C2:abx,$C,$K"
   ```
   `$K` is r73's check-token list. Two samples per measured phase, no more. Quote the ±8 % band.
4. **nsys light gate:** one boot of X with `WW_NVTX=1` and `nsys-light.yml` (6 s C6 + 2.5 s C1 capture); `nsys_idle_ledger.py --layers --pairs --json`, then `nsys_path_families.py` on the JSON, and `nsys_phase_shapes.py` for the `project` grid.y distribution. The kernel name is unchanged (`project`), so the family `expert pass project (target)` compares directly with GXB2.

**Gates:**
- **sha256 identity:** `rows[*].sha256` identical in C, X and C2 for prime, C6, C1 and 25k.
- **Counters:** X `expert_grid_blocks_launched == expert_grid_blocks_needed`; C and C2 launched / needed ≈ 4.3–4.8 (waiting passes).
- **nsys** (C6 traced): `expert pass project (target)` on the path **−0.4 ms or more** against GXB2 (18.82 ms); `project` grid.y per launch ≈ the needed jobs (~46 at C6, ~14 at C1), not 222 / 60; nothing else on the path worse by > 0.2 ms (C6) / 0.05 ms (C1).
- **Speed:** C6 `forward_ms` ≤ min(C, C2) − 0.3; C1 flat or better (expected −0.1 to −0.2 ms).
- **Health:** no Xid, core or fatal line; watchdog silent; fills ≤ 1.05×; 25k within the C–C2 band.
- **Promotion:** keep-gains rule.

## 8. REVIEW-CHECKLIST (self-audit)

- [x] Default path unchanged: flag off → `grid_jobs = max_jobs` / `late`, the same five launches with the same grids. `project` source unchanged.
- [x] Only the two `project` grids change; the row kernels keep `rows` (`rotate_input`'s gridDim.y stride, partials stride).
- [x] `ds_moe_run_resident_grid` rejects `grid_jobs ∉ [1, max_jobs]` before any launch.
- [x] Host count is over the same pairs the builder reads (§2), incl. parity, CPU routes, fetch-split views; CPU model test vs a transcription of the builder; GPU test checks `counts[1]` on the device.
- [x] Over-count is safe (reads padding); under-count is the only failure mode and is what the tests target.
- [x] No new device memory, syncs or kernels; no host cost unless the flag or `WW_STEP_TIMING` is on (one sort of ≤ `batch × 6` experts per pass).
- [x] Flag read once (`OnceLock`). Bare key in `gen_override.py` EXTRA; `override.yml` regenerated by the script; `docs/engine.md` row.
- [x] `git diff --cached | grep -n 'sk-'`: no secrets.
- [ ] GPU identity test, A/B and nsys gate: pending (GPU owner).

## 9. Doubts

1. **Size of the gain.** An empty CTA exits after one global load of `jobs[blockIdx.y]`, so the whole gain is the block scheduler's cost for ~214k empty CTAs per C6 pass. Blocks are dispatched x fastest, then y, then z (the split), so within each split slice the padded rows (high y) follow the real jobs: the empty CTAs sit between the slices (16 times in gate+up, 8 in down), not only at the end. Round 31 measured +2–6 % and the roofline estimates −0.5 / −0.2 ms, but neither isolated this tail. The gain may land at the low end.
2. **No-wait path not covered.** If `WW_RESIDENT_NOWAIT` / `WW_SYNC_FREE` ever return to production, the padding returns with them; fixing that needs a device-side count (option (a) is today's behaviour; a persistent-CTA `project` that loops over `counts[1]` would change the job → CTA mapping but still be exact).
3. **Late pass bound is already tighter** (`late_rows`), so the late passes gain less than the first passes.
