<!-- status: rejected
conclusion: A verify row is weight-bandwidth-bound on the distinct experts it adds (~116 per row, 0.455 ms floor of 0.78 traced); exact kernel levers reach ~0.75 ms untraced, not the 0.58 break-even; the equal-depth acceptance gap needs its own check. Measured in session M (section 7): O1 and O2 are exact but not faster (O1 fails the microbench, O2 flat at T = 1), so the row-cost line for fixed chains stops.
link: ../../benchmarks/harness/plans/verify-row-kernel-bracket.md
-->
# Why a verify row costs 0.93 ms, and what can make it cheaper (2026-12-11)

CPU-only design study: code, session H raw data and its two `.nsys-rep` captures. No build, container or GPU was used.
Base: `main` `2cee7b35` (session H). Plan: [verify-row-kernel-bracket.md](../../benchmarks/harness/plans/verify-row-kernel-bracket.md).

**Inputs.**
- The session H [report](../../benchmarks/reports/session-h-20261211.md) and raw data in
  `benchmarks/results/agents/session-h-20261211/`: `/metrics` before/after pairs for every arm, `part3-nsys/N*/families-short.txt`.
- The two captures `part3-nsys/N2.nsys-rep` (`cap:2`) and `N7.nsys-rep` (`cap:7`), kept locally and gitignored. They
  were exported with `nsys export --type sqlite` to `/tmp/vrc/` and read with the queries in the appendix. Both are
  4 s windows of greedy planning (N2: 239 steps, 3.04 rows; N7: 195 steps, 8.01 rows).
- `native/moe.cu`, `native/moe_types.cuh`, `native/hop.cu`, `src/moe.rs`, [kernel roofline r73](kernel-roofline-r73-2026-12-07.md),
  [expert epilogue](expert-epilogue-2026-12-07.md), [fetch hiding](fetch-hiding-2026-12-06.md),
  [C1 launch removal](c1-launch-removal-2026-12-08.md), the [vLLM planning reference](../../benchmarks/reports/vllm-planning-reference-20261211.md)
  with its raw `prom-*.txt`, [session C](../../benchmarks/reports/session-c-20261210.md), the B2 trace boot log
  `benchmarks/results/agents/app-planning-20261210/app/trace.server.log.gz`, and the recipe README
  `/mnt/models/dsv41-flash-exl3/recipe/README.md` (read-only).

**Units.**
- "Traced" = the nsys pair: Δ step +3.86 ms for +4.97 rows, so **0.78 ms per row**.
- "Untraced" = the session H fixed-chain fit: **0.93 ms per row** at T = 0 and 1.00–1.02 ms at T = 1.
- The nsys window sits ~3.7k tokens into the run, while the fit averages whole runs, so the shares below are taken
  from the traced pair and applied to the untraced row.
- Per-GPU figures are the mean of the two cards. Both cards run their expert halves at the same time, so the step
  follows the per-GPU time, not the sum.
- DRAM peak: 1,702 GB/s (copy probe, roofline note). The EXL3 expert kernel measured 1.42 TB/s standalone (round 31).

## 0. Answers in brief

1. **The kernel already batches rows per expert. The row cost comes from bytes.**
   - The decode expert pass is a grouped GEMM: one job per (expert, up to 16 rows). The 3-bit trellis is decoded once
     per weight tile per CTA and fed as the B operand of `m16n8k16` MMAs that cover all rows of the job.
   - So the dequant runs per expert, not per row. A new row costs almost nothing unless it adds a new expert.
   - It usually does: **+116 distinct (layer, expert) passes per step per row** (2.9 of the row's 6 routes per layer are
     new). That is 13.3 MB each, **0.455 ms per row at copy peak** for the expert weights alone (0.47 at T = 1).
   - The measured expert family is 0.531 ms per row (86 % of copy peak on the marginal bytes).
2. **Decomposition of the traced 0.78 ms per row** (§2):

   | Part | ms per row |
   |---|---:|
   | Expert weight floor | 0.455 |
   | Expert kernel efficiency gap (wave tails, per-launch cost, late-pass launches) | 0.076 |
   | Hop pushes | 0.059 |
   | Dense split-K `mx_sum` | 0.038 |
   | Expert epilogues and descriptors | 0.027 |
   | `mx_project` | 0.020 |
   | Router and HC dots | 0.016 |
   | Attention and indexer | 0.018 |
   | Idle: fetch stalls and GPU imbalance | ~0.06 |

   - The 3-bit dequant adds nothing per row.
   - `mx_project` is flat with rows (+0.5 µs per launch): weight-bound, not launch-bound. The "dense +0.37 ms" of
     session H is mostly its split-K reduce `mx_sum` (300 launches per step, 1.5 → 2.1 µs) plus the router dots.
3. **vLLM's slope is not measured.** vLLM always verifies 6 rows, so "flatter slope" is one point (17.3 ms at 6 rows,
   against 18.35 ms on our line).
   - Per GPU, its TP2 layout reads the same expert bytes per row as our parity split.
   - What can make its slope flatter:
     - host-plan experts computed by the CPU pool, which removes their bytes from the GPUs (an output-class change;
       rejected for White Whale in the ledger);
     - no expert upload on the critical path;
     - a flat, persistent, fused MoE kernel;
     - balanced TP halves instead of parity imbalance.
   - Each of the last three is worth ≤ 0.05 ms per row.
4. **Exact levers total ~0.15–0.2 ms per row** (§4), which takes the untraced row to **~0.75 ms**. That is not the
   0.58 ms break-even of `cap:5`.
   - They still pay through the production gate: −0.6 to −0.9 ms per step at P (4.4 rows) if all land, about +4–5 %.
   - **Top two:** a flat (persistent) expert grid (−0.04 ms per row and −0.25 ms per step of fixed cost), and the
     fetch-miss path (−0.03 to −0.05 ms per row and −0.1 to −0.3 per step).
5. **Equal-depth acceptance gap** (2.35 vs 2.51 at T = 0, 1.94–1.99 vs 2.17–2.19 at T = 1):
   - The counters are comparable. vLLM's `gen = drafts + accepted` exactly, so its "accepted" excludes the bonus
     token, as ours does. The pack has no `generation_config.json`, so vLLM added no top-p.
   - The fixed-depth comparison has never been made at equal draft width: session H's `cap:5` truncates a width-9
     draft of a head trained at width 7, and the DSpark block is non-causal.
   - The released head with spec sampling at k = 5 was never run on White Whale (session C's `rel5` T = 1 had
     sampling off and the gate on), and `WW_SPEC_SAMPLING_DRAFT_TEMP` was never measured.
   - Cheapest check: two boots, `WW_DRAFTER=released WW_SPEC_K=5` and `code` with `WW_SPEC_K_SOLO=5`, both with
     `cap:5`, plus runtime `DRAFT_TEMP` flips and two seeds (§5).

## 1. How the decode expert pass scales with rows

**Mechanism (code).**

- **Shapes:**
  - 384 routed experts, top-6 (`src/moe.rs:46-47`);
  - per expert three EXL3 3-bit projections: `TRELLIS = 5120·2304·3/8` = 4,423,680 B each, plus fp16 Hadamard scales;
  - `EXPERT = 13,315,584 B` (`native/moe.cu:28-30`; equal to the nsys expert copy size).
- **Expert parallel by parity:**
  - each GPU owns the even or the odd experts of a layer (`on_primary`, `src/moe.rs:4115`);
  - roles are swapped per layer (`primary_has` / `parities`, `src/moe.rs:4141-4156`);
  - each GPU computes **whole experts** (gate/up grid.x = 2304/64 = 36, down 5120/64 = 80 in the captures).
- **Jobs:**
  - `build_decode_descriptors_fast` (`native/moe.cu:1582`) groups the device's routes by expert into `Job{expert, begin, count}`
    (`native/moe_types.cuh:2-5`), at most 16 rows per job;
  - with `WW_EXPERT_GRID_FIT=1` (production) grid.y = the exact job count. In the captures grid.y varies 1–30 and
    `expert_grid_blocks_launched == _needed` in `/metrics`.
- **Kernel `project_tile`** (`native/moe.cu:99-171`):
  - one CTA = 4 warps × 16 output columns × one K split (splits = 8: grid.z 16 for the paired gate/up, 8 for down);
  - per k-tile each lane loads its 24-bit trellis window once and decodes 8 states into two MMA B registers
    (`decode_pair`);
  - it then issues **two `mma.m16n8k16` per k-tile whatever the row count**. The A operand holds the job's rows 0–15,
    zero-padded.
  - So weight bytes and dequant work are per (expert, CTA), and the row count only changes A loads and partial stores.
- **Epilogues per pass** (5 launches: `rotate_input`, `project<Gate,paired>`, `prepare_down`, `project<Down>`,
  `rotate_output`, `native/moe.cu:677`): grid.y = rows × 6, so these scale with rows but are L2-sized.

**Distinct experts per row (counters).** `expert_cache.hits + misses` per step, from the `/metrics` before/after pairs:

| Arm (run) | Rows / step | Distinct (layer, expert) per step | Fills / step | Source |
|---|---:|---:|---:|---|
| K2 greedy | 3.154 | 594.2 | 5.18 | `part1/K2/metrics-greedy-*.json` |
| K3 greedy | 4.167 | 725.2 | 6.62 | `part1/K3/` |
| K5 greedy | 6.167 | 955.1 | 8.90 | `part2/K5/` |
| K7 greedy | 8.140 | 1,155.5 | 11.01 | `part1/K7/` |
| P / K5, T = 1, seed 1000 | 3.884 / 6.038 | 684.2 / 941.4 | 5.14 / 8.16 | `part2/{P,K5}/metrics-p1-s1000-*` |
| P / K5, T = 1, seed 20261210 | 3.953 / 6.042 | 687.7 / 940.8 | 6.13 / 7.90 | `part2/{P,K5}/metrics-p1-s20261210-*` |
| N2 / N7 (nsys, Σ grid.y of gate/up launches, both GPUs) | 3.04 / 8.01 | 568 / 1,147 | 5.98 / 11.84 | appendix, query A |

- **Slope:**
  - 112.6 distinct per row (greedy K2 → K7);
  - 119.4 / 121.1 per row at T = 1 (P → K5);
  - 116.4 per row in the nsys grids.
- **Per layer:** 2.8–3.0 of a row's 6 routes add an expert the other rows did not pick; the other ~50 % share one.
- **Experts per GPU per layer:** 6.9 at 3 rows and 13.4 at 8 rows; the most per launch was 30.

**Roofline of the +5 rows.**
- Per GPU: +289.4 jobs per step (N2 284.1 → N7 573.4) × 13,315,584 B = 3.853 GB.
- That is **2.264 ms at 1,702 GB/s** and 2.71 ms at the 1.42 TB/s standalone kernel peak.
- Measured: **+2.642 ms** (`project` family, mean of the two GPUs, `families-short.txt`), i.e. 1.46 TB/s on the
  marginal bytes, 86 % of copy peak.

**Time per launch against jobs** (query B: medians in µs, per device; N2 / N7 at the same job count):

| Jobs | 4 | 8 | 10 | 12 | 14 | 16 | 20 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gate/up | 32.9 / 32.9 | 55.0 / 56.3 | 62.7 / 64.4 | 76.9 / 79.3 | 84.7 / 87.6 | – / 101.9 | – / 125.3 | – / 147.7 |
| down | 18.3 / 18.2 | 29.5 / 30.9 | 33.7 / 34.8 | 40.6 / 41.9 | 45.1 / 45.8 | – / 52.4 | – / 63.6 | – / 75.4 |

- **Least-squares fit:**
  - gate/up = 5.3–7.8 µs + **5.7–5.9 µs per job** (weight floor 5.2 at copy peak);
  - down = 4.6–6.1 µs + **2.9–3.0 µs per job** (floor 2.6).
- **Rows at a fixed job count cost +1–3 µs per launch** (N2 vs N7 columns): ~0.025 ms per row in all.
- **Steps every ~4 jobs:**
  - gate/up 3→4: 20 → 33 µs; 7→8: 44 → 56; 11→12: 69 → 79; 15→16: 92 → 102;
  - down every ~3.5 jobs.
  - These are **wave tails**: one gate/up job is 36 × 16 = 576 CTAs, down 640, against 2,256 resident 128-thread
    CTAs (188 SMs × 12).
  - Between steps a job costs ~4 µs (gate/up); across a step, ~10 µs.

## 2. Decomposition of the +5 rows (traced, per GPU, `cap:2` → `cap:7`)

Per-kernel Δ ms per step (query C, mean of both GPUs; whole-family numbers match `families-short.txt` and
`other-kernels-N2-N7.txt`):

| Item | Δ ms / step | ms / row | What it is | Avoidable? |
|---|---:|---:|---|---|
| Expert weights at copy peak | 2.264 | 0.455 | +289 distinct experts per GPU × 13.3 MB | No (routing; identity) |
| Expert kernel efficiency gap | 0.378 | 0.076 | Wave tails; fixed cost per launch; +2.4 late fetch-split passes per step (~12 µs fixed each); per-row A loads and partial stores (~0.12) | Partly (O1, O2) |
| `hop_push_kernel` | 0.293 | 0.059 | 84 pushes per step, count unchanged, 4.0 → 7.5 µs each: bytes ∝ rows over PCIe P2P (58 GB/s link roofline, r73 note). Shares the link with P2P expert fills: dev1 receives 2.5 → 4.8 full experts per step by peer copy (0.58 → 1.13 ms of link time) | Partly (O3); the bytes are fixed at fp32 |
| `mx_sum` (dense split-K reduce) | 0.191 | 0.038 | 300 launches per step, 1.5 → 2.1 µs | Yes, exact if the order is kept (O4) |
| `mx_project` | 0.101 | 0.020 | 225 launches, +0.5 µs each: weight-bound GEMV, flat in rows | No |
| `stable_dot` (router, HC) | 0.082 | 0.016 | x re-read per output row (weight-stationary variant already live since r77) | Small |
| `prepare_down`, `rotate_input/output`, `build_decode_descriptors_fast` | 0.132 | 0.027 | Expert epilogues; grid.y = rows × 6 | Small (epilogue fusion was rejected, r77: C1 +0.33 ms) |
| Attention (`fast_*`), indexer scoring | 0.090 | 0.018 | Rows of attention | No |
| Sum of busy kernels without `hop_poll` | 3.583 | 0.720 | | |
| `hop_poll_kernel` (spin-wait) | 1.382 | (wait) | The peer's added work seen from the waiting card | – |
| Δ step | 3.86 | 0.776 | | |
| Idle (step − busy) | ~0.28 | ~0.056 | Fetch stalls, GPU imbalance (below) | Partly (O2, O5) |

**The fetch-miss path** (query D; `WW_FETCH_SPLIT=1`, [fetch hiding](fetch-hiding-2026-12-06.md)).
- **A miss costs a full expert copy:**
  - 13.3 MB H2D or peer at 56–57 GB/s = **~235 µs** (`CUPTI_ACTIVITY_KIND_MEMCPY`);
  - fills per step 5.2 → 11.0, i.e. +1.17 per row greedy, +0.85–1.40 at T = 1 (`decode_arena.decode_expert_fills`).
- **Timeline of one late layer** (N7, dev1):
  - `route_topk` ends at +46 µs;
  - the copy is issued at **+94 µs**, after the host reads the routes back and runs its acquire loop;
  - the resident pass ends at +218 µs, and the card **idles until +340 µs**;
  - then a 7-launch late pass runs for one job (~33 µs, of which ~11 µs is weight time).
- **Per step:**

  | | Late passes per step (dev0 / dev1) | Idle before the late pass, ms (dev0 / dev1) | Late-pass chain, ms (dev0 / dev1) |
  |---|---|---|---|
  | N2 | 1.8 / 2.7 | 0.20 / 0.33 | 0.07 / 0.11 |
  | N7 | 4.2 / 5.3 | 0.24 / 0.42 | 0.27 / 0.30 |

  - The median gap falls from 120–128 to 43–63 µs because a longer resident pass hides more of the copy, but the
    number of late passes doubles.
  - Δ on the slower card ≈ +0.28 ms per 5 rows (0.056 ms per row). The late chain is already counted in the families
    above; the idle part is not.

**GPU imbalance** (query E; gate/up launches paired by start time).
- Σ(max − mean) per step: gate/up 0.345 → 0.459 ms, down ≥ 0.133 → 0.137 ms (pairs undercounted).
- Mean |Δ jobs| between the cards 2.9 → 3.9.
- That is **~0.5–0.6 ms per step of fixed cost and +0.02–0.03 ms per row**: parity placement is static (`WW_OWNER_DIV`
  2), and per-layer counts are binomial.

**Why the dense projection grows.**
- `mx_project` itself is flat (15.8 → 16.3 µs mean per launch): weight-bound at every M from 3 to 8.
- What grows is the split-K reduce `mx_sum`: it reads splits × rows × N floats, and as its own launch each one has
  ~1.5 µs of fixed latency.
- So it is not "launch-bound GEMV at small M" but a separate reduce kernel whose bytes scale with M.

## 3. vLLM / vllm-exl3 comparison

Read from `/mnt/models/dsv41-flash-exl3/recipe/README.md` ("Memory: what lives where", "Two ways to run the host
experts", "The MoE kernel"); the kernels live in `recipe/kernels/xmoe*` (`build_xmoe*.py` and the exllamav3 patch).

| Aspect | vLLM recipe (as deployed here: `CPU_EXPERTS=1`, TP2) | White Whale | Effect on the per-row slope |
|---|---|---|---|
| Expert split across the GPUs | TP: each card holds half of every expert's channels and reads half of each distinct expert; all-reduce per layer | EP by parity: whole experts, half of the distinct set per card | **Same mean bytes per card per row.** EP adds imbalance (~0.02–0.03 ms per row, ~0.5 ms per step fixed) |
| Where the weights live | 10,064 VRAM + 512 cache slots per GPU of host experts; 5,296 host-RAM experts computed **on the CPU pool** next to their weights (251.8 GB/s, captured in the decode graph) | 80 GiB slot cache per GPU (12.9k of 15,360 resident); a miss **copies 13.3 MB** before compute (stall ~43–128 µs + a late pass) | vLLM: a share h of each row's new experts costs CPU DRAM time in parallel, not GPU bytes (slope × (1 − h); h is not measured, likely 5–10 %). Its CPU kernel quantizes activations (int8/int16): **output-class change**, and `WW_CPU_EXPERTS` was rejected here (ledger, `experiment-ledger.md:1520`, `:1575-1576`; [report](../../benchmarks/reports/cpu-experts.md): 0–4 of 36 responses identical) |
| Decode MoE kernel | `xmoe` flat scheduler: one block per SM runs gather, gate/up, activation, down, scatter, splitting (expert, column tile, K tile) evenly over the SMs; 128-wide K tiles, swapped MMA operands; `xmoe_bulk` adds a copy warp with bulk copies into 3 stages | 5 launches per pass, grid (tiles, jobs, splits); wave tails every ~4 jobs; fixed ~11 µs per layer | Flat scheduling removes tails and launch gaps: ~0.04 ms per row and ~0.25 ms per step (O1) |
| Launch model | `FULL_DECODE_ONLY` CUDA graphs | Eager, host-paced (~3.8k launches per C1 step; graphs judged not cost-effective, [C1 launch removal](c1-launch-removal-2026-12-08.md)) | Fixed cost, not slope |
| Dequant | Trellis decoded once per tile per block (as ours) | Once per tile per CTA | None |

**Conclusion.**
- The only structural per-row advantage of real size is the CPU host-expert offload, and it is an output-class change
  already rejected here.
- The rest (flat kernel, no miss stall, balance) is ≤ ~0.1 ms per row together.
- vLLM's step at 6 rows (17.3 ms) vs our line (18.35 ms) is −1.05 ms. Whether that is base or slope is unknown until
  vLLM is measured at k = 3 and k = 7 (two boot-only arms, plan §4, optional).

## 4. Options, ranked

Expected values are per verified row at 4–8 rows, untraced (traced × 0.93 / 0.78). "Base" = the fixed per-step gain,
which helps every step including the gate's.

| # | Option | ms / row | Base ms / step | Identity | Size | Measure | Notes |
|---:|---|---:|---:|---|---|---|---|
| **O1** | **Flat (persistent) expert grid:** a grid of `min(work, 2,256)` CTAs loops over (job, column tile, K split) work items in today's order; `project_tile`'s body, splits = 8 and the partial layout unchanged; epilogues stay separate | **0.03–0.05** | **0.2–0.3** (fixed ~11 µs per layer → ~4–5) | **Bit-exact**: only the work → CTA mapping changes, each partial is the same instructions | 2–3 d | Microbench (plan §2) then warm bracket | Same family as `WW_EXPERT_GRID_FIT` (exact, promoted). The r77 epilogue fusion lost because the last-arrival epilogue serialized; this does not fuse |
| **O2** | **Fetch-miss path:** (a) issue the miss copy right after the route read, before the host enqueues the shared expert and the resident pass; (b) run the late pass's ≤ 2 jobs as one launch (build + gate/up + `prepare_down` + down + scatter for ≤ 2 jobs; same per-element order) | **0.03–0.05** | **0.1–0.3** at P (5–6 fills per step) | Bit-exact (weights land in the same slot; arithmetic unchanged) | (a) 1 d, (b) 2 d | Counters `fetch_split_*`, nsys idle-before-late | Upper bound per late layer = the stall (43–128 µs) + ~20 µs of launches |
| O3 | **Pipelined collect:** the peer pushes its per-token sums in 2–4 slices as its jobs finish (the fused hop already has slices: `DeferredFinish`, `native/moe.cu:2461`) | 0.02–0.03 | 0.1 | Bit-exact (same values, earlier) | 2 d | nsys `hop_poll` on the owner | Pushes are at the link roofline, so only latency hides; fp16 wire = output class |
| O4 | **Dense split-K reduce folded into the consumer:** `prepare`, `expand_prepare` or the next `mx_project` sums the partials in today's order (or a cheaper `mx_sum` per projection group) | 0.03–0.04 | 0.2–0.4 (300 launches) | Bit-exact if the sum order per output is kept | 1.5 d | Microbench + bracket | Changing the split count is an output-class change; do not |
| O5 | **EP balance:** per-layer owner share from the measured job counts (`WW_OWNER_DIV`, pinned hot set duplicated on both cards) | 0.02–0.03 | 0.2–0.3 | Bit-exact (placement only; `finish_peer` sums by route position) | 3–5 d | Imbalance query E | Duplicates cost cache slots, so misses rise. Needs its own study (ledger "EP expert balance") |
| O6 | **PDL on the expert/dense chains** (ledger open item) | ~0 | 0.15–0.5 | Bit-exact | 2 d | | Launch counts do not grow with rows |
| O7 | **Mid-forward row drop at the stage boundary (layer 20):** predict from row i−1's layer-20 state that draft i will be rejected and drop rows ≥ i from the experts of layers 20–39 | up to ~0.2 at `cap:5` (half the row cost of the ~75 % of deep rows that fail) | 0 | Greedy text identical (fewer tokens per step); T = 1 still distributed as p (the stop rule never reads the acceptance draw), new text per seed | Research: a learned predictor + device-side row masking, 2–3 weeks | Offline first: dump layer-20 states (GPU) and fit | Rejection is only known after the head. Without a > 90 %-precision predictor it loses accepted tokens. Last |
| O8 | TP experts in decode (vLLM's layout) | 0.02–0.05 | 0.5 (balance) | **Output class** (down partials summed across cards) | > 1 week | | Not proposed |
| O9 | CPU host experts (`WW_CPU_EXPERTS`) | up to 0.05 | – | **Output class**, rejected (ledger) | – | – | Listed for completeness |

**Sum of the exact O1–O5:** ~0.13–0.2 ms per row untraced, so **0.93 → ~0.75–0.8 ms per row**, plus ~0.8–1.4 ms per
step of fixed cost.

**What that buys.**
- `cap:5` at T = 1 needs ≤ 0.58 ms per row at today's acceptance. The exact levers get within ~0.2 ms of that, not to it.
- The expert weight floor alone is 0.455–0.47 ms per row, so a 0.58 ms row would require every other part to fit in
  ~0.12 ms (today ~0.32 traced).
- At P (4.4 rows), all five landing would take −0.6 to −0.9 ms per step from the rows plus the base gains: **~+4–6 % tok/s**,
  likelihood-weighted ~+3 %.
- A cheaper row also moves the gate's optimum deeper: re-sweep the solo threshold once a lever lands (runtime policy on
  `feature/runtime-flags`).

**Recommendation.**
1. **Run the acceptance check (§5) first.** It is the cheapest, and it decides whether the equal-depth gap belongs to
   the head, the draft width or the engine.
2. **Build O1, gated by a model-free microbench.**
3. Then **O2**. Both are exact and dispatch-only (runtime flags like `WW_EXPERT_GRID_FIT`), and both attack the
   expert pass where the bytes are not.
4. O3–O5 only if O1 + O2 land and the plateau rule still allows it (next exact item ≥ 0.3 ms at C1).
5. O7 only as research after everything else.
6. **Close the fixed-chain line:** keep the gate.

**Kill rules.**
- **O1, microbench** (16 random jobs × 1–3 rows, plan §2): marginal time per job (gate/up + down) ≤ 8.05 µs (today
  8.75) **and** fixed cost per layer ≤ 7 µs (today ~11), bit-identical partials. Otherwise stop before integration.
- **O1, bracket:**
  - greedy planning slope ≥ 0.03 ms per row lower **or** P planning T = 1 ≥ +1.5 % on both seeds;
  - identity and guards as in the plan;
  - a C6 404k loss > 0.5 ms kills it.
- **O2:** nsys idle-before-late −50 % **and** P step −0.1 ms on both seeds, fills ≤ 1.05×; otherwise drop.
- **The line as a whole:** if after O1 + O2 the projected row is still > 0.75 ms, stop row-cost work for `cap:5` for good
  and keep only the base gains.

## 5. The equal-depth acceptance gap

**Numbers** (accepted drafts per learned round at a fixed depth of 5):

| | T = 0 | T = 1 |
|---|---:|---:|
| White Whale code head, width 9 truncated to 5 (session H `cap:5`) | 2.351 | 1.94 / 1.99 (seeds 1000 / 20261210) |
| vLLM released head, k = 5 (`prom-plan-*`) | 2.513 | 2.17 / 2.19 |

**Per position.**
- **vLLM** (T = 0): 0.809, 0.617, 0.466, 0.353, 0.267. At T = 1: 0.785, 0.561, 0.386, 0.264, 0.178
  (`results/agents/vllm-planning-20261211/prom-plan-t{0,1-s1000}-{before,after}.txt`).
- **White Whale code head, greedy, ungated width 9** (B2 trace boot, policy `none`, 24,685 learned solo rounds):
  - positions 1–5: 0.782, 0.573, 0.409, 0.291, 0.210 (cumulative 2.27);
  - positions 6–9: 0.151, 0.104, 0.069, 0.041.
  - **Below vLLM at every position, and more so deeper:** 97 %, 93 %, 88 %, 82 %, 79 %.
  - A `cap:5` policy measures 2.351, more than the trace's 2.27, because its rounds restart after full acceptances
    (the round-boundary effect, `confidence_replay.py` header).

**(c) Are the numbers comparable?** Mostly yes.
- **Same counter definition:**
  - vLLM: `generation_tokens = num_drafts + num_accepted_tokens` exactly in both planning runs (95,397 = 27,152 + 68,245;
    80,957 = 25,515 + 55,440), so "accepted" excludes the bonus/recovered token;
  - White Whale's accepted per learned round excludes it as well;
  - lookup rounds (~200 per pass) are excluded on our side, and vLLM has none.
- **Same sampling rule:** vLLM `draft_sample_method: probabilistic` is the min(1, p/q) rule of `WW_SPEC_SAMPLING=1`.
- **No hidden top-p:** the pack has no `generation_config.json` (checked), so vLLM used T alone, as we do.
- **What differs:**
  - the text (greedy numerics differ; at T = 1 the samples differ, and vLLM's per-task range is 2.05–2.40);
  - **the draft width and the head:** vLLM drafts k = 5 with the released head at its trained width; session H's
    `cap:5` keeps the first 5 of a **width-9** draft from the code head (trained at width 7). The DSpark block is
    non-causal, so a cap is not a smaller k (`confidence_replay.py` header): positions 1–5 of a 9-wide block are not
    a 5-wide block;
  - the q row: White Whale samples from "the Markov-biased row" (CONFIGURATION `WW_SPEC_SAMPLING`). Whether vLLM's
    DSpark q includes the same bias is not visible from here.

**(a) Released vs code head at equal depth.** Never measured.
- Session C compared them under the production gate:
  - T = 0: released 5 accepts 2.191 of 3.199 proposed, code (9) 2.283 of 3.417; per proposed position 0.685 vs 0.668;
  - T = 1: released 5 had spec sampling **off** (1.518 / 2.684).
- So "the code head is not worse" holds only for the first ~3 positions the gate keeps.
- The deep positions (4–5) are exactly where the B2 curve falls to 79–82 % of vLLM's.
- Two explanations remain, and the plan separates them:
  - the code fine-tune is weaker on prose at depth;
  - the width-9 block degrades its own first 5 positions.

**(b) `WW_SPEC_SAMPLING_DRAFT_TEMP`.**
- Runtime-switchable (`src/spec_sampling.rs:120`, `/admin/flags`), never measured: session C's 0.7 / 0.5 arms had a
  trigger that did not fire.
- Theory: per position, acceptance = Σ min(p, q).
  - A draft temperature below 1 helps where q is flatter than p.
  - On thinking prose at T = 1, p is broad, so the expected effect is small (±0.05 per round). That is still worth one
    flip each, since it costs no boot.
- `WW_SPEC_SAMPLING_ADAPTIVE_TAU` (also runtime) is the related knob.

**Cheapest GPU check** (plan §3):
- **Boot R5:** `WW_DRAFTER=released WW_SPEC_K=5 WW_SPEC_K_SOLO=0 WW_CONFIDENCE_POLICY_SOLO=cap:5`. This is vLLM's
  configuration: same head, k = 5, always 5.
- **Boot C5:** `WW_DRAFTER=code WW_SPEC_K_SOLO=5 WW_CONFIDENCE_POLICY_SOLO=cap:5`: the code head drafting natively
  at width 5.
- **Each boot:** greedy planning half A, then T = 1 halves A + B at seeds 1000 and 20261210, with `DRAFT_TEMP` 1.0,
  then 0.7 (runtime flips, same boot).
- **Read:** accepted per learned round at depth 5, against session H K5 (2.351 / 1.94–1.99) and vLLM (2.513 / 2.17–2.19).

**Decision.**

| Result | Meaning | Next |
|---|---|---|
| R5 ≥ 2.45 (T = 0) and ≥ 2.12 (T = 1, both seeds) | The engine reproduces vLLM; the gap is the code head or its width | A per-segment head or width choice for prose (boot-only today) |
| C5 ≥ K5 + 0.08 | Width 9 degrades positions 1–5 | Re-test `WW_SPEC_K_SOLO=7` for prose with the gate |
| R5 ≤ 2.05 (T = 1) | The engine drafts or verifies differently from vLLM at equal settings | A CPU diff of drafter logits on a fixed prefix (q row, Markov bias) before any head work |
| `DRAFT_TEMP` 0.7: ≥ +0.05 accepted per round and ≥ +1.5 % tok/s on both seeds | Promote to the profile (runtime) | Otherwise close the item |

## 6. Built: O1 and O2 (2026-12-11, `feature/expert-row-cost`)

Added after the study. Built and CPU-tested only: no GPU run, no measurement. All three flags default off and are
runtime-switchable through `/admin/flags`; the GPU steps are the plan's Parts B and C.

**O1, `WW_EXPERT_FLAT=1` (`native/moe.cu` `project_flat`).**
- **Work items.** `project`'s grid is (tiles, jobs, zs): gate/up 36 × jobs × 16 (576 CTAs per job), down 80 × jobs × 8
  (640). Item w is the block `project` launches at linear index w (x fastest, then the job, then the K split), so
  items map one-to-one onto today's blocks, in the hardware's dispatch order.
- **Body.** `project_tile` became `project_tile_at` with an index provider: `project` passes its `blockIdx`, the flat
  kernel the item. Every stock kernel's SASS is unchanged (`cuobjdump -sass`, 64 of 64 kernels identical); the flat
  kernels use the same 40 registers as `project`, no spills, `__launch_bounds__(128, 12)`.
- **Grid.** capacity = co-resident CTAs (occupancy × SMs, queried per device: 12 × 188 = 2,256). At or below it the
  grid is one CTA per item, as today. Above it each CTA runs per = ceil(items / capacity) items, on
  ceil(items / per) CTAs, with a strided loop: every CTA runs per or per − 1 items.

  | Pass | `project` (waves of CTAs) | Flat (CTAs × items) |
  |---|---|---|
  | gate/up, 3 jobs | 1,728 | 1,728 × 1 |
  | gate/up, 4 jobs | 2,256 + 48 | 1,152 × 2 |
  | gate/up, 8 jobs | 2,256 + 2,256 + 96 | 1,536 × 3 |
  | down, 4 jobs | 2,256 + 304 | 1,280 × 2 |

- **Departure from the §4 row.** The row says "a grid of min(work, 2,256) CTAs". With a strided loop that grid
  reproduces the tail exactly (at 4 jobs, 48 CTAs run a second item while 2,208 idle), so the build sizes the grid
  to balance the rounds instead. The microbench also runs the literal version (`flat_min`) for comparison.
- **What it can and cannot remove.** The number of rounds is the same as `project`'s waves. The gain is the last
  round no longer holding a few CTAs. It pays only if ~half the co-resident CTAs (1,152 at 4 jobs) still saturate
  DRAM; the microbench decides (plan Part B). The fixed cost per launch (ramp-up, drain) is unchanged.
- **Scope.** The target's standalone passes of `ds_moe_run_resident_grid` (waiting and no-wait resident decode,
  fetch-split first and late passes). Not the drafter's MCG passes, the fused epilogues, prompt groups or captured
  graphs.

**O2a, `WW_FETCH_EARLY=1` (with `WW_FETCH_SPLIT=1`).**
- **Why the copy started late.** The fetch copy waits on a fork event recorded on the legacy stream at the call
  (`ds_fetch_copy_h2d`), i.e. after the router, the shared expert and the staging the layer enqueued before its route
  wait; on the peer, after its staging poll. The copy cannot start before those finish, however early the host
  issues it. The peer's acquire also ran only after the primary's acquire, table flush and build.
- **Change.** Each layer records a mark on both devices' legacy streams at its start (`ds_fetch_mark`). A miss whose
  slot is refilled in place copies after the mark (`ds_fetch_copy_h2d_early`); a freshly allocated slot keeps the fork
  at the call (its stream-ordered allocation must precede the copy). Both devices then acquire before either builds.
- **Why it is exact.** Same bytes into the same slots. Each device's cache sees the same acquires in the same order
  (the builds touch no cache state), so stamps, evictions and fills are unchanged. Safety of the earlier start: the
  refilled slot's previous readers are expert passes of earlier layers, all before the mark; this layer's touched
  experts are never evicted; nothing enqueued since the mark reads a slot; refills in place are off inside prompt lanes
  and with `WW_ASYNC_TRANSIENTS`. The last point needs one issuing thread per device, so the flag is inert with
  `WW_HOMES_THREADS=1` or `WW_DECODE_PIPELINE=1` (neither is a production setting).

**O2b, `WW_FETCH_LATE_ONE=1` (with `WW_FETCH_SPLIT=1`).**
- **Change.** A late pass of ≤ 2 jobs and ≤ 32 rows runs as one cooperative launch (`late_one_pass`) instead of 7
  launches (view, builder, rotate_input, gate/up, prepare_down, down, rotate_output). The host builds the descriptors
  the late builder would write from the routes it already read back (`late_one_descriptors`: rows expert-major and
  token-ascending, rank slot or compact index, weight rounded to half, jobs of ≤ 16 rows) and passes them as a kernel
  parameter. Larger late passes, or a device without cooperative launch, keep the 7 launches.
- **Why it is exact.** The five phases call the stock device functions (`rotate_input_at`, `project_tile_at`,
  `prepare_down_row`, `rotate_output_row`) at explicit block indices, separated by grid barriers, so every element is
  computed by the same instructions from the same inputs in the same order. Three differences change no bit: the down
  input sits after the paired gate/up input (the fused path's region) instead of over it; the partial stride is the
  exact row count instead of the late bound; loads of data another CTA stored earlier in the launch go through L2
  (`ld.global.cg`).
- **Occupancy.** 62 registers, 8 CTAs per SM: 1,504 co-resident CTAs, above the widest phase at 2 jobs (down: 1,280).

**Tests.**

| Test | Kind | Covers |
|---|---|---|
| `expert_flat_grid_rule` | CPU (native arithmetic through FFI) | Item ↔ block bijection in linear order; grid rule; per-CTA counts per or per − 1; last round ≥ 90 % of the grid for 1–64 jobs, both projections, capacities 2,256 / 1,880 / 1,504 (the stock grid's last wave falls below 5 %) |
| `late_one_descriptors_match_the_builder` | CPU | Host descriptors = the builder model over the late view (rows, outputs, half weights, slots, jobs), both layouts, every parity; bounds = the native limits |
| `expert_row_cost_flags_switch_at_runtime`, `encodings_match_the_boot_readers` | CPU | Flag parse, runtime read at the boundary, reset to the boot value, refusal text |
| `cuda_expert_flat_matches` | GPU, ignored | Flat vs `project` output words over the grid-fit pass shapes, padded and fitted grids, both decode modes |
| `cuda_fetch_early_late_one_match` | GPU, ignored | Early copies + one-launch late pass (and fallbacks) vs the single pass, flat off and on, both layouts |
| `cuda_expert_grid_fit_matches`, `cuda_fetch_split_matches_single_pass`, `cuda_expert_epilogue_fuse_matches` | GPU, ignored (existing) | The stock paths through the refactored device functions |

## 7. Measured (session M, 2026-12-11)

Added after the GPU session ([report](../../benchmarks/reports/session-m-20261212.md)). Image `white-whale:88e507d`
(main `88e507d3`).

| Lever | Identity | Speed | Verdict |
|---|---|---|---|
| O1 `WW_EXPERT_FLAT` | `cuda_expert_flat_matches`: 40 passes bit-identical; microbench outputs identical | Microbench: flat 11.04 / 11.48 µs per job vs stock 9.47 / 9.60 (bar 8.05); +11 to +20 % per verify-row pass | Rejected in Part B, not bracketed |
| O2a `WW_FETCH_EARLY` | refill race and negative control as designed; racecheck 0 hazards | 92–93 % of misses copy early; planning T = 1 −0.02 ms against the closing control | Rejected |
| O2b `WW_FETCH_LATE_ONE` | bit-identical | 98 % of late passes in one launch; alone worse than both controls on C1 / C6 (+0.5 / +0.8 %) | Rejected |
| O2 combined | every hash equal | slope 0.957 vs 0.884 ms per row (control); C1 / C6 / 25k inside the control spread | Rejected |

- The flat grid's premise fails on this GPU: two items per CTA on ~half the co-resident CTAs do not keep DRAM as
  busy as the stock grid's full waves plus a short tail. The §6 caveat ("pays only if ~half the co-resident CTAs still
  saturate DRAM") is answered: they do not.
- The early copy and the one-launch late pass were active and the step did not move. Inference, untraced (no nsys
  capture in session M): the idle before the late pass (§4) is not on the step's critical path at the production gate.
- The plan's kill rule applies: the untraced row stays at ~0.88–0.93 ms (> 0.75), so no further kernel lever on the
  fixed-chain row cost.

## Appendix: queries (CPU, on the sqlite exports)

```python
# python3 -I; db = sqlite3.connect("/tmp/vrc/N7.sqlite"); names = dict(db.execute("select id,value from StringIds"))
K = db.execute("select start,end,deviceId,shortName,demangledName,gridX,gridY,gridZ "
               "from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
steps = sum(1 for k in K if names[k[3]] == "gather_embed" and k[2] == min(x[2] for x in K))
GU = "void <unnamed>::project<(int)0, (bool)0"   # target gate/up (mcg=false); "(int)1, (bool)0" = down
# A: jobs per step = sum(gridY of GU launches per device) / steps; bytes = jobs * 13315584
# B: group GU/down launch durations by gridY (median) and least-squares t = a + b * jobs
# C: Counter by shortName of (end - start) / 2 / steps for N2 and N7, sorted by the difference
# D: per device, a fetch_split_view preceded in the same layer by another fetch_split_view = a late pass;
#    gap = its start - the previous kernel's end; chain = to the next rotate_output's end.
#    Copies: CUPTI_ACTIVITY_KIND_MEMCPY with bytes = 13315584 (copyKind 1 = H2D, 10 = P2P)
# E: pair each dev0 GU launch with the dev1 GU launch whose start is nearest (< 40 us);
#    imbalance = sum(max(t0, t1) - (t0 + t1) / 2) / steps
```

Counter deltas (§1 table): `(after − before) / Δbatch_steps` for `expert_cache.hits`, `expert_cache.misses`,
`decode_arena.decode_expert_fills` and `draft_proposed`, over each `metrics-*-{before,after}.json` pair.
