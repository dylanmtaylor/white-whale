# Cheaper verify rows and the equal-depth acceptance check (plan, 2026-12-11)

**Status: Parts B and C run in [session M](../../reports/session-m-20261212.md) (2026-12-11): O1 fails Part B, O2 fails Part C, all three flags stay off; the kill rule stops the fixed-chain row-cost line. Earlier: Part A run in [session I](../../reports/session-i-20261211.md) (verdict: engine-side acceptance gap at equal settings; `DRAFT_TEMP` 0.7 closed); O1 and O2 built on `feature/expert-row-cost` (2026-12-11, flags default off, CPU tests only); Parts B and C not run.** Design and numbers: [verify-row-cost note](../../../docs/notes/verify-row-cost-2026-12-11.md).
Inputs: [session H](../../reports/session-h-20261211.md) and the [vLLM planning reference](../../reports/vllm-planning-reference-20261211.md).

**What is known.**
- A verified row costs 0.93 ms untraced (T = 0) and 1.00–1.02 ms at T = 1.
- Traced, it is 0.78 ms, of which **0.455 ms is the weight floor** of the ~116 distinct experts it adds per step.
- The exact levers are worth ~0.15–0.2 ms per row. They cannot reach the 0.58 ms break-even of `cap:5`, but they pay
  through the production gate.
- The equal-depth acceptance gap (code head 1.94–1.99 vs vLLM 2.17–2.19 at depth 5, T = 1) has never been measured at
  equal draft width.

**Order.**
1. Part A, the acceptance check: no build, two boots.
2. Part B, the O1 microbench: model-free, one card.
3. Part C, the O1 / O2 warm bracket. Runs only after B passes and the image is built.

**Constraints.**
- **One GPU job at a time:** `WW_GPU_LOCK`. Never run beside a CPU build (oomd, 2026-12-09).
- **`env -u SHELLOPTS bash`** for every script.
- **Every command below finishes in < 10 min.** A full planning pass at T = 1 takes 8–11 min (session H), so every
  T = 1 run is a **half set**:
  - half A = `plan-configurator-state,plan-rust-async` (P seed 1000: 79 + 82 s; seed 20261210: 165 + 110 s);
  - half B = `plan-fastapi-review,plan-dashboard-spec` (122 + 133 s; 191 + 153 s).
- **Two samples per T = 1 measurement:** the seed bases 1000 and 20261210. A sample is halves A + B at one seed; the
  two seeds are the two samples.
- **Greedy:** one half-A pass per arm is the identity gate (the planning hash per task is deterministic).

## Part A: equal-depth acceptance (two boots, runtime flips)

**Why.**
- Session H's `cap:5` keeps the first 5 of a width-9 draft from the code head (trained at width 7). The DSpark block is
  non-causal, so that is not a k = 5 draft.
- vLLM drafts k = 5 with the released head.
- The released head with spec sampling at a fixed depth of 5 was never run here, and `WW_SPEC_SAMPLING_DRAFT_TEMP`
  was never measured.

**Boots.** Image = production (`white-whale:79e7cbe` or the current production tag); `production.env` + harness pins;
policy solo side `cap:5` so every learned round keeps 5:

| Boot | `BOOT_ENV` | Comparable to |
|---|---|---|
| R5 | `WW_DRAFTER=released WW_SPEC_K=5 WW_SPEC_K_SOLO=0 WW_CONFIDENCE_POLICY_SOLO=cap:5` | vLLM (same head, k = 5, always 5) |
| C5 | `WW_SPEC_K_SOLO=5 WW_CONFIDENCE_POLICY_SOLO=cap:5` (code head, drafting at width 5) | session H K5 (code head, width 9 → cap 5) |

- If `feature/runtime-flags` has made the policy runtime-switchable by then, C5 can also flip `cap:5` off and on.
  `WW_SPEC_K_SOLO` and `WW_DRAFTER` stay boot-only.

**Commands per boot.**
- Boot and hold:
  `STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=needle BOOT_ENV="…" WW_IMAGE=… env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C`.
  The boot takes ~80 s; the needle phase is the health check.
- Then, against the held engine (`$B` = base URL):
  - **Each run** is one `app_build.py` command:
    - `python3 tools/app_build.py --tasks <half> [--temperature 1 --seed-base <s>] --log-cmd "docker logs -t white-whale-bench --since {since}" > <out>.jsonl`;
    - one `/metrics` snapshot before and after each run (`curl -s -H "Authorization: Bearer $KEY" $B/metrics`).
  - **Flips:** `curl -s -X POST -H "Authorization: Bearer $KEY" -d '{"WW_SPEC_SAMPLING_DRAFT_TEMP":"0.7"}' $B/admin/flags`,
    then confirm by reading `/admin/flags` back.

| # | Run | `DRAFT_TEMP` | Approx. min |
|---:|---|---|---:|
| 1 | greedy half A (identity: per-task sha equal to the production greedy hashes of those two tasks) | 1 | 4 |
| 2 | T = 1 half A, seed 1000 | 1 | 3 |
| 3 | T = 1 half B, seed 1000 | 1 | 5 |
| 4 | T = 1 half A, seed 20261210 | 1 | 5 |
| 5 | T = 1 half B, seed 20261210 | 1 | 6 |
| 6–9 | runs 2–5 again | 0.7 | 4 × ≤ 6 |
| 10 | `touch <out>/RELEASE` (report + production restore) | | 2 |

**Per boot:** ~45 min. **Both boots:** ~1.6 h.

**Read per run** (`/metrics` deltas):
- accepted / proposed per **learned** round (from `speculative source=` lines or `spec_sampling` counters);
- tokens per step;
- step ms (decode s / `batch_steps`);
- tok/s (decode).

Compare with session H K5 (2.351 at T = 0; 1.949 / 2.009 at T = 1) and vLLM (2.513; 2.17 / 2.19).

**Decision** (the note, §5):

| Condition | Verdict |
|---|---|
| R5 ≥ 2.45 (T = 0) and ≥ 2.12 on both T = 1 seeds | Engine matches vLLM; the gap is the code head or its width. Next: a head or width choice for prose |
| C5 ≥ K5 + 0.08 accepted per round on both seeds | Width 9 hurts positions 1–5 on prose. Next: `WW_SPEC_K_SOLO=7` with the gate on the planning set |
| R5 ≤ 2.05 at T = 1 | An engine-side drafting or verification difference at equal settings. Next: a CPU diff of drafter q rows (Markov bias) on a fixed prefix |
| `DRAFT_TEMP` 0.7 ≥ +0.05 accepted per round **and** ≥ +1.5 % tok/s on both seeds | Candidate for the production profile (runtime flag); otherwise close the item |

**Identity gates.**
- The greedy per-task hashes must equal production's. Greedy commits are drafter-independent (session C: identical
  across three heads); a mismatch is a defect.
- At T = 1 the text changes with the head, the width and the draft temperature. That is expected; there is no T = 1
  identity gate.

**Guards:** none beyond health (needle 2/2, Xid unchanged, no fatal line). Neither boot is a production candidate.

## Part B: O1 microbench (model-free, one card, before any integration)

**What.** A new `benchmarks/micro/verify-row-expert-micro.cu`, patterned on `c1-20261126-expert-micro.cu`
(`#include "moe.cu"`, random trellis pattern, 30+ distinct weight copies rotating so every launch reads from DRAM).

| Item | Value |
|---|---|
| Kernels | Today's `project<Gate,false,true,true>` (grid 36 × jobs × 16) + `project<Down,false,false,true>` (80 × jobs × 8) against the flat variant (grid min(work, 2,256), the same `project_tile` body per work item) |
| Job sets | jobs 1–30 with 1–3 rows each, the nsys distribution (§1 of the note): jobs {4, 7, 8, 11, 12, 13, 16, 20, 24}, rows per job from {1, 1, 2, 3} |
| Output | µs per launch (median of 200), marginal µs per job (fit), fixed cost, achieved TB/s on the weight bytes |
| Identity | Byte-for-byte `memcmp` of the fp32 partials of both variants, every set, both cards |
| Copy probe | Device-to-device `cudaMemcpy` of 1 GiB as the 1,702 GB/s reference, same session |

**Built (2026-12-11, `feature/expert-row-cost`; compiled, not run).** `benchmarks/micro/verify-row-expert-micro.cu`:

| Item | As built |
|---|---|
| Weights | 64 distinct expert copies (852 MB) of a hashed trellis pattern; launch i reads experts (i × jobs + j) mod 64, so consecutive launches read disjoint experts (L2 holds ~9) |
| Job sets | `sweep1`–`sweep30`: 1–30 jobs with 1, 1, 2, 3 rows per job (the plan's set, all counts, for the fit); `rows3`, `rows6`, `rows8`, `rows12`, `rows18`: 3 × rows routes per card per layer over (240 + 113 × rows) / 86 jobs (7, 11, 13, 19, 26; the note's measured distinct experts per card per layer), skewed row counts, ≤ 16 per job |
| Variants | `stock` (`project`'s grid), `flat` (the engine's `project_flat` with `flat_grid`: ceil(items / capacity) items per CTA on the fewest CTAs), `flat_min` (grid = min(items, capacity), the literal O1 row: its strided loop reproduces the wave tail; comparison only) |
| Timing | Events around each launch, variants interleaved per repetition, 5 warm-up + 200 timed, median and p10/p90 |
| Identity | `memcmp` of the fp32 partials of `flat` and `flat_min` against `stock`, both projections, every set (outputs poisoned with different bytes before each run) |
| Copy probe | 1 GiB D2D `cudaMemcpy`, median of 5 (bytes copied per second; read + write is 2×) |

**Output** (one `key=value` record per line):

| Record | Fields |
|---|---|
| `device` | `name`, `sms`, `capacity_gu`, `capacity_down` (co-resident CTAs of the two flat kernels: 2,256 expected) |
| `copy_probe` | `gib`, `ms`, `gbps` |
| `identity` | `set`, `variant`, `gu=identical\|DIFFERENT` or `down=…` |
| `launch` | `set`, `jobs`, `rows`, `variant`, `proj=gu\|down`, `us_med`, `us_p10`, `us_p90`, `tbps` (weight bytes / median) |
| `pass` | `set`, `jobs`, `rows`, `variant`, `us_med` (gate/up + down) |
| `fit` | `variant`, `proj=gu\|down\|pass`, `fixed_us`, `per_job_us` (least squares over `sweep1`–`sweep30`) |
| `verdict` | `marginal_us`, `fixed_us` (the `flat` pass fit), `identical`, `-> PASS\|FAIL` against the kill rule below |

Exit status: 0 ran, 2 wrong device, 3 partials differ, 4 degenerate (all-zero) output.

**Run.**
- Production holds both cards, so run inside a stopped-production window: the build session's, or Part C's before its
  boot.
- Build (no GPU needed): `python3 benchmarks/micro/build.py verify-row-expert-micro --output /tmp/vrow-micro`
  (archives `native/` of `feature/expert-row-cost`, force-includes `release_trace.cuh` as `build.rs` does; ~1 min).
- `CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader) /tmp/vrow-micro | tee B-gpu1.txt`,
  then `-i 2` into `B-gpu2.txt`. < 3 min per card (~45k launches).
- Read: `grep -E '^(device|copy_probe|fit|verdict)|DIFFERENT' B-gpu*.txt`; the `rows*` `pass` lines give stock vs flat
  at the verify-row configurations (the Part C expectation per row).
- Before Part C, the ignored GPU identity tests on one card (model-free, ~1 min each):
  `WW_FAST_BUILD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 cargo test --release --locked --features recipe-prefill,flashinfer-prefill <test> -- --ignored --nocapture`
  for `cuda_expert_flat_matches`, `cuda_fetch_early_late_one_match`, and the existing `cuda_expert_grid_fit_matches`,
  `cuda_fetch_split_matches_single_pass`, `cuda_expert_epilogue_fuse_matches` (the refactored `project_tile_at` /
  `rotate_input_at` leave every stock kernel's SASS unchanged: checked with `cuobjdump -sass` on the build host, 64 of
  64 kernels identical).

**Kill rule** (stop before integration unless all three hold):
- flat marginal ≤ 8.05 µs per job for gate/up + down (today 8.6–8.9 from the nsys fit);
- fixed cost per layer ≤ 7 µs (today ~11);
- partials identical on every set.

What to expect from the geometry: `flat` runs the same number of rounds as `project`'s waves (ceil(items / 2,256));
it gains only where `project`'s last wave is nearly empty (4, 8, 12, 16 gate/up jobs: 48, 96, 144, 192 CTAs of 2,256)
and only if ~half the co-resident CTAs (1,152 at 4 jobs) still saturate DRAM. If `flat` ties `stock` within noise at
those steps, O1 fails the bar at this granularity: record it and skip O1 in Part C (O2 stands alone).

## Part C: O1 / O2 warm bracket (after B passes and the image is built)

Both levers are dispatch-only flags, runtime-switchable through `/admin/flags` (built 2026-12-11 on
`feature/expert-row-cost`; default off; CONFIGURATION.md has each one's scope):

| Flag | Name in the arms | Read | `/metrics` `decode_moe` |
|---|---|---|---|
| `WW_EXPERT_FLAT=1` (O1) | X1 | per resident pass (native cell) | `expert_flat`, `expert_flat_launches` (looping launches only: up to 2 per pass, 0 when both projections fit one wave) |
| `WW_FETCH_EARLY=1` (O2a) | X2 | per waiting layer | `fetch_early`, `fetch_early_layers`, `fetch_early_copies` |
| `WW_FETCH_LATE_ONE=1` (O2b) | X3 | per waiting layer | `fetch_late_one`, `fetch_late_one_passes`, `fetch_late_one_fallbacks` |

- O2a and O2b act only with `WW_FETCH_SPLIT=1` (production). O2a's early copies apply to slots refilled in place (the
  steady state of a full cache); freshly allocated slots keep today's fork. Check per arm: `fetch_early_copies` /
  `expert_cache.misses` near 1 on the X2 arms.
- O2b runs late passes of ≤ 2 jobs and ≤ 32 rows as one cooperative launch (`late_one_pass<…>`); larger ones fall
  back. Check: `fetch_late_one_passes / (passes + fallbacks)` (the note expects ≤ 2 jobs in most late passes).
- Fills per step (the O2 gate) are `decode_arena.decode_expert_fills` / `batch_steps`, as in session H.

**Session 1: speed, greedy identity, one boot, warm prime.**
- `STOP_PRODUCTION=1 HOLD=1 PHASES=c1,25k WW_IMAGE=<candidate> env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C X1:WW_EXPERT_FLAT=1 C X12:WW_EXPERT_FLAT=1,WW_FETCH_EARLY=1,WW_FETCH_LATE_ONE=1 C`
- Each phase is < 10 min (c1 404k ~4 min, 25k ~3 min).
- Then, during the hold, for each of the arms C, X1, X12 (flip, then confirm the read-back):
  - greedy half A (identity + slope point at the production gate);
  - T = 1 half A + half B at seed 1000;
  - the same at seed 20261210;
  - order C X1 X12 X1 C for the T = 1 runs at seed 1000, and C X12 C at seed 20261210 (A/B/A brackets).
- Fixed-chain slope: `WW_CONFIDENCE_POLICY_SOLO` is runtime-switchable (runtime flags round 2), so repeat greedy half A
  at `cap:2` and `cap:7` under C and X12 by flips on the held engine:
  `curl -s -X POST -H "Authorization: Bearer $KEY" -d '{"WW_CONFIDENCE_POLICY_SOLO":"cap:2"}' $B/admin/flags`, then
  `cap:7`, then `""` (back to the boot policy); read `/admin/flags` back after each flip.
- Flip commands for the lever arms (same form):
  `-d '{"WW_EXPERT_FLAT":"1"}'` (X1), `-d '{"WW_EXPERT_FLAT":"1","WW_FETCH_EARLY":"1","WW_FETCH_LATE_ONE":"1"}'` (X12),
  `-d '{"WW_EXPERT_FLAT":"","WW_FETCH_EARLY":"","WW_FETCH_LATE_ONE":""}'` (C).

**Session 2: nsys attribution (cold, not a speed number).**
- `verify_rows.sh` mode `n` for `cap:2` and `cap:7` with the X12 flags.
- Rerun the note's appendix queries B (µs per job), D (idle before the late pass) and E (imbalance) on the new
  exports, against N2 / N7. Changes with the flags on:
  - B: the flat projections are `project_flat<(int)0, …>` (gate/up) and `project_flat<(int)1, …>` (down), 1-D grids;
    group by the job count (from the descriptor count or the paired gate/up launch), not by gridY.
  - D: a one-launch late pass has no `fetch_split_view`; it is the `late_one_pass` kernel. Idle before the late pass =
    its start − the previous kernel's end on that device; the late-pass chain is its duration. Stock late passes
    (fallbacks) keep the old pattern.
  - The early copies: `CUPTI_ACTIVITY_KIND_MEMCPY` rows of 13,315,584 bytes; their start relative to the layer's
    `route_topk` end (the note's +94 µs) is the O2a effect; expect it at or before the resident pass's start.

**Gates.**

| Gate | Pass |
|---|---|
| Identity | Greedy planning per-task hashes = production (half A); C1 404k and 25k hashes = the session's control; r82 prompt digests untouched (decode-only levers: checked once on the cold nsys boot) |
| O1 | Fixed-chain slope −0.03 ms per row or more (`cap:2`/`cap:7` fit), **or** P planning T = 1 tok/s ≥ +1.5 % on both seeds |
| O2 | nsys idle before the late pass −50 %; P step −0.1 ms on both seeds; fills per step ≤ 1.05× the control |
| No regression | C1 404k step within ±0.1 ms of C (or better); 25k C6 within the C–C band; Xid unchanged; no fatal line; watchdog silent |

**Guards limited to what the levers touch** (decode expert pass and the fetch path):
- C1 404k (long code chains, ~8 rows);
- 25k C6 (~40 rows, ~46 jobs per card per layer: the flat grid's widest case);
- one C6 404k pass (`PHASES=c6`, ~6 min) on the X12 arm only: a loss > 0.5 ms `forward_ms` kills O1;
- needle 2/2.

Prefill is untouched (the prompt path uses the S8B / recipe expert kernels), so no prime or TTFT gate beyond the
warm prime's recorded time.

**Kill rules.**
- O1 or O2 fails its gate on both seeds: drop that lever (the flag stays default-off, ledger line).
- After O1 + O2, the projected untraced row (slope fit) is still > 0.75 ms: stop the row-cost line for fixed chains;
  keep only the base gains.
- After a lever lands, re-sweep the solo gate threshold (runtime policy), since a cheaper row moves its optimum deeper.

## Optional: vLLM's own slope (two boots, ~25 min each)

- `vllm_reference.sh` with `num_speculative_tokens` 3 and 7 (boot-only), greedy planning half A each.
- This gives vLLM's per-row cost. It tells whether its 17.3 ms at 6 rows is a cheaper base or a flatter slope, which
  today is one point.
- Run it only if Part A shows the engine matches vLLM's acceptance (R5 ≥ 2.12), i.e. when the remaining gap is the
  step alone.
