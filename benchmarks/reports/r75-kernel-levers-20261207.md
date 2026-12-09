# r75: seven kernel levers and the one-tile re-screen, all promoted (2026-12-07)

GPUs 1 and 2, 04:20–15:55 PST. Production at the start: `ds4-flash-rs:tp2-r73-20261207`, r73 env + `DS4_DECODE_INDEX_MMA=3` (r74: C1 404k 22.23 ms per step, C6 404k `forward_ms` 51.68). Candidate `candidate/r75` (`ff764ea` = `main` + seven reviewed, default-off kernel branches from the [kernel roofline plan](../../docs/notes/kernel-roofline-r73-2026-12-07.md)), plus one test-only commit from this round (`6acdb66`). Image `ds4-flash-rs:tp2-r75-cand-20261207` (`sha256:46601efa…`, flags unset = production behaviour), retagged `tp2-r75-20261207` = `latest`.

## Summary

- **Everything promoted.** `DS4_EXPAND_PREPARE_V2=1 DS4_STABLE_DOT_WS=1 DS4_ROUTE_TOPK_V2=1 DS4_FAST_ATTN_V2=1 DS4_INDEX_SELECT_BATCH=1 DS4_INDEX_SELECT_RADIX=1 DS4_EXPERT_GRID_FIT=1 DS4_QKV_PREP_FUSE=1 DS4_SPLIT_ARGMAX=1 DS4_VERIFY_MX_TILES_UPTO=48` is live on `tp2-r75-20261207`.
- **All together (XALL against its neighbouring control BC5):**
  - C1 404k: **22.31 → 19.52 ms per step, 284.2 → 324.6 tok/s (+14.2 %)**. vLLM: 272.
  - C6 404k: `forward_ms` **51.24 → 41.29**, finish 1.91 → 1.42; tok/s 437.8 → **510.2** (+16.5 %, outside the ±8 % band).
  - 25k C6: 586.9 → **727.4 tok/s** (+23.9 %), `forward_ms` 49.98 → 39.72.
  - Hashes identical in every phase of every boot (prime 6/6, C6 18/18, C1 3/3, 25k 2/2).
  - The arms add up: the sum of the individual `forward_ms` gains is −10.0 ms against −9.95 measured; for C1 the step gains sum to −2.7 ms against −2.79.
- **Identity:** all ten GPU identity tests pass. Two failed on the first run, and both failures were defects in the tests, not in the kernels (§1). They were fixed in `6acdb66`, test code only.
- **Faults:** 39 boots (36 harness boots: 5 poison, 16 bracket, 12 gate, 3 C1-only recaptures, all `check.py` PASS; plus the ncu boot and its 2 aborted attempts), no core, fatal line, `recovery=exhausted`, OOM, hop timeout, ring stall, poison failure or watchdog trigger. Xid stayed at 519 through every boot.
  - The host count went 17 → 519 before any boot. That was 501 Xid 13 lines (misaligned address, GPU 1) from the first `cuda_fast_attn_v2_matches_v1` run, and one Xid 43 from the compute-sanitizer run that diagnosed it (§1).
- **Plateau (§7):** C1 is now within ~8 % of its realistic floor (~18 ms) and host-capped there. C6 `forward_ms` has ~4–5 ms of exact kernel headroom left (~37 ms floor).

## 1. Identity tests (GPU 1, or GPUs 1+2 for the two-device tests; no server)

Raw outputs: `identity.log` (first run, verbatim failures), `identity-rerun.log` (after the test fix), `identity-*.out`.

| Lever | Test (flags) | First run | After `6acdb66` |
|---|---|---|---|
| 1 `DS4_EXPAND_PREPARE_V2` | `cuda_expand_prepare_v2_matches_v1` | 100 cases bit-identical | same |
| 2 `DS4_STABLE_DOT_WS` | `cuda_stable_dot_ws_matches` (launch counter asserted per call) | 570,224 outputs bit-identical | same |
| 2 `DS4_ROUTE_TOPK_V2` | `cuda_route_topk_v2_matches` (launch counter asserted) | 58,896 words bit-identical | same |
| 3 `DS4_FAST_ATTN_V2` | `cuda_fast_attn_v2_matches_v1 --test-threads=1` | **FAILED:** `Error: CUDA reading test output failed with error 716` | 410,317,312 output floats + scratch bytes bit-identical |
| 3 | `cuda_grouped_sparse_fast_matches_per_session`, unset / `DS4_FAST_ATTN_V2=1` | ok / ok | ok / ok |
| 3 | `cuda_tp_head_split_attention_matches_single_gpu` (GPUs 1+2), unset / `=1` | 1,671,168 outputs bit-identical, both | same |
| 4 `DS4_INDEX_SELECT_BATCH` / `_RADIX` | `cuda_index_select_batch_matches`, `cuda_index_select_radix_matches`, `DS4_PREFILL_SAMPLED_TOPK=0` and `1` (`DS4_BATCH_TOPK=1`) | 4/4 ok | same |
| 5 `DS4_EXPERT_GRID_FIT` | `cuda_expert_grid_fit_matches`, `DS4_FAST_BUILD=1` and unset | 20 passes bit-identical, both (grid 6/6 … 25/288) | same |
| 6 `DS4_QKV_PREP_FUSE` | `cuda_qkv_prep_fuse_matches` | **FAILED:** `assertion left == right failed: rows 128 heads 64: window ring` (`src/attention_qkv_prep_tests.rs:221`) | 23,562,240 outputs bit-identical |
| 7 `DS4_SPLIT_ARGMAX` | `cuda_split_argmax_matches_full` (`CUDA_VISIBLE_DEVICES=1,2 DS4_TEST_DEVICE=1 DS4_TEST_PEER=0`; includes the `wrong_tie` negative control) | ok | same |

### Root cause of the two failures (both in the tests)

- **`cuda_qkv_prep_fuse_matches`: a non-injective slot map in the test.**
  - The window-ring case puts row i in slot `(7i + 2) mod (2·rows + 3)`. At 128 rows the ring has 259 = 7 × 37 slots, so rows i and i + 37 share a slot.
  - Which of the two writes lands last is a scheduling accident, and it differs between the old path and the fused one: 12,715 of 133,632 ring words differed.
  - At the other sizes (5 / 15 / 75 / 99 slots) the map is injective, and every other comparison had already passed, including the 128-row q / kv / packed outputs.
  - **Fix:** multiplier 13, coprime with every ring size. Result: 23.6 M outputs bit-identical.
- **`cuda_fast_attn_v2_matches_v1`: an invalid test input faulted v1's own kernel.** This run produced the 501 Xid 13 lines at 04:22:30 on GPU 1 (`attention::test`, pid 1516651).
  - The `odd_cache` session offsets the compressed KV cache base by 1 byte.
  - compute-sanitizer (`attnv2-sanitizer` run, 04:24:27) located the fault: `Invalid __global__ read of size 2 bytes at fast_keys_g+0xb50 … Access to 0x1000e516191 is misaligned`. That is v1's `unpack_value` reading a BF16 rope value at an odd address. That run is the source of the single Xid 43 (channel reset).
  - The engine's compressed rows are 584 bytes from an aligned allocation, i.e. 8-byte aligned (the v2 kernel's own comment: misaligned sources are "never produced by the engine"), so it never produces such an address. v2's scalar fallback, which the case was meant to exercise, uses the same 2-byte loads.
  - **Fix:** offset 2 bytes. That is still not 8- or 16-byte aligned, so the case still takes v2's scalar fallback, which v1 can also read. Result: 410 M floats + scratch bit-identical.
  - **Neither failure was a deliberately faulting negative control.** Both are test defects, fixed in the test. The flags' arms were kept, and the fixed tests are the identity evidence.

## 2. ncu on the production image (roofline §4.6), one C1 and one C6 wave

- **Setup:** `ncu.yml`, `ncu_session.sh`, `ncushim.c`. Raw: `NCU.kernels.txt`, `ncu_agg.py`. The report is `/tmp/r75/ncu/ncu-r75-prod.ncu-repz` and stays out of git.
  - `--profile-from-start off`, with a preloaded shim that calls `cuProfilerStart/Stop` on both primary contexts while `/prefix/ncu.on` exists. Windows: 932 C1 kernels and 918 C6 kernels.
  - `--cache-control none --clock-control none`; `DS4_HOP_FUSION_MODE=event` (same P2P stores, no spinning pollers); `hop_*` excluded.
- **What did not work:**
  - **Attempt 1** (engine as `DS4_RUN_UID`): `ERR_NVGPUCTRPERM`, because `RmProfilingAdminOnly=1`. The engine has to run as root with `SYS_ADMIN`.
  - **Attempt 2** (the doc's sections and stall metrics, 3–5 passes per kernel): failed on the first kernel. Multi-pass kernel replay backs up all device memory (~95 GiB per GPU) plus the device-mapped pinned host pools into system memory.
  - **So only a one-pass metric set was usable:** duration, DRAM read/write, L2 bytes, warps active, issue active, LSU pipe, SM active/elapsed, CTAs, local bytes, DRAM throughput, occupancy limits.
  - Stall reasons, L2 hit rate, sectors per request, bank conflicts and the HMMA pipe (n/a on this GPU) each need ≥ 3 passes and are **not measured**.
- **Rows:** the C6 window had 27 rows per step and the C1 window 2. µs are serialized single-kernel times.

| Phase | Kernel | Grid | µs | DRAM rd MB | L2 MB | L2/DRAM | warps act % | issue act % | LSU % | SM act/elapsed | local ld KB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C6 | `fast_keys_g` | 640×27 | 23.7 | 4.10 | 30.7 | 7.5 | 89 | 36.8 | 39.3 | 0.93 | 0 |
| C6 | `fast_qk_g` | 10×4×27 | 47.0 | 0.01 | 114.3 | — | 61 | **8.1** | 24.5 | 0.92 | 0 |
| C6 | `fast_softmax_g` | 64×27 | 6.3 | 0.01 | 10.7 | — | 77 | 40.7 | 36.1 | 0.75 | 0 |
| C6 | `fast_pv_g` | 8×4×27 | 31.2 | 0.01 | 97.2 | — | 64 | **9.2** | 33.1 | 0.88 | 0 |
| C1 | `fast_qk_g` / `fast_pv_g` | 10×4×2 / 8×4×2 | 10.6 / 9.8 | 0.01 | 8.4 / 7.3 | — | 16–17 | 7.4 / 6.6 | 22–24 | 0.36 / 0.29 | 0 |
| C1 / C6 | `expand_prepare` | 2 / 27 CTAs | 13.4 / 16.8 | 0.02 / 2.2 | 0.9 / 6.6 | | 17 | 10.5 / 8.0 | 11.5 / 8.8 | **0.01 / 0.13** | 0 |
| C6 | `stable_dot` router | 384×7×5 | 27.0 | 3.94 | **101.3** | **25.7** | 93 | 54.8 | 53.4 | 0.93 | 0 |
| C6 | `stable_dot` HC | 24×7×20 | 12.0 | 1.98 | 66.7 | 33.8 | 82 | 30.5 | 34.4 | 0.81 | 0 |
| C1 | `stable_dot` router | 384×1×5 | 6.3 | 3.94 | 12.0 | 3.1 | 78 | 44.3 | 42.9 | 0.73 | 0 |
| C1 / C6 | `route_topk_kernel` | 1 / 4 CTAs | 10.6 / 12.3 | 0.04 | 0.6 / 1.6 | | 4 / 14 | 7.4 / 11.0 | | 0.00 / 0.02 | **42 / 566** |
| C6 | `score_mma_keys` | 790 | 31.6 | 26.7 | 72.7 | 2.7 | 41 | 10.7 | 28.5 | 0.89 | 0 |
| C1/C6 | `sample_threshold` | 8×2 / 8×8 | 16.9 / 17.2 | 0 | 2.3 / 8.6 | | 17 | 17.7 | 44.5 | **0.08 / 0.31** | 0 |
| C1 | `finish_compact_top` / `merge_thresholds` / `chronological_ids` | 2 CTAs | 13.1 / 10.2 / 4.6 | 0 | 0.1–0.2 | | 17 | 20–22 | 55–59 | **0.01** | 0 |
| C1 | `project` gate+up / down | 36×12×16 / 80×12×8 | 37.8 / 21.6 | 44.2 / 22.1 | 49.7 / 25.3 | 1.1 | 81 / 71 | 52 / 47 | 38 / 33 | 0.88 | 0 |
| C6 | `project` gate+up / down | 36×162×16 / 80×162×8 | 251.8 / 138.3 | 341 / 170 | 401 / 207 | 1.2 | 94 / 86 | 58 / 54 | 42 / 38 | 0.99 / 0.98 | 0 |
| C1 | `mx_project` (1 tile) | 40×1×7 / 256×1×1 | 20.5 / 22.1 | 21.0 | 22.8 / 22.4 | 1.1 | 11–12 | 8 | 7 | 0.84–0.87 | 0 |
| C6 | `mx_project` (4 tiles) | 40×4×7 / 256×4×1 | 22.4 / 22.7 | 21.0 | 104 / 99 | **4.7–5.0** | 43–48 | 28–30 | 25–27 | 0.89–0.91 | 0 |
| C1 / C6 | vocabulary head | 1010×1 / 1010×6 | 232.6 / 860.2 | 341 / **1,220** | 375 / 4,465 | 1.1 / 3.7 | 45 / 91 | 11 / 21 | | 0.98 / 0.97 | 0 |
| C6 | drafter head (1 tile) | 1010×1 | 419.1 | 342 | 440 | 1.3 | 45 | 14.7 | 12.9 | 1.00 | 0 |

**What it says:**

- **The attention core is latency-bound.** At 27 rows `fast_qk_g` and `fast_pv_g` issue on only 8–9 % of cycles, with 60 % warps active, and read 100+ MB from L2 per launch: the head groups re-read q and the keys. It is not DRAM-bound (DRAM is 0).
- **`expand_prepare` is pure latency:** 2–27 CTAs, SM active 1–13 %, ~13–17 µs whatever the rows.
- **The router `stable_dot` re-reads x per expert row:** at C6, 101 MB of L2 for 3.9 MB of weight read from DRAM (×26). The model's ~290 MB was for 37 rows; this window had 27.
- **`route_topk` spills:** 42 KB (C1) / 566 KB (C6) of local loads, as predicted.
- **The select kernels fill at most 1–31 % of the SMs** with 2–16 CTAs: latency, not L2.
- **The expert `project` runs at 1.36 TB/s at C6** (DRAM 88 %, SM active 0.99), and 1.17 TB/s at C1. The padded empty CTAs are visible as `sm__ctas_launched` of 93,312 at C6.
- **The 4-tile `mx_project` at C6** reads 5× its DRAM bytes from L2 at 0.93 TB/s. The C6 head reads its 341 MB weight **3.6×** from DRAM: 1.22 GB in 860 µs, at 1.42 TB/s.

## 3. Poison boots (`DS4_DECODE_ARENA_POISON=1`; C6 404k cold prefill + 1 wave, C1 1 wave)

| Boot | Flags | Hashes | Poison checks | Survivors / foreign / disabled | Counters | Faults |
|---|---|---|---:|---|---|---|
| P1256 | 1 + 2 + 5 + 6 | C6 12/12, C1 2/2 | 682,326 | 0 / 0 / 0 | grid fit launched = needed (1,736,604,864) | none |
| P3 | 3 | 12/12, 2/2 | 679,664 | 0 / 0 / 0 | | none |
| P4 | 4 (batch + radix) | 12/12, 2/2 | 669,364 | 0 / 0 / 0 | `index_select_batch` layers 5,288, groups 6,237, jobs 18,259, discarded 0, unbatched 0, radix on | none |
| P7 | 7 | 12/12, 2/2 | 675,387 | 0 / 0 / 0 | `split_argmax_batches` = `steps` = 662, `fallback_sampled` 0 | none |
| PALL | all (XALL) | 12/12, 2/2 | 664,806 | 0 / 0 / 0 | | none |

## 4. Bracket

- **Setup:** candidate image, production env + `DS4_STEP_TIMING=1 DS4_MOE_STATS=0`, a fresh prefix tier, GPU core dumps + the user core pipe, and the hang watchdog. Kind `abx`, one boot per arm, all at 600 W.
- **Samples:** 2 per measured phase (C6 2 waves after a warm-up, C1 2 waves, 25k 1 warm-up + 1 measured wave).
- **Order:** C / X1 / X2 / X3 / C / X4a / X4b / X5 / C / X6 / X7 / XT40 / XT48 / C, then PALL / XALL / C in a second session.
- **Raw:** `runner.log`, `bracket-summary.jsonl`, `*.meta`.

| Boot | Arm | C1 404k tok/s / step ms | C6 404k tok/s (warm-up / waves) | C6 draft / forward / finish ms | 25k tok/s, forward ms | Fills coding / C1 / 25k | Min free MiB GPU1/GPU2 (coding, C1, 25k) |
|---|---|---|---|---|---|---|---|
| BC1 | C | 284.3 / 22.30 | 427.6 (389.3 / 416.7 / 438.5) | 6.75 / 51.19 / 1.90 | 576.7, 50.44 | 10,689 / 979 / 2,684 | 562/852, 3170/2338, 920/1024 |
| BX1 | X1 expand-prepare v2 | 293.8 / **21.57** | 443.7 (394.5 / 446.5 / 440.9) | 6.59 / **50.49** / 1.91 | 593.4, 49.48 | 10,637 / 968 / 2,723 | 986/688, 3644/2398, 992/348 |
| BX2 | X2 stable-dot WS + route-topk v2 | 290.0 / **21.86** | 449.3 (400.1 / 448.5 / 450.1) | 6.63 / **49.82** / 1.91 | 612.1, 48.08 | 10,658 / 971 / 2,681 | 1004/336, 686/162, 686/162 |
| BX3 | X3 attention core v2 | 295.6 / **21.45** | 449.8 (407.1 / 439.6 / 460.1) | 6.66 / **48.05** / 1.93 | 626.3, 46.70 | 10,648 / 959 / 2,700 | 770/902, 3184/2412, 842/714 |
| BC2 | C | 284.7 / 22.27 | 427.9 (393.1 / 418.2 / 437.7) | 6.67 / 51.24 / 1.89 | 587.4, 50.01 | 10,652 / 967 / 2,670 | 920/850, 3138/2378, 570/370 |
| BX4a | X4a select batch | 285.2 / 22.23 | 428.1 (411.3 / 408.1 / 448.2) | 6.70 / **49.70** / 1.88 | 598.4, 48.73 | 10,760 / 966 / 2,627 | 548/904, 3428/2368, 954/912 |
| BX4b | X4b batch + radix | 288.0 / **22.01** | 442.0 (404.0 / 432.6 / 451.4) | 6.67 / **48.96** / 1.91 | 601.0, 48.21 | 10,729 / 968 / 2,709 | 574/850, 3472/2350, 926/920 |
| BX5 | X5 expert grid fit | 285.0 / 22.24 | 434.5 (394.3 / 424.6 / 444.4) | 6.68 / **49.95** / 1.89 | 612.3, 48.22 | 10,624 / 965 / 2,692 | 126/332, 3318/2360, 528/882 |
| BC3 | C | 284.6 / 22.27 | 428.7 (390.3 / 419.0 / 438.4) | 6.69 / 51.09 / 1.92 | 587.3, 49.95 | 10,609 / 970 / 2,681 | 432/532, 3102/2376, 174/866 |
| BX6 | X6 q/kv prep fuse | 289.3 / **21.91** | 429.8 (391.6 / 421.1 / 438.5) | 6.68 / **50.70** / 1.91 | 592.7, 49.66 | 10,727 / 970 / 2,674 | 764/684, 3104/2398, 1012/1008 |
| BX7 | X7 split argmax | 284.9 / 22.25 | 432.1 (393.9 / 425.8 / 438.4) | 6.79 / 51.11 / **1.46** | 592.0, 50.08 | 10,648 / 967 / 2,715 | 830/846, 3082/2418, 392/516 |
| BXT40 | `UPTO=40` | 284.6 / 22.27 | 434.1 (405.1 / 423.9 / 444.3) | 6.69 / 50.32 / 1.89 | 588.6, 49.69 | 10,799 / 970 / 2,707 | 702/604, 1374/552, 1000/552 |
| BXT48 | `UPTO=48` | 284.4 / 22.29 | 433.7 (393.5 / 425.1 / 442.2) | 6.71 / **50.24** / 1.91 | 590.5, 49.37 | 10,603 / 967 / 2,639 | 670/534, 828/312, 828/312 |
| BC4 | C | 284.6 / 22.27 | 427.4 (390.3 / 417.7 / 437.1) | 6.67 / 51.15 / 1.90 | 587.3, 50.03 | 10,667 / 970 / 2,683 | 950/846, 3164/2328, 958/776 |
| BXALL | XALL | **324.6 / 19.52** | **510.2** (469.3 / 496.6 / 523.8) | 6.73 / **41.29** / 1.42 | **727.4**, 39.72 | 10,763 / 973 / 2,710 | 516/696, 3042/2338, 514/764 |
| BC5 | C | 284.2 / 22.31 | 437.8 (391.2 / 437.0 / 438.7) | 6.68 / 51.24 / 1.91 | 586.9, 49.98 | 10,673 / 976 / 2,701 | 680/388, 3716/2420, 964/1042 |

**Controls.**
- C1 22.27–22.31 ms (0.04 ms spread), C6 `forward_ms` 51.09–51.24 (0.15), finish 1.89–1.92, 25k 576.7–587.4.
- BC1 reproduces production (r74: 22.23 / 51.68), so `candidate/r75` is merged.

**Checks.**
- **Hashes:** identical in every boot and phase: prime 6/6, C6 18/18, C1 3/3, 25k 2/2 (`check.py --off --arena2` PASS ×16).
- **Fills:** within ×0.99–1.01 of the control mean.
- **Faults:** none. Xid 519 → 519 on every boot, no core, fatal line or watchdog trigger. MoE OOM retry lines 4–8 per boot in every arm, as in r74.
- **VRAM:** the lowest floors were BX5 coding 126 MiB (GPU 1) and BX2 C1 162 MiB (GPU 2). Floors in this harness move with prompt-buffer release timing: the controls ranged 174–3,716 MiB. The XALL floors (≥ 514 MiB) are inside the controls' range.
- **Feature counters (final `/metrics`):**
  - `index_select_batch` (X4a / X4b): discarded 0, unbatched 0; radix off / on.
  - arena v2 fallbacks: 126 / 181 against the controls' 101–135. Oversize 38 / 41 against 39–41.
  - `expert_grid` (X5): launched = needed = 4,398,538,304. Control: launched / needed = 5.78.
  - `split_argmax_batches` = `split_argmax_steps` = 1,455, `fallback_sampled` 0.

**Short-context (< 16k) sha256 phase:** the harness has no such phase. `decode.sh` / `edit_scaling.py` is fixed at the 25.6k prompt, and `long_decode.py` replays the 404k histories. Not run.
- The rows below the sampled floor (≤ 4,096 and 4,097–8,191 keys, plus a 514-key −1 tail) are covered by `cuda_index_select_batch_matches` / `_radix_matches`, which passed with `DS4_PREFILL_SAMPLED_TOPK` 0 and 1.

## 5. nsys light gates

- **Kind `gate`:** `DS4_NVTX=1`, prime, a 6 s C6 capture 3 s into wave 1, a 2.5 s C1 capture 0.4 s into wave 1, a 3 s 25k capture. Captures are in `/tmp/r75/nsys` (not in git).
- **Pipeline:** `analyze_gate.sh` (export → `nsys_idle_ledger.py --layers --pairs --json` → `nsys_path_families.py`, plus `nsys_phase_shapes.py`), then `cmp_gate.sh`. Every gate boot also passed `check.py` (hashes identical).
- **C1 recaptures (kind `gatec1`):**
  - GX1's C1 capture held no kernel records, and GXALL's C1 capture was empty.
  - GX3-c1 left 5.2 ms of its path unresolved, and GCC / GX1C have 6.9 / 17.4 ms unresolved as well.
  - So the C1 rows below use GC-c1 (fully resolved) as the control. For GX1C they use per-launch busy time, because nearly all of its path is unresolved.
- **The first-step NVTX check:** captures start mid-step, so first steps have 22–40 of 40 layers ranged; the median is 40 everywhere. X7's host numbers come from GX7b, which is fully ranged (40/40/40), and both controls agree (0.71 / 0.73).

Family ms per step on the critical path (traced). Control GC, with GC2 as a second C6 control.

| Lever | Targeted family C6: GC → GX | C1: GC → GX | Per launch | Kernels on the path C6 (C1) | Gate | Verdict |
|---|---|---|---|---|---|---|
| X1 | `expand_prepare` **1.19 → 0.47** | busy 1.08 → 0.41 (GX1C) | 15.75 → **6.3 µs** (C6), 14.2 → **5.4 µs** (C1); residual `prepare_v2` 5.0 µs | 56.94 → 55.80 | ≤ 8 µs ✓; family ≤ 0.6 / ≤ 0.55 ✓ | **promote** |
| X2 | router `stable_dot` **1.45 → 0.44**, `route_topk` **0.45 → 0.09**; all on-path `stable_dot` 2.27 → 1.07 | router 0.49 → 0.11, `route_topk` 0.41 → 0.07, all `stable_dot` 0.69 → 0.42 | router 37.4 → 15.4 µs (g24×5×5 WS); `route_topk` 11.5 → **3.3 µs** (C6), 10.6 → **4.0** (C1) | 56.94 → 54.36 (20.63 → 19.98) | `route_topk` ≤ 5 µs ✓; router+HC `stable_dot` ≤ 0.6 **missed (1.07)**; the C1 HC WS launch moved onto the path (`owner expand` +0.14) | **promote** (family −1.2 / −0.27 ms, step measures below both controls) |
| X3 | attention core **5.57 → 2.24** | **1.66 → 0.82** (GX3C) | `fast_qk_g2` at 10 rows **6.7 µs** (v1 23.3), pv 6.7 (12.5), keys 4.9 (7.9); C6 37 rows qk 19.1, pv 22–26 | 56.94 → 51.79 | ≤ 3.0 / ≤ 0.9 ✓; qk ≤ 10 µs ✓ | **promote** |
| X4b | top-k select **2.86 → 0.69**; score 2.19 → 2.29 (+0.10) | 0.57 → 0.32 | select launches **744 → 57 per C6 step**; `ib_rfinish` 10.3 µs, `ib_rcollect` 15–23 µs | 56.94 → 55.56 | ≤ 1.0 ✓, launches ≥ 10× down ✓ | **promote** (batch + radix; X4a was flat at C1) |
| X5 | expert `project` **18.38 → 16.84** | 5.17 → 5.03 | grid.y 40–50 instead of 228 (C6), 13–15 instead of 60 (C1) | 56.94 → 55.37 | −0.4 ✓ (−1.54) | **promote** |
| X6 | q/kv prep **1.16 → 0.76** | **0.74 → 0.41** | target layers' `normalize_rows` + `transform_heads` + `window_rows` 240 → `normalize_rows_v2` + `qkv_prep` + `window_out_rot` 120 per pass; 3.2 / 3.4 / 4.1 µs (C6) | 56.94 → 56.36 | −0.3 / −0.25 ✓, 240 → 120 ✓ | **promote** |
| X7 | head wire **gone**: ≥ 2 MB PtoP per step 17.8 → 16.7 (C6), 4.6 → 3.9 (C1); `interleave` −1 per step; 1 `score_rows` per GPU, 1 `finish_split` per step | | step-tail host (b5) on the path: C6 **0.71 / 0.73 → 0.83 / 0.81**, C1 0.56 → 0.59 / 0.59 (2 samples each) | critical path C6 62.39 / 64.29 → 61.86 / 61.80 | wire gone ✓; tail host ≤ control **missed (+0.10 C6)** | **promote under keep-gains:** C6 `finish_ms` 1.89–1.92 → 1.46 (step −0.35 ms), forward and C1 flat; the +0.10 ms host is inside the 0.2 ms C6 collateral bound |
| XT48 | owner attn `mx_project` **4.90 → 3.58**, shared expert 2.65 → 2.05 | flat (rows < 32) | | 56.94 → 55.03 | ≤ 3.9 ✓; attn flag wait 2.53 → 2.50 (≤ 2.2 **missed**) | **promote** (forward −0.85 to −1.0 against all controls; XT40 −0.77 to −0.92) |

**Notes.**
- **Nothing outside the targeted families got worse** by more than 0.2 ms (C6) or 0.05 ms (C1) in any single-flag gate, except where listed above.
- **GXALL-c6** (148 steps, 40/40 ranged): critical path 62.39 → 40.66 ms, kernels on the path 56.94 → 35.88, every family down.
  - But at XALL speed the 768-token wave is shorter than the capture window: the capture covered the wave's last seconds, where sessions finish. So it is not state-matched with GC and gives no per-family deltas. The bracket is the XALL measure.

## 6. Decisions and rollout

- **Promoted (env defaults):** all ten keys above. The image switches to `tp2-r75-20261207` (code unchanged from the candidate; the merge adds only the test fix).
  - Files: `benchmarks/harness/production.env`, `gen_override.py` (the keys move out of EXTRA; `DS4_INDEX_SELECT_BATCH_MIB` stays experimental), `override.yml` regenerated (153 production / 104 experimental), `deploy/profiles/tp2-prefill.yml`, `docs/engine.md`, and the `~/llm` template.
- **`DS4_VERIFY_MX_TILES_UPTO=48`, not 40:** 48 cleared the ≥ 0.8 ms gate against the lowest control (50.24 ≤ 50.29). 40 was 0.03 short.
- **X4b instead of X4a:** X4a gained only at C6 (C1 −0.04).
- **Rollout:**
  - `go run . sync` ×2, then `model-cli stop` and `model-cli switch dsv41-flash-rust`.
  - Env check: all ten keys set; diff against the qualified BXALL env shows only harness-only keys (core dumps, `STEP_TIMING`, `MOE_STATS`, base-compose defaults).
  - Smoke: direct 17×23 = 391; LiteLLM `DeepSeek V4.1 Flash (Rust TP2)` → "Paris". Xid 519.
- **Merge:** `candidate/r75` is merged into `perf/prefill-round3`.

## 7. Plateau estimate (roofline §2 method)

**After r75, traced family ms on the critical path,** taken as GC + each lever's measured delta (they add, §Summary). Headroom is measured to the roofline's realistic target per family.

| Family | C6 now | C6 left | C1 now | C1 left | Next exact mechanism |
|---|---:|---:|---:|---:|---|
| Attention core | 2.24 | 0.8 | 0.82 | 0.3 | Head-group sharing (one CTA per key tile × row for all 4 groups), then stage B (fused, same softmax order) |
| Owner dense + shared `mx_project` | 4.66 + 2.05 | ~1.0 | 3.3 + 1.4 | 0.3 | Grouped `wq_a` + `wkv` (+ index `wq_b`) launch; `prepare` folded |
| C6 heads (`TokenTiles = 8`) | 1.97 | 0.75 | 0.76 | 0.05 | ncu: the C6 head re-reads its weight 3.6× from DRAM |
| Indexer score | 2.29 | ~0.6 | 0.47 | 0.1 | quad-relay epilogue |
| Indexer top-k select | 0.69 | 0.5 | 0.32 | 0.2 | One group per layer (`_BATCH_MIB` above the arena slice); scorer-fused threshold |
| Drafter experts grouped + expert epilogues | 0.92 + 1.82 | 1.0 | 0.51 + 0.67 | 0.45 | grouped drafter launch; `rotate_input` into `build` |
| Router + HC `stable_dot` | 0.44 + ~0.6 | 0.4 | 0.11 + ~0.3 | 0.15 | R/TB sweep (doc doubt 1); shared-memory shuffle tree |
| `expand_prepare`, q/kv prep, `route_topk`, expert grid | 0.47 / 0.76 / 0.09 / 16.84 | ~0.3 | 0.41 / 0.41 / 0.07 / 5.03 | ~0.3 | at or near their latency floors; the expert pass is at 1.36 TB/s (bytes-bound) |
| **Sum** | | **~5.3** | | **~1.9** | |

- **C1:** step 19.52 ms (324.6 tok/s).
  - Remaining exact kernel headroom: ~1.9 ms traced, ≈ 1.6 ms untraced. That gives a floor of ~17.9 ms (~355 tok/s), the roofline's ~18.0 ms.
  - Host on the C1 path is 1.5–1.9 ms in every gate, i.e. **as large as the kernel headroom left**. That meets the roofline's stopping rule (b), so **C1 is at its kernel plateau within ~8 %**.
  - Below ~18 ms only launch removal helps (3,777 launches per step today, fewer with X4b / X6): graphs / device-side hops (L7).
- **C6:** `forward_ms` 41.29.
  - ~5.3 ms traced (≈ 4.5 untraced) of exact headroom left → ~37 ms (~560 tok/s), versus the roofline's 38 ms realistic floor.
  - **Not at the plateau** by the stopping rule (a): the best remaining item, attention head-group sharing, is worth ~0.7 ms, and the owner dense grouping ~1.0.
  - After that, the C6 ceiling is the expert bytes (16.8 ms traced at 1.36 TB/s).

## 8. Not verified / caveats

- **The ncu numbers are one-pass only:** no stall breakdown, no L2 hit rate. The C1 window had 2 rows (a short verification batch), not the usual 8–10.
- **C1 nsys families for X1 come from per-launch busy time**, because GX1C's ledger left 17.4 ms unresolved. GX3's C1 family comes from GX3C, against GC-c1.
- **X7's step-tail host is +0.10 ms at C6 in 2/2 captures.** The step tail is shorter overall (`finish_ms` −0.44, critical path −0.5 to −2.5 ms), but the host share grew.
- **The WS router launch is 15.4 µs at C6**, against the design's ≤ 12. The R/TB sweep (doc doubt 1) is the next step for X2.
- No essay / needle / quality probe was run. Every lever is bit-exact, and the hashes are identical in all 36 harness boots.
- No ~8k-context hash phase was run (§4).

## Files

Raw: [results/agents/r75-20261207/](../results/agents/r75-20261207/).
- Drivers: `identity.sh`, `ncu_session.sh` + `ncu.yml` + `ncushim.c`, `run_poison.sh`, `run_bracket.sh`, `run_sessionB.sh`, `run_sessionC.sh`, `session.sh`, `arm.sh` (+ kind `gatec1`; nsys captures and cores go to `/tmp/r75`), `check.py`, `analyze_gate.sh`, `cmp_gate.sh`, `nvtx_first_step.py`.
- Outputs: `identity*.log`, `NCU*`, `runner.log`, `bracket-summary.jsonl`, `*.gate.txt` / `*.ledger.txt` per capture, and per-boot `*.meta` / `*.env` / `*.metrics-*.json` / `*.server.log.gz`.
- nsys / ncu captures, sqlite exports and ledgers' JSON: `/tmp/r75/{nsys,ncu}` (not committed; they embed the env).
