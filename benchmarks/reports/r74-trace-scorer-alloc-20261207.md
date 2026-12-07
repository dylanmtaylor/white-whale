# r74: confidence trace replay, multi-row scorer clearance, meminfo 62 MiB allocation (2026-12-07)

GPUs 1 and 2, 02:09–04:13 PST. Production at the start: `ds4-flash-rs:tp2-r73-20261207`, r73 env (C1 404k 22.48 ms per step, C6 `forward_ms` 52.16). Three GPU jobs in order, then a bracket.

## Summary

- **Job 1, confidence trace + replay: GO (conditional on the row-cost model).** Threshold-0 trace boot on an image from `experiment/confidence-trace-replay`. Hashes are identical to production (prime 6/6, C6 18/18, C1 3/3, 25k 2/2), 5,051 attributed lines, no faults.
  - Best policy `survival:0.25/fixed:0.5` (cumulative survival at 0.25 in solo steps, multi-session gate unchanged) predicts **C1 +2.65 %** (282.2 → 289.7), C6 +0.27 % and 25k +0.01 %. This uses the row cost calibrated from this boot against r73 (C1 1.24 ms per row).
  - With the study's default 1.0 ms per row the best is `survival:0.2/fixed:0.5` at +1.47 % (+1.36 % with the study's S_ref): just under the +1.5 % bar. The bar is met for any C1 row cost ≥ 1.05 ms.
- **Job 2, `DS4_DECODE_INDEX_MMA=3`: cleared and promoted.**
  - 7 boots on the production image: 5 light-nsys gates (mode 3 ×3, mode 1 ×2) and 2 `abx` boots with GPU core dumps, the user-triggered core pipe and the fixed watchdog. All clean: no hang, core, fatal line, OOM or Xid change (17 → 17). Capture stops took 5–7 s (GX3's was 38 s).
  - Bracket C / X / C: C1 step 22.51 / 22.51 → **22.23 ms (285.1 tok/s, +1.2 %)**, C6 `forward_ms` 53.40 / 53.04 → **51.68**, 25k inside the controls, hashes identical.
  - Live on `tp2-r73-20261207` (env-only change).
- **Job 3, the ~62 MiB untracked allocation: the default cuBLAS workspace, allocated eagerly by `cublasCreate`.**
  - Where: in the first decode step after boot, `ensure_hc_context` (`DS4_HC_SIDE_STREAM=1`) creates each device's side dense context. `ds_dense_create` → `cublasCreate`.
  - Size: cuBLAS 13.1 allocates a 64 MiB default workspace per handle on this GPU, outside the tracked wrappers. The meminfo overestimate is that minus the 2 MiB granule slack: 65,011,712 bytes.
  - Proof: with `CUBLAS_WORKSPACE_CONFIG=:4096:2` (8 MiB) the overestimate falls to 6,291,456 bytes.
  - It happens once, at boot. Fix noted for the next CPU round.

## Job 1: confidence trace boot and replay

### Setup

- **Branch:** `experiment/confidence-trace-replay` merged with `main` (`6e644cd`) → `a8e638e`.
  - The merge was automatic. `gen_override.py` EXTRA is identical to `main`'s, and `docs/engine.md` keeps both rows.
  - `override.yml` regenerates unchanged.
- **CPU suite:** 281 + 10 passed, 0 failed. Python: 51 unit tests plus 13 replay self-tests.
- **Image:** `ds4-flash-rs:tp2-r73-conftrace-a8e638e` (`sha256:9c71355c…`). Built without `CARGO_TARGET_DIR`; needs `DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff`.
- **Run:** `confidence_trace_boot.sh DS4_IMAGE=… OUT=results/agents/r74-20261207`.
  - Env: production.env (r73) + `DS4_CONFIDENCE_THRESHOLD=0 DS4_CONFIDENCE_TRACE=1 DS4_STEP_TIMING=1 DS4_MOE_STATS=0`, cores and watchdog on.
  - Phases: prime 210 s, C6 404k ×2 rounds, C1 ×2 rounds, 25k ×2 waves.
- **Result:** `T.check` PASS, Xid 17 → 17, 0 fatal lines.

### Trace as recorded (threshold 0)

| Fixture | Steps | Learned / lookup rounds | Proposed / accepted per learned round | Tokens / rows per step | Sessions |
|---|---:|---|---|---|---:|
| prime | 11 | 39 / 21 | 7.05 / 4.51 | 69.3 / 78.3 | 5.45 |
| C6 404k | 516 | 2,447 / 29 | 7.02 / 4.55 | 26.8 / 39.3 | 4.80 |
| C1 404k | 357 | 357 / 0 | 8.94 / 5.45 | 6.45 / 9.94 | 1.00 |
| 25k | 417 | 1,829 / 275 | 7.01 / 2.78 | 43.1 / 67.6 | 5.05 |

### Accepted-length histogram (learned rounds)

| Fixture | 0 (first miss) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | P(miss \| previous missed) | Mean accepted when ≥ 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C6 | **9.7 %** | 8.9 | 9.2 | 7.9 | 7.1 | 7.9 | 10.4 | 38.6 | 0.2 | 0.2 | 27.4 % | 5.04 |
| C1 | **7.6 %** | 5.9 | 9.2 | 4.2 | 6.7 | 12.6 | 12.6 | 14.3 | 0.0 | 26.9 | 22.2 % | 5.89 |
| 25k | **19.0 %** | 18.8 | 17.8 | 12.8 | 8.3 | 4.5 | 3.1 | 15.4 | 0.1 | 0.3 | 28.0 % | 3.43 |

- **Per-position acceptance at C1** (positions 1–9): 0.92, 0.94, 0.89, 0.96, 0.91, 0.81, 0.77, 0.65, 1.00.
- **Mean confidence score per position:** 0.93 falling to 0.71.
- **First-miss rate:** C1 7.6 %, below the study's 15 % threshold for re-tuning the head (3b2). So the trace does not support 3b2.
- **Miss persistence:** a miss after a miss is 22–28 %, against 8–19 % unconditional. This is a modest history signal (3c).

### Policy sweep

- **Cost model calibrated against r73 production**, same fixtures:
  - Production step times as `S_ref`: C1 22.48 ms, C6 61.27 ms (7.22 + 52.16 + 1.89), 25k 61.97 ms.
  - Marginal row cost from this boot's own step times against r73 at the replayed production rows:

    | Fixture | This boot (ms at rows) | r73 production (ms at rows) | Row cost |
    |---|---|---|---:|
    | C1 | 2.90 s / 119 steps = 24.38 at 9.94 | 22.48 at 8.41 | 1.24 ms |
    | C6 | 74.29 at 39.27 | 61.27 at 30.66 | 1.51 ms |
    | 25k | 82.86 at 67.57 | 61.97 at 51.88 | 1.33 ms |

  - These are upper bounds, since trace logging adds host time.
- `--calibrate-from-log` alone (`T.replay-calibrated.txt`) is not usable for the gate:
  - it makes the threshold-0 trace the reference;
  - C1 has no step-timing window, because the line is printed only for ≥ 2 sessions.
  - It ranks the same policies (best `survival:0.2/fixed:0.5`, +1.66 % over production's policy on that base).

Top 5 (reference `fixed:0.4/fixed:0.5` = production; model tok/s = tokens per step / predicted step ms):

| Policy (solo / multi) | C1 tok/s | C1 | C6 | 25k | Rounds cut below accepted (all fixtures) |
|---|---:|---:|---:|---:|---:|
| production `fixed:0.4/fixed:0.5` | 282.2 | — | 412.5 | 672.6 | 748 |
| **`survival:0.25/fixed:0.5`** | **289.7** | **+2.65 %** | +0.27 % (413.6) | +0.01 % (672.7) | 807 |
| `survival:0.2/fixed:0.5` | 289.4 | +2.54 % | +0.22 % (413.4) | +0.01 % | 788 |
| `fixed:0.4+survival:0.2/fixed:0.5+survival:0.2` | 288.8 | +2.32 % | **+1.40 %** (418.3) | **+1.16 %** (680.5) | 871 |
| `fixed:0.55/fixed:0.5` | 287.9 | +1.99 % | +0.36 % (414.0) | +0.01 % | 814 |
| `fixed:0.55/fixed:0.55` | 287.9 | +1.99 % | +1.80 % (419.9) | +2.01 % (686.2) | 1,036 |

- **Sensitivity of the best C1 policy to the C1 row cost:**

  | C1 row cost | 1.0 ms | 1.05 | 1.10 | 1.15 | 1.20 | 1.24 |
  |---|---:|---:|---:|---:|---:|---:|
  | Best C1 gain | +1.47 % | +1.69 % | +1.91 % | +2.14 % | +2.42 % | +2.65 % |

  With the study's original defaults (S_ref 23.03 ms) it is +1.36 %.
- **Exposure.** Survival policies cut below the accepted length in 54–72 of 357 C1 rounds (15–20 %). For those rounds the replay is an approximation, probably conservative (A.2).
- **Sample size.** The C1 fixture is 119 distinct rounds, repeated three times with identical output, so the top of a 60-policy grid carries winner's-curse risk. Stage 2 (A/B) decides.

### Decision

- **GO** under the gate (≥ +1.5 % C1, C6 and 25k ≥ −0.5 %) with the boot-calibrated row cost. It is marginal (+1.47 %) at the study's 1.0 ms.
- **Stage 1** implements `DS4_CONFIDENCE_SURVIVAL_SOLO` (or `_THRESHOLD_SOLO`); stage 2 A/Bs `survival:0.25` and `0.2` in solo steps only.
- **The combined `fixed+survival` on both sides** is the only policy that also predicts a C6 / 25k gain (+1.4 % / +1.2 %). It is worth one arm.
- **Not supported:** re-tuning the head (3b2). The C1 first-miss rate is 7.6 %, below the 15 % threshold.

## Job 2: multi-row indexer scorer (`DS4_DECODE_INDEX_MMA=3`)

### Clearance

- **Setup.**
  - `clear_mode3_hang.sh` now defaults to the production image `tp2-r73-20261207` and the main checkout's harness (production.env r73; mode 1 = production). The old image and worktree are behind `IMG=` / `WT=`.
  - The binary keeps `.symtab`, `.debug_info` and `.debug_line`, so the sidecar can symbolise.
  - Results go to `results/agents/r74-20261207/` (`NAME=r74-20261207`). The schedule is r3-kernels' own: `gate` = prime + a 6 s C6 capture + a 2.5 s C1 capture + a 3 s 25k capture; `abx` = prime, C6 ×2, C1 ×2, 25k ×2.
- **Results.** Every boot had rc 0, `check.py --off --arena2` PASS (hashes and arena v2 counters), hang 0, cores 0, fatal 0, OOM 0, Xid 17.

| Boot | Kind | Mode | Capture stop after the sleep (C6 / C1 / 25k) | MoE OOM retries |
|---|---|---|---|---:|
| H3a | gate | 3 | 7 / 6 / 6 s | 7 |
| H1a | gate | 1 | 7 / 6 / 5 s | 6 |
| H3b | gate | 3 | 7 / 6 / 5 s | 7 |
| H1b | gate | 1 | 7 / 6 / 6 s | 6 |
| H3c | gate | 3 | 7 / 6 / 6 s | 4 |
| HX3a | abx + cores + user core | 3 | — | 7 |
| HX3b | abx + cores + user core | 3 | — | 7 |

- **Conclusion.** The GX3 stall (one 38 s capture stop, then 5 min frozen) did not reproduce.
  - Mode 3 now has 1 stall in 11 boots, and 0 in the 7 boots with symbolised stacks and core capture armed.
  - The stall needed an nsys capture stop, which production never does.
  - Under the fault rule it is cleared: there is no fault to troubleshoot.

### Bracket (production image, production env + `DS4_STEP_TIMING=1`, cores and watchdog on)

| Arm | C1 404k tok/s / step ms | C6 404k tok/s (warm-up / waves) | C6 draft / forward / finish ms | 25k tok/s (warm-up / wave), forward ms | Fills coding / C1 / 25k | Min free MiB GPU1/GPU2 (coding / C1 / 25k) |
|---|---|---|---|---|---|---|
| BC1 | 281.6 / 22.51 | 421.6 (362.9 / 411.9 / 431.2) | 7.77 / 53.40 / 1.89 | 586.1 (622), 50.55 | 10,720 / 962 / 2,651 | 780/866, 3140/2380, 966/692 |
| **BX3** (mode 3) | **285.1 / 22.23** | **438.4** (373.4 / 438.7 / 438.0) | 7.60 / **51.68** / 1.91 | 578.0 (607), 50.74 | 10,662 / 978 / 2,711 | 750/328, 520/414, 520/414 |
| BC2 | 281.6 / 22.51 | 428.6 (367.3 / 427.0 / 430.2) | 7.67 / 53.04 / 1.90 | 578.8 (611), 51.19 | 10,708 / 978 / 2,626 | 848/320, 3092/2362, 868/814 |
| HX3a (mode 3, clearance) | 285.1 / 22.24 | 428.9 | 6.95 / 51.08 / 1.90 | 589.7 (630), 49.86 | 10,736 / 969 / 2,669 | 670/872, 454/536, 454/328 |
| HX3b (mode 3, clearance) | 285.1 / 22.24 | 427.5 | 7.60 / 51.93 / 1.89 | 586.2 (604), 50.91 | 10,758 / 970 / 2,691 | 782/424, 3112/2370, 910/850 |

- **C1:** step −0.28 ms against both controls (identical 22.51). All three mode-3 boots give 22.23–22.24 (+1.2 %).
- **C6:** `forward_ms` −1.72 / −1.36 ms against the controls. The three mode-3 boots give 51.08–51.93. C6 tok/s 438.4 is above both controls (+4.0 / +2.3 %).
- **25k:** 578.0 against 586.1 / 578.8, with `forward_ms` 50.74 between the controls' 50.55 / 51.19. The clearance boots gave 589.7 / 586.2. This is flat (noise band).
- **Fills:** ×0.995 / ×1.008 / ×1.027 against the control mean (≤ ×1.05).
- **VRAM:** floors ≥ 328 MiB, the same order as the controls (BC2 coding 320).
  - The C1-phase floor varied between boots (414–3,140 MiB) in both modes, depending on when the prompt buffers were released.
- **Hashes:** identical everywhere (prime 6/6, C6 18/18, C1 3/3, 25k 2/2).
- **Faults:** none (Xid 17 → 17).

### Promotion

Net win: C1 step and C6 forward are below both controls, nothing is worse, hashes are identical and there were no faults.

- **Set to 3 in:**
  - `benchmarks/harness/production.env` (`override.yml` regenerated);
  - `deploy/profiles/tp2-prefill.yml` (`${DS4_DECODE_INDEX_MMA:-3}`);
  - the model-cli template `dsv41-flash-rust.yml`;
  - `docs/engine.md`.
- **Image:** unchanged, `tp2-r73-20261207`. The flag is already in it.
- **Rollout:** `go run . sync` ×2, `model-cli stop`, `model-cli switch dsv41-flash-rust`.
- **Checks:** env check `DS4_DECODE_INDEX_MMA=3`. Smoke: direct 17×23 = 391, LiteLLM `DeepSeek V4.1 Flash (Rust TP2)` → "Paris".

## Job 3: the ~62 MiB untracked allocation

- **Boot J3.** Production (with mode 3) + `DS4_ALLOC_TRACE=1 DS4_MEMINFO_CACHE_VERIFY=1` + `CUBLAS_LOGINFO_DBG=1` (cuBLAS API log), then one 25k C6 wave.
  - The overestimate recurs exactly: `device=1 new max overestimate 65011712` at 12:08:51.821. It is the only in-step overestimate of the run (final `max_overestimate_bytes` [0, 65011712]), and it also appears in the threshold-0 trace boot T. So it is deterministic.
  - It falls in the first decode step of the boot warm-up (the 24,776-token warm-up prompt, then the first `decode MoE entry` line).
- **The cuBLAS log, from boot to that line:**
  - two `cublasCreate_v2` at boot: the two legacy dense contexts. These ran the prompt-path `cublasGemmEx`.
  - then two more `cublasCreate_v2` **inside the first decode step**, at 12:08:51.802 and 51.820. The overestimate is logged 1.7 ms after the second.
  - These handles never run a GEMM, so a lazy GEMM workspace is excluded.
  - The only `cublasCreate` caller is `ds_dense_create`. The decode-time caller is `Runtime::ensure_hc_context` (`src/runtime.rs`), which creates each device's `DS4_HC_SIDE_STREAM` side context on first use.
- **The Context's own buffers (`Buffer::resize`) use the wrapped `cudaMalloc`, so they are tracked.** The untracked bytes are inside `cublasCreate`.
- **Control J3b** (same, plus `CUBLAS_WORKSPACE_CONFIG=:4096:2`, an 8 MiB workspace pool): `max_overestimate_bytes` [0, **6291456**].
  - The overestimate scales with the cuBLAS workspace setting. Default is 64 MiB, of which 62 is visible (the anchor-to-resync window also contains 2 MiB of tracked charge slack). With 8 MiB, 6 is visible.
  - **Allocator: cuBLAS 13.1's default workspace, allocated eagerly at `cublasCreate`, 64 MiB on this RTX PRO 6000.**
  - Not local-memory growth (the engine's kernels use ≤ 72 B of stack) and not lazy module loading (all embedded device code is ~1.8 MiB).
- **Device 0** also creates a handle in that step. Its anchor was taken after the creation, so no in-step comparison saw it.
- **`DS4_ALLOC_TRACE`** only histograms transient-pool misses (tracked allocations). It shows the warm-up prefill pool misses and nothing at that point, as expected.
- **Fix for the next CPU round (not implemented):**
  1. create the HC side contexts eagerly at runtime init when `DS4_HC_SIDE_STREAM=1`, before the meminfo cache is armed. That takes the warm-up event out of the verify window and restores the full 64 MiB gate margin.
  2. and/or give every dense context an engine-allocated, tracked workspace through `cublasSetWorkspace`. The side context only runs MX kernels, so a tiny workspace (or one shared with the legacy context on the same device) saves ~56–64 MiB per device, i.e. 2 handles × 64 MiB per GPU of cuBLAS workspace today, to the expert cache.
  3. A defensive variant: `meminfo::invalidate()` after any `ds_dense_create`.

## Checks and housekeeping

- **Boots:** 13 in total (T, H3a–H3c, H1a–H1b, HX3a–HX3b, BC1, BX3, BC2, J3, J3b). Xid 17 → 17, no core, no fatal line, no `recovery=exhausted`, no OOM line, no hop timeout or ring stall.
- **Restoration:** production was restored after every session, and the benchmark prefix tier was deleted.
- **Files:** nsys captures (`*.nsys-rep`, `*.sqlite`, gitignored, they embed the env) stay out of git. The results were grepped for the API key: none.
- **Raw:** [results/agents/r74-20261207/](../results/agents/r74-20261207/).
  - Trace: `T.server.log.gz`.
  - Replays: `T.replay*.txt` / `.json`.
  - Clearance and bracket: `runner.log`, `*.meta`, `summary.jsonl`, `bracket-summary.jsonl`, `tbl.py`.
  - Job 3: `J3*`, `job3.sh`.
