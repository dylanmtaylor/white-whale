# r76: confidence-gate policy, eager side contexts, tracked cuBLAS workspace, one select group per layer (2026-12-07)

GPUs 1 and 2, 16:05–18:40 PST. Production at the start: `ds4-flash-rs:tp2-r75-20261207` with the r75 env (C1 404k 19.52 ms per step, C6 404k `forward_ms` 41.29, 25k 727). Candidate `candidate/r76` (`e97020d` = `main` + `experiment/confidence-gate-policy` + `experiment/eager-side-contexts`), image `ds4-flash-rs:tp2-r76-cand-20261207` (`sha256:cf2c639c…`), retagged `tp2-r76-20261207` = `latest`.

## Summary

- **Live now:** image `tp2-r76-20261207` (HC side dense contexts created at boot, meminfo untracked-creation hook) + `DS4_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2` + `DS4_CUBLAS_WORKSPACE_MIB=8`.
- **(B) Eager side contexts, parts (1)+(3), default-on in the image:**
  - **V0 verify boot passes.** `max_overestimate_bytes` records no in-step overestimate at all on either device (production r75: 0 / 62.0 MiB). `real_by_reason[11]` (`untracked`) is 0 after boot and in every phase. No lazy-creation line; four `dense context:` lines at boot.
  - **C vs P passes.** Hashes identical, fills ×1.00, C1 step 19.55 / 19.52 against 19.65 / 19.60 ms, C6 `forward_ms` 40.97 / 41.12 against 41.36 / 41.18, boot time flat.
  - The "free VRAM after boot within 2 MiB" gate cannot be resolved with an `nvidia-smi` sample at serving: boot-to-boot spread is 350 MiB on GPU 1 and 500 MiB on GPU 2 (details below).
- **(B) part (2) `DS4_CUBLAS_WORKSPACE_MIB=8` (X4): promoted.**
  - The in-process `CUBLAS_WORKSPACE_CONFIG` takes effect: `cublasCreate` took 2.0 MiB (legacy) / 0 MiB (side) instead of 66 / 64 MiB.
  - Saves **112 MiB of untracked VRAM per GPU** (130 → 2 MiB untracked, plus 16 MiB tracked).
  - Hashes identical (prime included), prime wall +0.3 %, C1 and C6 flat.
- **(A) Confidence-gate policy: X2 promoted, X1 and X3 rejected.**
  - X2: C1 **324.2 / 324.8 → 328.0 tok/s** (+1.1 %; step 18.86 ms; 6.19 tokens and 7.43 rows per step against a prediction of 6.14 / 7.44). C6 `forward_ms` 40.73, 25k 732, C1 fills per committed token ×0.92. Trace boot: 0 policy-check mismatches in 5,147 learned rounds.
  - **The predicted gain shrank.** The r75 step costs ~0.7–0.85 ms per verify row, not the r74-calibrated 1.24. The traced (nsys) X2 pair shows only +0.2 % at C1 (see §3).
- **(C) `DS4_INDEX_SELECT_BATCH_MIB=256` (X5): rejected.**
  - The one-group-per-layer workspace takes the pooled path (`oversize` 1,190); C6 `forward_ms` 41.39 against 40.97 / 41.12.
  - X5b (arena cap and slice limit raised to 256 MiB, oversize 0) is flat (41.05). Its C6 select family only goes 0.54 → 0.50 ms.
- **Faults:** 15 harness boots, all `check.py` PASS. Xid 519 → 519, no core, fatal line, `recovery=exhausted`, OOM, hop timeout, ring stall or watchdog trigger. The `MoE allocation OOM … recovery=retry` lines (4–7 per boot) appear in the production-image boots too.

## 1. CPU suite (`/tmp/ds4-r76`, `CUDA_VISIBLE_DEVICES=`)

- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: **319 passed, 0 failed, 87 ignored**, plus 10 passed / 1 ignored.
- `tests/run_moe_pressure.sh <libds4.a>`: exit 0, every mode including `dense-workspace` and `hc-side`. The "terminating worker" lines are the injected-failure cases.
- `python3 -m unittest discover -s tests`: 55 tests OK.
- `gen_override.py` reproduces `override.yml` byte for byte.
- No merge fallout to fix.

## 2. Bracket

- **Setup:** kind `abx` (cold six-client 404k prime, C6 404k `long_decode` 768 × 2 rounds after a warm-up, C1 × 2 rounds, 25k C6 2 waves). Production env + `DS4_STEP_TIMING=1 DS4_MOE_STATS=0`, a fresh prefix tier, GPU core dumps + the user core pipe, the hang watchdog. One boot per arm, 600 W.
- **New per boot:**
  - `<label>.bootlines`: policy, dense-context, arena and meminfo announcements;
  - `vram_after_boot` in `.meta`;
  - `metrics-boot.json`: counters after the warm-up.
- **Order:** V0 / **P1** / C1 / X1 / X2 / X3 / X4 / X5 / X5b / C2 / **P2**. P = production image `tp2-r75-20261207`; C / X / V = candidate image.
- **Why X5b was in the session from the start:** with `_BATCH_MIB=256`, any group above the arena's 64 MiB slice limit takes the pooled path (`Fit::Oversize` in `src/runtime.rs`), so X5b raises the slice limit and the cap (`DS4_DECODE_ARENA_MIB=256 DS4_DECODE_ARENA_MAX_SLICE_MIB=256`).
- **Raw:** `runner.log`, `bracket-summary.jsonl`, `bracket-table.txt` (`summarize.py` → `tbl76.py`).

| Boot | Image / arm | C1 tok/s | C1 step ms | C1 tokens / rows per step | C6 tok/s (warm-up / waves) | C6 draft / forward / finish ms | C6 step ms per committed token | 25k tok/s, forward ms | Prime wall s | Fills coding / C1 / 25k | C1 fills per token |
|---|---|---:|---:|---|---|---|---:|---|---:|---|---:|
| V0 | cand, `MEMINFO_CACHE_VERIFY=1` | 323.3 | 19.60 | 6.35 / 8.29 | 501.7 (446.0 / 485.3 / 518.2) | 6.81 / 41.99 / 1.42 | 2.292 | 723.9, 40.16 | 211.1 | 10,717 / 966 / 2,718 | 0.419 |
| **P1** | **prod r75** | 322.6 | 19.65 | 6.35 / 8.29 | 507.7 (444.8 / 495.1 / 520.2) | 6.81 / 41.36 / 1.44 | 2.261 | 726.3, 39.73 | 210.0 | 10,697 / 965 / 2,749 | 0.419 |
| **C1** | cand | 324.2 | 19.55 | 6.35 / 8.29 | 509.2 (455.1 / 495.6 / 522.8) | 6.71 / 40.97 / 1.43 | 2.238 | 729.3, 39.72 | 210.8 | 10,630 / 970 / 2,708 | 0.421 |
| X1 | `survival:0.25/fixed:0.5` | 317.0 | 18.76 | 5.95 / 7.15 | 514.3 (448.8 / 494.8 / 533.7) | 6.77 / 41.15 / 1.43 | 2.256 | 728.2, 39.75 | 210.6 | 10,678 / 884 / 2,749 | 0.384 |
| **X2** | `fixed:0.4+survival:0.2/fixed:0.5+survival:0.2` | **328.0** | **18.86** | 6.19 / 7.43 | 514.1 (455.8 / 500.0 / 528.3) | 6.73 / **40.73** / 1.45 | 2.240 | **732.3**, 39.36 | 211.2 | 10,444 / 895 / 2,748 | 0.389 |
| X3 | `fixed:0.55` | 314.3 | 18.48 | 5.82 / 7.04 | 524.3 (454.1 / 524.3 / 524.4) | 6.08 / 38.68 / 1.38 | 2.173 | 720.5, 40.10 | 210.2 | 10,380 / 942 / 2,695 | 0.409 |
| X4 | `CUBLAS_WORKSPACE_MIB=8` | 323.6 | 19.59 | 6.35 / 8.29 | 510.0 (456.2 / 494.2 / 525.9) | 6.72 / 40.88 / 1.43 | 2.234 | 727.2, 39.63 | 211.2 | 10,554 / 980 / 2,709 | 0.425 |
| X5 | `INDEX_SELECT_BATCH_MIB=256` | 324.7 | 19.52 | 6.35 / 8.29 | 505.6 (455.9 / 490.0 / 521.1) | 6.76 / 41.39 / 1.43 | 2.263 | 725.3, 39.88 | 210.3 | 10,693 / 972 / 2,717 | 0.422 |
| X5b | X5 + arena 256 / slice 256 | 324.8 | 19.52 | 6.35 / 8.29 | 509.1 (458.7 / 496.9 / 521.3) | 6.68 / 41.05 / 1.43 | 2.240 | 728.9, 39.58 | 210.1 | 10,702 / 962 / 2,645 | 0.418 |
| **C2** | cand | 324.8 | 19.52 | 6.35 / 8.29 | 510.8 (457.0 / 496.6 / 524.9) | 6.72 / 41.12 / 1.44 | 2.246 | 729.0, 39.62 | 210.3 | 10,762 / 972 / 2,682 | 0.422 |
| **P2** | **prod r75** | 323.4 | 19.60 | 6.35 / 8.29 | 508.6 (452.3 / 493.6 / 523.7) | 6.76 / 41.18 / 1.45 | 2.254 | 729.6, 39.57 | 210.7 | 10,634 / 965 / 2,735 | 0.419 |

- **Column definitions:**
  - "C1 step ms" = mean measured decode span / steps per wave.
  - "tokens per step" = 768 / steps per wave.
  - "rows per step" = (proposed + steps) / steps, from the per-request `speculative` lines.
  - "C6 step ms per committed token" = (draft + forward + finish) / C6 tokens per step. The policy arms change tokens per step, so this column is the C6 net measure; `forward_ms` alone flatters an arm that verifies fewer rows.
- **Controls:**
  - C1 step: C 19.52–19.55, P 19.60–19.65.
  - C6 `forward_ms`: C 40.97–41.12, P 41.18–41.36.
  - 25k: 726.3–729.6.
- **Checks (`check.py --off --arena2`, every boot PASS):**
  - hashes identical in every phase: prime 6/6, C6 18/18, C1 3/3, 25k 2/2;
  - arena v2: survivors / foreign / disabled 0.
- **VRAM floors:** C2's C1 / 25k floor of 38 MiB (GPU 1) is the single 2 s sample at the C1 → 25k boundary second, during the 25k cold prompt's allocation retries. The same `kernel-scratch` / `tp-staging` / `pooled-scratch` retries are in P1 and P2. Every other floor is ≥ 210 MiB.

### (B) C vs P and V0

| Gate | Result |
|---|---|
| Hashes | identical in every phase, C1/C2 and P1/P2 ✓ |
| Fills | coding 10,630 / 10,762 against 10,697 / 10,634; C1 per token 0.421 / 0.422 against 0.419 / 0.419 (×1.006) ✓ |
| C6 `forward_ms` / C1 step | 40.97 / 41.12 against 41.36 / 41.18 (−0.5 %); 19.55 / 19.52 against 19.65 / 19.60 (−0.5 %), both within noise ✓ |
| Boot time (`boot_start` → `serving`) | 84 / 79 s against 85 / 79 s ✓ |
| Free VRAM after boot (`nvidia-smi` at `serving`, GPU 1 / GPU 2) | C 11,790 / 7,020 and 11,886 / 7,020; P 11,570 / 6,832 and 11,762 / 6,764 MiB. Across all 11 bracket boots: GPU 1 11,570–11,920, GPU 2 6,764–7,260. **The 2 MiB gate cannot be resolved this way:** free VRAM at `serving` moves with the warm-up's pool contents. Deterministically, both images hold the same four 66 / 64 MiB handles by then (P creates the side pair in the warm-up's first decode step, C in `open`). |
| V0 boot lines | four `dense context:` lines at boot (legacy 66.0 MiB, hc-side 64.0 MiB per device), no `hc-side (lazy, serving time)` line ✓ |
| V0 in-step overestimate | `max_overestimate_bytes` = [] (none recorded on either device; r75 production / P1 / P2: [0, 62.0 MiB]) over 17,682 comparisons ✓ (gate ≤ 8 MiB) |
| V0 `real_by_reason[11]` (`untracked`) | 0 at boot and in every phase ✓ (12 reasons; P has 11) |

**Verdict:** parts (1)+(3) pass. The candidate image becomes production (`tp2-r76-20261207` = `latest`), and `candidate/r76` is merged into `perf/prefill-round3`.

### (B) X4: `DS4_CUBLAS_WORKSPACE_MIB=8`

- **Boot lines:**
  - `dense context: device=0 role=legacy cublasCreate took 2097152 bytes (2.0 MiB) of untracked VRAM, workspace engine-owned 8 MiB (tracked)`.
  - The side contexts took 0 MiB.
  - So the in-process `CUBLAS_WORKSPACE_CONFIG=:64:1` is read at `cublasCreate`, which settles doubt 5 of the design doc.
  - Untracked cuBLAS VRAM per GPU: 66 + 64 → 2 + 0 MiB, plus 2 × 8 MiB tracked: **−112 MiB per GPU** (gate ≥ 56 ✓).
  - The `nvidia-smi` sample at `serving` (11,714 / 7,260) is inside the boot-to-boot spread above, so it can neither confirm nor refute this.
- **Hashes:** identical, prime included. So the legacy prompt GEMMs' algorithm choice did not change the outputs at 8 MiB ✓.
- **Prime:** wall 211.2 s against 210.8 / 210.3 (+0.3 %), `seconds` 205.4 against 204.9 / 204.7 ✓ (≤ 1 %).
- **Decode:** C6 `forward_ms` 40.88 against 40.97 / 41.12 ✓. C1 19.59 against 19.55 / 19.52 (+0.05 ms, within the 0.04–0.05 ms control spread).
- **Verdict: promoted** (keep-gains rule: 112 MiB per GPU freed, everything else flat). The `64,8` fallback was not needed.

### (A) Gate policies against the replay

Prediction from `confidence_replay.py` on the r74 trace, calibrated at 1.24 ms per row (C1). Measured against the bracket mean of C1/C2.

| Arm | C1 tokens / step pred → meas | C1 rows / step pred → meas | C1 step ms pred → meas | ms per removed row | C1 tok/s vs C | C6 step ms / token vs C | 25k vs C | C1 fills / token | Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| C | 6.34 → 6.35 | 8.41 → 8.29 | 19.535 | | 324.5 | 2.242 | 729.2 | 0.4215 | |
| X1 | 6.08 → **5.95** | 7.22 → 7.15 | −1.48 → −0.78 | 0.68 | **−2.3 %** | −0.6 % | −0.1 % | ×0.91 | reject (C1 below both controls) |
| X2 | 6.14 → **6.19** | 7.44 → 7.43 | −1.21 → −0.68 | 0.78 | **+1.1 %** (P: +1.5 %) | +0.1 % | +0.4 % | ×0.92 | **promote** |
| X3 | 6.00 → **5.82** | 7.09 → 7.04 | −1.64 → −1.06 | 0.85 | **−3.1 %** | **+3.1 %** | −1.2 % | ×0.97 | reject (C1 and 25k) |

- **Rows per step** match the replay within 0.07 (X1 / X2 / X3).
- **Tokens per step** miss by −0.13 (X1) and −0.18 (X3), both outside the ±0.1 tolerance.
  - These are the arms that cut the most rounds below the accepted length (72 / 78 of 357 in the replay).
  - So the replay's assumption is wrong for them: it assumes the cut tokens are re-drafted with the same success in the next round, and in practice they are not.
  - X2 cuts the fewest rounds (54) and lands +0.05 above the prediction.
- **Row cost.** The r75 step removes only 0.68–0.85 ms per verify row, not the 1.24 calibrated on r74's 22.5 ms step. That halves every arm's predicted step gain. X1's −2.65 %-predicted win turns into a loss because of this and the token shortfall.
- **X3's multi side (0.55) helps C6:** per-token step −3.1 %, `forward_ms` 38.68, C6 wave 524 tok/s. But 25k is −1.2 % and C1 −3.1 %. A next arm could combine X2's solo side with a stricter multi side (§6).
- **X2 gates:**
  - hashes ✓;
  - C1 step 18.86 below every control ✓;
  - C1 tok/s 328.0 above both C (324.2 / 324.8) and both P (322.6 / 323.4) ✓;
  - C6 per committed token 2.240 against 2.238 / 2.246, `forward_ms` 40.73 against 40.97 / 41.12 ✓ (≥ −0.5 %);
  - 25k 732.3 against 729.3 / 729.0 ✓;
  - C1 fills per committed token ×0.92 ✓ (≤ 1.05).
- **Trace boot TX2** (`DS4_CONFIDENCE_TRACE=1`, kind `trace` = `abx` + `trace-compose.yml`):
  - `confidence_replay.py … --policy fixed:0.4+survival:0.2/fixed:0.5+survival:0.2` gives `policy check: 5147 learned rounds, 0 where kept != the policy's keep on the traced scores` ✓ (`TX2.replay.txt`);
  - hashes identical (`check.py` PASS).

## 3. nsys light gates (kind `gate`; captures in `/tmp/r76/nsys`, not committed)

- **Which arms:** only X2 beat both controls at C1 and C6. X5b was captured for information (why one group per layer did not pay).
- **Pipeline:** `analyze_gate.sh` (ledger + path families + phase shapes), then `cmp_gate.sh`. Every gate boot passed `check.py`.
- **The gate boots' own (traced) bracket numbers:**
  - GC: C1 315.2 tok/s / 20.11 ms, C6 forward 41.54, 25k 716;
  - GX2: C1 315.9 / 19.58, 41.50, 724;
  - GX5b: C1 319.3 / 19.86, 42.08, 727.

**X2: the evidence is rows per step and step ms.**
- **C1 path families (GC → GX2, ms per step):** expert `project` 4.66 → 3.94, attn `mx_project` 2.88 → 2.49, shared expert 1.15 → 0.98, flag wait 1.89 → 1.63, attention core 0.74 → 0.63. Every row-proportional family is down. The drafter tail is unchanged (0.49 / 0.15 / 0.18).
- **C1 idle ledger (dev0 / dev1):**
  - kernel-busy 17.45 / 17.94 → 16.83 / 17.10;
  - idle 4.48 / 3.98 → 4.98 / 4.52;
  - the growth is issue-bound gaps (c) 1.57 / 1.70 → 2.03 / 2.21 (host issue (attn) +0.14, (moe entry) +0.14 / +0.17), i.e. shorter kernels expose the host's launch rate;
  - **b5 step-tail / drafter host is flat** (1.18 → 1.20): evaluating the policy on the host costs nothing measurable.
  - Traced step interval 21.74 → 21.46 ms.
- **The critical-path split** (kernels on the path 16.27 → 14.11, host on the path 3.77 → 5.75) moves 2 ms between categories with no matching change in the idle ledger. It is the C1 attribution instability noted in r75 (§8), not a host regression.
- **Under tracing, the C1 net gain is +0.2 %** (315.2 → 315.9 tok/s), against +1.1 % untraced. Tracing inflates per-launch host time, and X2's gain is exactly fewer rows of GPU work behind an issue-bound host. Read X2 as a small, real C1 gain (~1 %) on today's host-capped C1 path.
- **C6:** critical path 40.80 → 40.19 ms, expert `project` 12.83 → 12.57, nothing up by more than 0.01.

**X5b: one select group per layer.**
- **C6 path:** top-k select 0.54 → 0.50 ms, indexer score 1.63 → 1.70, critical path 40.80 → 41.38.
- **C1:** select 0.29 → 0.31.
- **Why it did not pay:** after r75's batch + radix, the whole select family is only ~0.5 ms of the C6 path. Removing the 13 % of layers that needed a second group (groups/layer 1.135 → 1.001) saves ~0.04 ms. The roofline's ~0.5 ms estimate was the whole family, not the split groups.

## 4. Decisions and rollout

- **Promoted:**
  - image `tp2-r76-20261207` (= `tp2-r76-cand-20261207`, code identical to `perf/prefill-round3` after the merge; `latest` retagged);
  - `DS4_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2`;
  - `DS4_CUBLAS_WORKSPACE_MIB=8`.
- **Files:**
  - `benchmarks/harness/production.env`;
  - `gen_override.py`: both keys out of EXTRA; `override.yml` regenerated (155 production / 105 experimental);
  - `deploy/profiles/tp2-prefill.yml`: image + both keys;
  - `docs/engine.md`;
  - `~/llm/model-cli/templates/models/dsv41-flash-rust.yml` + the generated `~/llm/models/dsv41-flash-rust.yml`.
- **Not adopted:** X1, X3, `DS4_INDEX_SELECT_BATCH_MIB=256` (X5 / X5b).
- **Rollout:**
  - `go run . sync` ×2, then `model-cli stop` and `model-cli switch dsv41-flash-rust`.
  - Boot lines show `cuBLAS workspace: engine-owned, tracked, legacy 8 MiB / side 8 MiB …; CUBLAS_WORKSPACE_CONFIG=:64:1` and `confidence policy: fixed:0.4+survival:0.2/fixed:0.5+survival:0.2 …`.
  - `docker exec … env`: both keys set, threshold / delta still present (replaced by the policy), 153 `DS4_*` keys.
  - Smoke: direct 17×23 = 391; LiteLLM `DeepSeek V4.1 Flash (Rust TP2)` → "Paris". Xid 519.

## 5. Not verified / caveats

- **X2 is one untraced bracket sample** (+1.1 % C1) plus one traced pair (+0.2 %). The C1 gain is small against the ±0.3 % control spread, but above all four controls.
- **Free VRAM after boot per image** (C vs P equality, X4 +112) comes from the boot lines' own `cudaMemGetInfo` deltas around `cublasCreate`, not from `nvidia-smi`. That sample is too noisy at `serving` (§2).
- **No essay / needle / quality probe was run.** The gate change only truncates drafts (hashes identical in every boot). The cuBLAS workspace affected no prompt output (prime hashes identical).
- **The replay's token accuracy** was checked only for these three arms. Rounds cut below the accepted length cost more than the replay assumes.

## 6. Next

- **Re-calibrate the replay at the r75/r76 step** (0.7–0.85 ms per row at C1) and model the cut-below-accepted penalty (−0.13 / −0.18 tokens per step for X1 / X3).
- **A mixed arm:** X2's solo side with a stricter multi side, e.g. `fixed:0.4+survival:0.2/fixed:0.55+survival:0.2`. X3's multi side gave C6 −3.1 % per committed token, but 25k −1.2 %, so watch 25k.
- **C1 is host-issue-bound:** fewer verify rows mostly expose launch gaps (§3). Launch removal (graphs / device-side hops, roofline L7) is the C1 lever; the select-group split is not.
- **`DS4_CUBLAS_WORKSPACE_MIB`:** the freed 112 MiB per GPU goes to the free-bound expert cache (~9 slots). Not measured separately.

## Files

Raw: [results/agents/r76-20261207/](../results/agents/r76-20261207/).
- **Drivers:** `run_bracket.sh`, `run_gates.sh`, `session.sh`, `arm.sh` (+ kind `trace`, boot lines, `vram_after_boot`, `metrics-boot.json`), `watchdog.sh`, `core-compose.yml`, `nsys-light.yml`, `trace-compose.yml`.
- **Analysis:** `check.py`, `summarize.py`, `tbl76.py`, `analyze_gate.sh`, `cmp_gate.sh`.
- **Outputs:** `runner.log`, `bracket-summary.jsonl`, `bracket-table.txt`, `TX2.replay.txt`, `*.gate.txt` / `*.ledger.txt`, and per boot `*.meta` / `*.env` / `*.bootlines` / `*.metrics-*.json` / `*.server.log.gz`.
- **Not committed:** nsys captures, sqlite exports and ledger JSON, in `/tmp/r76/nsys`.
