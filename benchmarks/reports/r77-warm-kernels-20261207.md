# r77: warm bracket mode, four kernel branches, combined gate policy (2026-12-07)

GPUs 1 and 2, 18:45–21:45 PST. Production at the start: `ds4-flash-rs:tp2-r76-20261207` with the r76 env (C1 404k 18.86 ms per step, C6 404k `forward_ms` 40.73, 25k 732). Candidate `candidate/r77` (`fb07d6f` = main `dff6932` + `experiment/attention-core-b` + `experiment/scorer-epilogue` + `experiment/dense-grouped-launches` + `experiment/expert-epilogue` + `feature/runtime-flags` + `feature/warm-bracket-harness`), plus `0af8a86` (this round: harness `pre` phase, identity helper head counts). Image `ds4-flash-rs:tp2-r77-cand-20261207` (`sha256:f66221cf…`, revision `0af8a86`), retagged `tp2-r77-20261207` = `latest`.

## Summary

- **Warm mode works and is ~5× cheaper per arm.**
  - One boot, one prime, flags flipped through `POST /admin/flags`.
  - Warm arm: 94–99 s with the full phases (`pre,c6,c1,25k`), 46 s for `c6,c1`. A cold `abx` arm takes 9.8 min (CC, measured).
  - Session overhead: boot 79 s, plus the prime: 479 s on a cold tier, 40–64 s from the image's warm tier (the six 404k prompts restore in 9.7 s).
  - A 10-arm bracket took 18.2 min wall, against ~98 min cold. This round ran 36 warm arms in 62.7 min, against ~353 min cold.
- **Validation (X0 = `DS4_FAST_ATTN_V2=0`, known from r75):**
  - Warm controls agree with each other to 0.00 ms (C1) and 0.06 ms (C6). C1 agrees with the cold control CC (18.92 / 18.92 against 18.89). 25k agrees (736.3 / 739.0 against 735.7).
  - X0 reproduces r75: C6 `forward_ms` +2.78 ms (r75 +3.15), C1 +0.81 ms (r75 +0.84). Hashes identical, generation consistent, no fault.
  - **One miss:** warm C6 `forward_ms` sits 0.5 ms below CC's like-for-like value (38.07 / 38.01 against 38.55 from CC's cumulative counters, same 497–498 steps and 5.22 sessions per step). The ±0.3 ms gate is missed by 0.2 ms.
    - Cause: a state offset, not an arm bias. The cold arm's C6 phase includes the cold prefill of the six coding prompts (C6 fills 10.4k against 7.2–7.5k warm; CC's measured wave 1 ran 500 tok/s, wave 2 529 = the warm level).
    - Consequence: warm absolute C6 numbers are not comparable with cold-arm numbers. Verdicts use only the interleaved warm controls; winners are confirmed by cold boots (the nsys gates and the CP/XP bracket, see §5).
- **Identity:** all GPU identity tests of the four branches pass (17 tests + a peer re-run of the TP entry test; v3 also at 16 and 48 heads).
- **Poison run:** 15 flips through the endpoint (11 during C6 waves, incl. all eight bracket flags at once), `poison_checked` 911,504, 0 failures, hashes identical.
- **Kernel bracket (warm, 2 samples for every candidate):**
  - Promoted (live):
    - `DS4_INDEX_SCORE_EPILOGUE=2`;
    - `DS4_HEAD_TOKEN_TILES=8`;
    - `DS4_STABLE_DOT_WS_R=8` + `DS4_STABLE_DOT_WS_TB=4`.
  - Together (XA, 2 samples):
    - C1 step 18.91 / 18.92 → **18.69 / 18.70 ms** (−1.2 %);
    - C6 `forward_ms` 37.92 / 37.91 → 37.56 / 37.53;
    - C6 draft + forward + finish 45.05 → **44.36 / 44.32 ms** (−1.6 %);
    - 25k +0.5 %.
  - `DS4_FAST_ATTN_V3=1`: C6 `forward_ms` −0.44 / −0.53 ms and 25k +1.3 / 1.4 %, but C1 +0.08 / +0.10 ms in both samples. **Not promoted** (fails the design's C1 gate). A row-threshold dispatch is the next item.
  - Not promoted:
    - `DS4_DENSE_GROUPED=1`: flat;
    - `DS4_EXPERT_EPILOGUE_FUSE=1`: C6 +1.4 ms, C1 +0.33 ms, 25k −3 %;
    - `DS4_DRAFT_EXPERT_GROUP=1`: draft +0.18 ms, C1 +0.09 ms.
- **Combined gate policy XP (cold, coordinator addition):** C1 unchanged, C6 −3.7 % ms per committed token, but 25k −0.7 % (gate ≥ −0.5 %). **Not promoted** (§6).
- **Faults:** none.
  - Boots: 1 cold control, 4 warm sessions, 1 poison boot, 5 nsys gate boots, 3 cold XP boots.
  - Xid 519 → 519, no core, fatal line, `recovery=exhausted`, OOM, hop timeout, ring stall, poison failure, "disabled for the process" line or watchdog trigger.
- **Plateau rule** (next item < 0.3 ms C1 and < 1 ms C6): **met for exact kernel levers** (§8).

## 1. CPU suite (`/tmp/ds4-r77`, `CUDA_VISIBLE_DEVICES=`)

- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: **355 passed, 0 failed** (96 ignored) + **10 passed** (1 ignored).
- `tests/run_moe_pressure.sh <libds4.a>`: exit 0. The "terminating worker" lines are the injected-failure cases.
- `python3 -m unittest discover -s tests`: **88 OK**.
- `tools/check_attention_v2_fragments.py`: pass (v3 operand/ring/epilogue model and negative controls).
- `gen_override.py` reproduces `override.yml` byte for byte.
- No merge fallout.

Harness change this round (`0af8a86`): `PHASES` accepts `pre`, a C6 warm-up pass (`long_decode.py --rounds 1`) right after the flip. It is hash-checked and summarised but never used for a verdict, so the `c6` phase's cumulative step-timing delta no longer includes the first use of the arm's variants (lazy module load, smem opt-in, first-use buffers). Mock run and `tests.test_warm_bracket` (33) pass.

## 2. GPU identity tests (host GPUs 1, 2; `CUDA_DEVICE_ORDER=PCI_BUS_ID`)

| Branch / flag | Test | Result |
|---|---|---|
| attention v3 | `cuda_fast_attn_v3_matches_v2`, device 0, heads 64 / 32 / 16 / 48 (`DS4_TEST_ATTN_HEADS`, new test-only knob) | ok: 820,634,624 output floats + scratch bytes bit-identical |
| | `cuda_fast_attn_v3_matches_v1`, same | ok: 820,634,624 |
| | `cuda_fast_attn_v3_matches_v2`, device 1, 64 / 32 | ok: 410,317,312 |
| | `cuda_fast_attn_v2_matches_v1` (regression) | ok |
| | `cuda_grouped_sparse_fast_matches_per_session` with `DS4_FAST_ATTN_V3=1` | ok |
| | `cuda_tp_head_split_attention_matches_single_gpu` with `DS4_FAST_ATTN_V3=1`, `DS4_TEST_PEER=1` | ok: 1,671,168 outputs, devices 0/1 |
| scorer epilogue | `cuda_index_score_epilogue_matches_mode3`, `DS4_TEST_DEVICES=0,1` | ok: 59,071,900 scores of modes 6 and 7 identical to mode 5 on each device (27.4 M / 27.9 M positive) |
| | `cuda_index_matches_cpu_ranking_across_causal_thresholds`, `cuda_index_select_` (2) | ok |
| dense grouped | `cuda_dense_grouped_matches` | ok: 260 grouped launches (counter), 12,362,112 outputs |
| | `cuda_head_token_tiles_matches` | ok: 192 eight-tile launches (counter), 2,115,956,736 outputs |
| | `cuda_stable_dot_ws_tiles_match` | ok: 5,501,280 outputs, per-pair counters |
| expert epilogue | `cuda_expert_epilogue_fuse_matches` (both devices, `DS4_FAST_BUILD=1`) | ok: single / staged / fetch-split / gathered finish, devices 0 and 1 |
| | `cuda_draft_expert_group_dev_matches` | ok |
| | `cuda_draft_expert_group_matches` (`DS4_TEST_PACK`, `DS4_DRAFTER=code`) | ok: widths [9], [7,9,3,9,1,9], [16,16,16,7]: logits bit-identical, proposals identical |
| | `cuda_expert_grid_fit_matches`, `cuda_fetch_split_matches_single_pass` with `DS4_EXPERT_EPILOGUE_FUSE=1` | ok |

- **Negative controls / non-vacuity:**
  - NaN-prefilled outputs with canary tails; finite reference rows; "nothing written past `nheads`".
  - Scorer: ≥ 1/8 positive scores.
  - Dense / head / WS tests assert the launch counters of the variant that ran.
  - The v3 fragment model's dropped-swizzle / dropped-sync negative controls fail as expected.
- No test failed, so no arm was excluded.
- Raw logs: `/tmp/r77/idtests/` (not committed).

## 3. Warm-mode validation

**CC (cold control, r76 cold driver `abx`):**
- Candidate image, production env + `DS4_STEP_TIMING=1 DS4_MOE_STATS=0`, cores, watchdog.
- C1 327.4 tok/s, 18.89 ms per step, 6.19 tokens / 7.43 rows per step.
- C6 `forward_ms` 40.70 (log lines), 514.9 tok/s.
- 25k 735.7.
- Prime 211.6 s, hashes identical in every phase, `check.py` PASS, Xid 519.
- **Production-equivalent** (r76: 18.86 / 40.73 / 732).
- Wall: 9.8 min (boot 79 s).

**Warm session `warm-x0`** (`C X0:DS4_FAST_ATTN_V2=0 C`, `PRIME=warm`, phases `pre,c6,c1,25k`). The first session on the image, so the tier was empty and the prime ran cold (479 s).

| | C1 step ms | C6 `forward_ms` (cumulative /metrics, c6 phase) | C6 waves tok/s | 25k tok/s | C6 fills | wall s |
|---|---:|---:|---|---:|---:|---:|
| CC (cold) | 18.89 | 38.55 (log-line mean: 40.70) | 463.5 (warm-up) / 500.5 / 529.3 | 735.7 | 10,439 | 589 |
| C1 (warm) | 18.92 | 38.07 | 523.9 / 524.0 / 523.8 | 736.3 | 7,499 | 95 |
| **X0** `DS4_FAST_ATTN_V2=0` | **19.73** (+0.81) | **40.82** (+2.78) | 500.6 / 496.7 / 496.7 | 684.2 (−7.2 %) | 7,264 | 99 |
| C2 (warm) | 18.92 | 38.01 | 527.8 / 527.5 / 529.1 | 739.0 | 7,195 | 95 |

- **CC's C6 value from the same source as warm.** The 40.70 log-line value is one 256-step window that also holds the prime's 10 steps at 65.7 ms, so it is not the phase mean. CC's `/metrics` diff over its C6 phase gives 38.55 ms over 498 multi-session steps at 5.22 sessions per step; warm C1 has 497 steps at 5.23.
- **Gates:**
  - C1 ±0.1 ✓ (+0.03);
  - 25k ✓;
  - C6 forward ±0.3 **✗ by 0.2 ms** (−0.48 / −0.54, explained above);
  - controls agree with each other ✓ (spread 0.0 % C1, 0.16 % C6, 0.37 % 25k);
  - X0 direction and magnitude ✓ (r75 v2 promotion: C6 −3.15, C1 −0.84);
  - hashes 18/18, 3/3, 2/2 in every arm ✓;
  - generations 1 / 3 / 4, constant within each arm's phases ✓;
  - no fault ✓.
- **Verdict:** valid for interleaved-control A/B of dispatch-only flags. Not valid for absolute comparisons with cold-arm numbers (the C6 level is ~1.3 % faster warm). The warm plan continued on that basis, and every promoted flag also ran cold (§5, §6).

**What carries across arms** (seen this round):
- The first control of a session has ~5 % more C6 fills (7,496 against ~7,160 later).
- In the 13-arm WS sweep the C6 VRAM floor fell ~55 MiB per new (R, TB) pair (1,762 → 1,064 MiB) and was not released by `reset`. This is consistent with per-shape scratch growth (`ds_dense_growth`). Production uses one pair, so it does not apply there; it is a reason to keep sweeps short.

## 4. Poison run (warm)

- **Setup:** one boot with production env + `DS4_DECODE_ARENA_POISON=1 DS4_STEP_TIMING=1 DS4_MOE_STATS=0`, cores, watchdog, the image's warm tier. C6 404k (`--rounds 2`, 3 waves) then C1 (`--rounds 1`). Driver: `poison.sh`.
- **Flipper:** a `POST /admin/flags` every 4 s, accumulating `DS4_SPLIT_ARGMAX=0`, `DS4_INDEX_SELECT_BATCH=0`, `DS4_EXPERT_EPILOGUE_FUSE=1`, `DS4_FAST_ATTN_V3=1`, `DS4_DENSE_GROUPED=1`, then reset, then all of them + `DS4_INDEX_SCORE_EPILOGUE=2 DS4_HEAD_TOKEN_TILES=8 DS4_DRAFT_EXPERT_GROUP=1` at once, then reset; `DS4_DECODE_INDEX_MMA` never flipped.
- **Result:**
  - 15 generations adopted (each logged, all `quiesced: true`), 11 of them inside the C6 waves;
  - `poison_checked` 911,504, `poison_unchecked` 0, no `POISON CHECK FAILED`;
  - arena v2 survivors / foreign / disabled 0;
  - C6 18/18 and C1 2/2 identical to the references (sessions spanning flips included);
  - Xid 519 → 519, no core or fatal line.
- **Auth:** `/admin/flags` answers 401 without a key or with a wrong key (like `/metrics`), 200 with the key.

## 5. Kernel bracket (warm)

**Session K1** (`warm-k1`, tier restored, prime 63 s, 18.2 min). Order `C / X1 / X2 / C / X3 / X4 / X5 / C / X6 / C`. Phases `pre,c6,c1,25k`; C6 and C1 `--rounds 2`, 25k `--waves 2`. C6 ms = `/metrics` step-timing over the c6 phase.

| Arm | C1 step ms | C6 draft / forward / finish ms | C6 d+f+f | C6 step ms (client) | 25k tok/s | C6 fills | verdict (harness) |
|---|---:|---|---:|---:|---:|---:|---|
| C1 | 18.91 | 5.69 / 37.889 / 1.418 | 45.00 | 43.56 | 736.1 | 7,496 | control |
| X1 `FAST_ATTN_V3=1` | 18.99 | 5.73 / **37.441** / 1.421 | 44.59 | 43.16 | **745.5** | 7,303 | mixed (C1 +0.5 %) |
| **X2 `INDEX_SCORE_EPILOGUE=2`** | **18.77** | 5.71 / **37.435** / 1.419 | 44.56 | 42.83 | 736.0 | 7,188 | **beats both** |
| C2 | 18.87 | 5.72 / 37.868 / 1.418 | 45.01 | 43.59 | 733.6 | 7,169 | control |
| X3 `DENSE_GROUPED=1` | 18.85 | 5.73 / 37.923 / 1.420 | 45.07 | 43.63 | 732.4 | 7,174 | mixed (flat) |
| **X4 `HEAD_TOKEN_TILES=8`** | 18.86 | **5.42** / 37.940 / **1.384** | **44.75** | **43.23** | 737.2 | 7,174 | mixed (forward +0.2 %, d+f+f −0.6 %) |
| X5 `EXPERT_EPILOGUE_FUSE=1` | 19.19 | 5.73 / 39.280 / 1.458 | 46.46 | 44.79 | 711.6 | 7,160 | **worse than both** |
| C3 | 18.86 | 5.72 / 37.883 / 1.421 | 45.03 | 43.69 | 733.5 | 7,153 | control |
| X6 `DRAFT_EXPERT_GROUP=1` | 18.95 | **5.90** / 37.980 / 1.422 | 45.30 | 43.83 | 734.7 | 7,169 | mixed (worse) |
| C4 | 18.85 | 5.72 / 37.901 / 1.420 | 45.05 | 43.56 | 732.9 | 7,158 | control |

- Control spread: C1 0.32 %, C6 0.09 %, 25k 0.44 %.
- In every arm:
  - tokens per step 6.19 (C1) and ~23.0 (C6), rows per step 6.42–6.45;
  - hashes 18/18, 3/3, 2/2 and 12/12 (pre);
  - Xid +0, 0 fatal or recovery lines;
  - mean arm 94.7 s.
- **X4's gain is in the drafter, not the target forward.** `HEAD_TOKEN_TILES` applies to every head projection, and at C6 the drafter's vocabulary head (6 × 8-row tiles) is in `draft_ms`. The harness verdict reads `forward_ms` only, so it says "mixed". On draft + forward + finish and on the client step it beats both controls.

**Session WS** (`warm-ws`, phases `c6,c1`, 12.1 min): the 9-pair `DS4_STABLE_DOT_WS_R` × `_TB` sweep.

| Arm | C1 step ms | C6 forward | C6 step | verdict |
|---|---:|---:|---:|---|
| C1 / C2 / C3 / C4 | 18.86 / 18.84 / 18.85 / 18.85 | 37.92 / 37.90 / 37.87 / 37.86 | 43.64 / 43.65 / 43.53 / 43.48 | controls (spread 0.11 % / 0.16 %) |
| R4 TB4 / TB8 / TB16 | 18.72 / 18.82 / 18.82 | 38.03 / 37.93 / 37.96 | 43.64 / 43.57 / 43.61 | mixed |
| **R8 TB4** | **18.74** | 37.88 | **43.33** | **beats both** |
| R8 TB8 / TB16 | 18.83 / 18.85 | 37.81 / 37.91 | 43.52 / 43.14 | beats both (within spread) / worse |
| R16 TB4 / TB8 / TB16 | 18.81 / 18.89 / 18.88 | 37.98 / 37.87 / 37.98 | 43.59 / 43.28 / 43.69 | mixed / worse / worse |

Best pair R8 TB4 → X7.

**Session K3** (`warm-k3`, 18.2 min): XALL and second samples, `C / XA / XB / C / X7b / X4b / C / XA2 / X1b / C`. XA = X2 + X4 + X7, XB = XA + X1.

| Arm | C1 step ms | C6 draft / forward / finish | C6 d+f+f | C6 step | 25k | verdict |
|---|---:|---|---:|---:|---:|---|
| C1 | 18.91 | 5.72 / 37.920 / 1.417 | 45.05 | 43.66 | 734.2 | control |
| **XA** | **18.69** | 5.42 / **37.564** / 1.379 | **44.36** | 43.00 | 737.3 | **beats both** |
| XB (XA + v3) | 18.77 | 5.41 / **37.078** / 1.380 | **43.87** | 42.73 | **750.2** | beats both |
| C2 | 18.92 | 5.72 / 37.909 / 1.413 | 45.04 | 43.52 | 732.3 | control |
| X7b R8 TB4 | **18.81** | 5.72 / 37.927 / 1.414 | 45.06 | 43.56 | 732.1 | mixed (C1 −0.6 %, rest flat) |
| X4b head tiles 8 | 18.92 | **5.42** / 38.080 / 1.377 | **44.88** | 43.26 | 738.8 | mixed (forward +0.4 %, d+f+f −0.5 %) |
| C3 | 18.92 | 5.73 / 37.964 / 1.412 | 45.11 | 43.65 | 733.6 | control |
| **XA2** | **18.70** | 5.41 / **37.534** / 1.376 | **44.32** | 43.07 | 737.1 | **beats both** |
| X1b v3 | 19.02 | 5.72 / **37.420** / 1.411 | 44.55 | 43.00 | 743.5 | mixed (C1 +0.5 %) |
| C4 | 18.92 | 5.73 / 37.948 / 1.415 | 45.09 | 43.52 | 733.8 | control |

Control spread: C1 0.05 %, C6 0.14 %, 25k 0.26 %.

**nsys light gates (cold boots, kind `gate`, `run_gates.sh`; captures in `/tmp/r77/nsys`, not committed).** GC / GX2 / GX4 / GX7 / GCC, all `check.py` PASS. Traced C6 path families, ms per step:

| Family | GC | GCC | GX2 | GX4 | GX7 |
|---|---:|---:|---:|---:|---:|
| indexer score (`score_mma_*`) | 1.60 | 1.61 | **1.26** | 1.59 | 1.60 |
| tail: head + drafter `mx_project` | 1.52 | 1.56 | 1.52 | **1.27** | 1.53 |
| router `stable_dot` + HC/residual dots | 0.38 + 0.56 | 0.35 + 0.58 | 0.36 + 0.64 | 0.38 + 0.55 | **0.40 + 0.47** |
| tail: drafter experts | 0.72 | 0.72 | 0.87 | 0.72 | 0.72 |
| critical path per step | 40.33 | 40.33 | 40.56 | **39.93** | 40.28 |

- **X2:**
  - `score_mma_rows` per launch 67.9 → **49.7 µs** (dev 0) and 76.6 → **58.8 µs** (dev 1). Per-launch gates ≤ 60 / ≤ 80 ✓.
  - Family −0.34 / −0.35 ms against the −0.5 target. The target was set on r75's 2.29 ms family; it is 1.60 after r75 / r76, and the relative cut (−21 %) matches the design.
  - Nothing else worse by > 0.2 ms ✓ (drafter experts +0.15 is noise: the flag does not touch them, and GC / GCC agree at 0.72).
  - Speed gate (C6 `forward_ms` ≤ min(C) − 0.3) ✓ (−0.43); C1 better ✓.
  - **Promoted.**
- **X4:**
  - Head + drafter `mx_project` 1.52 / 1.56 → **1.27** (gate ≤ 1.4 ✓), critical path −0.40 ms. Nothing else moves.
  - The design's speed gate (forward + finish ≤ min(C) − 0.4) is not met: the gain sits in the drafter head (`draft_ms` −0.30). On d+f+f it is −0.22 / −0.26 ms (2 samples), 25k +0.5 / +0.8 %, C1 flat.
  - **Promoted** (keep-gains).
- **X7:**
  - C1: HC/residual dot family 0.47 → **0.38** ms (per launch 5.4–6.6 → 4.8–5.5 µs), router 0.11 → 0.10.
  - C6: router + HC on the path 0.94 / 0.93 → **0.87** (gate ≤ 0.9 ✓). The router launch is wider and slower per launch (g24×5×5 15.8 µs → g48×5×10 17.4 µs, fewer launches; gate ≤ 12 µs ✗), path flat.
  - Speed gate (C1 ≤ min(C) − 0.1) ✓ in both samples (−0.10 / −0.11).
  - **Promoted.**
- **C1 captures:** GC's C1 capture is empty (no CUPTI kernel table), so GCC (16.58 ms resolved) is the C1 control. GX4's C1 capture resolves only 4.17 ms of the path (the known C1 attribution instability). No recapture was needed: X4's gate is C6-only and X7's C1 gate compares with GCC.

**Per-flag verdicts.**

| Flag | Identity | Warm (2 samples) | nsys gate | Decision |
|---|---|---|---|---|
| `DS4_INDEX_SCORE_EPILOGUE=2` | ✓ | C6 −0.43, C1 −0.12 / (in XA) | per-launch ✓, family −0.34 (target −0.5 on an old baseline) | **promoted** |
| `DS4_HEAD_TOKEN_TILES=8` | ✓ | C6 d+f+f −0.26 / −0.22, 25k +0.5 / +0.8 %, C1 flat | family 1.27 ≤ 1.4 ✓ | **promoted** |
| `DS4_STABLE_DOT_WS_R=8` `_TB=4` | ✓ | C1 −0.10 / −0.11, C6 / 25k flat | router + HC 0.87 ≤ 0.9 ✓; router per launch ✗ | **promoted** |
| `DS4_FAST_ATTN_V3=1` | ✓ | C6 −0.44 / −0.53, 25k +1.4 / +1.3 %, **C1 +0.08 / +0.10** | not captured (did not beat both) | not promoted (design C1 gate ≤ +0.05) |
| `DS4_DENSE_GROUPED=1` | ✓ | flat | — | not promoted (gate C6 −0.5) |
| `DS4_EXPERT_EPILOGUE_FUSE=1` | ✓ | C6 +1.39, C1 +0.33, 25k −3.0 % | — | **rejected** |
| `DS4_DRAFT_EXPERT_GROUP=1` | ✓ | draft +0.18, C1 +0.09 | — | rejected |
| `DS4_INDEX_SCORE_EPILOGUE=3` | — | not run (mode 2 passed) | — | — |

**Why X5 / X6 lose (not traced; hypothesis).** The fused projections end with a last-arrival reduction (fence + atomic per CTA group) in place of separate row kernels. At C6 the `project` grid is bandwidth-bound at 1.36 TB/s, so the per-CTA fence and the serial tail on the last CTA cost more than the launches saved. The drafter's staged rotation has the same issue at its small grids. A trace of X5 (`project_gate_up_fused` per-launch time against `project` + `prepare_down`) would confirm it.

## 6. Combined confidence-gate policy XP (cold; coordinator addition)

**Arms.** `DS4_CONFIDENCE_POLICY` is boot-only, so this is a cold bracket with the r76 driver (`run_xp.sh`, kind `abx`). Controls run on the env that becomes production in r77 (production + the three promoted kernel flags), like for like.
- CP1 = control;
- XP = `fixed:0.4+survival:0.2/fixed:0.55+survival:0.2` (r76 X2's solo side + X3's stricter multi side);
- CP2 = control.

| Boot | C1 tok/s, step ms, tokens / rows per step | C6 tok/s (warm-up / waves) | C6 draft / forward / finish | C6 tokens per step, ms per committed token | 25k tok/s, forward | Prime wall s | Fills coding / C1 / 25k |
|---|---|---|---|---|---|---:|---|
| CC (r77 image, r76 env, §3) | 327.4, 18.89, 6.19 / 7.43 | 514.9 (463.5 / 500.5 / 529.3) | 6.72 / 40.70 / 1.42 | 21.873, 2.233 | 735.7, 39.23 | 211.6 | 10,439 / 908 / 2,677 |
| CP1 | **331.4, 18.66**, 6.19 / 7.43 | 526.1 (467.4 / 507.9 / 544.4) | 6.38 / 40.37 / 1.40 | 21.839, 2.205 | 734.2, 39.07 | 210.9 | 10,393 / 913 / 2,702 |
| **XP** | 331.4, 18.67, 6.19 / 7.43 | 523.7 (463.5 / 505.3 / 542.2) | 5.79 / **38.05** / 1.35 | 21.333, **2.118** | **729.1**, 39.89 | 217.9 | 10,275 / 939 / 2,620 |
| CP2 | **331.4, 18.67**, 6.19 / 7.43 | 536.0 (470.1 / 535.8 / 536.2) | 6.39 / 40.15 / 1.38 | 21.839, 2.194 | 734.4, 39.16 | 218.1 | 10,410 / 913 / 2,687 |

**Gates.**

| Gate | Result |
|---|---|
| Hashes | identical in every phase (`check.py` PASS) ✓ |
| C1 not worse than both | 18.67 against 18.66 / 18.67 ✓ (the solo side is unchanged) |
| C6 forward or per committed token better than both | per committed token 2.118 against 2.205 / 2.194 (−3.7 %), `forward_ms` 38.05 against 40.37 / 40.15 ✓ |
| 25k ≥ −0.5 % | 729.1 against 734.2 / 734.4 = **−0.7 % ✗** |
| C6 fills per committed token ≤ 1.05× | ×0.99 ✓ |

- The C6 client rate does not move: 523.7 against 526.1 / 536.0, with waves within 0.5 % of CP1's. The per-token gain is in the multi-session step accounting (fewer verify rows, 0.51 fewer tokens per step).
- The prime wall (217.9) sits with CP2's 218.1, so it is noise.
- **Verdict: not promoted** (25k gate). This is the same trade as r76's X3 (C6 per token better, 25k worse), smaller on both sides. The 25k workload (six sessions at ~25k with long drafts: 33 rows per step) loses more accepted tokens to the stricter multi threshold than the step saves.
- **Next:** a multi side between 0.5 and 0.55, or a width-dependent multi side (stricter only when the step's rows exceed a bound). Replay first, calibrated at the r77 step.

**Cold confirmation of the promoted kernel set.** CP1 / CP2 against CC: same image and driver, a different session, so this is a cross-session comparison, not a bracket.
- C1: 18.89 → 18.66 / 18.67 ms (327.4 → 331.4 tok/s, +1.2 %).
- C6 ms per committed token: 2.233 → 2.205 / 2.194; draft + forward + finish 48.84 → 48.15 / 47.92.
- 25k: 735.7 → 734.2 / 734.4 (flat).
- Hashes identical.

This matches the warm XA deltas (C1 −0.22, C6 d+f+f −0.7 ms).

## 7. Decisions and rollout

- **Promoted:**
  - image `tp2-r77-20261207` (= `tp2-r77-cand-20261207`, `sha256:f66221cf…`; `latest` retagged);
  - `DS4_INDEX_SCORE_EPILOGUE=2`;
  - `DS4_HEAD_TOKEN_TILES=8`;
  - `DS4_STABLE_DOT_WS_R=8` + `DS4_STABLE_DOT_WS_TB=4`.
- **Not adopted:**
  - `DS4_FAST_ATTN_V3=1` (C1 regression);
  - `DS4_DENSE_GROUPED=1` (flat);
  - `DS4_EXPERT_EPILOGUE_FUSE=1`, `DS4_DRAFT_EXPERT_GROUP=1` (slower);
  - XP policy (25k gate).
  All stay default-off in the image.
- **Files:**
  - `benchmarks/harness/production.env` (+4 keys);
  - `gen_override.py` (4 keys out of EXTRA; `override.yml` regenerated: 159 production / 109 experimental);
  - `deploy/profiles/tp2-prefill.yml` (image + 4 keys);
  - `docs/engine.md` (8 rows);
  - `benchmarks/harness/README.md` (warm-bracket validation, `pre`);
  - `~/llm/model-cli/templates/models/dsv41-flash-rust.yml` + the generated `~/llm/models/dsv41-flash-rust.yml`.
- **Merge:** `candidate/r77` merged into `perf/prefill-round3`. The runtime-flags endpoint and warm harness are inert for serving unless called. `/admin/flags` is authenticated like `/metrics` (401 without or with a wrong key).
- **Rollout:**
  - `go run . sync` ×2, `model-cli stop`, `model-cli switch dsv41-flash-rust`.
  - Container on `tp2-r77-20261207`, 157 `DS4_*` keys; `docker exec … env` shows the 4 new keys.
  - `GET /admin/flags`: generation 0 with the 4 values, `DS4_FAST_ATTN_V3` unset.
  - Smoke: direct 17×23 = 391; LiteLLM `DeepSeek V4.1 Flash (Rust TP2)` → "Paris". Xid 519.
- **Production after r77 (cold, CP1 / CP2):**
  - C1 404k **331.4 tok/s (18.66–18.67 ms per step)**; vLLM 272;
  - C6 404k `forward_ms` 40.15–40.37 (log-line source, comparable with r76's 40.73), 526–536 tok/s;
  - 25k 734.

## 8. Plateau estimate (roofline §2 method)

Traced C6 path families after r77 (GC + promoted deltas), headroom to each family's realistic target:

| Family | C6 now (traced) | C6 left | C1 left | Next exact mechanism |
|---|---:|---:|---:|---|
| Attention core | 1.73 | ~0.5 (v3 measured −0.44 / −0.53 untraced) | 0 (v3 costs +0.1 at C1) | v3 above a row threshold, v2 below |
| C6 heads (`TokenTiles = 8` done) | 1.27 | ~0.5 | ~0.05 | the remaining 2× weight re-read at 6 tiles |
| Indexer score (epilogue 2 done) | 1.26 | ~0.25 | ~0.05 | mode 3 (not measured) |
| Indexer top-k select | 0.53 | ~0.3 | ~0.1 | scorer-fused threshold |
| Router + HC `stable_dot` (R8 / TB4 done) | 0.87 | ~0.3 | ~0.1 | shuffle-tree / per-shape R for the router |
| Owner dense grouping | 3.96 | ~0 measured (X3 flat) | ~0 | none by grouping |
| Expert / drafter epilogue fusion | 1.39 + 0.72 | ≤ 0 as built (X5 / X6 slower) | ≤ 0 | needs a different reduction (not last-arrival) |
| Expert `project` | 12.58 | bytes-bound (1.36 TB/s) | | |
| **Sum** | | **~1.9** | **~0.3** | |

- **C1:** XA measured 18.69 / 18.70 ms warm.
  - Exact kernel headroom left is ~0.3 ms, in items of ≤ 0.1 ms each.
  - Host on the C1 path is 2.2–2.6 ms traced (GCC 2.20, GC 2.40).
  - The largest single C1 item left is < 0.3 ms.
- **C6:** ~1.9 ms traced left. The largest single item is the v3 row-threshold dispatch at ~0.5 ms, which is < 1 ms.
- **Plateau rule (next item < 0.3 ms C1 and < 1 ms C6) is met for exact kernel levers.** What remains:
  - launch removal (graphs / device-side hops; ~3,700 launches per C1 step), against the host-bound C1;
  - the expert bytes at C6;
  - speculation policy (§6).

## 9. Not verified / caveats

- **Warm C6 level:** 0.5 ms below the cold arm's like-for-like value (§3). Absolute numbers from warm sessions are not comparable with cold arms; only interleaved deltas are used.
- **X4 is credited on `draft_ms`:** a metric the harness verdict does not use (`forward_ms` only). Two samples agree, and the nsys gate shows the head family −0.25 ms.
- **X7's C6 router per-launch target is missed** (wider grid, fewer launches). Accepted for the C1 gain and a flat C6 path.
- **X2's family target (−0.5) is missed** in absolute terms, for the baseline reason above.
- **No essay / needle / quality probe was run.** All promoted flags are bit-exact (identity tests, hashes identical in every arm and cold boot).
- **Warm-bracket verdict on `forward_ms` only:** it hid X4's drafter gain. A C6 d+f+f metric in `warm_bracket.py`'s verdict would be the fix.

## Files

Raw: [results/agents/r77-20261207/](../results/agents/r77-20261207/).
- Cold drivers (from r76): `session.sh`, `arm.sh`, `watchdog.sh`, `check.py`, `core-compose.yml`, `nsys-light.yml`, `summarize.py`, `tbl76.py`, `analyze_gate.sh` (+ `score_mma_rows`, `fast_qk_g3`, `fast_pv_g3`), `cmp_gate.sh`.
- `run_cc.sh` (CC), `poison.sh` (PZ), `run_gates.sh`, `run_xp.sh`, `runner.log`.
- Per cold boot: `*.meta`, `*.env`, `*.bootlines`, `*.metrics-*.json`, `*.server.log.gz`.
- Gate outputs: `*.gate.txt`, `*.ledger.txt`, `cmp-GC-*.txt`.
- Warm sessions: `warm-x0/`, `warm-k1/`, `warm-ws/`, `warm-k3/` (`runner.log`, `session.json`, `arms.jsonl`, `bracket.txt`, `summary.json`, per-arm phase JSONL and metrics snapshots).
- Not committed: nsys captures, sqlite exports and ledger JSON (`/tmp/r77/nsys`), identity test logs (`/tmp/r77/idtests`).
