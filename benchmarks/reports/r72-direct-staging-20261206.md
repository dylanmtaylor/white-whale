# r72: direct staging and direct TP input (R4-9 stage 1b / 3c) are exact, but flat at C1 and slower at C6: not promoted (2026-12-06)

The candidate was branch `experiment/hop-fusion-direct-staging` at `3a243b6`: main `fae6d6b` plus §10.13 direct staging, reviewed GO, default-off. The session ran 21:05–22:50 PST on GPUs 1 and 2 only:
- CPU checks and the identity tests;
- 1 poison boot;
- a 5-boot bracket;
- a diagnostic nsys pair (full gate boots), plus a C1-only pair.

## Verdict

- **Not promoted.** No arm beats both controls on C1 step or C6 `forward_ms`. Production stays on `ds4-flash-rs:tp2-r71-20261206` (r71 env, unchanged).
- **Merged anyway.** The branch is merged into `perf/prefill-round3` (`c24d37f`), because the control reproduces production: D 23.02 ms / 53.60 ms against r71's 23.03 / 53.76. All three flags stay default-off.
- **Exact everywhere.** Both identity tests pass, and their negative controls see the poison. The poison boot ran 547,112 checks with 0 failures. Hashes are identical in every arm and phase.
- **No faults.** Xid 17 → 17, no core, no fatal line, no `recovery=exhausted`, 0 hop timeouts, 0 order violations. `staging_direct` = `staging_fused` and `x_push` = 0 in X1 and X2.
- **The mechanism works as designed.** Push launches per C1 step fall 167.5 → 87.7 and push kernel time falls 1.21 → 0.89 ms. The peer's staging wait per layer drops by ~5 µs (C1) to ~8 µs (C6).
- **The C1 gain was not there to take.** With r71's collect in production, only 0.42 ms of SM push wire was on the C1 critical path, and removing the staging / `wq_b` pushes took 0.05 ms off its attention part. The same-state traced C1 step is flat (24.51 → 24.54 ms), and `expand_prepare` and `route_topk` do not stall at C1.
- **C6 pays for the owner-side stores.** `expand_prepare` goes from 15.1 / 15.8 µs to 21.8 / 21.5 µs mean (the ~960 KB remote `x` store inside the kernel). `residual/hc/engram` on the C6 path rises +0.25 / +0.26 ms per device, against −0.37 ms of push wire and router/shared/staging, so the traced C6 step is +0.86 ms. This is the r71 X2 risk pattern again: SM remote stores over PCIe inside a producing kernel. It is milder here, because the store is ~1 MB once per layer, not every expert pass.

| Fixture | C | X1 staging direct | X2 X1 + TP input direct | X3 X2 + `X_ROWS=16` | D |
|---|---:|---:|---:|---:|---:|
| C1 404k step ms | 23.19 | 23.06 | 23.02 | 23.05 | 23.02 |
| C1 404k tok/s | 273.3 | 274.9 | 275.4 | 275.0 | 275.4 |
| C6 404k `forward_ms` | 53.62 | 54.53 | 53.96 | 53.52 | 53.60 |
| C6 404k tok/s (±8 %) | 423.3 | 408.6 | 421.9 | 403.5 | 421.7 |
| 25k C6 tok/s | 568.9 | 569.1 | 581.3 | 579.3 | 572.4 |
| 25k `forward_ms` | 52.22 | 52.56 | 51.97 | 52.70 | 52.05 |

## Step 1: CPU checks (worktree `/tmp/ds4-direct-staging`, `CARGO_TARGET_DIR=/tmp/ds4-direct-staging-target`)

- **Test suite.** `CUDA_VISIBLE_DEVICES= cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: **262 passed** (77 ignored) in the main binary and **10 passed** (1 ignored) in `hop_fusion_stage0` (`cpu-suite.log`).
- **Pressure harness.** `tests/run_moe_pressure.sh <libds4.a>` exits 0 with all modes, including `hop-staging-direct`. Its output is identical to r71's (`moe-pressure.log`; the "terminating worker" lines are the injected-failure cases).
- **Overrides.** `gen_override.py` reproduces `override.yml` byte for byte (140 production, 103 experimental).
- **Merge fallout: none.** The main merge `3a243b6` touched no code (`git diff 03b01a9 3a243b6 -- src native build.rs Cargo.*` is empty). The hand-merged `engine.md` rows are consistent.

## Step 2: identity tests (production stopped, no server, GPUs 1/2; `idtests.sh`, `id-*.log`, `idtests.out`)

| Test | Result |
|---|---|
| `moe::tests::cuda_hop_fusion_staging_direct_matches_copy` | `ok` |
| `runtime::parallel_dense::tests::cuda_hop_fusion_tp_input_direct_matches_copy` (`DS4_TEST_PACK=/mnt/models/dsv41-flash-exl3`) | `ok` |
| `moe::tests::cuda_hop_fusion_staging_matches_copy` (stage 1, re-run) | `ok` |
| `moe::tests::cuda_hop_fusion_collect_matches_copy` (stage 2, re-run) | `ok` |

- **Staging test.** It runs copy / direct / x-push / no-wait in flag and event mode, at 6 and 48 rows, 3 rounds each.
  - Peer routes and `x`, the landing, and the owner's own `x` and routes are bit-identical to the copy path.
  - The expert-output region does not move.
  - The test asserts that the no-wait negative control reads the poison in every row, with `skipped_waits == 6`.
- **TP-input test.** It asserts the same for the `wq_b` input (`skipped_waits == 24`, "negative control's peer half matched" never fired).

## Steps 3–4: image and poison boot

- **Image:** `ds4-flash-rs:tp2-r72-cand-20261206` (`sha256:11c7dc96…`, revision `3a243b6`, binary `0cb9ebbf…`). With the three flags unset it runs r71's code paths, so C and D are production on this image.
- **Poison boot PF** (production flags + `DS4_HOP_FUSION_STAGING=direct DS4_HOP_FUSION_TP_INPUT=direct DS4_DECODE_ARENA_POISON=1`, cold 404k prime + one C6 wave):
  - 547,112 poison checks, 0 failures. Arena v2 survivors, foreign-thread and disabled steps are all 0.
  - Hashes: prime 6/6, C6 12/12.
  - Hop fusion: `staging_direct` 16,800 = `staging_fused`, `x_push` 0, `tp_input_direct` 16,800, timeouts 0, violations 0.
  - Boot line: `hop fusion: staging,tp,collect (mode flag, rows <= 48, landing 11.1 MiB per GPU, direct staging + tp input incl. collect 5.6 MiB, collect push, spin bound 10000 ms)`.

## Step 5: bracket

**Setup.** Every boot ran the worktree's `production.env` (= r71 production) plus `DS4_STEP_TIMING=1 DS4_MOE_STATS=0`, at 600 W, with a fresh prefix tier, GPU core dumps, the hang watchdog and the env check. One boot per arm, in the order C / X1 / X2 / X3 / D. The samples are r71's: prime 1, C6 404k 2 waves + warm-up, C1 404k 2 + warm-up, 25k C6 1 + warm-up.

X3 is the cap arm. `pick-x3.py` ran it because X1's C6 forward was more than 0.3 ms above C (rule: C + 0.3 ms).

The drivers are r71's, with these changes:
- `check.py` gains `--sd` / `--sdcap` / `--nosd` / `--tpi` / `--notpi`, and its boot regex now takes the whole line;
- `session.sh` lazy specs can print `SKIP`;
- new `pick-x3.py`, `kstats.py` and `cpdiff.py`.

| Arm | Prime wall s | C6 tok/s (warm-up / waves) | C6 draft / forward / finish ms | C1 tok/s (warm-up / waves) | C1 step ms | 25k tok/s (warm-up / wave) | Hashes prime / C6 / C1 / 25k |
|---|---:|---|---|---|---:|---|---|
| C | 219.3 | 423.3 (366.9 / 424.4 / 422.2) | 7.18 / 53.62 / 1.93 | 273.3 (271.4 / 273.5 / 273.2) | 23.19 | 568.9 (600 / 569) | 6/6, 18/18, 3/3, 2/2 |
| X1 | 218.9 | 408.6 (364.9 / 399.7 / 417.5) | 7.24 / 54.53 / 1.90 | 274.9 (271.9 / 274.6 / 275.2) | 23.06 | 569.1 (594 / 569) | identical |
| X2 | 219.1 | 421.9 (367.6 / 422.4 / 421.4) | 7.12 / 53.96 / 1.92 | 275.4 (272.8 / 275.3 / 275.4) | 23.02 | 581.3 (607 / 581) | identical |
| X3 | 218.2 | 403.5 (376.8 / 388.0 / 418.9) | 6.81 / 53.52 / 1.90 | 275.0 (273.6 / 274.9 / 275.0) | 23.05 | 579.3 (584 / 579) | identical |
| D | 219.3 | 421.7 (367.2 / 419.9 / 423.5) | 7.21 / 53.60 / 1.90 | 275.4 (272.3 / 275.3 / 275.4) | 23.02 | 572.4 (599 / 572) | identical |

**Noise and comparability.**

- **Controls.** C and D agree on C6 forward within 0.02 ms. Their C1 spread is 0.17 ms (r71: 0.01), because C's two measured C1 waves ran at 273.5 / 273.2 while every later arm ran 274.6–275.4. D reproduces r71's production arm (23.03 ms, 53.76 ms).
- **C1 differences.** Every arm commits 6.35 C1 tokens per step, so the C1 differences are step time. Against D they are 0.00 to +0.04 ms.
- **C6 tok/s** spreads 403–423 among arms with forward 53.5–54.5 ms: the usual ±8 % wave noise.

**Expert fills against the control mean, free-VRAM floors and allocation-retry lines:**

| Arm | Fills prime / coding / C1 / 25k | Free-VRAM floor GPU 1 / GPU 2 (MiB, min over phases) | MoE allocation-retry lines |
|---|---|---|---:|
| C | 1.00 / 1.00 / 1.00 / 0.99 | 458 / 398 | 9 |
| X1 | 1.00 / 1.00 / 1.00 / 1.00 | 184 / 572 | 6 |
| X2 | 1.00 / 1.00 / 0.99 / 1.00 | 414 / 654 | 7 |
| X3 | 1.01 / 1.00 / 1.00 / 0.98 | 210 / 320 | 8 |
| D | 1.00 / 1.00 / 1.00 / 1.01 | 556 / 368 | 5 |

The landings are unchanged (11.1 MiB per GPU). The floors move with the lazily grown expert cache, as in r71. No OOM, no `recovery=exhausted`, no scratch recovery.

**Hop fusion counters per phase** (`staging_direct` / `x_push` / `staging_fused`, `tp_input_direct`, and the mean poller wait per event for staging / TP / collect in µs):

| Arm | prime | coding (C6) | C1 | 25k |
|---|---|---|---|---|
| C | 0 / 0 / 1,280; 0; 52.9 / 55.9 / 54.7 | 0 / 0 / 23,520; 0; 86.1 / 93.9 / 49.4 | 0 / 0 / 14,400; 0; 54.9 / 54.2 / 18.0 | 0 / 0 / 13,800; 0; 79.5 / 75.4 / 44.6 |
| X1 | 1,320 / 0 / 1,320; 0; 50.8 / 55.5 / 53.5 | 23,480 / 0 / 23,480; 0; 78.2 / 93.8 / 50.8 | 14,400 / 0 / 14,400; 0; **49.0** / 54.9 / 16.9 | 13,760 / 0 / 13,760; 0; 70.9 / 75.3 / 47.3 |
| X2 | 1,280 / 0 / 1,280; 1,280 | 23,400 / 0 / 23,400; 23,400; 79.2 / 93.6 / 50.6 | 14,400 / 0 / 14,400; 14,400; **48.6** / 54.3 / 17.2 | 13,800 / 0 / 13,800; 13,800; 71.7 / 75.1 / 45.4 |
| X3 | 1,000 / 280 / 1,280; 1,280 | 5,880 / 17,600 / 23,480; 23,480; 86.5 / 93.6 / 48.8 | 14,400 / 0 / 14,400; 14,400; 50.5 / 54.1 / 17.9 | 1,240 / 12,600 / 13,840; 13,840 |
| D | 0 / 0 / 1,280; 0 | 0 / 0 / 23,400; 0; 85.3 / 93.9 / 49.2 | 0 / 0 / 14,400; 0; 53.5 / 54.5 / 17.7 | 0 / 0 / 14,040; 0 |

- **Whole boot, every arm:** `hop_fusion_enabled` 1, timeouts 0, order violations 0, every `fallback_other` 0, `collect_fused` = `staging_fused` at C1 and coding.
- **The direct gates hold:** `staging_direct` = `staging_fused` and `staging_direct_x_push` = 0 in every phase of X1 / X2. X3 pushes `x` exactly in the steps wider than 16 rows (C6 coding 75 %, 25k 91 %), as designed.
- **`tp_input_direct` = `staging_fused`, not `tp_fused / 2`:** 40 `wq_b` calls per step-layer pair on the backbone. `tp_fused` (2.2× that) also counts `wo_b` and other fused TP shapes. The `wq_b` share is exact: every backbone `wq_b` call took the direct input.
- **TP waits do not change** with the direct `wq_b` input (54.3 against 54.2 / 54.5 µs at C1). The staging wait drops ~5 µs per layer at C1 and ~7 µs at C6 (the peer has `x` sooner), but that wait is not on the step's critical path.

## Step 5 gates (net win against both controls, nothing worse beyond noise, prime within 3 %, hashes identical, fills ≤ 1.05×, no faults)

| Gate | X1 staging direct | X2 + TP input direct | X3 + `X_ROWS=16` |
|---|---|---|---|
| C1 step (controls 23.19 / 23.02) | 23.06: −0.13 / +0.04 (not better than D) | 23.02: −0.17 / 0.00 (not better than D) | 23.05: −0.14 / +0.03 |
| C6 `forward_ms` (53.62 / 53.60) | 54.53: **+0.91 / +0.93** | 53.96: +0.34 / +0.36 | 53.52: −0.10 / −0.08 (flat) |
| 25k (568.9 / 572.4) | 569.1: flat | 581.3: +2.2 / +1.6 % | 579.3: +1.8 / +1.2 % |
| Prime wall (219.3 / 219.3) | −0.2 % | −0.1 % | −0.5 % |
| Hashes | identical | identical | identical |
| Fills (max) | 1.00 | 1.00 | 1.01 |
| Faults | none | none | none |
| Counters / boot line | `direct staging`, x_push 0 | `direct staging + tp input`, x_push 0 | `direct staging (x up to 16 rows) + tp input` |
| Poison | (PF covers X2 ⊇ X1) | clean (PF) | not run (the cap only selects the push path that stage 1 already ran) |
| **Result** | **fail: C6 regression, C1 flat** | **fail: no C1 / C6 gain, C6 slightly worse** | **flat: no gain** |

## Step 6: nsys (diagnostic, not a promotion gate: no arm beat both controls)

Two full gate boots ran on the same image with `DS4_NVTX=1`: GC (production r71 env) and GX2 (X2 config). GX2's C1 capture held no kernel records (the known empty-capture artefact). It was recaptured with a C1-only boot (GX2C), alongside a same-state C1-only control (GCC). All four boots passed their checks.

The ledgers are `G*-c{1,6}.idle-ledger.{txt,json}`, the kernel stats `G*-c{1,6}.kstats.json` (`kstats.py`), and the diffs come from `cpdiff.py`. Captures and SQLite exports are in `/tmp/r72-nsys`, not committed.

**Hop and producer kernels per step (both GPUs; launches per step, mean µs):**

| Kernel | GCC-c1 | GX2C-c1 | GC-c6 | GX2-c6 |
|---|---|---|---|---|
| `hop_push_kernel` | **167.5**, 7.2 µs, 1.21 ms | **87.7**, 10.2 µs, 0.89 ms | **192.3**, 23.0 µs, 4.39 ms | **113.0**, 30.3 µs, 3.42 ms |
| `hop_signal_kernel` | 87.7 | 167.4 | 114.4 | 189.7 |
| `expand_prepare` dev0 / dev1 (mean µs) | 14.08 / 14.10 | 14.18 / 14.30 | 15.07 / 15.77 | **21.81 / 21.53** |
| `expand_prepare` p50 dev0 / dev1 | 12.45 / 12.26 | 12.54 / 12.54 | 15.84 / 16.03 | **20.59 / 17.60** |
| `route_topk_kernel` dev0 / dev1 (mean µs) | 10.60 / 10.72 | 10.89 / 10.96 | 11.42 / 11.47 | 11.74 / 11.96 |
| `normalize_rows` dev0 / dev1 (mean µs) | 4.27 / 4.70 | 4.33 / 4.74 | 3.36 / 4.48 | 3.98 / 4.91 |

- **Pushes −80 per step at C1 and −79 at C6:** the 40 staging and 40 `wq_b`-input pushes are gone, replaced by signals.
  - The brief's "128 → ~48" was counted on r70. r71's collect adds 38 pushes per step, so the r71-based expectation was 166 → ~86, which is what we got.
  - The remaining pushes (collect, `wo_b` input, tail) are the larger ones, so their mean rises.
- **C1: no new stall.** `expand_prepare` +0.1–0.2 µs, `route_topk` +0.3 µs, `normalize_rows` +0.05 µs.
- **C6: `expand_prepare` +6–7 µs mean** (≈ +12 µs per FFN call; about half the `expand_prepare` launches are the attention-side ones, which store nothing remotely). This is the remote store of the 48-row `x` (~960 KB) from inside the kernel, design doubt 1.

**Critical path (traced step):**

| Capture | Step | Kernels | Copies | Host | Hops | Back-to-back |
|---|---:|---:|---:|---:|---:|---:|
| GCC-c1 (C1-only, control) | 24.51 | 20.69 | 0.80 | 1.44 | 0.08 | 1.51 |
| GX2C-c1 (C1-only, X2) | 24.54 | 20.75 | 0.80 | 1.41 | 0.08 | 1.50 |
| GC-c6 | 66.03 | 58.19 | 1.53 | 3.46 | 0.13 | 2.72 |
| GX2-c6 | 66.89 | 58.87 | 1.51 | 3.62 | 0.13 | 2.77 |

- **C1:** SM push wire on the path is 0.42 → 0.41 ms: attention −0.05, plus +0.04 of new `SM push wire (moe_entry)` rows that were not identified. Everything else is within ±0.03 ms, and hop latency stays at 0.08 ms. The pushes that left were not on the C1 critical path: the staging push already overlapped the shared expert on the side stream, and the peer's earlier `x` only shortens a poller wait that the path does not run through.
- **C6:**
  - Costs: `residual/hc/engram` (where `expand_prepare` sits) +0.25 / +0.26 ms per device on the path; flag wait `res_launch` +0.15.
  - Savings: router/shared/staging −0.21 and SM push wire (attention) −0.16.
  - Net: +0.86 ms traced, consistent with X2's +0.35 ms and X1's +0.9 ms bracket forward.

## Step 7: production

- **No promotion.** Image and env unchanged: `dsv41-flash-rust` = `ds4-flash-rs:tp2-r71-20261206`, r71 env. `deploy/profiles/tp2-prefill.yml`, `production.env`, `gen_override.py` and the `~/llm` template are not touched.
- **Merged** `experiment/hop-fusion-direct-staging` into `perf/prefill-round3` (`c24d37f`, because the control reproduces production). The three flags stay experimental, unset = push.
- **`docs/engine.md`:** the `DS4_HOP_FUSION_STAGING`, `_STAGING_X_ROWS` and `_TP_INPUT` rows carry the r72 results.
- **Live after the session** (restored by the harness with `model-cli switch dsv41-flash-rust`): `dsv41-flash-rust ds4-flash-rs:tp2-r71-20261206`, healthy.
  - Boot line: `hop fusion: staging,tp,collect (mode flag, rows <= 48, landing 11.1 MiB per GPU incl. collect 5.6 MiB, collect push, spin bound 10000 ms)`.
  - `docker exec … env`: `DS4_HOP_FUSION=staging,tp,collect`, `_MODE=flag`, `_TP_RETURN=direct`, `DS4_HC_SIDE_STREAM=1`, `DS4_PROMPT_BUFFER_RELEASE=1`, `DS4_SPEC_K_SOLO=9`.
  - LiteLLM smoke (`DeepSeek V4.1 Flash (Rust TP2)`): "Paris", `end_turn`.
  - `/metrics`: `hop_fusion_enabled` 1, timeouts 0, order violations 0, every `fallback_other` 0. Xid 17.
- **Prefix tier:** the harness tier (`r72-20261206/prefix-scratch`, 2.1 GiB) is deleted. No GPU core was written in any boot.

## Not verified

- **One boot per arm,** 2 measured waves at C6 and C1, 1 at 25k. The C6 step-timing figures come from one window per arm. X2's 25k +1.6 / +2.2 % is a single wave.
- **X3 had no poison boot of its own.** The cap only switches wide steps to stage 1's side-stream `x` push, which r70/r71 poison-checked.
- **No whole-layer GPU test of the producer → signal ordering** with 2–3 kernels in between (doubt 3). Covered by the identity tests (the signal is issued after the producers there too), the poison boot and the bracket hashes.
- **Long-context quality gates** were not re-run (nothing changed in production).

## Next steps

- **R4-9 stage 1b / 3c, as built, is closed for promotion.** The C1 push wire it removes is off the critical path since r71, and the owner-side `x` store costs at C6.
- **If producer stores come back:** move only the routes direct and keep the `x` push (route-only direct staging; not built), or store `x` from a later kernel off the owner's path. The `wo_b` input (doubt 5) is not worth building on these numbers.
- **What the C1 path now holds** (GCC-c1): expert pass 5.9 ms; attention + indexer 7.1 ms; back-to-back gaps 1.45 ms (≈ 20 µs × 20 in owner attention); head/sampling/drafter 1.9 ms plus 0.56 ms step-tail host; router/shared/staging 2.3 ms. These are r71's "next candidates" list, unchanged.
