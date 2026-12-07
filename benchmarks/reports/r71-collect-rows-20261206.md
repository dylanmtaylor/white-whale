# r71: hop fusion stage 2 (collect) promoted; `DS4_HOP_FUSION_ROWS=128` flat; collect `direct` rejected (2026-12-06)

Branch `experiment/hop-fusion-collect` at `e2ca308` (main + R4-9 stage 2, reviewed GO, default-off), plus `0858e70` (an `engine.md` row left over from the main merge). The session ran 19:00–21:20 PST on GPUs 1 and 2 only: 3 poison boots, a 6-boot bracket and 4 nsys gate boots (2 full, 2 C1-only), plus the identity tests.

## Verdict

- **`DS4_HOP_FUSION=staging,tp,collect` (push mode) is promoted.** Production runs `ds4-flash-rs:tp2-r71-20261206` (= `tp2-r71-cand-20261206`, `sha256:f0998eb8…`, revision `0858e70`) with r70's env and `collect` added to `DS4_HOP_FUSION`.
- **C1 404k: 23.03 ms per step (275.2 tok/s), against 23.75 / 23.74 ms in the controls (−0.72 ms, +3.1 %).** That beats the 23.3 ms target (vLLM's 272 tok/s) by 0.27 ms.
- **C6 404k `forward_ms` 54.97 / 54.89 → 53.76 ms (−1.2 ms).** 25k C6 565.9 / 563.0 → 581.9 (+2.8 / +3.4 %).
- **Outputs are identical in every arm and phase.** No faults: Xid 17 → 17, no core, no fatal line, no `recovery=exhausted`, no hop-fusion timeout or order violation, silent watchdog.
- **`DS4_HOP_FUSION_COLLECT=direct` is exact but much slower** (C1 32.49 ms, C6 forward 91.5 ms). The expert passes' remote stores over PCIe stretch them. Rejected.
- **`DS4_HOP_FUSION_ROWS=128` is flat** alone (X3) and on top of collect (X4), although it removes most row fallbacks. Not deployed.

| Fixture | C | X1 collect push | X2 collect direct | X3 ROWS=128 | X4 X1 + ROWS=128 | D |
|---|---:|---:|---:|---:|---:|---:|
| C1 404k step ms | 23.75 | **23.03** | 32.49 | 23.72 | 23.05 | 23.74 |
| C1 404k tok/s | 266.9 | **275.2** | 195.1 | 267.2 | 275.1 | 267.0 |
| C6 404k `forward_ms` | 54.97 | **53.76** | 91.54 | 54.76 | 53.70 | 54.89 |
| C6 404k tok/s (±8 %) | 405.5 | 413.3 | 257.7 | 399.3 | 412.3 | 413.3 |
| 25k C6 tok/s | 565.9 | **581.9** | 421.7 | 569.8 | 581.5 | 563.0 |

## Step 1: CPU checks (worktree `/tmp/ds4-hop-collect`, `CARGO_TARGET_DIR=/tmp/ds4-hop-collect-target`)

- `CUDA_VISIBLE_DEVICES= cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: **259 passed** (75 ignored) in the main binary, **10 passed** (1 ignored) in `hop_fusion_stage0` (`cpu-suite.log`).
- `tests/run_moe_pressure.sh <libds4.a>`: exit 0, all modes including `hop-collect` (`moe-pressure.log`; the "terminating worker" lines are the injected-failure cases).
- `gen_override.py` reproduces `override.yml` byte for byte.
- **Merge fallout:** one, in `docs/engine.md`: the hand-merged `DS4_HOP_FUSION` row read "`collect` (stage 2, stage 2, is not built: startup error)" and listed only `staging`, `tp` as arena-audited. Fixed in `0858e70`. No code fallout.

## Step 2: identity tests (production stopped, no server, GPUs 1/2; `idtests.sh`, `id-*.log`, `idtests.out`)

| Test | Env | Result |
|---|---|---|
| `moe::tests::cuda_hop_fusion_collect_matches_copy` | GPUs 1,2 | `ok` |
| same | + `DS4_HOP_FUSION_COLLECT=direct` | `ok` |
| `moe::tests::cuda_hop_fusion_staging_matches_copy` (stage 1, re-run on this branch) | GPUs 1,2 | `ok` |
| `runtime::parallel_dense::tests::cuda_hop_fusion_tp_wire_matches_copy` (stage 3) | `DS4_TEST_PACK=…`, `DS4_HOP_FUSION_TP_RETURN=direct` | `ok` |

- The collect test runs the copy path, fused **push**, fused **direct** and the **no-wait negative control** in one pass, in flag and event mode, at 6 tokens (half the slots on the peer) and 48 tokens (all 288 slots, two scatter launches), two rounds each. `weighted` and the final `ds_moe_finish` outputs are bit-identical to the copy path in push and direct.
- The negative control (owner poll skipped behind a 20 ms late producer) scattered the poison into every peer slot, and the skipped-wait count matched, so the harness sees races.
- The test does not read `DS4_HOP_FUSION_COLLECT`; the second run is a repeat. Design doubt 2 stands: the direct "expert pass" in the test is a copy-engine P2P write, not SM stores from `rotate_output`.

## Steps 3–4: image and poison boots

- **Image:** `ds4-flash-rs:tp2-r71-cand-20261206` built from `0858e70` (binary from `/tmp/ds4-hop-collect-target`). With `collect` absent from `DS4_HOP_FUSION` it runs r70's code paths, so C and D are production on this image.
- **Poison boots** (`DS4_DECODE_ARENA_POISON=1`, cold 404k prime plus one C6 wave, all r70 production flags):

| Arm | Flags | Poison checks | Failures | Prime / C6 hashes | Hop fusion |
|---|---|---:|---:|---|---|
| **PA** | **all production flags together** (HC side stream, prompt release, `staging,tp` flag/direct, arena v2, early staging, fetch split) | 547,974 | 0 | 6/6, 12/12 | timeouts 0, violations 0, other fallbacks 0 |
| PC | PA + `collect` (push) | 548,190 | 0 | 6/6, 12/12 | `collect_fused` 16,791 (`staging_fused` 16,800), `collect_fallback_other` 0 |
| PD | PA + `collect`, `DS4_HOP_FUSION_COLLECT=direct` | 548,960 | 0 | 6/6, 12/12 | `collect_fused` 16,873, `collect_fallback_other` 0 |

- PA closes r70's open point: the three r70 flags had only been poison-checked one at a time.
- Boot line (PC): `hop fusion: staging,tp,collect (mode flag, rows <= 48, landing 11.1 MiB per GPU incl. collect 5.6 MiB, collect push, spin bound 10000 ms)`, as in design §10.12.5.
- Arena v2 in all three: survivors, foreign-thread and disabled steps 0; no `POISON CHECK FAILED`.

## Step 5: bracket

**Setup.** Every boot ran the worktree's `production.env` (= r70 production) plus `DS4_STEP_TIMING=1 DS4_MOE_STATS=0`, 600 W, a fresh prefix tier, GPU core dumps, the hang watchdog and the env check (`<label>.env`: the arms differ from C only in the `DS4_HOP_FUSION*` lines). One boot per arm, order C / X1 / X2 / X3 / X4 / D. X4's collect mode was chosen when X4 was reached (`pick-x4.py`: lower C1 step, X1 23.03 against X2 32.49 → push). Samples per boot:

- prime: 1 (cold six-client 404k);
- C6 404k (`tools/long_decode.py --clients 6 --output 768 --rounds 2`): 2 measured waves plus a warm-up;
- C1 404k (`--clients 1 --rounds 2`): 2 measured waves plus a warm-up;
- 25k C6 (`tools/edit_scaling.py --clients 6 --waves 2 --vary 7`): 1 measured wave plus a warm-up.

Drivers in `../results/agents/r71-20261206/` are r70's with: `check.py` `--hf` accepting any channel list, plus `--hfc` / `--nohfc` / `--hfcmode` / `--rows` gates and staging / TP `fallback_other == 0` as a failure; `session.sh` lazy `@file` specs; `pick-x4.py`.

| Arm | Prime wall s | C6 tok/s (warm-up / waves) | C6 draft / forward / finish ms | C1 tok/s (warm-up / waves) | C1 step ms | 25k tok/s (warm-up / wave) | 25k forward | Hashes prime / C6 / C1 / 25k |
|---|---:|---|---|---|---:|---|---:|---|
| C | 218.8 | 405.5 (368.9 / 397.0 / 413.9) | 6.82 / 54.97 / 1.90 | 266.9 (264.6 / 266.8 / 267.1) | 23.75 | 565.9 (596 / 566) | 53.09 | 6/6, 18/18, 3/3, 2/2 |
| **X1 collect push** | 218.6 | 413.3 (370.8 / 403.7 / 423.0) | 7.32 / **53.76** / 1.90 | **275.2** (274.4 / 275.0 / 275.4) | **23.03** | **581.9** (616 / 582) | 51.30 | identical |
| X2 collect direct | 219.9 | 257.7 (242.0 / 253.8 / 261.6) | 7.35 / 91.54 / 2.81 | 195.1 (193.7 / 194.9 / 195.3) | 32.49 | 421.7 (454 / 422) | 83.03 | identical |
| X3 ROWS=128 | 219.5 | 399.3 (371.7 / 383.7 / 414.9) | 6.88 / 54.76 / 1.91 | 267.2 (265.1 / 266.9 / 267.5) | 23.72 | 569.8 (602 / 570) | 52.59 | identical |
| X4 X1 + ROWS=128 | 217.7 | 412.3 (378.5 / 401.2 / 423.4) | 6.79 / 53.70 / 1.91 | 275.1 (273.3 / 275.0 / 275.1) | 23.05 | 581.5 (621 / 582) | 51.34 | identical |
| D | 218.2 | 413.3 (363.8 / 413.5 / 413.0) | 7.31 / 54.89 / 1.89 | 267.0 (264.3 / 266.8 / 267.2) | 23.74 | 563.0 (600 / 563) | 53.09 | identical |

**Noise and comparability.**

- C and D agree within 0.01 ms on the C1 step and 0.08 ms on C6 forward, and both reproduce r70's X4 (23.74 ms, 54.96 ms): **the control reproduces production.**
- Every arm commits 6.35 C1 tokens per step, so the C1 differences are step time.
- C6 tok/s spreads 399–413 among the arms that share a C6 forward of 53.7–55.0 ms; it is the ±8 % wave noise, as before.

**Expert fills against the control mean (C, D), MiB floors and allocation-retry lines:**

| Arm | Fills prime / coding / C1 / 25k | Free-VRAM floor GPU 1 / GPU 2 (MiB, min over phases) | MoE allocation-retry lines |
|---|---|---|---:|
| C | 1.00 / 1.00 / 1.00 / 1.00 | 400 / 744 | 6 |
| X1 | 0.98 / 0.99 / 1.00 / 1.00 | 302 / 666 | 7 |
| X2 | 0.98 / 0.99 / 1.00 / 0.98 | 520 / 848 | 6 |
| X3 | 0.98 / 0.99 / 1.01 / 1.03 | 114 / 420 | 10 |
| X4 | 0.98 / 0.99 / 1.00 / 0.97 | 518 / 428 | 6 |
| D | 1.00 / 1.00 / 1.00 / 1.00 | 112 / 542 | 10 |

- The floors move by hundreds of MiB between the two identical controls (C 400, D 112 on GPU 1): the lazily grown expert cache sets them, not the landings. The landing sizes are exact from the boot lines: 5.4 MiB per GPU (production), **11.1 MiB with collect** (+5.6), **14.5 MiB at ROWS=128** (+9.1), **29.5 MiB for collect at ROWS=128** (+24.1, collect 15.0).
- No OOM, no `recovery=exhausted`, no scratch recovery in any arm.

**Hop fusion counters per phase (fused / row fallbacks, fallback share):**

| Arm | Phase | staging | TP | collect fused / rows / other | collect wait per layer (µs, GPU-measured) |
|---|---|---|---|---|---:|
| C (D the same) | prime | 1,280 / 280 (17.9 %) | 3,206 / 574 (15.2 %) | – | – |
| | coding | 23,360 / 360 (1.5 %) | 63,758 / 738 (1.1 %) | – | – |
| | C1 | 14,400 / 0 | 31,680 / 0 | – | – |
| | 25k | 13,800 / 4,760 (25.6 %) | 40,590 / 9,758 (19.4 %) | – | – |
| X1 | prime | 1,280 / 280 | 3,206 / 574 | 1,273 / 280 / 0 | 55.8 |
| | coding | 23,400 / 360 | 63,858 / 738 | 23,400 / 360 / 0 | 49.2 |
| | C1 | 14,400 / 0 | 31,680 / 0 | 14,400 / 0 / 0 | **17.2** |
| | 25k | 13,840 / 4,720 | 40,678 / 9,676 | 13,840 / 4,720 / 0 | 43.8 |
| X2 | C1 / coding / 25k | as X1 | as X1 | as X1 | **255.9 / 903.1 / 795.3** |
| X3 | prime | 1,440 / 160 (10.0 %) | 3,540 / 328 (8.5 %) | – | – |
| | coding | 23,800 / **0** | 64,690 / **0** | – | – |
| | 25k | 17,080 / 1,480 (**8.0 %**) | 47,320 / 3,034 (**6.0 %**) | – | – |
| X4 | coding / C1 / 25k | as X3 | as X3 | 23,800 / 0 / 0; 14,400 / 0 / 0; 17,080 / 1,400 / 0 | 49.9 / 17.4 / 55.7 |

- Whole boot, every arm: `hop_fusion_enabled` 1, `timeouts` 0, `order_violations` 0, `staging` / `tp` / `collect` `fallback_other` 0.
- **`collect_fused` = `staging_fused`** at C1 and coding (every fused staging has peer rows there); the prime is 7–9 short (layers without peer rows, which keep `done`, as designed).
- `*_fallback_rows` still grow after warm-up (wide lookup verifications above the bound, as in r70; the check reports it as WARN). At 128 rows the 25k fallbacks fall from 19–26 % to 6–8 % (the remaining verifications are wider than 128 rows) and C6 coding goes to 0.
- **Why direct loses:** the collect poller's span per layer goes 17 → 256 µs at C1 and 49 → 903 µs at C6. In direct mode the peer's expert passes write their `rotate_output` rows straight into the owner's landing across PCIe; those plain remote stores stall the passes (C6 forward +36.6 ms, finish +0.9 ms). The push mode writes locally and moves the rows in one bulk kernel.

## Step 5 gates (net win against both controls, nothing worse beyond noise, prime within 3 %, hashes identical, fills ≤ 1.05×, no faults)

| Gate | X1 collect push | X2 collect direct | X3 ROWS=128 | X4 X1 + ROWS=128 |
|---|---|---|---|---|
| C1 step (controls 23.75 / 23.74) | **23.03: −0.72 / −0.71 ms** | 32.49: +8.7 | 23.72: −0.03 (flat) | 23.05: −0.70 / −0.69 |
| C6 `forward_ms` (54.97 / 54.89) | **53.76: −1.21 / −1.13** | 91.54: +36.6 | 54.76: −0.2 (flat) | 53.70: −1.27 / −1.19 |
| 25k (565.9 / 563.0) | 581.9: +2.8 / +3.4 % | 421.7: −25 % | 569.8: flat | 581.5: +2.8 / +3.3 % |
| Prime wall (218.8 / 218.2) | −0.0 % | +0.6 % | +0.4 % | −0.4 % |
| Hashes | identical | identical | identical | identical |
| Fills (max) | 1.00 | 1.00 | 1.03 | 1.00 |
| Faults (Xid, core, fatal, exhausted, hang, timeout, violation) | none | none | none | none |
| Counters / boot line | `collect push`, fused = staging fused, other 0 | `collect direct`, other 0 | `rows <= 128` | `rows <= 128`, collect push |
| Poison | clean (PC) | clean (PD) | not run (landing size only) | (PC; ROWS changes only the bound) |
| **Result** | **pass, promoted** | **fail (regression)** | **flat: no gain, not promoted** | **pass, same as X1: ROWS adds nothing** |

X4 is X1 within 0.02 ms / 0.06 ms, so the simpler X1 config (default row bound, 11.1 MiB landing instead of 29.5) is the one promoted.

## Step 6: nsys light-trace gates

**Setup.** Same image, `DS4_NVTX=1`. GC (production r70 env) and GX1 (collect push): cold 404k prime, one captured C6 wave and one captured C1 wave each. **GX1's C1 capture held no kernel records** (the known empty-capture artefact), so it was recaptured with a C1-only boot (GX1C, kind `gatec1`). To compare it in the same state, a C1-only control (GCC) was captured too. Ledgers: `G*-c{1,6}.idle-ledger.{txt,json}`; captures and SQLite exports in `/tmp/r71-nsys` (not committed). Every gate boot passed its checks (hashes, `--hf`, `--hfc`).

### The new baseline profile of production r70 (GC)

**C1 404k, traced step 25.86 ms (critical path, device-0 `gather_embed` to `gather_embed`, 100 steps):**

| Cause | ms per step | Top blocks |
|---|---:|---|
| Kernels | 19.87 | expert pass 6.39 (dev1 3.42, dev0 2.97); owner attention/indexer 3.76; owner attention dense 3.32; head/sampling/drafter 1.89; owner router/shared/staging 1.70; residual/hc/engram 1.44; flag waits 0.79; SM push wire 0.44 |
| Copies | 1.59 | H2D expert fetch 0.50; P2P expert fetch 0.41; collect wire 0.40; peer wire (tail) 0.11 |
| Host | 2.30 | step tail / drafter host 0.63; `res_acquire` 0.39; host issue (attn) 0.29; `res_launch` 0.25; host issue between ranges 0.20; `cudaMemGetInfo` 0.14; host issue (moe entry) 0.12 |
| Hop latency | 0.45 | collect wire 0.37 (38.9 per step, 6.8 + 2.6 µs); peer wire (tail) 0.05 |
| Back-to-back / launch gaps | 1.65 | back-to-back on the same device 1.52 (≈ 20 µs × 20 per step in owner attention, 10 µs × 20 in moe entry); launch-to-start 0.13 |

Both GPUs idle 2.79 ms per step (hop latency 0.43, step tail / drafter host 0.42, back-to-back 0.41, collect wire 0.41, attention `cudaMemcpy` sync 0.20).

**C6 404k, traced step 68.39 ms (89 steps):**

| Cause | ms per step | Top blocks |
|---|---:|---|
| Kernels | 57.13 | expert pass 22.02 (11.19 + 10.83); owner attention/indexer 13.28; owner attention dense 6.56; head/sampling/drafter 5.59; router/shared/staging 3.10; flag waits 3.06; residual/hc/engram 1.63; SM push wire 1.55 |
| Copies | 3.22 | **collect wire 1.70**; P2P expert fetch 0.68; H2D expert fetch 0.24; D2D 0.16 |
| Host | 4.50 | **`res_acquire` 1.61**; step tail / drafter host 0.75; **`cudaMemGetInfo` 0.63 (18.5 calls per step)**; `cudaFree` 0.34; `res_launch` 0.26 |
| Hop latency | 0.49 | collect wire 0.37 |
| Back-to-back / launch gaps | 3.06 | back-to-back 2.80; launch-to-start 0.26 |

Both GPUs idle 5.73 ms per step (collect wire in flight 1.71, back-to-back 0.71, P2P expert fetch 0.52, step tail 0.47, hop latency 0.45, `res_acquire` 0.39).

### Collect (GX1 against GC / GCC)

| Capture | Step | Kernels | Copies | Host | Hops | Back-to-back |
|---|---:|---:|---:|---:|---:|---:|
| GCC-c1 (C1-only, control) | 25.40 | 19.90 | 1.24 | 2.18 | **0.45** | 1.51 |
| GX1C-c1 (C1-only, collect) | **24.73** | 20.72 | 0.79 | 1.66 | **0.08** | 1.43 |
| GC-c6 | 68.39 | 57.13 | 3.22 | 4.50 | 0.49 | 2.80 |
| GX1-c6 | **66.13** | 58.30 | 1.47 | 3.51 | 0.13 | 2.50 |

- **C1: hop latency on the critical path 0.45 → 0.08 ms (−0.37; design −0.38).** The collect wire copies (0.39 ms) leave the path; the collect hop rows are gone. Same-state traced step −0.67 ms (bracket −0.72).
- **New on the path:** `flag wait (res_launch)` 0.89 ms at C1 and 2.58 ms at C6. The ledger counts the poller span as kernel time (r70 deviation 9); it includes the peer's expert pass and the push it waits for, so "kernels" rise (+0.82 / +1.17 ms) while copies, host and hops fall.
- **Collect pushes:** 38 per step; ≈ 13 µs each at C1 and **≈ 54 µs at C6** (from the push-kernel totals: 0.73 → 1.22 ms and 2.31 → 4.36 ms per step). Stage 0's copy-event hop at 3 MiB was 71 µs, so the push still wins at C6; the design's doubt 1 is not a loss here.
- **Pooled collect destinations and their allocator calls are gone.** Runtime API calls per step:

| Capture | `cudaMalloc` | `cudaFree` | `cudaEventRecord` | `cudaStreamWaitEvent` |
|---|---:|---:|---:|---:|
| GCC-c1 | 2.6 (125 µs) | 1.6 (43 µs) | 581 | 402 |
| GX1C-c1 | 1.8 (54 µs) | 1.7 (42 µs) | 434 | 258 |
| GC-c6 | 5.9 (368 µs) | 7.5 (393 µs) | 714 | 492 |
| GX1-c6 | 1.3 (129 µs) | 1.8 (220 µs) | 544 | 325 |

  Host on the path: C1 `res_acquire` + `res_launch` 0.59 → 0.10 ms; C6 `res_acquire` 1.61 → 1.25, `cudaFree` 0.34 → 0.16 ms. The removed `done` pairs show as 145–170 fewer event records and 145–170 fewer event waits per step.
- **Owner router/shared/staging kernels on the C1 path rise 1.74 → 2.30 ms** (C6 3.10 → 3.68): more of the router/shared work is now exposed on the path rather than hidden behind the collect wait. Not investigated.

### After r71: what remains on the path (GX1C-c1 / GX1-c6; the next round's candidates)

| Rank | Block | C1 ms | C6 ms | Lever |
|---|---|---:|---:|---|
| 1 | Expert pass kernels | 5.90 | 20.56 | kernel efficiency (C6 dominant) |
| 2 | Owner attention/indexer + dense | 7.08 | 19.58 | kernels (C6: indexer 13.1) |
| 3 | Flag waits (attn + res_launch + tail + expand) | 1.65 | 5.57 | includes producer time; producer-epilogue stores (stage 1b/3c) to drop the 166 / 190 push launches per step (push time 1.22 / 4.36 ms per step) |
| 4 | Head/sampling/drafter kernels + step tail / drafter host | 1.90 + 0.64 | 5.52 + 0.69 | drafter host tail (b5), sampling kernels |
| 5 | Back-to-back gaps | 1.43 | 2.50 | ~20 µs gaps × 20 per step in owner attention: fusion / launch ordering |
| 6 | Owner router/shared/staging | 2.30 | 3.68 | grew with collect; check whether the router/shared chain now waits on the staging push |
| 7 | Host: `res_acquire`, `cudaMemGetInfo`, host issue (attn) | 0.08 / 0.07 / 0.34 | 1.25 / 0.58 / 0.18 | C6: 17 `cudaMemGetInfo` calls per step on the path (cache them); acquisition decision |
| 8 | Expert fetch copies (H2D + P2P) | 0.53 | 0.84 | fetch earlier (per-slot last-reader events, fetch-hiding §6) |

## Step 7: production change

- **Engine repo, `perf/prefill-round3`:** merged `experiment/hop-fusion-collect` (`dbe6aea`; the control reproduced production, so it merges regardless). Then:
  - `deploy/profiles/tp2-prefill.yml`: image default `tp2-r71-20261206`, `DS4_HOP_FUSION` default `staging,tp,collect`;
  - `benchmarks/harness/production.env`: `DS4_HOP_FUSION=staging,tp,collect`;
  - `gen_override.py`: no `EXTRA` change (`DS4_HOP_FUSION` was already a production key; `DS4_HOP_FUSION_COLLECT` and `_ROWS` stay experimental, unset = push / derived); `override.yml` regenerated (140 production, 100 experimental);
  - `docs/engine.md`: `DS4_HOP_FUSION`, `DS4_HOP_FUSION_ROWS`, `DS4_HOP_FUSION_COLLECT` rows.
- **~/llm:** `model-cli/templates/models/dsv41-flash-rust.yml` (image `tp2-r71-20261206`, `DS4_HOP_FUSION: "staging,tp,collect"`) and the generated `models/dsv41-flash-rust.yml` (`go run . sync` ×2).
- **Images:** `docker tag … tp2-r71-20261206` and `latest` (both `sha256:f0998eb8…`). Then `model-cli stop` and `model-cli switch dsv41-flash-rust`.
- **Live:** `dsv41-flash-rust ds4-flash-rs:tp2-r71-20261206`, healthy.
  - Boot lines: `hop fusion: staging,tp,collect (mode flag, rows <= 48, landing 11.1 MiB per GPU incl. collect 5.6 MiB, collect push, spin bound 10000 ms)`, prompt buffer release on, HC side stream, arena v2 on.
  - `docker exec … env`: `DS4_HOP_FUSION=staging,tp,collect` plus r70's variables (`_MODE=flag`, `_TP_RETURN=direct`, HC side stream, prompt release, arena v2, early staging, fetch split, `DS4_SPEC_K_SOLO=9`, `DS4_FREE_BATCH=1`).
  - LiteLLM smoke (`DeepSeek V4.1 Flash (Rust TP2)`): "Paris", `end_turn`.
  - Live `/metrics` after warm-up: `hop_fusion_enabled` 1, `collect_fused` 1,236 (`staging_fused` 1,240), timeouts 0, order violations 0, every `fallback_other` 0; `prompt_buffer_release.failures` 0. Xid 17.
  - The harness prefix tier (`r71-20261206/prefix-scratch`, 2.1 GiB) is deleted; no GPU core was written in any boot.
- **Rollback:** set `DS4_HOP_FUSION` back to `staging,tp` in the template (the r71 image runs r70's paths then), or use `tp2-r70-20261206`; sync and switch.

## Not verified

- **Long-context quality gates were not re-run** (400k essays, needles, `mixed.sh`, Pi replay, cold burst). Outputs are bit-identical on the prime, C6, C1 and 25k fixtures, and the collect is exact by construction and by the identity test.
- **One boot per arm,** 2 measured waves at C6 and C1, 1 at 25k. The C6 step-timing figures come from one 256-step window per arm.
- **The design's whole-layer GPU test does not exist** (doubt 6): the Rust wiring in `forward_resident` is covered by unit tests, the mock harness, the poison boots and the bracket hashes.
- **ROWS=128 had no poison boot of its own;** it only changes the landing bound (and was not promoted).
- **The C1 traced comparison uses C1-only boots** (GCC / GX1C) in which the expert cache is still warming; their absolute step differs from the full-boot GC capture (25.40 against 25.86 ms).
- The router/shared/staging rise on the path with collect was not explained.
