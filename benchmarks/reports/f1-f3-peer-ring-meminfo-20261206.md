# F1 and F3 measured: persistent peer-collect ring and cached free-memory accounting (2026-12-06)

TODO item 1, levers F1 (`DS4_PEER_OUTPUT_RING`) and F3 (`DS4_MEMINFO_CACHE`). Design, counters and gates: [peer-output-buffers-2026-12-05](../../docs/notes/peer-output-buffers-2026-12-05.md). The branch `experiment/peer-output-buffers` (`da2ee7c`) had main merged into it (`905611a`); the only conflict was the predicted `src/api.rs` `Metrics` field, resolved by keeping both sides. The ordering test was then fixed (`e93fd8a`, see A).

The image is `ds4-flash-rs:peer-ring-20261206` (`sha256:b9baafc9…`, revision `e93fd8a`), built with `--features recipe-prefill,flashinfer-prefill`. Every arm ran:

- production.env (r68c: `DS4_DECODE_ARENA=2 DS4_DECODE_ARENA_MIB=128 DS4_FREE_BATCH=1 DS4_LAZY_CAPACITY=1 DS4_WARMUP_DECODE=1`) plus `DS4_STEP_TIMING=1 DS4_MOE_STATS=0`;
- 600 W per GPU, fresh prefix tier, GPU core dumps on;
- the worktree harness `/tmp/ds4-peer-buf/benchmarks/harness`, whose override.yml forwards the new flags. Each arm's flags were checked with `docker exec … env` (`<arm>.env`).

The workload per boot (2-sample cap):

1. Cold six-client 404k coding prime (`six_streams.py --seed 26611502719397 --input 404000 --output 128`).
2. `long_decode.py --histories vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2`: one warm-up wave and 2 measured waves.
3. 25k C6 (`decode.sh` → `edit_scaling.py --clients 6 --waves 2 --vary 7`).

**Outcome: neither lever is promoted.**

- **F3 fails its safety gate.** In the verify boot the estimate would have been **442 MiB above the driver** on device 0 inside a step (gate ≤ 64 MiB), and 534 MiB across a step boundary. That is about 33 expert slots of the 1 GiB headroom. Separately, only 46 % of coding checks would have been served from the estimate (gate ≥ 0.7), because 44 % are prompt-scope checks. The F3 arms (M, RM) were not run, per the doc's rule 0b.
- **F1 is safe but not a net win.** The ordering test passes after test-harness fixes. Outputs are identical and the ring counters are clean.
  - Gains: coding +1.0 % (inside the noise), forward −1.3 / −1.7 ms against the two controls, 25k +1.1 %.
  - Gate failures: coding expert fills ×1.13 (gate 1.05), the 25k free-VRAM floor 590–830 MiB below the controls, and 18 slot grows after warm-up.
  - The ring holds 72–90 MiB, about 9× the design's estimate.
- **The branch is merged into `main`** (`a4633f4`) default-off. The A controls on this image match r68c: 343.4 / 343.3 tok/s against 340–342 in F2, 25k 526, and identical hashes. **Production is unchanged.**

## A. Two-GPU ordering test (`cuda_peer_output_ring_orders_reuse_after_the_combine`)

GPUs 1 and 2 (`CUDA_VISIBLE_DEVICES=1,2`), production stopped, the command from the doc.

**As written, the test failed twice before reaching its assertions.** Both failures were artefacts of the test harness; neither was a ring defect.

1. **`legacy: gate timed out`.** The first `ds_moe_peer_collect` queued behind the host-function gate blocked the test thread for the whole 5 s hold (instrumented: `collect A` returned after 4.9998 s). The first launch of a lazily loaded kernel (`scatter_peer`) synchronizes the context. With `CUDA_MODULE_LOADING=EAGER`, `collect A` returned in 67 µs and the legacy mode passed.
   - Fix: one ungated collect before the loop.
2. **`side-unjoined: gate timed out`.** A probe ([`peer-copy-serialization-probe.cu`](../results/agents/f1-f3-20261206/peer-copy-serialization-probe.cu)) found the cause:
   - A `cudaMemcpyPeerAsync` on a non-blocking owner stream does not run until the gate opens (3.0 s, the full hold) when a peer copy is already queued on the held legacy stream.
   - Without such a queued legacy peer copy it is independent (0.01 ms).
   - Same-device copies and memsets on the side stream are independent in both cases.

   So on this driver a peer-copy side writer can neither show the race nor exercise the join.
   - Fix: the side writer is a same-device copy from an owner-resident buffer of `0x7f` rows.
3. **An unobservable window.** With 2 fixed, the negative control still read `0x3f`. The fused collect writes and reads the slot in one call, so an unjoined write that lands before layer A's gated copy is simply overwritten by that copy.
   - Fix: in the side modes the slot is filled by a real (ungated) layer-A collect, and layer A's combine is a legacy-stream read of the slot queued behind the gate. That is the reader/writer pair the consumed join orders.
   - The `legacy` mode keeps the real collect pair behind the gate.

**Result after the fixes: 4/4 passes with default lazy loading** (`ordering-test-fixed.log`):

| Mode | Combine A read | Slot after | B pending while held |
|---|---|---|---|
| `legacy` (production path) | `0x3f3f3f3f` | `0x7f7f7f7f` | yes |
| `side-unjoined` (negative control) | **`0x7f7f7f7f`**: race detected | `0x7f7f7f7f` | (synced) |
| `side-joined` | `0x3f3f3f3f` | `0x7f7f7f7f` | yes |

The CPU suite passes: 184 passed, plus the 13 `peer_ring`/`meminfo` unit tests. The fixes and these findings are in the doc's step 0 (`e93fd8a`).

## B. V1: verify boot (`DS4_MEMINFO_CACHE=1 DS4_MEMINFO_CACHE_VERIFY=1 DS4_PEER_OUTPUT_RING=2`, 00:56–01:07 PST)

- **Boot lines:**
  - `peer output ring: 2 slot(s) per device, requests above 64 MiB stay pooled`;
  - `meminfo cache: up to 8 estimates between driver queries, resync after 64 MiB of tracked change (verify: every query also hits the driver)`.
- **Outputs:** prime 6/6 = reference, coding 18/18 = vllm-gap A1, 25k 2/2 waves = the e0-e2 C2 reference.
- **Ring:**
  - fallbacks 0, `slot_waits` 0, `stale_marks_cleared` 0;
  - hits per phase: prime 1,512, coding 24,000 (= 40 per resident step, one per layer), 25k 18,720;
  - grows: prime 33, coding 0, **25k 25**; releases (pressure) 2 in the prime and 2 at 25k;
  - ring bytes after the prime 72 MiB (34 / 38 MiB per device), 90 MiB at the end (42 / 48).
- **Meminfo (verify mode: every check is real; "would skip" is the `verify` reason):**

| Phase | Checks | Out of scope (prompt) | New step | Periodic | Drift | No sync | Would skip (`verify`) | Share | Compared (in-step / cross-step) | Invalidations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prime | 22,022 | 20,755 | 73 | 12 | 203 | 86 | 893 | 0.04 | 1,108 / 67 | 2,132 |
| Coding | 23,388 | 10,293 | 1,136 | 790 | 238 | 66 | 10,865 | **0.46** | 11,893 / 1,134 | 2,678 |
| 25k | 4,047 | 1,525 | 643 | 14 | 72 | 152 | 1,641 | 0.41 | 1,727 / 641 | 265 |

| Device | Max overestimate in-step (served-estimate risk) | Max underestimate in-step | Max overestimate cross-step | Max underestimate cross-step |
|---|---:|---:|---:|---:|
| GPU 1 (device 0) | **442 MiB** | 110 MiB | **534 MiB** | 462 MiB |
| GPU 2 (device 1) | 40 MiB | 16 MiB | 106 MiB | 38 MiB |

- **Where the overestimate happened.** Every overestimate above 64 MiB was logged between 01:05:19 and 01:05:43 PST, at the tail of the last coding wave. Sessions were finishing one by one, just before the next wave's six prefix restores (01:05:44).
  - The 442 MiB in-step overestimate and a 462 MiB cross-step underestimate were logged within 0.5 s of each other.
  - That pattern fits a transient untracked allocation of ~450 MiB that is allocated and released within a few steps.
  - Outside that tail the device-0 maxima were 50–155 MiB in-step; device 1 stayed ≤ 40 MiB.
- **The source is not identified.**
  - Every native `cudaMalloc*`/`cudaFree*` goes through the `release_trace.cuh` wrappers, and `ds_pool_alloc` uses the default pool, which the estimator follows.
  - Engine kernels use at most 72 bytes of stack per thread (`cuobjdump --dump-resource-usage`, `route_topk_kernel`). Local-memory growth at full occupancy (188 SMs × 1,536 threads) is therefore ≲ 20 MiB, not ~450.
  - Left: library-internal allocations (cuBLAS/cuBLASLt workspaces on a new stream or shape) or another untracked class. A `DS4_ALLOC_TRACE` boot with the verify mode would locate it.
  - **Identified later (2026-12-06, CPU investigation of the V1 log and `V1.vram`):** no hidden buffer. It is a finished 404k session's attention storage on device 0 (three ratio-2 compressed sources × ~138 MiB + 20 window rings ≈ 420 MiB real, ≈ 460 MiB as charged in 2 MiB granules) freed when the session ends, followed by the expert cache refilling that space over the next ~2 s. Both are tracked; the discrepancy is a timing lag between the counters and `cudaMemGetInfo` (the overestimates at 42.7–43.9 s UTC follow session frees at 42.7 / 43.2 s and match ±~450 MiB swings within 0.5 s; `V1.vram` shows device 0 free memory moving 1,020 → 1,836 → 1,464 → 1,080 MiB). Production (F3 off) is unaffected. F3 would need to stop serving estimates around session frees/admissions and pool growth to be safe. Cheapest GPU confirmation if ever needed: an nsys capture with `--cuda-memory-usage=true` around a wave tail.
- **Steps:** `forward_ms` 63.89, `draft_ms` 8.10, `finish_ms` 2.07 (the verify mode queries the driver on every check, as production does). Coding 347.6 tok/s, 25k 531.
- **Faults:** none. Xid 17 → 17, no core, 4 `MoE allocation OOM … recovery=retry` lines (the controls logged 2–4 in F2 and 2 here).

**Gate: F3 fails** (`max_overestimate_bytes` 442 MiB > 64 MiB, and a would-skip share of 0.46 < 0.7). Following the doc's rule 0b ("any overestimate > 64 MiB: stop … before running F3 arms"), the session stopped there, and M and RM were dropped. A1, R and A2 ran in a second session.

## C. A/B/A: A1, R, A2 (01:08–01:39 PST)

| | A1 | **R** (`DS4_PEER_OUTPUT_RING=2`) | A2 | V1 (ring + meminfo verify) |
|---|---:|---:|---:|---:|
| Coding median upstream tok/s (2 waves) | 343.4 | **346.8** (+1.0 / +1.0 %) | 343.3 | 347.6 |
| Coding waves, warm-up first | 314.1 / 337.0 / 349.9 | 321.8 / 335.1 / 358.5 | 313.3 / 335.6 / 351.0 | 317.6 / 339.1 / 356.2 |
| Coding whole-wave median | 339.3 | 341.5 | 339.3 | 343.7 |
| step-timing `forward_ms` | 65.88 | **64.57** (−1.31 / −1.67) | 66.24 | 63.89 |
| `draft_ms` / `finish_ms` | 8.09 / 1.84 | 8.33 / 2.09 | 8.10 / 1.85 | 8.10 / 2.07 |
| Step total (draft + forward + finish) | 75.81 | 74.99 (−0.8 / −1.2) | 76.19 | 74.06 |
| 25k C6 tok/s (measured wave; warm-up) | 526 (564) | 532 (570), +1.1 % | 526 (565) | 531 (569) |
| `decode_expert_fills`, coding | 16,581 | **18,881** (×1.14 / ×1.12) | 16,819 | 17,432 (×1.04) |
| `decode_expert_fills`, 25k | 3,078 | 2,785 (×0.90) | 3,121 | 2,823 |
| Free VRAM minimum, MiB (GPU 1 / GPU 2): prime | 518 / 566 | 54 / 576 | 44 / 860 | 116 / 858 |
|   coding | 156 / 836 | 586 / 682 | 384 / 850 | 114 / 700 |
|   25k | 1,006 / 964 | **130 / 356** | 960 / 946 | 1,020 / 916 |
| Ring bytes after prime / end (MiB) | | 72 / 76 (36 / 40 per device) | | 72 / 90 |
| Ring hits / grows / fallbacks: prime | | 1,512 / 34 / 0 | | 1,512 / 33 / 0 |
|   coding | | 23,960 / **0** / 0 | | 24,000 / 0 / 0 |
|   25k | | 18,680 / **18** / 0 | | 18,720 / 25 / 0 |
| Ring `slot_waits` / `stale_marks_cleared` / releases | | 0 / 0 / 4 | | 0 / 0 / 4 |
| Arena v2 fallbacks (boot) | 113 | 91 | 72 | 132 |
| Prime s, boot s | 213.3, 87 | 208.7, 80 | 212.1, 80 | 209.8, 79 |
| Hashes (prime, coding, 25k) | ok, 18/18, 2/2 | ok, 18/18, 2/2 | ok, 18/18, 2/2 | ok, 18/18, 2/2 |
| `MoE allocation OOM … retry` lines, `exhausted` | 2, 0 | 3, 0 | 2, 0 | 4, 0 |
| Fatal lines, cores, Xid | 0, 0, 17 → 17 | 0, 0, 17 → 17 | 0, 0, 17 → 17 | 0, 0, 17 → 17 |

### Gates (R)

| Gate | Result |
|---|---|
| Coding above both A beyond ±8 % noise, or a consistent forward-ms drop | **Marginal.** +1.0 % is inside the noise; wave 1 (335.1) is below both controls' wave 1. Forward time is 1.3–1.7 ms lower than both controls, and V1 is lower too (63.9). But draft and finish rose 0.25 ms each, so the whole step fell only 0.8–1.2 ms. That is a third to a quarter of the −3 to −6 ms estimate. |
| 25k within 3 % | Pass (+1.1 %). |
| Identical outputs | Pass (prime, 18/18 coding, 25k signature identical in all four arms). |
| Fills ≤ 1.05× controls | **Fail:** coding ×1.13 (V1 with the same ring: ×1.04). |
| VRAM floor ≥ control minimum − (1.25 × ring bytes + 100 MiB) | **Fail at 25k:** 130 / 356 MiB against 960 / 946 (allowance ~145 MiB per device). V1 (same ring) was 1,020 / 916, so one-sample noise is possible; the prime and coding phases pass. |
| Ring: grows 0 after warm-up, fallbacks 0 | **Fail on grows:** 0 in coding, but 18 (R) and 25 (V1) at 25k. The warm-up does not size the slots for 25k collects. Fallbacks 0, `slot_waits` 0, `stale_marks_cleared` 0. |
| No OOM/Xid | Pass. |

**Why the gain is small and the cost is real.**

- The ring holds 34–38 MiB per device right after the prime, and up to 48 MiB after 25k. The design assumed "2 slots × ≤ 8 MiB typical"; the actual slots are 17–24 MiB each, because the widest decode collects (lookup verifications, 25k edit rows) set the grow-only size.
- 72–90 MiB permanently held is 5–7 expert slots out of the cache. That plausibly explains the higher coding fills in R. They were mild in V1, so the effect is noisy at 2 samples.
- The forward time saved (1.3–1.7 ms) is consistent with removing the collect `cudaMalloc`/`cudaFree` from `res_launch`. Part of it reappears as draft and finish time (+0.5 ms): the E0 note that freed host time becomes GPU wait.

## Decision

- **F3 (`DS4_MEMINFO_CACHE`): rejected as built.** The accounting misses a transient class of ~450 MiB on device 0 at coding-wave tails. A served estimate could therefore overstate free VRAM by 442 MiB, which is 43 % of the 1 GiB headroom. Even if that class were found, the would-skip share is 0.46, so the saving is at most ~half of the 36 queries (≲ 0.5 ms).
  - Prerequisite for a retry: identify the untracked allocation (`DS4_ALLOC_TRACE` + `DS4_MEMINFO_CACHE_VERIFY=1` around wave ends).
- **F1 (`DS4_PEER_OUTPUT_RING=2`): not promoted.** It is safe (ordering test, identical outputs, clean counters), but the measured gain (−0.8 to −1.2 ms per step, +1 % coding) is inside the noise. Fills, the 25k VRAM floor and the grows-after-warm-up gate fail.
  - A cheaper variant: one slot (`=1`, which the proof says suffices) with a size cap near the coding collect size (e.g. `DS4_PEER_OUTPUT_RING_MAX_MIB=8`, larger collects pooled). It would hold ≲ 16 MiB per device instead of 72–90 MiB. Untested.
- **`experiment/peer-output-buffers` is merged into `main` (`a4633f4`).** Both flags are off by default. The A controls on this image reproduced r68c:
  - coding 343.4 / 343.3 against 340.4–341.5 (F2 controls) and 336.5–350.8 (E0);
  - 25k 526 / 526 against 524 / 525;
  - forward 65.9 / 66.2 against 66.4 / 66.7;
  - identical hashes.
- **Production is unchanged** on `ds4-flash-rs:tp2-r68c-20261205`, with the same env.

## Checks

- 4 boots plus the GPU test runs. Xid 17 → 17. No core, no fatal line, no `recovery=exhausted`.
- Production was restored by the harness (`model-cli switch dsv41-flash-rust`) after each session. At the end it was healthy on `tp2-r68c-20261205`, with smoke and env checked (see the ledger).

Raw: [results/agents/f1-f3-20261206/](../results/agents/f1-f3-20261206/):

- the scripts `arm.sh`, `session.sh`, `check.py` (adds `--ring`, `--meminfo`, `--off`) and `summarize.py` (adds ring and meminfo phase deltas);
- `runner.log`, `summary.jsonl` and the per-arm `.meta`, `.env`, `.metrics-*.json`, `.server.log.gz` and `.vram` files;
- the ordering-test logs `ordering-test*.log` and the probe `peer-copy-serialization-probe.cu`.
