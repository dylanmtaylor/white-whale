# r73: the C6 host path (meminfo cache mode 2 + lite acquisition) and the upload stream (`attn,route`) are promoted; split argmax is exact but not promoted (2026-12-07)

The candidate was branch `candidate/r73`: main `0e0e82a` plus three reviewed default-off branches:
- `experiment/c6-host-path`: `DS4_MEMINFO_CACHE=2` and `DS4_RES_ACQUIRE_LITE=1`;
- `experiment/upload-stream`: `DS4_UPLOAD_STREAM=attn|attn,route`;
- `experiment/split-argmax`: `DS4_SPLIT_ARGMAX=1`.

It ran at `fea1148`, which is `23f55e7` plus one test-only fix (below). The session ran 22:50 (2026-12-06) to 02:10 PST on GPUs 1 and 2 only. It covered:
- CPU checks and the identity tests;
- the meminfo verify boot and 2 poison boots;
- an 8-boot bracket (C / XA / XB1 / XB2 / XC / XALL / D, plus the confirming XAB);
- 6 nsys gate boots and a C1-only recapture pair.

## Verdict

- **Promoted: `DS4_MEMINFO_CACHE=2 DS4_RES_ACQUIRE_LITE=1` (XA) and `DS4_UPLOAD_STREAM=attn,route` (XB2).** Live on `ds4-flash-rs:tp2-r73-20261207` (= `latest`).
  - Together (XAB): C1 404k step **23.02 / 23.09 → 22.48 ms (282.0 tok/s; vLLM 272)**.
  - C6 404k `forward_ms` **53.86 / 53.83 → 52.16 ms**. 25k in the control range.
  - Outputs identical, fills ×1.00, no faults.
- **Not promoted: `DS4_SPLIT_ARGMAX=1` (XC).** It is exact and its mechanism works: the head's logits wire and `interleave` are gone, and both-idle in the head tail falls 50 → 17 µs at C1.
  - C1 is flat (23.03).
  - At C6 the per-session selection round trips put +0.30 ms of step-tail host and +0.11 ms of `cudaEventSynchronize` on the traced path, which fails the "nothing else got worse" rule (design doubt 2).
  - XALL (all three) and XAB (without XC) are the same: 22.47 vs 22.48 ms C1, 52.21 vs 52.16 ms C6 forward.
- **Verify boot passed.** In-step `max_overestimate_bytes` was 0 / 62.0 MiB against the 64 MiB gate. The device 1 value was set once during the boot warm-up, before serving, and never exceeded afterwards. The would-be-served share was 0.93–0.97 in every phase.
  - The r71-era ~450 MiB wave-tail overestimate did not recur.
  - The margin is thin (62 of 64 MiB), so it is listed under "next steps".
- **Exact and fault-free everywhere.** Both identity tests pass, with their negative controls. Poison: PB 496,074 checks and PS 544,333 checks, 0 failures. Hashes are identical in every arm and phase.
  - Xid 17 → 17. No core, no fatal line, no `recovery=exhausted`, no OOM line.
  - 0 hop timeouts and order violations, 0 ring stalls.

| Fixture | C | XA | XB1 | XB2 | XC | XALL | XAB | D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 404k step ms | 23.02 | 22.93 | 22.85 | **22.63** | 23.03 | **22.47** | **22.48** | 23.09 |
| C1 404k tok/s | 275.4 | 276.4 | 277.4 | 280.1 | 275.3 | 282.1 | 282.0 | 274.5 |
| C6 404k `forward_ms` | 53.86 | **52.65** | 53.30 | 53.21 | 53.42 | **52.21** | **52.16** | 53.83 |
| C6 `finish_ms` | 1.91 | 1.92 | 1.89 | 1.88 | 1.77 | 1.76 | 1.89 | 1.89 |
| C6 404k tok/s (±8 %) | 412.4 | 417.5 | 416.8 | 417.9 | 414.0 | 423.7 | 420.9 | 412.9 |
| 25k C6 tok/s | 573.2 | 572.6 | 573.0 | 586.6 | 574.5 | 579.9 | 579.4 | 580.1 |
| 25k `forward_ms` | 52.04 | 51.55 | 51.95 | 50.99 | 52.08 | 51.07 | 50.92 | 51.35 |

## Step 1: CPU checks (worktree `/tmp/ds4-r73`, `CARGO_TARGET_DIR=/tmp/ds4-r73-target`)

- **Test suite.** `CUDA_VISIBLE_DEVICES= cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: **279 passed** (79 ignored) in the main binary and **10 passed** (1 ignored) in `hop_fusion_stage0` (`cpu-suite.log`). That is the merge notes' 276 plus r72's three tests; 15 warning lines.
- **Pressure harness.** `tests/run_moe_pressure.sh <libds4.a>` exits 0 with every mode, `upload-stream` and `split-argmax` included. Its output is identical to r72's (`moe-pressure.log`).
- **Overrides.** `gen_override.py` reproduces `override.yml` byte for byte (140 production, 108 experimental).
- **Merge fallout: none.** The hand-merged `gen_override.py` EXTRA and the `engine.md` rows are consistent.

## Step 2: identity tests (production stopped, no server, GPUs 1/2; `idtests.sh`, `id-*.log`, `idtests.out`)

| Test | Result |
|---|---|
| `attention::tests::cuda_upload_stream_matches_legacy` (`DS4_TEST_PACK`, `DS4_GROUP_ATTN/ROT/WIN=1`, `DS4_FAST_ATTN=1`) | `ok` (after the test fix below) |
| `runtime::tests::cuda_split_argmax_matches_full` (`DS4_TEST_DEVICE=1 DS4_TEST_PEER=0`) | `ok` |

- **Upload-stream test fix (`fea1148`, test only).** The first run passed the whole identity loop: layers 0 / 2 / 20, 1×1 and 6×4 rows, 80-token histories, off/on ×4, bit-identical, no fallback. It then panicked in the negative control: `values(rows, 3)` yields `rows × HIDDEN` floats, but the slice wanted `rows × HEADS × DIM` (`id-upload-stream-try1.log`). The fix sizes the input `(rows*HEADS*DIM).div_ceil(HIDDEN)` rows. On the re-run, the negative control read NaN from the poisoned ring with the wait skipped, the waited read matched the legacy upload, and the L1b read-back matched.
- The 80-token history did not need shortening.
- **Split-argmax test.** It ran with the P2P copy across the two GPUs, including the `wrong_tie` negative control.

## Step 3: image

`ds4-flash-rs:tp2-r73-cand-20261207` (`sha256:f7e7db6f…`, revision `fea1148`, binary `f3d3866e…`). With the flags unset it runs r71's code paths, so C and D are production on this image.

## Step 4: meminfo verify boot V (production flags + `DS4_MEMINFO_CACHE=2 DS4_MEMINFO_CACHE_VERIFY=1`; prime, one C6 wave, one C1 wave, one 25k wave; `mv.py` → `V.mv.json`)

| Phase | real by reason (verify / moved / new_step / prequery / out of scope) | would-be-served share | max in-step overestimate dev0 / dev1 |
|---|---|---:|---|
| prime | 1,118 / 47 / 43 / 819 / 20,732 | 0.925 | 0 / 62.0 MiB |
| coding (C6) | 6,244 / 24 / 201 / 1,711 / 9,932 | **0.965** | 0 / 62.0 MiB |
| C1 | 639 / 0 / 27 / 485 / 108 | 0.959 | 0 / 62.0 MiB |
| 25k | 1,553 / 16 / 70 / 1,916 / 1,500 | 0.948 | 0 / 62.0 MiB |

- **Gate: pass.** Max in-step overestimate 62.0 MiB ≤ 64 MiB, coding share 0.965 ≥ 0.7, `alloc_failure` 0, 0 resync races, hashes identical (prime 6/6, C6 12/12, C1 2/2, 25k 1/1).
- **Where the 62 MiB came from.** The only overestimate line in the log is `device=1 new max overestimate 65011712` at 07:01:16Z, during the boot warm-up decode before `serving`. The log prints a line each time the maximum crosses a 16 MiB step, so every later in-step overestimate was below 62 MiB.
- **Underestimates are larger but safe.** In-step underestimates reach 436 / 292 MiB, and cross-step underestimates 1.43 / 0.91 GiB. An underestimate means the estimate is below the driver value, i.e. conservative: never served across steps, and at worst an extra eviction. Fills are ×1.00 in XA.
- **No `DS4_ALLOC_TRACE` boot was needed.**

## Step 5: poison boots (cold 404k prime + one C6 wave, `DS4_DECODE_ARENA_POISON=1`)

- **PB (`DS4_UPLOAD_STREAM=attn,route`):** 496,074 checks, 0 failures; survivors / foreign-thread / disabled 0; hashes 6/6 and 12/12.
  - Boot line: `upload stream: attn,route (ring 96 x 32 KiB pinned + device per GPU, non-blocking copy stream)`.
  - Ring stalls 0, waits = uploads, 18,638 route reads.
- **PS (`DS4_SPLIT_ARGMAX=1`):** 544,333 checks, 0 failures; hashes 6/6 and 12/12.
  - Boot line: `split argmax: on (greedy and sampled rows select from per-half candidates)`.
  - `split_argmax_steps` 434, `selects` 1,914, `fallback_sampled` 0.

## Step 6: bracket

**Setup.** Every boot ran the worktree's `production.env` (= r71 production) plus `DS4_STEP_TIMING=1 DS4_MOE_STATS=0`, at 600 W, with a fresh prefix tier, GPU core dumps, the hang watchdog and the env check. One boot per arm, in the order C / XA / XB1 / XB2 / XC / XALL / D. XAB ran later the same night, after the nsys gates.

**Samples (r71's):** prime 1; C6 404k 2 waves + warm-up; C1 404k 2 + warm-up; 25k C6 1 + warm-up.

**XALL** was chosen by `pick-xall.py`: every flag beat C, so XALL = XA + XB2 + XC. XB2 was preferred over XB1 because it was not worse anywhere.

**Drivers.** r72's drivers with these changes:
- `check.py` gains `--mi` / `--nomi`, `--us[:route]` / `--nous` and `--sa` / `--nosa`;
- `arm.sh` gains kind `verify`;
- `summarize.py` gains per-phase `upload_stream_*` / `split_argmax_*` / `meminfo_cache` deltas;
- new `mv.py`, `pick-xall.py`, `fcheck.py` and `tailcheck.py`; `gate.sh` runs the ledger with `--pairs`.

| Arm | Prime wall s | C6 tok/s (warm-up / waves) | C6 draft / forward / finish ms | C1 tok/s (warm-up / waves) | C1 step ms | 25k tok/s (warm-up / wave) | 25k forward / finish | Hashes |
|---|---:|---|---|---|---:|---|---|---|
| C | 210.8 | 412.4 (372.2 / 401.7 / 423.0) | 7.19 / 53.86 / 1.91 | 275.4 (272.0 / 275.0 / 275.7) | 23.02 | 573.2 (599 / 573) | 52.04 / 1.90 | 6/6, 18/18, 3/3, 2/2 |
| XA | 210.5 | 417.5 (376.4 / 408.6 / 426.3) | 7.17 / 52.65 / 1.92 | 276.4 (273.8 / 276.5 / 276.3) | 22.93 | 572.6 (606 / 573) | 51.55 / 1.91 | identical |
| XB1 | 210.7 | 416.8 (374.7 / 406.6 / 426.9) | 7.24 / 53.30 / 1.89 | 277.4 (275.1 / 277.1 / 277.7) | 22.85 | 573.0 (601 / 573) | 51.95 / 1.89 | identical |
| XB2 | 210.6 | 417.9 (385.5 / 412.9 / 422.9) | 6.83 / 53.21 / 1.88 | 280.1 (278.7 / 280.0 / 280.3) | 22.63 | 586.6 (620 / 587) | 50.99 / 1.91 | identical |
| XC | 211.8 | 414.0 (372.7 / 404.9 / 423.2) | 7.21 / 53.42 / 1.77 | 275.3 (272.9 / 275.5 / 275.0) | 23.03 | 574.5 (603 / 575) | 52.08 / 1.77 | identical |
| XALL | 210.6 | 423.7 (381.8 / 412.1 / 435.3) | 7.18 / 52.21 / 1.76 | 282.1 (279.3 / 282.0 / 282.1) | 22.47 | 579.9 (614 / 580) | 51.07 / 1.78 | identical |
| D | 211.2 | 412.9 (375.8 / 402.6 / 423.3) | 6.87 / 53.83 / 1.89 | 274.5 (270.8 / 273.7 / 275.4) | 23.09 | 580.1 (616 / 580) | 51.35 / 1.90 | identical |
| XAB | 210.5 | 420.9 (383.0 / 409.7 / 432.0) | 7.22 / 52.16 / 1.89 | 282.0 (279.2 / 281.7 / 282.2) | 22.48 | 579.4 (613 / 579) | 50.92 / 1.92 | identical |

**Noise and comparability.**

- **Controls.** C and D agree within 0.07 ms on the C1 step and 0.03 ms on C6 forward, and reproduce r71 production (23.03 / 53.76).
- **C1 step time.** Every arm commits 6.35 tokens per C1 step (8.29 verification rows), so the C1 differences are step time.
- **25k** spreads 573–580 between the controls, so only XB2's 586.6 is above both.

**Expert fills against the control mean, free-VRAM floors and allocation-retry lines:**

| Arm | Fills prime / coding / C1 / 25k | Free-VRAM floor GPU 1 / GPU 2 (MiB) | MoE allocation-retry lines |
|---|---|---|---:|
| C | 1.00 / 1.00 / 1.00 / 1.01 | 330 / 834 | 6 |
| XA | 0.99 / 1.00 / 1.00 / 0.99 | 480 / 516 | 8 |
| XB1 | 0.99 / 1.00 / 1.01 / 1.00 | 538 / 462 | 4 |
| XB2 | 1.00 / 1.00 / 1.01 / 0.97 | 514 / 536 | 7 |
| XC | 1.00 / 1.00 / 1.00 / 0.98 | 344 / 460 | 5 |
| XALL | 0.99 / 1.00 / 1.01 / 1.01 | 540 / 788 | 7 |
| D | 1.00 / 1.00 / 1.00 / 0.99 | 416 / 356 | 5 |
| XAB | 1.00 / 1.00 / 1.01 / 0.98 | 180 / 796 | 6 |

The floors move with the lazily grown expert cache, as in r71 and r72; r72's X1 also hit 184 MiB. No OOM, no `recovery=exhausted`, no scratch recovery.

**Feature counters per phase:**

- **XA (`meminfo_cache`).** Served (skipped) share of all checks: coding 0.40, or **0.77 of the in-scope checks**. The 10,131 out-of-scope queries are the cold-prefill wave. C1 0.50 / 0.55, 25k 0.32 / 0.41. `prequery` anchors: 2,288 in coding, with the router already done in 358 of them. `moved` 27, `alloc_failure` 0. `max_overestimate_bytes` stays at the boot's 0 / 62 MiB.
  - This misses the c6-host-path §5 gate 5 (≥ 0.7 raw share), because that share counts prompt-phase queries. The nsys gates below are what decide.
- **XB (`upload_stream`).** Ring stalls 0 and waits = uploads in every phase. Fallbacks are 0 in coding and C1; 120–160 in the prime and 1,480–1,600 in 25k are the uploads above 32 KiB, as designed. Route reads are > 0 only with `route` (XB2 coding 25,628, C1 15,480).
- **XC (`split_argmax`).** Steps 594 (coding) and 360 (C1) = every resident head pass. `full_heads` come only from prompt chunks / the first call (18 / 3). `fallback_sampled` 0.

## Step 7: nsys light-trace gates (`DS4_NVTX=1`; gate boots GC, GXA, GXB1, GXB2, GXC, GXALL; C1-only GXB1C / GCC)

The ledgers are `G*-c{1,6}.idle-ledger.{txt,json}` (`--layers --pairs`), with `kstats.py`, `fcheck.py` (copies, kernels and API counts per step) and `tailcheck.py` (the head tail).
- GXB1's C1 capture held no kernel records (the known artefact); it was recaptured C1-only as GXB1C, with GCC as the same-state control.
- `--pairs` crashed on GXALL-c6 (a `None` layer key in the ledger script); that ledger was re-run without `--pairs` (`GXALL-c6.idle-ledger-nopairs.txt`).
- Captures and SQLite exports are in `/tmp/r73-nsys`, not committed.

**Traced critical path (ms per step):**

| Capture | Step | Kernels | Copies | Host | Hops | Back-to-back |
|---|---:|---:|---:|---:|---:|---:|
| GC-c1 | 25.25 | 20.86 | 0.97 | 1.85 | 0.08 | 1.50 |
| GXA-c1 | 24.79 | 21.01 | 1.00 | **1.14** | 0.08 | 1.55 |
| GXB2-c1 | 24.60 | (19.70 unresolved) | | | | |
| GXC-c1 | 25.12 | 20.80 | 0.92 | 1.83 | 0.08 | 1.50 |
| GXALL-c1 | 24.29 | (17.45 unresolved) | | | | |
| GC-c6 | 66.21 | 58.35 | 1.50 | 3.52 | 0.13 | 2.71 |
| GXA-c6 | **64.48** | 57.90 | 1.72 | **1.95** | 0.13 | 2.78 |
| GXB1-c6 | 65.82 | 58.28 | 1.39 | 3.66 | 0.13 | 2.36 |
| GXB2-c6 | 65.92 | (31.77 unresolved) | | 1.96 | | |
| GXC-c6 | 66.60 | 58.04 | 1.37 | **4.35** | 0.16 | 2.67 |
| GXALL-c6 | 65.21 | (44.53 unresolved) | | | | |

The critical-path walker cannot follow `attn,route`'s router read-back through the copy stream, so most of an XB2 step is "unresolved". For XB2 the step totals, the per-GPU idle ledger and `--pairs` are what count.

**XA (`DS4_MEMINFO_CACHE=2 DS4_RES_ACQUIRE_LITE=1`), C6 gates from c6-host-path §5: all pass.**

| Gate | Target | GC-c6 → GXA-c6 |
|---|---|---|
| Host on the path | −≥ 0.4 ms | 3.52 → 1.95 (**−1.57**) |
| `b3 cudaMemGetInfo` on the path | ≤ 0.15 ms | 0.58 → **0.03** |
| `b2 res_acquire` on the path | −≥ 0.15 ms | 1.24 → 0.08 (**−1.16**) |
| `cudaMemGetInfo` inside `res_acquire` per step | ≤ 3 | 16.87 → **0.27** (all calls 17.65 → 3.84: attention preflight and drafter stay real) |

- **What moved instead.** Owner router/shared/staging on the C6 path rises 3.68 → 4.53 ms: the next binding constraint, now visible because the host no longer hides it. Flag wait `res_launch` −0.38 ms, P2P fetch +0.15. Traced step −1.73 ms.
- **C1.** Host on the path 1.85 → 1.14; `res_acquire` 0.16 → 0.01, meminfo 0.13 → 0.04, step tail −0.24. Traced −0.46 ms.

**XB (`DS4_UPLOAD_STREAM`), upload-stream §10 gates: pass for `attn,route`.**

| Check (per-GPU idle charged as back-to-back, both devices, ms per step) | GC-c1 | GXB2-c1 | GC-c6 | GXB2-c6 |
|---|---:|---:|---:|---:|
| Small-upload pairs in owner attention (`normalize_rows → H2D`, `transform_heads → H2D`, `H2D → transform_heads`, `fast_pv_g → H2D`, `H2D → fast_keys_g`, `H2D → window_rows`) | 0.43 | **~0** (none listed) | 0.62 | 0.09 |
| Route read-back pairs (`route_topk → copy2`, `copy2 → prepare`) | 0.29 | **0** | 0.29 | 0 |
| Owner attention, cause c (issue / back-to-back) | 0.83 | **0.51** | 1.28 | 0.91 |
| Owner MoE entry, cause c | 0.44 | 0.20 | 0.43 | 0.20 |
| Waiting on the host (b), dev0 / dev1 | 2.21 / 1.54 | 2.28 / 1.65 | 4.63 / 2.34 | 4.92 / 2.65 |

- **Pair gates.** The small-upload pairs are < 0.05 ms at C1, and owner-attention back-to-back time per layer falls ~21 → ~13 µs.
- **New pairs.** `route_topk → prepare` and any wait-bound pair are below the listing threshold (< 0.5 µs each). No legacy-stream route read-back is left.
- **Host cost** rises +0.1 ms (C1) and +0.3 ms (C6) per step, inside the design's +0.2–0.4 watch.
- **Traced step:** C1 −0.65 ms (GXB2), C6 −0.29 (GXB2) and −0.39 (GXB1, back-to-back −0.34, small H2D −0.10).
- **Choice.** XB2 is not worse than XB1 anywhere, so XB2 is the one taken.
- **C1-only recapture (same state, `run4.sh`): GCC 24.72 → GXB1C 24.29 ms traced (−0.43).**
  - Back-to-back on the path −0.34, small H2D −0.07, attention host issue +0.08.
  - Owner attention, cause c: 0.83 → 0.51 ms.
  - The route read-back pairs stay (0.29 ms), as expected for `attn` alone.

**XC (`DS4_SPLIT_ARGMAX=1`), split-argmax §7 gates: the mechanism passes, but the C6 path does not.**

| Head tail (`tailcheck.py`: from the head's last `mx_project` to the owner's selection kernel) | GC-c1 | GXC-c1 | GC-c6 | GXC-c6 |
|---|---:|---:|---:|---:|
| PtoP ≥ 2 MB / ≥ 10 MB per step | 0.76 / 0 | **0 / 0** | 1.0 / 0.40 | **0 / 0** |
| `interleave` per step | 0.99 | **0** | 1.0 | **0** |
| Window µs | 288 | 262 | 737 | 552 |
| Both GPUs idle in the window, µs | 50.5 | **16.8** | 211 | 27 |

- **The gate targets hold.** `score_parts` runs on each GPU and `finish_split` on the owner: 1 per C1 step and 5.8 per C6 step.
- **C1 is flat.** Traced −0.13 ms, nothing on the path worse beyond 0.05 ms; bracket 23.03 against 23.02 / 23.09.
- **C6 gets worse on the host side.** Kernels on the path −0.30 and copies −0.13, but host on the path **+0.83**: step-tail / drafter host 0.80 → 1.10, `cudaEventSynchronize` before the step 0 → 0.11, `res_acquire` +0.14. The traced step is +0.39 ms (66.21 → 66.60).
  - GXALL repeats the step-tail rise (+0.26).
  - The per-session selections each run `start → peer → copy → owner` plus the synchronous read-back in sequence (design doubt 2). They add 31 event records, 30 stream waits, 5 PtoP copies and 2.5 event queries per C6 step.
- **Rule outcome.** The expected gain is < 0.3 ms, so the nsys gate decides: the targeted component moved, but something else on the path got worse. Not promoted. XAB = XALL in the bracket confirms that XC adds nothing measurable on top of XA + XB2.

## Step 8: production

- **Promoted:**
  - `DS4_MEMINFO_CACHE=2`, `DS4_RES_ACQUIRE_LITE=1`, `DS4_UPLOAD_STREAM=attn,route`, written to `deploy/profiles/tp2-prefill.yml`, `benchmarks/harness/production.env` (the 3 keys left `gen_override.py` EXTRA; `override.yml` regenerated: 143 production, 105 experimental) and `docs/engine.md`;
  - the `~/llm` template `dsv41-flash-rust.yml` (image `ds4-flash-rs:tp2-r73-20261207` + the 3 keys).
- **Images.** `tp2-r73-20261207` and `latest` = `sha256:f7e7db6f…` (= the candidate image: the promotion changes defaults only).
- **Merged.** `candidate/r73` into `perf/prefill-round3` (the control reproduces production). `DS4_SPLIT_ARGMAX` stays default-off.
- **Live after the session** (`model-cli sync` ×2, `model-cli stop`, `model-cli switch dsv41-flash-rust`): `dsv41-flash-rust ds4-flash-rs:tp2-r73-20261207`, healthy.
  - Boot lines: `meminfo cache: mode 2 (anchored, frees never credited), up to 8 estimates per anchor, served only while nothing tracked moved, anchors taken in the route wait`, `upload stream: attn,route (ring 96 x 32 KiB pinned + device per GPU, non-blocking copy stream)`, and the unchanged hop fusion line.
  - `docker exec … env`: `DS4_MEMINFO_CACHE=2`, `DS4_RES_ACQUIRE_LITE=1`, `DS4_UPLOAD_STREAM=attn,route`, plus r71's `DS4_HOP_FUSION=staging,tp,collect`, `_MODE=flag`, `_TP_RETURN=direct`, `DS4_HC_SIDE_STREAM=1`, `DS4_PROMPT_BUFFER_RELEASE=1`, `DS4_SPEC_K_SOLO=9`.
  - LiteLLM smoke (`DeepSeek V4.1 Flash (Rust TP2)`): "Paris", `end_turn`.
  - `/metrics`: `hop_fusion_enabled` 1, timeouts / violations 0, `upload_stream_ring_stalls` 0, waits = uploads. Xid 17.
- **Prefix tier:** the harness tier (`r73-20261207/prefix-scratch`) is deleted. No GPU core was written in any boot.

## Known issue: one log line per upload-stream fallback (benign)

Every `upload_stream_fallbacks` increment logs `upload stream: releasing slot -1 on device N failed (1)`. The line counts equal the counter: PB 160, XB1 1,680, XB2 1,640, XALL 1,720, XAB 1,760, 40 at a production boot.

- **Cause.** `upload_stream::stage` returns `Ok((slot >= 0).then_some(Slot { device, slot, ptr }))`. `then_some` builds the `Slot` eagerly, so on a fallback a `Slot { slot: -1 }` is created and dropped at once. `ds_upload_release(-1)` then returns `cudaErrorInvalidValue` before any CUDA call: no stream drain, no sticky error, no ordering effect. Identity, poison and hashes are unaffected.
- **Cost.** One stderr line per fallback: 0 in the C6 coding and C1 decode phases, ~1,500 in a 25k run (the >128-row uploads).
- **Fix** (not built, to keep the live binary the measured one): `.then(|| Slot { device, slot, ptr })`.

## Not verified

- **One boot per arm.** Two measured waves at C6 and C1, one at 25k. XAB has no bracketing control of its own: it ran ~1.3 h after D, with the same image and env, and reproduces XALL.
- **The verify gate has a thin margin** (62 of 64 MiB). It was set during the warm-up decode, not under serving load, and was measured in one boot.
- **`DS4_RES_ACQUIRE_LITE` was never measured alone.** It ran only as the XA pair.
- **XB2's critical-path attribution is unresolved** for most of the step (ledger limitation). Its gains rest on step totals, `--pairs` and the idle ledger.
- **Quality suites and the 400k essay arm** were not re-run.

## Next steps

- **Upload stream log fix.** `then_some` → `then` in `upload_stream::stage` (above); ship it with the next image.

- **Split argmax at C6.** Batch the per-session peer reductions into one launch right after the head (needs the per-session temperature and seed at head time), then re-measure. C1 alone is worth ≤ 0.03 ms.
- **Meminfo margin.** Find the ~62 MiB untracked allocation in the boot warm-up (`DS4_ALLOC_TRACE=1` boot) and either track it or confirm it is warm-up-only. A future change that adds an untracked in-step allocation would push mode 2 over the gate.
- **The C6 path after r73** (GXA-c6): owner router/shared/staging on the path is now 4.5 ms (was 3.7, now exposed), expert pass 20.2 ms, owner attention + indexer 13.0 ms, step tail / drafter host 0.8 ms, head/sampling/drafter kernels 5.5 ms.
- **The C1 path after r73** (GXALL-c1, mostly unresolved): owner-attention back-to-back idle is ~13 µs per layer, not 21. Remaining: attention host issue 0.5 / 0.3 ms per device, step tail ~1.1 ms on device 0, head/sampling/drafter kernels ~1.8 ms (GC-c1).
- **Ledger:** teach `nsys_idle_ledger.py` the upload stream's `copied`/`topk_done` event chain so `attn,route` steps resolve, and fix the `--pairs` crash on a `None` layer key.
