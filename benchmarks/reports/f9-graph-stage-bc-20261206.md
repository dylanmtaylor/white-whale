# F9 stage B/C measured: decode graphs for the attention + dense + router segment (`DS4_DECODE_GRAPH=2`, 2026-12-06)

TODO item 1, lever F9. Design, flags and validation plan: [decode-graph-stage-bc-2026-12-06](../../docs/notes/decode-graph-stage-bc-2026-12-06.md). The branch `experiment/decode-graph-stage-bc` (`b7e0105`) had `main` (`de0b787`) merged into it (`8e37136`). The only conflict was the `EXTRA` list in `benchmarks/harness/gen_override.py`; it was resolved as the union of both sides plus `DS4_DECODE_GRAPH_INJECT_FAIL`, which the branch had not forwarded. The CPU suite passes (198 passed, 63 ignored).

The image is `ds4-flash-rs:graph-bc-20261206` (`sha256:e543d120…`, revision `8e37136`), built with `--features recipe-prefill,flashinfer-prefill`. Every arm ran:

- production.env (r68c: `DS4_DECODE_ARENA=2 DS4_DECODE_ARENA_MIB=128 DS4_FREE_BATCH=1 DS4_LAZY_CAPACITY=1 DS4_WARMUP_DECODE=1`) plus `DS4_MOE_STATS=0` and the arm's flags;
- 600 W per GPU (GPUs 1 and 2 only), a fresh prefix tier, GPU core dumps on except on the nsys boot;
- the worktree harness `/tmp/ds4-graph-bc/benchmarks/harness`, whose override.yml forwards the `DS4_DECODE_GRAPH*` flags. Each arm's flags were checked with `docker exec … env` (`<arm>.env`);
- a hang watchdog beside every flag-on boot (`watchdog.sh`: 5 min without progress while requests are active → gdb stacks from a sidecar, then stop). It never fired.

The workload per boot (2-sample cap): cold six-client 404k coding prime (`six_streams.py --seed 26611502719397 --input 404000 --output 128`); C6 404k (`long_decode.py --histories vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2`); C1 404k (the same with `--clients 1`); 25k C6 (`decode.sh` → `edit_scaling.py --clients 6 --waves 2 --vary 7`). C6 runs before C1 on every boot, the E0 N2 order, so the six coding prompts prefill cold together (the A1 output class).

**Outcome: correct, but not promoted. Merged into `main` default-off.**

- **The gating measurement puts C1 at the low end.** In the segments `=2` captures (attention, the expand gap, the MoE entry before the read-back), both GPUs are idle **1.14 ms per C1 step** (C6: 0.76 ms). The host waits 9.2 ms per C1 step in `res_wait`. C1 is not host-bound.
- **Identity and smoke all pass.**
  - The driver accepts the multi-device captures: head 19 nodes, tail 37 nodes, `capture_failed` 0.
  - Hashes are identical in every boot.
  - `VERIFY=1` compared 45,440 route read-backs with 0 mismatches.
  - Maximum padding, the injected capture failure and an arena-poison boot are clean.
  - No fault, no hang, Xid 17 → 17.
- **A/B/A (C / G / C):**
  - C1 404k: **220.2 / 223.3 / 220.6 tok/s** (+1.3 %). Step **26.59 / 26.23 / 26.54 ms**, i.e. −0.33 ms. Every C1 step ran fully replayed on all 40 layers.
  - C6 404k: 341.6 / 345.4 / 341.6 (+1.1 %, inside the ±8 % wave noise); `forward_ms` 66.45 / 67.11 / 66.62.
  - 25k C6: 526.6 / 525.6 / 524.8 (flat).
- **Gates.** The C1 gain is beyond the A1–A2 spread (0.4 tok/s), but inside the spread of earlier flag-off boots of the same code (220.1–223.9). It is 6–16 % of the estimated 2–6 ms. Fills fail (C1 ×1.16, coding ×1.05), and the C1-phase free-VRAM floor is 200–270 MiB below the controls.
- **Production is unchanged** on `ds4-flash-rs:tp2-r68c-20261205`. The A controls on this image reproduce r68c: C6 341.6 against 343.3–343.4 in F1/F3, 25k 526.6 / 524.8 against 526, C1 220.2 / 220.6 against 220.1–223.9 in E0, and identical hashes.

## A. Gating measurement (§7 of the design; G0, flag off)

G0 ran production.env + `DS4_NVTX=1 DS4_MOE_STATS=0` under `nsys launch -t cuda,nvtx` (`nsys-light.yml`). The run:

- the cold prime (209.4 s, hashes OK);
- C6 `--rounds 2`, with a 6 s capture 3 s into wave 1 (77 steps);
- C1 `--rounds 2`, with a 2.5 s capture 0.4 s into wave 1 (97 steps).

C1 ran 223.7 tok/s (waves 223.4 / 221.9 / 225.5), 26.2 ms per step and 5.86 tokens per step. Outputs: C6 18/18 = A1, C1 3/3 = `330a1176`.

New analysis script: `benchmarks/harness/analysis/nsys_graph_gate.py`. For each segment it reports wall time and the time no kernel, copy or memset runs on either GPU, per step, on the engine thread's NVTX ranges:

- `attention`;
- the expand gap: from the end of `attention` to the next `moe`;
- the MoE entry: from the `moe` start to its `res_wait`;
- `res_wait`.

| Per step (ms) | C1 404k wall | C1 both idle | C6 404k wall | C6 both idle |
|---|---:|---:|---:|---:|
| `attention` (head + eager body + tail) | 6.92 | 0.61 | 12.25 | 0.54 |
| expand gap (`expand_prepare(ffn)`, Engram gather, prepare) | 0.68 | 0.13 | 1.04 | 0.09 |
| MoE entry (router, top-k, shared expert, peer staging) | 2.59 | 0.40 | 2.77 | 0.13 |
| **Addressable by `=2`** | 10.19 | **1.14** | 16.06 | **0.76** |
| `res_wait` (route read-back) | 9.23 | 1.63 | 33.42 | 2.92 |
| Whole capture window (step) | 26.73 | 4.21 | 79.01 | 9.66 |

The C1 `res_wait` split (`nsys_wait_split.py`):

- the owner GPU runs this layer's attention and indexer for 4.50 ms, the residual/hyper-connection for 0.86 and the router/shared expert/staging for 0.85;
- it idles 2.85 ms. In 1.63 ms of that the peer is idle too; for the rest the peer runs its TP attention half (0.84) and copies (0.28).

Kernel launches per C1 step: 1,486 + 1,720. C6: 2,045 + 3,005, as in E0.

**Reading.**

- **C1 is not host-bound in the captured segments.** The host reaches the read-back early and then waits 9.2 ms per step for GPU work. Both GPUs idle only 1.14 ms per step inside the segments the graphs replace.
- The §7 rule therefore says the **low end (≤ 2 ms)** applies: only inter-kernel gaps can go, plus at most this 1.14 ms of host-issue idle.
- At ≥ 1 ms the C6 A/B arm was kept, per the plan. At C6 the addressable idle is 0.76 ms of a 79 ms step.

Files: `G0-c1.graph-gate.txt`, `G0-c6.graph-gate.txt`, `G0-c1.wait-split.txt`, `G0-c6.wait-split.txt`, `G0-c1.families.txt` and `G0-c6.families.txt`. The `.nsys-rep` captures (29 / 37 MB) and `.sqlite` exports (72 / 90 MB) stay on the workstation and are not committed: nsys records the target's environment (`TARGET_INFO_SYSTEM_ENV`), which includes the API key. `.gitignore` now excludes `*.nsys-rep` and `*.sqlite` under `benchmarks/results/`.

## B. Identity and smoke

| Boot | Flags (on top of production) | Work | Hashes | `decode_graph` (final) | Result |
|---|---|---|---|---|---|
| **I1** | `DS4_DECODE_GRAPH=2 DS4_DECODE_GRAPH_VERIFY=1 DS4_DECODE_GRAPH_STRICT=1 DS4_DECODE_GRAPH_TRACE=1` | prime, C6 ×2, C1 ×2, 25k ×2 | prime ok, C6 18/18, C1 3/3, 25k 2/2 | replays head 42,640 / tail 42,640, captures 1,360 + 1,360, 1,200 graphs held; `routes_verified` 45,440, `routes_mismatched` 0; `capture_failed`, `node_mismatch`, `input_mismatch`, `span_error`, `region_failed`, `capture_disabled` all 0; `disabled: false` | **pass** |
| **B36** | `DS4_DECODE_GRAPH=2 DS4_DECODE_GRAPH_BUCKETS=31,36` | C1 ×2 (cold agent-0 prefill alone in wave 0), 25k ×2 | C1 3/3, 25k 2/2 | 907,760 padded rows for 407,440 real; replays 28,520 / 28,440; all failure counters 0 | **pass** (C1 at 7 → 31 rows runs 179 tok/s: padded compute, a check only) |
| **INJ** | `DS4_DECODE_GRAPH=2 DS4_DECODE_GRAPH_INJECT_FAIL=1` | C1 ×2, 25k ×2 | C1 3/3, 25k 2/2 | `capture_failed` = 1 (`layer 0 bucket 1 segment Head: end-capture status 901 … injected legacy-stream launch failed (CUDA error 906)`, during the boot's decode warm-up); `disabled: false`, `region_failed` 0; 26,479 head replays afterwards | **pass** |
| **POI** | `DS4_DECODE_GRAPH=2 DS4_DECODE_ARENA_POISON=1` | C6 ×1, C1 ×1 | C6 12/12, C1 2/2 | all failure counters 0; arena v2: 391,740 poison checks, 0 unchecked, survivors / foreign-thread / disabled steps 0, no `POISON CHECK FAILED` | **pass** |

Notes:

- **The padding check uses `31,36`, not `36`.** `bucket_for` never pads across the 32-row MXFP8 tile switch, so `DS4_DECODE_GRAPH_BUCKETS=36` runs C1's 7-row steps exactly, without padding (the unit test asserts `bucket_for(7, [36]) = 7`). `31,36` pads every step of 1–31 rows to 31, and steps of 32–35 rows to 36.
- **`stale` recaptures.** They concentrate at 25k: 1,120–1,360 per boot, against 0–80 in the C1 phase and 160–320 in C6. The 25k prefills between waves regrow TP staging and dense scratch, so every graph whose fingerprint moved is dropped and recaptured, and each destroy synchronizes. The 25k throughput did not move (section C).
- **Coverage.** In G's C1 phase, every step but one ran both segments on all 40 layers: 31,040 replays = 388 × 80; fallbacks were 120 `ineligible` (the restore steps) and 80 `stale`. C6 404k fell back `rows_over_max` on 7,920 / 40 = 198 of 636 steps (above 36 rows). 25k fell back on 146 of 473 steps.

## C. A/B/A (C / G / C), `DS4_STEP_TIMING=1 DS4_MOE_STATS=0` (02:25–02:57 PST)

All three arms also carried `DS4_PREFILL_TIMING=1 DS4_DECODE_PHASE_WINDOW=128`. The phase windows straddle the C6/C1 boundary, so they are not used.

C1 step = mean measured-wave decode span ÷ steps per wave (`batch_steps` in the C1 window ÷ 3 waves = 131.0 in every arm; 5.86 tokens per step). C1 has no `DS4_STEP_TIMING` line.

| | A1 | **G** (`DS4_DECODE_GRAPH=2`) | A2 |
|---|---:|---:|---:|
| **C1 404k median upstream tok/s** (2 waves) | 220.2 | **223.3** (+1.4 / +1.2 %) | 220.6 |
| C1 waves, warm-up first | 218.6 / 220.0 / 220.3 | 221.6 / 223.4 / 223.2 | 219.0 / 220.1 / 221.1 |
| **C1 step (ms)** | 26.59 | **26.23** (−0.36 / −0.31) | 26.54 |
| C1 decode spans (s) | 3.508 / 3.486 / 3.481 | 3.461 / 3.434 / 3.437 | 3.502 / 3.484 / 3.469 |
| C6 404k median upstream tok/s | 341.6 | 345.4 (+1.1 %) | 341.6 |
| C6 waves, warm-up first | 312.9 / 333.2 / 350.0 | 310.3 / 342.6 / 348.2 | 311.1 / 335.3 / 348.0 |
| C6 step timing: draft / forward / finish (ms) | 8.28 / 66.45 / 1.88 | 8.24 / 67.11 / 1.86 | 8.22 / 66.62 / 1.83 |
| 25k C6 tok/s (measured wave; warm-up) | 526.6 (564) | 525.6 (563) | 524.8 (565) |
| 25k step timing: forward (ms) | 59.74 | 59.86 | 59.64 |
| `decode_expert_fills`: coding / C1 / 25k | 17,618 / 1,065 / 3,053 | **18,285 / 1,223** / 3,249 | 17,064 / 1,040 / 3,223 |
| Free VRAM minimum, MiB (GPU 1 / GPU 2): prime | 108 / 490 | 416 / 784 | 98 / 328 |
|   coding (C6) | 202 / 852 | 470 / 794 | 202 / 618 |
|   **C1** | 1,490 / 1,008 | **1,216 / 804** | 1,484 / 1,014 |
|   25k | 918 / 882 | 902 / 804 | 974 / 918 |
| Free VRAM right after boot (MiB) | 10,356 / 6,222 | 9,730 / 5,466 | 9,984 / 6,732 |
| Graphs held at the end | | 1,120 (1,360 peak) | |
| Prime s, boot s | 210.5, 79 | 208.1, 80 | 213.3, 80 |
| Hashes (prime, C6, C1, 25k) | ok, 18/18, 3/3, 2/2 | ok, 18/18, 3/3, 2/2 | ok, 18/18, 3/3, 2/2 |
| `MoE allocation OOM … retry` lines, `exhausted` | 3, 0 | 3, 0 | 2, 0 |
| Fatal lines, cores, Xid | 0, 0, 17 → 17 | 0, 0, 17 → 17 | 0, 0, 17 → 17 |

**Graph memory.**

- The fixed arena is 20 MiB per device (boot line `decode graph arena on device N: 20 MiB for 36 rows`).
- The executable graphs' own memory was not isolated, because the expert cache sizes itself to the free headroom.
- G's C1-phase floor is 268–274 MiB (GPU 1) and 204–210 MiB (GPU 2) below both controls, with 1,360 graphs held. That puts arena plus graphs at roughly ≤ 0.25 GiB per device, the likely cause of the higher fills.
- The other phases' floors are within the control range.

### Gates (G)

| Gate | Result |
|---|---|
| C1 step down beyond noise, tok/s up | **Marginal.** −0.33 ms and +1.3 %, and every G wave is above every A wave. But other flag-off boots of the same code ran 223.7 (G0, this session) and 223.9 / 220.1 (E0 N1 / N2), and G sits inside that range. The design estimated 2–6 ms; the measurement is 6–16 % of its low end |
| C6 and 25k within 3 % | Pass (C6 +1.1 %, 25k −0.2 / +0.2 %) |
| Identical outputs | Pass (all boots) |
| Fills ≤ 1.05× | **Fail:** C1 ×1.16 (1,223 against 1,040–1,065), coding ×1.05 (×1.04 / ×1.07); 25k ×1.03 |
| VRAM floor ≥ control − (20 MiB + graph memory) | Not met on the C1 floor (−204 to −274 MiB, more than the 20 MiB arena). Graph memory was not isolated |
| No faults, hangs | Pass (8 boots, Xid 17 → 17, no core, no fatal line, watchdog silent) |

## Decision

- **F9 stage B/C (`DS4_DECODE_GRAPH=2`) is not promoted.**
  - It is correct, and multi-device stream capture works on this driver.
  - It replays every C1 404k step's attention, dense and router segment on all 40 layers. That saves 0.33 ms of a 26.6 ms step (+1.3 %), inside the cross-boot noise.
  - It costs ~0.2–0.27 GiB of VRAM per device and 5–16 % more expert fills.
  - Essays and needles (step 5) were not run, since G did not win.
- **Why the estimate missed.** The gating capture already showed it: inside the replaced segments both GPUs are idle only 1.14 ms per C1 step, and the host spends 9.2 ms per step waiting in the route read-back. The C1 step is paced by GPU work and the owner/peer dependency chain, not by launch or host issue. A graph removes host issue time that was already hidden behind GPU work. vLLM's 18.4 ms C1 step comes from less GPU work and fewer cross-GPU dependencies per layer, not from graphs alone.
- **Follow-ups that this measurement closes or bounds:**
  - **B2** (one graph per body-free layer) and **fence trimming** together can recover at most the remaining ~1 ms of both-idle time in these segments. Dropped.
  - **C1-index / C-compressor / C6-index** (capturing the indexer and compressor) target layers whose launch overhead is likewise hidden. Not worth 1–3 weeks on this evidence.
  - **Stage D** (the post-routing segment) is where the remaining both-idle time sits: `res_wait` idle 1.63, plus acquisition after the read-back. It still has the miss problem of stage A §0. Not scheduled.
  - What the profile does point at, per C1 step: the owner idles 2.85 ms inside `res_wait` waiting on the peer, and the window has 4.2 ms of both-idle time. That is F5 (`DS4_TP_DENSE=0` at decode, which removes the peer half and the wires from the owner's critical path) and F8 (context-parallel attention).
- **The branch is merged into `main` default-off** (fast-forward to `2be4da5`). The A controls on this image reproduce r68c (above), and the flag-off path is unchanged (`--off` check: no `decode_graph` block).
- **Production is unchanged** on `ds4-flash-rs:tp2-r68c-20261205` with the same env, restored by the harness after each session.

## Checks

- 8 boots in two sessions (G0, I1, B36; then INJ, POI, A1, G, A2).
- Xid 17 → 17. No core, no fatal line, no `recovery=exhausted`, 0–3 recovered `MoE allocation OOM … retry` lines per boot (as in the controls).
- The watchdog never fired. The benchmark prefix tier (25 GiB) was deleted.
- Production `dsv41-flash-rust` was restored by `model-cli switch dsv41-flash-rust` after each session and is healthy on `tp2-r68c-20261205`.

Raw: [results/agents/f9-graph-bc-20261206/](../results/agents/f9-graph-bc-20261206/):

- the scripts `arm.sh`, `session.sh`, `check.py` (`--graph`, `--verify`, `--inject`, `--off`, `--arena2`), `summarize.py` (→ `summary.jsonl`) and `watchdog.sh`;
- `runner.log` and the per-arm `.meta`, `.env`, `.metrics-*.json`, `.metrics.jsonl`, `.server.log.gz`, `.vram` and client `.jsonl` files;
- the G0 captures and their analyses.
