# F2 measured: `DS4_RESIDENT_NOWAIT=1` with decode arena v2 (2026-12-05/06)

TODO item 1, lever F2. This follows the [blocked F2 attempt](f2-resident-nowait-20261205.md) and the [NOWAIT arena audit](../../docs/notes/nowait-arena-audit-2026-12-05.md). Branch `experiment/nowait-arena` (`ee1ab1a`) is `main` (`6b7324b`) plus three changes: an allow-list entry that lets arena v2 run under `DS4_RESIDENT_NOWAIT=1`, the boot log line `decode MoE path: …`, and the `/metrics` `decode_moe` counters.

The image is `ds4-flash-rs:nowait-arena-20261205` (`sha256:7f8f13ee…`, revision `ee1ab1a`), built with `--features recipe-prefill,flashinfer-prefill`. Every arm ran production.env (`DS4_DECODE_ARENA=2 DS4_DECODE_ARENA_MIB=128 DS4_FREE_BATCH=1 DS4_LAZY_CAPACITY=1 DS4_WARMUP_DECODE=1`) plus `DS4_MOE_STATS=0`. No arm set `DS4_EXPERT_STATS` or `DS4_GPU_DISPATCH_VERIFY`. All arms ran at 600 W, with a fresh prefix tier and GPU core dumps on. The harness was `/tmp/ds4-nowait/benchmarks/harness`, whose override.yml forwards the flags. Each arm's flags were checked with `docker exec … env` (`<arm>.env`).

The workload per boot (2-sample cap):

1. Cold six-client 404k coding prime (`six_streams.py --seed 26611502719397 --input 404000 --output 128`).
2. `long_decode.py --histories vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2`: one warm-up wave and 2 measured waves.
3. 25k C6 (`decode.sh`, `WAVES=2 VARY=7`).

**Outcome: the no-wait path really ran this time, and it is rejected.**

- On coding, X ran at 315.4 tok/s against 341.5 and 340.4 for the two controls (−7.6 / −7.3 %). The control spread is 0.3 %.
- Host forward time rose by 5.0–5.3 ms per step.
- Expert fills per coding window rose ×1.55–1.60 (the gate is ≤ 1.05).
- The NOWAIT code itself is safe with the arena: the poison lifetime boot was clean and all outputs were identical.
- The branch is diagnostics plus a safe allow-list entry, so it is merged into `main` (`325b8ed`). Production is unchanged.

## P1: poison lifetime boot (23:59–00:09 PST)

Flags: production.env + `DS4_RESIDENT_NOWAIT=1 DS4_DECODE_ARENA_POISON=1 DS4_MOE_STATS=0`.

- **Boot log.** The log shows `decode arena v2: on`, then `decode arena v2: poison on` for device 0 and for device 1, then `decode MoE path: resident no-wait (DS4_RESIDENT_NOWAIT=1)`. It has no `refused` line.
- **Outputs.** Prime 6/6 matched the reference hashes, coding 18/18 matched the vllm-gap A1 hashes, and 25k matched 2/2 waves against the e0-e2 C2 reference.
- **Arena v2 at the end of the run:**
  - `poison_checked` 1,414,893 and `poison_unchecked` 0;
  - `survivors` 0, `foreign_thread` 0, `disabled_steps` 0;
  - 87 fallbacks and 40 oversize requests (pooled, as in the controls);
  - no `POISON CHECK FAILED`.
- **`decode_moe`.** `path` = `resident-nowait`, with 44,160 no-wait layers, 17,000 fix-up layers and **0 waiting layers**. Fix-up layers were 38.5 % of no-wait layers over the whole boot.
- **Faults.** No fatal line, no core, Xid 17 → 17. The three `MoE allocation OOM … recovery=retry` lines match the r68c E3 arms, which logged 2–3.
- **Pass.** Coding under poison ran at 273 tok/s; poison NaN-fills every returned slice, so P1 is not a speed arm.

## A/B/A: C1, X1, C2 (00:09–00:40 PST)

- C arms: `DS4_MOE_STATS=0 DS4_STEP_TIMING=1`. Both logged `decode MoE path: resident waiting (DS4_RESIDENT_NOWAIT unset)`.
- X arm: C plus `DS4_RESIDENT_NOWAIT=1`. It logged `resident no-wait`.

| | C1 | **X1** | C2 |
|---|---:|---:|---:|
| Coding median upstream tok/s (2 waves) | 341.5 | **315.4** (−7.6 / −7.3 %) | 340.4 |
| Coding waves, warm-up first | 309.3 / 335.3 / 347.7 | 300.3 / 311.8 / 319.0 | 310.6 / 336.1 / 344.7 |
| step-timing `forward_ms` | 66.42 | **71.70** (+5.3 / +5.0) | 66.66 |
| step-timing `draft_ms` | 8.12 | 7.43 | 8.22 |
| 25k C6 tok/s (measured wave; warm-up) | 524 (565) | 511 (551), −2.5 / −2.7 % | 525 (562) |
| `decode_expert_fills`, coding window | 16,791 | **26,905** (×1.60 / ×1.55) | 17,403 |
| `decode_expert_fills`, 25k window | 3,084 | 3,401 (×1.10 / ×1.09) | 3,120 |
| Free VRAM minimum, MiB (GPU 1 / GPU 2) | 44 / 628 | 206 / 482 | 380 / 478 |
| `decode_moe.path` | resident-wait | resident-nowait | resident-wait |
| No-wait layers, coding / 25k | 0 / 0 | 23,960 / 18,600 | 0 / 0 |
| Fix-up layers, coding / 25k | 0 / 0 | 13,087 (54.6 %) / 2,732 (14.7 %) | 0 / 0 |
| Waiting layers, coding / 25k | 24,000 / 18,680 | **0 / 0** | 24,040 / 18,640 |
| Arena v2 fallbacks, boot total | 130 | 178 | 146 |
| Prime s, boot s | 210.5, 80 | 211.1, 79 | 209.6, 80 |
| Hashes (prime, coding, 25k) | ok, 18/18, 2/2 | ok, 18/18, 2/2 | ok, 18/18, 2/2 |
| Fatal lines, cores, Xid | 0, 0, 17 → 17 | 0, 0, 17 → 17 | 0, 0, 17 → 17 |

The free-VRAM row is the minimum across the prime, coding and 25k phases.

### Gates

| Gate | Result |
|---|---|
| Coding: X above both Cs beyond noise, or a consistent forward-ms drop | **Fail.** X is 7.3–7.6 % below both Cs; the C spread is 0.3 %. Forward time rose 5 ms. |
| 25k within 3 % | Pass, narrowly (−2.5 / −2.7 %). |
| Identical outputs | Pass. |
| Fills ≤ 1.05× | **Fail.** Coding ×1.55–1.60; 25k ×1.09–1.10. |
| VRAM minimum ≥ C − 100 MiB | Pass. |
| No faults | Pass. |

The decode route read-back wait (`router_wait`) is only reported by `DS4_PREFILL_TIMING` for prompt chunks, so it is not available per decode step without nsys. The forward-ms rise answers the question anyway.

### Why it loses

The waiting path compacts the read-back routes on the host every layer and touches every routed expert in the LFU cache (`forward_resident`, step 3). The no-wait layer launches from device-built descriptors and reads the routes back only when a route has no slot. In that case it touches only the missing experts.

Under `DS4_EXPERT_EVICTION=lfu`, resident hits therefore stop being counted, and eviction picks experts that are still hot. The effects:

- Coding expert fills rose ×1.6.
- More than half of the coding no-wait layers (54.6 %) needed the fix-up: a router-score read-back, `capacity()`, `acquire`, an upload and a second kernel. That serial work outweighs the read-back the path saves.
- At 25k only 14.7 % of layers needed a fix-up, which is why the loss there is smaller (−2.6 %).

This mechanism is read from the code and the counters. It was not traced. A version that feeds device-side hit counts back into the LFU would be a different experiment.

## Decision

- **`DS4_RESIDENT_NOWAIT=1` is rejected**, this time on the measured no-wait path. This settles E1's void result.
- **`experiment/nowait-arena` is merged into `main`** with a real merge (`325b8ed`). It contains:
  - the allow-list entry (`Audited::Either` for `DS4_RESIDENT_NOWAIT`, plus `DS4_SYNC_FREE` now refused);
  - the boot log line;
  - the `/metrics` `decode_moe` block (one relaxed atomic increment per resident layer).

  With default flags the arena eligibility and the decode path are unchanged. The C arms on the branch image matched the r68c reference hashes and ran at 340–342 tok/s, inside the r68c band (E0 on r68c: 336.5–350.8).
- **No production change.** Production stays on `ds4-flash-rs:tp2-r68c-20261205` with the same env. `main` now differs from that image only by these diagnostics.

## Checks

- 4 boots. Xid 17 → 17. No core dump, no fatal line, no `POISON CHECK FAILED`.
- Production restored on `tp2-r68c-20261205`: healthy, smoke answer "OK.", `DS4_RESIDENT_NOWAIT` unset, arena v2 env present.

Raw: [results/agents/f2-nowait-20261205/](../results/agents/f2-nowait-20261205/). It holds the scripts `arm.sh`, `session.sh`, `check.py` and `summarize.py`, plus per-arm files: `.meta`, `.env`, `.metrics-*.json`, `.server.log.gz`, `.vram`, `runner.log` and `summary.jsonl`.
