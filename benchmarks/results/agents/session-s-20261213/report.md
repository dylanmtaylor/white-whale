# Turn-TTFT bracket (2026-12-12T09:03:55-08:00)

Image `?`. Plan: [turn-ttft-bracket.md](../../../harness/plans/turn-ttft-bracket.md).

**Verdict: incomplete**

- missing arm runs: L/t1, L/t2, B/t1, B/t2
- paired chain re-send missing (pair-a and pair-b on L-pair and B-pair)
- gate 1 not run (L g1/g2)
- gate 2 not run (K re-sends)

## Arms per seed base (both halves)

| Arm/seed | Class | n | TTFT mean / median / p90 s | Σ TTFT s | Tail mean / median | Turn restores |
|---|---|---:|---|---:|---|---:|

| Arm/seed | tool rows median | tool TTFT median s | tool prefill s median | eligible tool → turn restores | /metrics restores_turn / turn_rows_saved / turn_clips | stores B/request | fit |
|---|---:|---:|---:|---|---|---:|---|

## Paired chain re-send (B's t1a / t1b on fresh L and B boots; B − L per request)

Not run.

## Identity gates

1. Flag off (L g1 + g2): – vs `2bb91304ddcd` → not run
2. Cold / seeded re-sends: not run
4. C3 vs solo: –/– same (not run)
5. Guards: ok
6. Idle replay: not run

| Boot | Re-send | Request | Restored | Kind | Clips | TTFT s | sha = source | Batch steps (source) | Decode steps (source) | Status |
|---|---|---|---:|---|---:|---:|:-:|---|---|---|
| KE1 | cold | plan-fastapi-review/2.0 | 0 | – | 2 | 5.100 | = | 606 (601) | 599 (599) | same |

## Default set and guards

Default set: {}

| Guard | Prime | Phase hashes | C1 tok/s | C1 step ms | 25k tok/s | Xid Δ | MemAvailable after |
|---|---|---|---:|---:|---:|---:|---|
| guard-E-c1 | ok | ok | 325.9 | 18.68 | – | 0 | 252624285696 |

## Per boot and step

| Boot/step | Class | n | TTFT mean / median / p90 s | Σ TTFT s | Tail mean / median | Turn restores |
|---|---|---:|---|---:|---|---:|
| E/ud1 | first | 2 | 2.092 / 2.092 / 3.716 | 4.18 | 20350 / 20349.5 | 0 |
| E/ud1 | tool | 2 | 0.474 / 0.474 / 0.735 | 0.95 | 1034 / 1033.5 | 1 |
| E/ud1 | user | 4 | 0.260 / 0.242 / 0.329 | 1.04 | 351 / 124.5 | 4 |
| E/ud1 | repeat | 6 | 0.076 / 0.080 / 0.089 | 0.46 | 41 / 47.0 | 0 |
| E/ud1 | all | 14 | 0.474 / 0.220 / 0.735 | 6.63 | 3173 / 92.5 | 5 |
| E/ud2 | first | 2 | 0.325 / 0.325 / 0.349 | 0.65 | 1036 / 1036.0 | 0 |
| E/ud2 | tool | 3 | 0.378 / 0.240 / 0.762 | 1.14 | 776 / 962 | 2 |
| E/ud2 | user | 4 | 0.237 / 0.237 / 0.263 | 0.95 | 266 / 127.0 | 4 |
| E/ud2 | repeat | 4 | 0.061 / 0.063 / 0.068 | 0.24 | 26 / 24.5 | 0 |
| E/ud2 | all | 13 | 0.229 / 0.225 / 0.349 | 2.98 | 428 / 123 | 6 |
| E/udm1 | first | 4 | 1.330 / 0.294 / 4.617 | 5.32 | 8871 / 657.5 | 1 |
| E/udm1 | tool | 11 | 0.828 / 0.338 / 1.946 | 9.10 | 5246 / 807 | 8 |
| E/udm1 | user | 8 | 0.745 / 0.338 / 1.237 | 5.96 | 4568 / 801.5 | 7 |
| E/udm1 | repeat | 3 | 0.083 / 0.082 / 0.091 | 0.25 | 47 / 49 | 0 |
| E/udm1 | all | 26 | 0.794 / 0.313 / 1.946 | 20.63 | 4995 / 570.0 | 16 |
| E/udm1s | first | 2 | 0.114 / 0.114 / 0.151 | 0.23 | 48 / 48.5 | 0 |
| E/udm1s | tool | 12 | 0.239 / 0.238 / 0.294 | 2.87 | 530 / 508.0 | 12 |
| E/udm1s | user | 4 | 0.229 / 0.241 / 0.251 | 0.92 | 417 / 454.0 | 4 |
| E/udm1s | all | 18 | 0.223 / 0.234 / 0.292 | 4.02 | 451 / 447.0 | 16 |
| E/udx1 | first | 2 | 2.169 / 2.169 / 3.908 | 4.34 | 17508 / 17507.5 | 1 |
| E/udx1 | tool | 7 | 0.271 / 0.262 / 0.299 | 1.90 | 557 / 527 | 7 |
| E/udx1 | user | 4 | 0.224 / 0.228 / 0.267 | 0.90 | 351 / 333.0 | 4 |
| E/udx1 | all | 13 | 0.549 / 0.262 / 0.430 | 7.13 | 3101 / 527 | 12 |
| E/udx2 | first | 2 | 0.223 / 0.223 / 0.232 | 0.45 | 306 / 306.0 | 2 |
| E/udx2 | tool | 18 | 0.233 / 0.231 / 0.277 | 4.19 | 600 / 569.0 | 18 |
| E/udx2 | user | 4 | 0.241 / 0.230 / 0.308 | 0.96 | 667 / 714.5 | 4 |
| E/udx2 | all | 24 | 0.233 / 0.231 / 0.283 | 5.60 | 587 / 569.0 | 24 |
| W/ud1 | first | 2 | 2.117 / 2.117 / 3.786 | 4.23 | 20350 / 20349.5 | 0 |
| W/ud1 | tool | 3 | 0.718 / 0.265 / 1.647 | 2.15 | 4867 / 1075 | 0 |
| W/ud1 | user | 4 | 1.516 / 1.518 / 1.996 | 6.06 | 13394 / 12973.0 | 2 |
| W/ud1 | all | 9 | 1.384 / 1.041 / 1.996 | 12.45 | 12097 / 8333 | 2 |
| W/ud2 | first | 2 | 0.353 / 0.353 / 0.381 | 0.71 | 1036 / 1036.0 | 0 |
| W/ud2 | tool | 6 | 0.572 / 0.310 / 0.653 | 3.43 | 3610 / 1223.0 | 5 |
| W/ud2 | user | 4 | 1.559 / 1.573 / 2.013 | 6.24 | 13173 / 13397.5 | 1 |
| W/ud2 | all | 12 | 0.864 / 0.517 / 1.943 | 10.37 | 6369 / 3000.0 | 6 |
| W/udm1 | first | 4 | 1.580 / 0.893 / 4.437 | 6.32 | 10535 / 3985.5 | 0 |
| W/udm1 | tool | 15 | 0.286 / 0.304 / 0.346 | 4.29 | 549 / 452 | 15 |
| W/udm1 | user | 8 | 0.909 / 0.677 / 2.030 | 7.28 | 6865 / 4440.5 | 6 |
| W/udm1 | all | 27 | 0.662 / 0.305 / 1.660 | 17.89 | 3900 / 581 | 21 |
| W/udm1s | first | 2 | 0.092 / 0.092 / 0.106 | 0.18 | 48 / 48.5 | 0 |
| W/udm1s | tool | 15 | 0.265 / 0.243 / 0.328 | 3.98 | 553 / 470 | 15 |
| W/udm1s | user | 3 | 0.252 / 0.250 / 0.286 | 0.76 | 709 / 605 | 3 |
| W/udm1s | repeat | 1 | 0.065 / 0.065 / 0.065 | 0.07 | 31 / 31 | 0 |
| W/udm1s | all | 21 | 0.237 / 0.240 / 0.286 | 4.98 | 503 / 470 | 18 |
| W/udx1 | first | 2 | 2.558 / 2.558 / 3.663 | 5.12 | 21540 / 21539.5 | 0 |
| W/udx1 | tool | 9 | 0.256 / 0.246 / 0.295 | 2.31 | 549 / 476 | 9 |
| W/udx1 | user | 4 | 0.209 / 0.196 / 0.267 | 0.83 | 265 / 162.5 | 4 |
| W/udx1 | all | 15 | 0.550 / 0.246 / 1.454 | 8.26 | 3272 / 476 | 13 |
| W/udx2 | first | 2 | 1.247 / 1.247 / 1.251 | 2.49 | 8370 / 8370.0 | 0 |
| W/udx2 | tool | 18 | 0.209 / 0.220 / 0.265 | 3.77 | 460 / 378.5 | 18 |
| W/udx2 | user | 4 | 0.229 / 0.227 / 0.265 | 0.92 | 639 / 594.0 | 4 |
| W/udx2 | all | 24 | 0.299 / 0.223 / 0.273 | 7.18 | 1149 / 486.5 | 22 |

## Boots

| Boot | Arm | Env | Steps | Xid before → after | Fatal |
|---|---|---|---|---|---:|
| E | E | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_IDLE_OWN_OUTPUT=1` | ud1, ud2, udm1, udm1s, udx1, udx2 | 519 → 519 | 0 |
| KE1 | KE | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_IDLE_OWN_OUTPUT=1` |  | 519 → 519 | 0 |
| W | W | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` | ud1, ud2, udm1, udm1s, udx1, udx2 | 519 → 519 | 0 |

Floor attribution: `<boot>/<step>.prefill-timing.txt` (analysis/prefill_timing.py --min-rows 128 on the step's engine log).
