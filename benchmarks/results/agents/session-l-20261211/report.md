# Turn-TTFT bracket (2026-12-11T03:40:11-08:00)

Image `white-whale:a4421c3`. Plan: [turn-ttft-bracket.md](../../../harness/plans/turn-ttft-bracket.md).

**Verdict: stop**

- gate 5 (guards): guard-BA-c1: hashes differ or the run failed; guard-Bp-c1: hashes differ or the run failed

## Arms per seed base (both halves)

| Arm/seed | Class | n | TTFT mean / median / p90 s | Σ TTFT s | Tail mean / median | Turn restores |
|---|---|---:|---|---:|---|---:|
| B/g | first | 4 | 1.375 / 0.575 / 3.882 | 5.50 | 10693 / 1903.5 | 0 |
| B/g | tool | 9 | 0.783 / 0.423 / 1.807 | 7.05 | 4029 / 1075 | 5 |
| B/g | user | 8 | 1.682 / 1.690 / 2.200 | 13.45 | 13284 / 13397.5 | 3 |
| B/g | all | 21 | 1.238 / 1.164 / 2.200 | 26.00 | 8824 / 8295 | 8 |
| B/t1 | first | 4 | 0.080 / 0.081 / 0.122 | 0.32 | 37 / 42.0 | 0 |
| B/t1 | tool | 13 | 0.590 / 0.349 / 1.020 | 7.67 | 2774 / 497 | 12 |
| B/t1 | user | 8 | 1.638 / 1.609 / 2.133 | 13.11 | 12714 / 12319.5 | 3 |
| B/t1 | all | 25 | 0.844 / 0.643 / 2.074 | 21.10 | 5517 / 1981 | 15 |
| B/t2 | first | 4 | 0.076 / 0.082 / 0.103 | 0.30 | 37 / 42.0 | 0 |
| B/t2 | tool | 23 | 0.438 / 0.354 / 0.565 | 10.08 | 1390 / 508 | 22 |
| B/t2 | user | 8 | 0.777 / 0.720 / 1.216 | 6.22 | 4449 / 3895.0 | 7 |
| B/t2 | all | 35 | 0.474 / 0.358 / 1.205 | 16.61 | 1935 / 494 | 29 |

| Arm/seed | tool rows median | tool TTFT median s | tool prefill s median | eligible tool → turn restores | /metrics restores_turn / turn_rows_saved / turn_clips | stores B/request | fit |
|---|---:|---:|---:|---|---|---:|---|
| B/g | 1075 | 0.423 | 0.414 | 5/5 (1.000) | 8 / 27136 / 0 | 0 | 0.410 s + 0.0944 ms/row |
| B/t1 | 497 | 0.349 | 0.341 | 12/12 (1.000) | 15 / 80896 / 0 | 0 | 0.347 s + 0.1005 ms/row |
| B/t2 | 508 | 0.354 | 0.345 | 22/22 (1.000) | 29 / 166464 / 0 | 0 | 0.335 s + 0.1015 ms/row |

## Paired chain re-send (B's t1a / t1b on fresh L and B boots; B − L per request)

- half a: n 13, mean Δ -0.283 s (gain 0.283 s), median Δ -0.213 s; first 0.001 s (n 2), user -0.103 s (n 4), tool -0.467 s (n 7); B re-send = B source output 13/13
- half b: n 12, mean Δ -0.355 s (gain 0.355 s), median Δ -0.254 s; first -0.025 s (n 2), user -0.033 s (n 4), tool -0.679 s (n 6); B re-send = B source output 12/12

## Identity gates

1. Flag off (L g1 + g2): – vs `2bb91304ddcd` → not run
2. Cold / seeded re-sends: ok
4. C3 vs solo: –/– same (not run)
5. Guards: FAIL; guard-BA-c1: hashes differ or the run failed; guard-Bp-c1: hashes differ or the run failed
6. Idle replay: not run

| Boot | Re-send | Request | Restored | Kind | Clips | TTFT s | sha = source | Batch steps (source) | Decode steps (source) | Status |
|---|---|---|---:|---|---:|---:|:-:|---|---|---|
| KA1 | cold | plan-rust-async/2.1 | 0 | – | 1 | 5.271 | = | 20 (15) | 13 (13) | same |
| KA2 | cold | plan-fastapi-review/1.0 | 0 | – | 1 | 4.663 | = | 2389 (2385) | 2383 (2383) | same |
| KA3 | cold | plan-rust-async/2.3 | 0 | – | 1 | 5.264 | = | 18 (13) | 11 (11) | same |
| KA4 | cold | plan-dashboard-spec/2.3 | 0 | – | 1 | 6.184 | = | 491 (485) | 483 (483) | same |
| KLA1 | cold | plan-rust-async/2.1 | 0 | – | – | 4.995 | ≠ | 20 (15) | 14 (13) | diff |
| KLA2 | cold | plan-fastapi-review/1.0 | 0 | – | – | 4.316 | ≠ | 2528 (2385) | 2523 (2383) | diff |

K − KL cold TTFT: plan-rust-async/2.1 +0.276 s, plan-fastapi-review/1.0 +0.348 s

## Default set and guards

Default set: {}

| Guard | Prime | Phase hashes | C1 tok/s | C1 step ms | 25k tok/s | Xid Δ | MemAvailable after |
|---|---|---|---:|---:|---:|---:|---|
| guard-B-prime | ok | ok | – | – | – | 0 | 252146532352 |
| guard-BA-c1 | DIFF | DIFF | – | – | – | – | 252250910720 |
| guard-BAR-prime | ok | ok | – | – | – | 0 | 252185415680 |
| guard-Bp-c1 | DIFF | DIFF | – | – | – | – | 252195049472 |
| guard-LA-c1 | ok | ok | 331.4 | 18.67 | – | 0 | 252299968512 |

## Per boot and step

| Boot/step | Class | n | TTFT mean / median / p90 s | Σ TTFT s | Tail mean / median | Turn restores |
|---|---|---:|---|---:|---|---:|
| BA/g1 | first | 2 | 2.131 / 2.131 / 3.821 | 4.26 | 20350 / 20349.5 | 0 |
| BA/g1 | tool | 3 | 0.707 / 0.272 / 1.609 | 2.12 | 4867 / 1075 | 0 |
| BA/g1 | user | 4 | 1.512 / 1.521 / 1.994 | 6.05 | 13394 / 12973.0 | 2 |
| BA/g1 | all | 9 | 1.381 / 1.050 / 1.994 | 12.43 | 12097 / 8333 | 2 |
| BA/pair-a (chain) | first | 2 | 0.068 / 0.068 / 0.100 | 0.14 | 30 / 29.5 | 0 |
| BA/pair-a (chain) | tool | 7 | 0.578 / 0.434 / 0.726 | 4.04 | 3942 / 1981 | 6 |
| BA/pair-a (chain) | user | 4 | 1.458 / 1.419 / 1.959 | 5.83 | 12542 / 12137.0 | 2 |
| BA/pair-a (chain) | all | 13 | 0.770 / 0.661 / 1.802 | 10.01 | 5986 / 4893 | 8 |
| BA/pair-b (chain) | first | 2 | 0.343 / 0.343 / 0.398 | 0.69 | 1036 / 1036.0 | 0 |
| BA/pair-b (chain) | tool | 6 | 0.300 / 0.209 / 0.235 | 1.80 | 1410 / 452.5 | 6 |
| BA/pair-b (chain) | user | 4 | 1.496 / 1.493 / 1.943 | 5.98 | 12885 / 12820.5 | 1 |
| BA/pair-b (chain) | all | 12 | 0.706 / 0.343 / 1.915 | 8.47 | 5173 / 1036.0 | 7 |
| BAR/pair-a (chain) | first | 2 | 2.008 / 2.008 / 3.560 | 4.02 | 20350 / 20349.5 | 0 |
| BAR/pair-a (chain) | tool | 7 | 0.582 / 0.419 / 0.746 | 4.08 | 3942 / 1981 | 6 |
| BAR/pair-a (chain) | user | 4 | 1.442 / 1.405 / 1.966 | 5.77 | 12542 / 12137.0 | 2 |
| BAR/pair-a (chain) | all | 13 | 1.066 / 0.746 / 1.966 | 13.86 | 9113 / 5671 | 8 |
| BAg2/g2 | first | 2 | 2.106 / 2.106 / 3.831 | 4.21 | 19468 / 19468.0 | 0 |
| BAg2/g2 | tool | 6 | 0.576 / 0.311 / 0.672 | 3.46 | 3610 / 1223.0 | 5 |
| BAg2/g2 | user | 4 | 1.542 / 1.543 / 2.026 | 6.17 | 13173 / 13397.5 | 1 |
| BAg2/g2 | all | 12 | 1.153 / 0.864 / 2.026 | 13.84 | 9441 / 6323.0 | 6 |
| Bp/g1 | first | 2 | 2.266 / 2.266 / 3.927 | 4.53 | 20350 / 20349.5 | 0 |
| Bp/g1 | tool | 3 | 0.880 / 0.421 / 1.827 | 2.64 | 4867 / 1075 | 0 |
| Bp/g1 | user | 4 | 1.659 / 1.659 / 2.144 | 6.64 | 13394 / 12973.0 | 2 |
| Bp/g1 | all | 9 | 1.535 / 1.178 / 2.144 | 13.81 | 12097 / 8333 | 2 |
| Bp/pair-a (chain) | first | 2 | 0.071 / 0.071 / 0.108 | 0.14 | 30 / 29.5 | 0 |
| Bp/pair-a (chain) | tool | 7 | 0.730 / 0.631 / 0.914 | 5.11 | 3942 / 1981 | 6 |
| Bp/pair-a (chain) | user | 4 | 1.620 / 1.592 / 2.154 | 6.48 | 12542 / 12137.0 | 2 |
| Bp/pair-a (chain) | all | 13 | 0.902 / 0.815 / 2.002 | 11.73 | 5986 / 4893 | 8 |
| Bp/pair-b (chain) | first | 2 | 0.500 / 0.500 / 0.540 | 1.00 | 1036 / 1036.0 | 0 |
| Bp/pair-b (chain) | tool | 6 | 0.439 / 0.351 / 0.392 | 2.64 | 1410 / 452.5 | 6 |
| Bp/pair-b (chain) | user | 4 | 1.660 / 1.671 / 2.111 | 6.64 | 12885 / 12820.5 | 1 |
| Bp/pair-b (chain) | all | 12 | 0.856 / 0.500 / 2.111 | 10.28 | 5173 / 1036.0 | 7 |
| J-B/g1 | first | 2 | 2.249 / 2.249 / 3.882 | 4.50 | 20350 / 20349.5 | 0 |
| J-B/g1 | tool | 3 | 0.874 / 0.423 / 1.807 | 2.62 | 4867 / 1075 | 0 |
| J-B/g1 | user | 4 | 1.671 / 1.657 / 2.205 | 6.68 | 13394 / 12973.0 | 2 |
| J-B/g1 | all | 9 | 1.534 / 1.181 / 2.205 | 13.80 | 12097 / 8333 | 2 |
| J-B/g2 | first | 2 | 0.501 / 0.501 / 0.533 | 1.00 | 1036 / 1036.0 | 0 |
| J-B/g2 | tool | 6 | 0.737 / 0.485 / 0.809 | 4.42 | 3610 / 1223.0 | 5 |
| J-B/g2 | user | 4 | 1.693 / 1.690 / 2.200 | 6.77 | 13173 / 13397.5 | 1 |
| J-B/g2 | all | 12 | 1.016 / 0.687 / 2.082 | 12.20 | 6369 / 3000.0 | 6 |
| J-B/t1a | first | 2 | 0.062 / 0.062 / 0.088 | 0.12 | 30 / 29.5 | 0 |
| J-B/t1a | tool | 7 | 0.722 / 0.643 / 0.908 | 5.05 | 3942 / 1981 | 6 |
| J-B/t1a | user | 4 | 1.620 / 1.588 / 2.144 | 6.48 | 12542 / 12137.0 | 2 |
| J-B/t1a | all | 13 | 0.897 / 0.804 / 1.977 | 11.65 | 5986 / 4893 | 8 |
| J-B/t1b | first | 2 | 0.098 / 0.098 / 0.122 | 0.20 | 44 / 44.0 | 0 |
| J-B/t1b | tool | 6 | 0.437 / 0.345 / 0.381 | 2.62 | 1410 / 452.5 | 6 |
| J-B/t1b | user | 4 | 1.657 / 1.657 / 2.133 | 6.63 | 12885 / 12820.5 | 1 |
| J-B/t1b | all | 12 | 0.787 / 0.365 / 2.074 | 9.44 | 5008 / 535.5 | 7 |
| J-B/t2a | first | 2 | 0.069 / 0.069 / 0.103 | 0.14 | 30 / 29.5 | 0 |
| J-B/t2a | tool | 13 | 0.494 / 0.303 / 0.605 | 6.42 | 1935 / 262 | 12 |
| J-B/t2a | user | 4 | 0.740 / 0.714 / 1.205 | 2.96 | 4061 / 3797.0 | 4 |
| J-B/t2a | all | 19 | 0.501 / 0.326 / 1.071 | 9.52 | 2182 / 351 | 16 |
| J-B/t2b | first | 2 | 0.082 / 0.082 / 0.100 | 0.17 | 44 / 44.0 | 0 |
| J-B/t2b | tool | 10 | 0.366 / 0.367 / 0.421 | 3.66 | 682 / 618.0 | 10 |
| J-B/t2b | user | 4 | 0.815 / 0.792 / 1.317 | 3.26 | 4837 / 4790.0 | 3 |
| J-B/t2b | all | 16 | 0.443 / 0.364 / 1.216 | 7.09 | 1641 / 578.0 | 13 |
| LA/g1 | first | 2 | 2.101 / 2.101 / 3.716 | 4.20 | 20350 / 20349.5 | 0 |
| LA/g1 | tool | 6 | 1.040 / 1.041 / 1.216 | 6.24 | 8607 / 8538.0 | 0 |
| LA/g1 | user | 4 | 1.604 / 1.617 / 2.019 | 6.42 | 14338 / 14332.5 | 0 |
| LA/g1 | all | 12 | 1.405 / 1.208 / 2.019 | 16.86 | 12474 / 9955.0 | 0 |
| LA/pair-a (chain) | first | 2 | 0.067 / 0.067 / 0.099 | 0.13 | 30 / 29.5 | 0 |
| LA/pair-a (chain) | tool | 7 | 1.044 / 0.939 / 0.942 | 7.31 | 8550 / 7645 | 0 |
| LA/pair-a (chain) | user | 4 | 1.561 / 1.583 / 1.944 | 6.24 | 13710 / 13935.5 | 0 |
| LA/pair-a (chain) | all | 13 | 1.053 / 0.939 / 1.821 | 13.69 | 8827 / 7719 | 0 |
| LA/pair-b (chain) | first | 2 | 0.368 / 0.368 / 0.405 | 0.74 | 1036 / 1036.0 | 0 |
| LA/pair-b (chain) | tool | 6 | 0.979 / 0.959 / 1.233 | 5.87 | 8568 / 8563.5 | 0 |
| LA/pair-b (chain) | user | 4 | 1.529 / 1.511 / 1.991 | 6.12 | 13141 / 13131.0 | 0 |
| LA/pair-b (chain) | all | 12 | 1.060 / 1.121 / 1.876 | 12.72 | 8837 / 9008.5 | 0 |
| Lp/g1 | first | 2 | 2.243 / 2.243 / 3.882 | 4.49 | 20350 / 20349.5 | 0 |
| Lp/g1 | tool | 6 | 1.162 / 1.145 / 1.367 | 6.97 | 8607 / 8538.0 | 0 |
| Lp/g1 | user | 4 | 1.754 / 1.766 / 2.177 | 7.01 | 14338 / 14332.5 | 0 |
| Lp/g1 | all | 12 | 1.539 / 1.336 / 2.177 | 18.47 | 12474 / 9955.0 | 0 |
| Lp/pair-a (chain) | first | 2 | 0.077 / 0.077 / 0.121 | 0.15 | 30 / 29.5 | 0 |
| Lp/pair-a (chain) | tool | 7 | 1.174 / 1.073 / 1.100 | 8.22 | 8550 / 7645 | 0 |
| Lp/pair-a (chain) | user | 4 | 1.678 / 1.700 / 2.108 | 6.71 | 13710 / 13935.5 | 0 |
| Lp/pair-a (chain) | all | 13 | 1.160 / 1.079 / 1.961 | 15.09 | 8827 / 7719 | 0 |
| Lp/pair-b (chain) | first | 2 | 0.499 / 0.499 / 0.534 | 1.00 | 1036 / 1036.0 | 0 |
| Lp/pair-b (chain) | tool | 6 | 1.102 / 1.069 / 1.322 | 6.61 | 8568 / 8563.5 | 0 |
| Lp/pair-b (chain) | user | 4 | 1.676 / 1.667 / 2.104 | 6.70 | 13141 / 13131.0 | 0 |
| Lp/pair-b (chain) | all | 12 | 1.193 / 1.259 / 2.065 | 14.31 | 8837 / 9008.5 | 0 |
| S2/chain-t2a-BA (chain) | first | 2 | 2.119 / 2.119 / 3.765 | 4.24 | 20350 / 20349.5 | 0 |
| S2/chain-t2a-BA (chain) | tool | 13 | 0.365 / 0.184 / 0.445 | 4.74 | 1935 / 262 | 12 |
| S2/chain-t2a-BA (chain) | user | 4 | 0.582 / 0.562 / 1.004 | 2.33 | 4061 / 3797.0 | 4 |
| S2/chain-t2a-BA (chain) | all | 19 | 0.595 / 0.237 / 1.004 | 11.31 | 4321 / 515 | 16 |
| S2/chain-t2a-Lp (chain) | first | 2 | 2.225 / 2.225 / 3.876 | 4.45 | 20350 / 20349.5 | 0 |
| S2/chain-t2a-Lp (chain) | tool | 13 | 1.032 / 0.932 / 1.535 | 13.41 | 7168 / 6958 | 0 |
| S2/chain-t2a-Lp (chain) | user | 4 | 1.032 / 1.061 / 1.358 | 4.13 | 7021 / 7285.0 | 0 |
| S2/chain-t2a-Lp (chain) | all | 19 | 1.157 / 0.932 / 1.535 | 21.99 | 8525 / 6958 | 0 |
| S2/chain-t2b-BA (chain) | first | 2 | 0.317 / 0.317 / 0.342 | 0.63 | 1036 / 1036.0 | 0 |
| S2/chain-t2b-BA (chain) | tool | 10 | 0.238 / 0.238 / 0.274 | 2.38 | 682 / 618.0 | 10 |
| S2/chain-t2b-BA (chain) | user | 4 | 0.685 / 0.682 / 1.163 | 2.74 | 4837 / 4790.0 | 3 |
| S2/chain-t2b-BA (chain) | all | 16 | 0.359 / 0.249 / 1.116 | 5.75 | 1765 / 764.0 | 13 |
| S2/chain-t2b-Lp (chain) | first | 2 | 0.483 / 0.483 / 0.515 | 0.97 | 1036 / 1036.0 | 0 |
| S2/chain-t2b-Lp (chain) | tool | 10 | 1.086 / 1.295 / 1.379 | 10.86 | 8074 / 10721.5 | 0 |
| S2/chain-t2b-Lp (chain) | user | 4 | 1.133 / 1.306 / 1.418 | 4.53 | 8005 / 9615.0 | 0 |
| S2/chain-t2b-Lp (chain) | all | 16 | 1.022 / 1.271 / 1.418 | 16.35 | 7177 / 10302.0 | 0 |

## Boots

| Boot | Arm | Env | Steps | Xid before → after | Fatal |
|---|---|---|---|---|---:|
| BA | B | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_COLD_RESIDENT_FIRST=1` | g1, pair-a, pair-b, qmt, qmtc-L, qmtc-off, qmtc-on | 519 → 519 | 0 |
| BAR | B | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_COLD_RESIDENT_FIRST=1 WW_COLD_RING=96 WW_MOE_CACHE_GIB=82` | pair-a | 519 → 519 | 0 |
| BAg2 | B | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_COLD_RESIDENT_FIRST=1` | g2 | 519 → 519 | 0 |
| Bp | B | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_COLD_RESIDENT_FIRST=probe` | g1, pair-a, pair-b | 519 → 519 | 0 |
| J-B | B | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` | g1, g2, qmt, t1a, t1b, t2a, t2b | 519 → 519 | 0 |
| KA1 | K | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_COLD_RESIDENT_FIRST=1` |  | 519 → 519 | 0 |
| KA2 | K | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_COLD_RESIDENT_FIRST=1` |  | 519 → 519 | 0 |
| KA3 | K | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_COLD_RESIDENT_FIRST=1` |  | 519 → 519 | 0 |
| KA4 | K | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024 WW_COLD_RESIDENT_FIRST=1` |  | 519 → 519 | 0 |
| KLA1 | KL | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0 WW_COLD_RESIDENT_FIRST=1` |  | 519 → 519 | 0 |
| KLA2 | KL | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0 WW_COLD_RESIDENT_FIRST=1` |  | 519 → 519 | 0 |
| LA | L | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0 WW_COLD_RESIDENT_FIRST=1` | g1, pair-a, pair-b | 519 → 519 | 0 |
| Lp | L | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0 WW_COLD_RESIDENT_FIRST=probe` | g1, pair-a, pair-b | 519 → 519 | 0 |
| S2 | L | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0 WW_COLD_RESIDENT_FIRST=probe` | chain-t2a-BA, chain-t2a-Lp, chain-t2b-BA, chain-t2b-Lp | 519 → 519 | 0 |

Floor attribution: `<boot>/<step>.prefill-timing.txt` (analysis/prefill_timing.py --min-rows 128 on the step's engine log).
