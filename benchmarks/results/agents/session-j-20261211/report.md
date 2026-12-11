# Turn-TTFT bracket (2026-12-10T20:11:20-08:00)

Image `white-whale:a56ac98`. Plan: [turn-ttft-bracket.md](../../../harness/plans/turn-ttft-bracket.md).

**Verdict: reject**

- paired gain 0.278315 s < 0.3 s on half a
- B t1: tool engine prefill median 0.341 s above the < 1,000-row branch (0.217 s)
- K re-sends > +0.3 s vs KL: plan-fastapi-review/1.0 +0.52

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
| L/g | first | 4 | 1.348 / 0.551 / 3.827 | 5.39 | 10693 / 1903.5 | 0 |
| L/g | tool | 9 | 1.116 / 1.012 / 1.366 | 10.04 | 8084 / 7246 | 0 |
| L/g | user | 8 | 1.733 / 1.753 / 2.191 | 13.87 | 13884 / 14286.0 | 0 |
| L/g | all | 21 | 1.395 / 1.270 / 2.191 | 29.30 | 10790 / 9357 | 0 |
| L/t1 | first | 4 | 0.080 / 0.086 / 0.112 | 0.32 | 37 / 42.0 | 0 |
| L/t1 | tool | 10 | 1.244 / 1.265 / 1.348 | 12.44 | 9997 / 10164.0 | 0 |
| L/t1 | user | 8 | 1.593 / 1.346 / 2.122 | 12.75 | 12523 / 11100.0 | 0 |
| L/t1 | all | 22 | 1.160 / 1.250 / 2.074 | 25.51 | 9105 / 9879.5 | 0 |
| L/t2 | first | 4 | 0.095 / 0.102 / 0.139 | 0.38 | 37 / 42.0 | 0 |
| L/t2 | tool | 23 | 0.937 / 1.087 / 1.427 | 21.55 | 6392 / 8781 | 0 |
| L/t2 | user | 8 | 1.275 / 1.335 / 1.511 | 10.20 | 9514 / 10593.5 | 0 |
| L/t2 | all | 35 | 0.918 / 1.087 / 1.498 | 32.13 | 6380 / 8781 | 0 |

| Arm/seed | tool rows median | tool TTFT median s | tool prefill s median | eligible tool → turn restores | /metrics restores_turn / turn_rows_saved / turn_clips | stores B/request | fit |
|---|---:|---:|---:|---|---|---:|---|
| B/g | 1075 | 0.423 | 0.414 | 5/5 (1.000) | 8 / 27136 / 0 | 0 | 0.410 s + 0.0944 ms/row |
| B/t1 | 497 | 0.349 | 0.341 | 12/12 (1.000) | 15 / 80896 / 0 | 0 | 0.347 s + 0.1005 ms/row |
| B/t2 | 508 | 0.354 | 0.345 | 22/22 (1.000) | 29 / 166464 / 0 | 0 | 0.335 s + 0.1015 ms/row |
| L/g | 7246 | 1.012 | 1.002 | 0/9 (0.000) | 0 / 0 / 0 | 0 | 0.370 s + 0.0938 ms/row |
| L/t1 | 10164.0 | 1.265 | 1.256 | 0/10 (0.000) | 0 / 0 / 0 | 0 | 0.102 s + 0.1157 ms/row |
| L/t2 | 8781 | 1.087 | 1.078 | 0/20 (0.000) | 0 / 0 / 0 | 0 | 0.367 s + 0.0907 ms/row |

## Paired chain re-send (B's t1a / t1b on fresh L and B boots; B − L per request)

- half a: n 13, mean Δ -0.278 s (gain 0.278 s), median Δ -0.192 s; first 0.021 s (n 2), user -0.141 s (n 4), tool -0.442 s (n 7); B re-send = B source output 13/13
- half b: n 12, mean Δ -0.341 s (gain 0.341 s), median Δ -0.268 s; first -0.004 s (n 2), user -0.021 s (n 4), tool -0.667 s (n 6); B re-send = B source output 12/12

## Identity gates

1. Flag off (L g1 + g2): 2bb91304ddcd vs `2bb91304ddcd` → ok; configurator-state bd69ad3e1899 = bd69ad3e1899, fastapi-review f2c88bd52bba = f2c88bd52bba, rust-async 2c10e19dcca4 = 2c10e19dcca4, dashboard-spec 276dd8351570 = 276dd8351570
2. Cold / seeded re-sends: ok
4. C3 vs solo: –/– same (not run)
5. Guards: ok
6. Idle replay: ok, idle_tool_prefill_tokens 19008

| Boot | Re-send | Request | Restored | Kind | Clips | TTFT s | sha = source | Batch steps (source) | Decode steps (source) | Status |
|---|---|---|---:|---|---:|---:|:-:|---|---|---|
| B-seed | seed | plan-rust-async/2.1 | 54464 | turn | – | 0.500 | ≠ | 15 (15) | 13 (13) | diff |
| K-seed | seed | plan-rust-async/2.1 | 0 | – | 1 | 5.563 | ≠ | 20 (15) | 13 (13) | diff |
| K1 | cold | plan-rust-async/2.1 | 0 | – | 1 | 5.452 | = | 20 (15) | 13 (13) | same |
| K2 | cold | plan-fastapi-review/1.0 | 0 | – | 1 | 4.990 | = | 2389 (2385) | 2383 (2383) | same |
| K3 | cold | plan-rust-async/2.3 | 0 | – | 1 | 5.383 | = | 18 (13) | 11 (11) | same |
| K4 | cold | plan-dashboard-spec/2.3 | 0 | – | 1 | 6.415 | = | 491 (485) | 483 (483) | same |
| KL1 | cold | plan-rust-async/2.1 | 0 | – | – | 5.204 | ≠ | 20 (15) | 14 (13) | diff |
| KL2 | cold | plan-fastapi-review/1.0 | 0 | – | – | 4.474 | ≠ | 2528 (2385) | 2523 (2383) | diff |
| KL3 | cold | plan-rust-async/2.3 | 0 | – | – | 5.136 | ≠ | 26 (13) | 20 (11) | diff |
| KL4 | cold | plan-dashboard-spec/2.3 | 0 | – | – | 6.155 | ≠ | 492 (485) | 485 (483) | diff |

K − KL cold TTFT: plan-rust-async/2.1 +0.248 s, plan-fastapi-review/1.0 +0.516 s, plan-rust-async/2.3 +0.247 s, plan-dashboard-spec/2.3 +0.260 s

## Default set and guards

Default set: {}

| Guard | Prime | Phase hashes | C1 tok/s | C1 step ms | 25k tok/s | Xid Δ | MemAvailable after |
|---|---|---|---:|---:|---:|---:|---|
| guard-L-25k | ok | ok | – | – | 752.0 | 0 | 251378290688 |
| guard-L-c1 | ok | ok | 331.6 | 18.66 | – | 0 | 251354726400 |
| guard-L-c6 | ok | ok | – | – | – | 0 | 251379617792 |
| guard-L-prime | ok | ok | – | – | – | 0 | 251170467840 |

## Per boot and step

| Boot/step | Class | n | TTFT mean / median / p90 s | Σ TTFT s | Tail mean / median | Turn restores |
|---|---|---:|---|---:|---|---:|
| B/g1 | first | 2 | 2.249 / 2.249 / 3.882 | 4.50 | 20350 / 20349.5 | 0 |
| B/g1 | tool | 3 | 0.874 / 0.423 / 1.807 | 2.62 | 4867 / 1075 | 0 |
| B/g1 | user | 4 | 1.671 / 1.657 / 2.205 | 6.68 | 13394 / 12973.0 | 2 |
| B/g1 | all | 9 | 1.534 / 1.181 / 2.205 | 13.80 | 12097 / 8333 | 2 |
| B/g2 | first | 2 | 0.501 / 0.501 / 0.533 | 1.00 | 1036 / 1036.0 | 0 |
| B/g2 | tool | 6 | 0.737 / 0.485 / 0.809 | 4.42 | 3610 / 1223.0 | 5 |
| B/g2 | user | 4 | 1.693 / 1.690 / 2.200 | 6.77 | 13173 / 13397.5 | 1 |
| B/g2 | all | 12 | 1.016 / 0.687 / 2.082 | 12.20 | 6369 / 3000.0 | 6 |
| B/t1a | first | 2 | 0.062 / 0.062 / 0.088 | 0.12 | 30 / 29.5 | 0 |
| B/t1a | tool | 7 | 0.722 / 0.643 / 0.908 | 5.05 | 3942 / 1981 | 6 |
| B/t1a | user | 4 | 1.620 / 1.588 / 2.144 | 6.48 | 12542 / 12137.0 | 2 |
| B/t1a | all | 13 | 0.897 / 0.804 / 1.977 | 11.65 | 5986 / 4893 | 8 |
| B/t1b | first | 2 | 0.098 / 0.098 / 0.122 | 0.20 | 44 / 44.0 | 0 |
| B/t1b | tool | 6 | 0.437 / 0.345 / 0.381 | 2.62 | 1410 / 452.5 | 6 |
| B/t1b | user | 4 | 1.657 / 1.657 / 2.133 | 6.63 | 12885 / 12820.5 | 1 |
| B/t1b | all | 12 | 0.787 / 0.365 / 2.074 | 9.44 | 5008 / 535.5 | 7 |
| B/t2a | first | 2 | 0.069 / 0.069 / 0.103 | 0.14 | 30 / 29.5 | 0 |
| B/t2a | tool | 13 | 0.494 / 0.303 / 0.605 | 6.42 | 1935 / 262 | 12 |
| B/t2a | user | 4 | 0.740 / 0.714 / 1.205 | 2.96 | 4061 / 3797.0 | 4 |
| B/t2a | all | 19 | 0.501 / 0.326 / 1.071 | 9.52 | 2182 / 351 | 16 |
| B/t2b | first | 2 | 0.082 / 0.082 / 0.100 | 0.17 | 44 / 44.0 | 0 |
| B/t2b | tool | 10 | 0.366 / 0.367 / 0.421 | 3.66 | 682 / 618.0 | 10 |
| B/t2b | user | 4 | 0.815 / 0.792 / 1.317 | 3.26 | 4837 / 4790.0 | 3 |
| B/t2b | all | 16 | 0.443 / 0.364 / 1.216 | 7.09 | 1641 / 578.0 | 13 |
| B-pair/pair-a (chain) | first | 2 | 2.282 / 2.282 / 3.938 | 4.57 | 20350 / 20349.5 | 0 |
| B-pair/pair-a (chain) | tool | 7 | 0.737 / 0.628 / 0.914 | 5.16 | 3942 / 1981 | 6 |
| B-pair/pair-a (chain) | user | 4 | 1.627 / 1.575 / 2.195 | 6.51 | 12542 / 12137.0 | 2 |
| B-pair/pair-a (chain) | all | 13 | 1.248 / 0.914 / 2.195 | 16.23 | 9113 / 5671 | 8 |
| B-pair/pair-b (chain) | first | 2 | 0.502 / 0.502 / 0.548 | 1.00 | 1036 / 1036.0 | 0 |
| B-pair/pair-b (chain) | tool | 6 | 0.437 / 0.344 / 0.377 | 2.62 | 1410 / 452.5 | 6 |
| B-pair/pair-b (chain) | user | 4 | 1.656 / 1.670 / 2.122 | 6.63 | 12885 / 12820.5 | 1 |
| B-pair/pair-b (chain) | all | 12 | 0.854 / 0.502 / 2.077 | 10.25 | 5173 / 1036.0 | 7 |
| I/idle1 | first | 2 | 2.069 / 2.069 / 2.137 | 4.14 | 9086 / 9086.5 | 0 |
| I/idle1 | tool | 12 | 0.582 / 0.286 / 1.051 | 6.98 | 1984 / 289.0 | 11 |
| I/idle1 | user | 4 | 1.238 / 1.204 / 2.190 | 4.95 | 8917 / 8501.5 | 2 |
| I/idle1 | all | 18 | 0.893 / 0.379 / 2.137 | 16.07 | 4313 / 668.5 | 13 |
| I/idle2 | first | 2 | 2.067 / 2.067 / 2.114 | 4.13 | 8205 / 8205.0 | 0 |
| I/idle2 | tool | 5 | 1.317 / 1.963 / 1.981 | 6.59 | 5329 / 8453 | 2 |
| I/idle2 | user | 4 | 1.946 / 2.052 / 2.133 | 7.79 | 13652 / 14422.5 | 0 |
| I/idle2 | all | 11 | 1.682 / 1.981 / 2.114 | 18.51 | 8878 / 8526 | 2 |
| L/flipg1 | first | 2 | 2.324 / 2.324 / 4.021 | 4.65 | 20350 / 20349.5 | 0 |
| L/flipg1 | tool | 3 | 0.854 / 0.411 / 1.746 | 2.56 | 4867 / 1075 | 0 |
| L/flipg1 | user | 4 | 1.659 / 1.656 / 2.168 | 6.63 | 13394 / 12973.0 | 2 |
| L/flipg1 | all | 9 | 1.538 / 1.161 / 2.168 | 13.85 | 12097 / 8333 | 2 |
| L/g1 | first | 2 | 2.205 / 2.205 / 3.827 | 4.41 | 20350 / 20349.5 | 0 |
| L/g1 | tool | 6 | 1.155 / 1.141 / 1.364 | 6.93 | 8607 / 8538.0 | 0 |
| L/g1 | user | 4 | 1.757 / 1.781 / 2.197 | 7.03 | 14338 / 14332.5 | 0 |
| L/g1 | all | 12 | 1.531 / 1.317 / 2.197 | 18.37 | 12474 / 9955.0 | 0 |
| L/g2 | first | 2 | 0.491 / 0.491 / 0.520 | 0.98 | 1036 / 1036.0 | 0 |
| L/g2 | tool | 3 | 1.038 / 0.886 / 1.366 | 3.11 | 7038 / 5852 | 0 |
| L/g2 | user | 4 | 1.709 / 1.692 / 2.191 | 6.84 | 13429 / 13419.5 | 0 |
| L/g2 | all | 9 | 1.215 / 1.261 / 2.099 | 10.93 | 8545 / 9275 | 0 |
| L/t1a | first | 2 | 0.074 / 0.074 / 0.112 | 0.15 | 30 / 29.5 | 0 |
| L/t1a | tool | 2 | 1.050 / 1.050 / 1.078 | 2.10 | 7703 / 7703.0 | 0 |
| L/t1a | user | 4 | 1.724 / 1.753 / 2.148 | 6.90 | 13768 / 14051.5 | 0 |
| L/t1a | all | 8 | 1.143 / 1.161 / 2.074 | 9.15 | 8817 / 8559.0 | 0 |
| L/t1b | first | 2 | 0.086 / 0.086 / 0.104 | 0.17 | 44 / 44.0 | 0 |
| L/t1b | tool | 8 | 1.293 / 1.292 / 1.348 | 10.34 | 10570 / 10485.5 | 0 |
| L/t1b | user | 4 | 1.462 / 1.258 / 2.122 | 5.85 | 11278 / 9736.5 | 0 |
| L/t1b | all | 14 | 1.169 / 1.258 / 1.433 | 16.36 | 9269 / 10035.5 | 0 |
| L/t2a | first | 2 | 0.088 / 0.088 / 0.139 | 0.18 | 30 / 29.5 | 0 |
| L/t2a | tool | 9 | 1.046 / 1.131 / 1.413 | 9.41 | 7535 / 8872 | 0 |
| L/t2a | user | 4 | 1.366 / 1.339 / 2.165 | 5.46 | 10909 / 10904.0 | 0 |
| L/t2a | all | 15 | 1.003 / 1.131 / 1.498 | 15.05 | 7434 / 8872 | 0 |
| L/t2b | first | 2 | 0.102 / 0.102 / 0.116 | 0.20 | 44 / 44.0 | 0 |
| L/t2b | tool | 14 | 0.867 / 0.559 / 1.427 | 12.14 | 5658 / 2075.5 | 0 |
| L/t2b | user | 4 | 1.183 / 1.335 / 1.511 | 4.73 | 8120 / 9852.5 | 0 |
| L/t2b | all | 20 | 0.854 / 0.561 / 1.427 | 17.08 | 5589 / 2075.5 | 0 |
| L-pair/pair-a (chain) | first | 2 | 2.261 / 2.261 / 3.914 | 4.52 | 20350 / 20349.5 | 0 |
| L-pair/pair-a (chain) | tool | 7 | 1.179 / 1.073 / 1.091 | 8.25 | 8550 / 7645 | 0 |
| L-pair/pair-a (chain) | user | 4 | 1.768 / 1.809 / 2.169 | 7.07 | 13710 / 13935.5 | 0 |
| L-pair/pair-a (chain) | all | 13 | 1.527 / 1.091 / 2.169 | 19.85 | 11953 / 7972 | 0 |
| L-pair/pair-b (chain) | first | 2 | 0.506 / 0.506 / 0.548 | 1.01 | 1036 / 1036.0 | 0 |
| L-pair/pair-b (chain) | tool | 6 | 1.104 / 1.082 / 1.306 | 6.62 | 8568 / 8563.5 | 0 |
| L-pair/pair-b (chain) | user | 4 | 1.677 / 1.694 / 2.078 | 6.71 | 13141 / 13131.0 | 0 |
| L-pair/pair-b (chain) | all | 12 | 1.195 / 1.249 / 2.073 | 14.35 | 8837 / 9008.5 | 0 |
| R/g1 | first | 2 | 0.553 / 0.553 / 0.599 | 1.10 | 1918 / 1917.5 | 0 |
| R/g1 | tool | 6 | 1.127 / 1.117 / 1.252 | 6.76 | 8607 / 8538.0 | 0 |
| R/g1 | user | 4 | 1.748 / 1.765 / 2.219 | 6.99 | 14338 / 14332.5 | 0 |
| R/g1 | all | 12 | 1.238 / 1.216 / 2.127 | 14.86 | 9402 / 9593.5 | 0 |
| R/g2 | first | 2 | 2.216 / 2.216 / 3.882 | 4.43 | 19468 / 19468.0 | 0 |
| R/g2 | tool | 3 | 1.023 / 0.861 / 1.373 | 3.07 | 7038 / 5852 | 0 |
| R/g2 | user | 4 | 1.734 / 1.699 / 2.263 | 6.94 | 13429 / 13419.5 | 0 |
| R/g2 | all | 9 | 1.604 / 1.284 / 2.263 | 14.44 | 12641 / 9319 | 0 |

## Boots

| Boot | Arm | Env | Steps | Xid before → after | Fatal |
|---|---|---|---|---|---:|
| B | B | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` | g1, g2, qmt, t1a, t1b, t2a, t2b | 519 → 519 | 0 |
| B-pair | B | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` | pair-a, pair-b, qmtc | 519 → 519 | 0 |
| B-seed | B | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` |  | 519 → 519 | 0 |
| I | I | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` | idle1, idle2 | 519 → 519 | 0 |
| K-seed | K | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` |  | 519 → 519 | 0 |
| K1 | K | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` |  | 519 → 519 | 0 |
| K2 | K | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` |  | 519 → 519 | 0 |
| K3 | K | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` |  | 519 → 519 | 0 |
| K4 | K | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` |  | 519 → 519 | 0 |
| KL1 | KL | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0` |  | 519 → 519 | 0 |
| KL2 | KL | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0` |  | 519 → 519 | 0 |
| KL3 | KL | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0` |  | 519 → 519 | 0 |
| KL4 | KL | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0` |  | 519 → 519 | 0 |
| L | L | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0` | flipg1, g1, g2, qmt, qmt-smoke, t1a, t1b, t2a, t2b | 519 → 519 | 0 |
| L-pair | L | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0` | pair-a, pair-b, qmtc | 519 → 519 | 0 |
| R | L | `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1 WW_PREFIX_TURN_STEPS=0 WW_CONFIDENCE_POLICY=none WW_CONFIDENCE_POLICY_SOLO=cap:3 WW_ADAPTIVE_LOOKUP=0 WW_OUTPUT_LOOKUP=0 WW_C1_OUTPUT_CONSENSUS=0 WW_EXTEND_REPETITION=0 WW_CONFIDENCE_TRACE=1 WW_IDLE_TOOL_PREFILL_MAX_TOKENS=0 WW_PREFIX_SHARE_WINDOW_MS=500 WW_PREFIX_SHARE_MIN_TOKENS=24576` | g1, g2 | 519 → 519 | 0 |

Floor attribution: `<boot>/<step>.prefill-timing.txt` (analysis/prefill_timing.py --min-rows 128 on the step's engine log).
