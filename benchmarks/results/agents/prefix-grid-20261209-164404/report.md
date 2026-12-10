# Prefix-grid bracket (2026-12-09T17:53:24-08:00)

Image `white-whale:31c2377`, chunk 12288, arms . Plan: [prefix-grid-bracket.md](../../../harness/plans/prefix-grid-bracket.md).

**Verdict: promote** (crossing TTFT −0.97 s per request)


## Per request (legacy L1/L2 vs grid G1/G2)

| Request | Prompt | Cross | Pred L → G | Legacy restore | Grid restore (kind) | Rows saved | TTFT L s | TTFT G s | Δ s |
|---|---:|:-:|---:|---:|---:|---:|---:|---:|---:|
| threejs-configurator/0.0 | 37827 |  | 0 → 0 | 0 | 0 (none) | – | 3.72 | 3.71 | -0.01 |
| threejs-configurator/0.1 | 43678 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.01 | 1.01 | 0.00 |
| threejs-configurator/0.2 | 43859 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.95 | 0.95 | 0.00 |
| threejs-configurator/1.0 | 44262 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.02 | 1.03 | 0.02 |
| threejs-configurator/2.0 | 52562 | x | 24576 → 36864 | 24576 | 36864 (grid) | 12288 | 3.02 | 2.04 | -0.98 |
| threejs-configurator/2.1 | 52958 |  | 49152 → 49152 | 49152 | 49152 (last_compute) | 0 | 0.75 | 0.75 | 0.00 |
| threejs-configurator/2.2 | 53054 |  | 49152 → 49152 | 49152 | 49152 (last_compute) | 0 | 0.75 | 0.76 | 0.01 |
| threejs-configurator/2.3 | 53132 |  | 49152 → 49152 | 49152 | 49152 (last_compute) | 0 | 0.73 | 0.74 | 0.00 |
| fastapi-todo/0.0 | 37814 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.45 | 0.45 | -0.00 |
| fastapi-todo/0.1 | 39130 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.59 | 0.58 | -0.01 |
| fastapi-todo/0.2 | 39205 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.57 | 0.55 | -0.02 |
| fastapi-todo/0.3 | 39276 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.60 | 0.59 | -0.01 |
| fastapi-todo/1.0 | 39474 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.62 | 0.62 | -0.00 |
| fastapi-todo/1.1 | 39721 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.65 | 0.64 | -0.00 |
| fastapi-todo/1.2 | 39854 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.66 | 0.65 | -0.01 |
| fastapi-todo/2.0 | 48146 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.34 | 1.36 | 0.02 |
| fastapi-todo/2.1 | 48466 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.38 | 1.37 | -0.01 |
| fastapi-todo/2.2 | 48706 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.35 | 1.32 | -0.03 |
| fastapi-todo/2.3 | 49654 | x | 24576 → 36864 | 24576 | 36864 (grid) | 12288 | 2.70 | 1.74 | -0.96 |
| fastapi-todo/3.0 | 50318 |  | 49152 → 49152 | 49152 | 49152 (last_compute) | 0 | 0.44 | 0.42 | -0.02 |
| rust-cli/0.0 | 37840 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.41 | 0.40 | -0.01 |
| rust-cli/1.0 | 46072 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.28 | 1.27 | -0.01 |
| rust-cli/1.1 | 46317 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.21 | 1.21 | 0.01 |
| rust-cli/1.2 | 46397 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.19 | 1.15 | -0.03 |
| rust-cli/1.3 | 46479 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.11 | 1.17 | 0.05 |
| rust-cli/2.0 | 46636 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.25 | 1.23 | -0.01 |
| rust-cli/2.1 | 46849 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.18 | 1.18 | 0.00 |
| nextjs-dashboard/0.0 | 37831 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.43 | 0.43 | -0.00 |
| nextjs-dashboard/0.1 | 40734 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.74 | 0.75 | 0.01 |
| nextjs-dashboard/0.2 | 40849 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.71 | 0.69 | -0.03 |
| nextjs-dashboard/0.3 | 40932 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.75 | 0.74 | -0.00 |
| nextjs-dashboard/1.0 | 41093 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.72 | 0.73 | 0.01 |
| nextjs-dashboard/1.1 | 41172 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.74 | 0.76 | 0.02 |
| nextjs-dashboard/1.2 | 41322 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.93 | 0.91 | -0.02 |
| nextjs-dashboard/1.3 | 41391 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.78 | 0.79 | 0.01 |
| nextjs-dashboard/2.0 | 41702 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.84 | 0.82 | -0.01 |
| nextjs-dashboard/2.1 | 42037 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.87 | 0.86 | -0.01 |
| nextjs-dashboard/2.2 | 42267 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.83 | 0.82 | -0.01 |
| pandas-pipeline/0.0 | 37831 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.41 | 0.42 | 0.01 |
| pandas-pipeline/0.1 | 39662 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.67 | 0.67 | 0.00 |
| pandas-pipeline/0.2 | 39772 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.65 | 0.65 | -0.01 |
| pandas-pipeline/0.3 | 39845 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.68 | 0.66 | -0.02 |
| pandas-pipeline/1.0 | 40074 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.66 | 0.66 | 0.00 |
| pandas-pipeline/1.1 | 40268 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.67 | 0.67 | 0.00 |
| pandas-pipeline/1.2 | 40455 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.66 | 0.66 | 0.00 |
| pandas-pipeline/1.3 | 40612 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 0.74 | 0.74 | -0.00 |
| pandas-pipeline/2.0 | 48867 |  | 36864 → 36864 | 36864 | 36864 (last_compute) | 0 | 1.46 | 1.46 | 0.00 |

## Totals per arm

| Arm | Requests | Σ TTFT s | Crossing | Mean TTFT crossing s | Mean TTFT other s | Grid restores | Rows saved | Prompt rows computed | /metrics prefix_grid Δ (grid/rows_saved/idle) | Regime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| G1 | 47 | 43.83 | 2 | 1.88 | 0.89 | 2 | 24576 | 291506 | 2/24576/0 | repeat |
| G2 | 47 | 43.76 | 2 | 1.90 | 0.89 | 2 | 24576 | 291506 | 2/24576/0 | repeat |
| I1 | 47 | 44.60 | 2 | 2.09 | 0.90 | 2 | 24576 | 291506 | 2/24576/6 | repeat |
| L1 | 47 | 45.90 | 2 | 2.86 | 0.89 | 0 | 0 | 316082 | 0/0/0 | first-pass |
| L2 | 47 | 45.79 | 2 | 2.86 | 0.89 | 0 | 0 | 316082 | 0/0/0 | first-pass |

## Identity

- main: reference L1, arms L1, G1, G2, L2, I1: 0 differing, 0 missing of 47 requests

| Cold boot | Request | Prompt | Restored (must be 0) | Pred L → G | Cold sha256 | Arms | Status |
|---|---|---:|---:|---:|---|---|---|
| K1G (grid) | threejs-configurator/2.0 | 52562 | 0 | 24576 → 36864 | 931d1352fbf2 | L1 =, G1 =, G2 =, L2 = | same |
| K1L (legacy) | threejs-configurator/2.0 | 52562 | 0 | 24576 → 36864 | 931d1352fbf2 | L1 =, G1 =, G2 =, L2 = | same |
| K2G (grid) | fastapi-todo/2.3 | 49654 | 0 | 24576 → 36864 | a985413c3197 | L1 =, G1 =, G2 =, L2 = | same |
| K2L (legacy) | fastapi-todo/2.3 | 49654 | 0 | 24576 → 36864 | a985413c3197 | L1 =, G1 =, G2 =, L2 = | same |

## Guards (warm_bracket.sh, PRIME=cold, PHASES=c1,25k)

| Run | Prime hashes | c1/25k hashes | C1 tok/s | C1 step ms | 25k tok/s | Xid Δ |
|---|---|---|---:|---:|---:|---:|
| guard-G | ok | ok | 331.4 | 18.67 | 749.5 | 0 |

## Boots

| Boot | Env | Boot s | App s | Xid before → after | Fatal lines | rc |
|---|---|---:|---:|---|---:|---|
| G1 | `WW_PREFIX_GRID=1` | 79 | 440 | 519 → 519 | 0 | 0 |
| G2 | `WW_PREFIX_GRID=1` | 79 | 436 | 519 → 519 | 0 | 0 |
| I1 | `WW_PREFIX_GRID=1 WW_IDLE_TOOL_PREFILL_MAX_TOKENS=131072` | 79 | 437 | 519 → 519 | 0 | 0 |
| L1 | `WW_PREFIX_GRID=0` | 80 | 442 | 519 → 519 | 0 | 0 |
| L2 | `WW_PREFIX_GRID=0` | 79 | 438 | 519 → 519 | 0 | 0 |
| K1G | `WW_PREFIX_GRID=1` | 79 | – | 519 → 519 | 0 | 0 |
| K1L | `WW_PREFIX_GRID=0` | 79 | – | 519 → 519 | 0 | 0 |
| K2G | `WW_PREFIX_GRID=1` | 80 | – | 519 → 519 | 0 | 0 |
| K2L | `WW_PREFIX_GRID=0` | 79 | – | 519 → 519 | 0 | 0 |

Session: start 2026-12-09T17:53:24-08:00, end 2026-12-09T17:59:48-08:00, xid 519 → 519.
