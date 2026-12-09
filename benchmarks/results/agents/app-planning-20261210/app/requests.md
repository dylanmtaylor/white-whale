| task | req | thinking tok | code share | thinking tok/s | drafted acc/prop per step | gated steps | finish |
|---|---:|---:|---:|---:|---|---:|---|
| plan-configurator-state | 0 | 8192 | 0.20 | 167.32 | 1.89 / 2.93 | 138 / 2924 | length |
| plan-configurator-state | 1 | 8192 | 0.33 | 200.77 | 2.55 / 3.70 | 32 / 2331 | length |
| plan-configurator-state | 2 | 1646 | 0.00 | 154.02 | 1.67 / 2.65 | 30 / 666 | tool_calls |
| plan-configurator-state | 3 | 14 | 0.00 | 108.15 | 4.16 / 7.42 | 0 / 19 | tool_calls |
| plan-configurator-state | 4 | 27 | 0.00 | 146.98 | 3.92 / 7.62 | 0 / 13 | tool_calls |
| plan-configurator-state | 5 | 46 | 0.00 | 143.54 | 3.15 / 5.95 | 0 / 20 | tool_calls |
| plan-fastapi-review | 0 | 8192 | 0.00 | 165.18 | 1.72 / 2.72 | 79 / 3067 | length |
| plan-fastapi-review | 1 | 8192 | 0.23 | 190.61 | 2.28 / 3.40 | 32 / 2523 | length |
| plan-fastapi-review | 2 | 2652 | 0.00 | 161.18 | 1.72 / 2.81 | 12 / 1021 | tool_calls |
| plan-fastapi-review | 3 | 163 | 0.00 | 155.5 | 2.61 / 4.05 | 1 / 67 | tool_calls |
| plan-fastapi-review | 4 | 73 | 0.00 | 187.65 | 3.50 / 5.28 | 0 / 36 | tool_calls |
| plan-fastapi-review | 5 | 27 | 0.00 | 125.97 | 3.57 / 8.00 | 0 / 14 | tool_calls |
| plan-rust-async | 0 | 8192 | 0.48 | 210.4 | 2.72 / 3.89 | 28 / 2225 | length |
| plan-rust-async | 1 | 8192 | 0.31 | 189.98 | 2.25 / 3.37 | 64 / 2562 | length |
| plan-rust-async | 2 | 262 | 0.00 | 153.15 | 2.70 / 4.23 | 0 / 102 | tool_calls |
| plan-rust-async | 3 | 35 | 0.00 | 190.37 | 4.95 / 6.53 | 0 / 19 | tool_calls |
| plan-rust-async | 4 | 8192 | 0.63 | 245.54 | 3.66 / 5.50 | 10 / 1765 | length |
| plan-dashboard-spec | 0 | 8192 | 0.22 | 155.13 | 1.75 / 2.71 | 218 / 3115 | length |
| plan-dashboard-spec | 1 | 8192 | 0.39 | 198.19 | 2.40 / 3.50 | 46 / 2443 | length |
| plan-dashboard-spec | 2 | 4224 | 0.33 | 188.73 | 2.38 / 3.59 | 52 / 1308 | tool_calls |
| plan-dashboard-spec | 3 | 6548 | 0.58 | 236.57 | 3.35 / 4.60 | 15 / 1518 | length |

| bucket (requests >= 200 thinking tokens) | requests | thinking tokens | thinking tok/s | drafted acc/prop per step | gated share (steps / time) |
|---|---:|---:|---:|---|---|
| prose (<15% code) | 4 | 12752 | 163 | 1.73 / 2.76 | 2.49 / 1.97 % |
| mixed (15-50%) | 8 | 61568 | 186 | 2.24 / 3.34 | 3.14 / 2.40 % |
| code (>=50%) | 2 | 14740 | 242 | 3.52 / 5.09 | 0.76 / 0.54 % |

| task | req | thinking tok | code share | thinking tok/s | drafted acc/prop per step | gated steps | finish |
|---|---:|---:|---:|---:|---|---:|---|
| plan-configurator-state | 0 | 8192 | 0.39 | 162.25 | 1.77 / 3.03 | 95 / 3013 | length |
| plan-configurator-state | 1 | 5029 | 0.09 | 144.21 | 1.44 / 2.79 | 60 / 2165 | tool_calls |
| plan-configurator-state | 2 | 8192 | 0.47 | 183.82 | 2.26 / 3.68 | 43 / 2546 | length |
| plan-configurator-state | 3 | 8192 | 0.32 | 171.92 | 1.99 / 3.40 | 80 / 2790 | length |
| plan-fastapi-review | 0 | 6990 | 0.00 | 131.01 | 1.12 / 2.37 | 82 / 3346 | length |
| plan-fastapi-review | 1 | 6157 | 0.16 | 160.21 | 1.74 / 3.12 | 61 / 2360 | tool_calls |
| plan-fastapi-review | 2 | 153 | 0.00 | 126.71 | 2.00 / 4.15 | 0 / 72 | tool_calls |
| plan-fastapi-review | 3 | 33 | 0.00 | 114.82 | 1.89 / 5.18 | 0 / 28 | tool_calls |
| plan-fastapi-review | 4 | 43 | 0.00 | 129.43 | 2.87 / 4.52 | 0 / 23 | tool_calls |
| plan-fastapi-review | 5 | 205 | 0.00 | 133.66 | 1.96 / 4.04 | 0 / 96 | tool_calls |
| plan-fastapi-review | 6 | 15 | 0.00 | 155.04 | 4.67 / 7.89 | 0 / 9 | tool_calls |
| plan-fastapi-review | 7 | 2880 | 0.01 | 139.76 | 1.28 / 2.57 | 28 / 1303 | tool_calls |
| plan-fastapi-review | 8 | 28 | 0.00 | 135.61 | 4.86 / 8.19 | 0 / 21 | tool_calls |
| plan-rust-async | 0 | 8192 | 0.23 | 156.91 | 1.64 / 2.92 | 120 / 3180 | length |
| plan-rust-async | 1 | 8192 | 0.34 | 174.0 | 1.97 / 3.40 | 61 / 2802 | length |
| plan-rust-async | 2 | 14 | 0.00 | 84.97 | 4.26 / 6.84 | 0 / 19 | tool_calls |
| plan-rust-async | 3 | 15 | 0.00 | 185.92 | 4.53 / 7.80 | 0 / 15 | tool_calls |
| plan-rust-async | 4 | 40 | 0.00 | 115.8 | 2.60 / 5.20 | 0 / 25 | tool_calls |
| plan-rust-async | 5 | 18 | 0.00 | 122.83 | 4.50 / 7.10 | 0 / 10 | tool_calls |
| plan-dashboard-spec | 0 | 1199 | 0.00 | 131.19 | 1.15 / 2.35 | 39 / 579 | tool_calls |
| plan-dashboard-spec | 1 | 20 | 0.00 | 129.6 | 4.14 / 6.95 | 0 / 21 | tool_calls |
| plan-dashboard-spec | 2 | 35 | 0.00 | 160.15 | 3.50 / 6.19 | 0 / 16 | tool_calls |
| plan-dashboard-spec | 3 | 59 | 0.00 | 165.62 | 2.89 / 5.18 | 0 / 28 | tool_calls |
| plan-dashboard-spec | 4 | 8192 | 0.40 | 164.72 | 1.79 / 3.03 | 115 / 3007 | length |
| plan-dashboard-spec | 5 | 150 | 0.00 | 147.63 | 1.54 / 2.95 | 0 / 59 | tool_calls |
| plan-dashboard-spec | 6 | 245 | 0.00 | 142.4 | 1.70 / 3.34 | 3 / 110 | tool_calls |
| plan-dashboard-spec | 7 | 1587 | 0.00 | 134.2 | 1.33 / 2.51 | 37 / 750 | tool_calls |
| plan-dashboard-spec | 8 | 8192 | 0.44 | 176.79 | 2.05 / 3.43 | 45 / 2718 | length |

| bucket (requests >= 200 thinking tokens) | requests | thinking tokens | thinking tok/s | drafted acc/prop per step | gated share (steps / time) |
|---|---:|---:|---:|---|---|
| prose (<15% code) | 7 | 18135 | 136 | 1.26 / 2.55 | 2.98 / 2.40 % |
| mixed (15-50%) | 8 | 63501 | 169 | 1.89 / 3.24 | 2.77 / 2.11 % |
