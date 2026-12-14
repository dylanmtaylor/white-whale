| Fixture | N1 | N2 | N3 |
|---|---:|---:|---:|
| Cold TTFT 60k (s, mean of seed sets a and b) | 4.78 | 4.72 | 4.74 |
| Cold TTFT 196k (s) | 15.04 | 14.86 | 14.91 |
| Cold TTFT 505k (s) | 39.30 | 39.63 | 40.33 |
| Warm exact-repeat TTFT 60k (s) | 0.090 | 0.063 | 0.065 |
| Warm exact-repeat TTFT 196k (s) | 0.097 | 0.085 | 0.087 |
| Warm exact-repeat TTFT 505k (s) | 0.127 | 0.111 | 0.111 |
| Six-client 404k cold prime: last first token (s) | 182.3 | 185.5 | 182.1 |
| Six-client 404k cold prime: mean TTFT (s) | 182.2 | 185.4 | 182.0 |
| Six-client 404k cold prime: first client's TTFT (s) | 182.2 | 185.4 | 181.9 |
| Prime aggregate prefill rate (tok/s) | 13,294 | 13,066 | 13,312 |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 182.8 | 182.0 | 191.1 |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 332.9 | 332.0 | 332.6 |
| C1 404k step (ms) | 18.29 | 18.34 | 18.30 |
| C1 404k tokens per step | 6.10 | 6.10 | 6.10 |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 591.1 | 591.4 | 590.5 |
| C6 404k step from client spans (ms) | 49.3 | 49.3 | 49.3 |
| C6 404k tokens per step per sequence | 4.86 | 4.86 | 4.86 |
| C6 404k first token after the prime, slowest client (s) | 0.72 | 0.73 | 0.71 |
| C1 404k first token (s) | 0.14 | 0.14 | 0.14 |
| 25.6k edits C1, measured wave (tok/s) | 482.6 | 482.1 | 474.3 |
| 25.6k edits C6, measured wave (tok/s) | 734.0 | 737.2 | 747.9 |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.67 | 2.62 | 2.72 |
| 25.6k edits C6, measured wave, median first token (s) | 0.31 | 0.30 | 0.30 |
| Short coding decode C1, median of 6 waves (tok/s) | 437.8 | 445.4 | 438.1 |
| Short coding decode C4 (tok/s) | 768.0 | 774.1 | 765.6 |
| Short coding decode C6 (tok/s) | 775.1 | 793.3 | 779.6 |
| 400k essays pass 1: cold prime of six ~401k (s) | 181.3 | 181.4 | 181.7 |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 299.1 | 288.5 | 287.9 |
| 400k essays pass 2: restore six cached ~401k (s) | 0.85 | 0.86 | 0.86 |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 330.2 | 330.3 | 330.6 |
| 400k needles: hits of 5 | 5 | 5 | 5 |
| 400k needles: mean s per request | 31.2 | 31.2 | 31.3 |
| Planning C1, T = 0 (tok/s) | 192.5 | 192.3 | 190.9 |
| Planning C1, T = 1, seed base 1000 (tok/s) | 179.6 | 179.5 | 179.9 |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 175.2 | 175.4 | 176.4 |
| Planning C3, T = 1, aggregate (tok/s) | 268.3 | 267.5 | 264.1 |
| Default (code) set C1, T = 0 (tok/s) | 231.8 | 232.5 | 233.4 |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 246.8 | 247.7 | 248.0 |
| Agent turns: tool turns, median TTFT (s) | 0.230 | 0.245 | 0.226 |
| Agent turns: user turns, median TTFT (s) | 0.214 | 0.216 | 0.210 |
| Agent turns: all requests, median TTFT (s) | 0.198 | 0.203 | 0.196 |
| Boot to serving (s) | 79 | 94 | 89 |
