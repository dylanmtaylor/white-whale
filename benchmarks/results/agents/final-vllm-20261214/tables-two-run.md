| Fixture | White Whale N1 / N2 | WW mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Cold TTFT 60k (s, mean of seed sets a and b) | 4.78 / 4.72 | **4.75** | 9.56 / 10.66 | **10.11** | -53.0 % |
| Cold TTFT 196k (s) | 15.04 / 14.86 | **14.95** | 30.80 / 34.91 | **32.86** | -54.5 % |
| Cold TTFT 505k (s) | 39.30 / 39.63 | **39.47** | 80.54 / 91.71 | **86.13** | -54.2 % |
| Warm exact-repeat TTFT 60k (s) | 0.090 / 0.063 | **0.077** | 0.190 / 0.195 | **0.192** | -60.1 % |
| Warm exact-repeat TTFT 196k (s) | 0.097 / 0.085 | **0.091** | 0.283 / 0.279 | **0.281** | -67.6 % |
| Warm exact-repeat TTFT 505k (s) | 0.127 / 0.111 | **0.119** | 0.444 / 0.414 | **0.429** | -72.2 % |
| Six-client 404k cold prime: last first token (s) | 182.3 / 185.5 | **183.9** | 391.3 / 435.0 | **413.1** | -55.5 % |
| Six-client 404k cold prime: mean TTFT (s) | 182.2 / 185.4 | **183.8** | 227.6 / 254.5 | **241.0** | -23.7 % |
| Six-client 404k cold prime: first client's TTFT (s) | 182.2 / 185.4 | **183.8** | 65.4 / 73.8 | **69.6** | +164.1 % |
| Prime aggregate prefill rate (tok/s) | 13,294 / 13,066 | **13,180** | 6,195 / 5,572 | **5,884** | +124.0 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 182.8 / 182.0 | **182.4** | 398.0 / 442.1 | **420.0** | -56.6 % |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 332.9 / 332.0 | **332.4** | 278.2 / 286.3 | **282.3** | +17.8 % |
| C1 404k step (ms) | 18.29 / 18.34 | **18.31** | 18.19 / 17.58 | **17.89** | +2.4 % |
| C1 404k tokens per step | 6.10 / 6.10 | **6.10** | 5.08 / 5.05 | **5.07** | +20.4 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 591.1 / 591.4 | **591.2** | 397.2 / 395.5 | **396.4** | +49.2 % |
| C6 404k step from client spans (ms) | 49.3 / 49.3 | **49.3** | 71.6 / 72.7 | **72.2** | -31.7 % |
| C6 404k tokens per step per sequence | 4.86 / 4.86 | **4.86** | 4.74 / 4.79 | **4.76** | +2.1 % |
| C6 404k first token after the prime, slowest client (s) | 0.72 / 0.73 | **0.72** | 2.13 / 2.03 | **2.08** | -65.2 % |
| C1 404k first token (s) | 0.14 / 0.14 | **0.14** | 0.42 / 0.44 | **0.43** | -68.5 % |
| 25.6k edits C1, measured wave (tok/s) | 482.6 / 482.1 | **482.4** | 251.9 / 251.1 | **251.5** | +91.8 % |
| 25.6k edits C6, measured wave (tok/s) | 734.0 / 737.2 | **735.6** | 463.5 / 444.8 | **454.2** | +62.0 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.67 / 2.62 | **2.64** | 3.02 / 3.12 | **3.07** | -13.8 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.31 / 0.30 | **0.30** | 0.64 / 0.64 | **0.64** | -52.8 % |
| Short coding decode C1, median of 6 waves (tok/s) | 437.8 / 445.4 | **441.6** | 247.5 / 250.9 | **249.2** | +77.2 % |
| Short coding decode C4 (tok/s) | 768.0 / 774.1 | **771.1** | 451.8 / 455.8 | **453.8** | +69.9 % |
| Short coding decode C6 (tok/s) | 775.1 / 793.3 | **784.2** | 499.5 / 483.3 | **491.4** | +59.6 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 181.3 / 181.4 | **181.3** | 380.6 / 448.2 | **414.4** | -56.2 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 299.1 / 288.5 | **293.8** | 134.8 / 129.2 | **132.0** | +122.6 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.85 / 0.86 | **0.85** | 1.54 / 1.55 | **1.55** | -44.9 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 330.2 / 330.3 | **330.2** | 187.7 / 195.4 | **191.6** | +72.4 % |
| 400k needles: hits of 5 | 5 / 5 | **5** | 5 / 5 | **5** | +0.0 % |
| 400k needles: mean s per request | 31.2 / 31.2 | **31.2** | 65.3 / 51.7 | **58.5** | -46.6 % |
| Planning C1, T = 0 (tok/s) | 192.5 / 192.3 | **192.4** | 195.2 / 206.8 | **201.0** | -4.3 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 179.6 / 179.5 | **179.5** | 191.4 / 188.8 | **190.1** | -5.5 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 175.2 / 175.4 | **175.3** | 187.5 / 196.2 | **191.8** | -8.6 % |
| Planning C3, T = 1, aggregate (tok/s) | 268.3 / 267.5 | **267.9** | 310.2 / 314.4 | **312.3** | -14.2 % |
| Default (code) set C1, T = 0 (tok/s) | 231.8 / 232.5 | **232.2** | 228.3 / 237.2 | **232.7** | -0.2 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 246.8 / 247.7 | **247.2** | 218.0 / 212.1 | **215.1** | +14.9 % |
| Agent turns: tool turns, median TTFT (s) | 0.230 / 0.245 | **0.238** | 0.187 / 0.191 | **0.189** | +25.7 % |
| Agent turns: user turns, median TTFT (s) | 0.214 / 0.216 | **0.215** | 0.257 / 0.249 | **0.253** | -14.9 % |
| Agent turns: all requests, median TTFT (s) | 0.198 / 0.203 | **0.200** | 0.199 / 0.213 | **0.206** | -2.7 % |
| Boot to serving (s) | 79 / 94 | **86** | 308 / 315 | **312** | -72.2 % |
