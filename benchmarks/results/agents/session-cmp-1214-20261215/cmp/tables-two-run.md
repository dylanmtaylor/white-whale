| Fixture | White Whale N1 / N2 | WW mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Cold TTFT 60k (s, mean of seed sets a and b) | 4.57 / 4.58 | **4.57** | 3.88 / 3.87 | **3.88** | +18.0 % |
| Cold TTFT 196k (s) | 14.77 / 14.64 | **14.71** | 13.00 / 12.77 | **12.89** | +14.1 % |
| Cold TTFT 505k (s) | 39.83 / 39.35 | **39.59** | 36.47 / 35.65 | **36.06** | +9.8 % |
| Warm exact-repeat TTFT 60k (s) | 0.064 / 0.101 | **0.082** | 0.163 / 0.163 | **0.163** | -49.6 % |
| Warm exact-repeat TTFT 196k (s) | 0.084 / 0.083 | **0.084** | 0.248 / 0.247 | **0.247** | -66.2 % |
| Warm exact-repeat TTFT 505k (s) | 0.109 / 0.111 | **0.110** | 0.408 / 0.416 | **0.412** | -73.3 % |
| Six-client 404k cold prime: last first token (s) | 180.2 / 180.2 | **180.2** | 188.4 / 184.1 | **186.3** | -3.2 % |
| Six-client 404k cold prime: mean TTFT (s) | 180.1 / 180.1 | **180.1** | 113.2 / 111.8 | **112.5** | +60.1 % |
| Six-client 404k cold prime: first client's TTFT (s) | 180.1 / 180.0 | **180.0** | 37.5 / 37.9 | **37.7** | +378.0 % |
| Prime aggregate prefill rate (tok/s) | 13,449 / 13,452 | **13,451** | 12,865 / 13,164 | **13,015** | +3.3 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 180.4 / 181.1 | **180.7** | 177.7 / 176.7 | **177.2** | +2.0 % |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 317.3 / 317.4 | **317.4** | 279.1 / 285.1 | **282.1** | +12.5 % |
| C1 404k step (ms) | 17.26 / 17.26 | **17.26** | 18.10 / 17.82 | **17.96** | -3.9 % |
| C1 404k tokens per step | 5.49 / 5.49 | **5.49** | 5.06 / 5.09 | **5.08** | +8.2 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 593.8 / 592.5 | **593.2** | 432.7 / 440.9 | **436.8** | +35.8 % |
| C6 404k step from client spans (ms) | 43.3 / 43.4 | **43.3** | 66.7 / 66.0 | **66.3** | -34.6 % |
| C6 404k tokens per step per sequence | 4.29 / 4.29 | **4.29** | 4.82 / 4.86 | **4.84** | -11.4 % |
| C6 404k first token after the prime, slowest client (s) | 0.69 / 0.69 | **0.69** | 1.84 / 1.54 | **1.69** | -59.3 % |
| C1 404k first token (s) | 0.13 / 0.13 | **0.13** | 0.40 / 0.40 | **0.40** | -66.9 % |
| 25.6k edits C1, measured wave (tok/s) | 453.4 / 451.4 | **452.4** | 302.6 / 270.7 | **286.7** | +57.8 % |
| 25.6k edits C6, measured wave (tok/s) | 889.3 / 859.8 | **874.6** | 585.6 / 574.8 | **580.2** | +50.7 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.67 / 2.70 | **2.68** | 2.29 / 2.28 | **2.28** | +17.4 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.28 / 0.23 | **0.26** | 0.59 / 0.56 | **0.58** | -55.9 % |
| Short coding decode C1, median of 6 waves (tok/s) | 462.0 / 459.1 | **460.5** | 288.4 / 282.7 | **285.5** | +61.3 % |
| Short coding decode C4 (tok/s) | 832.1 / 823.2 | **827.7** | 566.0 / 570.1 | **568.1** | +45.7 % |
| Short coding decode C6 (tok/s) | 875.3 / 867.6 | **871.5** | 651.8 / 648.3 | **650.1** | +34.1 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 181.4 / 181.8 | **181.6** | 169.5 / 164.7 | **167.1** | +8.7 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 311.0 / 314.6 | **312.8** | 149.8 / 149.2 | **149.5** | +109.2 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.82 / 0.83 | **0.82** | 1.47 / 1.37 | **1.42** | -42.2 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 339.9 / 338.5 | **339.2** | 219.9 / 217.0 | **218.4** | +55.3 % |
| 400k needles: hits of 5 | 5 / 5 | **5** | 5 / 5 | **5** | +0.0 % |
| 400k needles: mean s per request | 30.7 / 30.6 | **30.6** | 28.7 / 28.1 | **28.4** | +8.0 % |
| Planning C1, T = 0 (tok/s) | 197.8 / 197.4 | **197.6** | 216.9 / 197.2 | **207.1** | -4.6 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 188.8 / 186.5 | **187.6** | 193.1 / 187.8 | **190.5** | -1.5 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 183.3 / 182.1 | **182.7** | 210.9 / 196.6 | **203.8** | -10.3 % |
| Planning C3, T = 1, aggregate (tok/s) | 254.7 / 254.4 | **254.6** | 321.4 / 316.7 | **319.0** | -20.2 % |
| Default (code) set C1, T = 0 (tok/s) | 657.0 / 657.0 | **657.0** | 323.7 / 307.7 | **315.7** | +108.1 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 238.6 / 237.3 | **237.9** | 224.4 / 245.7 | **235.0** | +1.2 % |
| Agent turns: tool turns, median TTFT (s) | 0.195 / 0.186 | **0.191** | 0.174 / 0.173 | **0.174** | +10.0 % |
| Agent turns: user turns, median TTFT (s) | 0.225 / 0.224 | **0.224** | 0.232 / 0.240 | **0.236** | -4.8 % |
| Agent turns: all requests, median TTFT (s) | 0.178 / 0.167 | **0.173** | 0.199 / 0.209 | **0.204** | -15.3 % |
| Boot to serving (s) | 79 / 89 | **84** | 323 / 319 | **321** | -73.8 % |
