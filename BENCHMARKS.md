# White Whale vs vLLM — DeepSeek V4.1 Flash on two RTX PRO 6000

The current comparison of White Whale against vLLM as served by the author's stack for the same checkpoint
([deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000) at commit
[`03ce658b`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/03ce658b2ff77575f25a36c8bc518739d034141c):
Diffbot's vLLM recipe plus its own tuning, not stock vLLM), on the same two GPUs, with the same client scripts, prompts
and seeds, on the **1214 pack**.

| | |
|---|---|
| Measured | 2026-12-15 20:46 – 2026-12-16 01:16 PST (session cmp-1214) |
| White Whale image | `white-whale:6e82f9a` (`origin/main` `6e82f9a4` = `v0.2.1` plus unreleased, unused code), with production's own flags |
| vLLM stack | the repository above, `compose/docker-compose.yml` unchanged, image `dsv41-flash-1214-exl3-3bpw-sm120-lmcache`; a fresh LMCache disk directory per run |
| Host | CPU socket power cap 225 W (user-reported; session V on the 1017 pack ran at 180 W) |
| Runs | **two fresh boots per engine** (the user's standing rule), interleaved N1, V1, N2, V2 |
| Statistic | run 1 / run 2 and their mean; Δ % = (White Whale − vLLM) ÷ vLLM on the means (time rows: negative = White Whale faster; rate rows: positive = White Whale faster) |
| [Drafters](docs/glossary.md#drafter) | on for both engines, as served (White Whale: the released [DSpark](docs/glossary.md#dspark) head, solo width 6; vLLM: DSpark k = 5) |
| Records | [session record](benchmarks/reports/final-native-vs-vllm-20261215.md) · [raw data](benchmarks/results/agents/session-cmp-1214-20261215/cmp/) · [older numbers](docs/notes/benchmark-history.md) (session V on the 1017 pack and earlier) |
| Decode matrix | C1–C6 at five context sizes, measured 2026-12-16 in session decode-matrix on `white-whale:413f851`: [Decode by concurrency and context](#decode-by-concurrency-and-context) |

**Summary.** White Whale is faster on every decode row, on warm repeats and cached-context restores, and on the last
first token of a six-client prime. vLLM is faster on cold prefill (single prompts, the second cold six-prompt wave,
the essays' cold prime), on planning decode at ~40–55k context, on tool-turn [TTFT](docs/glossary.md#ttft) and on the
first client of a six-prompt burst.

- Decode: [C1](docs/glossary.md#c1-c6) 404k +12.5 %, C6 404k +35.8 %; 25.6k edits +58 % / +51 %; short coding decode
  +34 % to +61 %; 400k essays +55 % (second pass) and +109 % (first pass).
- Exact repeats 50–73 % faster; restoring six cached ~401k contexts 0.82 against 1.42 s.
- Six-client 404k [prime](docs/glossary.md#prime): last first token 180.2 against 186.3 s (−3.2 %).
- Quality equal within two items of 364 (GSM8K-200 99.0 against 98.5 %, HumanEval-164 98.2 against 97.6 %).

vLLM wins on these ([details](#where-vllm-still-wins)):

- cold single prompts 60k / 196k / 505k: 3.88 / 12.89 / 36.06 against 4.57 / 14.71 / 39.59 s;
- planning decode: T = 0 −4.6 %, T = 1 −1.5 % / −10.3 %, C3 aggregate −20.2 %;
- tool-turn TTFT: 0.174 against 0.191 s;
- the first client of the six-prompt burst: 37.7 against 180.0 s (mean 112.5 against 180.1 s): prompt order, not
  prefill speed ([below](#six-client-prime-first-client-against-last-first-token)).

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's outputs were identical across runs on
every hashed fixture and equal to the frozen references. Neither engine faulted: [Xid](docs/glossary.md#xid) 0 before and after.

## Decode by concurrency and context

Aggregate and per-client decode throughput at C1–C6 and five context sizes, measured 2026-12-16 in session
decode-matrix, a day after the comparison below ([session record](benchmarks/reports/decode-matrix-20261216.md),
[raw data](benchmarks/results/agents/session-decode-matrix-20261216/)).

| | |
|---|---|
| Measured | 2026-12-16 12:11 – 14:12 PST, runs N1, V1 (replaced by V1b), N2, V2, V1b; two fresh boots per engine |
| White Whale | `white-whale:latest` = `413f851` (`v1.0.0` code plus boot progress logging), production's own flags |
| vLLM stack | the repository above at `03ce658b`, compose file unchanged, a fresh LMCache directory per run |
| Host | CPU socket cap 225 W; both RTX PRO 6000 at stock: no clock offset, no V-F curve (LACT), 600 W power limit; recorded at the start, before every run and at the end, unchanged |
| Fixture | the 25.6k code-edit task (`tools/edit_scaling.py`) with the module sized per context, every client its own module (no shared prefix), greedy, the server's default thinking, 1,500 output tokens per request (every request stops on length) |
| Contexts | prompt tokens per client, as both engines reported them: 4,095 / 25,629 / 32,807 / 131,129 / 399,929 |
| Window | prompts prefilled first (one untimed wave per context), then per client count one warm-up and two measured waves; the window runs from the first client's first token to the last client's last byte |
| Aggregate tok/s | (generated tokens − one first token per client) ÷ window; per-client tok/s = (1,500 − 1) ÷ that client's first token → last byte |
| Statistic | mean of the two measured waves per run; run 1 / run 2 and their mean; Δ % = (White Whale − vLLM) ÷ vLLM on the means |

**Summary.** White Whale is faster in all 30 cells: aggregate +25 to +118 %, C1 +51 to +118 %, C6 +25 to +35 %.

- vLLM is slower at C5 than at C4 in every context and run ([below](#vllm-at-c5)).
- White Whale's aggregate stops growing after C5 (C6 within −4 to +1 % of C5 from ~25k up).
- White Whale's outputs were identical across its two runs (315 of 315 rows); run-to-run spread ≤ 2.3 % for White
  Whale, ≤ 11.2 % (mean 3.9 %) for vLLM.
- No fault: Xid 0 before and after every boot.

### Aggregate decode tok/s, White Whale / vLLM

| Context (prompt tokens per client) | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| ~4k (4,095) | 419 / 278 | 596 / 419 | 722 / 531 | 786 / 606 | 847 / 426 | 896 / 702 |
| ~25k (25,629) | 450 / 276 | 618 / 422 | 729 / 506 | 815 / 578 | 874 / 405 | 863 / 642 |
| ~32k (32,807) | 602 / 276 | 634 / 412 | 682 / 478 | 752 / 557 | 806 / 392 | 811 / 648 |
| ~128k (131,129) | 457 / 261 | 524 / 380 | 633 / 466 | 706 / 519 | 761 / 370 | 730 / 572 |
| ~400k (399,929) | 424 / 265 | 496 / 341 | 594 / 437 | 663 / 460 | 689 / 331 | 682 / 507 |

### Aggregate decode tok/s per run

| Context | C | White Whale N1 / N2 | White Whale mean | vLLM V1b / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|---:|
| ~4k | 1 | 418.9 / 419.4 | **419.2** | 284.8 / 270.6 | **277.7** | +51.0 % |
| ~4k | 2 | 596.2 / 596.3 | **596.2** | 433.1 / 404.1 | **418.6** | +42.4 % |
| ~4k | 3 | 723.6 / 721.3 | **722.4** | 552.4 / 510.2 | **531.3** | +36.0 % |
| ~4k | 4 | 786.8 / 785.7 | **786.2** | 625.9 / 586.1 | **606.0** | +29.7 % |
| ~4k | 5 | 844.9 / 848.1 | **846.5** | 423.0 / 428.6 | **425.8** | +98.8 % |
| ~4k | 6 | 899.7 / 891.4 | **895.6** | 708.8 / 696.1 | **702.4** | +27.5 % |
| ~25k | 1 | 449.6 / 449.6 | **449.6** | 281.6 / 270.3 | **276.0** | +62.9 % |
| ~25k | 2 | 620.0 / 615.7 | **617.9** | 427.1 / 416.1 | **421.6** | +46.6 % |
| ~25k | 3 | 728.0 / 729.3 | **728.6** | 490.8 / 521.7 | **506.2** | +43.9 % |
| ~25k | 4 | 814.2 / 815.8 | **815.0** | 576.9 / 579.1 | **578.0** | +41.0 % |
| ~25k | 5 | 868.7 / 878.9 | **873.8** | 407.0 / 403.7 | **405.3** | +115.6 % |
| ~25k | 6 | 858.8 / 867.6 | **863.2** | 639.5 / 643.8 | **641.6** | +34.5 % |
| ~32k | 1 | 601.3 / 602.8 | **602.1** | 272.5 / 279.4 | **276.0** | +118.1 % |
| ~32k | 2 | 633.6 / 634.5 | **634.1** | 419.2 / 404.8 | **412.0** | +53.9 % |
| ~32k | 3 | 682.4 / 682.4 | **682.4** | 497.1 / 458.4 | **477.8** | +42.8 % |
| ~32k | 4 | 752.0 / 751.2 | **751.6** | 568.5 / 544.6 | **556.6** | +35.0 % |
| ~32k | 5 | 806.0 / 806.3 | **806.2** | 393.7 / 389.4 | **391.5** | +105.9 % |
| ~32k | 6 | 809.6 / 812.1 | **810.9** | 650.1 / 645.0 | **647.6** | +25.2 % |
| ~128k | 1 | 456.7 / 456.4 | **456.5** | 270.0 / 251.9 | **260.9** | +75.0 % |
| ~128k | 2 | 523.2 / 524.0 | **523.6** | 380.8 / 379.0 | **379.9** | +37.8 % |
| ~128k | 3 | 633.0 / 632.0 | **632.5** | 440.1 / 492.3 | **466.2** | +35.7 % |
| ~128k | 4 | 705.7 / 705.4 | **705.6** | 525.4 / 512.2 | **518.8** | +36.0 % |
| ~128k | 5 | 762.0 / 760.6 | **761.3** | 368.8 / 372.1 | **370.5** | +105.5 % |
| ~128k | 6 | 729.7 / 729.6 | **729.7** | 587.2 / 557.1 | **572.2** | +27.5 % |
| ~400k | 1 | 424.1 / 423.2 | **423.7** | 277.6 / 252.9 | **265.3** | +59.7 % |
| ~400k | 2 | 496.1 / 495.3 | **495.7** | 350.9 / 330.8 | **340.9** | +45.4 % |
| ~400k | 3 | 594.1 / 593.8 | **594.0** | 438.8 / 435.5 | **437.1** | +35.9 % |
| ~400k | 4 | 663.2 / 663.2 | **663.2** | 472.9 / 447.5 | **460.2** | +44.1 % |
| ~400k | 5 | 689.3 / 688.1 | **688.7** | 330.6 / 332.2 | **331.4** | +107.8 % |
| ~400k | 6 | 689.2 / 673.9 | **681.6** | 495.5 / 518.1 | **506.8** | +34.5 % |

### Per-client decode tok/s

Mean over the clients of a cell and its two measured waves. The slowest client of each wave is in the
[session record](benchmarks/reports/decode-matrix-20261216.md#slowest-client-per-wave).

| Context | C | White Whale N1 / N2 | White Whale mean | vLLM V1b / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|---:|
| ~4k | 1 | 418.9 / 419.4 | **419.2** | 284.8 / 270.6 | **277.7** | +51.0 % |
| ~4k | 2 | 342.7 / 342.6 | **342.6** | 222.0 / 210.1 | **216.1** | +58.6 % |
| ~4k | 3 | 328.8 / 329.2 | **329.0** | 186.9 / 178.3 | **182.6** | +80.2 % |
| ~4k | 4 | 275.8 / 277.8 | **276.8** | 159.9 / 153.2 | **156.6** | +76.8 % |
| ~4k | 5 | 238.7 / 238.9 | **238.8** | 86.1 / 87.4 | **86.7** | +175.3 % |
| ~4k | 6 | 209.5 / 209.3 | **209.4** | 121.0 / 119.9 | **120.5** | +73.8 % |
| ~25k | 1 | 449.6 / 449.6 | **449.6** | 281.6 / 270.3 | **276.0** | +62.9 % |
| ~25k | 2 | 369.9 / 369.2 | **369.6** | 216.6 / 217.0 | **216.8** | +70.4 % |
| ~25k | 3 | 296.7 / 296.1 | **296.4** | 178.1 / 178.2 | **178.2** | +66.3 % |
| ~25k | 4 | 250.4 / 251.1 | **250.8** | 150.1 / 150.7 | **150.4** | +66.7 % |
| ~25k | 5 | 217.4 / 218.6 | **218.0** | 85.9 / 83.5 | **84.7** | +157.4 % |
| ~25k | 6 | 183.9 / 184.3 | **184.1** | 113.3 / 113.5 | **113.4** | +62.4 % |
| ~32k | 1 | 601.3 / 602.8 | **602.1** | 272.5 / 279.4 | **276.0** | +118.1 % |
| ~32k | 2 | 399.6 / 400.3 | **400.0** | 218.5 / 209.3 | **213.9** | +87.0 % |
| ~32k | 3 | 314.4 / 312.0 | **313.2** | 175.3 / 164.4 | **169.8** | +84.4 % |
| ~32k | 4 | 259.9 / 259.8 | **259.8** | 147.7 / 145.8 | **146.8** | +77.0 % |
| ~32k | 5 | 224.3 / 223.9 | **224.1** | 81.9 / 80.5 | **81.2** | +176.0 % |
| ~32k | 6 | 189.6 / 189.6 | **189.6** | 114.0 / 112.6 | **113.3** | +67.4 % |
| ~128k | 1 | 456.7 / 456.4 | **456.5** | 270.0 / 251.9 | **260.9** | +75.0 % |
| ~128k | 2 | 324.8 / 325.6 | **325.2** | 197.8 / 197.6 | **197.7** | +64.5 % |
| ~128k | 3 | 263.9 / 263.8 | **263.9** | 166.0 / 170.8 | **168.4** | +56.7 % |
| ~128k | 4 | 219.7 / 219.7 | **219.7** | 138.1 / 141.5 | **139.8** | +57.1 % |
| ~128k | 5 | 191.1 / 190.6 | **190.8** | 78.3 / 78.7 | **78.5** | +143.1 % |
| ~128k | 6 | 165.0 / 164.7 | **164.8** | 105.1 / 103.9 | **104.5** | +57.7 % |
| ~400k | 1 | 424.1 / 423.2 | **423.7** | 277.6 / 252.9 | **265.3** | +59.7 % |
| ~400k | 2 | 287.2 / 286.3 | **286.7** | 192.9 / 174.5 | **183.7** | +56.1 % |
| ~400k | 3 | 243.1 / 243.3 | **243.2** | 159.9 / 152.9 | **156.4** | +55.5 % |
| ~400k | 4 | 209.6 / 209.7 | **209.7** | 124.4 / 124.0 | **124.2** | +68.8 % |
| ~400k | 5 | 179.0 / 178.9 | **178.9** | 73.1 / 72.2 | **72.7** | +146.2 % |
| ~400k | 6 | 156.5 / 154.6 | **155.6** | 91.8 / 91.5 | **91.7** | +69.7 % |

### Notes on the matrix

<a id="vllm-at-c5"></a>**vLLM at C5.**

- Aggregate 331–426 tok/s against 460–606 at C4, per client 73–87 against 124–157; every C5 wave of every vLLM run
  is below both C4 waves of its run and context.
- The stack captures CUDA graphs for 1, 2, 4, 6, 8, 12, 16, 24, 32 and 36 tokens per step, and with DSpark k = 5
  five sequences fill 30 rows, which pads to 32, not a multiple of 6.
- Likely cause (untested): C5 steps leave the full decode graph. The C4 and C6 cells are the better guide to vLLM's
  scaling.

**Other notes:**

- **White Whale from C5 to C6:** the aggregate is flat (−4.1 to +0.6 % from ~25k up, +5.8 % at ~4k); per client C6 is
  12–16 % below C5.
- **Content:** both engines think on this fixture and write different texts (vLLM's also differ run to run).
  Reasoning tokens per request are 389–623 on White Whale and 349–606 on vLLM, so part of a cell-to-cell difference
  within one engine is content: White Whale's ~32k C1 (602 tok/s) is the request with the fewest reasoning tokens.
- **Warm first token** (median over C1–C6 rows): White Whale 0.14–0.31 s, vLLM 0.31–1.35 s, the module prefix
  restored on both.
- **Page cache:** the Engram tables were 87–100 % resident during the White Whale runs and 6–39 % during the vLLM
  runs; the shard read before each run did not stay resident beside vLLM, as in session cmp-1214
  ([below](#vllm-prefill-and-the-page-cache)).
- **Run V1 replaced:** one vLLM reply in V1's ~400k C6 warm-up wave failed the fixture's requested-function check, which
  then dropped the cell; the check is now recorded instead of enforced, and V1b replaced V1. V1's other 29 cells lie
  within −6.8 to +5.0 % of the V1b / V2 mean.

## Results

Session cmp-1214 (2026-12-15), as in the header table. Rates are aggregate tokens/s.

### Prefill

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Cold prefill rate 60k (tok/s, prompt tokens / TTFT, mean of sets a and b) | 13,148 / 13,131 | **13,140** | 15,477 / 15,525 | **15,501** | -15.2 % |
| Cold prefill rate 196k (tok/s) | 13,247 / 13,372 | **13,309** | 15,056 / 15,320 | **15,188** | -12.4 % |
| Cold prefill rate 505k (tok/s) | 12,683 / 12,839 | **12,761** | 13,855 / 14,172 | **14,013** | -8.9 % |
| Cold TTFT 60k (s, mean of seed sets a and b) | 4.57 / 4.58 | **4.57** | 3.88 / 3.87 | **3.88** | +18.0 % |
| Cold TTFT 196k (s) | 14.77 / 14.64 | **14.71** | 13.00 / 12.77 | **12.89** | +14.1 % |
| Cold TTFT 505k (s) | 39.83 / 39.35 | **39.59** | 36.47 / 35.65 | **36.06** | +9.8 % |
| Six-client 404k cold prime: last first token (s) | 180.2 / 180.2 | **180.2** | 188.4 / 184.1 | **186.3** | -3.2 % |
| Prime aggregate prefill rate (tok/s) | 13,449 / 13,452 | **13,451** | 12,865 / 13,164 | **13,015** | +3.3 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 180.4 / 181.1 | **180.7** | 177.7 / 176.7 | **177.2** | +2.0 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 181.4 / 181.8 | **181.6** | 169.5 / 164.7 | **167.1** | +8.7 % |
| 400k needles: mean s per request | 30.7 / 30.6 | **30.6** | 28.7 / 28.1 | **28.4** | +8.0 % |

- The vLLM rows ran with its Engram tables 64–75 % in the page cache, White Whale's at ~100 %
  ([below](#vllm-prefill-and-the-page-cache)).

### Time to first token

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Warm exact-repeat TTFT 60k (s) | 0.064 / 0.101 | **0.082** | 0.163 / 0.163 | **0.163** | -49.6 % |
| Warm exact-repeat TTFT 196k (s) | 0.084 / 0.083 | **0.084** | 0.248 / 0.247 | **0.247** | -66.2 % |
| Warm exact-repeat TTFT 505k (s) | 0.109 / 0.111 | **0.110** | 0.408 / 0.416 | **0.412** | -73.3 % |
| Six-client 404k cold prime: mean TTFT (s) | 180.1 / 180.1 | **180.1** | 113.2 / 111.8 | **112.5** | +60.1 % |
| Six-client 404k cold prime: first client's TTFT (s) | 180.1 / 180.0 | **180.0** | 37.5 / 37.9 | **37.7** | +378.0 % |
| C6 404k first token after the prime, slowest client (s) | 0.69 / 0.69 | **0.69** | 1.84 / 1.54 | **1.69** | -59.3 % |
| C1 404k first token (s) | 0.13 / 0.13 | **0.13** | 0.40 / 0.40 | **0.40** | -66.9 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.67 / 2.70 | **2.68** | 2.29 / 2.28 | **2.28** | +17.4 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.28 / 0.23 | **0.26** | 0.59 / 0.56 | **0.58** | -55.9 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.82 / 0.83 | **0.82** | 1.47 / 1.37 | **1.42** | -42.2 % |
| Agent turns: tool turns, median TTFT (s) | 0.195 / 0.186 | **0.191** | 0.174 / 0.173 | **0.174** | +10.0 % |
| Agent turns: user turns, median TTFT (s) | 0.225 / 0.224 | **0.224** | 0.232 / 0.240 | **0.236** | -4.8 % |
| Agent turns: all requests, median TTFT (s) | 0.178 / 0.167 | **0.173** | 0.199 / 0.209 | **0.204** | -15.3 % |

- Agent turns: two closed-loop planning halves (greedy, 2 s think time, exact re-send); White Whale's `repeat`
  requests (0.072 s median) are not in the rows.

### Six-client prime: first client against last first token

The six-client 404k cold prime shows White Whale's first client at 180.0 s against vLLM's 37.7 s, but the last first
token at 180.2 against 186.3 s. **This is a scheduling choice, not prefill speed.**

| Engine | Prompt order | First / mean / last first token (s) |
|---|---|---|
| White Whale (production) | round robin (`WW_PROMPT_ORDER=rr`): every step advances all six prompts together | 180.0 / 180.1 / 180.2 |
| vLLM | roughly one prompt at a time | 37.7 / 112.5 / 186.3 |

- Both engines do about the same total work and finish at about the same time (White Whale 6 s sooner).
- White Whale has an arrival-order mode, `WW_PROMPT_ORDER=arrival:short=32768` (runtime-switchable through
  `/admin/flags`, [CONFIGURATION.md](CONFIGURATION.md)). Measured on this fixture (1017 pack):

  | Session | Order and eviction | First / mean / last first token (s) | First warm C6 wave after the prime | Agent turns |
  |---|---|---|---|---|
  | [W](benchmarks/reports/session-w-20261213.md) | arrival + `WW_PREFIX_EVICT=burst` | 30.9 / 107.0 / 183.0 (round robin 180.0 / 180.7 / 180.9) | −3.9 % | — |
  | [X](benchmarks/reports/session-x-20261213.md) | arrival + `chain` | 31.9 / 108.7 / 186.4 | −1.9 % | closed-loop user-turn median +0.6 / +0.7 s |

  Outputs were identical. Not promoted, because of the slower first warm wave and the slower user turns.
- Prefix-tier eviction has changed since (`chain` promoted in session X, queue pins in session AC), so the trade-off
  may differ now; a re-measurement is an open item ([ledger](benchmarks/experiment-ledger.md#open-items-2026-12-09)).
- Six agents starting cold at the same instant is rare in use; the common case is one cold prompt while others decode.

### Decode

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 317.3 / 317.4 | **317.4** | 279.1 / 285.1 | **282.1** | +12.5 % |
| C1 404k step (ms) | 17.26 / 17.26 | **17.26** | 18.10 / 17.82 | **17.96** | -3.9 % |
| C1 404k tokens per step | 5.49 / 5.49 | **5.49** | 5.06 / 5.09 | **5.08** | +8.2 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 593.8 / 592.5 | **593.2** | 432.7 / 440.9 | **436.8** | +35.8 % |
| C6 404k step from client spans (ms) | 43.3 / 43.4 | **43.3** | 66.7 / 66.0 | **66.3** | -34.6 % |
| C6 404k tokens per step per sequence | 4.29 / 4.29 | **4.29** | 4.82 / 4.86 | **4.84** | -11.4 % |
| 25.6k edits C1, measured wave (tok/s) | 453.4 / 451.4 | **452.4** | 302.6 / 270.7 | **286.7** | +57.8 % |
| 25.6k edits C6, measured wave (tok/s) | 889.3 / 859.8 | **874.6** | 585.6 / 574.8 | **580.2** | +50.7 % |
| Short coding decode C1, median of 6 waves (tok/s) | 462.0 / 459.1 | **460.5** | 288.4 / 282.7 | **285.5** | +61.3 % |
| Short coding decode C4 (tok/s) | 832.1 / 823.2 | **827.7** | 566.0 / 570.1 | **568.1** | +45.7 % |
| Short coding decode C6 (tok/s) | 875.3 / 867.6 | **871.5** | 651.8 / 648.3 | **650.1** | +34.1 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 311.0 / 314.6 | **312.8** | 149.8 / 149.2 | **149.5** | +109.2 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 339.9 / 338.5 | **339.2** | 219.9 / 217.0 | **218.4** | +55.3 % |
| Boot to serving (s) | 79 / 89 | **84** | 323 / 319 | **321** | -73.8 % |

- C1 404k: White Whale's step is 3.9 % shorter and it commits 8 % more tokens per step.
- C6 404k: vLLM commits more tokens per step per sequence (4.84 against 4.29); White Whale's step is 35 % shorter.
- The 400k essays' first pass includes vLLM's first-use kernel compilation; the second pass is the fair decode
  comparison.

### Throughput by content class

Speculative decoding makes tokens per step, and so tok/s, depend on what the model writes. The headline C1 and C6
rows above decode **code**: a fresh coding ask on top of frozen 404k histories (`tools/long_decode.py`; the C1 prompt
shares nothing with the reply, so the learned drafter does all the drafting). Reasoning and prose draft far worse.

| Content | Proposed / accepted drafts per step | Source |
|---|---|---|
| C1 404k coding | 7.35 / 5.39 per round (learned), 6.35 tokens per batch step | [speculation study](docs/notes/speculation-acceptance-study-2026-12-07.md) §1.1, r71 |
| C6 404k coding | 5.12 / 4.13 (learned) | same |
| 25k C6 code edits | learned 3.39 / 2.39; lookup 48.2 / 39.1 per lookup round | same |
| 400k C6 essays (prose) | 1.14 / 0.81 (learned); vLLM's DSpark k=5 lands 1.32 of 5 per draft on the same fixture | same; [vLLM gap report](benchmarks/reports/vllm-gap-coding-20261205.md) |

- In the decode table, six-client essays run at 313–339 tok/s against 593 for six-client coding (the essay fixture
  differs in prompts, context and output length, so the ratio is not the drafter alone).
- The per-class acceptance figures in the table were measured on the 1017 pack (code-tuned drafter head); on 1214 the
  released head lands 5.49 tokens per C1 404k coding step against the code head's 6.10 (session cmp-1214).
- Loosening the [confidence gate](docs/glossary.md#confidence-gate) does not fix prose
  ([ledger](benchmarks/experiment-ledger.md), "Draft confidence gate at ~400k ×6 essays"). At ~400k ×6 essays, against
  gate 0.4/0.1:
  - gate 0.2/0.1 lost 8 %;
  - gate 0.1/0 lost 33 %.
- The released drafter head is no better on prose (+0.01–0.02 tokens).
- The drafter attends to a 128-position window of target features (study §2).
- The 2026-12-09 live probes and the 2026-12-10 think-style runs are in the [benchmark history](docs/notes/benchmark-history.md#throughput-by-content-class).

### Planning set: White Whale vs vLLM (same drafter)

The app fixture (`tools/app_build.py`, ~40k history) on both engines, C1 unless noted. vLLM gets thinking and `high`
through `chat_template_kwargs`.

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Planning C1, T = 0 (tok/s) | 197.8 / 197.4 | **197.6** | 216.9 / 197.2 | **207.1** | -4.6 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 188.8 / 186.5 | **187.6** | 193.1 / 187.8 | **190.5** | -1.5 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 183.3 / 182.1 | **182.7** | 210.9 / 196.6 | **203.8** | -10.3 % |
| Planning C3, T = 1, aggregate (tok/s) | 254.7 / 254.4 | **254.6** | 321.4 / 316.7 | **319.0** | -20.2 % |
| Default (code) set C1, T = 0 (tok/s) | 657.0 / 657.0 | **657.0** | 323.7 / 307.7 | **315.7** | +108.1 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 238.6 / 237.3 | **237.9** | 224.4 / 245.7 | **235.0** | +1.2 % |

| Drafts per step | White Whale accepted (proposed) | vLLM accepted of 5, V1 / V2 |
|---|---|---|
| Planning, T = 0 | 2.19 (3.34) | 2.55 / 2.32 |
| Planning, T = 1, seed 1000 | 2.04 (3.20) | 2.10 / 2.02 |
| Planning, T = 1, seed 20261210 | 1.89 (3.00) | 2.44 / 2.18 |
| Planning C3, T = 1 | 1.69–1.70 (2.56–2.59) | 2.15 / 2.14 |
| Default set, T = 0 | 17.26 (20.88) | 4.19 / 4.16 |

- The texts differ between the engines (sampler, rng, thinking enablement), so these rows compare speed, not
  same-text cost.
- **Default set at T = 0 (+108 %):** both engines hit the output limit on every task. On three of White Whale's five
  tasks the greedy text repeats and its lookup drafter accepts 24–42 tokens per step; the row compares two different
  texts, not the engines.
- Thinking tokens per task on planning T = 1 (seed 20261210): White Whale 17.2k, vLLM 10.3k / 9.4k.
- vLLM's per-position acceptance on planning T = 1 (seed 1000): 0.76–0.78 / 0.53–0.55 / 0.35–0.37 / 0.23–0.25 /
  0.15–0.17 for positions 1–5.

### Run-to-run spread

Two runs per engine; spread = |run 1 − run 2| ÷ mean.

| Engine | Rows | Spread |
|---|---|---|
| White Whale | every decode and cold-prefill row except 25.6k C6 | ≤ 1.2 % |
| White Whale | 25.6k C6 / tool-turn median / boot | 3.4 % / 4.7 % / 11.9 % |
| White Whale | 60k warm repeat (0.064 against 0.101 s) | 45 % |
| vLLM | prefill and decode, except 25.6k C1 | ≤ 2.9 % |
| vLLM | 25.6k C1 | 11.1 % |
| vLLM | planning and default sets | 1.5–9.5 % |

## vLLM prefill and the page cache

Both engines read the two Engram tables (shards 47 and 48, 55.5 GB each) through the page cache. Before each run's
warm-up both shards were read once (`cat` to `/dev/null`), the same for all four runs.

| Run | At serving | After the read | After the prime | After the cold prompts |
|---|---:|---:|---:|---:|
| White Whale N1 / N2 | 99.4 / 89.4 % | 100 / 100 % | 100 / 100 % | 100 / 99.9 % |
| vLLM V1 / V2 | 0.0 / 0.0 % | 1.5 / 3.7 % | 64.9 / 72.8 % | 63.7 / 74.9 % |

- The read did not warm vLLM: with vLLM running (~136 GiB host memory in use) the read pages did not stay. Its own
  prime filled the cache to two thirds or three quarters.
- At a 225 W CPU cap the effect is small: the vLLM stack's own repository measured 38.3–39.0 s at 505k with the page
  cache dropped before boot. Session V's slow vLLM prefill (86 s at 505k, 2.4 % cached) ran at 180 W.
- The vLLM rows here therefore show a warmer-than-cold, not a fully warm, vLLM
  ([report](benchmarks/reports/final-native-vs-vllm-20261215.md#vllm-and-the-engram-page-cache)).

## Correctness

- **400k needles** (`needle_hash.py --seed 4102 --words 127000`, five depths): 5/5 in every run on both engines, with
  identical answers.
- **White Whale bit-exactness**, N1 = N2 on every hashed fixture: prime 6/6 = reference, C6 404k 18/18 and C1 3/3 =
  `A1_TURN1`, 25k C6 2/2 = `REF25`, single prompts, warm repeats, short decode, essays, the 400k needles, planning and
  default sets at T = 0; the 100k needle (N2) = `NEEDLE_REF`.
- **vLLM:** prime, 100k and 400k needles and essay primes identical across runs; most decode fixtures, two of the cold
  prompts and the T = 0 app sets differed between runs.

## Quality

Once per engine, not timed: the vLLM stack's `bench/run_quality.sh` (greedy, thinking off, HumanEval sandboxed) against
each engine's OpenAI endpoint, then the harness needles.

| Check | White Whale | vLLM |
|---|---|---|
| GSM8K first 200 | 99.0 % | 98.5 % |
| HumanEval 164 | 98.2 % | 97.6 % |
| Short-context sweep, tool calls | 11/11, OK | 11/11, OK |
| Image input | not supported (text only) | 4/4 |
| Needles ~100k / ~249k / ~448k (recipe) | all found | all found |
| Needles 400k / 100k (harness, 400 tokens) | 5/5, 4/5 | 5/5, 4/5 |

- The probes differ on two items (vLLM fails GSM8K item 100 and HumanEval/32). Both miss the same 100k needle (depth
  0.05, empty answer) also at a 2,000-token budget.

## Where vLLM still wins

1. **Cold prefill** (single prompts +18 / +14 / +10 % at 60k / 196k / 505k; second cold 6 x 404k +2.0 %; the essays'
   cold prime +8.7 %; six cold 25.6k edits sharing a prefix 2.28 against 2.68 s).
   - New since session V: vLLM's prefill is 2.2–2.6x faster than then, most likely from the CPU cap (180 → 225 W; its
     NVMe Engram gather runs on host threads). Not isolated.
   - White Whale still reaches the last first token of a six-client 404k prime first (180.2 against 186.3 s).
2. **Planning decode at ~40–55k context** (T = 0 −4.6 %, T = 1 −1.5 % / −10.3 %, C3 aggregate −20.2 %;
   [FINDINGS.md §6](FINDINGS.md#6-where-vllm-still-wins-and-what-is-left)).
   - vLLM verifies 5 drafts per step; White Whale's gate cuts its chains near 3.
3. **Tool-turn TTFT** (0.174 against 0.191 s median). User turns are the other way round (0.224 against 0.236 s).
4. **Burst TTFT.** vLLM serves the six prime prompts one at a time: first client 37.7 s against 180.0 s.
   - A prompt-order choice, not prefill speed ([above](#six-client-prime-first-client-against-last-first-token)):
     White Whale's round robin finishes all six together, 6 s sooner to the last first token.
   - Arrival order was measured in sessions W and X and not promoted; a re-measurement on the current eviction is open.
5. **C6 404k tokens per step** (4.84 against 4.29 per sequence); White Whale's shorter step still decodes 36 % faster.

## Method

- **White Whale:** `white-whale:6e82f9a` (`sha256:86df6216261e`, revision `6e82f9a4`), booted by the harness with the
  182 `WW_*` values of the running production container as boot arguments. On top of those:
  - `WW_STEP_TIMING=1` and `WW_MOE_STATS=0` (observability);
  - GPU core dumps and the hang watchdog;
  - a fresh [prefix tier](docs/glossary.md#prefix-tier) per boot.

  The bench container's env held every production value unchanged, plus 16 engine defaults the harness compose passes
  explicitly.
- **vLLM:** the stack's `compose/docker-compose.yml` at `03ce658b` (sha256 `774ae611f18d34e7`), image
  `dsv41-flash-1214-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b8a15`):
  - [TP2](docs/glossary.md#tp2), 512k context, `--max-num-seqs 6`, chunk 8192, fp8 KV (2.77M-token pool);
  - DSpark k = 5, CPU decode experts, NVMe Engram, host-expert plan `plan-1214-agent30-c512.json`;
  - LMCache 48 GiB RAM + 128 GiB disk; a fresh LMCache disk dir per run (an override of `DSV41_LMCACHE_DIR` only),
    deleted after it.
- **Same for both:**
  - GPUs 1 and 2 (600 W limit, no clock lock; peak 475–555 W, 53–55 °C);
  - GPU 0 running Winnow and the desktop;
  - port 8001, the same key, one warm-up request after boot, production stopped for the session;
  - CPU socket power cap 225 W (user-reported).
- **Run sequence:** [`final.sh`](benchmarks/results/agents/session-cmp-1214-20261215/cmp/final.sh) (session V's
  fixtures, unchanged), in this order:
  1. prime (six cold 404k);
  2. C6 and C1 404k;
  3. 25.6k edits;
  4. 100k needles;
  5. single prompts (cold set a, exact repeats, cold set b);
  6. short decode;
  7. the 400k essays twice;
  8. the 400k needles;
  9. agent turns;
  10. the app fixture (planning T = 0, T = 1 at seed bases 1000 and 20261210, default set T = 0 / T = 1, planning C3
      T = 1).
- **Metric definitions:**
  - prefill rate = prompt tokens ÷ TTFT;
  - step times = decode span ÷ engine steps (White Whale `/metrics`; vLLM DSpark drafts per sequence).
- vLLM renders the six prime prompts 26 tokens shorter each. That fails the prime client's exact-length check once per
  vLLM run without affecting timing.

## Faults

None.

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after (four boots) |
| GPU cores, fatal log lines, hangs, request errors | none |
| vLLM preemptions | 0 |
| White Whale MoE allocation OOM | 109 / 121 lines, all recovered (`exhausted=0`), during cold prefill (known since r70) |
| `/home` free | lowest 980 GiB |

## How the engine got here

White Whale's C1 and C6 decode rates rose in three stages. Each change was A/B-gated with bit-identical outputs.

| Stage | Where it stood |
|---|---|
| Start: the r68c image, 2026-12-05/06 (the ledger's first C1 404k measurements) | about 220 tok/s (C1), 276–303 tok/s (C6) |
| Rounds r68c–r82 | the 2026-12-08 numbers ([benchmark history](docs/notes/benchmark-history.md#benchmarksmd-2026-12-08-comparison-r82-three-runs-per-engine)) |
| The sessions of Phases H and I ([FINDINGS.md](FINDINGS.md)) | the numbers above |

The main changes:

- decode arena v2, lazy capacity and batched reclaim;
- session-aware drafter width, early staging and fetch hiding;
- hop fusion and the hyper-connection side stream;
- prompt-buffer release;
- the round-75 bit-exact kernel set, attention core v3 and the r77 scorer epilogue;
- on the prompt path: indexer v2, owner rebalance, async prefix stores and sliced Engram return.

Records:

- **Per-round record:** [benchmarks/experiment-ledger.md](benchmarks/experiment-ledger.md) (the experiment ledger is the record).
  The open and closed items were tracked in TODO.md until 2026-12-09 (final snapshot: `git show 57a1834:TODO.md`).
- **Critical-path method:** [docs/notes/idle-attribution-2026-12-06.md](docs/notes/idle-attribution-2026-12-06.md).
- **Image names:** the images measured here carry their pre-rename `ds4-flash-rs:*` tags; since the rename's stages 2
  and 3 the crate, binary and image are `white-whale`.
