<!-- status: record
date: 2026-12-08
conclusion: Earlier benchmark tables (the 2026-12-08 r82 comparison, pre-r82 images, the Dec 4 comparison) and fixed faults; superseded by BENCHMARKS.md.
link: ../../BENCHMARKS.md
-->
# White Whale benchmark history

Superseded benchmark narrative, kept for the record. The current comparison is in [`../BENCHMARKS.md`](../../BENCHMARKS.md)
(since 2026-12-16: session cmp-1214 on the 1214 pack; session V's 2026-12-14 comparison on the 1017 pack is the first
section below, the 2026-12-08 three-run comparison the third). Numbers below come from
older images, mixed sessions or different fixtures; do not compare them with the current table. The engine was called
`ds4-flash-rs` when these were written (the binary, crate and image tags still are).

Sections, newest first:

- [BENCHMARKS.md, 2026-12-14 comparison](#benchmarksmd-2026-12-14-comparison-session-v-1017-pack-two-runs-per-engine):
  session V on the 1017 pack, superseded on 2026-12-16 by session cmp-1214 (1214 pack).
- [Engine README headline, 2026-12-14](#engine-readme-headline-2026-12-14-session-v-1017-pack): session V's
  headline table.
- [BENCHMARKS.md, 2026-12-08 comparison](#benchmarksmd-2026-12-08-comparison-r82-three-runs-per-engine): the r82
  three-run comparison with vLLM, superseded on 2026-12-14 by session V.
- [Engine README headline, 2026-12-08 (r82) and earlier](#engine-readme-headline-2026-12-08-r82-and-earlier): the
  r82 headline table (mixed-session vLLM references), the 2026-11-29 25.6k table, the round 8–20 prompt notes and the
  report list.
- [Workstation BENCHMARKS.md, 2026-12-02 to 2026-12-08](#workstation-benchmarksmd-2026-12-02-to-2026-12-08): the r82
  production summary, the Dec 4 comparison, rounds 60–67 and round 43 (moved from `~/llm/BENCHMARKS.md`).

## BENCHMARKS.md, 2026-12-14 comparison (session V, 1017 pack, two runs per engine)

Moved here from [BENCHMARKS.md](../../BENCHMARKS.md) on 2026-12-16, when session cmp-1214 ([report](../../benchmarks/reports/final-native-vs-vllm-20261215.md)) replaced it with the 1214 pack comparison. Kept unchanged apart from the heading levels and link paths. The vLLM side ran at a 180 W CPU socket cap (session cmp-1214: 225 W).


The current comparison of White Whale against vLLM as served by the author's stack for the same checkpoint ([deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000): Diffbot's recipe plus its own tuning, not stock vLLM; session V used its [`1017-pack`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/1017-pack) state), on the same two GPUs,
with the same client scripts, prompts and seeds.

| | |
|---|---|
| Measured | 2026-12-14, 03:01–09:03 PST (session V) |
| White Whale image | `white-whale:4c1fe9e` (production), with production's own flags |
| Runs | **two fresh boots per engine, by the user's decision on 2026-12-14 (not three)**, interleaved N1, V1, N2, V2 |
| Statistic | run 1 / run 2 and their mean; Δ % = (White Whale − vLLM) ÷ vLLM on the means (time rows: negative = White Whale faster; rate rows: positive = White Whale faster) |
| [Drafters](../glossary.md#drafter) | on for both engines, as served (White Whale production settings; vLLM [DSpark](../glossary.md#dspark) k = 5) |
| Caveat | vLLM's prefill rows ran with its Engram tables mostly out of the page cache ([below](#vllm-prefill-depends-on-the-page-cache)) |
| Records | [session record](../../benchmarks/reports/final-native-vs-vllm-20261214.md) · [raw data](../../benchmarks/results/agents/final-vllm-20261214) · [older numbers](benchmark-history.md) |

**Summary.** White Whale is faster on every prefill, [TTFT](../glossary.md#ttft) and decode row of the standard suite. vLLM is faster on
planning decode at ~40–55k context, on tool-turn TTFT and on the first client of a six-prompt burst.

- Cold single prompts 2.1–2.2x and the six-client 404k [prime](../glossary.md#prime) 2.2x, against a vLLM whose Engram tables were mostly out
  of the page cache;
- exact repeats 2.5–3.6x; restoring six cached ~401k contexts 0.85 against 1.55 s;
- decode at 404k: [C1](../glossary.md#c1-c6) +18 %, C6 +49 %; 25.6k edits +62 % / +92 %; short coding decode +60 % to +77 %;
- six cold 25.6k edits sharing a prefix: 2.64 against 3.07 s;
- 400k essays: +73 % (vLLM's second pass) and +123 % (its first pass).

vLLM still wins on these ([details](#where-vllm-still-wins)):

- planning decode: T = 0 −4.3 %, T = 1 −5.5 % / −8.6 %, C3 aggregate −14.2 %;
- tool-turn TTFT: 0.189 against 0.238 s;
- the first client of the six-prompt burst: 70 against 184 s (mean 241 against 184 s, last 413 against 184 s);
- the C1 404k step: 17.89 against 18.31 ms.

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's outputs were identical across runs on
every hashed fixture and equal to the frozen references. Neither engine faulted: [Xid](../glossary.md#xid) 0 before and after.

### Results

Rates are aggregate tokens/s.

#### Prefill

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Cold TTFT 60k (s, mean of seed sets a and b) | 4.78 / 4.72 | **4.75** | 9.56 / 10.66 | **10.11** | -53.0 % |
| Cold TTFT 196k (s) | 15.04 / 14.86 | **14.95** | 30.80 / 34.91 | **32.86** | -54.5 % |
| Cold TTFT 505k (s) | 39.30 / 39.63 | **39.47** | 80.54 / 91.71 | **86.13** | -54.2 % |
| Six-client 404k cold prime: last first token (s) | 182.3 / 185.5 | **183.9** | 391.3 / 435.0 | **413.1** | -55.5 % |
| Prime aggregate prefill rate (tok/s) | 13,294 / 13,066 | **13,180** | 6,195 / 5,572 | **5,884** | +124.0 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 182.8 / 182.0 | **182.4** | 398.0 / 442.1 | **420.0** | -56.6 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 181.3 / 181.4 | **181.3** | 380.6 / 448.2 | **414.4** | -56.2 % |
| 400k needles: mean s per request | 31.2 / 31.2 | **31.2** | 65.3 / 51.7 | **58.5** | -46.6 % |

#### Time to first token

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Warm exact-repeat TTFT 60k (s) | 0.090 / 0.063 | **0.077** | 0.190 / 0.195 | **0.192** | -60.1 % |
| Warm exact-repeat TTFT 196k (s) | 0.097 / 0.085 | **0.091** | 0.283 / 0.279 | **0.281** | -67.6 % |
| Warm exact-repeat TTFT 505k (s) | 0.127 / 0.111 | **0.119** | 0.444 / 0.414 | **0.429** | -72.2 % |
| Six-client 404k cold prime: mean TTFT (s) | 182.2 / 185.4 | **183.8** | 227.6 / 254.5 | **241.0** | -23.7 % |
| Six-client 404k cold prime: first client's TTFT (s) | 182.2 / 185.4 | **183.8** | 65.4 / 73.8 | **69.6** | +164.1 % |
| C6 404k first token after the prime, slowest client (s) | 0.72 / 0.73 | **0.72** | 2.13 / 2.03 | **2.08** | -65.2 % |
| C1 404k first token (s) | 0.14 / 0.14 | **0.14** | 0.42 / 0.44 | **0.43** | -68.5 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.67 / 2.62 | **2.64** | 3.02 / 3.12 | **3.07** | -13.8 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.31 / 0.30 | **0.30** | 0.64 / 0.64 | **0.64** | -52.8 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.85 / 0.86 | **0.85** | 1.54 / 1.55 | **1.55** | -44.9 % |
| Agent turns: tool turns, median TTFT (s) | 0.230 / 0.245 | **0.238** | 0.187 / 0.191 | **0.189** | +25.7 % |
| Agent turns: user turns, median TTFT (s) | 0.214 / 0.216 | **0.215** | 0.257 / 0.249 | **0.253** | -14.9 % |
| Agent turns: all requests, median TTFT (s) | 0.198 / 0.203 | **0.200** | 0.199 / 0.213 | **0.206** | -2.7 % |

- Agent turns: two closed-loop planning halves (greedy, 2 s think time, exact re-send); White Whale's `repeat`
  requests (0.067 s median) are not in the rows.

#### Decode

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 332.9 / 332.0 | **332.4** | 278.2 / 286.3 | **282.3** | +17.8 % |
| C1 404k step (ms) | 18.29 / 18.34 | **18.31** | 18.19 / 17.58 | **17.89** | +2.4 % |
| C1 404k tokens per step | 6.10 / 6.10 | **6.10** | 5.08 / 5.05 | **5.07** | +20.4 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 591.1 / 591.4 | **591.2** | 397.2 / 395.5 | **396.4** | +49.2 % |
| C6 404k step from client spans (ms) | 49.3 / 49.3 | **49.3** | 71.6 / 72.7 | **72.2** | -31.7 % |
| C6 404k tokens per step per sequence | 4.86 / 4.86 | **4.86** | 4.74 / 4.79 | **4.76** | +2.1 % |
| 25.6k edits C1, measured wave (tok/s) | 482.6 / 482.1 | **482.4** | 251.9 / 251.1 | **251.5** | +91.8 % |
| 25.6k edits C6, measured wave (tok/s) | 734.0 / 737.2 | **735.6** | 463.5 / 444.8 | **454.2** | +62.0 % |
| Short coding decode C1, median of 6 waves (tok/s) | 437.8 / 445.4 | **441.6** | 247.5 / 250.9 | **249.2** | +77.2 % |
| Short coding decode C4 (tok/s) | 768.0 / 774.1 | **771.1** | 451.8 / 455.8 | **453.8** | +69.9 % |
| Short coding decode C6 (tok/s) | 775.1 / 793.3 | **784.2** | 499.5 / 483.3 | **491.4** | +59.6 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 299.1 / 288.5 | **293.8** | 134.8 / 129.2 | **132.0** | +122.6 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 330.2 / 330.3 | **330.2** | 187.7 / 195.4 | **191.6** | +72.4 % |
| Boot to serving (s) | 79 / 94 | **86** | 308 / 315 | **312** | -72.2 % |

- C1 step: vLLM's is 2 % shorter; White Whale still decodes 18 % faster because it commits 6.10 tokens per step against
  5.07.
- The 400k essays' first pass includes vLLM's first-use kernel compilation; the second pass is the fair decode
  comparison.

#### Throughput by content class

Speculative decoding makes tokens per step, and so tok/s, depend on what the model writes. The headline C1 and C6
rows above decode **code**: a fresh coding ask on top of frozen 404k histories (`tools/long_decode.py`; the C1 prompt
shares nothing with the reply, so the learned drafter does all the drafting). Reasoning and prose draft far worse.

| Content | Proposed / accepted drafts per step | Source |
|---|---|---|
| C1 404k coding | 7.35 / 5.39 per round (learned), 6.35 tokens per batch step | [speculation study](speculation-acceptance-study-2026-12-07.md) §1.1, r71 |
| C6 404k coding | 5.12 / 4.13 (learned) | same |
| 25k C6 code edits | learned 3.39 / 2.39; lookup 48.2 / 39.1 per lookup round | same |
| 400k C6 essays (prose) | 1.14 / 0.81 (learned); vLLM's DSpark k=5 lands 1.32 of 5 per draft on the same fixture | same; [vLLM gap report](../../benchmarks/reports/vllm-gap-coding-20261205.md) |

- In the decode table, six-client essays run at 294–330 tok/s against 591 for six-client coding (the essay fixture
  differs in prompts, context and output length, so the ratio is not the drafter alone).
- Loosening the [confidence gate](../glossary.md#confidence-gate) does not fix prose
  ([ledger](../../benchmarks/experiment-ledger.md), "Draft confidence gate at ~400k ×6 essays"). At ~400k ×6 essays, against
  gate 0.4/0.1:
  - gate 0.2/0.1 lost 8 %;
  - gate 0.1/0 lost 33 %.
- The released drafter head is no better on prose (+0.01–0.02 tokens).
- The drafter attends to a 128-position window of target features (study §2).
- The 2026-12-09 live probes and the 2026-12-10 think-style runs are in the [benchmark history](#throughput-by-content-class-1).

#### Planning set: White Whale vs vLLM (same drafter)

The app fixture (`tools/app_build.py`, ~40k history) on both engines, C1 unless noted. vLLM gets thinking and `high`
through `chat_template_kwargs`.

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Planning C1, T = 0 (tok/s) | 192.5 / 192.3 | **192.4** | 195.2 / 206.8 | **201.0** | -4.3 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 179.6 / 179.5 | **179.5** | 191.4 / 188.8 | **190.1** | -5.5 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 175.2 / 175.4 | **175.3** | 187.5 / 196.2 | **191.8** | -8.6 % |
| Planning C3, T = 1, aggregate (tok/s) | 268.3 / 267.5 | **267.9** | 310.2 / 314.4 | **312.3** | -14.2 % |
| Default (code) set C1, T = 0 (tok/s) | 231.8 / 232.5 | **232.2** | 228.3 / 237.2 | **232.7** | -0.2 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 246.8 / 247.7 | **247.2** | 218.0 / 212.1 | **215.1** | +14.9 % |

| Drafts per step | White Whale accepted (proposed) | vLLM accepted of 5 |
|---|---|---|
| Planning, T = 0 | 2.09 (3.16) | 2.33 / 2.41 |
| Planning, T = 1 | 1.76–1.80 (2.89–2.95) | 2.04–2.25 |
| Planning C3, T = 1 | 1.66–1.70 (2.54–2.59) | 2.19 |
| Default set, T = 0 | 3.13 (4.48) | 3.00 / 3.03 |

- The texts differ between the engines (sampler, rng, thinking enablement), so these rows compare speed, not
  same-text cost.
- On the default set at T = 1 the row reflects the drawn texts more than the engines. Thinking tokens per task:

  | Engine | Thinking tokens per task |
  |---|---|
  | White Whale | 6.6k |
  | vLLM | 18.4k / 10.2k |

- The drafters are equal per proposed position; the gap is chain length at equal step time
  ([FINDINGS.md §6](../../FINDINGS.md#6-where-vllm-still-wins-and-what-is-left)). vLLM's per-position acceptance on planning
  T = 1:

  | Draft position | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | Acceptance | 0.77–0.79 | 0.54–0.57 | 0.35–0.40 | 0.23–0.28 | 0.15–0.20 |

#### Run-to-run spread

Two runs per engine; spread = |run 1 − run 2| ÷ mean.

| Engine | Rows | Spread |
|---|---|---|
| White Whale | prime, C1, C6, 25.6k, short decode, essays pass 2, planning and user turns | ≤ 2.3 % |
| White Whale | tool-turn median | 6 % |
| White Whale | essays pass 1 decode | 3.6 % |
| White Whale | warm repeats (N1 0.090 / 0.097 / 0.127 s against N2 0.063 / 0.085 / 0.111 s) | 13–35 % |
| vLLM | decode (C1 2.9 %, C6 0.4 %, 25.6k C6 4.1 %) | within 1–4 % |
| vLLM | prefill (V2 slower than V1 on every cold row) | 11–13 % |
| vLLM | planning T = 0 | 5.8 % |
| vLLM | planning T = 1 seed 20261210 | 4.5 % |

### vLLM prefill depends on the page cache

vLLM reads its two Engram tables (shards 47 and 48, 55.5 GB each) from NVMe through the page cache; the session did not
control how much of them was cached.

| State | Engram tables in page cache | vLLM cold 60k / 196k / 505k (s) |
|---|---:|---|
| V2, just after its cold prompts | 2.4 % (IO stall 26.5 %) | 10.66 / 34.91 / 91.71 |
| V1 | not measured | 9.56 / 30.80 / 80.54 |
| V3 (incomplete, outside the tables), after its prime | 33–34 % | 5.90 / 19.32 / 52.57 (set a) |
| 2026-12-08 comparison, slow mode | not measured | 6.07 / 19.60 / 53.47 (median) |
| 2026-12-13 paused attempt, "fast mode" | not measured | 3.98 / 13.17 / 36.73 |

- V3 started at 98 % (White Whale's preceding run had filled the cache); the cache fell to a third during its prime.
- So the cold-prompt, prime, essay-prime and needle rows above compare White Whale with a cold-cache vLLM. Decode,
  warm repeats and the app fixture match earlier vLLM runs.
- What evicts the tables during a vLLM run was not isolated; a comparison at a stated warm cache is open
  ([report](../../benchmarks/reports/final-native-vs-vllm-20261214.md#vllm-prefill-and-the-page-cache)).

### Correctness

- **400k needles** (`needle_hash.py --seed 4102 --words 127000`, five depths): 5/5 in every run on both engines, with
  identical answers.
- **White Whale bit-exactness**, N1 = N2 on every hashed fixture: prime 6/6 = reference, C6 404k 18/18 = `A1_TURN1`,
  C1 3/3, 25k C6 2/2 = the e0–e2 reference, the 100k needle in the r68c class, single prompts, warm repeats, short
  decode, essays, the 400k needles, planning and default sets at T = 0. A third run (N3, outside the comparison)
  matched as well.
- **vLLM:** prime, 400k needles and essay primes identical across runs; every decode fixture, most single prompts and
  the T = 0 app sets differed between runs (as on 2026-12-08).
- **100k needle at 400 tokens:** White Whale spends the budget reasoning at depth 0.3 (1/2; it answers at 2,000
  tokens, r78). vLLM's answers differed between runs.

### Where vLLM still wins

1. **Planning decode at ~40–55k context** (T = 0 −4.3 %, T = 1 −5.5 % / −8.6 %, C3 aggregate −14.2 %;
   [FINDINGS.md §6](../../FINDINGS.md#6-where-vllm-still-wins-and-what-is-left)).
   - The drafters accept the same per proposed position.
   - vLLM verifies 5 drafts per step at White Whale's step time.
   - White Whale's gate cuts chains near 3 because extra rows cost it ~0.9 ms each.
2. **Tool-turn TTFT** (0.189 against 0.238 s median).
   - White Whale restores at the previous request's step end and prefills the tail; vLLM restores to the 64-token block.
   - User turns are the other way round (0.215 against 0.253 s) since own-output reuse.
3. **Burst TTFT.** vLLM serves the six prime prompts one at a time: first client 70 s against 184 s.
   - White Whale's round robin finishes all six together, 229 s sooner to the last first token in this comparison.
   - Arrival order was measured in sessions W and X (first client ~31 s, identical outputs) and not promoted
     ([session X](../../benchmarks/reports/session-x-20261213.md)).
4. **C1 404k step** (17.89 against 18.31 ms); White Whale commits 6.10 tokens per step against 5.07.
5. **Default set C1 at T = 0:** level (232.2 against 232.7 tok/s).

### Method

- **White Whale:** `white-whale:4c1fe9e` (`sha256:8ae23507…`, revision `4c1fe9e6`), booted by the harness with the 182
  `WW_*` values of the running production container as boot arguments. On top of those:
  - `WW_STEP_TIMING=1` and `WW_MOE_STATS=0` (observability);
  - GPU core dumps and the hang watchdog;
  - a fresh [prefix tier](../glossary.md#prefix-tier) per boot.

  The bench container's env held every production value unchanged, plus 16 engine defaults the harness compose passes
  explicitly.
- **vLLM:** the recipe compose `~/llm/models/dsv41-flash-exl3.yml` (sha256 `047bd9b4fa55b758…`) and image
  `dsv41-flash-1017-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b…`). The same configuration as the 2026-12-08 and
  2026-12-13 runs:
  - [TP2](../glossary.md#tp2), 512k context, `--max-num-seqs 6`, chunk 8192, fp8 KV;
  - DSpark k = 5, CPU decode experts, NVMe Engram;
  - LMCache 48 GiB RAM + 128 GiB disk; a fresh LMCache disk dir per run, deleted after it.
- **Same for both:**
  - GPUs 1 and 2 (600 W limit, no clock lock; peak 479–525 W, 48–53 °C);
  - GPU 0 running Winnow and the desktop;
  - port 8001, the same key, one warm-up request after boot, production stopped for the session.
- **Run sequence:** [`final.sh`](../../benchmarks/results/agents/final-vllm-20261214/final.sh), in this order. The fixtures
  are the 2026-12-08 ones plus the app phases.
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

### Faults

None.

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after (four boots; the host rebooted before the session) |
| GPU cores, fatal log lines, hangs, request errors | none |
| vLLM preemptions | 0 |
| White Whale MoE allocation OOM | 245 / 263 lines, all recovered (`exhausted=0`), during cold prefill (known since r70) |
| `/home` free | lowest 111 GiB |

## Engine README headline, 2026-12-14 (session V, 1017 pack)

Moved here from the [README](../../README.md) on 2026-12-16 (session cmp-1214). Kept unchanged apart from the heading levels and link paths.


The table compares production White Whale (`white-whale:4c1fe9e`) with vLLM as served by the author's own stack for
the same checkpoint, [deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000)
(session V, 2026-12-14; its [`1017-pack`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/1017-pack) state).
That stack is Diffbot's vLLM recipe plus its own tuning (Engram tables read from NVMe, LMCache RAM and disk tiers,
CPU host experts for decode), not stock vLLM. Per-run values, the method and the caveats are in [BENCHMARKS.md](../../BENCHMARKS.md).
Both ran the 1017 pack; the engine now serves the 1214 pack, not yet measured ([1214 pack note](pack-1214-2026-12-14.md)).

- Both engines ran on the same two GPUs with the same scripts and prompts, a fresh boot per run.
- Each engine ran **two runs (the user's decision, not three)**; values are the mean of the two runs.
- Terms such as TTFT, C1 / C6 and prime are defined in the [glossary](../glossary.md).

| Measure | White Whale | vLLM | Δ |
|---|---:|---:|---:|
| Cold single-prompt TTFT, 60k / 196k / 505k tokens\* | 4.75 / 14.95 / 39.47 s | 10.11 / 32.86 / 86.13 s | −53 / −55 / −54 % |
| Cold six-client 404k prime, to the last first token\* | 183.9 s | 413.1 s | −55 % |
| Warm exact-repeat TTFT, 60k / 196k / 505k | 0.077 / 0.091 / 0.119 s | 0.192 / 0.281 / 0.429 s | −60 / −68 / −72 % |
| Decode C1 / C6, 404k coding sessions | 332 / 591 tok/s | 282 / 396 tok/s | +18 / +49 % |
| 25.6k coding edits, C1 / C6 | 482 / 736 tok/s | 252 / 454 tok/s | +92 / +62 % |
| Six cached ~401k contexts restored (essays, second pass) | 0.85 s | 1.55 s | −45 % |
| 400k essays, six clients, second pass | 330 tok/s | 192 tok/s | +72 % |
| Planning C1, T = 0 / T = 1 (seed bases 1000, 20261210) | 192 / 180 / 175 tok/s | 201 / 190 / 192 tok/s | −4.3 / −5.5 / −8.6 % |
| Planning C3, T = 1, aggregate | 268 tok/s | 312 tok/s | −14 % |
| Agent turns, median TTFT: tool / user | 0.238 / 0.215 s | 0.189 / 0.253 s | +26 / −15 % |

\* vLLM's prefill ran with its [Engram tables](../glossary.md#engram) mostly out of the page cache (2.4 % cached in V2).
This session did not control that. With a third of the tables cached, vLLM's cold 505k prompt took 52.6 s
([BENCHMARKS.md](#vllm-prefill-depends-on-the-page-cache)).

Notes on the comparison:

- Both engines decode with their speculative [drafters](../glossary.md#drafter) on, as served:
  - White Whale with its production settings: DSpark drafter, code-tuned head, confidence gate, lookup drafting;
  - vLLM with the recipe's DSpark k=5.
- Tokens per step, and so tok/s, depend on what the model writes ([throughput by content class](#throughput-by-content-class)). No row here is a drafter-off number.
- Both engines retrieved 5/5 needles at ~401k tokens in every run.
- White Whale's outputs were identical across runs and to the frozen references.

Where vLLM still leads ([details](#where-vllm-still-wins)):

| Case | White Whale | vLLM | Note |
|---|---:|---:|---|
| Planning decode at ~40–55k context | Planning rows above | | |
| Tool-turn TTFT | Agent-turn row above | | |
| First client of a six-prompt burst | 184 s | 70 s | White Whale reaches the last first token 229 s sooner |
| C1 step (slightly shorter in vLLM) | 18.31 ms | 17.89 ms | White Whale commits 6.10 tokens per step, vLLM 5.07 |

## BENCHMARKS.md, 2026-12-08 comparison (r82, three runs per engine)

Moved here from [BENCHMARKS.md](../../BENCHMARKS.md) on 2026-12-14, when session V ([report](../../benchmarks/reports/final-native-vs-vllm-20261214.md)) replaced it. Kept unchanged apart from the heading levels and link paths; the "since" notes describe the state on 2026-12-13.

The current comparison of White Whale against the local vLLM recipe for the same checkpoint, on the same two GPUs,
with the same client scripts, prompts and seeds.

| | |
|---|---|
| Measured | 2026-12-08, 20:48–23:38 PST |
| White Whale image | `ds4-flash-rs:tp2-r82-20261208` (production at the time) |
| Boots | three fresh boots per engine, interleaved N1, V1, N2, V2, N3, V3 |
| Statistic | median of the three runs [min–max], unless a row says otherwise |
| Pooled rows | cold single prompts: 6 samples (2 seed sets × 3 runs); 400k-essay decode: 6 waves (2 per run); 400k needle: 15 requests (5 per run); [min–max] over the pool |
| Drafters | on for both engines, as served (White Whale production settings; vLLM DSpark k=5) |
| Production since | later images change only the rows their entries name: [CHANGELOG.md](../../CHANGELOG.md). Outputs at temperature 0 are bit-identical across them ([validation](../../benchmarks/reports/ww-env-validation-20261209.md)), except multi-turn prompts since `white-whale:a4421c3` (turn steps: a new cold schedule, [session L](../../benchmarks/reports/session-l-20261211.md)) |
| Records | [session record](../../benchmarks/reports/final-native-vs-vllm-20261209.md) · [raw data](../../benchmarks/results/agents/final-vllm-20261209/) · [older numbers](../../docs/notes/benchmark-history.md) |

Rows that changed since:
- the six-edit cold wave (12.4 → 3.4 s with `WW_PREFIX_SHARE=1`, [session G](../../benchmarks/reports/session-g-20261211.md); 3.5 → 2.6 s with `WW_PREFIX_SHARE_EXTENT=step`, [session W](../../benchmarks/reports/session-w-20261213.md));
- the C6 decode rows' first warm wave after a cold prime (+6.2 %, 511 → 543 tok/s, means of two and three boots, all six snapshots restored from RAM since `WW_PREFIX_EVICT=chain`, [session X](../../benchmarks/reports/session-x-20261213.md); not measured back to back with vLLM);
- the essays' second pass, six cached ~401k contexts restored (2.5–2.9 → 0.82 s with `WW_PREFIX_RESTORE_ASYNC=1` and `WW_TOKENIZER=fast`, [session Y](../../benchmarks/reports/session-y-20261213.md); not measured back to back with vLLM);
- the planning-set section below (measured 2026-12-10);
- its agent-turn TTFT ([session L](../../benchmarks/reports/session-l-20261211.md), 2026-12-11).

**Summary.** White Whale is faster on every wall-clock measure of this suite (cold or long-running agent workloads; the 2026-12-10 app-fixture reference at ~40–55k context is the exception, see the last vLLM-wins bullet):

- single cold prompts: 1.29–1.32x;
- the six-client 404k prime, to the last first token: 1.49x;
- exact-repeat TTFT: 3.5–4.2x;
- decode at 404k: C1 1.19x, C6 1.34x;
- 25k coding edits: 1.6–1.9x;
- short coding decode: 1.6–1.7x;
- 400k essays: 1.7x (vLLM's second pass) and 2.3x (its first pass).

vLLM still wins on these:

- mean and first-client TTFT of a six-prompt burst, because it serves prompts one at a time;
- restoring six cached 400k prompts;
- the first wave of six concurrent prompts that share a 25k prefix in this comparison (2.67 s against 12.36 s; since 2026-12-13 White Whale takes 2.63 s, below vLLM's 2.66–3.17 s, measured on another day: §2 below);
- its own best per-prompt prefill samples;
- a slightly shorter C1 step and more tokens per C6 step;
- the slowest client's first token in the first decode wave of the 400k essays (4.0–4.5 s against 5.4–6.0 s);
- the 100k needle at a 400-token budget (2/2 in two of three runs against 1/2).
- app-fixture decode at ~40–55k context, planning text above all (T = 1 +12–17 %, C3 aggregate +27 %;
  [planning set vs vLLM](#planning-set-white-whale-vs-vllm-same-drafter), measured 2026-12-10).

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's gated outputs were bit-identical across
runs and matched the A1/e0–e2/r68c reference classes. Neither engine faulted: Xid count 519 before and after, six boots.

### Results

Rates are aggregate tokens/s. "Native" means White Whale.

#### Prefill

| Metric | White Whale | vLLM | Ratio | Winner |
|---|---:|---:|---:|---|
| Cold TTFT, 60k prompt (s; 2 seeds × 3 runs) | **4.61** [4.55–4.91] | 6.07 [4.40–8.42] | 1.32x | White Whale |
| Cold prefill rate, 60k (tok/s) | **13,034** [12,259–13,187] | 9,890 [7,132–13,678] | 1.32x | White Whale |
| Cold TTFT, 196k prompt (s) | **15.15** [14.60–15.68] | 19.60 [14.08–20.01] | 1.29x | White Whale |
| Cold prefill rate, 196k (tok/s) | **12,921** [12,480–13,407] | 9,987 [9,782–13,898] | 1.29x | White Whale |
| Cold TTFT, 505k prompt (s) | **41.45** [39.29–42.54] | 53.47 [37.72–54.45] | 1.29x | White Whale |
| Cold prefill rate, 505k (tok/s) | **12,192** [11,878–12,851] | 9,447 [9,274–13,396] | 1.29x | White Whale |
| Six-client 404k cold prime: last first token (s) | **181.2** [181.0–183.6] | 269.1 [266.5–404.6] | 1.49x | White Whale |
| Prime aggregate prefill rate (tok/s, 6 × 404k) | **13,378** [13,204–13,392] | 9,007 [5,990–9,096] | 1.49x | White Whale |
| Second cold 6 × 404k prefill on the same boot (C6 warm-up wave, last first token, s) | **181.0** [180.3–189.5] | 270.6 [267.1–414.5] | 1.50x | White Whale |
| 400k essays, cold prime of six ~401k contexts (s) | **180.6** [180.2–180.7] | 252.7 [170.6–255.0] | 1.40x | White Whale |
| 400k needle request (~401k cold prompt + answer, s per request) | **31.5** [30.6–34.1] | 43.3 [29.2–44.1] | 1.37x | White Whale |

#### Time to first token

| Metric | White Whale | vLLM | Ratio | Winner |
|---|---:|---:|---:|---|
| Warm exact-repeat TTFT, 60k (s) | **0.052** [0.052–0.052] | 0.186 [0.185–0.189] | 3.6x | White Whale |
| Warm exact-repeat TTFT, 196k (s) | **0.079** [0.077–0.081] | 0.275 [0.263–0.298] | 3.5x | White Whale |
| Warm exact-repeat TTFT, 505k (s) | **0.103** [0.102–0.104] | 0.431 [0.400–0.521] | 4.2x | White Whale |
| Prime burst (6 × 404k): mean per-client TTFT (s) | 181.0 [180.9–183.4] | **159.1** [157.2–235.3] | 0.88x | vLLM |
| Prime burst: first client's TTFT (s) | 180.3 [180.2–182.8] | **49.1** [48.7–67.5] | 0.27x | vLLM |
| First decode wave after the prime: C6 404k first token, slowest client (s) | **1.20** [1.18–1.62] | 1.85 [1.84–2.13] | 1.5x | White Whale |
| C1 404k first token (s) | **0.13** [0.13–0.14] | 0.43 [0.42–0.43] | 3.2x | White Whale |
| Short coding edit C1 first token (s) | **0.06** [0.06–0.07] | 0.21 [0.21–0.22] | 3.2x | White Whale |
| Six concurrent cold 25.6k edits sharing a prefix: slowest first token (s) | 12.36 [12.35–12.39] | **2.67** [2.66–3.17] | 0.22x | vLLM |
| 400k essays second pass: restore six cached ~401k contexts (s) | 2.6 [2.5–3.0] | **1.5** [1.4–1.5] | 0.56x | vLLM |

#### Decode

| Metric | White Whale | vLLM | Ratio | Winner |
|---|---:|---:|---:|---|
| C1, one 404k coding session (tok/s, mean of waves 1–2) | **331.2** [330.8–331.8] | 278.5 [263.4–280.5] | 1.19x | White Whale |
| C1 404k step (ms) | 18.68 [18.64–18.70] | **18.32** [18.15–19.16] | 0.98x | vLLM |
| C1 404k tokens per step | **6.19** [6.19–6.19] | 5.11 [5.05–5.12] | 1.21x | White Whale |
| C6, six 404k coding sessions (tok/s, mean of waves 1–2) | **525.9** [520.7–532.2] | 392.1 [387.8–400.1] | 1.34x | White Whale |
| C6 404k step, from client spans (ms) | **52.8** [52.1–53.3] | 73.4 [71.8–73.6] | 1.39x | White Whale |
| C6 404k tokens per step per sequence | 4.62 [4.62–4.63] | **4.79** [4.75–4.82] | 0.96x | vLLM |
| C6 404k White Whale forward time per step (ms, step timer) | 40.39 [40.01–41.99] | n/a | | |
| 25.6k coding edits, C6 (tok/s, measured wave) | **733.4** [726.6–746.1] | 447.2 [439.2–457.8] | 1.64x | White Whale |
| 25.6k coding edits, C1 (tok/s, measured wave) | **476.0** [470.3–476.4] | 252.3 [251.3–269.2] | 1.89x | White Whale |
| Warm short coding decode, 1 client (tok/s, median of 6 waves) | **430.5** [429.5–434.4] | 252.0 [251.3–258.0] | 1.71x | White Whale |
| Warm short coding decode, 4 clients | **763.7** [757.7–767.8] | 450.4 [449.3–459.3] | 1.70x | White Whale |
| Warm short coding decode, 6 clients | **777.7** [768.2–779.1] | 495.4 [482.5–504.4] | 1.57x | White Whale |
| 400k essays, six clients, first pass (tok/s, both waves) | **306.2** [284.2–318.0] | 132.1 [101.6–166.1] | 2.32x | White Whale |
| 400k essays, six clients, second pass (tok/s, both waves) | **325.6** [320.9–328.3] | 193.7 [186.0–204.2] | 1.68x | White Whale |
| Boot to serving (s) | **94** [79–99] | 323 [319–334] | 3.4x | White Whale |

**How to read the ratios:**

- Higher-is-better rows: White Whale ÷ vLLM.
- Time rows: vLLM ÷ White Whale, so a value above 1 means White Whale is faster.
- The "first pass" essay row includes vLLM's first-use kernel compilation for the new shapes. The harness README says to
  run vLLM's long-context fixture twice and compare the later pass, so the second-pass row is the fair decode
  comparison. White Whale's two passes differ by 6 %.

#### Throughput by content class

Speculative decoding makes tokens per step, and so tok/s, depend on what the model writes. The headline C1 and C6
rows above decode **code**: a fresh coding ask on top of frozen 404k histories (`tools/long_decode.py`; the C1 prompt
shares nothing with the reply, so the learned drafter does all the drafting). Reasoning and prose draft far worse.

| Content | Proposed / accepted drafts per step | Source |
|---|---|---|
| C1 404k coding | 7.35 / 5.39 per round (learned), 6.35 tokens per batch step | [speculation study](../../docs/notes/speculation-acceptance-study-2026-12-07.md) §1.1, r71 |
| C6 404k coding | 5.12 / 4.13 (learned) | same |
| 25k C6 code edits | learned 3.39 / 2.39; lookup 48.2 / 39.1 per lookup round | same |
| 400k C6 essays (prose) | 1.14 / 0.81 (learned); vLLM's DSpark k=5 lands 1.32 of 5 per draft on the same fixture | same; [vLLM gap report](../../benchmarks/reports/vllm-gap-coding-20261205.md) |

- In the decode table, six-client essays run at 306.2–325.6 tok/s against 525.9 for six-client coding (the essay
  fixture differs in prompts, context and output length, so the ratio is not the drafter alone).
- Loosening the gate does not fix prose: at ~400k ×6 essays, gate 0.2/0.1 and 0.1/0 lost 8 % and 33 % against 0.4/0.1
  ([ledger](../../benchmarks/experiment-ledger.md), "Draft confidence gate at ~400k ×6 essays"). The released drafter head is
  no better on prose (+0.01–0.02 tokens). The drafter attends to a 128-position window of target features (study §2).

- From 2026-12-10 to 2026-12-11 production injected the terse reasoning style (`WW_THINK_STYLE=terse`, [API.md](../../API.md#reasoning-style); `none` again since 2026-12-11, user decision).
  Paired planning-set runs at T = 1 (two seed bases, P T P T) show no effect on thinking tokens or tok/s beyond
  draw-to-draw noise ([ledger](../../benchmarks/experiment-ledger.md), "Think-style verification"):
  - thinking tokens per task: plain 20.4k / 12.0k, terse 10.8k / 18.1k;
  - tok/s: 167.3 / 160.5 against 189.7 / 166.1;
  - Session E's 22.8k → 10.8k and 182 tok/s were one seeded draw; its quality rows (GSM8K 96.5 % (−1),
    HumanEval 98.2 % (+1.9), needles 5/5) are single runs ([session E](../../benchmarks/reports/session-e-20261210.md));
  - the tables here and the harness identity runs are style-off.

**Live probes, 2026-12-09 (observations, not a benchmark).** Engine-log `speculative source=learned rounds proposed
accepted` lines from production during a live omp session (LiteLLM deepseek route, thinking auto), plus 400-token
probe requests sent concurrently with that session. One sample each; the log lines were not archived:

| Probe | Accepted drafts per step |
|---|---:|
| Tight code file | 5.7 |
| Planning text, thinking on | 1.33 |
| Planning text, thinking off | 1.71 |
| Prose essay | 0.57 |
| Long thinking request in the omp session (~50k context) | ~1.07, at ~130 tok/s C1 with a ~15 ms step |

- The step time was normal at ~50k context; the low rate came from the drafts.
- Temperature is not the cause: the same code request at T=0 and T=1 accepted 169 of 189 and 170 of 181 proposed drafts.
- The next optimisation round targets app-building agent sessions (planning, thinking and code): the
  [app-building fixture](../../benchmarks/harness/README.md#app-phase-app-building-agent-fixture) as the baseline, a
  [lookup A/B](../../benchmarks/harness/plans/app-lookup-ab.md) and a
  [low-confidence tree speculation plan](../../docs/notes/tree-speculation-lowconf-2026-12-09.md).

#### Planning set: White Whale vs vLLM (same drafter)

The app fixture (`tools/app_build.py`, v2 defaults: ~40k history, 8,192 tokens and 4 tool round trips per turn) on
both engines, C1 unless noted.

- **Sources:** [report](../../benchmarks/reports/vllm-planning-reference-20261211.md), 2026-12-10, one vLLM
  boot via [`vllm_reference.sh`](../../benchmarks/harness/vllm_reference.sh); White Whale numbers from the
  [planning set](../../benchmarks/reports/app-planning-20261210.md), [session C](../../benchmarks/reports/session-c-20261210.md),
  [session G](../../benchmarks/reports/session-g-20261211.md) and the ledger's "Think-style verification".
- **vLLM:** DSpark k = 5 with the checkpoint's **released** head; it always proposes 5.
- **White Whale production:** the **code** head (Diffbot's fine-tune of the released head) behind its confidence gate
  (width 9 solo, 7 multi).

| Arm | White Whale tok/s | vLLM tok/s | Accepted drafts per step: White Whale (proposed) / vLLM (of 5) |
|---|---:|---:|---|
| Planning, T = 0 | 197.2 | 203.5 | 2.23 (3.25) / 2.51 |
| Planning, T = 1 (seed bases 1000, 20261210) | 160.7 / 167.3 | 188.2 / 187.7 | 1.70 (2.79), 1.82 (2.92) / 2.17, 2.19 |
| Default (code) set, T = 0 | 217.8 | 238.5 | 2.98 (4.14) / 3.16 |
| Default set, T = 1 (seed base 20261210) | 218.2 | 220.3 | 2.90 (4.22) / 2.82 |
| Planning C3, T = 1, aggregate (per client) | 239.4–240.1 (88–94) | 305.5 (113–116) | 1.61 (2.43) / 2.19 |
| Six cold 25.6k edits: slowest first token s | 3.4 | 3.1 | — |

- **Agent-turn TTFT** (T = 1, seed bases 20261210 / 1000, production since [session L](../../benchmarks/reports/session-l-20261211.md):
  the recorded planning chains re-sent in order):

  | Requests | White Whale | vLLM |
  |---|---|---|
  | All, mean | 0.74 / 0.49 s (session J's production: 1.18 / 1.10 s) | 0.219 / 0.205 s (its own texts) |
  | `tool` turns, median | **0.22 / 0.24 s** | – |
  | `user` turns, median | 1.44 / 0.58 s | 0.18–0.27 s |

  vLLM reuses the KV blocks its decode wrote, so its user turns recompute only the new message. White Whale restores
  only snapshots that equal a cold prefill, so in this table a user turn still recomputes the previous output.
- **Since 2026-12-12 ([session S](../../benchmarks/reports/session-s-20261213.md)): user turns 0.24 / 0.25 s median.**
  `WW_IDLE_OWN_OUTPUT=1` prefills the next turn (prompt + the engine's own output) at idle on the cold step rule, so the
  user turn restores past the previous output (restored = cold).
  - Closed-loop planning halves, greedy, 2 s user think time, client re-sends the reasoning: matched user-turn median
    1.041 / 1.202 s → **0.236 / 0.249 s** (vLLM 0.18–0.27 s).
  - Session R measured the same replay at T = 1: 0.21–0.27 s in 9 of 10 runs.
  - Clients that drop the reasoning (Codex-like) keep the old numbers: no replay, no wait.
- **Since 2026-12-12 ([session Q](../../benchmarks/reports/session-q-20261212.md)):** `WW_SPEC_VERIFY_SPLIT=64` makes the
  T = 1 step 0.32–0.40 ms shorter on identical text: planning T = 1 +2.0 to +2.5 % (seed bases 1000 / 20261210: 160.9 →
  164.5 and 159.4 → 163.0 tok/s on one boot with turn steps on). The table above predates it.
- **Since 2026-12-12 ([session U](../../benchmarks/reports/session-u-20261213.md)):** `WW_PDL=1` (programmatic dependent
  launch on the decode chains) makes the planning T = 1 step a further ~0.30 ms shorter on identical text: +1.83 to
  +1.91 % against the average of the neighbouring controls, C P C P C on one boot.
  - Seed base 1000: controls 165.0–166.1, PDL 168.5 / 169.2 tok/s.
  - Seed base 20261210: controls 163.6–163.8, PDL 166.7 / 166.8 tok/s.
  - vLLM: 188.2 / 187.7 tok/s (table above), so vLLM is now ~11–13 % faster at planning T = 1 (12–17 % before).
- vLLM's per-position acceptance on planning at T = 1 is 0.79 / 0.56 / 0.39 / 0.26 / 0.18. Cut at White Whale's
  ~2.9 proposed, that is ~1.7 accepted, what White Whale gets: the drafters are equal per proposed position.
- The gap is chain length at equal step time: vLLM verifies 6 rows in 16.9–17.4 ms, White Whale's solo step is
  16.6–17.6 ms with ~4 rows, and longer chains cost it ~0.9 ms per extra row (B2 trace boot).
- Texts, sampler, rng and thinking enablement differ (vLLM: `chat_template_kwargs` thinking + `high`); greedy texts
  differ too, so this is a speed comparison, not same-text.

#### Per-run values

| Metric | N1 | N2 | N3 | V1 | V2 | V3 |
|---|---:|---:|---:|---:|---:|---:|
| Prime, last first token (s) | 181.0 | 183.6 | 181.2 | 269.1 | 404.6 | 266.5 |
| Prime, mean TTFT (s) | 180.9 | 183.4 | 181.0 | 159.1 | 235.3 | 157.2 |
| C6 404k waves 0 / 1 / 2 (tok/s) | 496 / 512 / 540 | 487 / 490 / 552 | 462 / 511 / 554 | 20 / 374 / 402 | 13 / 375 / 425 | 20 / 376 / 408 |
| C6 first token, wave 1 (s) | 1.20 | 1.62 | 1.18 | 2.13 | 1.85 | 1.84 |
| C6 step / forward (ms) | 52.8 / 40.0 | 53.3 / 40.4 | 52.1 / 42.0 | 73.4 | 71.9 | 73.6 |
| C1 404k waves 0 / 1 / 2 (tok/s) | 330 / 330 / 331 | 324 / 331 / 332 | 319 / 331 / 332 | 268 / 274 / 283 | 258 / 276 / 250 | 273 / 275 / 286 |
| C1 step (ms) | 18.70 | 18.64 | 18.68 | 18.32 | 19.16 | 18.15 |
| 25k C6 / C1, measured wave (tok/s) | 746 / 476 | 733 / 476 | 727 / 470 | 458 / 251 | 439 / 252 | 447 / 269 |
| Short decode C1 / C4 / C6, median (tok/s) | 430 / 764 / 778 | 434 / 768 / 779 | 430 / 758 / 768 | 258 / 449 / 495 | 251 / 459 / 504 | 252 / 450 / 483 |
| Cold 60k / 196k / 505k, seed set a (s) | 4.61 / 14.85 / 40.03 | 4.56 / 14.60 / 39.29 | 4.55 / 14.86 / 41.90 | 6.11 / 20.01 / 54.45 | 8.42 / 19.54 / 43.76 | 6.03 / 19.62 / 53.49 |
| Cold 60k / 196k / 505k, seed set b (s) | 4.88 / 15.44 / 42.54 | 4.62 / 15.67 / 41.42 | 4.91 / 15.68 / 41.47 | 6.35 / 19.89 / 54.22 | 4.40 / 14.08 / 37.72 | 5.98 / 19.58 / 53.45 |
| Warm repeat 60k / 196k / 505k (s) | 0.052 / 0.077 / 0.103 | 0.052 / 0.081 / 0.104 | 0.052 / 0.079 / 0.102 | 0.186 / 0.275 / 0.400 | 0.189 / 0.298 / 0.521 | 0.185 / 0.263 / 0.431 |
| Essays pass 1: prime (s); waves (tok/s) | 180.2; 292 / 318 | 180.6; 303 / 318 | 180.7; 284 / 309 | 255.0; 106 / 159 | 170.6; 106 / 166 | 252.7; 102 / 158 |
| Essays pass 2: prime (s); waves (tok/s) | 2.5; 325 / 328 | 3.0; 324 / 327 | 2.6; 321 / 328 | 1.4; 199 / 191 | 1.5; 204 / 196 | 1.5; 186 / 189 |
| 400k needles: hits; s per request | 5/5; 30.6–34.1 | 5/5; 31.3–31.7 | 5/5; 30.8–32.1 | 5/5; 43.1–44.0 | 5/5; 29.2–29.8 | 5/5; 43.2–44.1 |
| Boot to serving (s) | 79 | 99 | 94 | 323 | 319 | 334 |

#### Run-to-run spread

Spread here is (max − min) ÷ median over the three runs.

**White Whale** varies by at most a few percent:

| Measure | Spread |
|---|---:|
| Prime | 1.4 % |
| C1 tok/s and step time | 0.3 % |
| C6 tok/s | 2.2 % |
| C6 forward time | 5 % (N3 42.0 ms against 40.0–40.4) |
| 25k C6 | 2.7 % |
| Short decode | 1–1.4 % |
| Single cold prompts (two seed sets) | 7–8 % |

**vLLM** is stable on decode but bimodal on prefill:

| Measure | Spread |
|---|---:|
| C6 | 3 % |
| C1 | 6 % |
| 25k C6 | 4 % |
| Short decode C6 | 4 % |

Prefill is bimodal: per-prompt rates were either ~9.3–10.0k tok/s or ~11.5–13.9k tok/s, with one sample between them
(V2 60k seed set a: 7,132 tok/s, 8.42 s).

- Runs V1 and V3 stayed in the slow mode throughout.
- V2 had the slowest prime (404.6 s; 67 s per prompt) but the fastest single prompts (seed set b: 4.40 / 14.08 / 37.72 s)
  and needles (29.4 s against 43.3 s).
- Resulting spreads: single prompts 30–66 % (60k: (8.42 − 4.40) ÷ 6.07) and the prime 51 %.
- These rows had no prefix-cache hits; the vLLM counters were unchanged across them.
- The cause was not isolated. Candidates are the NVMe Engram gather and page-cache state, and the CPU-expert pools.

The medians use every sample, so the fast mode does not move them.

### Correctness

- **400k needles** (`needle_hash.py --seed 4102 --words 127000`, five depths, ~401k tokens each, 400-token answers):
  **5/5 in every run on both engines**, with identical answers.
- **White Whale bit-exactness.** Every gated fixture was identical across N1–N3 and equal to its frozen reference:
  - prime outputs: 6/6 = reference, in all three runs;
  - C6 404k: 18/18 rows = the A1 hashes;
  - C1 404k: 3/3 = A1;
  - 25k C6: 2/2 waves = the e0-e2 reference;
  - 100k needle: the r68c class, depth 0.3 empty at the 400-token limit and depth 0.95 found;
  - single cold prompts and warm repeats: identical across runs, each warm repeat identical to its cold answer;
  - short decode at C1/C4/C6, 25k C1, the 400k needles.

  The **400k essays** were not bit-stable across boots. Within a boot, pass 1 and pass 2 were identical. Across boots
  there were two output classes, both seen in earlier rounds:
  - N1 = N3;
  - N2 differs in clients 3 and 4 of wave 0 and client 3 of wave 1, and equals r82's X6 class (`f2a1, 2e08 | 1263`).

  The essay contexts are six concurrent cold 401k prompts. Their prefilled KV evidently depends on boot-to-boot timing,
  as the cold-prefix class effect does (item 6 of the retired TODO, "Trace the first numerical difference in cold-prefix
  reuse"; `git show 57a1834:TODO.md`). The essays are not a gate fixture, and retrieval was unaffected.
- **vLLM output stability.** These outputs were identical across V1–V3:
  - the prime outputs (128 tokens);
  - the 400k needle answers;
  - four of the six single cold prompts.

  These differed:
  - every decode fixture (C6, C1, 25k, short decode, essays), from run to run and from wave to wave;
  - some warm repeats, from their cold answer.

  The recipe runs an FP8 all-reduce and probabilistic draft sampling; which of these, or batch-dependent kernels,
  causes the drift was not isolated. vLLM returns reasoning in `reasoning`, which `needle_hash.py` does not read,
  so vLLM's needle rows hash content only.
- **100k needles at a 400-token budget:**
  - vLLM answered both depths (2/2) in V1 and V2; in V3 it spent the whole budget reasoning at depth 0.95
    (`ok=false`, `finish=length`, 1/2);
  - White Whale spends the whole budget reasoning at depth 0.3 (`finish=length`, 1/2). This is the unchanged r68c
    behaviour; it answers at 2,000 tokens (r78).

### Where vLLM still wins

1. **Burst TTFT.**
   - vLLM finishes the six prime prompts one at a time: the first client gets a token at 49 s against 180 s, and the
     mean is 159 s against 181 s.
   - White Whale's round-robin prefill finishes all six together and reaches the last first token 88 s sooner.
   - FCFS ordering was measured in r81/r82 (arrival v2/v3): it cut mean TTFT by ~41 % but cost the first decode wave
     5–16 %, so it was not promoted.
   - [Session W](../../benchmarks/reports/session-w-20261213.md) (2026-12-13) measured FCFS with burst-aware eviction
     (`WW_PROMPT_ORDER=arrival:short=32768`, `WW_PREFIX_EVICT=burst`): first / mean / last client 30.9 / 107.0 / 183.0 s
     against rr's 180.0 / 180.7 / 180.9 s and vLLM's 49.1 / 159.1 / 269.1 s, identical outputs. The first warm decode
     wave still lost 3.9 % (plain FCFS 9.2 %), so it is not promoted; production stays round robin.
   - [Session X](../../benchmarks/reports/session-x-20261213.md) (2026-12-13) measured FCFS with `WW_PREFIX_EVICT=chain`
     (production since then): first / mean / last client 31.9 / 108.7 / 186.4 s (two boots), identical outputs, and the
     first warm wave within 1.9 % of round robin (all six snapshots restored from RAM). Still not promoted: on a
     six-client closed-loop agent run the median user turn rose from 1.71 to 2.29 / 2.42 s, and the worst short turn
     behind a long prompt reached 1.34 × round robin's.
2. **Concurrent prompts with a shared prefix.**
   - Six simultaneous cold 25.6k edits of the same file reach their first tokens in 2.7 s on vLLM against 12.4 s on
     White Whale. vLLM's counters show 332,800 of 358,750 prompt tokens served from its prefix cache in that phase:
     it computes the shared prefix once.
   - White Whale prefilled each of the six copies; its prefix tier only helped the later waves.
   - Since 2026-12-11 (`WW_PREFIX_SHARE=1`, [session G](../../benchmarks/reports/session-g-20261211.md)) it computes the
     shared prefix once too: 3.47 / 3.42 s against 12.33 / 12.40 s, 31,020 instead of 153,900 rows, outputs
     unchanged. vLLM's 2.7 s is still ahead.
   - Since 2026-12-13 (`WW_PREFIX_SHARE_EXTENT=step`, [session W](../../benchmarks/reports/session-w-20261213.md)) the
     followers restore at the prompts' common `last_prefix` (25,600) instead of the last full chunk (24,576): 2.63 /
     2.63 s against 3.46 / 3.54 s on the same boot, outputs equal to cold prefill. That is below vLLM's 2.66–3.17 s in
     this comparison; the two were not measured back to back.
3. **Restoring cached long contexts.** The essays' second pass brought back six ~401k contexts in 1.5 s on vLLM
   (GPU prefix cache) against 2.6 s on White Whale (RAM prefix tier).
   - [Session X](../../benchmarks/reports/session-x-20261213.md) measured 2.5–2.6 s with three of the six snapshots in RAM
     and 3.7 s with one; each disk restore takes 0.39–0.57 s on the scheduler thread, a RAM restore ~1 ms.
   - Since 2026-12-13 (`WW_PREFIX_RESTORE_ASYNC=1`, `WW_TOKENIZER=fast`, XXH3 snapshot checksums,
     [session Y](../../benchmarks/reports/session-y-20261213.md)) the disk reads run in parallel from queue time (0.13–0.18 s
     each) and preparation takes ~15 ms: **0.82 s**, below vLLM's 1.5 s in this comparison; the two were not measured
     back to back.
4. **Peak per-prompt prefill rate.**
   - vLLM's fast-mode samples (13.4–13.9k tok/s; 505k in 37.7 s) beat White Whale's best single prompts (12.9–13.4k
     tok/s; 505k in 39.3 s).
   - The fast mode is intermittent; the median vLLM rate is 9.4–10.0k tok/s.
5. **Per-step numbers.**
   - At C1, vLLM's step is 2 % shorter (18.32 against 18.68 ms). White Whale still decodes 19 % faster because it
     commits 6.19 tokens per step against 5.11.
   - At C6, vLLM commits slightly more tokens per step (4.79 against 4.62), but its step is 39 % longer.
6. **First tokens of the 400k essay decode waves.** In pass 1, wave 0 (the first decode wave after the cold prime), the
   slowest client got its first token after 4.0–4.5 s on vLLM against 5.4–6.0 s on White Whale; wave 1 was closer
   (3.95–4.15 against 4.32–4.34 s).
7. **100k needle at 400 tokens:** vLLM 2/2, 2/2, 1/2 against White Whale's 1/2 in every run; see Correctness.
8. **App-fixture decode at ~40–55k (planning and default sets, 2026-12-10;
   [planning set vs vLLM](#planning-set-white-whale-vs-vllm-same-drafter)).**
   - vLLM decodes planning text 3 % faster at T = 0, 12–17 % faster at T = 1 and 27 % faster in aggregate at C3.
   - It decodes the default set 9.5 % faster at T = 0 (flat at T = 1).
   - Drafter quality per proposed position is the same. vLLM verifies all 5 drafts per step at White Whale's step
     time, while White Whale's gate cuts chains at ~3 because extra rows cost it ~0.9 ms each.
   - The six-edit cold wave is now 3.1 s on vLLM against 3.4 s (this run; 2.7 s in the final comparison).

### Method

**White Whale:**

- Image `ds4-flash-rs:tp2-r82-20261208` (`sha256:715d3ba388518043ca0c9e583dd16b45fd441cc234ab93676606bb8748cd05aa`,
  revision `19c0529`), the production image (`latest`) at the time.
- The later production images are listed in [CHANGELOG.md](../../CHANGELOG.md). They are bit-identical to it at temperature 0
  with `WW_THINK_STYLE=none` (production runs `none` since 2026-12-11)
  ([app baseline](../../benchmarks/reports/app-baseline-20261209.md), [validation](../../benchmarks/reports/ww-env-validation-20261209.md),
  [direct-API validation](../../benchmarks/reports/direct-api-validation-20261209.md), [rename switch](../../benchmarks/reports/rename-switch-20261209.md)).
- Booted by the harness (`benchmarks/harness/lib.sh` `server_up`) with `benchmarks/harness/production.env` at harness
  checkout `627e0f7`.
  - The r82 image predates the `WW_*` rename and reads the names with the legacy `DS4_` prefix, so that file (and
    the run) used them. The current image reads the `WW_*` equivalents, which are the names used below.
  - The file holds the same settings as the live production container (then `dsv41-flash-rust`, now `white-whale`).
  - The benchmark container adds the engine defaults `WW_ADAPTIVE_DRAFT_BUDGET=0`, `WW_MOE_CUDA_GRAPH=0` and
    `WW_PEER_REDUCE=1`.
- Two observability flags were added, as in every r77–r82 bracket, as run: `DS4_STEP_TIMING=1` (host clock only; now `WW_STEP_TIMING`) and `DS4_MOE_STATS=0` (now `WW_MOE_STATS`). <!-- ww-env: legacy -->
- A fresh, empty prefix tier per boot.
- GPU core dumps and the hang watchdog were armed.
- Harness checkout `627e0f7`.

**vLLM:**

- The `dsv41-flash-exl3` production compose file (`~/llm/models/dsv41-flash-exl3.yml`, sha256 `047bd9b4fa55b758…`,
  generated by the workstation's rotation tool, [workstation](../../docs/workstation.md)).
- Image `dsv41-flash-1017-exl3-3bpw-sm120-lmcache`
  (`sha256:3689a42b8a151bf85d72d03b733ec6f353dba5936ff2558b577687c4f5908aa0`), built on vLLM nightly `5555a2d8` with the
  recipe's patch series, the vllm-exl3 plugin, sm_120 kernels and LMCache 0.5.7.
- Recipe pack `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` at HF commit `6110453` (recipe revision b98e,
  2026-11-14); weights at `451f7dc`.
- Serving configuration:
  - TP2, 512k context, `--max-num-seqs 6`, chunk 8192;
  - fp8 KV, 11 GiB per GPU;
  - DSpark k=5;
  - CPU decode experts, NVMe Engram;
  - LMCache with a 48 GiB RAM tier and a 128 GiB disk tier.
- Each boot got a fresh, empty LMCache disk directory (`DSV41_LMCACHE_DIR=/root/.cache/lmcache-final-<run>`), deleted
  after the run (19 GiB each).
- The on-disk TileLang/Triton JIT caches persisted, as they do in production.

**Same for both:**

- GPUs 1 and 2 (RTX PRO 6000 Blackwell, 600 W limit, no clock lock). GPU 0 (RTX 5080) was not used by either engine; it
  ran the Winnow decision model (~9.9 GiB) and desktop processes. LiteLLM, SearXNG and other unrelated containers were up
  (`<run>.ambient`).
- Port 8001 with the same API key.
- One short warm-up chat request after boot. White Whale additionally runs its own boot-time warm-up (`WW_WARMUP=1`,
  `WW_WARMUP_DECODE=1`; included in its boot time); vLLM compiles remaining kernels on first use.
- The production service was stopped for the whole session and restored after it.

**Ambient state**, recorded before each boot (`<run>.ambient`) and every 5 s during the run (`<run>.smi.csv`):

- power limit 600 W on both GPUs;
- idle temperature 27–36 °C;
- peak 49–55 °C during the runs;
- peak power 438–558 W, never at the limit;
- median SM clock under load 2,737–2,760 MHz for White Whale and 2,812–2,827 MHz for vLLM (busy samples above 200 W).

**Interleaving:** N1 20:48, V1 21:10, N2 21:44, V2 22:06, N3 22:42, V3 23:04 (PST, 2026-12-08). Each run was a full
boot through teardown: ~21 min for White Whale, ~35 min for vLLM.

**Run sequence.** Every run executed `benchmarks/results/agents/final-vllm-20261209/final.sh <run> <engine>`.

| # | Phase | Command and notes |
|---|---|---|
| 1 | Warm-up | `POST /v1/chat/completions`, 64 tokens. |
| 2 | Prime | `tools/six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1`: six cold 404k coding prompts. vLLM adds `--baseline`, client timing only. |
| 3 | C6 404k | `tools/long_decode.py --histories benchmarks/results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2`. Wave 0 is a second cold 6 × 404k prefill; waves 1–2 are measured. vLLM adds `--external`. |
| 4 | C1 404k | The same command with `--clients 1`. |
| 5 | 25k edits | `benchmarks/harness/decode.sh` with `SERVER=external CLIENTS="6 1" WAVES=2 VARY=7`: `tools/edit_scaling.py`, 25,625-token prompts, wave 0 warm-up. |
| 6 | 100k needles | `needle_hash.py --seed 3901 --words 32000 --depths 0.3,0.95`. |
| 7 | Single prompts | `tools/cold_prefill.py --timing-only`, one request each: warm-up `5000,602047`; seed set a `19000,602041 62000,602042 160000,602043` cold; set a again as exact repeats (White Whale adds `--expect-cache-hit`); set b `19000,5817 62000,5818 160000,5819` cold. vLLM adds `--no-metrics`. |
| 8 | Short decode | `decode.sh` with `SERVER=external CLIENTS="1 4 6" WAVES=7 VARY=7`, the Dec 4 short decode: first wave warm-up, six measured. |
| 9 | 400k essays | `benchmarks/harness/long_ctx.sh` with `SERVER=external WORDS=127000 WAVES=2`, run twice (`-400k`, `-400k2`; same seed, so the second pass restores the contexts from cache). |
| 10 | 400k needles | `needle_hash.py --seed 4102 --words 127000`. |

**Metric definitions:**

- Prefill rate is prompt tokens ÷ TTFT.
- C1 step time is the decode span ÷ engine steps per wave. White Whale's steps come from `/metrics` `batch_steps`. For
  vLLM they are DSpark drafts per sequence (`vllm:spec_decode_num_drafts_total` ÷ clients ÷ waves).
- C6 step time uses the same span method; White Whale's denominator is `multi_decode_steps`.
- White Whale's `forward_ms` comes from its step timer.
- vLLM tokenizes the six prime prompts to 403,974 tokens against White Whale's 404,000: its chat template renders 26
  fewer tokens. This made the prime client's exact-length check fail once per vLLM run without affecting the timing.
  The single-prompt token counts were identical on both engines.

### Faults

None.

| Check | Result |
|---|---|
| Kernel Xid count | 519 before and after (six boots) |
| GPU cores | none |
| Fatal log lines | none |
| Hangs | none |
| Request errors | none |
| vLLM preemptions (C6, C1) | 0 |
| White Whale MoE allocation OOM | 34 / 27 / 29 lines, all `recovery=retry`, none `exhausted`, during cold prefill (known since r70) |
| Requests through LiteLLM during the session | none logged |

### How the engine got here

White Whale went from about 220 tok/s (C1, measured on the r68c image on 2026-12-05/06; the ledger's first C1 404k
measurements) and 276–303 tok/s (C6) to the numbers above in rounds r68c–r82. Each change was A/B-gated with bit-identical outputs. The main changes:

- decode arena v2, lazy capacity and batched reclaim;
- session-aware drafter width, early staging and fetch hiding;
- hop fusion and the hyper-connection side stream;
- prompt-buffer release;
- the round-75 bit-exact kernel set, attention core v3 and the r77 scorer epilogue;
- on the prompt path: indexer v2, owner rebalance, async prefix stores and sliced Engram return.

Records:

- **Per-round record:** [benchmarks/experiment-ledger.md](../../benchmarks/experiment-ledger.md) (the experiment ledger is the record).
  The open and closed items were tracked in TODO.md until 2026-12-09 (final snapshot: `git show 57a1834:TODO.md`).
- **Critical-path method:** [docs/notes/idle-attribution-2026-12-06.md](../../docs/notes/idle-attribution-2026-12-06.md).
- **Image names:** the images measured here carry their pre-rename `ds4-flash-rs:*` tags; since the rename's stages 2
  and 3 the crate, binary and image are `white-whale`.

## Engine README headline, 2026-12-08 (r82) and earlier

### Headline benchmarks as of 2026-12-08

**Production on 2026-12-08: `ds4-flash-rs:tp2-r82-20261208` with the r82 env (r82 prompt path: indexer v2, owner-only HC work on the side stream, async prefix stores, sliced Engram return; r75 kernel levers, confidence-gate policy `fixed:0.4+survival:0.2/fixed:0.5+survival:0.2`, 32 MiB tracked cuBLAS workspaces, r77 scorer epilogue, 8-tile heads and weight-stationary dot tiles, attention core v3 for launches of 16+ rows).** Greedy outputs are bit-identical to r68c again, including the 100k needle that r76's 8 MiB workspace had changed (r79). Long-context agentic decode against the local vLLM recipe (same scripts, same GPUs, two measured waves per fixture; `benchmarks/reports/r73-host-upload-argmax-20261207.md`, `benchmarks/reports/r77-warm-kernels-20261207.md`, `benchmarks/reports/r78-quality-prefill-20261208.md`, `benchmarks/reports/r79-exactness-v3-20261208.md`, `benchmarks/reports/r82-prefill-kernels-20261208.md`):

| Fixture | Native engine | vLLM reference |
|---|---:|---:|
| C1, one 404k coding session | **331 tok/s** (18.7 ms per step, 6.19 tokens per step) | 272 tok/s (18.4 ms, 5.0 tokens per step) |
| C6, six 404k coding sessions | **~505–545 tok/s** (forward 40.2–40.4 ms per step at r77; r79's v3 threshold −0.4 to −0.5 ms) | 376 tok/s same-session; 430 in an earlier six-wave run |
| C6, 25.6k coding edits | **~734 tok/s** (r79: +1.2 % against interleaved controls) | ~490–510 tok/s |
| Cold six-client ~401k prime, last first token | **182.6 s** (all six together; r81: 204 s) | 238 s (second run after boot) / 452 s (first run after boot), prompts served one after another |
| Fresh single cold prompt, 60k / 196k / 505k tokens | **4.6–4.7 / 14.9–15.1 / 39.5–41.6 s** | 8.6 / 19.9 / 50.6 s |

The native prime and single-prompt rows are from r82 (2026-12-08; fresh boot, empty prefix tier, the r82 env; the single prompts use the Dec 4 seeds and a second seed set); the vLLM rows are r78's fresh-boot prime and vLLM's Dec 4 single-prompt numbers for the same prompts. vLLM prefills the six prompts one at a time. Its mean first token is earlier (161 s against 182 s); native's prime rate (~13.3k tok/s) is now level with vLLM's steady prompt rate (r78: 11.8k, 12 % behind). The earlier "vLLM 190 s" prime figure is not a cold number: it came from a vLLM whose LMCache already held prompt blocks, and fresh-tier vLLM primes on 2026-12-05 took 447–472 s.

C6 aggregate tok/s carries about ±8 % wave-to-wave noise; per-step forward time and the C1 step time are the stable measures. The 2026-12-05/06 rounds that produced these numbers (decode arena v2, lazy capacity, batched reclaim, session-aware drafter width, early route staging, fetch hiding, hyper-connection side stream, prompt-buffer release, cached free-memory accounting, a copy stream for the attention uploads, hop fusion, and the round-75 bit-exact kernel set (load-hoisted residual prepare, weight-stationary router, register-only top-k, shared-memory attention core, batched radix indexer select, exact expert grids, fused q/kv prep, split argmax), a confidence-gate policy for the drafter, eager cuBLAS contexts with a small tracked workspace, the round-77 indexer-score epilogue, 8-tile vocabulary heads and weight-stationary dot tiles: P2P stores with flag pollers instead of copy + cross-device events) are recorded in `benchmarks/experiment-ledger.md` and `TODO.md` item 1, with the critical-path methodology in `docs/notes/idle-attribution-2026-12-06.md`.

Earlier headline, warm 25.6k-token coding-edit decode (2026-11-29, locked clocks, prefixes pre-stored):

| Clients | Native engine | vLLM reference |
|---:|---:|---:|
| 1 | **410 tok/s** | 282 tok/s |
| 4 | **603 tok/s** | 518 tok/s |
| 6 | **573 tok/s** | 557 tok/s |

Same-session rerun at the GPU base state (600 W, no clock lock, 2026-11-29 evening, round 19 vs the vLLM recipe booted back to back; `benchmarks/reports/vllm-comparison-base-state-20261129.md`): 260 / 475 / 481 vs 253 / 497 / 547 tok/s. The table above was measured with locked clocks and with the benchmark prefixes already stored in the persistent prefix tier, whose older entries steer the model toward code-heavier edits that the drafter accepts more often (round 18d restoring them at base state: 573 / 544; computing them: 484 / 475).

Since round 19 every prompt runs on a static expert placement (hot set pinned in VRAM, cold experts pinned in host RAM and streamed through a VRAM ring; `docs/notes/static-expert-placement.md`): after a six-client wave, 1k / 2k / 4k / 8k / 16k new tokens reach the first token in 0.33 / 0.41 / 0.73 / 1.29 / 2.32 s and 32k / 64k / 128k / 196k prompts in 4.5 / 8.4 / 16.4 / 25.0 s (round 18c: ~0.6 / 0.8 / 1.3 / 2.5 / 4.2 s and 9.5–10.3 / 9.8–10.9 / 18.0 / 26–27 s); fresh-process 16k / 60k / 196k 2.1–2.3 / 7.5–7.8 / 24.6–24.8 s (18c: 4.4–4.7 / 7.9–9.4 / 24.7–25.3). Round 20 (same evening: GPU prompt router on the full-slot path, Engram overlap, asynchronous prefix store, half-precision peer staging, 4 prompt slices per layer, transfer-stream collect) brought fresh 60k / 196k prompts to 7.8–7.9 / 21.8–21.9 s at the GPU base state (round 19 at that state: 9.3 / 25.8; vLLM 4.7 / 14.9; `benchmarks/reports/vllm-comparison-base-state-20261129.md`). Decode under the static layout is not slower: with both arms started from an empty prefix tier it measured C4 503 / C6 545 tok/s with the drafter and 337 / 392 without, against 480 / 475 and 328 / 360 for the round-18 configuration; the C4/C6 table above was measured with the persistent prefix tier, whose stored prefixes make the model write code-heavier edits that draft better (see `docs/notes/static-expert-placement.md`, Findings). Earlier, short prompts after decode (the usual agent turn on a cached prefix) ran their experts on the decode-format slots since round 15: 1k / 2k / 4k / 8k / 16k new tokens after a six-client wave reach the first token in ~0.55 / ~0.57 / ~1.0 / ~2.1 / ~3.55 s (round 17 with the shipped 4 GiB transient pool; the TP2 path measured 1.5–2.2 / 1.7–2.2 / 2.2–2.8 / 3.2–3.3 / 6.2 s in the same session); prompts above 24k tokens keep the TP2 rank-shard path.

The native rates are medians of six waves at 375 W per GPU. C4/C6 are the round-14 image (`ds4-flash-rs:tp2-round14-20261129`, GPU-resident decode routing; the round-13 host-path controls in the same session measured 534 / 554): wide inline MoE descriptors, an 88 GiB expert cache with a 4 GiB VRAM reserve and the stream-ordered expert-slot allocator; C1 predates them and was not remeasured. Decode returns to these rates right after long cold prompts ([shard eviction](../../benchmarks/reports/expert-shard-eviction-20261127.md)). Cold first output on a fresh process (round 8: head-parallel prompt attention, sampled top-512 selection): ~2.5 s at 16k, ~8.5 s at 60k and 28–31 s at 196k tokens (vLLM on this host: 2.9 / 8.1 / 20.6 s). On a server that has been decoding, part of the 322 GB checkpoint has left the 246 GB page cache and prompts read it back from NVMe; round 9 cuts prompt expert shards from the GPUs' own full slots instead of host RAM, and round 10 marks those experts' host pages cold so decode evicts them instead of the Engram tables, round 12 stops a per-layer buffer-pool reclaim that synchronized the GPU, and round 13 orders the two-GPU expert exchange with events instead of host drains: 16k ~4.4 s (was 17–19), 60k 10–11 s, 196k ~26 s; fresh-process 196k 24–25 s (vLLM 20.6 s) ([round 8](../../benchmarks/reports/round8-20261129.md), [experiment ledger](../../benchmarks/experiment-ledger.md)). vLLM reference rates were published at 600 W per GPU. Six independent ~404k-token sessions measured 304.5 aggregate tok/s in a separate run. See the reports for methods and raw data.

- [r69–r72: early staging, fetch hiding, hop fusion, collect hop, direct staging (2026-12-06)](../../benchmarks/reports/r71-collect-rows-20261206.md)
- [Round 4 design and critical-path idle ledger (2026-12-06)](vllm-gap-round4-2026-12-06.md)
- [Round 67 peer-fence fix and matched vLLM bracket (2026-12-04)](../../benchmarks/reports/peer-lifetime-round67-followup-20261204.md)
- [Full native vs vLLM suite and async slot-lifetime follow-up (2026-12-04)](../../benchmarks/reports/full-native-vs-vllm-20261204.md)
- [Native engine vs the local vLLM recipe, same scripts (2026-11-29)](../../benchmarks/reports/vllm-comparison-20261129.md)
- [Rounds 14–17: GPU-resident decode routing, full-slot prompt tails, two races](../../benchmarks/reports/rounds14-17-20261129.md)
- [Round three C4/C6: host stalls and expert residency](../../benchmarks/reports/c46-round3-20261127.md)
- [Prefix-fix C4/C6 comparison and run data](../../benchmarks/reports/prefix-fix-benchmark-20261127.md)
- [Batch-aware decode optimization and matched controls](../../benchmarks/reports/batch-adaptive-confidence.md)
- [vLLM decode path investigation and rejected shared-budget trial](../../benchmarks/reports/vllm-c46-decode-path-20261127.md)
- [Long-context, cold-prefill and session-capacity results](../../benchmarks/reports/default-profile-headline-20261127.md)
- [All benchmark reports and raw data](../../benchmarks/)


## Workstation BENCHMARKS.md, 2026-12-02 to 2026-12-08

Moved from the top of `~/llm/BENCHMARKS.md` on 2026-12-09 (paths made relative to this repository).

### State on 2026-12-08


**Current production (2026-12-08, r82):** `ds4-flash-rs:tp2-r82-20261208` (`ds4-flash-rs:latest`), selected by `model-cli switch dsv41-flash-rust`, env per the model-cli template. r82 changes (prompt path only; greedy outputs unchanged, decode unchanged):
- Prompt indexer v2 (`DS4_PROMPT_INDEX_V2=1`): taller index tiles with an FP8 multi-row scorer and the radix top-512. The indexer drops from ~150 to ~50 ms per chunk per GPU at ~210k positions; alone it takes the cold six-client prime from ~205 to 186–188 s.
- Owner rebalance (`DS4_PROMPT_PEER_WORK`, `DS4_PREFIX_STORE_ASYNC`, `DS4_ENGRAM_RETURN_SLICED`): about −1.5 to −2 s each.
- All four together: prime **182.6 s** against 204.7–205.6 s for the controls, and the 505k single prompt 39.5–41.6 s against 46.1–48.1 s.
r79 changes (still in place): 32 MiB cuBLAS workspace (bit-identical to r68c, 100k needle gated), attention core v3 for launches of 16+ rows. r81: prefill allocation recovery and request error logging.

The Xid 31 prompt-path fault of 2026-12-04/05 was traced to an LSE stride bug in the FlashInfer sparse-MLA prefill launch and fixed 2026-12-05 ([validation](../../benchmarks/reports/lse-stride-fix-validation-20261205.md)). Every later image passes the 400k retrieval gate, poison-mode lifetime boots and the full A/B brackets with bit-identical greedy outputs.

Decode numbers are from the r77 bracket (cold controls; two measured waves per fixture, same scripts as the vLLM recipe). Prime and prompt numbers are from r82 (native, fresh boot, empty prefix tier) and r78 (vLLM, fresh boot):

| Fixture | Native engine (r77–r82) | vLLM reference | Native at the start of 2026-12-05 |
|---|---:|---:|---:|
| C1, one 404k coding session | **331 tok/s**, 18.7 ms per step | 272 tok/s, 18.4 ms per step | 220 tok/s |
| C6, six 404k coding sessions | **~510 tok/s**, forward 40.2 ms | 376 same-session / 430 earlier | 276–303 tok/s |
| C6, 25.6k coding edits | **~734 tok/s** | ~490–510 | 525 |
| Cold six-client ~401k prime, last first token | **182.6 s** (all six together; r81: 204 s) | 238 s (second run after boot) / 452 s (first run after boot), prompts one at a time | 214 s |
| Fresh single cold prompt, 60k / 196k / 505k | **4.6–4.7 / 14.9–15.1 / 39.5–41.6 s** (r81: 4.8–5.2 / 15.7–16.8 / 46.1–48.1) | 8.6 / 19.9 / 50.6 s (Dec 4, same prompts) | 4.7 / 15.7 / 47.0 s (Dec 4) |

**The earlier "vLLM 190 s" prime was not a cold number:** it came from a vLLM whose LMCache already held prompt blocks. On a freshly booted vLLM with new seeds, the last first token took 452.5 s (first run after boot) and 238.1 s (second run). vLLM's mean first token is earlier (161 s against native's 182 s): it finishes prompts one at a time, while native finishes all six together. Native's prime rate is now ~13.3k tok/s, level with vLLM's steady rate (r78: 11.8k, 12 % behind). Reports: `benchmarks/reports/r78-quality-prefill-20261208.md`, `r79-exactness-v3-20261208.md`, `r82-prefill-kernels-20261208.md`.

What moved it (each A/B-gated, see the engine's `benchmarks/experiment-ledger.md` and item 1, "Close the remaining vLLM gap", of the retired TODO: `git show 57a1834:TODO.md`): decode arena v2 (+11 % C6), lazy cache capacity (+7 %), batched slot reclaim (+4–5 %), session-aware drafter width (C1 +3 %), early route/x staging and fetch hiding (C6 forward 66 → 60 ms), hop fusion (P2P stores + flag pollers replacing copy + cross-device events for staging, TP wires and the collect; C1 26.5 → 23.0 ms), hyper-connection side stream, prompt-buffer release (expert fills ×0.59), cached free-memory accounting + lighter slot acquire (C6 host on the path 3.5 → 1.95 ms), attention uploads on a copy stream (C1 −0.4 ms), multi-row indexer scorer, and the round-75 bit-exact kernel set (C1 22.3 → 19.5 ms, C6 forward 51.2 → 41.3 ms). Rejected with records: kernel-only speedups off the critical path, two-group session interleave, head-split attention as built, direct remote stores from expert kernels, tree speculation. Method: `docs/notes/idle-attribution-2026-12-06.md` (only critical-path idle converts to step time). Reports: `benchmarks/reports/r69-*`, `r70-*`, `r71-*` to `r82-*`.

### Dec 4 comparison (superseded)

**Serving status after the Dec 4 comparison:** the benchmark harness stopped the candidate; no inference container is running. The previous Rust `latest` image reproduced Xid 31 on its 400k retrieval gate. A new stream-fenced slot-free candidate passed the two-GPU delayed-reader probe and 5/5 cold 400k needle retrievals; its six-client 400k run also completed with no Xid or request errors. Its long-context decode remained slower than vLLM, so it has not been promoted to `latest` or the production template. Async transient scratch remains disabled. [Full Rust vs vLLM comparison and follow-up](../../benchmarks/reports/full-native-vs-vllm-20261204.md) · [Prior lifetime fix](../../benchmarks/reports/xid-scratch-cache-20261204.md).

**Dec 4 full metric suite:** vLLM reference and native candidate were run sequentially on the same two GPUs, so small differences are directional rather than a clock-bracketed result. Cold rates use unique prompts; warm prefill is exact-repeat prefix-cache hits. Decode is aggregate short coding workload tok/s.

| Measure | Native Rust candidate | vLLM | Result |
|---|---:|---:|---|
| Cold prefill TTFT / rate, 60k | 4.70 s / 12,804 tok/s | 8.61 s / 6,976 tok/s | Rust faster |
| Cold prefill TTFT / rate, 196k | 15.65 s / 12,506 tok/s | 19.86 s / 9,856 tok/s | Rust faster |
| Cold prefill TTFT / rate, 505k | 47.03 s / 10,745 tok/s | 50.61 s / 9,977 tok/s | Rust faster |
| Warm exact-repeat TTFT, 60k / 196k / 505k | 0.042 / 0.071 / 0.168 s | 0.84 / 0.28 / 0.47 s | Rust faster; cache-hit path |
| First C1 decode wave, rate / first-token delay | 262.1 tok/s / 2.31 s | 189.8 tok/s / 0.28 s | Rust decode rate higher; first output slower; not fresh-process cold |
| Warm short decode, 1 / 4 / 6 clients | 295.7 / 504.0 / 493.5 tok/s | 240.9 / 448.6 / 487.1 tok/s | Rust faster by 23% / 12% / 1% |
| Six-client 400k prime | 210.1 s | 189.6 s | Rust slower |
| Six-client 400k decode, two waves | 153.6 / 117.6 tok/s | 193.1 / 188.3 tok/s | Rust slower; noisy sample |

### Round 67. Reserving space for MoE kernel scratch (2026-12-04 UTC)

On the same 828.24 MiB kernel-scratch allocation, GPU 2 had **1,031.25 MiB** free immediately afterward on Round 67, up from **439.25 MiB** on Round 66. The Round 67 preflight took 3.252 ms and included one drain of queued GPU work. A separate fresh boot with tracing disabled completed all **379 quality requests**, with minimum free memory of **421.25 / 491.25 MiB**. It matched the historical scores of 197/200 on GSM8K and 159/164 on HumanEval, and recovered the passphrase at all five tested depths at 400k tokens. [Round 67 report and measurements](../../benchmarks/reports/kernel-scratch-round67.md)

With identical seeded prefixes, the two Round 60 controls and the intervening Round 67 run delivered **207.1 / 215.0 / 214.7 tok/s** on long decode and **518.32 / 530.41 / 522.08 tok/s** on shared coding, in run order. All 60 outputs matched each control. Round 67 primed six cold 101k prompts in **47.57 s** after essays. It also served six simultaneous 403,994-token inputs in **201.72 s** and passed both held-out Go tests in the live Pi task.

### Round 66. Physical headroom for plain scratch (2026-12-04 UTC)

Round 66 completed the six captured Pi requests and the 68-request cold workload at 1 GiB of expert-cache headroom. Round 60 hit the memory guard with 69.25 MiB free on GPU 2 before its first timed cold decode. On matched warm prefixes, long-context throughput was **214.2 / 213.3 / 213.5 tok/s** and coding throughput over the shared output window was **526.09 / 523.57 / 522.57 tok/s**, in Round 60 / Round 66 / Round 60 order. All 60 candidate outputs matched each control. All six 403,994-token capacity requests completed, and the live Pi edit passed both held-out Go tests. The release stopped on the second 100k retrieval after quality scoring when GPU 2 reached **255.25 MiB**. Round 60 remains the production default. [Round 66 report and measurements](../../benchmarks/reports/plain-scratch-round66.md)

### Rounds 64–65. Short prefill tails and Pi scratch demand (2026-12-04 UTC)

With five cold peers, Round 64 grouped the last 64 input tokens from each prompt in a single turn. The warm edit’s longest visible pause was **1.321 s**, versus **1.318–1.319 s** on the deployed Round 60 scheduler. Last cold completion improved to **14.129 s** from **14.488–14.509 s**. Against the scheduler-disabled controls it cost 3.0102% and 2.9352%. The opening control missed the 3% gate by 1.40 ms. All 35 streams matched. Round 60 remains the default. [Scheduler comparison](../../benchmarks/reports/short-tails-round64.md)

Round 65 traced consecutive Pi tool calls on the production image. Three successful attention allocations on GPU 2 totaled **895 MiB** and left **153.25 MiB free** on the fifth request. With 16 GiB of expert headroom for diagnosis, the sixth request processed all 11,586 input tokens and completed. Its simultaneously live new plain buffers of at least 64 MiB reached **6,289.75 MiB on GPU 1 and 905 MiB on GPU 2**. The original run's 222 MiB reading occurred on GPU 1 during request six. Its sampling interval also covered request five. [Pi allocation trace](../../benchmarks/reports/pi-memory-round65.md)

### Round 60 production selection (2026-12-03)

The operator selected `ds4-flash-rs:tp2-round60-20261203` with `DS4_MIXED_PREFILL_TURNS=1` to shorten interruptions in the visible answer, accepting **5.09–5.67% longer time to last cold completion** with five simultaneous cold peers. The profile uses plain scratch, 1 GiB of expert headroom per GPU, an 80 GiB expert budget, allocation before eviction and six resident sessions.

The evidence is the 36-boot Round 59 one-peer noninferiority pass and the 18-boot Round 60 native SSE study. Round 60 reduced the median longest visible pause from about 3.88 to 1.31 seconds with three peers and from 6.45 to 1.32 seconds with five. The three-peer comparisons passed. All five-peer triplicates exceeded the measured 3% cold-completion allowance. The nine release-bracket boots and ten-boot candidate suite are outside the evidence for this decision. The quality and capacity results below are historical Round 43 measurements. Current production settings are recorded here. The decisions in older entries describe their own experiments.

Production and `ds4-flash-rs:latest` now use the selected image. Fresh checks through the authenticated native endpoint and LiteLLM both returned `4`, with one new engine admission per route, zero restarts and zero new GPU Xids. The separate live Pi control passed both held-out Go tests. The enabled run hit the 256 MiB guard at 222 MiB free on GPU 1 before any cold peer arrived or mixed turn ran. The Pi latency comparison remains incomplete. [Production profile and deployment receipt](../../benchmarks/reports/round60-production-profile.md) · [Live Pi results](../../benchmarks/reports/visible-pi-round60.md)

### DeepSeek V4.1 Flash Rust, round 43 (2026-12-02)

The Round 43 production checkpoint used **1 GiB of expert headroom per GPU**, ordinary scratch allocation, allocation before eviction, and stream-ordered expert slots. Its release image was `ds4-flash-rs:tp2-round43-20261202`. Both RTX PRO 6000 inference cards ran at 600 W.

| Six-client workload after two essays | Round 42, 2 GiB | Round 43 plain comparison, 1 GiB |
|---|---:|---:|
| Cold prime, six 101k prompts | 46.54 s | 46.59 s |
| Warm 101k decode, median of 3 waves | 206.6 tok/s | 224.0 tok/s |
| Cold prime, six 401k prompts | 199.10 s | 199.94 s |
| Warm 401k decode, median of 6 waves | 185.6 tok/s | 201.25 tok/s |

These are same-session runs at fixed seeds. The plain comparison used `5998097`. The final `95667ea` image added staging OOM recovery and passed a separate ten-boot release suite. It served six 101k prompts after essays, reached 505k on a single prompt, and recorded zero GPU faults. GSM8K scored 197/200 and HumanEval 159/164. Fresh coding runs reached 323.1 / 548.7 / 554.9 aggregate tok/s with 1 / 4 / 6 clients. All 44 measured edit answers and reasoning digests matched the round 42 control. [Release results](https://github.com/theogravity/white-whale/blob/checkpoint-2026-12-02-round43/benchmarks/results/decode/round43-release.json)

Always-async scratch passed its release suite. At 101k it favored a fresh server and slowed the burst after essays. Both experimental cold/plain–warm/async builds completed the six 401k waves, then faulted on the first short edit. The second hybrid saved 11.45 s over those warm waves and added 13.98 s to cold priming. Round 43 shipped with the qualified plain setting. [Experiment ledger](https://github.com/theogravity/white-whale/blob/checkpoint-2026-12-02-round43/benchmarks/experiment-ledger.md) · [Paired hybrid measurements](https://github.com/theogravity/white-whale/blob/checkpoint-2026-12-02-round43/benchmarks/results/decode/round43-hybrid.json)

#### Experimental cold-prefix results, rounds 48–49

On the two 600 W inference GPUs with 4 GiB expert headroom, three concurrent Pi requests shared a cold 49,152-token checkpoint. With immediate native admission before and after the trial, their median whole wave took 16.145 and 16.246 s. With native prefix waiting it took 8.293 s. Median first output fell from 14.752 / 14.874 s to 7.280 s. All 36 completed responses per boot and all 114 persisted target and draft files matched across the three boots. Median warm first output was 199 / 214 / 196 ms in before / enabled / after order.

The experimental image also repaired CUDA stream ordering and cleanup. The earlier virtual-read fault did not recur in the monitored trials. The full Pi benchmark hit the 256 MiB free-memory guard with waiting disabled at 1 GiB headroom and with waiting enabled at 4 GiB. Both 4 GiB disabled shared cohorts finished, in 162.92 and 190.12 s. The enabled shared-reference cohort has no measured time to complete all tasks. Round 43 remains the production checkpoint. The engine checkout records the per-request results in `benchmarks/reports/native-prefix-wait-round49.md` and the original fault evidence in `benchmarks/reports/peer-lifetime-round48.md`.

#### Experimental scratch recovery, round 50

In an exact-input replay of 21 ordinary Pi requests, raising the plain scratch recovery margin from 64 to 512 MiB increased the lowest free memory after a synchronized retry on host GPU 1 from 87.25 / 71.25 MiB in the bracketing controls to 533.25 MiB. On the 512 MiB arm, a new 896 MiB allocation succeeded on its first attempt and left 111.25 MiB free. On a separate 24-request shared-reference fixture, the 512 MiB arm reached 521.25 MiB after synchronized retry, but a successful 1,504 MiB first allocation left 17.25 MiB free. All 135 replay responses matched between arms on their respective fixtures. The 4 GiB expert-cache headroom was fixed throughout. Round 43 remains the production checkpoint. The engine checkout records the allocation trace and the independent shared-reference replay in `benchmarks/reports/scratch-margin-round50.md`.

#### Experimental preflight for large scratch allocations, round 51

With 4 GiB expert headroom and a 512 MiB scratch reserve, checking physical free memory before large plain scratch allocations raised the minimum after a traced large first allocation on host GPU 1 to 517.25 MiB for ordinary edits and 513.25 MiB for shared-reference edits. The first disabled controls reached 79.25 and 109.25 MiB. The final ordinary control stopped when the sampler read 244 MiB free. All 45 enabled replay responses matched their first controls. Six-client warm coding decode measured 520.0 / 528.6 tok/s off / on, with matching output. Six ~101k clients completed after two essays in both runs. The stopped control had no third throughput measurement. Both live Pi cohorts finished (55 model requests, zero GPU faults). Each passed two of three held-out coding tasks. Round 43 remains the production checkpoint. The engine checkout records the trials in `benchmarks/reports/scratch-preflight-round51.md`.

#### Cold shared-prefix and expert headroom, round 52 (2026-12-03)

With 2 GiB of expert-cache headroom per GPU, bounded prefix waiting reduced median time to first output for three simultaneous requests sharing a cold prefix from 23.62 / 23.66 s in the two controls to **8.22 s**. All 24 enabled replay responses matched the source. The last request finished at 177.2 s in every arm under the recorded arrival schedule. A fresh live shared-reference Pi session completed 27/27 streams and passed all three held-out coding tasks in 163.50 s.

The live ordinary Pi session bypassed prefix waiting on all 14 admissions. Its watchdog stopped the run at **128 MiB free on host GPU 1** with 11 streams complete. Both live sessions encountered recoverable first-allocation failures on buffers smaller than the 256 MiB scratch preflight cutoff. The previous 21-request ordinary replay passed at the same settings. The engine checkout records the per-request evidence in `benchmarks/reports/checkpoint-qualification-round52.md`.

Six fresh trace-off boots used the same two essays, six concurrent ~101k prompts, three decode waves and seven warm coding waves. The table gives the median aggregate decode rate and the median shared-window rate for the six measured coding waves.

| Configuration in run order | Six-client long decode (tok/s) | Six-client warm edits (tok/s) |
|---|---:|---:|
| Round 43 control (1 GiB) | 223.3 | 536.5 |
| Candidate (2 GiB) | 217.0 | 527.1 |
| Candidate (4 GiB) | 203.5 | 515.7 |
| Round 43 control (1 GiB) | 224.5 | 530.3 |
| Candidate (3 GiB) | 211.9 | 523.7 |
| Round 43 control (1 GiB) | 223.7 | 529.5 |

All six runs produced matching outputs and primed the six long contexts in 46.36–46.52 s. Round 43 remains the default. The 2 GiB candidate hit the live memory guard, and 3 / 4 GiB reduced long-context decode by 5.3–5.6% / 8.9–9.4% against their bracketing controls. The full release suite was deferred. The engine checkout records the measurements in `benchmarks/results/agents/round52-checkpoint-qualification.json`.

#### Saved prefix checkpoints across tool turns, round 53 (2026-12-03)

An offline audit of the round 52 Pi sessions found longer exact prefix checkpoints already on disk before 8 of 11 completed ordinary requests and 24 of 27 completed shared-reference requests. The target and drafter snapshots covered an additional 21,056 of the 34,378 input rows actually prefilled on ordinary requests (61.2%), and 180,480 of 279,874 on shared-reference requests (64.5%). The engine had looked only at checkpoint positions derived from the new prompt length. These are potential row savings on the recorded requests. Round 54 below measured latency and output parity in live replays. Round 43 remains the default. The engine checkout records each request in `benchmarks/results/agents/round53-prefix-discovery.json`.

#### Live tool-return checkpoint lookup, round 54 (2026-12-03)

| Median time to first output on returning Pi turns | Discovery off | Discovery on | Discovery off again |
|---|---:|---:|---:|
| Ordinary edits (11 returns) | 1.277 s | **0.716 s** | 1.229 s |
| Shared-reference edits (24 returns) | 1.722 s | **0.707 s** | 1.726 s |

All six fresh boots used the same experimental image and 4 GiB expert headroom. The ordinary controls matched on all 14 responses. Five responses had different tool calls with discovery. On the shared-reference workload, the controls agreed on 25 of 27 responses. Discovery changed 23 of those 25, including ten with different tools or arguments. All 36 unrelated cold probes missed and reproduced their outputs. Round 43 remains the default. The separate engine checkout contains the investigation in `benchmarks/reports/prefix-discovery-round54.md` and measurements in `benchmarks/results/agents/round54-prefix-discovery.json`.

#### Round 55. Why cold-prefix discovery changed a tool call

On a frozen two-turn exchange, a cold continuation generated 104 tokens and issued a direct file read. An in-memory split restored zero tokens and reproduced all 110 tokens and score vectors of the restored split, including its alternate shell action. Matching the original cold matrix dimensions in just two layer 2 compressor projections recovered all 104 cold output tokens. All 104 full target score vectors still differed, and the test used the recorded future prompt length. These instrumented runs diagnose the Round 54 latency experiment. Round 43 remains the default. The separate engine checkout records the measurements in `benchmarks/reports/prefill-parity-round55.md`.

#### Round 56. Lowering the scratch preflight cutoff

At 2 GiB of expert headroom, checking plain scratch allocations from 64 MiB eliminated the observed first-allocation OOMs in both frozen comparisons. The two live cohorts recorded zero initial OOMs, and all six held-out edits passed. The fresh six-client trace-off comparison measured **224.8 / 219.4 / 226.4 tok/s** for long-context decode and **535.38 / 531.55 / 530.31 tok/s** for warm editing (shared rate) in Round 43 / candidate / Round 43 order. All 68 output receipts matched. The candidate's long decode was 2.40% and 3.09% below the controls. The 2 GiB profile missed the 3% gate, so Round 43 stays the default. The engine checkout records the results in `benchmarks/reports/scratch-threshold-round56.md`.

#### Round 56 follow-up. Expert headroom at 1.5 GiB

At a fixed 64 MiB scratch cutoff, all six fresh 2 GiB / 1.5 GiB / 2 GiB trials completed with zero allocation failures or retries. The 1.5 GiB run matched both controls on all 14 ordinary responses. On shared-reference it matched at least one fresh control on 26 of 27 complete responses. The remaining request reproduced the 79-token original live capture, while both fresh controls used 84 tokens. Only reasoning and completion length differed. The tool action was identical. Throughput testing was conditional on full-response parity, so there is no 1.5 GiB speed result. The engine checkout records the per-request comparisons in `benchmarks/reports/scratch-headroom-round56b.md`.

#### Round 57. Streaming stalls on the released scheduler

Across 12 fresh Round 43 boots, the median longest pause on a warm edit was **0.099 / 1.315 / 3.870 / 6.439 seconds** with zero / one / three / five simultaneous cold prompts. Each cold input was 24,640 tokens. The stream-wide p95 stayed near 25 ms at every level, and all nine loaded waves reached the requested concurrency. The engine checkout records admission timing, individual cold request latency and output fingerprints in `benchmarks/reports/stream-gaps-round57.md`.

#### Round 58. Interleaving decode with competing cold prefills

Six same-image comparisons reduced the median maximum pause for an already-streaming edit from **3.87 to 1.31 seconds** with three simultaneous cold prompts and from **6.44 to 1.31 seconds** with five. At five prompts, median worst cold TTFT was 13.308 / 13.654 / 13.318 seconds and median whole-wave time was 18.418 / 18.406 / 18.420 seconds in disabled / enabled / disabled order. All 153 selected stream observations matched. Eleven of twelve triplicates passed. A retrospective of the saved streams placed every loaded run’s longest pause during reasoning. With five cold prompts, median time to first visible answer text was 17.080 / 17.066 / 17.084 seconds. In the remaining one-peer comparison, the warm stream delivered 37 / 35 / 35 deltas in the common 2.968-second window and missed the 3% floor against the first control. In six fresh boots on that fixture, three of four enabled/disabled rate comparisons were equal and one was 35/37. Full-stream decode ranged from 192.76 to 193.30 tok/s. The calibration was inconclusive. Round 58 missed its original rate floor, so the decision at that time retained Round 43. The engine checkout records both experiments and the separately excluded GPU-ownership incident in `benchmarks/reports/mixed-prefill-round58.md`.

#### Round 59. One-peer scheduler cost

The frozen one-cold-peer fixture completed 12 alternating triplicates on 36 fresh boots (18 disabled, 18 enabled). The enabled / disabled warm-stream rate ratio had geometric mean **0.997719** and one-sided 95% lower bound **0.976262** against the 0.970000 floor. The earlier and later pooled ratios were 1.000000 / 0.995349. Every prespecified gate passed. All 108 stream fingerprints matched. Both intervention counters stayed at zero. Round 58’s original 37 / 35 / 35 miss and inconclusive six-boot calibration remain historical results. Round 59 cleared the one-peer prerequisite for the separate release qualification. At that point the qualified default was Round 43.

Enabled cold-prime decode changed by +0.36% and +0.14% in the earlier and later pairs. Enabled cold TTFT averaged 2.777–2.779 s across the two series, and the longest warm-stream gap averaged 1.311–1.312 s. The engine checkout records the method and timings in `benchmarks/reports/one-peer-round59.md`.

#### Round 60. Visible-answer stalls under cold prefill

Across 18 fresh native SSE boots, the median longest visible pause was **3.874 / 1.314 / 3.884 s** with three peers and **6.446 / 1.317 / 6.447 s** with five, in off / on / off order. These values held through both last cold first output and last cold completion. Every window had full coverage and all 108 streams matched. All three three-peer triplicates passed. At five peers, the worst cold TTFT was 13.336 / 13.752 / 13.326 s, and last cold completion took 13.707 / 14.435 / 13.701 s from the warm stream’s trigger. Last cold completion exceeded the 3% allowance against both controls in all three five-peer triplicates, with increases of 5.09–5.67%. Fixtures 3 and 6 also exceeded the allowance for worst cold TTFT and for the time from the trigger to the last cold first output. The native diagnostic rejected the five-peer timing cost under its prespecified rule. The operator’s later production selection above accepts that measured cost. Round 59’s one-peer pass stands.

In six graded Pi coding sessions, all 44 intermediate turns emitted tool calls with no visible answer text. The six final replies emitted 138–292 visible updates each. Replaying all 50 captured responses through Pi 1.4.0 reproduced all 1,136 visible and 39,966 reasoning updates. In all six final replies, the provider delivered visible update 32 before the replay server sent update 33. This CPU replay validated the arrival trigger at the provider boundary. The engine checkout contains the native timings, per-task Pi fixture counts and methods in `benchmarks/reports/visible-answer-round60.md`.

#### Round 61. Scratch-buffer ordering

The engine's native lifetime helper passed six host-side traces covering both allocation owners, partial submissions and cached reuse. The checker detected all four missing waits injected into copies of those traces. This was a CPU ordering test. GPU performance and the historical fault remain open. The engine checkout records the scope and reproducible command in `benchmarks/reports/scratch-lifetime-round61.md`.

#### Round 62. Cold-prefix numerical parity

Across 800 common layer 2 compressed pairs, padding the two Round 55 projections moved the first differing value pair from 25 to 112. The padded producer still differed from cold in 417 packed value records. Both restored runs also differed from cold in 44 of 127 saved layer 1 window rows. These are comparisons of archived checkpoints. The engine checkout records the full counts in `benchmarks/reports/cold-prefix-rows-round62.md`.

