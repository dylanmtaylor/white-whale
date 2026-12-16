# White Whale vs vLLM — DeepSeek V4.1 Flash on two RTX PRO 6000

The current comparison of White Whale against vLLM as served by the author's stack for the same checkpoint ([deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000): Diffbot's recipe plus its own tuning, not stock vLLM; session V used its [`1017-pack`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/1017-pack) state), on the same two GPUs,
with the same client scripts, prompts and seeds.

| | |
|---|---|
| Measured | 2026-12-14, 03:01–09:03 PST (session V) |
| White Whale image | `white-whale:4c1fe9e` (production), with production's own flags |
| Runs | **two fresh boots per engine, by the user's decision on 2026-12-14 (not three)**, interleaved N1, V1, N2, V2 |
| Statistic | run 1 / run 2 and their mean; Δ % = (White Whale − vLLM) ÷ vLLM on the means (time rows: negative = White Whale faster; rate rows: positive = White Whale faster) |
| [Drafters](docs/glossary.md#drafter) | on for both engines, as served (White Whale production settings; vLLM [DSpark](docs/glossary.md#dspark) k = 5) |
| Caveat | vLLM's prefill rows ran with its Engram tables mostly out of the page cache ([below](#vllm-prefill-depends-on-the-page-cache)) |
| Records | [session record](benchmarks/reports/final-native-vs-vllm-20261214.md) · [raw data](benchmarks/results/agents/final-vllm-20261214/) · [older numbers](docs/notes/benchmark-history.md) |

**Summary.** White Whale is faster on every prefill, [TTFT](docs/glossary.md#ttft) and decode row of the standard suite. vLLM is faster on
planning decode at ~40–55k context, on tool-turn TTFT and on the first client of a six-prompt burst.

- Cold single prompts 2.1–2.2x and the six-client 404k [prime](docs/glossary.md#prime) 2.2x, against a vLLM whose Engram tables were mostly out
  of the page cache;
- exact repeats 2.5–3.6x; restoring six cached ~401k contexts 0.85 against 1.55 s;
- decode at 404k: [C1](docs/glossary.md#c1-c6) +18 %, C6 +49 %; 25.6k edits +62 % / +92 %; short coding decode +60 % to +77 %;
- six cold 25.6k edits sharing a prefix: 2.64 against 3.07 s;
- 400k essays: +73 % (vLLM's second pass) and +123 % (its first pass).

vLLM still wins on these ([details](#where-vllm-still-wins)):

- planning decode: T = 0 −4.3 %, T = 1 −5.5 % / −8.6 %, C3 aggregate −14.2 %;
- tool-turn TTFT: 0.189 against 0.238 s;
- the first client of the six-prompt burst: 70 against 184 s (mean 241 against 184 s, last 413 against 184 s);
- the C1 404k step: 17.89 against 18.31 ms.

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's outputs were identical across runs on
every hashed fixture and equal to the frozen references. Neither engine faulted: [Xid](docs/glossary.md#xid) 0 before and after.

## Results

Rates are aggregate tokens/s.

### Prefill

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

### Time to first token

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

### Decode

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

- In the decode table, six-client essays run at 294–330 tok/s against 591 for six-client coding (the essay fixture
  differs in prompts, context and output length, so the ratio is not the drafter alone).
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
  ([FINDINGS.md §6](FINDINGS.md#6-where-vllm-still-wins-and-what-is-left)). vLLM's per-position acceptance on planning
  T = 1:

  | Draft position | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | Acceptance | 0.77–0.79 | 0.54–0.57 | 0.35–0.40 | 0.23–0.28 | 0.15–0.20 |

### Run-to-run spread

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

## vLLM prefill depends on the page cache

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
  ([report](benchmarks/reports/final-native-vs-vllm-20261214.md#vllm-prefill-and-the-page-cache)).

## Correctness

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

## Where vLLM still wins

1. **Planning decode at ~40–55k context** (T = 0 −4.3 %, T = 1 −5.5 % / −8.6 %, C3 aggregate −14.2 %;
   [FINDINGS.md §6](FINDINGS.md#6-where-vllm-still-wins-and-what-is-left)).
   - The drafters accept the same per proposed position.
   - vLLM verifies 5 drafts per step at White Whale's step time.
   - White Whale's gate cuts chains near 3 because extra rows cost it ~0.9 ms each.
2. **Tool-turn TTFT** (0.189 against 0.238 s median).
   - White Whale restores at the previous request's step end and prefills the tail; vLLM restores to the 64-token block.
   - User turns are the other way round (0.215 against 0.253 s) since own-output reuse.
3. **Burst TTFT.** vLLM serves the six prime prompts one at a time: first client 70 s against 184 s.
   - White Whale's round robin finishes all six together, 229 s sooner to the last first token in this comparison.
   - Arrival order was measured in sessions W and X (first client ~31 s, identical outputs) and not promoted
     ([session X](benchmarks/reports/session-x-20261213.md)).
4. **C1 404k step** (17.89 against 18.31 ms); White Whale commits 6.10 tokens per step against 5.07.
5. **Default set C1 at T = 0:** level (232.2 against 232.7 tok/s).

## Method

- **White Whale:** `white-whale:4c1fe9e` (`sha256:8ae23507…`, revision `4c1fe9e6`), booted by the harness with the 182
  `WW_*` values of the running production container as boot arguments. On top of those:
  - `WW_STEP_TIMING=1` and `WW_MOE_STATS=0` (observability);
  - GPU core dumps and the hang watchdog;
  - a fresh [prefix tier](docs/glossary.md#prefix-tier) per boot.

  The bench container's env held every production value unchanged, plus 16 engine defaults the harness compose passes
  explicitly.
- **vLLM:** the recipe compose `~/llm/models/dsv41-flash-exl3.yml` (sha256 `047bd9b4fa55b758…`) and image
  `dsv41-flash-1017-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b…`). The same configuration as the 2026-12-08 and
  2026-12-13 runs:
  - [TP2](docs/glossary.md#tp2), 512k context, `--max-num-seqs 6`, chunk 8192, fp8 KV;
  - DSpark k = 5, CPU decode experts, NVMe Engram;
  - LMCache 48 GiB RAM + 128 GiB disk; a fresh LMCache disk dir per run, deleted after it.
- **Same for both:**
  - GPUs 1 and 2 (600 W limit, no clock lock; peak 479–525 W, 48–53 °C);
  - GPU 0 running Winnow and the desktop;
  - port 8001, the same key, one warm-up request after boot, production stopped for the session.
- **Run sequence:** [`final.sh`](benchmarks/results/agents/final-vllm-20261214/final.sh), in this order. The fixtures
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

## Faults

None.

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after (four boots; the host rebooted before the session) |
| GPU cores, fatal log lines, hangs, request errors | none |
| vLLM preemptions | 0 |
| White Whale MoE allocation OOM | 245 / 263 lines, all recovered (`exhausted=0`), during cold prefill (known since r70) |
| `/home` free | lowest 111 GiB |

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
