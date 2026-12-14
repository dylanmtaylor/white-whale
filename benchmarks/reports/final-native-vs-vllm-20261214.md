# White Whale vs vLLM, session V (2026-12-14)

The final comparison of the optimisation campaign: White Whale `white-whale:4c1fe9e` (production) against the local
vLLM recipe, on the same two GPUs, with the same client scripts, prompts and seeds. For readers of
[BENCHMARKS.md](../../BENCHMARKS.md), which carries the current numbers, and of the [ledger](../experiment-ledger.md).

## Summary

**Two runs per engine, by the user's decision on 2026-12-14 (not three).** The session was planned as six fresh,
interleaved boots (N1 V1 N2 V2 N3 V3). At 10:00 PST the user cut it to two runs per engine; the data set is N1, N2
(White Whale) and V1, V2 (vLLM). Every table shows run 1 / run 2 and their mean; Δ % is on the means.

- **White Whale wins every prefill, TTFT and decode row of the standard suite:**
  - cold single prompts 2.1–2.2x;
  - the six-client 404k prime 2.2x to the last first token;
  - exact repeats 2.5–3.6x;
  - decode C1 404k +18 %, C6 404k +49 %;
  - 25.6k edits +62 % / +92 %, short decode +60 % to +77 %;
  - the six cold 25.6k edits sharing a prefix 2.64 against 3.07 s;
  - restoring six cached ~401k contexts 0.85 against 1.55 s.
- **vLLM still wins:**
  - planning decode at ~40–55k context: T = 0 −4.3 %, T = 1 −5.5 % / −8.6 %, C3 aggregate −14.2 %;
  - tool-turn TTFT 0.189 against 0.238 s;
  - the first client of the six-prompt burst (70 against 184 s);
  - the C1 404k step (17.89 against 18.31 ms; White Whale still decodes faster through more tokens per step).
- **vLLM's prefill rows ran in a slow host state.** Its cold prefill depends on how much of its Engram tables the page
  cache holds, which this session did not control ([vLLM prefill and the page cache](#vllm-prefill-and-the-page-cache)).
  V1 and V2 prefilled at ~5.6–6.4k tok/s, about 0.6x the 2026-12-08 comparison's vLLM median. The prefill and prime
  ratios above therefore overstate White Whale's lead against a warm vLLM; decode rows are not affected.
- **No faults:** Xid 0 before and after (the host rebooted before the session), no fatal log lines, no hangs, no
  request errors. White Whale's outputs were identical across runs on every hashed fixture and equal to the frozen
  references (prime, C6 `A1_TURN1`, C1, 25k, 100k needle).

## Method

| | White Whale | vLLM |
|---|---|---|
| Image | `white-whale:4c1fe9e` = `white-whale:latest` (`sha256:8ae23507…`, revision `4c1fe9e6`), production | `dsv41-flash-1017-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b…`) |
| Configuration | Production's own flags: the 182 `WW_*` values of the running production container (key, setup names and build revision excluded; [native-flags.env](../results/agents/final-vllm-20261214/native-flags.env)) passed as boot arguments | The recipe compose `~/llm/models/dsv41-flash-exl3.yml` (sha256 `047bd9b4fa55b758…`, the same file and image as the paused attempt's V1) plus a fresh LMCache disk dir per run (`DSV41_LMCACHE_DIR=/root/.cache/lmcache-final-<run>`, deleted after it) |
| Added for the run | `WW_STEP_TIMING=1`, `WW_MOE_STATS=0` (observability), GPU core dumps, the hang watchdog, a fresh prefix tier; `WW_PREFIX_TURN_STEPS=1`, `WW_IDLE_OWN_OUTPUT=1`, `WW_DEFAULT_MAX_TOKENS=65536` (production's values, overriding the harness pins) | Nothing |
| Serving | TP2, 524,288 context, chunk 12,288, drafter as served | TP2, 512k context, `--max-num-seqs 6`, chunk 8192, fp8 KV, DSpark k = 5, CPU decode experts, NVMe Engram, LMCache 48 GiB RAM + 128 GiB disk |
| Boot check | Bench container env vs production ([N1.envdiff](../results/agents/final-vllm-20261214/N1.envdiff)): no production value differs; 24 extra names, see below | — |

- **"vLLM fast mode in V1"** in the paused attempt's [RESUME](../results/agents/final-vllm-20261213/RESUME.md) is not a
  setting: it names the intermittent faster prefill state ([BENCHMARKS.md, 2026-12-08 spread](../../docs/notes/benchmark-history.md)).
  V1 of 2026-12-13 ran the same compose and image as here, so all vLLM runs used one configuration.
- **The 24 extra names in the bench container** (`env_unexpected_diff` in each `N*.meta`):
  - 16 engine defaults that the harness compose passes explicitly and production's compose leaves unset, all equal to
    the [CONFIGURATION.md](../../CONFIGURATION.md) defaults: `WW_ADAPTIVE_DRAFT_BUDGET=0`, `_TRACE=0`,
    `WW_BATCH_DRAFT_BUDGET_PER_REQUEST=`, `WW_DROP_UNSUPPORTED_TOOLS=0`, `WW_FAULT_EXIT_SECONDS=30`, the four
    `WW_HTTP_*` limits, `WW_MODEL_ALIASES`, `WW_MOE_CUDA_GRAPH=0`, `_TRACE=0`, `WW_PEER_REDUCE=1`,
    `WW_PREFIX_DISK_OPTIONAL=`, `WW_SHUTDOWN_DRAIN_S=120`, `WW_STEP_HANG_S=300`;
  - the two observability settings `WW_STEP_TIMING=1`, `WW_MOE_STATS=0` and six `CUDA_*` core-dump names.
  - None is a harness pin that changes behaviour; the script's filter named them "unexpected" only because it allowed
    the observability and core-dump names alone.
- **Sequence per run** ([final.sh](../results/agents/final-vllm-20261214/final.sh), unchanged fixtures from the
  2026-12-08 and 2026-12-13 scripts): warm-up, prime (six cold 404k), C6 404k, C1 404k, 25.6k edits C6 / C1, 100k
  needles, single prompts (cold set a, exact repeats, cold set b), short decode C1 / C4 / C6, 400k essays twice, 400k
  needles, agent turns (two closed-loop planning halves, greedy, 2 s think time, exact re-send), planning T = 0,
  T = 1 (seed bases 1000, 20261210), default set T = 0 / T = 1, planning C3 T = 1. vLLM gets
  `chat_template_kwargs` thinking + `high` on the app fixture.
- **Session rules** ([session.sh](../results/agents/final-vllm-20261214/session.sh)): the GPU job lock held for the
  whole session (`exec 9>>`), background helpers through `harness_bg`, client runs in `measure_begin` windows, the key
  only in a header file, stop on an Xid change, a fatal log line, a hang, a dead container or `/home` below 80 GiB,
  then the harness restore rule.
- **Interleaving (PST, 2026-12-14):** N1 03:01–04:21, V1 04:21–06:05, N2 06:05–07:24, V2 07:24–09:03.
  ~80 min per White Whale run, ~100 min per vLLM run.
- **Same for both:** GPUs 1 and 2 (600 W limit, no clock lock); GPU 0 ran Winnow and the desktop; port 8001 and the
  same key. Peak temperature 48–53 °C, peak power 479–525 W, median busy SM clock 2,790 MHz (White Whale) and
  2,842 MHz (vLLM).
- **Δ %** = (White Whale mean − vLLM mean) ÷ vLLM mean. For time rows a negative Δ means White Whale is faster; for
  rate rows a positive Δ means White Whale is faster.

## Results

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

- Cold single prompts: the mean of seed sets a and b per run.
- Planning and default-set rows decode different texts on the two engines (sampler, rng and thinking enablement
  differ), so they compare speed, not same-text cost. On the default set at T = 1, White Whale's tasks thought 6.6k
  tokens per task against vLLM's 18.4k / 10.2k; that row says more about the drawn texts than about the engines.
- Planning drafts per step (White Whale accepted / proposed; vLLM accepted of 5): T = 0 2.09 / 3.16 against
  2.33–2.41; T = 1 1.76–1.80 / 2.89–2.95 against 2.04–2.25; C3 1.66–1.70 / 2.54–2.59 against 2.19
  ([tables-app.txt](../results/agents/final-vllm-20261214/tables-app.txt)).
- Agent turns: 5 / 13 tool turns, 8 / 8 user turns per run (White Whale / vLLM); White Whale's 10 `repeat` requests
  (0.067 s median) are not in the rows.

## vLLM prefill and the page cache

vLLM reads its two int4 Engram tables (shards 47 and 48, 55.5 GB each) from NVMe through the page cache. How much of
them the cache holds sets its prefill speed; this session did not control it. Snapshots (`fincore`, `/proc/pressure`):

| When | Engram shards in page cache | IO pressure (full, avg300) | vLLM cold 60k / 196k / 505k (s) | vLLM prime, last first token (s) |
|---|---:|---:|---|---:|
| V1 | not measured | not measured | 9.56 / 30.80 / 80.54 | 391.3 |
| V2, just after its cold prompts ([host-state-V2](../results/agents/final-vllm-20261214/host-state-V2.txt)) | 2.4 % | 26.5 % | 10.66 / 34.91 / 91.71 | 435.0 |
| N3, White Whale running ([host-state-N3](../results/agents/final-vllm-20261214/host-state-N3.txt)) | 96 % | 0.5 % | — | — |
| V3 at warm-up ([host-state-V3-boot](../results/agents/final-vllm-20261214/host-state-V3-boot.txt)) | 98 % | — | — | — |
| V3 after its prime ([host-state-V3-prime](../results/agents/final-vllm-20261214/host-state-V3-prime.txt)) | 33–34 % | 20.1 % | — | 269.7 (wall) |
| V3 after cold set a ([host-state-V3-prompts](../results/agents/final-vllm-20261214/host-state-V3-prompts.txt)) | 34 % | — | 5.90 / 19.32 / 52.57 (set a only) | — |

- **V2 ran in a cold state** (2.4 % resident, a quarter of the time stalled on IO). **V1's state was not measured**; its
  numbers match V2's, not V3's.
- V3 (incomplete, outside the tables) started 98 % resident; the cache dropped to a third during its prime. At that
  level its cold prompts took the 2026-12-08 comparison's slow-mode times (6.07 / 19.60 / 53.47 s). The paused
  attempt's "fast mode" (3.98 / 13.17 / 36.73 s) is consistent with a fuller cache, but was not measured.
- V2's 400k needles fell from 75.6 to 30.6 s per request within the phase, as the cache warmed.
- What evicts the tables during a vLLM run (vLLM's ~77 GiB host allocations and 48 GiB pinned LMCache tier, the
  LMCache disk-tier writes) was not isolated.
- Rows affected: cold single prompts, the prime, the second cold prefill, the 400k essays' prime and the 400k needles.
  Decode, warm repeats and the app fixture match earlier vLLM runs. A vLLM prefill number needs the Engram residency
  stated beside it; a comparison at a warm cache is open.

## Stability and quality

- **White Whale bit-exactness**, N1 = N2 (and N3) on every hashed fixture:
  - prime 6/6 = reference; C6 404k 18/18 rows = `A1_TURN1`; C1 3/3; 25k C6 2/2 waves = the e0–e2 reference;
  - 100k needle in White Whale's r68c class; single prompts, warm repeats, short decode, essays, 400k needles identical;
  - planning T = 0 `d5963749ae84` and default set T = 0 `fba2b6f8d84b` identical across runs (production's turn steps
    and own-output reuse are on, so these are not the harness-pinned digests).
- **vLLM:** prime, 400k needles and essay primes identical across V1 / V2; every decode fixture, most single prompts and
  the T = 0 app sets differed between runs (as on 2026-12-08).
- **400k needles:** 5/5 on both engines in every run, identical answers. 100k needle: White Whale in the r68c class
  (depth 0.3 spends its 400 tokens reasoning); vLLM's 100k answers differed between V1 and V2.

## Faults, disk, Xid

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after (host rebooted ~2 h before the session) |
| Fatal log lines, hangs, GPU cores | none |
| Request errors | none |
| White Whale MoE allocation OOM retries | 245 / 263 lines, all recovered (`exhausted=0`), during cold prefill (known since r70) |
| vLLM preemptions | 0 |
| Client failures | V1 and V2 one each: the prime client's exact-length check (vLLM renders the six prompts as 2,423,844 tokens, 26 per prompt fewer than White Whale's 2,424,000), as in every earlier vLLM run; timing unaffected |
| `/home` free | 175 GiB at start, lowest 111 GiB (White Whale's scratch prefix tier, 64 GiB, deleted after each run) |
| Production | down 03:01–11:04 PST; restored by the session's exit trap with `tools/ww up` |

## What was dropped or stopped

- **Third run per engine:** dropped by the user's decision (10:00 PST). N3 had completed (09:03–10:22, no faults); it
  reproduced N1 / N2's hashes and numbers and is in the appendix only.
- **V3:** stopped at 11:03 PST during its planning phase. Its files are kept, labelled incomplete
  ([NOT-IN-TABLES.txt](../results/agents/final-vllm-20261214/NOT-IN-TABLES.txt)); only its page-cache snapshots are used.
- **The LiteLLM-route agent-turn arms** (`lite`) were not run, by the session brief.

## Production at the end

`tools/ww status`: container `white-whale` running on `white-whale:latest` (`sha256:8ae23507…`), health healthy,
`/health` 200, no `white-whale-bench` or `dsv41-flash-exl3` container
([production-after.txt](../results/agents/final-vllm-20261214/production-after.txt)). Every flag has its pre-session
value ([production-before.env](../results/agents/final-vllm-20261214/production-before.env), `production-after.env`). The
restored container lists 25 more names explicitly (engine defaults that `tools/ww up`'s compose files pass, the same
set as the 2026-12-13 production record); the pre-session container had been started at host boot from the
workstation's generated compose file, which leaves them unset.

## Appendix: N3, a third White Whale run outside the comparison

Not part of the comparison (two runs per engine by the user's decision). N3 ran 09:03–10:22 PST with no faults; its hashes equal N1 / N2 on every fixture.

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

## Raw data

[`results/agents/final-vllm-20261214/`](../results/agents/final-vllm-20261214/): per run `<run>.meta` (phases, return
codes, faults), `.env` / `.envdiff`, `.ambient`, `.smi.csv`, `.server.log.gz`, client JSONL per fixture, `/metrics`
snapshots; `runs.jsonl` / `app_runs.jsonl` (N1 N2 V1 V2), `runs-all.jsonl` (with N3), `tables-two-run.md`
(`two_run_tbl.py`), `tables-final.txt` (`final_tbl.py`), `tables-app.txt` (`app_tbl.py`), `runner.log`, `restore.log`.
