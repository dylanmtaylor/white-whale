<!-- status: record
date: 2026-12-08
conclusion: Earlier benchmark tables (pre-r82 images, the Dec 4 comparison) and fixed faults; superseded by BENCHMARKS.md.
link: ../../BENCHMARKS.md
-->
# White Whale benchmark history

Superseded benchmark narrative, kept for the record. The current comparison (White Whale `tp2-r82` against the local vLLM
recipe, three fresh-boot runs per engine, 2026-12-08) is in [`../BENCHMARKS.md`](../../BENCHMARKS.md). Numbers below come from
older images, mixed sessions or different fixtures; do not compare them with the current table. The engine was called
`ds4-flash-rs` when these were written (the binary, crate and image tags still are).

Sections, newest first:

- [Engine README headline, 2026-12-08 (r82) and earlier](#engine-readme-headline-2026-12-08-r82-and-earlier): the
  r82 headline table (mixed-session vLLM references), the 2026-11-29 25.6k table, the round 8–20 prompt notes and the
  report list.
- [Workstation BENCHMARKS.md, 2026-12-02 to 2026-12-08](#workstation-benchmarksmd-2026-12-02-to-2026-12-08): the r82
  production summary, the Dec 4 comparison, rounds 60–67 and round 43 (moved from `~/llm/BENCHMARKS.md`).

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

These are same-session runs at fixed seeds. The plain comparison used `5998097`. The final `95667ea` image added staging OOM recovery and passed a separate ten-boot release suite. It served six 101k prompts after essays, reached 505k on a single prompt, and recorded zero GPU faults. GSM8K scored 197/200 and HumanEval 159/164. Fresh coding runs reached 323.1 / 548.7 / 554.9 aggregate tok/s with 1 / 4 / 6 clients. All 44 measured edit answers and reasoning digests matched the round 42 control. [Release results](https://github.com/theogravity/custom-deepseek-4.1-flash-inference-engine/blob/checkpoint-2026-12-02-round43/benchmarks/results/decode/round43-release.json)

Always-async scratch passed its release suite. At 101k it favored a fresh server and slowed the burst after essays. Both experimental cold/plain–warm/async builds completed the six 401k waves, then faulted on the first short edit. The second hybrid saved 11.45 s over those warm waves and added 13.98 s to cold priming. Round 43 shipped with the qualified plain setting. [Experiment ledger](https://github.com/theogravity/custom-deepseek-4.1-flash-inference-engine/blob/checkpoint-2026-12-02-round43/benchmarks/experiment-ledger.md) · [Paired hybrid measurements](https://github.com/theogravity/custom-deepseek-4.1-flash-inference-engine/blob/checkpoint-2026-12-02-round43/benchmarks/results/decode/round43-hybrid.json)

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

