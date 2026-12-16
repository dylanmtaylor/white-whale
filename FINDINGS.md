# Findings: how White Whale got fast, and what it took

This is the story of the optimisation campaign behind White Whale, written for engineers who want to know why a
from-scratch Rust and CUDA engine ended up ahead of vLLM on this model and these two GPUs, and what was tried along
the way. How to read it:

- It is a digest, not a changelog: every number links to its source, and the
  [experiment ledger](benchmarks/experiment-ledger.md) is the record.
- Where two sources disagree, the text says so.
- Estimates are marked as estimates.
- "As built" marks a rejected idea that might work with a different design.

Shorthand used throughout (the [glossary](docs/glossary.md) defines more terms):

| Term | Meaning |
|---|---|
| C1 / C6 | One / six concurrent decoding sessions |
| 404k coding | `tools/long_decode.py` on six (or one) ~404k-token coding histories, 768 output tokens |
| 25k edits | `tools/edit_scaling.py`: six (or one) 25,625-token code-edit prompts |
| Prime | Six cold ~404k prompts prefilled concurrently (`tools/six_streams.py`) |
| Step / `forward_ms` | One speculative decode step (draft + verify + finish) / the target-forward part of it, from the engine's step timer |
| Owner / peer | The GPU that owns a layer's attention and dense weights / the other GPU |
| Hop | A cross-GPU dependency inside a layer (a copy plus an event, later a P2P store plus a flag) |

## 1. What the engine is, and the constraints

**Model.** DeepSeek V4.1 Flash as the Diffbot EXL3 3-bit pack
([kernel roofline](docs/notes/kernel-roofline-r73-2026-12-07.md), [speculation study](docs/notes/speculation-acceptance-study-2026-12-07.md),
[development history](docs/notes/development-history.md)):

- 40 layers, 384 routed experts per layer with top-6 routing;
- sparse attention with a top-512 indexer, n-gram Engram tables, and a 3-layer MTP (DSpark) drafter;
- one routed expert is 13,315,584 bytes;
- the ~322 GB pack does not fit in the host's ~246 GB of page cache
  ([ledger, prompt index selection](benchmarks/experiment-ledger.md#prompt-index-selection-2026-11-28)).

**Hardware** ([roofline report](benchmarks/reports/roofline.md),
[ledger, prompt shards](benchmarks/experiment-ledger.md#prompt-shards-from-gpu-resident-experts-2026-11-29),
[README](README.md#benchmark-workstation)):

- two RTX PRO 6000 Blackwell (96 GB, sm_120) at 1,702 GB/s measured each;
- 54 GB/s one way over PCIe peer-to-peer;
- a 24-core Threadripper PRO 9965WX with 256 GB RAM.

The single-token weight-read floor is 6.48 ms, i.e. 154 target-only tok/s
([roofline report](benchmarks/reports/roofline.md)). Every decode rate above that comes from speculation.

**The layout the campaign converged on** ([engine guide](docs/engine.md), [static placement](docs/notes/static-expert-placement.md),
[idle attribution](docs/notes/idle-attribution-2026-12-06.md)):

- GPU 1 owns layers 0–19 and GPU 2 owns layers 20–39 (attention, dense projections, head); each layer's routed experts
  are split between both GPUs by parity.
- A static hot set is pinned in VRAM (10,460 experts, ~65 GiB per GPU at round 19). A cold set of 4,900 experts is
  pinned in host RAM and streamed over PCIe when routed.
- The int4 Engram tables are memory-mapped from the pack and live in the page cache.

**Targets** (the ledger's gates and [BENCHMARKS.md](BENCHMARKS.md)):

- six concurrent agents at ~404k tokens each, inside a 512k context;
- greedy outputs bit-identical across runs and across A/B arms (the identity gate, §2);
- no GPU faults: the kernel Xid count must not move during a session.

**What "beating vLLM" meant.** The same two GPUs, client scripts, prompts and seeds; fresh boots; three runs per
engine interleaved N1 V1 N2 V2 N3 V3; against the local vLLM recipe for the same checkpoint (vLLM nightly with the
recipe patches, DSpark k=5, CPU decode experts, LMCache RAM and disk tiers) ([BENCHMARKS.md, method](docs/notes/benchmark-history.md#method-1)).

**Scorecard.** Final medians from [BENCHMARKS.md](BENCHMARKS.md), which has the full table. The "early" column is the
first comparable White Whale measurement in the ledger.

| Measure | Early White Whale | Final White Whale | Final vLLM | Ratio |
|---|---:|---:|---:|---:|
| C6 404k coding decode (tok/s) | 275.6 on 2026-12-05, vLLM 430.4 that session ([gap report](benchmarks/reports/vllm-gap-coding-20261205.md)) | **525.9** | 392.1 | 1.34x |
| C1 404k coding decode (tok/s) | 220.1–223.9 on r68c, vLLM 271.8 that session ([E0/C1](benchmarks/reports/e0-r68c-c1-20261205.md)) | **331.2** | 278.5 | 1.19x |
| Six-client 404k prime, last first token (s) | 3,714.6 on 2026-11-25/26, 64-token chunks ([ledger](benchmarks/experiment-ledger.md#published-comparison-and-power-cap-2026-11-2526--report)) | **181.2** | 269.1 | 1.49x |
| Cold 505k prompt TTFT (s) | 438.1 on 2026-11-26, vLLM 52.9 ([ledger](benchmarks/experiment-ledger.md#wide-tp2-prefill-and-the-packs-s8b-kernel-2026-11-2627--report)) | **41.45** | 53.47 | 1.29x |
| 25k edits, C6 (tok/s) | 461.6 on 2026-11-26, vLLM 485–561 on another metric ([concurrent edits](benchmarks/reports/concurrent-edits.md)) | **733.4** | 447.2 | 1.64x |
| Prime burst, mean TTFT (s) | | 181.0 | **159.1** | 0.88x |
| Six cold 25.6k prompts sharing a prefix, slowest TTFT (s) | | 12.36 | **2.67** | 0.22x |

The final session had no faults: the Xid count was 519 before and after six boots ([BENCHMARKS.md, faults](docs/notes/benchmark-history.md#faults-1)).

The scorecard is the 2026-12-08 comparison and stays as measured. Two things changed after it (Phase H, §3):

- the shared-prefix row is now 3.47 / 3.42 s on White Whale against 2.7–3.1 s on vLLM
  ([session G](benchmarks/reports/session-g-20261211.md), [vLLM planning reference](benchmarks/reports/vllm-planning-reference-20261211.md));
- a coding-agent fixture at ~40–55k context, which the scorecard does not cover, is a vLLM lead (§6).

Phase I (2026-12-12/13) moved several rows again. The re-comparisons since: session V (2026-12-14, 1017 pack) and
session cmp-1214 (2026-12-15, 1214 pack, §6); the 2026-12-08 and session V tables are in the
[benchmark history](docs/notes/benchmark-history.md).

## 2. How we measured

The method is half the story. Most wrong turns in the ledger were measurement errors, not engineering errors.

### Rules

- **Controls on both sides.** Every candidate is bracketed by controls from the same session (A/B/A, or
  C/X1/X2/C/X3/C). The host "drifted ~3.5 % within one evening" ([ledger preamble](benchmarks/experiment-ledger.md)).
  Warm-bracket verdicts compare an arm only with its two neighbouring controls ([harness README](benchmarks/harness/README.md#what-carries-across-arms)).
- **Keep gains unless regression** (from 2026-11-27): keep a change that gains somewhere and is flat inside the
  control spread elsewhere; reject on a regression beyond noise ([ledger preamble](benchmarks/experiment-ledger.md)).
- **Two samples per arm** in the experiment rounds from 2026-12-05 (the "2-sample cap", e.g. in
  [F9](benchmarks/reports/f9-graph-stage-bc-20261206.md)). The final vLLM comparison used three fresh-boot runs per engine.
- **One change per experiment**, behind a default-off flag whose off path issues exactly the old calls (stated in each
  design note, e.g. [early staging](docs/notes/early-staging-2026-12-06.md)).
- **Promote on all gates, not on one number:** throughput, expert fills, VRAM floor, identity and faults; for
  prompt-path changes also the prime and cold single prompts (e.g. [r69](benchmarks/reports/r69-early-staging-fetch-split-20261206.md)).

### Gates

| Gate | What it checks | Source |
|---|---|---|
| Identity | sha256 of greedy outputs against frozen references: prime 6/6, C6 404k 18/18, C1 404k 3/3, 25k 2/2; from r79 also the 100k needle at depths 0.3 and 0.95 | [harness README](benchmarks/harness/README.md#warm-bracket-mode-warm_bracketsh), [r79](benchmarks/reports/r79-exactness-v3-20261208.md) |
| Faults | Kernel Xid count before and after, GPU core dumps armed, fatal log lines, a hang watchdog | [harness README](benchmarks/harness/README.md#hang-and-fault-capture-hang) |
| Lifetime | Poison boots: freed arena memory is poisoned and later reads are checked (1,159,329 checked returns for arena v2) | [E3/E4](benchmarks/reports/e3-e4-20261205.md) |
| Quality | GSM8K-200 197/200, HumanEval-164 159/164, needles at 100k and 400k; all 364 probe items identical from r68c to r77 | [r68c quality](benchmarks/reports/quality-r68c-20261206.md), [r78](benchmarks/reports/r78-quality-prefill-20261208.md) |

Identity is what makes small A/Bs possible. With bit-identical outputs, two arms do the same work token for token,
so a 1 % step-time difference belongs to the engine, not to the text. Speculative decoding makes this matter twice:
different text drafts differently, which changes throughput ([traps](#traps-that-produced-wrong-conclusions)).

### Instruments

- **Step timer.** `forward_ms` and the C1 step time are the stable measures. C6 aggregate tok/s moves ±8 % from wave
  to wave ([harness README, pitfalls](benchmarks/harness/README.md#pitfalls-we-hit)). Across the three final runs the
  C1 step varied 0.3 % and C6 forward time 5 % ([BENCHMARKS.md, spread](docs/notes/benchmark-history.md#run-to-run-spread-1)).
- **Critical-path idle ledger** (`benchmarks/harness/analysis/nsys_idle_ledger.py`). From a light Nsight trace it
  charges every idle nanosecond of each GPU to one cause and walks the critical path backward through kernels,
  copies, host calls and cross-GPU hops; it closes to 0.01 ms per device. Its main finding: each GPU idled 42–43 /
  37–38 ms of an 80 ms C6 step, but only 29.9 ms of the C6 step and 7.9 ms of the C1 step were idle on the critical
  path ([idle attribution](docs/notes/idle-attribution-2026-12-06.md)). Budgets come from the second number.
- **Conversion check.** The ledger predicted which kernel savings would reach the step. The multi-row scorer converted
  at 0.83–0.88; the one-tile dense change converted at ~0, because its owner half ran beside the peer half
  ([idle attribution §2](docs/notes/idle-attribution-2026-12-06.md)).
- **Roofline per kernel family** on the critical path. The expert pass ran at 93 % of its standalone peak at C6, so
  its lever is bytes, not the kernel. Attention, top-k selection and `expand_prepare` ran at 5–40 % of any roofline
  and were latency-bound ([kernel roofline r73](docs/notes/kernel-roofline-r73-2026-12-07.md)).
- **Plateau rule:** stop exact kernel work when the next item is worth < 0.3 ms at C1 and < 1 ms at C6. It was met
  after r77 ([open items](benchmarks/experiment-ledger.md#open-items-2026-12-09), [r77](benchmarks/reports/r77-warm-kernels-20261207.md)).
- **CPU models before GPU time:** a host-time replay for launch removal, a confidence-trace replay for gate policies,
  a schedule model for two session groups, a simulation for prefill interleave
  ([C1 launch removal](docs/notes/c1-launch-removal-2026-12-08.md), [r74](benchmarks/reports/r74-trace-scorer-alloc-20261207.md),
  [R4-10](docs/notes/r4-10-stage0-2026-12-06.md), [prefill interleave](docs/notes/prefill-interleave-2026-12-08.md)).

### Warm bracket mode

Warm mode boots and primes once, then flips dispatch-only flags through `POST /admin/flags`
([r77](benchmarks/reports/r77-warm-kernels-20261207.md),
[harness README](benchmarks/harness/README.md#warm-bracket-mode-warm_bracketsh), [runtime flags](docs/notes/runtime-flags-2026-12-07.md)).

| | Cold-boot arm | Warm arm |
|---|---|---|
| Time per arm | ~9.8 min: boot, a 404k prime, a second cold prefill in the C6 warm-up wave, then the measured phases | 94–99 s |
| 36 arms | ~353 min | 62.7 min |

- Warm controls agreed with each other to 0.00 ms (C1) and 0.06 ms (C6).
- `WW_FAST_ATTN_V2=0` reproduced r75's cold delta.
- Boot-time and prompt-path settings still need cold boots, and every warm winner was confirmed cold.

### Traps that produced wrong conclusions

| Trap | What happened | Source |
|---|---|---|
| First request after boot | The first prompt chunk after boot cost ~2.0 s instead of ~1.0 s; the "60k gap" to vLLM was mostly this. A boot warm-up (`WW_WARMUP`) removed it | [ledger, rounds 25–30](benchmarks/experiment-ledger.md#rounds-25-to-30-prompt-storage-and-peer-transfers) |
| Stored prefixes confound decode | A "600 tok/s" C4/C6 baseline restored prefixes from an old persistent tier whose arithmetic class made the model write more draftable, code-heavier edits. Raw decode without the drafter was equal, and the static layout was 4–17 % faster at equal state | [ledger, static placement](benchmarks/experiment-ledger.md#static-expert-placement-phase-1-2026-11-29--design) |
| Fixed prompts re-roll draftability | Any output-class change re-rolled the same 4–6 completions and their acceptance; `--vary` fixed it. "588 / 559" became 490 / 506 on varied content | [ledger, rounds 25–30](benchmarks/experiment-ledger.md#rounds-25-to-30-prompt-storage-and-peer-transfers) |
| Seeds and page cache | A reused seed restores from the disk prefix tier instead of prefilling; page-cache state carries over between arms and dominates TTFT; a C6 arm evicts the Engram pages and slows the next cold prompts | [ledger, cold prefill round 2](benchmarks/experiment-ledger.md#cold-prefill-round-2-2026-11-27), [prompt index selection](benchmarks/experiment-ledger.md#prompt-index-selection-2026-11-28) |
| A cuBLAS workspace changed one answer | r76's 8 MiB engine-owned workspace changed a GEMM algorithm on the prompt path and moved one 100k needle answer, invisible to every other fixture. r79 restored identity with 32 MiB and added the needle to the gate | [r78](benchmarks/reports/r78-quality-prefill-20261208.md), [r79](benchmarks/reports/r79-exactness-v3-20261208.md) |
| A test produced 500 Xids | A misaligned cache base in a new attention test faulted v1's own kernel (Xid 13 ×501 plus one Xid 43) and moved the counter 17 → 519. It was a test defect; every later session reads "519 → 519" | [r75](benchmarks/reports/r75-kernel-levers-20261207.md) |
| Profile DELAY drift | `profile.sh` `DELAY=218` was calibrated for a ~203 s prime; at r82's ~181 s it lands near the end of the second wave | [harness README](benchmarks/harness/README.md#pitfalls-we-hit) |
| Warm LMCache vs cold vLLM | A "vLLM 190 s" prime came from an LMCache that already held prompt blocks; fresh-tier vLLM primes took 447–472 s. Later vLLM arms each got a fresh LMCache directory | [gap report](benchmarks/reports/vllm-gap-coding-20261205.md), [benchmark history](docs/notes/benchmark-history.md) |
| The harness overrode the caller | A mixed-workload script exported its own `WW_TP2_ASYNC_PEER=1` after the caller's settings; a test override ran a 256 MiB pool and non-production placement | [ledger, rounds 34–42](benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials), [pool trap](benchmarks/experiment-ledger.md#benchmark-trap-transient-pool-size-in-the-override-2026-11-29), [rounds 31–32](benchmarks/experiment-ledger.md#rounds-31-to-32-production-profiles-and-vllm-comparisons) |
| A flag silently took the old path | `WW_RESIDENT_NOWAIT` only takes its branch with `WW_MOE_STATS` off, so an earlier rejection had measured the waiting path and was void | [F2](benchmarks/reports/f2-resident-nowait-20261205.md) |
| Tracer inflation | Backtraces inflated the 404k step from ~117 to 132 ms; traced `cudaFree` costs ~720 µs; traced C1 host time overstated the launch lever about threefold | [profile](benchmarks/reports/profile-coding-404k-20261205.md), [idle attribution](docs/notes/idle-attribution-2026-12-06.md), [C1 launch removal](docs/notes/c1-launch-removal-2026-12-08.md) |
| One seed base is one sample | Seeded T = 1 at C1 is near-deterministic (a repeat reproduced the terse arm's hash exactly), so session E's three plain controls were one draw and its terse arm one more. The terse gain (§5) came from that draw; paired runs over two seed bases showed no effect ([numbers](BENCHMARKS.md#throughput-by-content-class)) | [session E](benchmarks/reports/session-e-20261210.md), [ledger](benchmarks/experiment-ledger.md), "Think-style verification" |
| Replay vs fresh at C3 | Session D's C3 greedy reference replayed two clients from prompts its own C1/C2 passes had stored; a fresh C3 wrote different text, which looked like a prefix-grid or image regression. Neither: the round-7 head-parallel gate made prompt numerics depend on whether another session was decoding | [identity](benchmarks/reports/identity-concurrency-20261211.md) |
| First pass after a boot or a hold | A new text's first pass on a held engine ran 0.4–0.5 ms per step slower (16.05 against 15.66 ms); Phase I groups open with a discarded pass. Identity tests compared arms with the cold first request after `Model::open`; lazy module loading serialized the PDL probe's first launches | [session Q](benchmarks/reports/session-q-20261212.md), [session R](benchmarks/reports/session-r-20261213.md) |
| One closing control decided a gate | The PDL lean build gained +2.24 % over the opening control and +1.27 % over the closing one: the +1.5 % gate failed. C P C P C brackets at two seed bases then gave +1.83 to +1.91 % against the control average. A seeded T = 1 run is one draw (row above) | [session T](benchmarks/reports/session-t-20261213.md), [session U](benchmarks/reports/session-u-20261213.md) |
| A simulator nearly killed a winner | The expert-cache simulator predicted 35 % fewer planning misses for the planning-weighted cold plan, at the 40 % kill line, and coding misses doubling. Measured: −44.5 / −42.0 %, and coding misses fell 98.4 → 70.5 per step. The model assumed independent rows and missed token locality | [session AC](benchmarks/reports/session-ac-20261213.md), [round-2 note §14](docs/notes/planning-gap-round2-2026-12-13.md) |
| A CPU test started production | A stub-free test of a refused harness step ran from a worktree, reached the production checkout's `tools/ww up` and the real docker at 19:35 on 2026-12-13, and broke session AD's boot on the same GPUs. Tests now run in a sandbox with deny stubs (§3, Phase I, I6) | [ops pass 4, incident](docs/notes/code-review-ops-pass4-2026-12-13.md), [testing](docs/testing.md#test-sandbox) |
| `/proc/locks` names the wrong process | The GPU lock first trusted an owner line in the lock file, which any `exec 9>` truncates. `/proc/locks` names the exited `flock` child, not the holder, so the lock now decides from a scan of open descriptors | [ops pass 7](docs/notes/code-review-ops-pass7-2026-12-13.md), [ops pass 8](docs/notes/code-review-ops-pass8-2026-12-13.md) |
| One cargo target for several checkouts | Cargo decides freshness by file times, so a checkout could get another checkout's binary; the build wrapper runs `cargo clean -p` when the building checkout changes. In session AD another checkout's build cleaned the shared test binary within a minute, so the session built in its own `target/` | [`tools/ww_build.sh`](tools/ww_build.sh) header, [session AD](benchmarks/reports/session-ad-20261213.md) |
| `SHELLOPTS` with `onecmd` | A login shell that exports `SHELLOPTS` with `onecmd` makes a child `bash script.sh` run only its first line and exit 0, with no error. Scripts run as `env -u SHELLOPTS bash <script>` | [harness README](benchmarks/harness/README.md#requirements) |
| Dashboard maxima from mixed samples | `ww-top`'s maxima counted samples in which a short request started or finished: a "1 request max" read 998 tok/s. The prompt session maximum was the peak of a 5-second average and read 2,406 tok/s under a last big prompt of 3,418 | [dashboard guide](docs/dashboard.md), commits `a6c60726`, `375ee4eb` |

## 3. The journey in phases

### Phase A. Bring-up and correctness (2026-11-25 to 11-27)

**Bottleneck.** A correct engine first: checkpoint reader, 40-layer target, sparse attention with a compressed
cache, Engram lookup, EXL3 expert kernels, HTTP adapters ([development history](docs/notes/development-history.md)).

- The first build matched the first token on 4/4 reference prompts but 0/4 full continuations.
- Matching the deployed sm_120 attention byte format fixed the first token everywhere and one full continuation.

**Shipped** ([ledger, bring-up](benchmarks/experiment-ledger.md#bring-up-two-card-tuning-and-ceilings-2026-11-25--report-roofline-development-history)
unless noted):

| Change | Measured |
|---|---|
| Device-resident target, GPU sampler, packed MXFP8 dense | 25.75 → 44.50 tok/s single stream; 86 tok/s on a 256-token control |
| Learned drafter: the pack's MTP/DSpark head with a code-tuned overlay | 269.8 (released) vs 300.6 (code-tuned) tok/s; target-only 84.4 |
| Learned confidence cutoff 0.4 | verify rows 929 → 824 for the same 634 accepted; 260 → 270 tok/s |
| Staged expert split across both cards | 287.97 vs 260.14 / 259.64 tok/s |
| Joint six-client target, packed index scorer, radix dispatch | 336 → 399 tok/s on six coding clients; full windows 243 → 361 |
| LFU expert eviction | uploads per 404k wave 2,676 → 1,191 (−55.5 %); 278.1 vs 263.8 / 258.6 tok/s ([expert cache](benchmarks/reports/expert-cache.md)) |
| Shared packed KV rows on prefix restore | six 404k 296.6 vs 278.2 / 278.8; six 524k 287.7 vs 202.7 / 204.4 ([shared prefix](benchmarks/reports/shared-prefix.md)) |
| Output repetition as a draft source (`WW_OUTPUT_LOOKUP=repeated`) | C4 590.2 vs 463.7, C6 582.9 vs 505.2 ([concurrent repetition](benchmarks/reports/concurrent-repetition.md)) |
| 64-token prefix checkpoints, decoupled from the 8,192-token compute chunk | C4 / C6 +57.5 / +90.6 % on repeated 25k prompts ([prefix fix](benchmarks/reports/prefix-fix-benchmark-20261127.md)) |

The drafter is not a lookup table. It is the checkpoint's 3-layer MTP head with a rank-256 Markov head and a learned
confidence head; prompt and output lookup are a separate source chosen per round
([speculation study](docs/notes/speculation-acceptance-study-2026-12-07.md)).

**Rejected** ([ledger, earlier reports](benchmarks/experiment-ledger.md#earlier-reports-migrated), [concurrent edits](benchmarks/reports/concurrent-edits.md)):

- splitting all dense projections across both cards and direct remote expert reads (both slowed short coding);
- draft maximum 5 (−8.5 to −8.7 %);
- CPU host-expert overlap (C4 −6.7 %);
- Hyperflare-style depth calibration (−4.6 / −2.4 %);
- fixed and cost-aware shared draft budgets (−3 to −8 %);
- MoE-group CUDA graphs (±0.5 %).

### Phase B. Prefill: from 64-token chunks to a two-GPU prompt path (2026-11-26 to 11-30)

**Bottleneck.** With 64-token chunks cold prefill was 4.1–8.3× slower than vLLM (505k: 438.1 vs 52.9 s)
([ledger](benchmarks/experiment-ledger.md#wide-tp2-prefill-and-the-packs-s8b-kernel-2026-11-2627--report)). Profiles then
showed ([ledger, cold prefill round 2](benchmarks/experiment-ledger.md#cold-prefill-round-2-2026-11-27)):

- both GPUs idle 55 % of a 60k prompt;
- a host bounce of the layer-20 activation;
- synchronous peer copies.

**Shipped** (cold samples with same-seed controls):

| Change | Measured | Source |
|---|---|---|
| Decoder pruning (skip expiring work in layers 21–39 far from a snapshot) | 60k 43.6 vs 60.8 / 64.0 s | [ledger](benchmarks/experiment-ledger.md#cold-prefill-deferred-decoder-work-2026-11-26--report) |
| 8,192-token physical chunks on TP2 rank shards, FP8 index | 505k 164.4 s on the Nov 27 defaults | [ledger](benchmarks/experiment-ledger.md#recommended-default-headline-and-prefix-checkpoint-fix-2026-11-27--report-report) |
| Sampled-threshold exact top-512 | 196k 27.9 vs 34.2 / 31.7 s | [ledger](benchmarks/experiment-ledger.md#prompt-index-selection-2026-11-28) |
| Head-parallel prompt attention (heads 32–63 on the peer) | 196k 33.8 vs 41.9 / 35.4 s; turning it off later cost +17 to +23 % | [ledger](benchmarks/experiment-ledger.md#head-parallel-prompt-attention-2026-11-28) |
| Static expert placement, one S8B group per device per layer (round 19) | tails after a C6 wave 1k–16k 0.33–2.32 s against ~0.6–4.2 s; zero expert uploads per chunk | [ledger](benchmarks/experiment-ledger.md#static-expert-placement-phase-1-2026-11-29--design) |
| GPU prompt router, async prefix store, half-precision staging, 4 slices, transfer-stream collect (round 20) | fresh 60k / 196k 9.3 / 25.8 → 7.8–7.9 / 21.8–21.9 s | [ledger](benchmarks/experiment-ledger.md#static-expert-placement-phase-1-2026-11-29--design) |
| Concurrent `wo_b` halves, fused finish, FP16 peer sums, fused rotation, BF16 residual streams, 12k chunks (rounds 25–29) | fresh 196k 20.63 → ~16.3 s | [ledger](benchmarks/experiment-ledger.md#rounds-25-to-30-prompt-storage-and-peer-transfers) |
| Persistent peer flash pages, 4-slice collect and `wo_b`, boot warm-up (round 30) | 505k 48.1 → 44.13 s; six × 404k 275 s | [ledger](benchmarks/experiment-ledger.md#rounds-25-to-30-prompt-storage-and-peer-transfers) |
| Drop prompt rank shards after prompts (round 31) | six × 404k 203 s (vLLM 265–287 then) | [ledger](benchmarks/experiment-ledger.md#rounds-31-to-32-production-profiles-and-vllm-comparisons) |

Two of these changed the output class on purpose (FP16 peer sums, BF16 residual streams). Both passed GSM8K and
HumanEval first; BF16 streams flipped one HumanEval item (159 vs 160 of 164) and were kept on the owner's preference
([ledger, rounds 25–30](benchmarks/experiment-ledger.md#rounds-25-to-30-prompt-storage-and-peer-transfers)).

**Rejected, with reasons** ([ledger, cold prefill round 2](benchmarks/experiment-ledger.md#cold-prefill-round-2-2026-11-27),
[prompt index selection](benchmarks/experiment-ledger.md#prompt-index-selection-2026-11-28),
[earlier CPU expert and scheduling trials](benchmarks/experiment-ledger.md#earlier-cpu-expert-and-scheduling-trials)):

| Idea | Reason |
|---|---|
| 12k and 16k chunks on the early path | Slower, and 16k faulted |
| A full-slot path for every prompt before static placement | ~1.9 s vs ~1.0 s per chunk |
| Event-ordered peer copies on round 11 | Xid 31; re-gated safely on round 12 |
| A pinned host expert tier | 0 hits within one process |
| Preloading layers | Evicts Engram pages |
| An Engram random-read hint | Synchronous gathers made random NVMe reads cost more |
| `mlock` of the Engram tables | Helps after decode, costs ~1–2 s fresh, not deployed |
| Any owner/peer expert split other than even | Monotonically worse |

### Phase C. Expert placement and the cache (2026-11-26 to 12-05)

**Bottleneck.** At C6 the step is dominated by expert weight reads; every miss is a 13.3 MB upload on the critical
path, and essays or long prompts push decode-hot experts out.

**Shipped:**

| Change | Measured | Source |
|---|---|---|
| LFU with lifetime counts (oracle bound 771 uploads per wave, LFU 1,191, LRU 2,676) | see Phase A | [expert cache](benchmarks/reports/expert-cache.md) |
| Decode misses evict TP2 rank shards first | C6 after a 189k prompt 179–331 → 273–532 tok/s | [shard eviction](benchmarks/reports/expert-shard-eviction-20261127.md) |
| 88 GiB cache with a 4 GiB reserve | C4 535.0 vs 499.0 / 500.5 | [C4/C6 round 3](benchmarks/reports/c46-round3-20261127.md) |
| GPU-resident routing and expert dispatch (round 14) | C4 +13 %, C6 +4 % | [ledger](benchmarks/experiment-ledger.md#decode-gpu-resident-routing-and-expert-dispatch-2026-11-29--design-and-outcome) |
| Static hot set plus pinned host cold set (round 19) | C6 +13–17 % at equal state; decode without the drafter +9 % | [ledger](benchmarks/experiment-ledger.md#static-expert-placement-phase-1-2026-11-29--design) |
| Pinned experts taken out of the eviction scan (round 36) | 400k essays +7 % | [ledger](benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials) |
| Expert headroom 2 → 1 GiB with allocate-first (round 43) | median 101k 206.6 → 224.0, 401k 185.6 → 201.25 tok/s | [ledger](benchmarks/experiment-ledger.md#round-43-allocator-and-release-gates) |

**Rejected:**

- **CPU experts for decode, as built.**
  - On 2026-11-26: 266.4 vs 297.2 / 298.8 tok/s at six 404k, with 0–4 of 36 outputs identical to GPU
    ([CPU experts](benchmarks/reports/cpu-experts.md)).
  - With asynchronous promotion: −3 to −5 %; on round 38: flat; with sync-free decode: worse
    ([ledger](benchmarks/experiment-ledger.md#earlier-cpu-expert-and-scheduling-trials),
    [rounds 34–42](benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials)).
  - Why: the pool served a miss about as slowly as the upload it replaced, and the per-layer route read-back stayed.
  - vLLM gains +10.8–15.7 % from its CPU experts ([concurrent edits](benchmarks/reports/concurrent-edits.md)); here the
    pinned hot set leaves few misses for them to take.
- **Re-planned hot sets.** A plan fitted to 404k coding gained +5.2 % there but lost 4.3–5.0 % on 25k edits with
  fills ×2.44; a code-plus-prose plan gained 4 % on essays and lost 5.5 % on 25k. A fixed pinned set trades one
  workload for another ([E0–E2](benchmarks/reports/e0-e2-20261205.md),
  [ledger](benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials)).
- **Expert prefetch from a lookahead router:** 400k −9 to −16 %, 25k −8.6 %. The extra router, read-back and
  speculative uploads cost more than they hid ([ledger](benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials)).

### Phase D. Memory, lifetimes and the Xid 31 hunt (2026-11-27 to 12-05)

**Bottleneck.** Intermittent copy-engine and MMU faults (Xid 31) stopped runs. Several real lifetime bugs were
found and fixed along the way:

| Fault | Cause | Fix |
|---|---|---|
| ~44 % of fresh processes faulted on the first cold request | A pooled `compact` buffer freed while GPU 2's copy engine still wrote into it | Keep it until the next router read ([ledger](benchmarks/experiment-ledger.md#stability-xid-31-copy-engine-fault-2026-11-27)) |
| TP2 prompts after decode faulted in 4 of 5 runs | A peer push into a transient that the host could `cudaFree` | Pull on the consumer's stream, round 16 ([ledger](benchmarks/experiment-ledger.md#tp2-collect-peer-side-push-raced-with-the-owners-free-2026-11-29)) |
| Deterministic fault after a 7.3k prompt | A GPU with no routed experts in a layer ran the previous layer's descriptors | Skip empty sides, round 18d ([ledger](benchmarks/experiment-ledger.md#earlier-cpu-expert-and-scheduling-trials)) |
| Faults with stream-ordered transients (rounds 37–41) | Async frees ordered only after the legacy streams while side streams still read | Rolled back; async TP2 peer prefill off ([ledger](benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials)) |

One fault survived all of that. The hunt, in order:

1. On 2026-12-04, fences, slot-free ordering and allocation gates did not stop it and cost up to 56.6 % of decode
   ([ledger, round 67](benchmarks/experiment-ledger.md#round-67-physical-headroom-before-moe-kernel-scratch-growth-2026-12-04-utc)).
2. A release trace of every allocation showed the faulting address had never been mapped in the process: a bad pointer
   value, not a use-after-free ([release trace, coding prime](benchmarks/reports/release-trace-coding-20261205.md)).
3. A GPU core dump then named the kernel: the head-parallel prompt attention passed an LSE stride of 64 into a 32-head
   workspace, so LSE floats overwrote window indices that the same launch was reading
   ([core analysis](benchmarks/reports/release-trace-core-20261205.md), [fix note](docs/notes/flash-mla-lse-stride-fix-2026-12-05.md)).
4. After the fix a model-free canary fails on the old code, and 17 of 17 cold primes were clean against a pre-fix rate of
   3 in 42 ([validation](benchmarks/reports/lse-stride-fix-validation-20261205.md)).
5. The stream-wide slot fence built during the hunt was removed, and no later session recorded a new Xid outside the
   r75 test defect (§2).

The memory side produced its own fixes
([ledger, rounds 34–42](benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials),
[round 56](benchmarks/experiment-ledger.md#round-56-smaller-scratch-preflight-with-2-gib-expert-headroom-2026-12-03)):

- deferred and all-device frees (rounds 18b and 34);
- evict-until-free on an OOM retry (round 35b);
- physical preflight of large scratch (rounds 51–56).

### Phase E. The decode critical path (2026-12-05 to 12-08)

On 2026-12-05 vLLM led the production workload: C6 404k coding 430.4 against 275.6 tok/s. Tokens per step were
about equal (~4.6 vs ~4.8 per sequence), but a native target pass took 99–102 ms against 64–71 ms per vLLM step
([gap report](benchmarks/reports/vllm-gap-coding-20261205.md)). The gap was step time, not drafting.

**E1. Host allocator churn.** The profile showed both GPUs idle 56.3 ms of a 116.9 ms traced step, 852 `cudaFree`
per step from `capacity()` reclaiming transients that the next layer re-allocated, and 43.3 ms per step in expert
acquisition ([profile](benchmarks/reports/profile-coding-404k-20261205.md)).

| Change | Measured | Source |
|---|---|---|
| Lazy capacity query (`WW_LAZY_CAPACITY`, r68a) | C6 coding +5.5 to +8.5 %, allocations 704 → 456 per step; 400k essays +7 to +10 % | [allocator flags](benchmarks/reports/alloc-flags-coding-20261205.md), [gates](benchmarks/reports/lazy-capacity-gates-20261205.md) |
| One all-stream fence per reclaim (`WW_FREE_BATCH`, r68b) | +4.1 to +5.0 % (313–315 tok/s), 3 of 3 brackets | [r68 flags](benchmarks/reports/candidate-r68-flags-20261205.md) |
| Decode arena v2: per-step bump arena with same-stream reuse, 128 MiB (r68c) | +10.4 to +11.8 %, forward 70.7 → 62.1 ms, 25k +6.1 to +6.6 % | [E3/E4](benchmarks/reports/e3-e4-20261205.md), [design](docs/notes/decode-arena-v2-2026-12-05.md) |

Two of these rows had failed in an earlier form:

- **Arena v1 had lost** (25k −12 to −14 %, fills ×3.2): its all-stream reader fence made it hold two to three layers of
  transients. v2 relies on stream order alone, so its working set is the live peak
  ([arena A/B](benchmarks/reports/arena-ab-20261205.md), [v2 note](docs/notes/decode-arena-v2-2026-12-05.md)).
- **Lazy capacity itself had been rejected** on round 35b (+1 %, inside noise, on 400k essays); once the allocator was
  the bottleneck it was worth 7 % ([ledger, rounds 34–42](benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials)).

**E2. Critical-path idle.** After the arena, C1 404k was compared for the first time
([E0/C1](benchmarks/reports/e0-r68c-c1-20261205.md)):

| C1 404k | White Whale | vLLM |
|---|---:|---:|
| tok/s | 220–224 | 271.8 |
| Step | 26.6 ms | 18.2–18.6 ms |
| Tokens per step | 5.9 | 5.0 |

- The idle ledger showed the kernels on the C1 path already summed to 18.9 ms, so only idle removal was left, and that
  each layer made about six cross-GPU hops ([idle attribution](docs/notes/idle-attribution-2026-12-06.md),
  [round 4](docs/notes/vllm-gap-round4-2026-12-06.md)).
- R4-1 tested the hop hypothesis: with TP dense off at equal chunk size the C1 step fell 1.78 ms and C6 forward
  4.95 ms, but that configuration cannot ship (prompt chunks ≤ 512, prime +125 %) ([R4-1](benchmarks/reports/r4-1-tp-dense-20261206.md)).
- The next rounds removed the same latency and kept TP.

| Change | Measured | Source |
|---|---|---|
| Solo drafter width 9 (`WW_SPEC_K_SOLO`, r68d) | C1 +3.2 %; K=9 for every step had cost 25k −3.3 % | [R3-4a](benchmarks/reports/r3-spec-k-solo-20261206.md) |
| Early route/x staging before the shared expert (r69) | C1 +4.7 % alone | [r69](benchmarks/reports/r69-early-staging-fetch-split-20261206.md), [note](docs/notes/early-staging-2026-12-06.md) |
| Fetch hiding: resident experts launch before the misses land (r69) | C6 forward −5.1 ms alone; fetches on the path 6.4 → 1.5 ms | [r69](benchmarks/reports/r69-early-staging-fetch-split-20261206.md), [note](docs/notes/fetch-hiding-2026-12-06.md) |
| Hop fusion: P2P stores and flag pollers for staging and TP (r70) | with the next two rows: C1 step 26.45 / 26.27 → 23.74 ms, C6 forward 61.06 → 54.96 ms; hop latency on the C1 path 2.39 → 0.44 ms | [r70](benchmarks/reports/r70-c1-levers-20261206.md), [design](docs/notes/r4-9-hop-fusion-2026-12-06.md) |
| Hyper-connection tail on a side stream (r70) | owner-expand tail on the path 0.66 / 1.40 → 0.09 ms | [r70](benchmarks/reports/r70-c1-levers-20261206.md) |
| Prompt-buffer release after prompts (r70) | ~7.7 GiB released per 404k turn; coding fills ×0.59 | [r70](benchmarks/reports/r70-c1-levers-20261206.md) |
| Hop fusion for the collect, push variant (r71) | C1 23.03 ms (275.2 tok/s), C6 forward 53.76 ms | [r71](benchmarks/reports/r71-collect-rows-20261206.md) |
| Cached free-memory estimate and lite acquire (r73) | C6 forward −1.2 ms; `cudaMemGetInfo` on the path 0.58 → 0.03 ms | [r73](benchmarks/reports/r73-host-upload-argmax-20261207.md), [note](docs/notes/c6-host-path-2026-12-06.md) |
| Attention uploads and the route read-back on a copy stream (r73) | with the row above: C1 22.48 ms (282.0 tok/s), C6 forward 52.16 ms | [r73](benchmarks/reports/r73-host-upload-argmax-20261207.md), [note](docs/notes/upload-stream-2026-12-07.md) |

**E3. Kernels, once the path was kernel-bound.** By r73 most of the critical path was kernels (C6: 58.6 of 65.9 ms
traced). The roofline ranked the attention core, indexer top-k selection, owner dense projections, `expand_prepare`,
the indexer scorer and the router dots, each with a bit-exact mechanism ([kernel roofline](docs/notes/kernel-roofline-r73-2026-12-07.md)).

| Change | Measured | Source |
|---|---|---|
| Multi-row indexer scorer (`WW_DECODE_INDEX_MMA=3`, r74) | C1 22.51 → 22.23 ms, C6 forward 53.40 / 53.04 → 51.68 ms | [r74](benchmarks/reports/r74-trace-scorer-alloc-20261207.md) |
| r75 set: `expand_prepare` load hoisting, weight-stationary router with register top-k, attention core v2, batched radix top-k selection, exact expert grids, fused q/kv prep, split argmax, one-tile dense up to 48 rows | together: C1 22.27 → 19.52 ms (324.6 tok/s), C6 forward 51.1 → 41.29 ms (510 tok/s), 25k 727 vs 587 | [r75](benchmarks/reports/r75-kernel-levers-20261207.md) |
| Indexer score epilogue, 8-token head tiles, weight-stationary dot tiles (r77) | C1 18.66 / 18.67 ms (331.4 tok/s) | [r77](benchmarks/reports/r77-warm-kernels-20261207.md) |
| Attention core v3 for launches of ≥ 16 rows (r79) | C6 forward −0.4 ms (warm); attention family on the C6 path 1.75 → 1.46 ms | [r79](benchmarks/reports/r79-exactness-v3-20261208.md) |

The largest single r75 item was the attention core (C6 forward 48.05 ms alone against 51.09–51.24)
([r75](benchmarks/reports/r75-kernel-levers-20261207.md), [roofline](docs/notes/kernel-roofline-r73-2026-12-07.md)). Before r75 it:

- ran at 5.5 % of tensor peak;
- reconverted FP32 queries for every MMA;
- gathered keys one CTA at a time.

The top-k selection family went from 744 to 57 launches per C6 step. After r77 the plateau rule was met.

**E4. Speculation policy.** The acceptance study found the drafter already strong at C1 (7.35 proposed, 5.39
accepted per round) and each extra verify row costing ~1 ms at C1 ([speculation study](docs/notes/speculation-acceptance-study-2026-12-07.md)).

- A threshold-0 trace boot let gate policies be replayed on the CPU.
- The replay's top policy (`survival:0.25/fixed:0.5`, predicted C1 +2.65 %) lost on the GPU (C1 317.0 against
  324.2 / 324.8 tok/s).
- A combined policy (`fixed:0.4+survival:0.2/fixed:0.5+survival:0.2`) won 328.0 and was promoted.
- After the r75 kernels a verify row cost only 0.68–0.85 ms against the 1.24 ms the replay was calibrated on, which
  halved the predicted gains ([r74](benchmarks/reports/r74-trace-scorer-alloc-20261207.md),
  [r76](benchmarks/reports/r76-gate-policy-contexts-20261207.md), [note](docs/notes/confidence-gate-policy-2026-12-07.md)).

### Phase F. Prefill, second pass (2026-12-07 to 12-08)

**Bottleneck.** The r78 profile of the 204 s prime ([r78](benchmarks/reports/r78-quality-prefill-20261208.md),
[prefill profile](docs/notes/prefill-profile-2026-12-08.md)):

- strict round robin, one 12,288-row chunk per session per step;
- both GPUs busy ~95 s, owner alone ~50 s, peer alone ~26 s, neither ~34 s (28 s of it exposed copies);
- a chunk cost 876 ms plus 0.69 ms per 1k positions for the indexer.

| Change (r82) | Prime (controls 204.7–205.6 s) | Source |
|---|---:|---|
| Prompt indexer v2: taller tiles, FP8 multi-row scorer, radix top-512 (indexer 147 / 157 → 48 / 55 ms per chunk per GPU) | 185.9 s | [r82](benchmarks/reports/r82-prefill-kernels-20261208.md), [note](docs/notes/prompt-indexer-v2-2026-12-08.md) |
| Owner-only work moved off the owner (`WW_PROMPT_PEER_WORK`) | 203.7 s | [r82](benchmarks/reports/r82-prefill-kernels-20261208.md), [note](docs/notes/prompt-owner-rebalance-2026-12-08.md) |
| Async prefix stores (store gaps 2.74 → 1.03 s) | 203.4 s | same |
| Sliced Engram return | 203.5 s | same |
| All four | **182.6 s (−11 %)**; 505k 39.5–41.6 s | same |

**Rejected** ([r80](benchmarks/reports/r80-prefill-round-20261208.md), [r82](benchmarks/reports/r82-prefill-kernels-20261208.md)):

- copy hiding: prime −0.8 s against a −10 s gate; the freed copy time went to exposed cold-expert uploads,
  +41 ms per chunk;
- two prompt lanes: pair/serial wall 0.89–0.98 against a ≤ 0.85 gate, because one host thread blocks per lane;
- chunk 16384: prime 208.6 s, outputs changed, two scratch OOMs;
- arrival-order scheduling v1–v3 (§5).

### Phase G. Robustness and operability (2026-12-07 to 12-09)

- **Prefill scratch evict-and-retry** (r81). A dense prompt-scratch regrow had no recovery path and returned HTTP 500
  on a first chunk after decode pressure; fixed and promoted with request-error logging
  ([r81](benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md), [note](docs/notes/prefill-scratch-recovery-2026-12-08.md)).
  The final session logged 27–34 recovered MoE allocation retries per run, none exhausted ([BENCHMARKS.md, faults](docs/notes/benchmark-history.md#faults-1)).
- **Eager side contexts and a tracked cuBLAS workspace** (r76, r79). cuBLAS's default 64 MiB workspace per handle,
  created lazily in the first decode step, had broken the free-memory estimate
  ([r74](benchmarks/reports/r74-trace-scorer-alloc-20261207.md), [note](docs/notes/eager-side-contexts-2026-12-07.md)).
- **Runtime flags endpoint** (`/admin/flags`), the basis of warm brackets ([note](docs/notes/runtime-flags-2026-12-07.md)).
- **`WW_*` rename and portability:** the r82 engine under the new names, bit-identical; GPU selection by `WW_GPUS`
  ([validation](benchmarks/reports/ww-env-validation-20261209.md), [portability](docs/notes/portability-2026-12-09.md),
  [rename plan](docs/notes/rename-white-whale-2026-12-09.md)).
- **Dashboard** `ww-top` ([dashboard guide](docs/dashboard.md)).

### Phase H. The coding-agent workload (2026-12-09 to 12-11)

**Bottleneck.** The published C1/C6 figures decode code. A live omp session (planning a Vite/Three.js app, thinking
on, T = 1, ~50k context) ran at ~130 tok/s at C1 ([BENCHMARKS.md, live probes](BENCHMARKS.md#throughput-by-content-class)):

- its step was normal (~15 ms);
- its drafts were short: ~1.07 accepted per step, against 5.7 on a tight code file.

From here the campaign optimised for coding-agent sessions rather than the 404k fixtures.

**Fixtures and diagnosis.** `tools/app_build.py` drives two task sets at ~40k history with tool round trips
([harness README](benchmarks/harness/README.md#app-phase-app-building-agent-fixture)):

- the **app-building set** (three tasks): 239.0 tok/s at C1 greedy, 4.27 tokens per step; its "thinking" is mostly
  code, so it drafts far better than the live session ([app baseline](benchmarks/reports/app-baseline-20261209.md));
- the **planning set** (four design-reasoning tasks): its prose requests at T = 1 reproduce the live regime, 1.26
  accepted per step at 136 tok/s; the whole set runs 197.2 tok/s at T = 0 and 160.9 at T = 1 (−18 %)
  ([planning set](benchmarks/reports/app-planning-20261210.md)).

The confidence gate empties only 0.74 % of solo steps on the app set and 2.7–2.8 % on the planning set, so the loss
is in drafted rounds with short accepted chains, not in empty ones. That ruled out the low-confidence levers (§5)
before any GPU bracket.

**Policy decisions (user, 2026-12-10)** ([ledger, open items](benchmarks/experiment-ledger.md#open-items-2026-12-09)):

- reasoning samples at the request's temperature (`WW_THINKING_TEMPERATURE` stays unset; a per-request override
  remains);
- lenient (typical) acceptance stays off;
- a drafter retrain is the last resort: the shipped model files stay untouched
  ([plan](docs/notes/reasoning-drafter-2026-12-10.md)).

**Shipped:**

| Change | Measured | Source |
|---|---|---|
| Speculative sampling for T > 0 (`WW_SPEC_SAMPLING=1`): the chain is drawn from the drafter's distribution and verified with the exact accept-or-resample rule (session C) | Planning T = 1: 149.4 / 154.2 → 159.5 tok/s (+3.4 to +6.7 %); default set 196.6 / 203.5 → 217.9 (+7.1 to +10.8 %, content-confounded); greedy hashes unchanged; GSM8K-200 at T = 1 97.5 → 98.5 % | [session C](benchmarks/reports/session-c-20261210.md), [note](docs/notes/spec-sampling-2026-12-10.md) |
| Prefix grid (`WW_PREFIX_GRID=1`): restore at every chunk multiple, not only the last (session D) | Crossing-turn TTFT 2.86 → 1.88 / 1.90 s (12,288 rows saved each); 47/47 request hashes equal | [session D](benchmarks/reports/session-d-20261210.md), [note](docs/notes/prefix-grid-2026-12-09.md) |
| Head-parallel prompt attention also beside decoders (`WW_HEAD_PARALLEL_MIXED=1`) | Fresh planning C3 = solo per client 12/12 task hashes (controls 1/12); fresh prompts during decode = solo 12/12 (controls 11/12); Σ TTFT of fresh prompts during a six-client decode wave 15.81 / 16.13 → 12.97 s (−18 %); decode and guards flat | [head-parallel mixed](benchmarks/reports/head-parallel-mixed-20261211.md) |
| Shared-prefix dedup (`WW_PREFIX_SHARE=1`): concurrent prompts with a common prefix compute it once (session G) | Six cold 25.6k edits: slowest first token 12.33 / 12.40 → 3.47 / 3.42 s, rows computed 153,900 → 31,020, identity 14/14; six shared 404k prompts: first token 36.6 s (cold prime 180.9 s), RAM tier 6.33 of 6.44 GB | [session G](benchmarks/reports/session-g-20261211.md), [note](docs/notes/shared-prefix-dedup-2026-12-10.md) |

The head-parallel row came out of an identity investigation (§2, traps;
[identity](benchmarks/reports/identity-concurrency-20261211.md), [ledger](benchmarks/experiment-ledger.md), "Head-parallel prompt attention in mixed steps"):

- Round 7 had gated head-parallel prompt attention off in steps with an active decoder, on one mixed-traffic sample
  (TTFT +5–7 %, decode in the spread).
- The gate had no fault, memory or correctness reason.
- The gathered fallback is not bit-identical to the split, so a request's greedy text depended on whether another
  session decoded during its prefill.

**Where the planning gap is.** A vLLM run on the same fixture, seeds and GPUs put it ahead on planning text with the
*released* DSpark head ([vLLM planning reference](benchmarks/reports/vllm-planning-reference-20261211.md)):

- T = 1: 188 against 161–167 tok/s; C3 aggregate 305.5 against 240.
- Per proposed position the two drafters accept the same: cut at White Whale's ~2.9 proposed drafts, vLLM's
  per-position curve gives ~1.7 accepted, what White Whale gets.
- The difference is chain length at equal step time: vLLM verifies its full 5-draft chain (6 rows) in 16.9–17.4 ms;
  White Whale's solo step is 16.6–17.6 ms with ~4 rows.
- Each extra row costs White Whale ~0.9 ms (traced, an upper bound), so its gate cuts chains at ~3 drafts.
- A retrained head would not close this gap; a cheaper verify row would.

**Rejected or parked:** gate levers, low-confidence tree speculation, a retrieval drafter, a per-segment released
head, the adaptive draft, decode-priority prefill interleave, a larger idle-prefill cap, lenient acceptance, thinking
temperature 0, the terse thinking style and a CPU-specific build (§5).

### Phase I. Planning decode, prompt-side gaps and a code review (2026-12-12 to 12-13)

**Starting point.** After Phase H vLLM still led on four coding-agent measures:

| Measure | White Whale | vLLM | Source |
|---|---:|---:|---|
| Planning C1, T = 1 (tok/s) | 161.8 | 188.0 | [planning-gap ledger](docs/notes/planning-gap-ledger-2026-12-12.md) |
| Matched user-turn TTFT, median (s) | 1.04 / 1.20 | ~0.2 | [session S](benchmarks/reports/session-s-20261213.md), [CHANGELOG](CHANGELOG.md) |
| Six cold 25.6k edits sharing a prefix, slowest first token (s) | 3.46 / 3.54 | 2.67 | [session W](benchmarks/reports/session-w-20261213.md) |
| Six cached ~401k contexts, last first token (s) | 2.46 / 2.95 | 1.45 | [session Y](benchmarks/reports/session-y-20261213.md) |

Thirteen GPU sessions (Q to AD; session V, the vLLM re-comparison, paused after N1 and V1) worked through them
([ledger, sessions Q–AD](benchmarks/experiment-ledger.md)). Decode levers were bracketed against controls on both
sides at two T = 1 seed bases (1000 and 20261210) on identical text.

**Promoted** (each image is in the [CHANGELOG](CHANGELOG.md); outputs bit-identical unless the row says otherwise):

| Change | Image | Measured | Source |
|---|---|---|---|
| Split sampled verification (`WW_SPEC_VERIFY_SPLIT=64`): 64 GPU blocks per verify row instead of one | `cc596d8` | Planning C1 T = 1 step −0.32 to −0.40 ms, +2.0 to +2.5 % | [session Q](benchmarks/reports/session-q-20261212.md) |
| Own-output reuse, round 5 (`WW_IDLE_OWN_OUTPUT=1`) | `34713c6` | Matched user-turn median 1.04 / 1.20 → 0.24 / 0.25 s; multi-turn greedy texts change | [session S](benchmarks/reports/session-s-20261213.md) |
| PDL on the decode step's same-stream chains (`WW_PDL=1`) | `e2b992d` | Planning C1 T = 1 +1.83 to +1.91 %, step −0.30 ms; 2,452 launches per step | [session U](benchmarks/reports/session-u-20261213.md) |
| Share extents at a common cold step end (`WW_PREFIX_SHARE_EXTENT=step`) | `f82531f` | Six cold 25.6k edits 3.46 / 3.54 → 2.63 / 2.63 s | [session W](benchmarks/reports/session-w-20261213.md) |
| Chain eviction in the RAM prefix tier (`WW_PREFIX_EVICT=chain`) | `c7d35c8` | First warm C6 wave after the prime 511.4 → 542.9 tok/s (+6.2 %), wave-1 restores 5/1 → 6/0 RAM/disk | [session X](benchmarks/reports/session-x-20261213.md) |
| Async disk restores, exact fast tokenizer, XXH3 checksums (`WW_PREFIX_RESTORE_ASYNC=1`, `WW_TOKENIZER=fast`) | `7e6a429` | Six cached ~401k contexts 2.46 / 2.95 → 0.82 s | [session Y](benchmarks/reports/session-y-20261213.md) |
| Normaliser prefetch in the split verify (`WW_SPEC_VERIFY_PREFETCH=8`) | `3e03ef8` | Planning step −0.20 / −0.15 ms | [session AA](benchmarks/reports/session-aa-20261213.md) |
| Hop waits fused into their consumer kernels (`WW_DECODE_FUSE=hop`) | `bccab1e8` | Planning step −0.24 / −0.17 ms, ~284 launches fewer per step | [session AB](benchmarks/reports/session-ab-20261213.md) |
| Planning-weighted cold plan (`WW_COLD_PLAN=/plans/cold-planning.json`) and queue pins (`WW_PREFIX_QUEUE_PIN=1`) | `a6c6072` | Planning misses per step −44.5 / −42.0 %, step −0.53 / −0.52 ms; pins remove the last synchronous restore fallback | [session AC](benchmarks/reports/session-ac-20261213.md) |
| The review fixes, settings unchanged | `4c1fe9e` | Planning step −0.094 / +0.007 ms against `a6c6072`, identical texts | [session AD](benchmarks/reports/session-ad-20261213.md) |

#### I1. The decode step on planning text

Round 1 of the planning-gap ledger split vLLM's lead (188.0 against 161.8 tok/s) into 43 % T = 0 step cost at equal
rows, 36 % the T = 1 sampling path, 8 % the drafter head and smaller parts. Session O's trace put 0.617 ms of the
sampling path in one kernel: `spec_verify_rows` ran one block per row over the whole vocabulary
([planning-gap ledger](docs/notes/planning-gap-ledger-2026-12-12.md)).

- **Split verification (session Q).** The verify runs as three launches with the normalisers in the single block's
  order, so it is bit-identical by construction. 64 blocks per row won; keeping the draft ids on the GPU added only
  −0.04 / −0.02 ms and was not promoted ([session Q](benchmarks/reports/session-q-20261212.md)).
- **PDL (sessions R, T, U).** Each converted kernel is compiled twice; the plain instantiation keeps the pre-PDL SASS.
  - Session R: −0.36 to −0.51 ms per planning step, but the image cost +1.2 to +1.5 % with the flag off, so the merge
    gate failed ([session R](benchmarks/reports/session-r-20261213.md)).
  - Session T: the lean build removed the flag-off cost, but +2.24 / +1.27 % against the two controls missed the
    +1.5 % gate on the closing side ([session T](benchmarks/reports/session-t-20261213.md)).
  - Session U: five-arm C P C P C brackets at both seeds gave +1.83 to +1.91 % and promotion
    ([session U](benchmarks/reports/session-u-20261213.md), [note](docs/notes/pdl-decode-2026-12-12.md)).
- **Decode graphs at planning contexts: killed (session Q).** Bit-identical, but +1.49 / +1.54 ms per planning step
  against eager launches ([note](docs/notes/decode-graph-50k-2026-12-12.md)).
- **Decode expert balance: not promoted (session Q).** Replicas of hot experts on the lighter GPU gave −0.13 / +0.03
  and −0.14 / −0.08 ms (two variants, seed 1000, against the two neighbouring controls); the gate was −0.15 ms at
  both seeds ([note](docs/notes/expert-balance-2026-12-12.md)).

After PDL planning C1 T = 1 stood at 168.8 / 166.7 tok/s against vLLM's 188 (session U). Round 2 (I5) took it from
there.

#### I2. Agent turns: own-output reuse

A user turn re-sends the previous prompt plus the engine's own answer, and White Whale re-prefilled those ~8k tokens
(~1.4–1.6 s per user turn) ([ledger, open items](benchmarks/experiment-ledger.md#open-items-2026-12-09),
[turn-TTFT note](docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md)). Own-output reuse prefills the next turn, as
the client will re-send it, at idle on the cold step rule, so a restore equals a cold prefill. The earlier rounds
(sessions N, P, R) were exact but failed a speed or cost gate.

- **Round 4 (session R):** matched user turns 0.215–0.274 s against 0.93–1.51 s, but a Codex-like client was proven
  by one exact re-send of an empty-reasoning turn, and a drop-reasoning client waited 161 ms once behind a replay
  admitted 10 ms after its request arrived ([session R](benchmarks/reports/session-r-20261213.md)).
- **Round 5 (session S), promoted.** The proof semantics ([CHANGELOG](CHANGELOG.md), `34713c6`;
  [review](docs/notes/own-output-r5-2026-12-13-review.md)):
  - a conversation is replayed only after an exact re-send of a turn with a non-empty reasoning, or when its first
    prompt already shows a re-sent reasoning in a tool-call turn;
  - an exact re-send of an empty-reasoning turn is neutral;
  - clients that drop the reasoning get no replay and never wait, and no replay step starts while a request is
    arriving.
- **Costs that ship with it:** end clips change multi-turn greedy texts (restored = cold still holds), so cached
  conversations start cold once; disk writes rose 8.70 → 12.68 GB at six sessions (session R); thinking-off
  conversations are never proven, so they get no reuse ([ledger](benchmarks/experiment-ledger.md#open-items-2026-12-09)).

#### I3. Prompt side: burst order, share extents, chain eviction

The design note took on two prompt-side gaps: the six-client 404k burst (first / mean TTFT 180.0 / 180.7 s under
round robin against vLLM's 49.1 / 159.1 s) and the six-edit fan-out
([burst and share-extent note](docs/notes/burst-ttft-and-share-extents-2026-12-13.md)).

- **Share extents (session W), promoted.** A follower may restore its leader at a common cold step end, not only at a
  chunk multiple. The six followers restore 25,600 tokens and prefill 25 rows instead of 1,049; every hash equals a
  cold `WW_PREFIX_SHARE=0` reference ([session W](benchmarks/reports/session-w-20261213.md)).
- **Arrival order with burst eviction (session W), not promoted.** First / mean / last TTFT 30.9 / 107.0 / 183.0 s
  with identical hashes, but the first warm C6 wave ran −3.9 % below round robin (gate ±3 %; plain arrival order
  −9.2 %). The CHANGELOG row for `f82531f` gives −4.0 %; the report's −3.9 % is used here.
- **Why the first wave lost.** An entry-level replay of session W reproduced every arm's RAM bytes: staggered stores
  sent the earliest prompts' `last_prefix` checkpoints to disk. `chain` evicts superseded checkpoints first
  (shallowest first), which kept all six in RAM under either order (note §9).
- **Chain eviction (session X), promoted** for round robin: +6.2 % on the first warm wave, the 400k essays' second
  pass no worse ([session X](benchmarks/reports/session-x-20261213.md)).
- **Arrival order with `chain` (session X), not promoted.** The first wave passed (−1.9 %), but the closed-loop
  user-turn median rose 1.71 → 2.29 / 2.42 s.
- **Protect-last (`WW_PREFIX_PROTECT_LAST`), not promoted twice.**
  - Session X: 11 of 15 own-output images fell back to disk and the essays restored 0/6 from RAM.
  - A CPU correction found the cause: a restore released the protection before the replay image was stored (note
    §11).
  - Session AA, on the fixed image: the essays recovered (3/3, 0.79 s), but own-output disk fallbacks were still 11
    against 2. Six protected ~370k entries leave no room for the next image
    ([session AA](benchmarks/reports/session-aa-20261213.md)).

#### I4. Restoring cached contexts

The six cached ~401k contexts took 2.6 s against vLLM's 1.5 s. The copy was not the cost (~0.05 s at 50 GB/s per
GPU); the time was request preparation plus serial disk reads and SHA-256 on the scheduler thread
([context-restore note](docs/notes/context-restore-400k-2026-12-13.md)).

| Part | Before | After (session Y) | How |
|---|---:|---:|---|
| Request preparation (tokenising ~1.4 MB) | 0.48–0.59 s | 10–17 ms | `WW_TOKENIZER=fast`: own scanners plus a port of HF's BPE loop |
| One disk restore | 0.38–0.44 s, serial | 0.13–0.18 s, started at queue time | `WW_PREFIX_RESTORE_ASYNC=1`: reader threads |
| Checksum of a 722.8 MB snapshot | SHA-256 320.8 ms | XXH3 15.5 ms | `WW_PREFIX_CHECKSUM` default `xxh3`; the file magic names the algorithm |
| Pass-2 last first token | 2.46 / 2.95 s | **0.82 s** (vLLM 1.45 s; all-warm floor 0.69–0.71 s) | |

The CHANGELOG row gives the preparation time as 0.49–0.59 s; the report's 0.48–0.59 s is used here.

- **Tokenizer premise corrected.** The regex was not the cost: HF's split search took 27–37 ms of a 337–407 ms encode,
  and the rest was offset bookkeeping. The fast path produced identical ids on every fixture, 1,111,110 exhaustive
  edge strings and 200,000 random samples ([tokenizer note](docs/notes/tokenizer-fast-2026-12-13.md)).
- **An older image discards XXH3 files** (it does not know the magic): one cold prefill each after a rollback
  ([CHANGELOG](CHANGELOG.md), `7e6a429`).
- **O_DIRECT restores, killed (session AB).** The CPU bench had read a cold 721 MB file in 53.5 ms instead of 197 ms.
  In the engine the direct reads took 0.22–58 s against 0.15–0.17 s buffered, and pass 2 took up to 58.6 s
  ([session AB](benchmarks/reports/session-ab-20261213.md), note §11).
- **Queue pins (session AC), promoted.** A queued request's RAM hit is pinned until admission, so it is never lost to
  the images the async reads insert: synchronous fallbacks 1 / 0 → 0 / 0, pass 2 flat
  ([session AC](benchmarks/reports/session-ac-20261213.md)).
- **PCIe and NVMe audit.** Per copy the GPU links ran at the Gen5 x16 rate (pinned H2D 57.5 GB/s, peer 56.5 GB/s), but
  each link was busy only 3–6 % of a C1 decode window. More copy streams or engines cannot help; the slow paths were
  the serial ones above ([audit](docs/notes/pcie-nvme-bandwidth-audit-2026-12-13.md),
  [session Z](benchmarks/reports/session-z-20261213.md)).

#### I5. Planning-gap round 2: where the last ~11 % sits

The round-2 note started from 168.8 / 166.7 tok/s at 15.77 / 16.35 ms and 2.66 / 2.73 tokens per step, against
vLLM's 188 at 16.9 ms and 3.17 tokens. At White Whale's tokens per step the gap needs a 14.15 ms step (−1.6 ms)
([round-2 note §0](docs/notes/planning-gap-round2-2026-12-13.md)).

Session Z traced both engines on the same fixture (note §7):

| Part of a planning T = 1 step | White Whale | vLLM |
|---|---|---|
| Step, traced | 18.63 ms (15.79 untraced) | 16.58 ms (16.86 untraced) |
| Launches | ~3,530 | two graph launches (1,418 kernels in the target graph) |
| Both GPUs working | 4.86 ms, 26 % of the step | 12.77 ms, 77 % |
| Host | Replay with an infinitely fast host: −2.41 to −2.96 ms (the CPU model had said −1.02) | 0.55 ms of eager kernels and host between replays |
| Expert misses | 0.39 ms on the critical path (traced), 3.4 uploads per step | CPU-expert waits 1.14–1.19 ms inside the graph |
| Engram gather | | NVMe gather 1.35–1.75 ms inside the graph |
| Drafter | 1.79 ms | 1.07 ms |

vLLM's misses cost more than White Whale's. Its lead comes from both cards working 77 % of the step, two graph
launches instead of ~3,530 and 6 verified rows per step. The lever list (note §3 summary, §8–§14):

| Lever | Modelled | Measured | Verdict |
|---|---|---|---|
| Normaliser prefetch / q-fold hoist in the split verify (e1 + e2) | −0.1 to −0.2 ms | prefetch 8: −0.20 / −0.15 ms; hoist −0.12 / −0.10 | Prefetch promoted (session AA); hoist off |
| Exact launch-fusion groups `prep`, `hop`, `entry` | −0.25 to −0.47 / −0.21 to −0.39 / −0.14 to −0.24 ms | +0.89 / +0.94, **−0.24 / −0.17**, −0.04 / +0.05 ms | `hop` promoted (session AB); `prep` rejected; `entry` flat |
| Planning-weighted cold plan (g1) | 35 % fewer misses (simulated); coding misses about double | −44.5 / −42.0 % misses, step −0.53 / −0.52 ms; C6 after planning 98.4 → 70.5 misses per step | Promoted (session AC) |
| Adaptive cache cap (g2) | −0.2 to −0.5 ms | Room probe: 1,039–1,215 MiB free per GPU, room −1.0 to −2.0 GiB | Killed before its arms (session AA) |
| Device-side gate (b4) | −0.05 to −0.10 ms | CPU trace analysis: ceiling ~−0.045 ms traced, net ~−0.02 (estimate) | Not built (below the −0.03 kill line) |
| Batch drafter select (part of b4's ceiling) | −0.018 ms traced | −0.0094 / −0.0087 ms | Kept off (bar −0.01; session AC) |
| Drafter dense split (b1) | −0.15 to −0.25 ms | Already split above 32M elements; halving the rest for free −0.046 / −0.059 ms, hop cost +0.16 | Not built |
| Resident dispatch (c) | −0.31 / −0.48 ms (replay) | **+3.88 / +4.07 ms** per step | Rejected (session AD) |

- **Resident dispatch.** The host stopped waiting for each layer's routes; the device served a missing expert from its
  pinned host copy inside the expert pass. Gates 1–4 passed (identity with forced misses
  included), but each host-served route cost ~1.0–1.2 ms, the pass reading a 12.7 MiB expert over PCIe. The
  note had estimated +0 to +95 µs per miss layer ([resident-dispatch note](docs/notes/resident-dispatch-2026-12-13.md),
  [session AD](benchmarks/reports/session-ad-20261213.md)).
- **The cold plan beat its own simulation.** The simulator assumed independent rows and missed token locality; after
  planning the C6 coding fixture ran 490.3 → 539.2 tok/s (note §14).
- **Where planning stood at the end.** The session AC controls ran 170.3 / 168.4 tok/s (15.63 / 16.19 ms), and the cold
  plan took the step to 15.10 / 15.66 ms (+3.5 / +3.4 %) ([session AC](benchmarks/reports/session-ac-20261213.md)).
  vLLM's reference is 188.2 / 187.7 tok/s.

#### I6. The code-review loop and what it left behind

On 2026-12-13 five read-only CPU reviews covered the engine at `main` `adeeecf6`. Each area was reviewed again after
its fixes merged, until a pass found no new High or Medium finding; the loop closed after ops pass 8
([ledger, serving status](benchmarks/experiment-ledger.md)).

| Area | Passes | Defect classes found and fixed | Notes |
|---|---:|---|---|
| HTTP API, scheduler, liveness | 4 | Liveness: a worker panic or sticky CUDA fault left `/health` at 200, so `restart: always` never fired; no step watchdog. Cancellation counted as errors. Stop sequences matched inside reasoning and tool calls. A malformed tool call returned HTTP 500. No header, idle, write or drain deadlines | [pass 1](docs/notes/code-review-api-2026-12-13.md) … [pass 4](docs/notes/code-review-api-pass4-2026-12-13.md) |
| Rust GPU runtime | 2 | A timed-out hop-fusion step was committed (the step check ran before the last pollers); the panic and health gap | [pass 1](docs/notes/code-review-runtime-2026-12-13.md), [pass 2](docs/notes/code-review-runtime-pass2-2026-12-13.md) |
| Native kernels | 2 | One hop timeout made every later wait of the step spin its 10 s bound (up to ~40 min per failed step): fixed with an abort word. A tiny positive temperature overflowed `s/tp` and committed the drafter's token: below 1e-6 is now greedy. A race on the slow builder's missing counter | [pass 1](docs/notes/code-review-native-2026-12-13.md), [pass 2](docs/notes/code-review-native-pass2-2026-12-13.md) |
| Prefix tier | 3 | The snapshot key covered neither the engine build nor most prompt-path flags: it now carries a prompt-path epoch, so the first boot of `4c1fe9e` misses every stored snapshot once. Also a reader-slot leak, orphaned `.tmp` files, unbounded persist threads, pins that could fill the tier | [pass 1](docs/notes/code-review-prefix-2026-12-13.md) … [pass 3](docs/notes/code-review-prefix-pass3-2026-12-13.md) |
| Build, ops, harness, tests | 8 | Garbage `WW_*` values booted silently (19 numeric parses fell back): now `invalid environment`. Harness drivers stopped production without a restore. Tag-less builds moved `latest`. No GPU lock for tests. Rollback lost its target. Tests reached real docker | [pass 1](docs/notes/code-review-ops-2026-12-13.md) … [pass 8](docs/notes/code-review-ops-pass8-2026-12-13.md) |

- Session AD validated the fixes on the GPU and `white-whale:4c1fe9e` became production at 23:20 PST, settings and
  outputs unchanged ([session AD](benchmarks/reports/session-ad-20261213.md)).
- Ops pass 8's four Medium findings (W1–W4: the `previous` tag, the lock kept by helper loops, `tools/ww up` beside a
  running harness engine) and a fifth found by CI (W5: the lock's holder list trusted `/proc/locks`, which names only
  the process that took the lock, so a taker that closed its descriptor still counted; holders are now the live
  processes whose `fdinfo` shows the lock) were fixed on 2026-12-14 ([pass 8 §6](docs/notes/code-review-ops-pass8-2026-12-13.md)),
  the last merge of the loop.

**The incident.** On 2026-12-13 at 19:35, a CPU test (`test_turn_ttft.py`) ran a refused step without stubs, from a
worktree, and reached the production checkout's `tools/ww up` and the real docker. Session AD was booting its own
engine on the same GPUs; that boot failed, and production's first boot hit CUDA out of memory before it recovered
([ops pass 4, incident](docs/notes/code-review-ops-pass4-2026-12-13.md),
[route](docs/notes/code-review-ops-pass5-2026-12-13.md)).

**Tooling that came out of the loop:**

| Tool | What it does | Source |
|---|---|---|
| Test sandbox (`tests/_sandbox.py`) | Deny stubs for `docker`, `nvidia-smi` and systemd first on `PATH`; private lock, marker and checkout paths; `WW_TEST_SANDBOX=1` makes `tools/ww` and `build-image.sh` refuse; a test that reaches a stub fails | [testing](docs/testing.md#test-sandbox) |
| Build wrapper (`tools/ww_build.sh`) | Every cargo and image build in a memory-capped user scope (24G high / 32G max by default), frozen while a benchmark window is open; tests run unfrozen once no GPU session runs; a watchdog stops builds whose wrapper was killed | [`tools/ww_build.sh`](tools/ww_build.sh) header |
| nvcc object cache | The 20 CUDA units compile in parallel and unchanged ones come from a shared content-addressed cache: nvcc stage 89 s serial, 17.5–19.2 s parallel cold, 0.8–1.0 s warm; `libwhitewhale.a` byte-identical | [nvcc build cache](docs/notes/nvcc-build-cache-2026-12-13.md) |
| Promote-based rolls | `LATEST=1 deploy/build-image.sh promote` moves the tested image, not a rebuild; `white-whale:previous` records the replaced image for `tools/ww rollback` | [ops pass 5](docs/notes/code-review-ops-pass5-2026-12-13.md), [pass 7](docs/notes/code-review-ops-pass7-2026-12-13.md) |
| GPU job lock | Every harness driver and GPU test takes one lock; a session's own children re-enter it; a refusal names the holder's pid | [harness README](benchmarks/harness/README.md#gpu-job-lock), [ops pass 6](docs/notes/code-review-ops-pass6-2026-12-13.md) |

#### I7. The dashboard

`ww-top` gained `/metrics` v3 and the full paged layout in `white-whale:32cd104`
([session R](benchmarks/reports/session-r-20261213.md)). The `ww-top` commits of 2026-12-12 to 12-14 fixed what
it showed ([dashboard guide](docs/dashboard.md)):

- per-concurrency decode maxima (C1 / Cn), sidebar-tree navigation, arrow keys only;
- "max seen" is the best steady rate, counted only over samples with no request started or finished inside them; a
  short request between two polls had shown a "1 request max" of 998 tok/s;
- the prompt rate is a 5-second average (chunks land 12k tokens at a time), and a request reading its prompt shows
  tokens done of total and its read rate;
- no average for requests with fewer than 2 generated tokens or 50 ms of decode;
- the prompt session maximum uses the last-big-prompt basis; the smoothed peak had read 2,406 tok/s below a last big
  prompt of 3,418 (2026-12-14).

**Rejected or parked** in this phase: decode graphs and expert balance at planning contexts, the device-resident
draft ids, arrival order with `burst` or `chain`, protect-last, O_DIRECT restores, the 128 MiB text cache, the
q-fold hoist, the `prep` and `entry` fusion groups, the adaptive cache cap, the device-side gate, the drafter split,
batch select and resident dispatch (§5).

### Phase J. The 1214 pack (2026-12-14 to 12-15)

**Starting point.** Diffbot replaced the 1017 pack with the 1214 pack: the same 190,549 tensors with new weights,
grounding markers as control tokens in assistant text and tool arguments, and no code-tuned drafter
([pack note](docs/notes/pack-1214-2026-12-14.md)). Production ran `white-whale:4c1fe9e` on 1017, measured against
vLLM in session V that day ([benchmark history](docs/notes/benchmark-history.md); the 1214 comparison is in §6 and J6).

Done before the engine moved (operator side, not recorded in this repo):

- the user downloaded the 1214 pack and moved the vLLM reference stack first (repository
  `theogravity/deepseek-flash-v4.1-dual-rtx-6000`, its `docs/TUNING.md` §8). The recipe's `docker/build.sh` still names
  the serving image after 1017, so that repository now passes `TAG=dsv41-flash-1214-exl3-3bpw-sm120`;
- the 1017 release was preserved: git tag `1017-pack` (= `v0.1.1`), the GitHub releases retitled "(1017 pack)", and
  registry tags `ghcr.io/theogravity/white-whale:1017` and `:1017-pack` (the digest of `0.1.1`);
- no backward compatibility (a single-host engine): the engine serves 1214 only and refuses 1017 at boot, naming that
  tag and image.

The engine changes were CPU work; an independent review and two GPU sessions followed (pack-1214: validate, tune,
roll; pack-1214-inv: the failing tests and the VRAM floor). The procedure for the next pack is the
[pack migration guide](docs/pack-migration.md).

| Step | Result |
|---|---|
| Validation | Pack check, `model_pack`, API conformance, grounding encoding on all four wires (token counts = the reference encoder's), prefix tier cold / RAM / disk: pass |
| References | Every greedy reference re-recorded on one boot (`WW_REF_RECORD=1`) and confirmed on a second; the six-stream prime is a copy task and kept its 1017 hashes |
| Drafter width | The released head wants a narrower solo width: `WW_SPEC_K_SOLO` 9 → 6, planning C1 T = 1 +21.8 / +13.3 %, C1 404k +8.8 %; 12 lost 5–15 % |
| Gate policy | A looser confidence gate gained at width 9 and lost at width 5: it was compensating for the too-wide chain |
| Cold plan | The g1 recipe on 1214 statistics: planning misses −5.4 / −3.5 %, coding −7.8 %, speed flat; the recipe's own agent plan simulated worse |
| GPU tests | Three failures were stale expectations; one of them exposed a real first-forward defect, fixed in `3e745e5a` ([J3](#j3-three-failing-tests-and-one-real-defect)) |
| Batch invariance | Fresh planning C3 = solo 12/12 task hashes, short concurrent prompts = solo 3/3, at production settings |
| VRAM | Decode at the cache headroom; prompt phases 4–978 MiB free with recovered retries only; `WW_MOE_HEADROOM_MIB` 1024 → 1536 in `v0.2.1` ([J4](#j4-vram)) |

#### J1. What changed in the pack, and what the engine did

The pack diff ran on the CPU: small files byte for byte, both indexes and the JSON headers of all 48 shards of
both packs, no tensor data ([pack note, diff](docs/notes/pack-1214-2026-12-14.md#diff-and-engine-action)).

| Pack change | Engine change |
|---|---|
| New weights; `config.json` differs only in `quantization_config.source` (the base checkpoint) | Boot pack check `src/pack.rs`, first in `Model::open`: refuses any other base and names the `1017-pack` route; `/metrics` and `/v1/models` report `model_pack` and a fingerprint |
| The reference encoder keeps control-token spans; grounding markers in assistant content, reasoning and tool-call arguments are control tokens | `Prompt::assistant` (`src/chat.rs`); five goldens from the pack's own `encoding.py` (`tools/gen_encoding_goldens.py`) |
| Tiers written by 1017 hold 1017 KV | Pack fingerprint in the prefix key and `PROMPT_PATH_EPOCH` 1 → 2: the first boot starts cold |
| No `drafter-code-k7` / `drafter-code-fp8` | Default `WW_DRAFTER=released`; `code` without the overlay fails the boot |
| A re-ranked recipe host-expert plan (90.8 % of ids shared) | Converted to `plans/cold-agent30-1214.json`; default unchanged until 1214 statistics existed |
| Recipe kernels the build reads: byte-identical | Build pins unchanged; model directory, recipe path and release-workflow pack revision moved to 1214 |

Tokenizer files, the Engram tables and the drafter's tensor shapes were unchanged.

The independent review returned MERGE-with-fixes, both findings on deployment order, none on engine code
([review](docs/notes/pack-1214-2026-12-14-review.md)):

- **R1:** main's compose files pointed at the new pack path before any 1214 image was published, so for a new install
  main's compose could not boot any published image until `v0.2.0`. Mitigated by passing `--model-dir` explicitly in
  every compose command and by merging and releasing together; the 1017 route uses the `1017-pack` tag's compose file.
- **R2:** rolling a 1214 image on this workstation needs the image pin and the outer workstation template (mount, model
  directory, drafter) changed in one step; either half alone leaves production down.

#### J2. Validation and tuning (session pack-1214)

One GPU session on the branch head `white-whale:19d0c0f` validated, tuned and rolled
([session pack-1214](benchmarks/reports/session-pack-1214-20261214.md)):

- **Gates:** the boot pack line, `model_pack`, API conformance 9/9, the five grounding goldens on four wires plus
  `count_tokens` (25/25), the prefix tier (0 / 51,840 / 51,840 of 51,856 tokens restored: cold, RAM, disk after a
  restart; same text). Xid 0 → 0.
- **References:** boot I1 recorded every greedy reference (`WW_REF_RECORD=1`, new), boot I2 matched, five more boots
  matched. Only the prime kept its 1017 hashes (it copies receipts).
- **Drafter width** (boot arms; the widths are boot-only):

| `WW_SPEC_K` / `_SOLO` | Planning C1 T = 1, s1000 / s20261210 (tok/s) | Tokens per step (s1000) | C1 404k (tok/s) | C6 404k (tok/s) |
|---|---:|---:|---:|---:|
| 5 / 9 (controls I1, I2) | 154.6 / 156.0, 157.8 / 158.8 | 2.39 | 288.5, 288.8 | 579, 580 |
| 6 / 12 | 146.7 / 141.4 | 2.21 | 245.5 | 582 |
| 4 / 7 | 176.1 / 175.8 | 2.77 | 322.6 | 563 |
| **5 / 6 (promoted)** | **192.2 / 179.9** | **3.03** | **314.1** | **585** |
| 5 / 5 | 183.7 / 178.0 | 2.90 | 298.9 | 584 |

- Width 6 against I2: planning +21.8 / +13.3 %, C1 404k +8.8 %, C6 flat. Width 7 won C1 by 2.7 % but lost planning,
  and its `WW_SPEC_K=4` cost C6 3.8 %. Greedy outputs were identical at every width. The final boot F gave width 6 a
  second C1 sample (308.8 tok/s).
- **Gate policy** (runtime arms on held engines): the looser `L` gained +3.3 / +1.1 % at width 9 and lost
  (+0.6 / −5.7 %) at width 5; the very loose `VL` lost −4.3 / −1.7 % at width 5. Policy kept; not measured at width 6.
- **Cold plan:** boot ST recorded 1214 expert statistics on four workloads (`WW_EXPERT_STATS`, snapshots
  subtracted). `tools/make_plan.py` built `cold-planning-1214.json` with the g1 weights (Phase I, I5).

| Plan | Simulated planning misses per step, s1000 / s20261210 | Measured planning misses per step | Coding guard misses per step | Speed |
|---|---|---|---|---|
| `cold-planning.json` (1017-ranked, control) | 5.16 / 4.40 | 3.405 / 3.725–3.775 | 36.76–37.32 | — |
| `cold-planning-1214.json` (promoted) | 4.60 / 3.96 | 3.221 / 3.614–3.624 (−5.4 / −3.5 %) | 33.91–34.37 (−7.8 %) | Flat to +0.5 % |
| `cold-agent30-1214.json` (the recipe's plan) | 5.56 / 4.85 | Not booted | — | — |

Production rolled to `white-whale:9a40c5e` (the promoted defaults) at 06:33 PST on 2026-12-15, pinned and started
from the session worktree, because the production checkout's `compose.yml` still named the deleted 1017 path.

#### J3. Three failing tests and one real defect

Session pack-1214's full GPU suite left three failures it could not place: the 1017 pack was gone, so there was no
1017 baseline. Session pack-1214-inv built the `1017-pack` tag's test binary and ran it on the 1214 pack beside
main's. Both failed identically, so none was a 1214 regression
([session pack-1214-inv §1](benchmarks/reports/session-pack-1214-inv-20261215.md#1-the-three-gpu-tests-that-failed-on-1214)):

| Test | Verdict | Cause |
|---|---|---|
| `deferred_decoder_rebuilds_every_target_and_draft_checkpoint` | Stale | Since 2026-11-27 the store points include the prompt's last 64-token block (9,600), not only the last chunk multiple (9,525); its first run, as it had needed the code head |
| `peer_staging_boundary_preserves_expert_outputs` | Stale | Two 2026-11-29 defaults: `WW_WIDE_STAGE` stages 129-row batches, and `WW_PEER_REDUCE` sums in another order (17 of 655,360 elements, one bf16 step) |
| `cuda_mixed_requests_finish_around_an_invalid_kv_session` | Stale reference, and a real defect | Its solo reference was the process's first forward, and the test env's decode depends on batch size; now compared against the same batch |

**The real defect.** The mixed-requests diagnostic showed that the first request after `Model::open` differed from
later ones and from process to process. A flag bisect narrowed it to `WW_FUSE_RESIDUAL=1 WW_HC_SIDE_STREAM=1
WW_H_BF16=1`:

- the hyper-connection tail runs on a non-blocking side stream, opened before its projection weight was fetched;
- that weight uploads on first use, on the legacy stream, so the side-stream kernel was not ordered after it;
- with BF16 prompt streams, that first upload falls inside the first decode step.

The fix makes the weight resident before the side region, failing test first (`3e745e5a`; new test
`cuda_first_forward_matches_the_warm_forward`: fail before, pass after).

**Why production never showed it.** Every production profile runs a boot warm-up (`WW_WARMUP=1`) whose output is
discarded, so the first served request is never the first forward. Only code that opens a model without the warm-up
reached it: GPU tests and `WW_WARMUP=0` deployments.

#### J4. VRAM

Session pack-1214's final boot read 0.23–0.89 GiB free in prompt phases and 1.01 GiB in decode, against a 1.4 GiB
target, with recovered retries only (as on 1017). Session pack-1214-inv bracketed the two cache settings
([§2](benchmarks/reports/session-pack-1214-inv-20261215.md#2-vram-headroom-bracket)):

| Setting | Decode floor | Prompt-phase floor | Cost |
|---|---|---|---|
| Control (`WW_MOE_HEADROOM_MIB=1024`, cache 80 GiB) | 1,038 MiB | 4–978 MiB | — |
| `WW_MOE_HEADROOM_MIB=1536` | 1,506–1,550 MiB | Unchanged | Speed −0.6 to +0.6 % |
| `WW_MOE_CACHE_GIB=79` | Unchanged | Planning greedy up to 528 MiB | Expert misses +15–18 %: rejected |

- **Decode** is cache-bound: the expert cache fills free VRAM down to the headroom, so 1536 lifts the floor at no
  measured cost. It shipped in `v0.2.1`.
- **Prompt phases** dip because transient buffers (TP staging up to 1.33 GB, peer staging up to 1.39 GB, scratch)
  evict expert slots until free memory covers the request plus a fixed 64 MiB `TRANSIENT_MARGIN` (`src/moe.rs`). No
  cache setting moves that floor; it ran this low on 1017 too (58–220 MiB in the December 1017 records).
- A configurable transient margin, bracketed against expert misses, is the follow-up session's subject.

Session transient-headroom built that margin, `WW_TRANSIENT_FLOOR_MIB`
([report](benchmarks/reports/session-transient-headroom-20261215.md)): 768 cost +2.4 % cold 404k prime and barely
moved the floor (342 MiB); 1536 and 2048 lifted prompt phases to about 1.0 and 1.5 GiB at +21 % cold prime.

Decision: the 1.4 GiB target covers decode phases only, which `WW_MOE_HEADROOM_MIB=1536` meets. Prompt phases
recover by design, so the floor ships off, an operator option for shared GPUs.

#### J5. Releases

| Release | Commit | What it shipped |
|---|---|---|
| `v0.2.0` | `443c3ecc` (the session pack-1214 merge plus the final CHANGELOG) | The 1214 pack, the released drafter, `WW_SPEC_K_SOLO=6`, `cold-planning-1214.json`; workstation image `9a40c5e`; the release notes list the open items |
| `v0.2.1` | `0f6b1b3b` | The first-forward fix, the stale tests fixed, `WW_MOE_HEADROOM_MIB=1536`, and the retirement of every 2026-12-09 rename alias |

- Retired in `v0.2.1` ([names, rename history](docs/names.md#rename-history)): the pre-rename variable prefix, the old binary
  symlink, the `x-ds4-*` headers, the alias image tag, the old container name as production, and the old prefix-tier
  default path. Only this workstation had used them.
- Details per image: [CHANGELOG](CHANGELOG.md).

#### J6. 1214 against 1017

**Same protocol, measured 2026-12-15** ([session cmp-1214](benchmarks/reports/final-native-vs-vllm-20261215.md)): session V's
`final.sh` ran again on the 1214 pack, fresh boots with production's flags, two runs per engine. It is the only pair
with the same client sequence on both packs; besides the pack it changed the image (`4c1fe9e` → `6e82f9a`), the drafter
head and width (code head, `K_SOLO` 9 → released head, 6) and the CPU socket cap (180 → 225 W, user-reported).

| Measure (mean of two runs) | White Whale 1017 (session V) | White Whale 1214 (cmp-1214) | vLLM 1017 (session V) | vLLM 1214 (cmp-1214) |
|---|---:|---:|---:|---:|
| Cold TTFT 60k / 196k / 505k (s) | 4.75 / 14.95 / 39.47 | 4.57 / 14.71 / 39.59 | 10.11 / 32.86 / 86.13 | 3.88 / 12.89 / 36.06 |
| Six-client 404k prime, last first token (s) | 183.9 | 180.2 | 413.1 | 186.3 |
| C1 404k coding decode (tok/s) / tokens per step | 332.4 / 6.10 | 317.4 / 5.49 | 282.3 / 5.07 | 282.1 / 5.08 |
| C6 404k coding decode (tok/s) | 591.2 | 593.2 | 396.4 | 436.8 |
| 25.6k edits C1 / C6 (tok/s) | 482.4 / 735.6 | 452.4 / 874.6 | 251.5 / 454.2 | 286.7 / 580.2 |
| Planning C1, T = 1, s1000 / s20261210 (tok/s) | 179.5 / 175.3 | 187.6 / 182.7 | 190.1 / 191.8 | 190.5 / 203.8 |
| Planning C3, T = 1, aggregate (tok/s) | 267.9 | 254.6 | 312.3 | 319.0 |
| GSM8K-200 / HumanEval-164 | 98.5 % / 97.0 % (r68c, 2026-12-06) | 99.0 % / 98.2 % | — | 98.5 % / 97.6 % |

- **White Whale on 1214:** prefill unchanged; planning +4.2 to +4.5 %; C1 404k −4.5 % (the released head lands 5.49
  tokens per coding step, the code head 6.10); C6 flat; 25.6k C6 +19 % and C1 −6 %; C3 −5 %.
- **vLLM moved more:** its cold prefill is 2.2–2.6x faster, C6 +10 %, 25.6k +14 / +28 %. Most of the prefill change is
  most likely the CPU cap (its NVMe Engram gather runs on host threads; session V's vLLM also ran with the Engram
  tables mostly out of the page cache). Not isolated.
- The held-boot numbers of sessions pack-1214 and pack-1214-inv (planning 190.5–192.2 / 178.8–182.4, C1 404k
  308.8–317.9, C6 585–595.7 tok/s) agree with these within their different protocols (harness pins, no own-output
  reuse).

**Decode by concurrency and context, 2026-12-16** ([session decode-matrix](benchmarks/reports/decode-matrix-20261216.md)):
the 25.6k edit task at five context sizes (~4k to ~400k, a distinct module per client), C1–C6, two boots per engine.
White Whale (`413f851`) led all 30 cells by 25–118 %; its aggregate stops growing after C5, and vLLM dips at C5
(likely a missing CUDA graph size, untested).

#### J7. Operational lessons

- **Preserve the old release before changing anything.** The `1017-pack` tag, the retitled releases and the `1017`
  registry tags gave the old pack a route that never moves, so the engine could drop backward compatibility.
- **Keep the old pack until the new one is in production and released.** The 1017 pack (328 GB) and its prefix tiers
  were deleted on 2026-12-14, before the 1214 roll was confirmed; the user had wanted them kept until then (operator
  side). From the delete to the 1214 roll nothing could serve through White Whale: its production image was a 1017
  build.
- **A deferred large delete needs a fresh confirmation** when its dependency clears; an earlier "yes" does not carry.
- **Pin the new image before any GPU work when the old image cannot boot.** The harness restore would have started
  the 1017 image on a host without the 1017 pack; session pack-1214 pinned `white-whale:19d0c0f` first.
- **Merge and release together.** Between a merge that moves the pack path and the release, main's compose cannot
  boot any published image (R1). Pass `--model-dir` explicitly, so the container path never depends on a binary default.
- **Roll the engine repo and the workstation template in one step** (R2): mount, model directory, drafter, tuned
  widths and plan move together.
- **Run the previous release's test binary on the new pack.** Identical failures mean stale tests or old defects, not
  regressions; it turned three open failures into two test fixes and one engine fix in one session.
- **A warm-up hides first-forward defects.** Only tests that open a model without the warm-up show them.

**Open** ([ledger, open items](benchmarks/experiment-ledger.md#open-items-2026-12-09)):

- the vLLM comparison on 1214: done 2026-12-15 (J6, §6);
- the confidence policy at width 6, and `WW_SPEC_K` at `K_SOLO=6`;
- the prompt-phase VRAM floor (a configurable transient margin);
- `balance-planning.json`, `cold-mixed.json` and `cold-local.json` are still 1017-ranked (unused in production);
- the unfiltered `tools/test_gpu.sh` rewrites API fixtures.

## 4. What made the difference, ranked

Ranked by the size of the measured effect on the metric each change targeted. The large multiples came from
structural changes in November; most December wins were 3–12 % each. Gains are against same-session controls unless
the row says otherwise. Rows marked (H) and (I) are Phase H and Phase I changes for the coding-agent workload; (J)
marks a Phase J re-tune on the 1214 pack.

| Change | Metric | Effect | Why it worked | Source |
|---|---|---|---|---|
| 8,192-token TP2 prompt chunks, then the static two-GPU prompt path (rounds 7–31) | Six-client 404k prime | 3,714.6 → 203 s over many rounds, not one bracket | Large chunks amortise weight reads; both GPUs work in every layer | [ledger](benchmarks/experiment-ledger.md#rounds-31-to-32-production-profiles-and-vllm-comparisons) |
| Own-output reuse (I) | Matched user-turn TTFT, median, planning fixture | 1.04 / 1.20 → 0.24 / 0.25 s (~4–5×) | The next turn is prefilled at idle as the client will re-send it, so the user turn restores past the previous answer | [session S](benchmarks/reports/session-s-20261213.md) |
| Shared-prefix dedup (H) | Six cold 25.6k edits sharing a prefix, slowest first token | 12.33 / 12.40 → 3.47 / 3.42 s (~3.6×) | The shared prefix is computed once; followers restore it and prefill only their tails | [session G](benchmarks/reports/session-g-20261211.md) |
| Async restores and the fast tokenizer (I) | Six cached ~401k contexts, last first token | 2.46 / 2.95 → 0.82 s (3.0–3.6×) | Disk reads start at queue time on reader threads with XXH3 checksums; tokenising 1.4 MB takes 10–17 ms instead of ~0.5 s | [session Y](benchmarks/reports/session-y-20261213.md) |
| 64-token prefix checkpoints | C4 / C6 on repeated prompts | +57.5 / +90.6 % | Restores the whole prefix instead of re-prefilling up to a chunk | [prefix fix](benchmarks/reports/prefix-fix-benchmark-20261127.md) |
| Prefix grid (H) | Crossing-turn TTFT on the app fixture | 2.86 → 1.88 / 1.90 s (−34 %) | A turn that crosses a chunk boundary restores from a chunk multiple instead of recomputing 12,288 rows | [session D](benchmarks/reports/session-d-20261210.md) |
| Share extents (I) | Six cold 25.6k edits sharing a prefix, slowest first token | 3.46 / 3.54 → 2.63 / 2.63 s (−24 to −26 %) | Followers restore at a common cold step end and prefill 25 rows instead of 1,049 | [session W](benchmarks/reports/session-w-20261213.md) |
| Output repetition as a draft source | C4 / C6, 25k edits | +27 / +15 % | Edits repeat their input; copied tokens verify at high acceptance | [concurrent repetition](benchmarks/reports/concurrent-repetition.md) |
| LFU eviction | Expert uploads per 404k wave | −55.5 % | Lifetime counts keep decode-hot experts resident | [expert cache](benchmarks/reports/expert-cache.md) |
| r75 bit-exact kernel set | C1 step / C6 forward | 22.27 → 19.52 ms / 51.1 → 41.29 ms | Latency-bound kernels on a path that had become kernel-bound | [r75](benchmarks/reports/r75-kernel-levers-20261207.md) |
| Hop fusion with the HC side stream and buffer release (r70–r71) | C1 step / C6 forward | 26.4 → 23.0 ms / 61.1 → 53.8 ms | Removes most of ~0.2 ms of cross-GPU signalling per layer | [r70](benchmarks/reports/r70-c1-levers-20261206.md), [r71](benchmarks/reports/r71-collect-rows-20261206.md) |
| Decode arena v2 | C6 404k coding | +10.4 to +11.8 % | Transients reused in stream order; no `cudaFree` inside both-idle windows | [E3/E4](benchmarks/reports/e3-e4-20261205.md) |
| Head-parallel prompt attention beside decoders (H) | Σ TTFT of fresh prompts during a six-client decode wave | −18 % | The peer attends half the heads in mixed steps too; also made greedy text independent of concurrency | [head-parallel mixed](benchmarks/reports/head-parallel-mixed-20261211.md) |
| Prompt indexer v2 (and the three rebalance flags) | Prime | 205 → 185.9 s (182.6 s with all four) | Indexer time grew with context; tiles 3.7–4.6× taller | [r82](benchmarks/reports/r82-prefill-kernels-20261208.md) |
| Static expert placement | Prompt tails after decode; C6 at equal state | ~2× faster tails; +13–17 % | No per-chunk expert uploads; cold experts stream through a ring | [ledger](benchmarks/experiment-ledger.md#static-expert-placement-phase-1-2026-11-29--design) |
| Verified output repetition for a lone decoder | C1 25k / 404k | +24.8 / +8.6 % | Copies agreeing fields instead of drafting them | [single-client decode](benchmarks/reports/single-client-decode.md) |
| Head-parallel prompt attention | Cold 60k / 196k | Turning it off cost +17 / +23 % | The peer attends half the heads | [ledger](benchmarks/experiment-ledger.md#rounds-21-to-24-decode-grouping-and-prompt-residuals) |
| GPU-resident decode dispatch | C4 / C6 | +13 / +4 % | The host reads back compact routes only | [ledger](benchmarks/experiment-ledger.md#decode-gpu-resident-routing-and-expert-dispatch-2026-11-29--design-and-outcome) |
| Lazy capacity, then batched free | C6 404k coding | +5.5 to +8.5 %, then +4.1 to +5.0 % | Fewer allocator calls inside both-idle windows | [allocator flags](benchmarks/reports/alloc-flags-coding-20261205.md), [r68 flags](benchmarks/reports/candidate-r68-flags-20261205.md) |
| Speculative sampling for T > 0 (H) | Planning / default set at T = 1, C1 | +3.4 to +6.7 % / +7.1 to +10.8 % | At T = 1, drafts drawn from the drafter's distribution are accepted 0.62 / 0.69 per proposed position against 0.55 / 0.60 for greedy drafts | [session C](benchmarks/reports/session-c-20261210.md) |
| Chain eviction in the RAM prefix tier (I) | First warm C6 wave after the six-client prime | +6.2 % (511.4 → 542.9 tok/s) | Superseded checkpoints leave RAM first, so all six `last_prefix` entries restore from RAM | [session X](benchmarks/reports/session-x-20261213.md) |
| Early staging and fetch hiding | C1 / C6 forward | +6.1 % / −6.1 ms | The peer starts earlier; misses no longer block resident experts | [r69](benchmarks/reports/r69-early-staging-fetch-split-20261206.md) |
| Planning-weighted cold plan (I) | Planning C1 T = 1; C6 404k after planning | +3.5 / +3.4 % (step −0.53 / −0.52 ms, misses −44.5 / −42.0 %); 490.3 → 539.2 tok/s | The hot / cold expert split is planned on planning contexts as well as coding, so fewer planning routes miss | [session AC](benchmarks/reports/session-ac-20261213.md) |
| Solo drafter width 9 | C1 404k | +3.2 % | Extra rows are cheap only while one session decodes | [R3-4a](benchmarks/reports/r3-spec-k-solo-20261206.md) |
| Solo drafter width 9 → 6 for the released head (J) | Planning C1 T = 1 / C1 404k, 1214 pack | +21.8 / +13.3 % / +8.8 % | Width 9 was tuned for the 1017 code head; at width 6 the released head commits 3.03 tokens per planning step against 2.39 | [session pack-1214](benchmarks/reports/session-pack-1214-20261214.md) |
| Split sampled verification (I) | Planning C1 T = 1 | +2.0 to +2.5 % (step −0.32 to −0.40 ms) | 64 blocks per verify row instead of one, same fold order | [session Q](benchmarks/reports/session-q-20261212.md) |
| PDL on the decode chains (I) | Planning C1 T = 1 | +1.83 to +1.91 % (step −0.30 ms) | The next kernel on a stream launches before the previous one ends and waits only before its first global access | [session U](benchmarks/reports/session-u-20261213.md) |
| Hop waits fused into their consumers (I) | Planning C1 T = 1 | +1.5 / +1.1 % (step −0.24 / −0.17 ms) | ~284 poller launches fewer per step | [session AB](benchmarks/reports/session-ab-20261213.md) |
| Normaliser prefetch in the split verify (I) | Planning C1 T = 1 | +1.3 / +0.9 % (step −0.20 / −0.15 ms) | Vocabulary loads in registers before the fold, same order | [session AA](benchmarks/reports/session-aa-20261213.md) |
| Host path (free-memory estimate, lite acquire, upload stream) | C1 step / C6 forward | −0.55 ms / −1.7 ms | Host calls taken off the critical path | [r73](benchmarks/reports/r73-host-upload-argmax-20261207.md) |
| Confidence-gate policy | C1 404k | +1.0 to +1.2 % | Policy chosen from a replayed confidence trace | [r76](benchmarks/reports/r76-gate-policy-contexts-20261207.md) |

Attribution caveat: the December decode rounds were measured one at a time, each on top of the previous production
image, so their gains compound and their order matters. A saving converts only when it is on the critical path at the
time it lands ([idle attribution](docs/notes/idle-attribution-2026-12-06.md)).

## 5. What did not work, and why

| Idea | Expected | Measured | Why | Reopen trigger |
|---|---|---|---|---|
| Two-lane decode (two micro-batches) | Overlap one lane's router wait with the other's kernels | C6 479.6 vs 556; on round 20d 432 vs 502 | Two half batches double the per-layer fixed costs at ~30 rows | None recorded ([note](docs/notes/decode-pipelining.md)) |
| Session-homed attention, two homes | Both GPUs run attention at C6 | −11 to −13 % (C4/C6); −36.7 % with two host threads (E4) | One host thread issues both lanes; GPU time per token +30 % | Far fewer launches per layer ([note](docs/notes/session-parallel-attention.md), [E3/E4](benchmarks/reports/e3-e4-20261205.md)) |
| Two session groups per layer (R4-10) | Up to −7 ms per pass | Modelled −0.1 to −2.5 % with TP dense on | Group B waits for exactly the peer work the split should overlap | TP dense off (or a decode-only form) promoted ([note §5](docs/notes/r4-10-stage0-2026-12-06.md)) |
| Head-split decode attention (R4-6), as built | C1 −1.2 ms | C1 −0.15 / −0.20 ms against a 0.7 ms gate | Host on the path 1.9 → 9.9 ms (traced) ate the gain | R4-6b host-light design, −0.45 to −0.70 ms estimated ([r70](benchmarks/reports/r70-c1-levers-20261206.md), [R4-6b](docs/notes/r4-6b-host-light-headsplit-2026-12-07.md)) |
| TP dense off / full dense copies (R4-1) | Remove 4 of ~6 hops per layer | C1 −1.78 ms at equal chunk, but prime +125 %; decode-only copies: C1 fills ×1.98, C6 below controls | Prompts need TP above 512-row chunks; the copies cost expert cache | R4-1b, `wq_b`/`wo_b` copies only ([R4-1](benchmarks/reports/r4-1-tp-dense-20261206.md)) |
| Direct-store collect (r71) | Fewer pushes | Exact; C1 step 32.49 vs 23.03 ms (+41 %) | The expert passes' remote stores stall | None ([r71](benchmarks/reports/r71-collect-rows-20261206.md)) |
| Direct staging and TP input (r72) | Fewer pushes | Flat to +0.9 ms | The removed pushes were already off the path | None ([r72](benchmarks/reports/r72-direct-staging-20261206.md)) |
| Decode CUDA graphs (F9 stage B/C) | 2–6 ms | C1 +1.3 %, inside the cross-boot band; fills ×1.16 | Launch cost was hidden behind GPU work at C1; a later model puts graphs at −0.14 to −0.40 ms for 2–5 weeks | A capture with the host back on the path ([F9](benchmarks/reports/f9-graph-stage-bc-20261206.md), [C1 launch removal](docs/notes/c1-launch-removal-2026-12-08.md)) |
| Resident no-wait MoE (several rounds) | Remove the route read-back | F2 −7.3 %; F2b (with LFU touches) C1 −7.1 % | Resident hits lost their LFU touches; with touches, ~50 µs per layer of no-wait cost | None ([F2](benchmarks/reports/f2-nowait-arena-20261205.md), [F8/F2b](benchmarks/reports/f8-f2b-20261206.md)) |
| Context-parallel decode index (F8) | C6 −1.5 to −2.7 ms | Flat; coding VRAM floor 220 vs 514–556 MiB | Unknown whether the owner scan is on the path | An nsys capture with the flag on, then stages 1b/1c ([F8/F2b](benchmarks/reports/f8-f2b-20261206.md)) |
| Tree speculation | +40 % tokens per step at C1 (design estimate) | Modelled −3 % C1, −6 % C6 at depth 1; the runner-up rescues 8.9 % of rounds | Extra verify rows cost expert reads | Not recommended ([speculation study](docs/notes/speculation-acceptance-study-2026-12-07.md), [design](docs/notes/tree-speculation-design.md)) |
| Draft blend, lookup plus learned | +2 % on agent transcripts | Replay +0.86 % on Pi, −1.10 % on 25k | Agent transcripts barely use lookup; the waste is lookup over-proposal | A lookup-length policy instead ([note](docs/notes/draft-blend-2026-12-08.md)) |
| Drafter retrain | +1.5 to +5 % C1 (estimate) | Not run | 7–12 days plus training GPU time, high risk; a later reasoning-head plan estimates 10–13 days and 26–43 h of production downtime | Last resort after every engine-side lever (user decision 2026-12-10); the vLLM comparison says it would not close the planning gap (Phase H) ([speculation study](docs/notes/speculation-acceptance-study-2026-12-07.md), [plan](docs/notes/reasoning-drafter-2026-12-10.md)) |
| Wider drafts or a lower gate for every step | More tokens per step | K=9: C1 +3.2 %, 25k −3.3 %; gate 0.3: C6 +3.0 % did not repeat | Rows are expensive once more than one session decodes | Became the solo-only width ([R3-1](benchmarks/reports/r3-speculation-c1-20261206.md), [R3 kernels](benchmarks/reports/r3-kernels-20261206.md)) |
| Fused MXFP8 GEMV | Fewer launches | −4 to −5 % | A serial last-CTA sum and doubled L2 reads | None ([ledger](benchmarks/experiment-ledger.md#rounds-21-to-24-decode-grouping-and-prompt-residuals)) |
| Stream-ordered transients (`WW_ASYNC_TRANSIENTS`) | +3 to +8 % | Faults in rounds 37–41 | Frees ordered only after the legacy streams | Rolled back ([ledger](benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials)) |
| Arrival-order prompts (v1–v3) | Earlier mean TTFT | Mean TTFT −40 to −41 %; first C6 wave after the prime −5 to −19 %; v1 starved a short prompt (2.51 → 12.6 s) | Early finishers' checkpoints age out of the RAM prefix tier and restore from disk | v3a with the r82 settings, or a larger `WW_PREFIX_RAM_MIB` ([r80](benchmarks/reports/r80-prefill-round-20261208.md), [r81](benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md), [r82](benchmarks/reports/r82-prefill-kernels-20261208.md)) |
| Prefill copy hiding | Prime −12 to −17 s | −0.8 s | The freed copy time went to cold-expert uploads | None ([r80](benchmarks/reports/r80-prefill-round-20261208.md)) |
| Two prompt lanes | Prime −20 to −35 s (simulated) | Gate failed (0.89–0.98 against ≤ 0.85) | One host thread blocks per lane | None ([note](docs/notes/prompt-lanes-2026-12-08.md)) |

Phase H (coding-agent workload) additions:

| Idea | Expected | Measured | Why | Reopen trigger |
|---|---|---|---|---|
| Gate levers: verify a minimum chain on gate-emptied steps (`WW_GATE_MIN_CHAIN`), skip the drafter after empty rounds (`WW_DRAFT_SKIP`) | ≥ +3 % (kill rule) | CPU replay, app / planning set: min chain +0.02 / +0.08 %, skip −0.38 / −0.44 %, both −0.34 / −0.32 % | The gate empties < 3 % of solo steps; on the app set the skipped rounds would have accepted drafts 631 times | None recorded ([app baseline](benchmarks/reports/app-baseline-20261209.md), [planning set](benchmarks/reports/app-planning-20261210.md)) |
| Low-confidence tree speculation (`WW_TREE_LOWCONF`) | +15 % (app) / +8 % (planning) bar | Modelled +0.10 to +0.32 % (parity-limited); the gate empties 0.74 % / 2.7–2.8 % of solo steps | The loss is in drafted rounds with short chains, not in emptied rounds | A live probe boot showing ≥ 30 % of steps gated ([note](docs/notes/tree-speculation-lowconf-2026-12-09.md)) |
| Retrieval drafter (REST-style datastore of the model's own output) | +15 % bar | CPU replay: a ≥ 4-token match fires on 10 % of positions; oracle with DSpark +1.2 % tokens per step, −0.5 % tok/s after a 0.3 ms lookup | Own output rarely repeats across different tasks | A workload repeating the same tasks, or a ≥ ~20M-token own-output corpus ([note](docs/notes/retrieval-drafter-2026-12-10.md)) |
| Released drafter head for prose segments | More accepted drafts on prose | Planning: at most +0.01 accepted per step; −0.33 to −0.48 at the code head's widths | The code head is not worse on prose | Closed ([session C](benchmarks/reports/session-c-20261210.md)) |
| Adaptive draft length under sampling (`WW_SPEC_SAMPLING_ADAPTIVE_TAU=0.9`) | Longer sampled chains | Default (code) set +1.4 to +5.8 %; planning −1.1 / −1.5 % (below both controls) | Wins on one set, loses on the other: rejected by the net-benefit rule | None recorded ([session F](benchmarks/reports/session-f-20261210.md#a-adaptive-draft-ww_spec_sampling_adaptive_tau)) |
| Decode-priority prefill interleave (`WW_PREFILL_INTERLEAVE`), parked | +3–6 % (session D estimate) | Planning C3, same text: per-client decode −0.5 %, TTFT of prefilling requests +12 %; 1 of 12 task hashes differs | Not established; 45–58 % of chunks fell back to whole-chunk | Fix the test runner and locate the hash difference first ([session F](benchmarks/reports/session-f-20261210.md#c-decode-priority-prefill-interleave-measurement-only)) |
| Idle tool-call prefill cap 65,536 (grid on) | Fewer rows left for the next turn | Σ TTFT 43.85 → 44.87 s; the other client's C2 TTFT p95 0.31 → 1.16 s | No deeper restore point on this fixture (restored rows identical); the next request arrived while the idle prefill still held the engine | A fixture that reaches the 61–98k crossing range ([session F](benchmarks/reports/session-f-20261210.md#b-prefix-grid-idle-cap-arm-ww_idle_tool_prefill_max_tokens-boot-only)) |
| Lenient (typical) acceptance (`WW_SPEC_ACCEPT=typical`) | Speed on reasoning | +40–52 % tok/s at T = 1 | Agents stop writing files (146 KiB written under exact, 47 / 3 KiB lenient); a greedy needle copies the prompt to the cap | Off by policy; the milder setting needs a second default-set sample before any opt-in ([session E](benchmarks/reports/session-e-20261210.md)) |
| Thinking temperature 0 (`WW_THINKING_TEMPERATURE=0`) | Speed on reasoning | Planning at T = 1 +14–17 %, GSM8K unchanged | Users get the sampling policy they ask for (user decision 2026-12-10) | Per-request override only ([session E](benchmarks/reports/session-e-20261210.md)) |
| Terse thinking style (`WW_THINK_STYLE=terse`) | Shorter thinking | Session E: +12–14 % tok/s from one seeded draw; paired runs: no effect beyond draw noise | The gain was the draw (§2, traps) | In production 2026-12-10, `none` everywhere since 2026-12-11 ([ledger](benchmarks/experiment-ledger.md), "Think-style verification") |
| CPU-specific build (`target-cpu=x86-64-v4` / `znver5`) | Faster host code | Not built (user decision 2026-12-11) | Host work is launch / wait / copies, not CPU throughput; expected inside ±3 % noise; a `v4` binary would SIGILL without AVX-512 | A host data loop on the critical path ([ledger, concluded studies](benchmarks/experiment-ledger.md#open-items-2026-12-09)) |

Phase I (planning decode and prompt side) additions:

| Idea | Expected | Measured | Why | Reopen trigger |
|---|---|---|---|---|
| Resident dispatch (`WW_RESIDENT_DISPATCH`): no host wait for a layer's routes; misses served from pinned host memory inside the expert pass | −0.31 / −0.48 ms per planning step (replay) | +3.88 / +4.07 ms per step; C1 404k step 18.8 → 26.4 ms | Each host-served route costs ~1.0–1.2 ms (the pass reads a 12.7 MiB expert over PCIe); the note had estimated +0 to +95 µs per miss layer | A miss path that keeps experts off the in-pass PCIe read, ≤ 0.05 ms per route ([session AD](benchmarks/reports/session-ad-20261213.md), [note](docs/notes/resident-dispatch-2026-12-13.md)) |
| Launch fusion `prep` (`prepare` into `mx_project`) | −0.25 to −0.47 ms | +0.89 / +0.94 ms; C6 −4.6 % alone | Hypothesis, not traced: the fused projection rounds the FP32 activation in every CTA | A projection that rounds once per tile column, plus a trace with `prepare` on the path ([session AB](benchmarks/reports/session-ab-20261213.md)) |
| Launch fusion `entry` | −0.14 to −0.24 ms | −0.04 / +0.05 ms | Flat | With resident dispatch, now rejected ([round-2 note §12](docs/notes/planning-gap-round2-2026-12-13.md)) |
| O_DIRECT prefix restores (`WW_PREFIX_RESTORE_DIRECT`) | Pass 2 0.82 → ~0.72–0.78 s (CPU bench) | Engine reads 0.22–58 s against 0.15–0.17 s buffered | Hypothesis, not traced: the snapshots were written minutes earlier in the same boot; `O_DIRECT` skips the page-cache copy and waits for writeback | Direct reads only for files not resident in the page cache ([session AB](benchmarks/reports/session-ab-20261213.md), [note §11](docs/notes/context-restore-400k-2026-12-13.md)) |
| Batch drafter select (`WW_DRAFT_BATCH_SELECT=1`) | −0.018 ms traced | −0.0094 / −0.0087 ms (bar −0.01) | Half the traced saving; inside the control spread at seed 1000 | Only with the device-side gate ([session AC](benchmarks/reports/session-ac-20261213.md)) |
| Arrival order with burst-aware eviction (`WW_PROMPT_ORDER=arrival`, `WW_PREFIX_EVICT=burst`) | vLLM-like burst TTFT, first wave within ±3 % | First / mean TTFT 180.0 / 180.7 → 30.9 / 107.0 s; first warm C6 wave −3.9 %; worst short turn 1.34× round robin | Late async stores of the last prompt pushed the first prompts' checkpoints to disk; with `chain` instead the closed-loop user-turn median rose 1.71 → 2.29 / 2.42 s | A short-bypass limit above `burst=2` or a two-class priority hint ([session W](benchmarks/reports/session-w-20261213.md), [session X](benchmarks/reports/session-x-20261213.md)) |
| Protect the last checkpoint (`WW_PREFIX_PROTECT_LAST`) | Essays and own-output images stay in RAM | Session X: own-output 11 of 15 from disk, essays 0/6 from RAM; session AA (fixed): essays 3/3, own-output disk fallbacks 11 against 2 | Six protected ~370k entries leave no room in the 6 GiB tier for the next image | Protection that ends when the next image is stored, or a cap on protected bytes ([session AA](benchmarks/reports/session-aa-20261213.md)) |
| Device-side gate, one read-back (b4) | −0.05 to −0.10 ms | Not built: ceiling ~−0.045 ms traced, net ~−0.02 (estimate) | The select phase is mostly the drafter forward's GPU tail | Design kept in the [round-2 note §10](docs/notes/planning-gap-round2-2026-12-13.md) |
| Drafter dense split (b1) | −0.15 to −0.25 ms | Not built: halving every unsplit projection for free −0.046 / −0.059 ms; a split's hop +0.16 ms | The large drafter projections were already split | Head-parallel drafter attention or drafter EP ([round-2 note §11](docs/notes/planning-gap-round2-2026-12-13.md)) |
| Adaptive expert-cache cap (g2) | −0.2 to −0.5 ms | Not run: 1,039–1,215 MiB free per GPU, room −1.0 to −2.0 GiB | No VRAM to grow into at planning contexts | A change that frees ≥ 4 GiB per GPU ([session AA](benchmarks/reports/session-aa-20261213.md)) |
| Decode graphs at planning contexts | −0.31 to −0.60 ms | +1.49 / +1.54 ms per step | A replay costs more than the launches it replaces | A replay cheaper than its launches, traced first ([session Q](benchmarks/reports/session-q-20261212.md)) |
| Decode expert balance (`WW_EXPERT_BALANCE`) | −0.20 / −0.34 ms (modelled) | Seed 1000: −0.13 / +0.03 and −0.14 / −0.08 ms (two variants, two neighbouring controls); gate −0.15 ms at both seeds | A 1 GiB plan covered 11.1 / 13.1 % of the expert jobs; the gain stayed short of the gate at seed 1000 | A 2 GiB plan, or a trace showing the owner wait falls ([note](docs/notes/expert-balance-2026-12-12.md)) |

Phase J (the 1214 pack) additions:

| Idea | Expected | Measured | Why | Reopen trigger |
|---|---|---|---|---|
| Looser confidence gate for the released head (`L`, `VL`) | Longer accepted chains | `L` +3.3 / +1.1 % at width 9, +0.6 / −5.7 % at width 5; `VL` −4.3 / −1.7 % at width 5 | The looser gate compensated for the too-wide chain; the narrower width takes that gain | A policy bracket at width 6 (not measured) ([session pack-1214](benchmarks/reports/session-pack-1214-20261214.md)) |
| Solo widths 12, 7 and 5 on the released head | More tokens per step | 12: −5 to −15 %; 7: C1 +2.7 % over 6 but planning −8.4 / −2.3 %, C6 −3.8 % (`WW_SPEC_K=4`); 5: below 6 everywhere but C6 | Width 6 is the best trade on the released head | A new drafter ([session pack-1214](benchmarks/reports/session-pack-1214-20261214.md)) |
| The recipe's 1214 agent plan (`cold-agent30-1214.json`) | Diffbot's own host-expert ranking | Simulated planning misses 5.56 / 4.85 per step against 4.60 / 3.96 for `cold-planning-1214.json`; not booted | More cold experts and a smaller hot set | None ([session pack-1214](benchmarks/reports/session-pack-1214-20261214.md)) |
| Expert cache 80 → 79 GiB for a higher VRAM floor (`WW_MOE_CACHE_GIB=79`) | ~+1 GiB free in every phase | Planning greedy floor up to 528 MiB, other phases unchanged; expert misses +15–18 % | Prompt-phase dips come from transient buffers recovered to a fixed 64 MiB margin, not from the cache size | A configurable transient margin ([session pack-1214-inv](benchmarks/reports/session-pack-1214-inv-20261215.md)) |

Not promoted for smaller effects: the device-resident draft ids (−0.04 / −0.02 ms), the q-fold hoist (−0.12 / −0.10 ms
beside prefetch's −0.20 / −0.15) and the 128 MiB tokenizer text cache (~10 ms over the fast tokenizer)
([session Q](benchmarks/reports/session-q-20261212.md), [session AA](benchmarks/reports/session-aa-20261213.md),
[session Y](benchmarks/reports/session-y-20261213.md)).

Three ideas lost first and won later, after the bottleneck moved:

- lazy capacity (flat on round 35b, +7 % on 2026-12-05);
- the cached free-memory estimate (rejected as F3, promoted as mode 2 in r73);
- the one-tile dense policy (flat in R3-2, where its savings became idle time; promoted for up to 48 rows in r75 once
  the C6 path was kernel-bound).

Split argmax followed the same path: not promoted in r73, kept in r75 under keep-gains
([F1/F3](benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md), [r73](benchmarks/reports/r73-host-upload-argmax-20261207.md),
[R3 kernels](benchmarks/reports/r3-kernels-20261206.md), [r75](benchmarks/reports/r75-kernel-levers-20261207.md)).

## 6. Where vLLM still wins, and what is left

The published comparison is session cmp-1214 ([BENCHMARKS.md](BENCHMARKS.md#where-vllm-still-wins),
[report](benchmarks/reports/final-native-vs-vllm-20261215.md)), measured 2026-12-15 on the 1214 pack with production's
flags (`white-whale:6e82f9a`) against the vLLM stack at
[`03ce658b`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/03ce658b2ff77575f25a36c8bc518739d034141c),
at a 225 W CPU cap (user-reported). It has **two fresh-boot runs per engine (N1 N2 / V1 V2)**; the numbers below are the
means. Session V (2026-12-14, 1017 pack, 180 W) is in the [benchmark history](docs/notes/benchmark-history.md), and the
two are set side by side in Phase J ([J6](#j6-1214-against-1017)).

| Measure | White Whale | vLLM | Δ |
|---|---:|---:|---:|
| Cold single prompts 60k / 196k / 505k (s) | 4.57 / 14.71 / 39.59 | 3.88 / 12.89 / 36.06 | +18.0 / +14.1 / +9.8 % |
| Six-client 404k burst, first / mean / last first token (s) | 180.0 / 180.1 / 180.2 | 37.7 / 112.5 / 186.3 | — |
| Second cold 6 x 404k (C6 wave 0, s) | 180.7 | 177.2 | +2.0 % |
| Six cold 25.6k edits sharing a prefix, slowest first token (s) | 2.68 | 2.28 | +17.4 % |
| Planning C1, T = 0 (tok/s) | 197.6 | 207.1 | −4.6 % |
| Planning C1, T = 1, seed bases 1000 / 20261210 (tok/s) | 187.6 / 182.7 | 190.5 / 203.8 | −1.5 / −10.3 % |
| Planning C3 aggregate, T = 1 (tok/s) | 254.6 | 319.0 | −20.2 % |
| Agent turns, median TTFT, tool / user (s) | 0.191 / 0.224 | 0.174 / 0.236 | +10.0 / −4.8 % |
| C1 / C6 404k coding decode (tok/s) | 317.4 / 593.2 | 282.1 / 436.8 | +12.5 / +35.8 % |
| C1 404k step (ms) / tokens per step | 17.26 / 5.49 | 17.96 / 5.08 | −3.9 / +8.2 % |
| C6 404k tokens per step per sequence | 4.29 | 4.84 | −11.4 % |
| Six cached ~401k contexts restored (s) | 0.82 | 1.42 | −42.2 % |

Where vLLM leads, and why:

- **Cold prefill** (new on 1214). Session V had White Whale 2.1–2.2x ahead on every cold row; now vLLM is 10–18 %
  faster on single prompts and 2 % on the second cold six-prompt wave, while White Whale's prefill did not move. vLLM's
  cold prompts got 2.2–2.6x faster between the sessions: the CPU cap went from 180 to 225 W, and its Engram gather
  runs on host threads (its own repository measures a cold page cache at 225 W within 1–2 s of a warm one). Not
  isolated here. White Whale still reaches the last first token of a six-client 404k prime first (−3 %): concurrency
  hides less of its prefill than vLLM's single-prompt path does.
- **Planning decode, C1 and C3.** vLLM verifies 5 drafts per step and accepts 2.0–2.6 of them; at C1 White Whale's
  gate proposes 3.0–3.3 and accepts 1.9–2.2. On 1214 the gap narrowed at seed 1000 (−1.5 %), stayed at 20261210 (−10.3 %)
  and widened at C3 (−20.2 %, was −14.2 %).
- **Burst first-client TTFT** (37.7 against 180.0 s): prompt order, not prefill speed. Round robin finishes all six
  prompts together (6 s sooner to the last first token); vLLM serves them roughly one at a time. Arrival order reached
  30.9 / 107.0 s first / mean in session W but cost the first warm C6 wave 3.9 % (W) / 1.9 % (X) and the closed-loop
  user-turn median +0.6 / +0.7 s (X), so it was not promoted (§5); eviction has changed since, and a re-measurement is
  open ([ledger, open items](benchmarks/experiment-ledger.md#open-items-2026-12-09)).
- **Tool turns** (0.191 against 0.174 s): White Whale restores at the previous request's step end and prefills the
  tail; vLLM restores to the 64-token block
  ([ledger, open items](benchmarks/experiment-ledger.md#open-items-2026-12-09)).
- **C6 tokens per step** (4.29 against 4.84): both run the pack's DSpark head, but White Whale's gated multi-session
  chains (width 5) land fewer tokens per sequence than vLLM's k = 5; its step is 35 % shorter, so it still decodes 36 %
  faster.

White Whale leads on every other row: all decode (404k, 25.6k, short, essays), warm repeats, cached-context restores,
the six-client prime's last first token, user turns and boot time. Quality is equal within two items of 364 (GSM8K-200
99.0 against 98.5 %, HumanEval-164 98.2 against 97.6 %).

Remaining levers ([open items](benchmarks/experiment-ledger.md#open-items-2026-12-09); none is required):

| Lever | Estimated value | Status |
|---|---|---|
| Cold single-prompt prefill against vLLM at 225 W | vLLM leads 10–18 % (session cmp-1214); White Whale's Engram gather and prompt path are the candidates | Open; the page-cache question of session V is answered (vLLM is faster at a 64–75 % resident cache) ([BENCHMARKS.md](BENCHMARKS.md#vllm-prefill-and-the-page-cache)) |
| Acceptance / tokens per step at planning contexts | 2.66–2.73 against 3.17 tokens per step; at equal depth ~0.06 of the gap is the head, ~0.12–0.18 engine-side ([session I](benchmarks/reports/session-i-20261211.md)) | Open; a cheaper step also lets the gate go deeper |
| Adaptive expert-cache cap (g2) | −0.2 to −0.5 ms per planning step | Killed by the room probe; reopen when ≥ 4 GiB per GPU can be freed |
| Shared expert on the idle card (d2) | −0.10 to −0.25 ms per planning step | Open, not built |
| Miss on the holding card (g3) | ≤ −0.33 ms | No target found: the trace showed no peer expert reads, the large "PtoP" copies are host uploads ([session Z](benchmarks/reports/session-z-20261213.md)) |
| Resident dispatch with a miss path off the in-pass PCIe read | Its replay's −0.31 / −0.48 ms | Rejected as built (§5) |
| Burst order with a short-bypass limit or a two-class priority hint | The measured 30.9 / 107.0 s, if the first warm wave holds | Design ([note §3](docs/notes/burst-ttft-and-share-extents-2026-12-13.md)) |
| Own-output reuse for thinking-off conversations | Reuse where no proof is possible today | Open (review r5 F2) |
| PDL stage 2 (attention core, expert pass) | Not estimated | Open ([PDL note §6](docs/notes/pdl-decode-2026-12-12.md)) |
| EP expert balance across GPUs | ~1–2 s on the prime | Open |
| Engram `wkv` return issued a layer early | ~1 s on the prime | Open |
| R4-6b host-light head split | −0.45 to −0.70 ms per C1 step | Not started |
| GPU clock locking | Unknown | Untested, needs sudo |
| Prompt indexer mode 8 vs 9 | One sample each (185.9 vs 187.5 s) | Needs a second sample |

All estimates in this table are the ledger's, the notes' or the reports' estimates, not measurements.

Closed since Phase H ([ledger, open items](benchmarks/experiment-ledger.md#open-items-2026-12-09)):

- shared-prefix dedup (session G) and share extents (session W);
- the fixed 5-draft solo chain `cap:5` (rejected, [session H](benchmarks/reports/session-h-20261211.md));
- restores below the grid: turn steps ([session L](benchmarks/reports/session-l-20261211.md)) and own-output reuse (session S);
- cross-home batched drafting: moot, production has one home ([C3 note](docs/notes/multi-session-c3-2026-12-11.md));
- arrival order v3a (session W, not promoted) and PDL (session U, promoted).

**Speculation gain depends on the text** ([BENCHMARKS.md, throughput by content class](BENCHMARKS.md#throughput-by-content-class)):

- The published C1/C6 figures decode code, where the learned drafter lands 5.4 drafts per round at C1.
- On 400k essays it lands 0.81 (and vLLM's DSpark 1.32 of 5).
- Live probes on 2026-12-09 put planning and thinking text at ~1.1–1.7 accepted per step against 5.7 on a code file,
  with a normal step time.
- On reasoning text the drafter, not the step, is the limiter, and gate loosening does not help (essays −8 % / −33 %).

Phase H took this on with the [app-building fixture](benchmarks/harness/README.md#app-phase-app-building-agent-fixture)
and its planning set:

- the [low-confidence tree](docs/notes/tree-speculation-lowconf-2026-12-09.md) and the gate levers were rejected;
- speculative sampling was promoted;
- the vLLM run on the same fixture located the remaining gap: the drafters accept the same per proposed position, and
  what is left is the cost of each extra verify row (Phase H);
- the [lookup A/B](benchmarks/harness/plans/app-lookup-ab.md) ran as runtime arms in session O (no arm promoted); a
  content-scoped lookup policy is still open ([session O](benchmarks/reports/session-o-20261212.md));
- after PDL the planning step was 15.77 ms at seed 1000 (session U); the normaliser prefetch, hop fusion and the cold
  plan brought it to 15.10 ms (session AC, a different boot) (I1, I5).

## 7. Lessons

- **Only critical-path idle converts to speed.** Each GPU idled ~40 ms of an 80 ms C6 step, but only 29.9 ms of it
  was on the critical path ([idle attribution](docs/notes/idle-attribution-2026-12-06.md)).
- **Kernel speedups off the path become idle time.** The one-tile dense change halved two projections in R3-2 and did
  not move the C6 step ([R3 kernels](benchmarks/reports/r3-kernels-20261206.md)).
- **Re-test rejected ideas when the bottleneck moves.** Lazy capacity, the free-memory estimate and the one-tile
  policy each lost once and won later (§5).
- **Measure identity, not just speed.** A cuBLAS workspace size changed one needle answer and nothing else; only the
  needle in the gate caught it ([r78](benchmarks/reports/r78-quality-prefill-20261208.md)).
- **In speculative decoding, the text is a hidden variable.** Stored prefixes and fixed prompts each produced a
  "faster" baseline that was really more draftable text ([ledger](benchmarks/experiment-ledger.md#static-expert-placement-phase-1-2026-11-29--design)).
- **Bracket with controls on both sides.** The host drifted ~3.5 % in one evening, more than most single December
  gains ([ledger preamble](benchmarks/experiment-ledger.md)).
- **Try cheap config levers first.** Lazy capacity was an existing flag worth 7 %, and R4-1 was an env flip that
  confirmed the hop hypothesis before hop fusion was built ([gates](benchmarks/reports/lazy-capacity-gates-20261205.md),
  [R4-1](benchmarks/reports/r4-1-tp-dense-20261206.md)).
- **Model on the CPU before spending GPU time.** The R4-10 schedule model and the draft-blend replay each stopped a
  multi-day build using traces that already existed ([R4-10](docs/notes/r4-10-stage0-2026-12-06.md), [draft blend](docs/notes/draft-blend-2026-12-08.md)).
- **Traced host time lies.** The launch-removal replay found the traced C1 host lever overstated about threefold
  ([C1 launch removal](docs/notes/c1-launch-removal-2026-12-08.md)).
- **Keep rejected code default-off, with its record.** Flags such as `WW_DECODE_PIPELINE`, `WW_RESIDENT_NOWAIT`,
  `WW_DECODE_GRAPH`, `WW_CP_INDEX` and `WW_PROMPT_LANES` stayed in the tree; several earlier rejects came back (§5).
- **One change per experiment, behind a flag whose off path is unchanged.** Branches could merge into `main` while
  the controls kept reproducing production hashes (e.g. [F1/F3](benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md)).
- **Never park a CUDA error.** The prompt-path Xid looked like a lifetime race for days; a release trace and one GPU
  core dump showed a stride bug, and the fences had only cost speed ([core analysis](benchmarks/reports/release-trace-core-20261205.md)).
- **Put remote data on the consumer's stream or into persistent buffers.** Peer copies into transients that the host
  could free caused the Nov 27 and round 16 faults ([ledger](benchmarks/experiment-ledger.md#tp2-collect-peer-side-push-raced-with-the-owners-free-2026-11-29)).
- **A rule that trades one workload for another is not a win.** Re-planned hot sets and K=9 for every step each moved
  one fixture up and another down ([E0–E2](benchmarks/reports/e0-e2-20261205.md), [R3-1](benchmarks/reports/r3-speculation-c1-20261206.md)).
  The adaptive draft did the same in Phase H (code +1.4 to +5.8 %, planning −1.1 / −1.5 %) and was rejected under
  the same net-benefit rule ([session F](benchmarks/reports/session-f-20261210.md)).
- **Optimise the workload users run.** The 404k fixtures decode code; a live agent session at ~130 tok/s showed that
  planning prose drafts at about a fifth of code's rate. A fixture built to reproduce that regime (the planning set) is what
  made the later Phase H decisions measurable ([planning set](benchmarks/reports/app-planning-20261210.md)).
- **A seeded T = 1 run with one client is near-deterministic, so one seed base is one sample.** Session E's terse-style
  gain was one draw; only paired runs over several seed bases measure a policy at T = 1 (§2, traps).
- **Multi-client greedy references need a concurrency-independent prompt path, and the regime stated.** A C3 hash is
  valid only when every request's prompt numerics are the same as solo (now: `WW_HEAD_PARALLEL_MIXED=1`), and every
  multi-client hash must say whether requests were replayed from stored prompts or computed fresh
  ([identity](benchmarks/reports/identity-concurrency-20261211.md)).
- **Check why a gate exists before treating it as a safety measure.** Round 7's head-parallel gate came from one
  mixed-traffic sample; there was no fault, memory or correctness reason for it. It cost identity, and lifting it cut
  fresh-prompt TTFT under decode by 18 % ([head-parallel mixed](benchmarks/reports/head-parallel-mixed-20261211.md)).
- **Compare against the competitor's mechanism, not only its number.** Per-position acceptance from vLLM's counters
  showed equal drafters, which moved the planning gap from the drafter (a 10–13-day retrain) to the verify-row cost
  ([vLLM planning reference](benchmarks/reports/vllm-planning-reference-20261211.md)).

- **Measure a model's per-item cost before building on it.** Resident dispatch passed four correctness gates, but its
  model priced an in-pass PCIe read at +0 to +95 µs per miss layer; measured, each host-served route cost ~1 ms and the
  planning step +3.9 ms ([session AD](benchmarks/reports/session-ad-20261213.md)).
- **Trace the competitor before ranking levers.** vLLM's per-node trace showed its misses cost more than White Whale's
  (1.14–1.19 against 0.39 ms) and its lead was both cards busy and two graph launches. It also corrected the round-2
  model: host floor and fusion 2–4× larger, misses about half ([round-2 note §7](docs/notes/planning-gap-round2-2026-12-13.md)).
- **Replay models rank, measurements decide.** The replay over-predicted PDL 1.4×, under-predicted the host floor about
  2.5×, and put `prep` fusion at −0.25 to −0.47 ms where it measured +0.9 ms ([round-2 note §12](docs/notes/planning-gap-round2-2026-12-13.md)).
- **Many small exact levers add up.** Split verify, PDL, normaliser prefetch, hop fusion and the cold plan were each
  0.15–0.53 ms per planning step and each bit-identical on the decode path, so they shipped one per bracket on two seed
  bases (Phase I).
- **A cache policy is bounded by the tier's capacity.** Protect-last fixed the essays but crowded out own-output
  images; arrival order needed `chain` eviction to keep its first wave ([session AA](benchmarks/reports/session-aa-20261213.md),
  [session X](benchmarks/reports/session-x-20261213.md)).
- **Check what a "slow" path actually spends its time on.** Of the 2.6 s restore, tokenising took ~0.5 s (the regex
  only 27–37 ms of it) and the copy ~0.05 s ([tokenizer note](docs/notes/tokenizer-fast-2026-12-13.md),
  [context-restore note](docs/notes/context-restore-400k-2026-12-13.md)).
- **Review in passes, and fix the tooling, not only the code.** Runtime, native and prefix found nothing new at High
  or Medium by their second or third pass; ops still found four Medium findings in its eighth, each pass the next
  tier behind the last fix. The lasting output is the test sandbox, the build wrapper and the GPU lock (Phase I, I6).
- **Re-tune drafter-specific settings per drafter.** The solo width tuned for the 1017 code head cost the released
  head 12–18 % on planning, and the looser gate that seemed to help was compensating for that width (Phase J, J2).
- **Run the previous release's test binary on the new model.** It separates stale tests and old defects from
  regressions; on 1214 it found two stale tests and a first-forward defect that the boot warm-up had hidden (J3).
- **Keep the old model until the new one serves and is released.** Preserve the old release first, release together
  with the merge, and confirm a deferred delete again when its dependency clears (J7,
  [pack migration guide](docs/pack-migration.md)).
- **Tests must not be able to reach production.** One stub-free CPU test broke a GPU session; deny stubs on `PATH`
  are the one choke point every path reaches ([ops pass 5](docs/notes/code-review-ops-pass5-2026-12-13.md)).

## 8. Reading order

1. [BENCHMARKS.md](BENCHMARKS.md): the final numbers and the method.
2. The [experiment ledger](benchmarks/experiment-ledger.md): start at its [open items](benchmarks/experiment-ledger.md#open-items-2026-12-09),
   then read from "Round 67" through "Final White Whale vs vLLM comparison" for the December rounds in order, on
   through "vLLM reference on the app fixture" for Phase H, and on through "Session AD" for Phase I; the tables below
   that block are the November history, newest first.
3. Method: [idle attribution](docs/notes/idle-attribution-2026-12-06.md), [round 4 design](docs/notes/vllm-gap-round4-2026-12-06.md),
   [kernel roofline r73](docs/notes/kernel-roofline-r73-2026-12-07.md), [harness README](benchmarks/harness/README.md).
4. The big decode moves: [decode arena v2](docs/notes/decode-arena-v2-2026-12-05.md), [early staging](docs/notes/early-staging-2026-12-06.md),
   [fetch hiding](docs/notes/fetch-hiding-2026-12-06.md), [hop fusion](docs/notes/r4-9-hop-fusion-2026-12-06.md),
   [C6 host path](docs/notes/c6-host-path-2026-12-06.md), [speculation study](docs/notes/speculation-acceptance-study-2026-12-07.md).
5. Prefill: [static expert placement](docs/notes/static-expert-placement.md), [prefill profile](docs/notes/prefill-profile-2026-12-08.md),
   [indexer v2](docs/notes/prompt-indexer-v2-2026-12-08.md), [owner rebalance](docs/notes/prompt-owner-rebalance-2026-12-08.md).
6. The coding-agent workload (Phase H): [app baseline](benchmarks/reports/app-baseline-20261209.md),
   [planning set](benchmarks/reports/app-planning-20261210.md), [speculative sampling](docs/notes/spec-sampling-2026-12-10.md),
   [prefix grid](docs/notes/prefix-grid-2026-12-09.md), [identity under concurrency](benchmarks/reports/identity-concurrency-20261211.md),
   [head-parallel mixed](benchmarks/reports/head-parallel-mixed-20261211.md), [shared-prefix dedup](docs/notes/shared-prefix-dedup-2026-12-10.md),
   [vLLM planning reference](benchmarks/reports/vllm-planning-reference-20261211.md).
7. Planning decode and prompt side (Phase I): [planning-gap ledger](docs/notes/planning-gap-ledger-2026-12-12.md),
   [round 2](docs/notes/planning-gap-round2-2026-12-13.md), [PDL](docs/notes/pdl-decode-2026-12-12.md),
   [resident dispatch](docs/notes/resident-dispatch-2026-12-13.md), [own-output reuse](docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md),
   [burst order and share extents](docs/notes/burst-ttft-and-share-extents-2026-12-13.md),
   [context restore](docs/notes/context-restore-400k-2026-12-13.md), [fast tokenizer](docs/notes/tokenizer-fast-2026-12-13.md),
   [PCIe / NVMe audit](docs/notes/pcie-nvme-bandwidth-audit-2026-12-13.md); the reports of
   [session Z](benchmarks/reports/session-z-20261213.md) (both engines traced) and
   [session AD](benchmarks/reports/session-ad-20261213.md) (review fixes validated).
8. Review and tooling (Phase I): the first passes of the [API](docs/notes/code-review-api-2026-12-13.md),
   [runtime](docs/notes/code-review-runtime-2026-12-13.md), [native](docs/notes/code-review-native-2026-12-13.md),
   [prefix](docs/notes/code-review-prefix-2026-12-13.md) and [ops](docs/notes/code-review-ops-2026-12-13.md) reviews,
   [testing and the sandbox](docs/testing.md), [nvcc build cache](docs/notes/nvcc-build-cache-2026-12-13.md),
   [dashboard guide](docs/dashboard.md).
9. Faults: the [LSE stride fix](docs/notes/flash-mla-lse-stride-fix-2026-12-05.md) and its
   [core analysis](benchmarks/reports/release-trace-core-20261205.md).
10. Everything else: the [notes index](docs/notes/README.md), with a status and conclusion per note, and the
   [reports](benchmarks/reports/) that the ledger links.
