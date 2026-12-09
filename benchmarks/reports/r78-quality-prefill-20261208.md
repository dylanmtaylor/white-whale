# r78: quality suites on production r77, and a profile of the six-client cold prime (2026-12-08)

GPUs 1 and 2, 2026-12-07 22:27 – 2026-12-08 00:00 PST. Production image `ds4-flash-rs:tp2-r77-20261207`
(`sha256:f66221cf…`, revision `0af8a86`) with the harness `production.env` (r77 set; the benchmark container's
`DS4_*` environment equals the production container's, plus the engine defaults `DS4_ADAPTIVE_DRAFT_BUDGET=0`,
`DS4_MOE_CUDA_GRAPH=0`, `DS4_PEER_REDUCE=1`, `DS4_MOE_STATS=0`, as in r68c). No candidate code. Drivers: copies of the
r77 cold driver in `results/agents/r78-20261208/` (`arm.sh` / `arm2.sh` add the kinds `quality`, `prompts`,
`primet`, `primens`, `six`, `nhash`), GPU core dumps and the hang watchdog on every non-nsys boot.

## Summary

- **Quality gate passed on r77.** GSM8K-200 197/200, HumanEval-164 159/164, every one of the 364 probe rows identical
  to r68c (prediction, finish, output tokens: 62,466 in total). Needles ~401k 5/5, 100k 4/5 and 5/5 at 2,000 tokens,
  as r68c (no 448k needle in the suite). Pi edit task 3/3 correct and clean.
- **One output change since r68c, found and attributed.** At 100k the needle that misses at the 400-token budget moved
  from depth 0.3 (r68c) to depth 0.95 (r77). Image bisect with content and reasoning hashes: r68c = r71 = r74 = r75,
  r76 = r77. On r77, unsetting `DS4_CUBLAS_WORKSPACE_MIB` (r76, X4) restores the r68c hashes exactly, and so does
  `DS4_CUBLAS_WORKSPACE_MIB=32`; the r76 confidence policy has no effect. The 8 MiB engine-owned workspace makes cuBLAS
  pick a different GEMM algorithm somewhere on this path, so X4 was not bit-exact. The gate fixtures (prime, C1, C6,
  25k hashes, the probe items, the cold prompts) do not see it; retrieval is unaffected.
- **400k essays** (six clients, `long_ctx.sh WAVES=2`): prime 204.8 s, decode **306.8 / 317.4 tok/s** (215–221 before
  r69), 0 request errors.
- **Fresh cold prefill** (Dec 4 seeds, same prompts and identical outputs as Dec 4): 60k 5.16 / 5.02 s, 196k 15.83 /
  16.68 s, 505k 48.28 / 48.44 s (10.5k tok/s); 0–9 % slower than Dec 4's 4.70–4.75 / 15.65–15.93 / 47.0–47.3 s,
  still ahead of vLLM's 8.61 / 19.86 / 50.61 s.
- **Prime profile.** Six prompts advance in strict round robin (one 12,288-row chunk per session per step), so all six
  finish together at ~203.5 s; first tokens follow 0.06 s after the last prefill. Chunk time = 876 ms + 0.69 ms per
  1k positions (the indexer); MoE is flat at ~730 ms host. Over the prime: both GPUs computing ~95 s, owner alone
  ~50 s, peer alone ~26 s, neither computing ~34 s (28 s of it an exposed P2P / H2D copy), checkpoint stores 2.5 s.
- **vLLM, same six cold prompts, measured** (recipe `dsv41-flash-exl3`, fresh boot): vLLM prefills the six prompts
  one after another. First run after boot: last first token at **452.5 s** (75 s per prompt); second run (new seed):
  **238.1 s**, mean TTFT 161.2 s (first stream 74.7 s, then 30–42 s per prompt, ~13k tok/s). Native: **204.4 s**,
  mean 204.2 s. Native wins the wall by 34 s (14 %) even against vLLM's better run; vLLM's FCFS order wins the mean
  TTFT, and its steady-state prefill rate (~13k tok/s) is ~12 % above native's 11.8k, which is the kernel-level gap.
  The "vLLM ~190 s" reference is not reproducible on a cold, freshly booted vLLM.
- **Levers** (section 6): hide the exposed copies (−12 to −17 s), cross-session chunk interleave (−20 to −35 s, bound
  −58 s), rebalance owner-only work (−5 to −10 s), indexer kernels (−5 to −8 s), then ≤ 3 s items (expert balance,
  chunk 16384, async stores, launch gaps). FCFS scheduling does not change the wall but cuts mean TTFT ~40 %.
- **Faults: none.** 17 native boots (incl. 5 older images for the bisect) and 1 vLLM boot, Xid 519 → 519, no core, fatal line, hang or
  `recovery=exhausted`; recovered MoE allocation retries only. Production restored and healthy.

## 1. Quality suites (job 1)

Command as r68c: `quality.sh` inside a fresh boot (`arm.sh Q quality`, `SERVER=external`), then three Pi trials.

| Check | r77 (this run) | r68c (2026-12-06) |
|---|---:|---:|
| GSM8K first 200 | **197/200 (98.5 %)**, 0 truncated, 0 errors, 100 s | 197/200, 125 s |
| HumanEval 164 (sandboxed probe) | **159/164 (97.0 %)**, 0 truncated, 0 errors, 75 s | 159/164, 95 s |
| Probe rows identical to r68c | **364 / 364** (same failed items: GSM8K #93, #100, #119; HumanEval #83, #103, #132, #140, #145; 62,466 output tokens) | — |
| Needles ~100k, 400-token answers | **4/5**: depth 0.95 empty | 4/5: depth 0.3 empty |
| Needles ~400k (127,000 words) | **5/5** (34.3–36.3 s each) | 5/5 (35.3–36.5 s) |
| Needles ~100k, 2,000-token answers | **5/5** | 5/5 |
| Pi edit task (`benchmarks/pi-edit`, sessions 0–2, greedy, Pi 1.4.0) | **3/3 correct and clean**: 124 / 145 / 198 s, 8 / 8 / 11 model calls | not run on r68c |

- **Gate:** identical scores (greedy) ✓, needles 5/5 at the harness's long setting ✓. That setting is 127,000 words
  (~401k tokens), the same as r68c; no 448k needle was run (448k is the vLLM recipe's deepest needle, not part of the
  harness suite). The probe items, including output lengths, are identical; the 100k needle outputs are not (next
  section).
- **Image and tool checks.** The engine serves text only (no `image_url` handling in `src/`), and the r68c suite had
  no separate image or tool check; tool calling is covered by the Pi task (inspect, test, edit, test, every turn a
  tool round trip).
- **Memory:** lowest sampled free VRAM 278 MiB (GPU 1) / 166 MiB (GPU 2), during the 400k needles (r68c: 574 / 610).
  29 recovered `MoE allocation OOM ... recovery=retry` lines (peer-staging 12, kernel-scratch 5, pooled-scratch 5,
  tp-staging 5, cold-scratch 2), all during the first cold 100k needle prefill (r68c: 2). No request failed.
  Since r70 the expert cache grows into the memory the prompt buffers release, so lower floors are expected.

### The 100k needle change: `DS4_CUBLAS_WORKSPACE_MIB=8`

`needle_hash.py` sends the `needles.py` prompts (seed 3901, 32,000 words, depths 0.3 and 0.95, 400 tokens) and
records the content and reasoning hashes. One fresh boot per arm, each on the image and harness (`git worktree`) of
its round:

| Arm | Image / settings | depth 0.3 (content / reasoning) | depth 0.95 |
|---|---|---|---|
| B68 | `tp2-r68c`, r68c harness (`63f073f`) | empty / `061524684184` | ok / `c7a81ed537b4` |
| B71 | `tp2-r71`, r71 harness | identical to B68 | identical to B68 |
| B74 | `tp2-r73` + r74 env (`DS4_DECODE_INDEX_MMA=3`) | identical to B68 | identical to B68 |
| B75 | `tp2-r75`, r75 harness | identical to B68 | identical to B68 |
| B76 | `tp2-r76`, r76 harness | ok / `bad6440fb197` | empty / `a225ed9fcac7` |
| B77 | `tp2-r77`, production env (also the quality run Q) | as B76 | as B76 |
| B77p | r77, `DS4_CONFIDENCE_POLICY` unset (legacy threshold) | as B76 | as B76 |
| **B77w** | r77, `DS4_CUBLAS_WORKSPACE_MIB` unset (cuBLAS default pool) | **as B68** | **as B68** |
| **B77w32** | r77, `DS4_CUBLAS_WORKSPACE_MIB=32` (engine-owned, tracked) | **as B68** | **as B68** |

r76 introduced three things: the confidence policy (B77p: no effect), the eager HC side contexts (image) and the 8 MiB
engine-owned cuBLAS workspace. Unsetting the workspace alone restores the r68c outputs, so the workspace size changes
the algorithm cuBLAS(Lt) chooses for at least one GEMM on this path. 32 MiB keeps the untracked-VRAM saving
(`cublasCreate` 2.0 MiB untracked) and restores the r68c outputs, at 24 MiB more tracked memory per context
(48 MiB per GPU). Both classes are equivalent on quality (identical probe items, same needle score). Not changed in
production this round; options in TODO (decide on the output class; a 32 MiB arm needs the C1 / C6 / 25k bracket).

## 2. 400k essays (record)

`long_ctx.sh WORDS=127000 WAVES=2` on a fresh boot (`arm.sh E essay`): prime 204.8 s, decode **306.8 / 317.4 tok/s**,
request errors 0, Xid +0 (last native number before r69: 215–221 tok/s; vLLM 2026-12-04: 193.1 / 188.3).

## 3. Fresh prefill and TTFT numbers

**Single cold prompts** (`arm.sh P prompts`: one boot, `cold_prefill.py` with metrics on, prefix reuse 0, a 5k
warm-up first; seeds of the 2026-12-04 comparison, vLLM ran the same prompts):

| Prompt | r77 TTFT (tok/s), seeds 602041–3 / 5817–9 | 2026-12-04 native | vLLM 2026-12-04 |
|---|---|---|---|
| 60k | 5.16 s (11,642) / 5.02 s (11,993) | 4.75 / 4.70 s | 8.61 s (6,976) |
| 196k | 15.83 s (12,367) / 16.68 s (11,732) | 15.93 / 15.65 s | 19.86 s (9,856) |
| 505k | 48.28 s (10,459) / 48.44 s (10,431) | 47.28 / 47.03 s | 50.61 s (9,977) |

All six answers and reasoning hashes are identical to the 2026-12-04 receipts (the prompt path and short decode
are unchanged since Dec 4). The 3–9 % slowdown at 60k is consistent with `DS4_PROMPT_BUFFER_RELEASE` (r70: prompt
buffers are freed after each prompt and regrown by the next), not measured separately.

**First token after the prime** (`arm.sh T primet`, `DS4_PREFILL_TIMING=1`; prime 210.4 s harness wall, 204.4 s in
`six_streams.py`):

- server prefill ends: +196.2 s (first session), +202.5 / 202.8 / 203.0 / 203.3 / 203.5 s;
- client TTFTs: 202.31 s (the first session), 203.54 s (the other five), i.e. **0.06 s after the last prefill end**;
- the first session waits **6.1 s** after its prefill for its first token: its first decode step is the step that
  runs the other five sessions' last chunks;
- 128 tokens then take 0.8 s (~160 tok/s per stream).

**Six concurrent cold prompts** (`six_cold.py --seed 880001`, 6 × ~401k = 2,405,666 tokens, fresh boots):

| Chunk | Last TTFT | Mean TTFT | Prefill rate to the last first token |
|---|---:|---:|---:|
| 12288 (S12) | 204.36 s | 204.18 s | 11,772 tok/s |
| 12288 (S16, repeat) | 204.38 s | 204.20 s | 11,771 tok/s |
| 8192 (S8) | 208.89 s (+2.2 %) | 208.70 s | 11,516 tok/s |

## 4. vLLM

`vllm_six.sh`: `model-cli stop`, `model-cli switch dsv41-flash-exl3` (recipe: TP2, `--max-num-seqs 6`,
`--max-num-batched-tokens 8192`, LMCache, CPU decode experts), the same `six_cold.py` client, two runs with fresh seeds
(no LMCache hits possible), then `model-cli stop` + `model-cli switch dsv41-flash-rust`. Serving 5.3 min after the
switch. The planned warm-up prompts failed in the client (missing env variable), so run 1 is the first work after
boot; run 2 follows it directly.

| Server, run | First TTFTs (s, sorted) | Last TTFT | Mean TTFT | Rate to the last first token |
|---|---|---:|---:|---:|
| native r77, S12 / S16 (12288) | 203.3, 204.4 ×5 | **204.4** | 204.2 | 11,772 tok/s |
| vLLM run 1 (seed 880001, first after boot) | 76.0, 152.2, 227.4, 302.3, 377.5, 452.5 | 452.5 | 264.7 | 5,316 tok/s |
| vLLM run 2 (seed 880101) | 74.7, 116.5, 149.4, 179.7, 209.1, 238.1 | **238.1** | **161.2** | 10,101 tok/s |

- **vLLM serialises the prompts** (V1 scheduler, `max_num_partial_prefills=1`: the running request takes the whole
  8192-token budget). In run 2 the first prompt still took 75 s; the next five took 30–42 s each (~10–13k tok/s).
  The steady-state rate of ~13.3k tok/s (30 s per 401k prompt) is ~12 % above native's 11.8k: that is the remaining
  per-token prefill gap, and it is what a ~180–190 s vLLM prime would need on every prompt.
- **Decode during prefill is slow on vLLM:** a finished stream's ~30 answer tokens took 5–16 s while the next prompt
  prefilled (`Avg generation throughput` 1–3 tok/s in the engine log). Native has no such phase (all prompts finish
  together), so the 128-token decode after the prime takes 0.8 s.
- **Earlier vLLM references:** the 189.6 s essay prime (2026-12-04) and ~190 s in this task's brief are not cold on a
  fresh boot; 2026-12-05's fresh-tier primes were 447–472 s, matching run 1 here. The recipe doc's 187 s (2026-11-15,
  six400, fresh seeds) was recorded with +350 MHz core / +4000 MHz memory clock offsets; the clocks of this run were
  not recorded beyond the 600 W power limit.
- **Xid** 519 before and after; answers correct (6/6 per run). The vLLM server log is in `V.server.log.gz`.

## 5. The prime's critical path (job 2)

Full analysis, diagram and tables: [docs/notes/prefill-profile-2026-12-08.md](../../docs/notes/prefill-profile-2026-12-08.md).

**Scheduling.** `step_batch` runs one prompt chunk per prefilling session per step, serially on the engine thread:
strict round robin (chunk order `0, 12288, 0×5, 24576, 12288×5, …`). Every chunk is single-request with no decoder, so
head-parallel attention is always on. 34 chunks per prompt (32 × 12288 + 10752 + 32), 204 in all.

**Per chunk** (host): `876 ms + 0.688 ms per 1k positions`; the slope is the indexer (`attention` 98 ms + 0.687 per
1k); `moe` flat at ~727 ms. 2.5 s of the prime are prefix-checkpoint stores, synchronous between chunks (7 ms at
12288 … 150 ms at 403,968, linear in the stored length).

**GPU view** (nsys, ms per full chunk):

| | 52k | 218k | 381k | prime total (s) |
|---|---:|---:|---:|---:|
| wall | 907 | 1019 | 1255 | ~203 |
| both GPUs computing | 387 | 493 | 604 | ~95 |
| owner (GPU 0) alone | 245 | 248 | 269 | ~50 |
| peer (GPU 1) alone | 120 | 121 | 169 | ~26 |
| neither, a copy running | 133 | 133 | 165 | ~28 |
| neither, no copy | 23 | 25 | 47 | ~6 |

Device work over the prime (GPU 0 / GPU 1, s): routed experts (EP) 39 / 43, indexer 25 / 27, attention core 24 / 24,
dense TP halves 17 / 10, residual and hyper-connection 14 / 1, TP / peer reduce 12 / 7, quantise / pack 10 / 7,
shared expert 2 / 0. Busy: GPU 0 145 s, GPU 1 121 s.

**Per layer** (~41 ms without an indexer at 233k): attention on both GPUs (head-parallel, ~7 ms) → quantise + dense
halves (~3 ms) → **owner only**: residual / HC update, router, dense and shared expert, while the 125.8 MB x
broadcast goes to the peer (peer idle 7–9 ms) → routed experts on both (the peer's part 2–4 ms longer) → **owner
tail**: last collect slice, `finish_peer`, residual, dense (~6 ms; peer idle ~4 ms). Four indexer layers per chunk
add 35–80 ms blocks on both GPUs (position-dependent).

**Exposed copies** (no kernel on either GPU, ms per chunk at 218k): x broadcast to the peer (one unsliced 125.8 MB copy
per layer) **38.8** of 46.4 ms link; expert-output collect (4 × 31.5 MB per layer) 17.9; attention-output halves
(4 × 15.7 MB) 15.3; layer-20 hand-back (2 × 314.6 MB) 11.6 and hand-off (503 MB) 9.3; `wo_b` exchanges 9.7 + 9.6;
25.2 MB copies on GPU 0's legacy stream 8.2; cold-expert uploads (13.3 MB, ~350 per GPU per chunk, ~57 GB/s on each
GPU's own link) ~10 per GPU.

**Ruled out as prime costs:** the allocator and expert cache (capacity / eviction < 10 ms per chunk, upload mallocs
0.2 ms), the GPU router (`router_wait` 0), peer flash pages (no per-chunk full page copies even at 381k), the TP2
shard builder (`DS4_FULL_TAIL_ROWS=524288`: prompts run on full-slot expert parallelism, `tp2_ranks_ms` 0), and
cold-expert uploads (hidden but ~2 s). Prefix-tier writes are on the critical path but small (2.5 s).

## 6. Prefill levers (expected seconds on the ~204 s prime)

Ranked by expected gain × confidence / cost.

| # | Lever | Mechanism and evidence | Expected |
|---|---|---|---:|
| 1 | Hide the exposed P2P copies | Slice the x broadcast (4 slices, peer expert groups start on the first; the collect is already sliced): 39 ms/chunk exposed. Overlap the layer-20 hand-off / hand-back (21 ms/chunk), move the 25 MB legacy-stream copies to a copy stream (8 ms), start the owner tail on the first collect slices (part of 33 ms). Lossless. | **−12 to −17 s** |
| 2 | Cross-session chunk interleave | Two prompts' chunks per step on two lanes so each GPU fills its idle windows (owner alone 50 s, peer alone 26 s, neither 34 s) with the other session's work. Separate sessions share no compressor state, unlike the rejected same-prompt `DS4_PIPELINE_PREFILL` (2026-11-30, layer-3 divergence). Bound: max device busy 145 s, i.e. −58 s. Costs a second chunk working set (~5 GiB transients) and scheduler work. | **−20 to −35 s** |
| 3 | Rebalance owner-only work | GPU 0 does 24 s more than GPU 1: residual / HC 14 vs 1 s, dense halves 17 vs 10, TP reduce 12 vs 7, shared expert 2 vs 0. Split the residual / HC rows across both GPUs or run them on the peer while the owner routes, move the shared expert to the peer. Overlaps with 2. | −5 to −10 s |
| 4 | Indexer kernels | 25–27 s per GPU on the critical path (both GPUs in parallel), growing 36 → 243 ms per chunk from 52k to 381k. A 20–30 % faster prompt scorer / select. | −5 to −8 s |
| 5 | EP expert balance | Peer experts 216 vs owner 192 ms per chunk; the owner waits in the tail. Place cold / heavy experts by measured load. | −2 to −3 s |
| 6 | Chunk 16384 | Measured 8192 → 12288: −4.5 s (fixed cost ≈ 50 ms per chunk, 0.070 ms per row); 16384 extrapolates to −2.5 s. Needs VRAM and fault qualification (Xid 31 on round 12). | −2 to −3 s |
| 7 | Asynchronous prefix stores | 2.5 s of synchronous snapshot writes between chunks; copy on a stream, write later. | −2 s |
| 8 | Launch / host gaps | Neither GPU busy and no copy: ~6 s. | −2 to −3 s |
| 9 | FCFS prompt order | Wall unchanged (compute-bound), mean TTFT 204 → ~120 s, first stream at ~34 s. Head-parallel turns off while a finished session decodes, so long decodes cost prefill speed. | 0 s wall, −40 % mean TTFT |

Levers 1–4 together: roughly −40 to −60 s, i.e. a ~150–165 s prime.

## 7. System state

- Every session ended with `model-cli stop` + `model-cli switch dsv41-flash-rust` (`restore.sh`; the vLLM run in
  `vllm_six.sh`). Final state (2026-12-08 00:00 PST): `dsv41-flash-rust` on `tp2-r77-20261207`, healthy, `DS4_*`
  environment identical to the one before the run (`diff` of `docker exec … env`), native 17×23 → 391, LiteLLM
  `DeepSeek V4.1 Flash (openai)` → "Paris".
- Xid 519 at the start and at the end of every boot; no core, `FAULT-*`, `HANG-*` or fatal line.

## Files

Raw: [results/agents/r78-20261208/](../results/agents/r78-20261208/).
- Drivers: `session.sh` / `session2.sh`, `arm.sh` / `arm2.sh`, `check.py`, `watchdog.sh`, `core-compose.yml`,
  `nsys-light.yml`, `restore.sh`, `xc-noworkspace.yml`, `xc-nopolicy.yml`, `needle_hash.py`, `six_cold.py`,
  `vllm_six.sh`; `runner.log`, `summary.log`.
- Per boot: `*.meta`, `*.env`, `*.bootlines`, `*.metrics-*.json`, `*.server.log.gz`, `*.vram`, `*.xid`.
- Q: `Q-quality.{jsonl,txt}`, `Q-needles-*.jsonl`, `Q-pi-*.json`. E: `E-400k.*`. P: `P-a.jsonl`, `P-b.jsonl`.
  T / N: `*.prime.jsonl`. S: `S*-six.jsonl`. B: `B*-nhash.jsonl`. V: `V.meta`, `V-six-*.jsonl`, `V.server.log.gz`.
- Analysis: `benchmarks/harness/analysis/prefill_timing.py`, `nsys_prefill.py` (new). Not committed: nsys captures and
  sqlite exports (`/tmp/r78/nsys`; they embed the API key).
