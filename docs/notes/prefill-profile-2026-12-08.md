<!-- status: measured
conclusion: r78 profile of the six-client cold prime and the ranked prefill levers.
link: ../../benchmarks/reports/r78-quality-prefill-20261208.md
-->
# Six-client cold prime: prefill profile (r78, 2026-12-08)

Production `ds4-flash-rs:tp2-r77-20261207`, harness `production.env` (r77 set), chunk 12288, GPUs 1 and 2. Fixture:
the six-client coding prime (`tools/six_streams.py --seed 26611502719397 --input 404000 --output 128`, 6 × 404,000
tokens = 2,424,000) and, for the vLLM comparison, six concurrent cold random-code prompts of ~401k tokens
(`results/agents/r78-20261208/six_cold.py --seed 880001`, 2,405,666 tokens, per-stream TTFT). Sources:

- `T` (prime, `WW_PREFILL_TIMING=1`): host split of all 204 prompt chunks;
- `N` (prime under `nsys launch -t cuda,nvtx`, `WW_NVTX=1`, `WW_PREFILL_TIMING=1`): three capture windows, 8 s at
  +20 s (8 full chunks, mean position 52k), 8 s at +100 s (7 chunks, 218k) and 14 s at +188 s (12 chunks incl. the
  tails, 381k). The prime under nsys took 211.1 s against 210.4 s untraced (T), so the capture does not distort it;
- `S12` / `S16` / `S8` (six cold prompts, chunk 12288 / 12288 again / 8192) and `V` (the same client on vLLM).

Analysis: `benchmarks/harness/analysis/prefill_timing.py` (log) and `nsys_prefill.py` (capture; chunk windows from the
`prefill-timing` log lines mapped onto the capture clock, per chunk: per-GPU busy, both / one / neither busy, kernel
families, copies by kind with the time no kernel ran, NVTX host ranges). Captures stay in `/tmp/r78/nsys` (they embed
the API key).

## 1. How the six prompts are scheduled

`Model::step_batch` runs one prompt chunk per prefilling session per scheduler step, one after another on the engine
thread (`prefill_step`). Six prompts therefore advance in strict round robin: the chunk order is
`0, 12288, 0, 0, 0, 0, 0, 24576, 12288 × 5, 36864, 24576 × 5, ...` (169 of 203 transitions go back in position). Each
chunk is a single-request chunk with no decoding session, so head-parallel attention (`WW_HEAD_PARALLEL_PREFILL`) is
on for every chunk. Every prompt has 34 chunks: 32 × 12288 + 10752 + 32 (the last 32 rows split at the 403,968
checkpoint). 204 chunks, 2,424,000 rows.

All six prompts finish together: server prefill ends at +196.2 s (the first session) and +202.5 to +203.5 s (the other
five). The first token of every stream comes 0.06 s after the last prefill end (client TTFT 203.54 s); the session that
finished first waits 6.1 s for its first token, because the step that would decode it first runs the other five
sessions' last chunks. Then 128 tokens at ~160 tok/s per stream (0.8 s). `six_streams.py` reports 204.4 s; the harness
`prime_wall_s` (210.4 s) adds ~6 s of client start-up (uv, tokenising 2.4M tokens) before the first request.

vLLM (recipe, `--max-num-batched-tokens 8192`, default `max_num_partial_prefills=1`) schedules the other way: the
running request takes the whole 8192-token budget, so the six prompts prefill one after another (2026-12-05: first
tokens at 76, 152, 231, 309, 388, 466 s on a fresh LMCache tier). Section 5 has the measured comparison.

## 2. Per-chunk time

Chunk time grows linearly with the position (host timing, 198 full chunks): `total ≈ 876 ms + 0.688 ms per 1k
positions`. The growth is all attention (indexer): `attention ≈ 98 ms + 0.687 ms per 1k`, while the MoE part is flat
(`moe ≈ 727 ms`, slope 0.02). 156 chunks skip the decoder layers (bounded replay) and 48 do not (the chunks before a
prefix checkpoint), +45 to +100 ms each at equal position.

| Position | Chunks | ms per chunk | attention (host) | moe (host) |
|---|---:|---:|---:|---:|
| 0–64k | 36 | 917 | 135 | 726 |
| 64–128k | 30 | 943 | 161 | 734 |
| 128–192k | 30 | 981 | 205 | 733 |
| 192–256k | 36 | 1021 | 249 | 727 |
| 256–320k | 30 | 1074 | 301 | 727 |
| 320–384k | 30 | 1135 | 349 | 740 |

Prime span: first chunk start to last chunk end 203.5 s = chunk time 200.8 s + 2.6 s of gaps between chunks. The gaps
are the prefix-checkpoint stores, which run synchronously on the engine thread before the chunk that starts at the
checkpoint: 7 / 11 / 20 / 36 / 63 / 130 / 150 ms at 12288 / 24576 / 49152 / 98304 / 196608 / 393216 / 403968
(linear in the stored length), 0.42 s per prompt, 2.5 s per prime.

## 3. GPU critical path of a chunk

Per full chunk, mean over the captured chunks (ms):

| | 52k (8 chunks) | 218k (7) | 381k (5) |
|---|---:|---:|---:|
| wall | 907 | 1019 | 1255 |
| GPU 0 (owner) busy | 632 | 741 | 873 |
| GPU 1 (peer) busy | 506 | 613 | 773 |
| both busy | 387 | 493 | 604 |
| GPU 0 alone (GPU 1 idle) | 245 | 248 | 269 |
| GPU 1 alone (GPU 0 idle) | 120 | 121 | 169 |
| neither computing | 156 | 158 | 212 |
| of which a copy is running | 133 | 133 | 165 |

Kernel families (ms per chunk, GPU 0 / GPU 1; family = kernel name patterns in `nsys_prefill.py`):

| Family | 52k | 218k | 381k |
|---|---:|---:|---:|
| routed experts, EP (`dof_gemm`, `k_d_out`, `recipe_*`, `k_gather/guad_blk`) | 192 / 217 | 192 / 216 | 204 / 228 |
| indexer (`score_mma_keys`, `sample_threshold`, `collect_above_threshold`, `finish_compact_top`) | 36 / 44 | 132 / 142 | 243 / 259 |
| attention core (`sparse_mla_prefill_mg_dual`, `rot_cast_q`, `cast_rot_out`, `flash_indices`), head-parallel | 119 / 120 | 119 / 119 | 119 / 123 |
| dense GEMMs (CUTLASS block-scaled FP8, cuBLASLt `nvjet`), TP halves | 84 / 51 | 84 / 51 | 86 / 58 |
| residual / hyper-connection (`expand_prepare_v2`, `hc_proj_parts`, `prepare`, `apply`) | 69 / 2 | 70 / 2 | 71 / 9 |
| TP / peer reduce (`finish_peer`, `reduce_rows_h`, `scatter_result*`, `interleave`) | 60 / 34 | 60 / 34 | 60 / 34 |
| quantise / pack | 48 / 35 | 48 / 35 | 48 / 35 |
| shared expert | 11 / 0 | 11 / 0 | 11 / 0 |

Copies per chunk (link time; "exposed" = no kernel ran on either GPU), at 218k:

| Copy | Size × count | Link ms | Exposed ms |
|---|---|---:|---:|
| x broadcast to the peer before its experts (P2P 0→1, one copy per layer) | 125.8 MB × 20 | 46.4 | **38.8** |
| expert-output collect (P2P 1→0, 4 slices per layer) | 31.5 MB × 80 | 46.0 | 17.9 |
| attention-output half to the owner (P2P 1→0, 4 slices) | 15.7 MB × 80 | 22.7 | 15.3 |
| layer-20 hand-back (P2P 1→0) | 314.6 MB × 2 | 11.6 | 11.6 |
| `wo_b` halves exchange (P2P both ways, 4 slices) | 25.2 MB × 80 each way | 38.7 + 38.0 | 9.7 + 9.6 |
| layer-20 hand-off of the four residual streams (P2P 0→1) | 503.3 MB × 1 | 9.3 | 9.3 |
| 25.2 MB copies on GPU 0's legacy stream (P2P 0→1) | 25.2 MB × 18 | 8.2 | 8.2 |
| cold experts, pinned host → each GPU (`WW_COLD_PROMPT` ring; CUPTI labels GPU 1's as PtoP because the pinned pages belong to GPU 0's context) | 13.3 MB × ~350 per GPU | 81 + 84 | 9.9 + 9.7 |
| D2D 201 MB per layer per GPU | | 5 + 5 | 4 + 4 |

Cold-expert uploads run on each GPU's own PCIe link at ~57 GB/s and are almost entirely hidden; P2P runs at 52–57 GB/s
in each direction.

**One layer** (no indexer, ~41 ms at 233k; 1 ms per character; `E` experts, `A` attention core, `I` indexer, `D` dense
GEMM, `q` quantise/pack, `T` TP/peer reduce, `R` residual/HC, `S` shared expert, `.` idle; copies `>` P2P 0→1, `<` 1→0,
`H` H2D, `d` D2D; lower case = under 30 % of the bin). Excerpt of chunk pos 233,472 (`/tmp/r78/tools/strip.py`):

```
d0 ,AAAAAAAq,DDtRRd.DDDEEEEEEEEEEe.tTTRDDT,AAAAAAAqqDDrRR.,DSTEEEEEEEEEEEEEEEETRRDT,AAAA
d1 TAAAAAAAq,DD.......eeEEEEEEEEEEET....DTtAAAAAAADqDd........eEEEEEE..tT........DDTAAAA
cp ,>.....,.d><<.,>>,HH>>HHhHHhhhh.<<<.,>.>......,d>><<.>>>HH>>>,>H.hh.h<<<h.h...>.>,...
```

Per layer: attention (both GPUs, head-parallel, ~7 ms) → quantise + dense halves (~3 ms) → **owner-only** residual / HC
update, router, dense and shared expert while the x rows go to the peer (`>>>`, 125.8 MB, unsliced): GPU 1 idle
7–9 ms → routed experts on both (GPU 1's part runs 2–4 ms longer) → **owner tail**: wait for the last collect slice,
`finish_peer`, residual, dense (~6 ms, GPU 1 idle ~4 ms). The four indexer layers per chunk add 35–80 ms blocks
(`IIII`, both GPUs, position-dependent) before their attention.

**Prime totals** (198 full chunks, the three captures interpolated by position; scales to the measured 203.5 s span):

| Time class | Seconds | Share |
|---|---:|---:|
| both GPUs computing | ~95 | 47 % |
| owner (GPU 0) alone, peer idle | ~50 | 24 % |
| peer (GPU 1) alone, owner idle | ~26 | 13 % |
| neither computing, a copy running (exposed P2P / H2D) | ~28 | 14 % |
| neither computing, no copy (host, launches) | ~6 | 3 % |
| prefix-checkpoint stores between chunks | 2.5 | 1 % |

Device work over the prime: GPU 0 145 s, GPU 1 121 s. Routed experts 39 / 43 s, indexer 25 / 27 s, attention core
24 / 24 s, dense 17 / 10 s, residual / HC 14 / 1 s, TP reduce 12 / 7 s, quantise 10 / 7 s.

Host view (`WW_PREFILL_TIMING`): the engine thread runs ahead of the GPUs inside `attention` (launches) and blocks in
`moe` (`ep_cold` ~240 ms, `ep_groups` ~215 ms, `ep_hot` ~120 ms per chunk: launches plus the waits that order the EP
groups). `router_wait` is 0 (GPU router), capacity / eviction < 10 ms per chunk, upload mallocs 0.2 ms: the
allocator and the expert cache are not on the prompt path. The prompt uses the full-slot expert-parallel path
(`WW_FULL_TAIL_ROWS=524288`): no TP2 rank shards, so the shard builder (`WW_TP2_SHARD_FROM_FULL`,
`WW_STAGE_STREAM`) does no work in the prime (`tp2_ranks_ms` = 0).

## 4. Chunk size (measured)

Same six cold prompts (seed 880001, 2,405,666 tokens), fresh boots: chunk 12288 last TTFT **204.36 / 204.38 s**
(two boots), chunk 8192 **208.89 s** (+4.5 s, +2.2 %; per-chunk fixed cost ≈ 50 ms, per-row cost ≈ 0.070 ms). By that
model 16384 would save ~2.5 s more; not run in this round (a 16384-row chunk produced an Xid 31 on round 12, and this
round's Xid count had to stay 519).

## 5. vLLM

Same six cold prompts on a freshly booted vLLM recipe (`vllm_six.sh`): serial FCFS prefill. Run 1 (first after boot)
last first token 452.5 s (75 s per prompt); run 2 238.1 s, mean TTFT 161.2 s (first prompt 75 s, then 30–42 s per
prompt). Native: 204.4 s, mean 204.2 s. vLLM's steady-state rate per prompt (~13.3k tok/s) is ~12 % above native's
11.8k tok/s: that is the per-token prefill gap the levers below address. Details: r78 report §4.

## 6. Levers (expected seconds on the 204 s prime)

Ranked list with mechanisms: [r78 report §6](../../benchmarks/reports/r78-quality-prefill-20261208.md#6-prefill-levers-expected-seconds-on-the-204-s-prime)
and TODO §1a. In short: hide the exposed copies (−12 to −17 s), cross-session chunk interleave (−20 to −35 s, bound
−58 s: the owner's 145 s of work is the floor), rebalance owner-only work (−5 to −10 s), indexer kernels (−5 to
−8 s), then ≤ 3 s items (expert balance, chunk 16384, asynchronous checkpoint stores, launch gaps). FCFS order changes
TTFTs, not the wall.

Not prime costs (checked): allocator / expert-cache capacity (< 10 ms per chunk), the GPU router read-back (0), peer
flash pages (no full per-chunk page copies at 381k), the TP2 shard builder (not used: full-slot EP for all prompts),
cold-expert uploads (hidden except ~10 ms per chunk per GPU).
