# Engine reference

The engine reference for **White Whale**, the native Rust + CUDA TP2 engine for DeepSeek V4.1 Flash: how the target and the [drafter](glossary.md#drafter) run, and what each documented flag does and measured. Read it before you change a flag or a kernel path; [CONFIGURATION.md](../CONFIGURATION.md) lists every flag with its default.

- **Naming:** the crate, binary (`/usr/local/bin/white-whale`), native library (`libwhitewhale.a`), image (`white-whale:*`) and compose service/container are `white-whale`. The served model name stays `DeepSeek V4.1 Flash` ([rename note](notes/rename-white-whale-2026-12-09.md)).
  - The pre-rename aliases (binary symlink, image alias tag, response headers, prefix-tier default, env prefix) were retired on 2026-12-15 ([names](names.md)).
  - Intentionally unchanged: the native `ds_*`/`ds4_*` C symbols and the `DS4KV004` snapshot magic, for binary compatibility of stored [prefix tiers](glossary.md#prefix-tier).
- **Flags:** every flag below is a `WW_*` environment variable. The pre-2026-12-09 `DS4` prefix is not read:
  - the boot reports such a variable as an unknown name (fatal with `WW_STRICT_ENV=1`);
  - `tools/env_rename.py` converts historical env files and arm strings.
- **Identification:** `/metrics` reports `"engine": "White Whale"` and the boot line ends with `(engine: White Whale)`.

The 40-layer target runs in two consecutive stages.

- Attention, hidden states, shared projections and the vocabulary head stay on the owning GPU.
- Target expert batches run across both cards. Six routed experts are selected per layer.
- Decode and prompt batches of up to 128 rows use staged peer transfers. Wider prompt batches use direct peer access.
- The CUDA kernels multiply the checkpoint's 3-bit EXL3 trellises and packed MXFP8 dense weights in place.
- The int4 Engram tables are memory-mapped on the host.
- Expert slots grow on demand and give back VRAM for temporary buffers and attention state.

## Native TP2 target

The target architecture shards work within each transformer layer across both RTX PRO 6000 Blackwell cards.

- For example, each rank owns 32 of 64 attention heads and 1,152 of the 2,304 routed-expert intermediate channels.
- The two ranks compute the gate/up projections on their output shards and the down projection on their input shards, then reduce the partial outputs.
- The current release instead runs the two successive backbone stages described at the top of this page. Its optional output-row split for selected dense matrices covers only part of this design.

| Serving property | Minimum or reference setting |
|---|---|
| Prefill scheduling | 8,192 input tokens per iteration across ready requests, including a single long prompt. Internal kernel tiles can be smaller. |
| Context and concurrency | 524,288 tokens per request, six concurrent sessions. KV pool sizes are listed under this table. |
| KV and offload | FP8 KV reference, 64-token vLLM blocks, 11 GiB per rank. Compare usable token capacity and latency. Preserve live request rotation and RAM/disk prefix tiers when GPU residency is exhausted. Reference prefix budgets are 48 GiB RAM and 128 GiB disk. |
| Drafter and inputs | Released [DSpark](glossary.md#dspark) with five proposals for comparisons. Match the pack, rendered token IDs, sampling and hardware settings. Report coding-specific draft policies separately. |
| Performance | Meet or improve single-client cold first output at 16k, 60k, 196k and 505k on the same machine, and aggregate 1/4/6-client agentic coding decode. Preserve verified model output and the six-session long-context capability. |

KV pool sizes for the context and concurrency target:

- The installed vLLM engine reported 2,769,546 GPU KV tokens, enough for six 404k sessions.
- The vLLM pool alone covers 5.28 full windows.
- The native workload target also includes six full resident windows (3,145,728 logical tokens) before live rotation.

The two-rank layout and 8,192-token scheduler are development targets. The installed vLLM image supplies the baseline. [Measured settings and cold first-output times](../benchmarks/reports/local-vllm-prefill.md)

## Drafters and flags

The deployed profile uses the code-tuned DSpark drafter with up to seven proposals.

- **Drafter weights:** it reads the three MTP shards from the pack's `drafter-code-k7` overlay and checks their tensor names, shapes and types. The released DSpark weights in the main checkpoint are also supported.
- **Confidence head:** a learned confidence head can shorten a draft when later positions are unlikely to match.
- **Prompt lookup:** when an edit copies text from the input, prompt lookup can propose up to 128 source tokens.
- **Verification:** the target scores the proposals, commits the matching prefix and supplies the next token. Speculative output is streamed to the client as it is verified.

| Setting | Deployed value | Purpose |
|---|---|---|
| `WW_DRAFTER` | `code` | `released` selects the pack's original weights, `none` disables learned drafting |
| `WW_MAX_SEQS` | 6 | Maximum GPU-resident requests, from 1 through 6 |
| `WW_MAX_LIVE_SEQS` | 32 | Maximum admitted requests sharing the GPU slots, configurable up to 64 |
| `WW_SWAP_QUANTUM_STEPS` | 32 | Number of prefill or decode steps a runnable request receives before it can yield a GPU slot |
| `WW_SWAP_RAM_MIB`, `WW_SWAP_DISK_MIB` | 49152, 131072 | On-demand host RAM and NVMe budgets for suspended live requests |
| `WW_TIMING_RESTORES` | 0 | Set to 1 at launch to log one JSON event per completed target KV restore, including timings for each GPU and cache tier |
| `WW_BATCH_DRAFT` | 1 | Evaluate the learned drafter for multiple ready requests together |
| `WW_BATCH_TOPK` | 1 | Selects exact attention candidates in tiles for the qualified multirow shapes. [Benchmark](../benchmarks/reports/attention-topk.md) |
| `WW_EXPERT_EVICTION` | lfu | Keeps frequently used experts on each card. Counts span the process lifetime. Ties use least-recent access. [Tested image and launch command](../benchmarks/reports/expert-cache.md#running-the-candidate-on-this-workstation) |
| `WW_SPEC_K` | automatic | Defaults to 7 for code weights and 5 for released weights |
| `WW_SPEC_K_SOLO` | 6 in Compose (0 = off if unset; 9 with the 1017 code head) | Learned drafter width (1–16) for decode steps in which exactly one session verifies; steps with two or more verifying sessions keep `WW_SPEC_K`. Prompt lookup and the confidence gate are unchanged, greedy outputs are identical. `0` turns it off. [Details](#ww_spec_k_solo) |
| `WW_CONFIDENCE_THRESHOLD` | 0.4 | Use 0 to evaluate the whole learned draft |
| `WW_CONFIDENCE_BATCH_DELTA` | 0.1 | Adds to the confidence threshold only when more than one request is decoding; this batch-aware setting is retained by default |
| `WW_CONFIDENCE_POLICY` | `fixed:0.4+survival:0.2/fixed:0.5+survival:0.2` in Compose (unset if not set) | Lossless (unset = the threshold rule of `WW_CONFIDENCE_THRESHOLD`). When set, the policy **replaces** `WW_CONFIDENCE_THRESHOLD` + `WW_CONFIDENCE_BATCH_DELTA` on both sides. [Details](#ww_confidence_policy) |
| `WW_CONFIDENCE_POLICY_SOLO` | unset | Same grammar, one side (no `/`): the policy for steps with one verifying session, overriding `WW_CONFIDENCE_POLICY`'s solo side. Set alone, multi-session steps keep the legacy threshold + batch-delta rule (traced as `fixed:<threshold + delta>`). [Design](notes/confidence-gate-policy-2026-12-07.md) |
| `WW_ADAPTIVE_DRAFT_BUDGET` | 0 | Experimental shared draft-token budget from confidence and observed draft/target costs. Mixed C4/C6 results; leave off by default. Uses the normal confidence threshold until enough samples exist. [Results](../benchmarks/reports/adaptive-draft-budget-2026-11-27.md) |
| `WW_ADAPTIVE_DRAFT_BUDGET_TRACE` | 0 | Log selected budgets and sampled cost points periodically |
| `WW_DRAFT_BATCH_SELECT` | 0 | Experimental, lossless: enqueue every drafted request's Markov chain and confidence head, then read all ids and confidence logits back in one copy (offsets instead of sliced copies). [Details](#ww_draft_batch_select) |
| `WW_PIN_DRAFTS` | unset | `1` pins the drafter's 384 experts (~4.8 GiB per device) on both GPUs at startup with `WW_HOT_PIN`; `owner` pins each only where the draft layers compute it. [Details](#ww_pin_drafts) |
| `WW_CONFIDENCE_TRACE` | unset | `1` prints one line per verified decode round (learned, lookup or target-only); diagnostic only: adds log output (distorts timing, ledger 1201) but no device sync, since the curve is the confidence gate's own read-back and the other fields are host values. [Details](#ww_confidence_trace) |
| `WW_MOE_CUDA_GRAPH` | 0 | Experimental replay of routed MoE FFN groups only. Did not show a reliable C4/C6 gain; it does not capture a full decode step. [Results](../benchmarks/reports/vllm-hyperflare-followup-2026-11-27.md#cuda-graph-replay-experiment-2026-11-27) |
| `WW_MOE_CUDA_GRAPH_TRACE` | 0 | Log MoE graph capture and replay events |
| `WW_MOE_CACHE_GIB` | 80 in the production template and TP2 profile | Upper limit for routed expert slots per GPU. The cache also stops growing at the free-VRAM reserve below and gives slots back when KV or pooled buffers need memory. [Results](../benchmarks/reports/c46-round3-20261127.md) |
| `WW_MOE_HEADROOM_MIB` | 1536 in production and the TP2 profile since `v0.2.1` (512 if unset) | VRAM margin for expert-cache growth on each GPU. A smaller margin leaves more experts resident. Pooled expert slots can use idle CUDA pool capacity. Plain allocations need physical VRAM. [Details](#ww_moe_headroom_mib) |
| `WW_EVICT_RANK_FIRST` | 1 | Decode and draft misses evict TP2 prompt rank shards before full expert slots, so decode recovers right after long prompts. Set 0 for plain LFU order. [Results](../benchmarks/reports/expert-shard-eviction-20261127.md) |
| `WW_MOE_INLINE_WIDE` | 1 | Pass routed groups of up to 256 rows to the GPU as kernel parameters instead of synchronous copies. Set 0 to restore the copies above 64 rows |
| `WW_HEAD_PARALLEL_PREFILL` | 1 in Compose (0 if unset) | Split prompt attention heads across both GPUs for single-request chunks over 128 rows when no request is decoding (also in steps that decode with `WW_HEAD_PARALLEL_MIXED=1`): the peer attends heads 32–63 from mirrored pages, `wo_a` and `wo_b` are split to match. [Details](#ww_head_parallel_prefill) |
| `WW_PROMPT_ORDER` | unset (= `rr`) | Order of prompt chunks across prefilling sessions: `rr` (round robin), `arrival` (earliest-admitted session first), `arrival:N` and the v2 form `arrival[:N]:short=T[:burst=K]`. [Details](#ww_prompt_order) |
| `WW_HEAD_PARALLEL_MIXED` | unset (= on with `WW_PROMPT_ORDER=arrival`, off otherwise) | `1`: keep [head-parallel](glossary.md#head-parallel) prompt attention (`WW_HEAD_PARALLEL_PREFILL`) on for a prompt chunk whose scheduler step also decodes; `0`: off in such steps (the [round 7](glossary.md#round) gate). Bit-exact either way. [Details](#ww_head_parallel_mixed) |
| `WW_PROMPT_LANES` | unset (= 1) | `2`: each scheduler step pairs its prompt chunks and runs each pair through layers 0–19 as two lanes, each lane on its own CUDA stream per GPU. Stage-1 prototype. [Details](#ww_prompt_lanes) |
| `WW_PREFILL_SHARD_SHARE` | 0.7 in Compose (0 if unset) | In scheduler steps without a decoding request, prompt rank shards may displace full (decode) expert slots until shards hold this share of resident bytes. Fixes shards evicting each other on a warm server. [Ledger](../benchmarks/experiment-ledger.md) |
| `WW_PREFILL_SHARD_MIN_REMAINING` | 16384 | Only prompts with at least this many tokens left displace decode slots; short prompts keep the decode experts their tail and first decode step need |
| `WW_SLOT_ASYNC_ALLOC` | 1 in Compose (0 if unset) | Allocate and free expert slots with the stream-ordered allocator, so format-changing evictions do not synchronize the device. [Details](#ww_slot_async_alloc) |
| `WW_TP2_PEER_BOUNDARY` | 1 in the recommended TP2 profile | Copy the layer-20 residual and mixing state GPU-to-GPU during prompt ingestion instead of through host memory (5 GB/s). The copy completes before the source can be freed |
| `WW_RECIPE_ASYNC_META` | 1 | Upload TP2 prompt-expert group descriptors through pinned buffers instead of synchronous copies |
| `WW_TP2_PARALLEL_STAGE` | 1 | Fill prompt rank-shard staging buffers from the rayon pool |
| `RAYON_NUM_THREADS` | 24 in Compose | CPU pool for prompt routing and Engram gathers. 24 = the physical cores of the 9965WX workstation; on another host set it to the physical core count (`deploy/.env`) |
| `WW_API_KEY` | required by `serve` (fallbacks `DSV41_API_KEY`, `LITELLM_MASTER_KEY`) | Bearer token every route except `/health` checks (`Authorization: Bearer` or `x-api-key`). Compose passes `WW_API_KEY` (else `LITELLM_MASTER_KEY`) to the container as `LITELLM_MASTER_KEY`, the name every image reads. [Details](#ww_api_key) |
| `WW_PREFILL_SAMPLED_TOPK` | 1 in Compose (0 if unset) | Exact sampled-threshold top-512 selection for prompt index rows instead of a full segmented radix sort. Bit-exact; 196k cold prompts 12–20% faster. [Results](../benchmarks/reports/round8-20261129.md) |
| `WW_PROMPT_INDEX_V2` (`WW_PROMPT_INDEX_V2_MIB`, 48) | `1` in Compose (`0` if unset) | `1`: dense prompt index tiles that would run score mode 3 run internal mode 8 (an FP8 multi-row scorer, then a radix top-512): 7 launches per tile instead of 11. `2`: mode 9, the fallback. Same scores and picks. [Details](#ww_prompt_index_v2-ww_prompt_index_v2_mib-48) |
| `WW_EXPERT_PREAD` | 1 in Compose (0 if unset) | Before staging a prompt rank shard, read any of the expert's pages that are not in the page cache with parallel 2 MiB `pread`s instead of mapping faults. After decode: cold prompt sequence 14% faster; first prompt after a restart ~4 s slower. [Results](../benchmarks/reports/round8-20261129.md) |
| `WW_TP2_SHARD_FROM_FULL` | 1 in Compose (0 if unset) | Build prompt rank shards from full expert slots already resident on either GPU (device copies locally, one peer push remotely) instead of staging them from host RAM. Bit-exact. The first prompt chunk after a decode run drops from ~13 to ~6 s. [Results](../benchmarks/experiment-ledger.md) |
| `WW_HOST_PAGE_POLICY` | `cold` in Compose (`keep` if unset) | With shard-from-full, what happens to an expert's host pages once a GPU holds it as a full slot. [Details](#ww_host_page_policy) |
| `WW_TP2_ASYNC_PEER` | **0 in production** (also 0 in base Compose since 2026-12-13, and 0 if unset) | Event-ordered direct-peer broadcast and collect for TP2 prompt layers. With 2 GiB headroom, the historical concurrent 400k test observed Xid 31 in 2/2 runs with this enabled and 0/5 with it disabled. Both settings primed six 400k prompts in 198.7 s. [Details](#ww_tp2_async_peer) |
| `WW_TP2_GROUP_ROWS` | 2048 | Routed rows per S8B expert group in TP2 prompt layers. Larger groups mean fewer kernel launches per layer and more scratch per GPU |
| `WW_GPU_ROUTER` | 1 in Compose (0 if unset) | Score and select experts for TP2 prompt chunks on the GPU and read back only the compact routes (the full-slot prompt path keeps the CPU router: its read-back sat on the critical path). [Details](#ww_gpu_router) |
| `WW_GPU_SLOT_TABLE` | 1 in Compose (0 if unset) | Device mirror of the full-slot pointer table (one u64 per layer × expert), updated with every full-slot insert and eviction. Required by `WW_GPU_DISPATCH`. `WW_SLOT_TABLE_VERIFY=1` compares it with the host map after every step (diagnostic) |
| `WW_GPU_DISPATCH` | 1 in Compose (0 if unset) | Decode layers route (top-k), group and build their expert descriptors on the GPU; the host reads back only the compact (expert, weight) pairs. [Details](#ww_gpu_dispatch) |
| `WW_FULL_TAIL_ROWS` | 24576 in Compose (8192 if unset) | Prompts with fewer new tokens than this run their expert layers on the full-format (decode) slots, expert-parallel across both GPUs with the S8B kernels, instead of the TP2 rank shards. [Details](#ww_full_tail_rows) |
| `WW_WIDE_STAGE` | 1 | Backbone prompt batches wider than 128 rows on the full-slot path stage the activation and the peer's compact outputs through explicit peer copies; the legacy direct peer reads/writes faulted (CUDA 700/719, Xid 31) on 2.9k-row tails. Draft layers keep the direct path |
| `WW_PROMPT_THREADS` | 1 | Full-slot prompt batches (≥128 rows) run the two devices' expert placements — slot acquires with their synchronous host uploads, descriptor builds and kernel launches — on separate host threads, so the two GPUs' upload streams overlap instead of alternating. [Details](#ww_prompt_threads) |
| `WW_FULL_PREAD` | 0 | Parallel 2 MiB preads of an expert's non-resident pages before its full-slot upload in wide prompt groups. Flat on tails after decode (2 pairs), so off |
| `WW_STAGE_FULL` | 0 | Full-slot uploads of wide prompt batches through a pinned double buffer (eight-thread fill, one async DMA) instead of a pageable `cudaMemcpy` per expert. Flat on tails after decode (2 pairs), so off. [Results](../benchmarks/experiment-ledger.md) |
| `WW_COLD_PLAN` | `/plans/cold-local.json` in Compose (unset = off) | Static expert placement: the experts listed in the plan (`{"cold": {"<layer>": [ids]}}`, built by `tools/make_plan.py` from `WW_EXPERT_STATS` counts) are copied once at startup into pinned, portable host memory in the full-slot layout (4,900 experts = 61 GiB, ~20 s). [Details](#ww_cold_plan) |
| `WW_HOT_PIN` | 1 in Compose (0 if unset) | Load every expert not in the [cold plan](glossary.md#cold-plan) into its device's full slots at startup and pin it (never evicted; 10,460 backbone experts, ~65 GiB per GPU, ~40 s). [Details](#ww_hot_pin) |
| `WW_CPU_EXPERTS` | 0 | Decode routes whose expert has no VRAM slot but a cold-plan copy run on a CPU pool (AVX-512, from the pinned copies) instead of a synchronous upload. [Details](#ww_cpu_experts) |
| `WW_CPU_PROMOTE` | 4 | With `WW_CPU_EXPERTS=1`: cold experts copied into slots per device at a time on a side stream while the CPU serves them (0 = never promote). |
| `WW_DECODE_DEVICE_PAIRS` | 1 in production (0 if unset) | Decode compressor pair pooling on the GPU (layers 2, 8, 14): the unpaired row stays a row of the retained projection; verification keeps the block's projections for rollback; snapshots read it back. [Details](#ww_decode_device_pairs) |
| `WW_FAST_BUILD` | 1 in production (0 if unset) | Parallel decode descriptor builder (routes staged in shared memory, block-scan offsets). Same descriptors; 20.7 µs → a few µs per call on the critical path; +1.5 % at 25k. |
| `WW_ASYNC_TRANSIENTS` | 0 in production (0 if unset) | Use the CUDA stream-ordered allocator for scratch buffers. The runtime publishes new storage before use and fences reuse and release against both GPUs’ main and registered side streams, including staging, transfer and upload. [Details](#ww_async_transients) |
| `WW_RESERVE_ON_FAIL` | 1 in production (0 if unset) | Try an allocation before reserving space or evicting expert slots. Applies to both plain and stream-ordered scratch. An out-of-memory result enters the allocator’s recovery path. [Controlled runs](../benchmarks/results/decode/round43-allocator.json) |
| `WW_SCRATCH_PREFLIGHT` | 0 | Set to 1 to require physical free bytes for a new plain scratch buffer of at least 256 MiB plus the configured recovery margin. The threshold uses capacity after size-class rounding. A pool hit bypasses the check. [Details](#ww_scratch_preflight) |
| `WW_SCRATCH_RECOVERY_MARGIN_MIB` | 64 | Nonnegative integer MiB of extra space for the optional physical preflight and plain scratch OOM recovery. With preflight disabled and optimistic allocation, the first retry uses the reservation estimate. [Details](#ww_scratch_recovery_margin_mib) |
| `WW_SCRATCH_RECOVERY_TRACE` | 0 | Set to 1 to trace each plain scratch OOM recovery and retry on the allocating device, plus the first attempt for new allocations of at least 256 MiB. [Details](#ww_scratch_recovery_trace) |
| `WW_RESIDENT_NOWAIT` | 0 | Decode MoE layers (resident GPU dispatch) launch their expert kernels from device-built descriptors before the host reads the routes; slot-less routes are fixed up after the kernels. [Details](#ww_resident_nowait) |
| `WW_FETCH_SPLIT` | 1 in Compose (0 if unset) | R4-7 fetch hiding on the waiting resident decode path: a layer that fetches experts runs the already-resident experts first, then the fetched ones. The copies overlap the first pass. [Details](#ww_fetch_split) |
| `WW_EXPERT_GRID_FIT` | `1` in Compose (0 if unset) | The waiting resident decode path launches its expert `project` passes with grid.y = the exact job count instead of the descriptor bound (today 4.3–4.8× the real jobs). Bit-exact. [Details](#ww_expert_grid_fit) |
| `WW_EXPERT_EPILOGUE_FUSE` | unset (off) | Experimental, bit-exact: the target's expert passes launch two fused projections instead of `project` + `prepare_down` + `project` + `rotate_output`. [Details](#ww_expert_epilogue_fuse) |
| `WW_DRAFT_EXPERT_GROUP` | unset (off) | Experimental, bit-exact: the drafter's MTP-layer expert groups fold the descriptor write into the input rotation and fuse the split-K epilogues (per MTP stage 6 → 3 launches). [Details](#ww_draft_expert_group) |
| `WW_CP_INDEX` | 0 | `1`: context-parallel decode index (F8 stage 1a): the decode index scans are split across both GPUs and merged exactly. [Details](#ww_cp_index) |
| `WW_INDEX_SELECT_BATCH` (`WW_INDEX_SELECT_BATCH_MIB`, 64) | `1` in Compose (0 if unset) | `1`: batched decode index top-k (roofline item #2, stage 1): grouped decode runs the index selection of all sessions as one batched sequence. Same picks and blocks bit for bit. [Details](#ww_index_select_batch-ww_index_select_batch_mib-64) |
| `WW_INDEX_SELECT_RADIX` | `1` in Compose (0 if unset) | With `WW_INDEX_SELECT_BATCH=1` (stage 2): each group's selection is a radix select over the same rank keys, 3 (6 at layer 20) selection launches per group instead of 8–11. Exact. [Details](#ww_index_select_radix) |
| `WW_SYNC_FREE` | 0 | With `WW_CPU_EXPERTS=1`: decode MoE layers never read routes back; slot-less routes are published to the CPU pool from the GPU (miss-log ring for async promotion), the peer collect runs at the upper bound with a device count. Flat at 400k, −1.6 % at 25k. |
| `WW_DECODE_TP` | 0 | Tensor-parallel decode attention: heads 0–31 on the layer owner, 32–63 on the peer from mirrored window rings / compressed rows / picks; `wo_a`/`wo_b` halves. −20 % at 6 × 400k: the peer mirrors take expert-cache room. |
| `WW_PREFETCH` (`WW_PREFETCH_MAX`, 2) | 0 | Prefetch predicted cold experts during attention (router on the attention input predicts 42 % of misses). −9 % at 25k, −10 % at 400k: the extra router, readback and host wait per layer cost more than the hidden uploads. |
| `WW_LAZY_CAPACITY` | 1 in Compose (0 if unset) | Decode layers whose experts are all resident skip `capacity()` (`cudaMemGetInfo` + idle-transient reclaim). [Details](#ww_lazy_capacity) |
| `WW_DECODE_FULL_DENSE`, `WW_DECODE_PEER_MOVE`, `WW_SLOT_FREE_ALL` | 0 | Rejected experiments (−15 %, −2 %, did not fix the Xid); see the ledger. [Details](#ww_decode_full_dense-ww_decode_peer_move-ww_slot_free_all) |
| `WW_ALLOC_TRACE`, `WW_LOOKAHEAD_PROBE` | 0 | Diagnostics: call-site histogram of transient-pool misses; router-on-attention-input miss prediction report. With `WW_DECODE_ARENA=1` the histogram also tags arena growth (`[arena-grow]`) and over-cap pooled misses (`[arena-fallback]`). |
| `WW_DECODE_ARENA` | 0 | Decode-step transients (drafting and the target verification pass, never prompt chunks) come from a per-device arena that the [expert cache](glossary.md#expert-cache)'s `capacity()` reclaim, the post-prompt trim and the pool trims cannot free. [Details](#ww_decode_arena) |
| `WW_DECODE_ARENA=2` | 2 in Compose (0 if unset) | The v2 bump arena: owner-stream decode-step transients are bump-allocated from a few per-device chunks and reused with **no fence**. [Details](#ww_decode_arena2) |
| `WW_DECODE_ARENA_MIB` | 128 in Compose; 512 (v1), 256 (v2) if unset | Per-device arena cap. [Details](#ww_decode_arena_mib) |
| `WW_DECODE_ARENA_MAX_SLICE_MIB` | 64 | v2 only: requests above this size take the pooled path (`arena_v2_oversize`). They are few per step (the 25k step logits, ~150 MiB; the warm-up's wide verifications) but would otherwise pin the arena at its cap. The 404k indexer workspace (46–48 MiB) stays below it. |
| `WW_DECODE_ARENA_IDLE_STEPS` | 256 | Free arena buffers left idle for more than this many decode steps (checked every 16 steps; 0 = never). |
| `WW_PEER_OUTPUT_RING` | 0 | `<slots>` (1–8): persistent per-device destinations for the decode peer collect instead of a pooled buffer per layer. Lever F1, not promoted; keep 0. [Details](#ww_peer_output_ring) |
| `WW_PEER_OUTPUT_RING_MAX_MIB` | 64 | Ring requests above this size take the pooled path (`fallbacks`); a slot never grows past it. |
| `WW_MEMINFO_CACHE` | `2` in Compose (0 if unset) | Inside a decode step, the expert cache's `capacity()` estimates free VRAM from tracked allocations instead of calling `cudaMemGetInfo`. Mode `2` is deployed (r73); mode `1` was rejected: do not enable it. [Details](#ww_meminfo_cache) |
| `WW_FREE_BATCH` | 1 in Compose (0 if unset) | The idle-pool reclaim in `capacity()` (and the pool trim) retires its plain buffers behind one all-stream fence per batch instead of one fence per buffer. [Details](#ww_free_batch) |
| `WW_SLOT_TABLE_BATCH` | 0 | A resident decode layer's device slot-table updates (capacity and miss evictions, uploads) are queued and launched as one kernel per device before the descriptor build instead of one `slot_table_set` launch each. Identical table contents. [Details](#ww_slot_table_batch) |
| `WW_RES_ACQUIRE_LITE` | 1 in Compose (0 if unset) | C6 host path. Deployed r73, together with `WW_MEMINFO_CACHE=2`. [Details](#ww_res_acquire_lite) |
| `WW_COLD_PROMPT` | 1 in Compose (0 if unset) | Wide prompt groups run cold experts from the pinned copies through a per-device VRAM staging ring, batch-pipelined. [Details](#ww_cold_prompt) |
| `WW_GPU_ROUTER_FULL` | `0` | GPU router (top-k on the device) on the full-slot prompt path as well; the host still reads the packed routes back. Round 20: −5 % on fresh 60k–196k prompts. |
| `WW_GPU_PROMPT_DESC` | `0` | Static-layout prompt layers build their expert descriptors on the GPUs (`ds_prompt_desc_build`); the host reads back counts and cold rows only. Bit-identical; performance neutral so far (ledger). |
| `WW_OWNER_DIV` | `2` | The layer owner runs experts with `expert % div == 0`, the peer the rest; the pinned hot set follows the rule. 2 = even/odd. Larger values measured slower (ledger). |
| `WW_PROMPT_GROUPS` | `1` | Slices per device per layer for the static layout's whole-layer prompt group, cut at expert boundaries (deployed: 4). |
| `WW_XFER_COLLECT` | `1` | Prompt layers run the peer collect copy on the link's transfer stream, overlapped with the owner's expert kernels. |
| `WW_GPU_EMBED` | `0` | Token embeddings are gathered on the GPU from a pinned, mapped copy of the BF16 table (1.23 GiB host RAM, pinned at startup) instead of converted on the host and uploaded per chunk. Bit-identical. Deployed: 1 (round 21: fresh 196k 21.7 → 20.8 s). |
| `WW_FUSE_RESIDUAL` | `0` | Prompt layers run `expand_prepare`: the branch output is expanded into the four streams and the next branch input (collapse, RMS, norm) is produced in the same kernel; the hyper-connection projection GEMM and a small `mix_update` kernel follow. [Details](#ww_fuse_residual) |
| `WW_EXPAND_PREPARE_V2` | `1` in Compose (0 if unset) | [Details](#ww_expand_prepare_v2) |
| `WW_GROUP_ATTN` | `0` | Decode steps run the sparse attention core (key gather, QK, softmax, PV) as one grouped launch per kernel for all sessions, driven by per-token descriptors (`FastTok`); each span's window update and output rotation follow the grouped launch. [Details](#ww_group_attn) |
| `WW_GROUP_ROT` | `0` | With grouped attention: query rotation, window packing and output rotation run once per layer for all decode spans (step-concatenated rotary table). Bit-identical. Deployed: 1 (round 24). |
| `WW_GROUP_WIN` | `0` | With grouped rotations: the spans' window-ring writes run as one row-copy kernel (`ds4_attn_window_rows`). Bit-identical. Deployed: 1 (round 24). |
| `WW_QKV_PREP_FUSE` | `1` in Compose (0 if unset) | `1` (exactly), on the grouped decode route: the window-key norm, query rotation and window packing run as one `qkv_prep` launch, and the window-row copies + output rotation as one `window_out_rot` launch. [Details](#ww_qkv_prep_fuse) |
| `WW_FAST_ATTN_V2` | `1` in Compose (0 if unset) | [Details](#ww_fast_attn_v2) |
| `WW_FAST_ATTN_V3` | `1` in Compose (0 if unset), with `WW_FAST_ATTN_V3_MIN_ROWS=16` | `1`: head-group sharing in the grouped decode attention core (stage B-lite): K and V cross L2 → shared memory once instead of 4×. Deployed r79 with the 16-row threshold (`WW_FAST_ATTN_V3_MIN_ROWS`). [Details](#ww_fast_attn_v3) |
| `WW_FAST_ATTN_V3_MIN_ROWS` | unset (0 = no threshold) | Row threshold for `WW_FAST_ATTN_V3=1`: a grouped decode attention launch with fewer than n rows runs v2, one with ≥ n rows runs v3 (decimal 0–4096; unset or 0 = v3 at every launch, the old semantics; it never turns v3 on by itself). [Details](#ww_fast_attn_v3_min_rows) |
| `WW_HALVES_CONCURRENT` | `0` | Head-parallel prompt `wo_b`: both packed input halves cross the link at once on per-side transfer streams (the null-stream pushes serialized). Exact. Deployed: 1 (round 25, −3.4 % at fresh 196k). |
| `WW_FUSED_FINISH` | `0` | Full-slot prompt path: the peer's per-token sums are added inside `finish` via per-slot codes instead of zeroing/scattering slots. Exact. Deployed: 1 (round 25, −2 %). |
| `WW_HALF_COLLECT` | `0` | The peer's per-token expert sums cross as FP16 (saturated). New output class; GSM8K/HumanEval unchanged. Deployed: 1 (round 25, −3.7 %). |
| `WW_EARLY_STAGE` | `0` | The half-precision MoE input goes to the peer right after the link opens, not after the router and shared expert. Exact. Deployed: 1 (round 25, −0.8 %). |
| `WW_MOVE_BF16` | `0` | Layer-20 hand-off of the BF16-exact residual streams as BF16 (half the bytes). Exact. Deployed: 1 (round 26). |
| `WW_FLASH_ROT` | `0` | Prompt flash attention: query rotation fused into the BF16 cast before the kernel, output inverse rotation + FP8 QDQ into the cast after it. Exact. Deployed: 1 (round 26, −3.7 %). |
| `WW_H_BF16` | `0` | Prompt chunks keep the four residual streams in BF16 (half the bytes); new output class. Deployed: 1 (round 28). [Details](#ww_h_bf16) |
| `WW_Q_BF16` | `0` | Head-parallel prompt query halves written BF16 by the `wq_b` GEMM scatter and read BF16 by the fused flash cast. Exact. Deployed: 1 (round 29). |
| `WW_O_BF16` | `0` | Head-parallel prompt attention-output halves stored BF16 (FP8-quantized values, exact) and read BF16 by `wo_a`'s quantizer. Exact. Deployed: 1 (round 29). |
| `WW_STAGE_STREAM` | `0` | Early x staging (`WW_EARLY_STAGE`) on its own non-blocking peer stream, event-ordered. A peer copy on the peer's legacy null stream also held the owner's null stream for its full 2.3 ms. Exact. Deployed: 1 (round 30). |
| `WW_PREFILL_COPY_HIDE` | unset (off) | Prefill lever 1 (exposed prompt copies, r78 profile), boot-only, lossless (same bytes into the same buffers, same kernels). [Details](#ww_prefill_copy_hide) |
| `WW_PROMPT_PEER_WORK` | `1` in Compose (off if unset) | Prompt chunks run the hyper-connection projection and `mix_update` of every fused residual boundary on the owner's side stream, so the FFN input, router, x push and attention q-path no longer queue behind them. Bit-identical. [Details](#ww_prompt_peer_work) |
| `WW_PREFIX_STORE_ASYNC` | `1` in Compose (off if unset) | Prefix-checkpoint stores (2.5 s per six-client [prime](glossary.md#prime)) become D2H copies on a per-device store stream into a pinned image, published in store order. Bytes identical. [Details](#ww_prefix_store_async) |
| `WW_ENGRAM_RETURN_SLICED`, `WW_ENGRAM_RETURN_SLICES` | `1` in Compose (off if unset), 4 | The Engram `wkv` tensor-parallel return (layers 1 and 14) runs in token slices (1–8); the owner applies each slice while the later ones are in flight. Bit-identical. [Details](#ww_engram_return_sliced-ww_engram_return_slices) |
| `WW_EARLY_STAGING` | `1` in Compose (`0` if unset) | Decode resident MoE entry (idle-ledger lever N1): the route and x staging copies to the peer are issued right after the router top-k, before the shared expert. Bit-identical. [Details](#ww_early_staging) |
| `WW_HC_SIDE_STREAM` | `1` in Compose (`0` if unset) | Decode steps: the hyper-connection projection and the deferred `mix_update` of each fused residual boundary run on a per-device side stream, overlapped with the next branch. Bit-identical. [Details](#ww_hc_side_stream) |
| `WW_CUBLAS_WORKSPACE_MIB` | `32` in Compose (unset = cuBLAS default pool) | `<n>` or `<legacy>,<side>` (each 1..=1024): every dense context gets an engine-owned, tracked cuBLAS workspace of that many MiB. 32 since r79 (restores bit-exactness). [Details](#ww_cublas_workspace_mib) |
| `WW_HOP_FUSION` | `staging,tp,collect` in Compose (off if unset) | R4-9 hop fusion, comma list of `staging`, `tp`, `collect` (stage 2: the MoE peer collect, needs `staging`; without it `collect` boots inert with a line). [Details](#ww_hop_fusion) |
| `WW_HOP_FUSION_MODE` | `flag` (set explicitly in Compose) | `event`: the same P2P stores, but the consumer waits one cross-device event recorded after the producer instead of polling (stage 0's "R4-9-lite" fallback; no timeout machinery). |
| `WW_HOP_FUSION_TIMEOUT_MS` | `10000` | The pollers' spin bound: a deadlock detector, not a latency knob. What a timeout does is listed under [`WW_HOP_FUSION`](#ww_hop_fusion). |
| `WW_HOP_FUSION_ROWS` | derived | Landing row bound (1..=128); default max over n = 1..`WW_MAX_SEQS` of n x (width(n) + 1), width(1) = `WW_SPEC_K_SOLO`, else `WW_SPEC_K` (production 36 with the released drafter, K = 5: boot line `rows <= 36`; 48 with the 1017 code head, K = 7). [Details](#ww_hop_fusion_rows) |
| `WW_SPLIT_ARGMAX` | `1` in Compose (0 if unset) | Target token selection from per-half candidates: each GPU reduces its half of the vocabulary head and only the peer's winners cross the link. `1`: greedy and sampled rows split; `greedy`: sampled sessions gather the full rows first. [Details](#ww_split_argmax) |
| `WW_HOP_FUSION_TP_RETURN` | `direct` in Compose (`push` if unset) | `direct`: the fused TP return of modes 3/4/7 is stored into the owner's landing by the projection's last kernel and published by a separate one-thread signal kernel, instead of projected into the peer's own buffer and pushed (mode 2 always pushes). [Details](#ww_hop_fusion_tp_return) |
| `WW_HOP_FUSION_COLLECT` | `push` | `direct`: the peer's expert passes store the fused collect's rows straight into the owner's landing. Do not use. [Details](#ww_hop_fusion_collect) |
| `WW_HOP_FUSION_STAGING` | `push` | `direct` (needs `staging`): in a fused decode staging layer the producers store the payload into the peer's staging landing themselves. Bit-identical; not deployed. [Details](#ww_hop_fusion_staging) |
| `WW_HOP_FUSION_STAGING_X_ROWS` | unset (no cap) | With `WW_HOP_FUSION_STAGING=direct`: the FFN-input kernel stores `x` into the landing only in steps of at most this many rows (1..=128); wider steps keep direct routes and push `x` on the hop side stream (overlapped with the shared expert). [Details](#ww_hop_fusion_staging_x_rows) |
| `WW_HOP_FUSION_TP_INPUT` | `push` | `direct` (needs `tp`; §10.13): the q norm stores the fused `wq_b` input straight into the peer's TP-input landing. [Details](#ww_hop_fusion_tp_input) |
| `WW_UPLOAD_STREAM` | `attn,route` in Compose (off if unset) | `attn`: grouped decode attention's three small per-layer H2D uploads run on a non-blocking copy stream; `attn,route` also moves the router read-back there. `attn,route` deployed r73. [Details](#ww_upload_stream) |
| `WW_WARMUP` | `0` | Before serving, one synthetic 24.8k-token prompt (two chunks + tail, two generated tokens) that bypasses the prefix store, so the first request after a boot does not pay ~1 s of first-use cost. Boot +3.5 s. Deployed: 1 (round 30). |
| `WW_PEER_PAGES` | `0` | Head-parallel prompts keep the peer's compressed flash pages per source for the whole prompt and send only pages with new rows (the full set, re-sent every chunk, reached ~150 MB per layer per chunk at 505k). [Details](#ww_peer_pages) |
| `WW_COLLECT_SLICES` | `1` | The peer reduces its per-token expert sums in n token slices; the owner's transfer stream copies each slice once reduced and `finish_peer` runs per slice as it lands (FP16 collect + fused finish only). Exact. Deployed: 4 (round 30). |
| `WW_WOB_SLICES` | `1` | Concurrent `wo_b` halves exchange (`WW_HALVES_CONCURRENT`) pipelined in n token slices: input halves, per-slice GEMMs and the peer's result copy overlap. Exact; −3 % on fresh 60k / 196k at n=4. |
| `WW_DEFER_FINISH` | `0` | Sliced collect leaves its `finish_peer` slices to the fused residual `expand_prepare`, which interleaves them per slice. Exact but flat; off. |
| `WW_POOL_EVICT` | `0` | A full transient pool evicts its largest idle buffers that are bigger than the one being released. No measurable effect; off. |
| `WW_WARMUP_TRIM` | `1` | With `WW_WARMUP`, free the transient pools' idle buffers after the warm-up prompt. |
| `WW_WARMUP_DECODE` | `1` | With `WW_WARMUP`, the boot warm-up also decodes: the boot prompt with the drafter on, three forced lookup verifications and one [wave](glossary.md#wave) of concurrent sessions. `0` = the prompt-only warm-up. [Details](#ww_warmup_decode) |
| `WW_RANK_DROP` | `0` | At a scheduler step with no prompt in progress, free every unpinned TP2 rank shard. [Details](#ww_rank_drop) |
| `WW_PROMPT_BUFFER_RELEASE` (`WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB`, 128; `WW_PROMPT_BUFFER_RELEASE_IDLE_STEPS`, 1) | `1` in Compose (`0` if unset) | R4-1c: at a scheduler step with no prompt in progress, free the grow-only buffers a prompt chunk sized that hold more than the floor. Deployed r70. [Details](#ww_prompt_buffer_release-ww_prompt_buffer_release_floor_mib-128-ww_prompt_buffer_release_idle_steps-1) |
| `WW_REUSE_QUANT` | `0` | Consecutive prompt projections of the same activation (`wq_a`→`wkv`, shared-expert gate→up, compressor wkv→gate) reuse the MXFP8-quantized input. Exact. Deployed: 1 (round 32). |
| `WW_Y_BF16` | `0` | The MoE output reaches the fused residual expand as BF16 (BF16-exact values). Exact. Deployed: 1 (round 32). |
| `WW_DOT_TILE` | `0` | `stable_dot` (router / hc / compressor dots) processes 8 or 16 tokens per block at larger batches (fewer weight re-reads; identical sums). |
| `WW_STABLE_DOT_WS` | `1` in Compose (0 if unset) | Mode 5/6 projections run a weight-stationary `stable_dot`: a CTA keeps 8 or 16 weight rows in registers and streams the activations once. Bit-exact by construction (kernel-roofline item #6). [Details](#ww_stable_dot_ws) |
| `WW_STABLE_DOT_WS_R` | `8` in Compose (unset = automatic) | Rows per CTA of the weight-stationary `stable_dot` (`WW_STABLE_DOT_WS=1`, plain and grouped launches): `4`, `8` or `16`; unset keeps today's choice (16 above 16 rows when the rows divide, else 8). [Details](#ww_stable_dot_ws_r) |
| `WW_STABLE_DOT_WS_TB` | `4` in Compose (unset = `8`) | **Deployed 2026-12-07 (r77, with `WW_STABLE_DOT_WS_R=8`; see that row).** Tokens per CTA of the weight-stationary `stable_dot`: `4`, `8` or `16`. Bit-exact for every value. Same test and design as `WW_STABLE_DOT_WS_R`. |
| `WW_DENSE_GROUPED` | `0` | Decode/verification only: independent dense projections that read one input run as one grouped launch sequence. Bit-exact; not adopted (r77). [Details](#ww_dense_grouped) |
| `WW_PDL` | `0` | Decode target forward only: launch the main decode kernels with programmatic dependent launch (PDL). Measured in session R (−0.36 to −0.51 ms per planning step); not merged. [Details](#ww_pdl) |
| `WW_ROUTE_TOPK_V2` | `1` in Compose (0 if unset) | `route_topk_kernel` overload that keeps the per-lane top-6 state in registers. Identical selection, ties, order and weights. [Details](#ww_route_topk_v2) |
| `WW_DECODE_INDEX_MMA` | `0` (3 in Compose) | Decode uses the tensor-core indexer scorer (mode 2) like prompts, instead of the scalar FP32 scorer whose cost grows with context. New output class (GSM8K 98.5 %, HumanEval 159/164, needles 10/10). +2–3 % decode at 25k and 400k. [Details](#ww_decode_index_mma) |
| `WW_INDEX_SCORE_EPILOGUE` | `2` in Compose (`1` if unset) | `2` (internal mode 6): a quad-relay epilogue in `score_mma_rows(QuadRelay<true>, …)`; `3` (internal mode 7): the same relay without the column permutation. Both bit-identical to mode 5. [Details](#ww_index_score_epilogue) |
| `WW_HALF_STAGE` | `0` | S8B prompt layers stage the owner's activation to the peer as half (rounded once on the owner; the S8B path rounds it anyway). Round 20c: −2–3 % on fresh prompts, bit-identical output. |
| `WW_PEER_REDUCE` | 1 | On the full-slot prompt path the peer sums its expert outputs per token before the collect (batch × H floats cross instead of rows × H). Deterministic; the K-way sum order differs from the serial finish |
| `WW_EXPERT_STATS` | unset | Path for per-(layer, expert) routing counts (decode and prompt rows), written every 60 s; input for `tools/make_plan.py` |
| `WW_TP2_MIN_ROWS` | 128 | Minimum rows for a backbone prompt chunk to take the TP2 rank-shard path (smaller chunks use full slots) |
| `WW_TP2_HITS_FIRST` | 0 | Order each TP2 prompt layer's expert groups so resident shards run before the misses are staged. Bit-exact; fresh-process 196k flat and 16k +0.3 s over 5 pairs, so off. [Results](../benchmarks/experiment-ledger.md) |
| `WW_NVTX` | 0 | Emit NVTX ranges for the prompt phases so Nsight can attribute GPU busy time per host phase (`-t cuda,osrt,nvtx`) |
| `WW_RANK_RECLAIM` | 0 | Whether the prompt rank-shard capacity check may reclaim pooled transient buffers. Off by default. [Details](#ww_rank_reclaim) |
| `WW_DECODE_PIPELINE` | 0 | Run decode batches of 2+ sessions as two interleaved lanes. Bit-exact but slower (C6 480 vs 556 tok/s): per-layer fixed costs double. Kept for reference; see docs/notes/decode-pipelining.md |
| `WW_SHARD_VERIFY` | 0 | Compare the first N GPU-built shards byte for byte with host-built ones and log mismatches; diagnostic only, slow |
| `WW_RESIDENCY_CENSUS` | 0 | At layer 0 of each prompt chunk, log how much of the routed-expert checkpoint is in the page cache, split by GPU residency; diagnostic only |
| `WW_ENGRAM_MLOCK` | 0 | Lock the 103 GiB Engram tables in RAM (needs `ulimits: memlock: -1`). Helps prompts after decode, costs 1–2 s on a fresh server and 103 GiB of RAM; not recommended. [Results](../benchmarks/reports/round8-20261129.md) |
| `WW_PREFILL_TIMING` | 0 | Set 1 to log a host time split of each prompt chunk (attention, router wait, routing, TP2 expert phases, uploads, expert slot mallocs and evictions, expert preads, Engram), labelled with the step's prompt length, restored rows and turn clip |
| `WW_DEBUG_SYNC` | 0 | Set 1 to synchronize both GPUs after each prompt stage and name the stage whose queued work faulted. Very slow; diagnostic only |
| `WW_MOE_STATS` | 0 | Set 1 to log expert routes, uploads and the full-slot/rank-shard census once per target, verification and draft pass |
| `WW_STEP_TIMING` | 0 | Set 1 to log the host time split (draft, target forward, scoring) averaged over 256 concurrent decode steps; diagnostic only. [Details](#ww_step_timing) |
| `WW_PROMPT_LOOKUP`, `WW_LOOKUP_K` | 1, 128 | Copy proposals from source tokens already present in the prompt |
| `WW_OUTPUT_LOOKUP` | `repeated` in the recommended TP2 profile | Use recent verified output for a single client and repeated patterns from each active client's own output concurrently. Weak concurrent matches fall back to DSpark. Select `single`, `0` or `1` to change the policy. |
| `WW_C1_OUTPUT_CONSENSUS` | 1 in the recommended TP2 profile | Use repeated output structure for a lone decoder. Set to 0 to disable single-client consensus. |
| `WW_EXTEND_REPETITION` | 1 in the recommended TP2 profile | Extend strongly supported repetition proposals to two periods and up to 96 tokens for single-client and concurrent decoding. |
| `WW_HEAD_ROW_TILES` | 1 in the recommended TP2 profile | Reuse vocabulary-head weights across multiple eight-row tiles during target verification. |
| `WW_HEAD_TOKEN_TILES` | `8` in Compose (unset = today's head tiling) | `1`, `2`, `4` or `8`: the most 8-row token tiles one vocabulary-head CTA covers, for every head projection (target verification, drafter, prompt logits); the count is the fewest power-of-two tiles that cover the rows, capped at the value. [Details](#ww_head_token_tiles) |
| `WW_TP2_INDEX` | 1 in the recommended TP2 profile | Split eligible prompt-index query tiles across both GPUs. The isolated index stage is faster; request-level impact depends on workload. Set to 0 to disable. |
| `serve --chunk-size` | 12288 in the TP2 profile (`WW_PREFILL_CHUNK`) | Physical prompt compute batch size. Prefix KV checkpoints are 64-token aligned and independent of this size. 16384 was measured in r82 and rejected. [Details](#serve---chunk-size) |
| `WW_RECIPE_PREFILL` | 0 | Use the model pack’s S8B expert kernel for target prefill batches of at least 128 tokens. Requires the `recipe-prefill` Cargo feature. [Build and comparison](../benchmarks/reports/local-vllm-prefill.md) |
| `WW_PREFILL_DECODER_PRUNE` | 0 | Set to 1 to defer the 19 local decoder layers on prompt chunks whose state will expire before the next reusable prefix or output. [Cold-prefill measurements](../benchmarks/reports/cold-prefill-optimization.md) |
| `WW_PREFILL_MX_TILES`, `WW_VERIFY_MX_TILES` | 4, 4 | Number of packed projection tiles per block during prompt ingestion and multi-token target verification |
| `WW_VERIFY_MX_TILES_UPTO` | `48` in Compose (0 if unset) | Verification projections of at most this many rows use one token tile per block whatever `WW_VERIFY_MX_TILES` says (0 = off; 1–31 are inert and warn, since fewer than 32 rows already run one tile). [Details](#ww_verify_mx_tiles_upto) |
| `WW_PARALLEL_PREFILL_ROUTER` | 1 | Select routed experts across prompt rows using the CPU worker pool |
| `WW_OVERLAP_PREFILL_ENGRAM` | 0 | Optionally overlap Engram reads with target GPU work during prefill |
| `WW_ADAPTIVE_LOOKUP` | 1 | Select learned vs. source proposals from contiguous matches. Use 0 for fixed-width source lookup |
| `WW_PREFIX_OVERLAP` | 0 | Adds aggregate `prefix_overlap` counters to authenticated `/metrics`. [Details](#ww_prefix_overlap) |
| `WW_PREFIX_WAIT_MS` | 0 | Experimental native admission delay for a compatible cold prefix. Range 0–10,000 ms, checked between scheduler turns. The benchmark harness passes this setting through. [Round 49 procedure](../benchmarks/pi-edit/README.md#native-scheduler-prefix-wait-bracket-round-49) |
| `WW_PREFIX_RAM_MIB`, `WW_PREFIX_DISK_MIB` | 6144, 65536 | Compose prefix budgets in MiB. A standalone process defaults to 2048 MiB RAM. |
| `WW_PREFIX_PENDING_PIN` | unset (= on with `WW_PROMPT_ORDER=arrival…:short=…`, off otherwise) | `1`: when a prompt finishes, pin two of its prefix checkpoints in the RAM prefix tier so other prompts' checkpoints cannot evict them. Speed and placement only. [Details](#ww_prefix_pending_pin) |
| `WW_AGENT_TEXT_CACHE` | 1 | Reuse token IDs for unchanged text in later requests. [Long-history replay](../benchmarks/reports/agent-followups.md) |
| `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` | 32768 | Maximum tool-call history length eligible for prefill while the engine is idle. [Tool-return benchmark](../benchmarks/reports/tool-return.md) |
| `WW_IDLE_OWN_OUTPUT` | 0 | `1` / `solo` (needs turn steps): each finished response is prefilled at idle, so the next turn restores there (exact; session N). [Details](#ww_idle_own_output) |
| `WW_PREFIX_OWN_OUTPUT_KV` | 0 | `1`: store the decode-written state of each finished response; the next turn restores it (a new output class, quality-gated). Untested on a GPU. [Design and build](notes/turn-ttft-floor-and-own-output-2026-12-11.md#25-built-branch-featureown-output-prefix-2026-12-11-cpu-only-not-yet-on-a-gpu) |
| `WW_HOST_PREFIX_DIR` | `~/.cache/white-whale/prefix` | Private host bind mount for restart-persistent KV and drafter windows |

From the repository root on the workstation, select the released drafter with the following command. Omit the environment overrides to return to the deployed profile.

```sh
WW_DRAFTER=released docker compose --env-file ../models/.env -f compose.yml -f deploy/profiles/decode-round2.yml -f deploy/profiles/coding.yml -f deploy/profiles/concurrent-coding.yml up --no-build -d --wait
```

- For a target-only control, set both `WW_DRAFTER=none` and `WW_PROMPT_LOOKUP=0`.
- Standalone commands also accept `--drafter code|released|none` and `--spec-k N`.
- Compose sets the numerical and hardware switches used in the benchmarks. [Deployment configuration](../compose.yml)

### Allocation recovery

Every plain (cudaMalloc) scratch growth on the prompt path gets one evict-and-retry when the cudaMalloc is refused,
on by default (2026-12-08; [design, inventory, GPU plan](notes/prefill-scratch-recovery-2026-12-08.md)). The recovery is
the expert cache's allocation pressure pass, the same one the MoE allocations use:

- It reclaims idle pools first, then LFU expert slots, each freed behind its slot-lifetime fence.
- Pinned and peer-protected slots stay.
- The meminfo estimate is invalidated.
- The pass runs until the bytes still missing plus `WW_SCRATCH_RECOVERY_MARGIN_MIB` are physically free, then the
  growth runs once more.

The growths that retry:

- dense context scratch (cuBLASLt prompt workspace, BF16 input, split-K partials), grown by `ds_dense_prepare` before
  the projection: single-device, head-parallel group ranges, TP `project` / `project_split` / `project_halves` (at
  slice size);
- TP staging;
- attention buffers (`GpuBuffer::prepare`);
- the TP2 prompt index peer stage / mirror;
- the MoE peer link, prompt descriptors, kernel / cold scratch, shard builder and slot table;
- pooled transient scratch;
- the split-argmax state.

The context-parallel index (off) still falls back instead.

- Each recovery logs `scratch recovery: <buffer> device=… needed X MiB, evicted N slots` (or `scratch recovery failed:
  …`).
- `/metrics` counts them as `scratch_recoveries` and `scratch_recovery_failures`.
- Outputs are unchanged, because only allocation placement moves.

Every request that ends in an error response also logs one server-side line where the error is produced:
`request error id=… phase=request|queue|admit|resume|prefill|decode class=…: <text>`. `/metrics` counts them under
`request_errors`, by class (`out_of_memory`, `internal`, `bad_request`, `overloaded`, `unauthorized`).

## Runtime-switchable flags

26 dispatch-only flags can be changed on a running server through `/admin/flags`:

- **Which flags:** kernel variants, tilings, the split argmax, the confidence threshold pair and step timing. Every other flag is boot-only.
- **When a change applies:** a change is adopted between two engine calls on the inference thread, never inside a step or prompt chunk.
- **Reference:** the list, accepted values, refusal rules and `WW_ADMIN_FLAGS` are in [CONFIGURATION.md](../CONFIGURATION.md#runtime-flags-endpoint). The per-flag safety argument and the tests are in the [runtime flags note](notes/runtime-flags-2026-12-07.md).

## Flag details

Measurement records and longer descriptions for the [flag table](#drafters-and-flags) rows whose text did not fit in a cell, in table order. Each row links to its entry here.

### `WW_SPEC_K_SOLO`

- When set: a boot line, `/metrics` `spec_k_solo_steps` (steps with one verifying session) / `spec_k_multi_steps`, and `solo_*` fields on the per-request `speculative source=learned` line.
- 6 since 2026-12-15 with the 1214 pack's released drafter (session pack-1214, boot arms at widths 5, 6, 7, 9 and 12; [report](../benchmarks/reports/session-pack-1214-20261214.md)): against 9, planning C1 T = 1 +21.8 / +13.3 % at seed bases 1000 / 20261210, C1 404k +8.8 % (5.49 against 5.19 tokens per step), C6 404k flat; 12 lost 5–15 %.
- Deployed 9 on 2026-12-06 (R3-4a, image `tp2-r68d-20261206`), with the 1017 code-tuned head. [Report](../benchmarks/reports/r3-spec-k-solo-20261206.md) [Design](notes/spec-k-by-sessions-2026-12-06.md)
  - [C1](glossary.md#c1-c6) 404k +3.2 %: 227.5 against 220.2 / 220.5 tok/s, 6.35 tokens per step against 5.86.
  - C6 404k and 25k C6 at the controls (`draft_width` unchanged); outputs identical.
  - C1 expert fills per committed token ×1.07.

### `WW_CONFIDENCE_POLICY`

- **Deployed 2026-12-07 (r76, X2).**
- C1 404k 324.2 / 324.8 → **328.0 tok/s** (step 19.55 / 19.52 → 18.86 ms, 6.35 → 6.19 tokens and 8.29 → 7.43 verify rows per step; replay predicted 6.14 / 7.44), C6 404k `forward_ms` 40.97 / 41.12 → 40.73 (step ms per committed token flat), 25k 729 → 732, C1 expert fills per committed token ×0.92, outputs identical; trace boot: 5,147 learned rounds, 0 policy-check mismatches.
- Rejected arms: X1 `survival:0.25/fixed:0.5` (C1 317.0: 5.95 tokens per step, 0.13 below the replay) and X3 `fixed:0.55` (C1 314.3; C6 per token −3 % but 25k −1.2 %). [Report](../benchmarks/reports/r76-gate-policy-contexts-20261207.md).
- A confidence-gate policy in `confidence_replay.py` notation: `SOLO/MULTI`, or one side for both; a side is `none` or components joined by `+` (all must pass): `fixed:T` (cut at the first position whose score < T), `survival:C` (cut where the running product of scores < C), `depth:T1,T2,...` (per-position thresholds, last repeats), `ramp:T0,D` (threshold T0 + D·j), `cap:L`.
- Solo = one session verifies in the step. Parsed once at boot (a bad value fails the boot) with a `confidence policy:` boot line; refuses `WW_ADAPTIVE_DRAFT_BUDGET=1` / `WW_BATCH_DRAFT_BUDGET_PER_REQUEST`.
- Kept length = the replay tool's on the scores the trace prints (shared fixture `tests/confidence_policy_cases.json`); no extra read-back (the gate already reads every position's score); the gate only truncates an already-drafted proposal, so greedy outputs are identical. With `WW_CONFIDENCE_TRACE=1` the line ends `policy=SOLO/MULTI`.
- [Design and A/B plan](notes/confidence-gate-policy-2026-12-07.md)

### `WW_DRAFT_BATCH_SELECT`

- Same kernels and host checks, identical proposals; removes 11 of 12 synchronous read-backs per six-request step. Measured 2026-12-05: outputs identical, `draft_ms` −0.15 ms per 404k step, coding flat (302.0 against controls 300.5 / 302.0); not promoted. [Flags report](../benchmarks/reports/candidate-r68-flags-20261205.md) [Notes](notes/drafter-host-time-2026-12-05.md)
- Runtime-switchable through `/admin/flags` since 2026-12-13: read once per draft call, where the select starts. Next
  measurement: one arm on a held planning engine ([plan](../benchmarks/harness/plans/drafter-select.md)).

### `WW_PIN_DRAFTS`

- Where `owner` pins each expert:
  - layer 39's device;
  - split by `on_primary` across both with `WW_EXPERT_PARALLEL_DRAFT=1`;
  - both in full under `WW_HOMES=2`.
- `WW_MOE_STATS=1` reports resident `draft_slots`. Residency only; costs expert-cache room. Measured 2026-12-05 (`owner` with batch select): drafter uploads 1.2 → 0 per pass, but target verify uploads 22.4 → 34.1 per pass, host forward +4.7 ms and coding −3 %; rejected. [Flags report](../benchmarks/reports/candidate-r68-flags-20261205.md)
- [Notes](notes/drafter-host-time-2026-12-05.md)

### `WW_CONFIDENCE_TRACE`

- Since 2026-12-07 (`experiment/confidence-trace-replay`) the line is `draft-confidence kept=<K> accepted=<A> scores=[s1, ..., sW] session=<S> step=<N> round=<R> source=learned|lookup|target width=<W> sessions=<V> solo=<0|1> pos=<P> prompt=<L> committed=[t0, ..., tA]`. Fields:
  - `kept` = proposal length after the gate (lookup: its length; target: 0)
  - `accepted` = proposals that landed
  - `scores` = the confidence head's per-position sigmoid outputs for the whole drafted width (learned only, `[]` otherwise)
  - `session` = trace id of the request (1, 2, ... in admission order per process, boot warm-up sessions included)
  - `step` = index of the decode step (shared by every round verified in it)
  - `round` = the session's round index
  - `width` = the learned width in force for this session in this step (`min(K, remaining)`, the width the DSpark block drafted at for learned rounds)
  - `sessions` = sessions verifying in the step (1 = solo width and solo threshold)
  - `solo` = the step drafted at `WW_SPEC_K_SOLO`
  - `pos` = committed position before the round
  - `prompt` = prompt length
  - `committed` = the accepted proposals plus the target's token (A + 1 ids)
- The first three fields keep the earlier layout (learned rounds only, no attribution). With `WW_CONFIDENCE_POLICY[_SOLO]` set, ` policy=SOLO/MULTI` follows `committed` (the policy the round was gated with; the replay checks `kept` against it).
- With `WW_CONFIDENCE_THRESHOLD=0` every learned round shows its full curve and true accepted length; `benchmarks/harness/analysis/confidence_replay.py` replays gate policies on it and `benchmarks/harness/confidence_trace_boot.sh` is the trace boot. [Study](notes/speculation-acceptance-study-2026-12-07.md)

### `WW_MOE_HEADROOM_MIB`

- Free-VRAM target: ≥ 1.4 GiB per GPU in **decode phases** only; 1536 meets it (1.50–1.55 GiB). Prompt phases run
  lower by design: transient prompt buffers are allocated into the headroom and recovered by the pressure pass, with
  no failed allocation. `WW_TRANSIENT_FLOOR_MIB` (default 0) adds a prompt-phase floor when other work shares the
  GPUs ([decision](notes/transient-headroom-2026-12-15.md#5-conclusion)).
- Under pressure the native MoE scratch, descriptor, expert-slot and attention allocation paths can drain readers, reclaim memory and retry allocation before dispatch. [Burst measurements](../benchmarks/results/decode/round43-allocator.json)

### `WW_HEAD_PARALLEL_PREFILL`

- Bit-exact with the gathered path. Needs `WW_TP_DENSE=1`, `WW_PREFILL_LT=1` and FlashInfer prefill. [Ledger](../benchmarks/experiment-ledger.md)

### `WW_PROMPT_ORDER`

- **Measured r80, not promoted:** six-client 404k prime mean first token 203.5 → 121.5 s, first client 34.7 s, wall +2.0 %, hashes identical; a short request behind a cold 196k prompt waits 12.6 s instead of 2.5 s ([r80](../benchmarks/reports/r80-prefill-round-20261208.md) §5.2).
- `rr`: every prefilling session runs one prompt chunk per scheduler step (today's round robin; six 404k prompts all finish at ~203 s). `arrival`: each step runs one chunk of the earliest-admitted session that still has prompt tokens; the others get an empty step, finished prompts decode in every step while later ones prefill.
- Simulated on the six-client 404k prime: wall unchanged, mean first token 201.8 → ~120 s, first stream ~34 s. `arrival:N`: after N consecutive chunks of one session the next arrival runs one chunk. Outputs per session are unchanged (no cross-session state feeds a session's numbers). The boot warm-up keeps round robin. Implies `WW_HEAD_PARALLEL_MIXED=1` unless that is set.
- **`arrival[:N]:short=T[:burst=K]`** (v2; bare `short` = 16384, `burst` default 2, components in any order). Refused with `WW_PROMPT_LANES=2`.
  - A prompt with at most `T` tokens left (re-read every step) runs first: fewest remaining first, then earlier arrival.
  - After `K` short chunks in a row that passed over an earlier arrival, one chunk follows the arrival rule.
  - So the oldest waiting prompt runs at least one chunk in every `K + 1` picks (`K + 2` with a `:N` guard).
  - v2 **measured r81, not promoted** ([r81](../benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md) §5), `arrival:short=16384`:
    - gains: prime +0.7 %, mean first token −41 %, starvation probe short [TTFT](glossary.md#ttft) 0.66–1.37 s vs rr 2.43–3.24, agents probe median short TTFT −55 to −65 %, cold 404k −22 %;
    - but the first C6 wave after an arrival burst −19 % (disk restores 6 vs 1);
    - and an agent turn with > 16,384 tokens left after its restore waits behind a cold prompt, 29–37 s vs rr ≤ 10 s.
  - **v3 = `short=32768`, measured r82, not promoted** ([r82 report](../benchmarks/reports/r82-prefill-kernels-20261208.md) §7). Pins off (`WW_PREFIX_PENDING_PIN=0`):
    - prime +1.2 %, mean first token −41 %;
    - starvation probe 0.69 / 0.83 s vs rr 2.42–3.31;
    - agents probe seed 730011 worst short turn 9.9 s (rr 9.9–10.2: the tail is fixed); essays first client 37 s;
    - but the first C6 wave after the prime 483.8 tok/s vs rr 507.3–511.4 (3 disk restores vs 1);
    - and the essays' last client 221.4 vs 205.5–212.7 s.
    - Pins on: wave 425.6 (6 disk restores).
- Simulated: r80 probe short TTFT 2.9 (rr) / 11.9 (arrival) → 1.1 s, prime identical to `arrival`; turns on `WW_PREFIX_PENDING_PIN` unless set ([v2 design](notes/prompt-order-v2-2026-12-08.md)).
- Set (any value): `/metrics` `prompt_order` (mode, chunks, mixed chunks, deferred, guard yields, `short_first`, `burst_yields`, server first-token count / sum / max ms, prefix-tier restores from RAM / disk and pin counters). [Design and A/B plan](notes/prompt-arrival-order-2026-12-08.md)

### `WW_HEAD_PARALLEL_MIXED`

- Arrival order makes most prompt chunks mixed, and the split is worth 17–23 % of a chunk (ledger round 21). [Design](notes/prompt-arrival-order-2026-12-08.md)

### `WW_PROMPT_LANES`

- **Stage-1 prototype; r80: outputs identical, go-on failed** (pair / serial 0.89–0.98 wall, gate 0.85; [r80](../benchmarks/reports/r80-prefill-round-20261208.md) §4).
- `2`: each scheduler step pairs its prompt chunks (all prefilling sessions under `WW_PROMPT_ORDER=rr`, the two earliest under `arrival`) and runs each pair through layers 0–19 as two lanes. Layer 20 onwards and the logits run per chunk afterwards.
  - Lane B is issued half a layer behind lane A on one engine thread.
  - Each lane runs on its own blocking CUDA stream per GPU (`native/lanes.cu`, registered for every all-stream fence).
  - Each lane has its own dense contexts (same cuBLAS workspace size), TP link set, MoE kernel scratch / router read-back / peer link / cold stream, attention workspace and peer picks (`runtime_lanes.rs`, `moe::LaneMoe`).
- Expert slots and the transient pool stay shared: slot fills and lazily uploaded vectors fence the other lane's stream (`ds_prompt_lanes_publish`), slot frees inside a lane retire behind every registered stream, in-place slot refills are off inside a lane.
- Not pairable (runs alone, `prompt_lanes_fallback_one`): chunks of ≤ 128 rows, DSpark observe rows, session homes, the TP2 rank path, the warm-up. Per-session outputs are bit-identical (same kernels, shapes and arguments per lane; r80 GPU [identity test](glossary.md#identity-test) and per-lane activation traces).
- Lane B is created at boot (log line with its bytes per GPU); without stream tracking (`WW_FREE_ALL_DEVICES=1`) or on a creation error the engine serves one lane. Refuses to boot with `WW_HOMES=2`, `WW_HOMES_THREADS=1`, `WW_PIPELINE_PREFILL=1`, `WW_MOE_CUDA_GRAPH=1`, `WW_POOL_TRIM=1`, `WW_CPU_EXPERTS=1`, `WW_GPU_PROMPT_DESC=1`, `WW_DEFER_FINISH=1`, `WW_PREFETCH=1`.
- Lane B's buffers are released with the other prompt buffers (`WW_PROMPT_BUFFER_RELEASE`, class `lane_b`). Set (any value): `/metrics` `prompt_lanes` (`prompt_lanes_steps_two`, `prompt_lanes_fallback_one`, admission refusals, pair failures, pair ms, lane B bytes now / peak per GPU, publish fences, fenced slot frees, lane-tag violations).
- Tests: CPU `model::prompt_lanes::tests::*`; mock case `prompt-lanes` (with and without stream tracking, negative controls); GPU (ignored) `cuda_prompt_lanes_streams_ordering` (no weights), `cuda_prompt_lanes_matches_serial`. [Design, resources, GPU plan](notes/prompt-lanes-2026-12-08.md)

### `WW_SLOT_ASYNC_ALLOC`

- Steady C6 542 → 564. An evicted slot is freed on the owner's default stream; only `WW_ASYNC_TRANSIENTS=1` routes it through the reader-joined pool retirement. `WW_FREE_ALL_DEVICES=1` does not fence expert slots (the batched slot fence was removed: −27 to −57 % post-400k decode, did not stop the Xid; [report](../benchmarks/reports/slot-pool-internal-deps-20261204.md))

### `WW_API_KEY`

- Machine-setup names read by Compose only (`WW_GPUS`, `WW_MODEL_DIR`, `WW_CUDA_DIR`, `WW_PORT`, ...): [portability](notes/portability-2026-12-09.md)

### `WW_PROMPT_INDEX_V2` (`WW_PROMPT_INDEX_V2_MIB`, 48)

- **Deployed 2026-12-08 (r82, image `tp2-r82-20261208`), mode 8.** GPU identity (GPUs 1/2): `cuda_prompt_index_v2_matches` with `WW_PREFILL_SAMPLED_TOPK` 0 and 1, modes 8 and 9: 156,270,592 picks and 270,385,828 scores identical to mode 3; the pack test `cuda_peer_index_matches_local_tiles…` passes with `=1` and `=2`.
- Cold [bracket](glossary.md#bracket) (controls 205.6 / 205.0 / 204.7 s): mode 9 alone 187.5 s (−17.5 to −18.1), mode 8 alone 185.9 s; per-chunk `attention` host ms 131 → 118, 244 → 140, 351 → 175 at 0–64k / 192–256k / 320–384k; single prompt 505k 45.3–48.1 → 40.9–43.0 s; all hashes (prime, C6, C1, 25k, 100k needle) = references, decode flat.
- [r82 report](../benchmarks/reports/r82-prefill-kernels-20261208.md). Boot-only.
- `1`: dense prompt index tiles that would run score mode 3 (`WW_PREFILL_INDEX_FP8=1`) run internal mode 8 (`native/attention_prompt_index.cuh`).
  - Which tiles: owner layers 2/8/14 and the dense rows of 24–36; never layer 20 or candidate-filtered tiles.
  - Mode 8 runs `prepare_index_fp8`, then an FP8 multi-row scorer: one 16-key A tile per warp in registers across ≤ 8 rows, mode 6's quad-relay epilogue. Non-round-trip rows go through a copy of mode 3's BF16 branch.
  - Then the radix top-512 of `WW_INDEX_SELECT_RADIX` runs, with the causal ids computed in place.
  - Result: 7 launches per tile instead of 11, none one-CTA-per-row, no ids or full-width rank buffers.
  - So a tile of the same 48 MiB holds 3.7× (218k) to 4.6× (381k) more rows.
- `2`: mode 9 (the relay without the B column permutation), the fallback if mode 8's column assumption fails for E4M3 m16n8k32. Same scores (bit for bit, masked −inf) and same picks by construction; prefix namespace unchanged.
- Today's prompt indexer at 218k (r79, nsys): scorer 85 / 88 ms and selection + ids 59 / 58 ms per chunk on owner / peer (already split by `WW_TP2_INDEX`), 194 TFLOP/s (~26 % of FP8 practical peak). Expected −8 to −14 s on the cold six-client prime. [Design, breakdown, exactness, A/B plan](notes/prompt-indexer-v2-2026-12-08.md)

### `WW_HOST_PAGE_POLICY`

- `cold` marks them first to reclaim (`MADV_COLD`), so decode runs evict those copies instead of the Engram tables; the first prompt after decode drops from ~12 to ~5 s at 16k and the cold prompt sequence after decode by 26%. `keep` leaves them to the kernel; `drop` (`MADV_PAGEOUT` + `FADV_DONTNEED`) was no better than `cold`. [Results](../benchmarks/experiment-ledger.md)

### `WW_TP2_ASYNC_PEER`

- The round 43 control on the round 42 image also recorded a 101k read fault with this flag off. The kernel message did not identify the allocation. [Results](../benchmarks/experiment-ledger.md)

### `WW_GPU_ROUTER`

- Agrees with the CPU router except for rare near-ties (CUDA libm rounding; all C4/C6 outputs matched), so not bit-exact with it off; 60k cold prompts −5% over 3 pairs, 16k / 196k and agent-turn tails flat (round 18c). `WW_ROUTER_VERIFY=1` logs the differences. [Results](../benchmarks/experiment-ledger.md)

### `WW_GPU_DISPATCH`

- Decode layers route (top-k), group and build their expert descriptors on the GPU (`route_topk_kernel`, `build_decode_descriptors`); the host reads back only the compact (expert, weight) pairs for LFU touches and misses, then launches the fused expert kernels over device descriptors padded to the batch × K upper bound. C4 +13%, C6 +4% (round 14).
- Outputs are deterministic run to run but not bit-identical to the host path: the GPU scores use CUDA libm, which flips rare near-tie expert picks (draft acceptance unchanged at 0.80). `WW_GPU_DISPATCH_VERIFY=1` compares device-built descriptors with the host build; `WW_GPU_DISPATCH_SYNC=1` synchronizes after each stage and names the faulting one (diagnostic, slow).
- [Results](../benchmarks/experiment-ledger.md)

### `WW_FULL_TAIL_ROWS`

- Short tails after decode no longer re-stage thousands of shards: 1k / 2k / 4k tails after a C6 wave 1.7–2.2 / 1.8–2.2 / 2.6–2.8 s → 0.74–0.77 / 0.63–0.82 / 1.1–1.6 s (round 15). Three chunks measured best after decode: 8k / 12.7k / 16k prompts 3.2–3.3 / 4.0–4.2 / 6.2 s (TP2) → 2.3–2.7 / 3.3–3.6 / 3.8–4.1 s; longer prompts keep TP2 for every chunk (break-even ≈ 32k). 0 disables.
- [Results](../benchmarks/experiment-ledger.md)

### `WW_PROMPT_THREADS`

- Tails after a six-client wave: 1k 0.72–0.79 → 0.56–0.61 s, 2k 0.85–0.90 → 0.74–0.79, 4k 1.58–1.65 → 1.44–1.46, 12.7k 4.18 → 3.53, 16k 4.36 → 3.84 (round 17). 0 runs them sequentially

### `WW_COLD_PLAN`

- Measured 2026-12-05: `cold-local` leaves 19.5 % of 404k coding decode routings cold. A plan built from 404k coding statistics gave coding +5 % but 25k C6 −4 to −5 %, so it was not promoted ([E0–E2](../benchmarks/reports/e0-e2-20261205.md)). [Design](notes/static-expert-placement.md)

### `WW_HOT_PIN`

- The drafter's 384 experts are pinned only with `WW_PIN_DRAFTS`; otherwise the LFU holds them and they miss under 404k memory pressure ([drafter host time](notes/drafter-host-time-2026-12-05.md)). The LFU keeps only the remaining room for cold experts that decode routes to (uploaded from pinned memory)

### `WW_CPU_EXPERTS`

- Decode routes whose expert has no VRAM slot but a cold-plan copy run on a CPU pool instead of a synchronous upload: the recipe's expert runtime (`WW_CPU_EXPERTS_LIB`, default `/cpuexp/libcpuexp_rt.so`; mount `recipe/cpuexp/build` there; built for this CPU) computes them with AVX-512 from the pinned copies.
- A publish kernel writes the fp16 input to its mapped mailbox, the owner stream waits with `cuStreamWaitValue32`, a combine kernel writes the per-token sums.
- `WW_CPU_EXPERTS_CPUS` (unset: derived from the allowed CPUs and SMT topology, one logical CPU per physical core (the lowest allowed SMT sibling) with every sixth core left free, logged at boot; on the 9965WX, whose CCDs have six cores, this is the measured `0-4,6-10,12-16,18-22`, elsewhere the sixth-core rule is only a heuristic), `_PREC` (2 = hi/lo int8, ~0.04 % per route), `_MAX_T` (128).
- New output class. −3 % at ~100k ×6 on the synchronous path. [Results](../benchmarks/experiment-ledger.md)

### `WW_DECODE_DEVICE_PAIRS`

- Removes ~36 synchronous host copies per decode step. +3 % at 25k, values within 1e-5 of the host pooling.

### `WW_ASYNC_TRANSIENTS`

- The Rust cache groups returned buffers behind shared events. A failed allocation can wait for a suitable retired buffer or release idle storage and retry. [Allocator experiments](../benchmarks/experiment-ledger.md)

### `WW_SCRATCH_PREFLIGHT`

- When free space is short, the worker drains both execution devices, releases idle scratch on the allocating device, and measures again. It evicts eligible expert slots in batches for the remaining deficit. If the target remains out of reach, the request fails before malloc. A malloc OOM after a successful check allows one synchronized physical retry.
- GPU memory usage can change between measurement and allocation.

### `WW_SCRATCH_RECOVERY_MARGIN_MIB`

- If that retry also fails, the physical recovery pass drains both devices and evicts available expert slots toward the same target. With eager reservation, the OOM goes directly to physical recovery. A victim-removal error stops the retry. The target can exceed reclaimable memory, so the final allocation may still fail or leave less than the margin free.

### `WW_SCRATCH_RECOVERY_TRACE`

- Records the logical and actual buffer sizes, idle scratch, resident and evictable expert counts and bytes, allocator status (0 = success, 2 = malloc OOM), and physical free bytes (`unknown` if sampling fails). Checkout hits bypass allocation. Resident slot and byte counts include in-flight promotions. A promotion becomes eligible for eviction after publication.
- The optional physical preflight also emits one `scratch-preflight` row per check, with the target, first and last physical free readings, synchronized drain count, reclaimed idle bytes, evicted slot count, duration in microseconds, and result. Set the same trace value in both comparison arms.

### `WW_RESIDENT_NOWAIT`

- Silently off with `WW_MOE_STATS=1`, `WW_EXPERT_STATS` or `WW_GPU_DISPATCH_VERIFY=1`; the boot log line `decode MoE path: …` and `/metrics` `decode_moe` (path, layers per branch, fix-up layers) show which path ran. Allowed with arena v2 ([audit](notes/nowait-arena-audit-2026-12-05.md)).
- **Rejected 2026-12-06 (F2, measured on the no-wait path):** six-stream 404k coding −7.3 to −7.6 %, host forward +5 ms, coding expert fills ×1.6 (resident hits are never LFU-touched), 25k C6 −2.6 %, outputs identical ([report](../benchmarks/reports/f2-nowait-arena-20261205.md)). E1's earlier measurement ran with `WW_MOE_STATS=1` and is void.
- F2b: the no-wait layer now reads the routes every layer after the launch and LFU-touches every routed expert like the waiting path (`decode_moe.resident_nowait_route_reads`, `resident_nowait_plan_mismatches`; [note](notes/nowait-lfu-touch-2026-12-06.md)).
- **Rejected 2026-12-06 (F2b):** fills fixed (×0.98–1.04), but C1 404k −7.1 % (step +2.0 ms) and six-stream coding −4.2 % ([report](../benchmarks/reports/f8-f2b-20261206.md)).

### `WW_FETCH_SPLIT`

- R4-7 fetch hiding on the waiting resident decode path. A layer whose acquires fetch experts runs two expert passes per device: first the experts already resident (built from a slot-table view with the fetched experts zeroed), then, after the legacy stream waits on a per-device non-blocking fetch stream that carries the cold-expert copies, only the fetched experts.
- The copies overlap the first pass. Layers with no fetch keep the single pass. Lossless by construction (each route is computed once with the same rows per expert; outputs land in rank slots or peer compact rows collected by index). Off with `WW_PREFETCH` and on layers with CPU-expert routes. Allowed with arena v2 (no arena buffers; poison boot clean).
- `/metrics` `decode_moe.fetch_split_*` counts split layers, late experts and launches, joins (always equal to late launches), and with `WW_STEP_TIMING=1` host ms to the first and late launches.
- Deployed 2026-12-06 (r69, image `tp2-r69-20261206`, with `WW_EARLY_STAGING=1`): alone, C6 404k `forward_ms` 66.4 → 61.3 (+6.2 % tok/s), C1 +0.9 %, 25k C6 +1.0 %, outputs identical; nsys: copy-engine-only idle on GPU 2 6.0 → 0.9 ms per C6 step, expert fetches on the critical path 6.4 → 1.5 ms. [Report](../benchmarks/reports/r69-early-staging-fetch-split-20261206.md)
- [design](notes/fetch-hiding-2026-12-06.md)

### `WW_EXPERT_GRID_FIT`

- **Deployed 2026-12-07 (r75).** Identity 20 passes bit-identical (`WW_FAST_BUILD` 1 and unset); launched = needed (control 5.8× padding); C6 `forward_ms` −1.1 to −1.3, C1 flat; nsys expert `project` 18.38 → 16.84 ms on the C6 path ([r75 report](../benchmarks/reports/r75-kernel-levers-20261207.md)). Kernel-roofline item "expert grid padding".
- The waiting resident decode path's expert passes launch `project` (gate+up and down) with grid.y = the pass's exact job count. Before, it was the descriptor bound (`batch × K` rows, or the late pass's `late_rows`).
  - The host already read the routes back for the acquires. So it counts ⌈routes / 16⌉ per distinct expert over the device's routes.
  - That list (`pass_jobs`: parity share, CPU-served routes removed, fetch-split first/late halves) is the same one the device builder emits.
- Covers the single pass, both fetch-split passes and the peer's passes; the no-wait (`WW_RESIDENT_NOWAIT` / `WW_SYNC_FREE`) and two-home passes keep the bound (no host routes before the launch). The row kernels keep the row bound.
- **Bit-exact**: `project` reads `jobs[blockIdx.y]`, nothing depends on gridDim, and the dropped blocks are exactly the count-0 padding that returns at once. Today the bound is 4.3–4.8× the real jobs. `/metrics` `decode_moe.expert_grid_*` (with `WW_STEP_TIMING=1`): passes, `project` CTAs launched and needed.
- CPU tests `expert_grid_fit_*`, mock case `expert-grid-fit`, ignored GPU test `cuda_expert_grid_fit_matches`. [Design](notes/expert-grid-fit-2026-12-07.md)

### `WW_EXPERT_EPILOGUE_FUSE`

- **Measured 2026-12-07 (r77), rejected:** identity tests pass on both GPUs, but the warm bracket is worse than both controls: C6 `forward_ms` +1.4 ms (39.28 against 37.87 / 37.88), C1 +0.33 ms, 25k −3 %. [Report](../benchmarks/reports/r77-warm-kernels-20261207.md). Experimental, bit-exact.
- The target's expert passes launch two fused projections instead of `project` + `prepare_down` + `project` + `rotate_output`.
  - Which passes (`launch_fused`): resident waiting/no-wait passes, fetch-split first and late passes, host-dispatched groups.
  - Every `project` CTA stores its split-K partials as before, fences and counts itself in a per-(job, 128-feature block) arrival counter.
  - The last of the group's 2 column CTAs × splits (× gate/up) runs the standalone row kernel's body (`prepare_down_row`, `rotate_output_row`: same ops, order and rounding points) for the job's rows, then resets the counter.
- Pass 5 → 3 launches. The fused down input sits after the gate/up input in the same scratch (no new scratch); counters are a persistent 232 KiB block per (device, stream), allocated outside captures (a capture, or a grid above 1,024 jobs, keeps the standalone kernels).
- The waiting decode layer's peer collect copies only, and `finish_gather` sums each rank slot from `weighted` or from the copied compact row in rank order (`scatter_peer` + `finish` → one kernel; not with CPU experts or the fused hop collect, so not on production's `WW_HOP_FUSION=…,collect` layers). ~160 fewer launches per decode step in production (40 layers × 4; ~200 with the copy collect).
- Captured MoE graphs (`WW_MOE_CUDA_GRAPH`) keep the standalone epilogues. Allowed with arena v2 (no arena buffers). Identity tests `cuda_expert_epilogue_fuse_matches`, `cuda_draft_expert_group_dev_matches` (ignored, GPU); CPU `expert_pass_plan_sequences`, `expert_epilogue_launch_accounting`, `gather_map_reproduces_the_scatter`; mock case `expert-epilogue`.
- Not yet measured on the GPUs. [Design](notes/expert-epilogue-2026-12-07.md)

### `WW_DRAFT_EXPERT_GROUP`

- **Measured 2026-12-07 (r77), rejected:** identity tests pass (synthetic and the checkpoint drafter), but C6 `draft_ms` 5.72 → 5.90 and C1 +0.09 ms in the warm bracket. [Report](../benchmarks/reports/r77-warm-kernels-20261207.md). Experimental, bit-exact.
- The drafter's MTP-layer expert groups (`ds_moe_run_dev`, MCG codebook): the inline descriptor write is folded into the paired input rotation (`rotate_input_staged`: block 0 stores the descriptors, every block rotates from the parameter copy) and the split-K epilogues are fused as with `WW_EXPERT_EPILOGUE_FUSE`. Per MTP stage 6 → 3 launches (+ `finish`), 9 per drafter forward.
- The drafter already ran one grouped launch per stage (7–13 jobs at C1); the 1-job `project` grids the r73 roofline listed as drafter work are the target's fetch-split late passes. Stages are sequential, so no cross-stage grouping. Identity tests `cuda_draft_expert_group_dev_matches` (model-free) and `cuda_draft_expert_group_matches` (pack: drafter logits and proposals).
- [Design](notes/expert-epilogue-2026-12-07.md)

### `WW_CP_INDEX`

- The unfiltered decode index scans of layers 2/8/14/20 are split by `WW_CP_INDEX_BLOCK`-token blocks (default 8,192) across both GPUs.
- One exchange per layer serves all sessions. The two local top-512 lists are merged exactly (score mode 2 only).
- Active from `WW_CP_INDEX_MIN_ROWS` visible rows (default 65,536); `WW_CP_INDEX_BACKOFF` (default 64) selections of owner-only scans after a failed shard allocation. Peer shards are session-owned (~0.3 GB per GPU at six × 404k) and are rebuilt on the first step after a restore. `/metrics` `cp_index`; boot line `context-parallel decode index active`. Allowed with arena v2.
- **Not promoted 2026-12-06:** exact, but C6 and C1 404k flat, fills ×1.02, −0.3 GiB on the GPU 1 coding floor ([report](../benchmarks/reports/f8-f2b-20261206.md), [design](context-parallel-attention-2026-12-05.md)).

### `WW_INDEX_SELECT_BATCH` (`WW_INDEX_SELECT_BATCH_MIB`, 64)

- **Deployed 2026-12-07 (r75, with `WW_INDEX_SELECT_RADIX=1`).** Batch alone: C6 `forward_ms` −1.4, C1 flat.
- `1`: batched decode index top-k (roofline item #2, stage 1).
- Grouped decode (`forward_group`, `WW_GROUP_ATTN` + `WW_FAST_ATTN` + `WW_GPU_INDEX`) queues every session's scan tiles at an index layer: the tiles, queries, widths, positions and outputs `device_select` uses.
  - It runs them after the span loop, before the grouped attention launch.
  - First one batched `index_ids`, then the unchanged per-tile scorer (modes 2 and 5).
  - Then one sampled-selection sequence over the rows of all sessions, with a per-job kernel-parameter table (≤ 64 jobs, ragged rows and widths): sample, merge, collect, finish, the hierarchical tile rescue, chronological ids.
- Layer 20's candidate blocks stay per job. Same picks and blocks bit for bit (unique 64-bit rank keys, chronological output). Groups are cut at `WW_INDEX_SELECT_BATCH_MIB` of workspace (ids + scores dominate: ~4 sessions × 202k × 8 rows per 64 MiB group).
- FP8 score modes and spans that consume picks inline (prompt chunks, scalar or head-parallel attention, `pos` < 64) keep `device_select`. Audited for arena v2. `/metrics` `index_select_batch`.
- `WW_INDEX_SELECT_BATCH_MIB=256` (one group per layer) was measured in r76 and **not adopted**:
  - the >64 MiB groups take the pooled path (`arena_v2_oversize` 1,190, C6 `forward_ms` 41.39 against 40.97 / 41.12);
  - with the arena raised to match (`WW_DECODE_ARENA_MIB=256 WW_DECODE_ARENA_MAX_SLICE_MIB=256`, oversize 0) it is flat (41.05; select family on the C6 path 0.54 → 0.50 ms) and costs +128 MiB of arena per GPU.
- [Report](../benchmarks/reports/r76-gate-policy-contexts-20261207.md) ([design + A/B plan](notes/index-select-batch-2026-12-07.md))

### `WW_INDEX_SELECT_RADIX`

- **Deployed 2026-12-07 (r75).** Identity (batch + radix, sampled top-k 0 and 1) bit-identical; poison clean; with the batch: C1 step −0.26 ms, C6 `forward_ms` −2.1 to −2.3; nsys select family 2.86 → 0.69 ms (C6), 0.57 → 0.32 (C1), select launches 744 → 57 per C6 step, scorer +0.10 ms ([r75 report](../benchmarks/reports/r75-kernel-levers-20261207.md)).
- With `WW_INDEX_SELECT_BATCH=1` (stage 2): the selection of each group is a radix select over the same rank keys: a 12-bit first-digit histogram, one collect pass (sure winners + the boundary bin, ≤ 32,768 kept per row), one CTA per row that refines the boundary in 11-bit digits and writes the chronological ids.
- Layer 20's top-2048 candidate blocks take the same three kernels on `rank_blocks` keys computed on the fly. 3 (6 at layer 20) selection launches per group instead of 8–11 + per-row CUB top-k. Exact by the same argument; boundary bins past the list capacity rescan the row. Audited for arena v2 ([design](notes/index-select-batch-2026-12-07.md))

### `WW_LAZY_CAPACITY`

- Flat on 400k essays in round 35b; +7 % on six-stream 404k coding and +5 % on 25k C6 in round 68 (2026-12-05), outputs identical, all memory gates passed. [Gates](../benchmarks/reports/lazy-capacity-gates-20261205.md)

### `WW_DECODE_FULL_DENSE`, `WW_DECODE_PEER_MOVE`, `WW_SLOT_FREE_ALL`

- `WW_DECODE_FULL_DENSE=1` was re-measured on r68d for R4-1 (2026-12-06). It is bit-exact and gains C1 +2.9 % and 25k +4.6 %, but its 4.34 GiB of owner copies cost fills (C1 ×1.98, coding ×1.59) and C6 404k loses: [R4-1](../benchmarks/reports/r4-1-tp-dense-20261206.md). `WW_TP_DENSE=0` limits `--chunk-size` to 512.

### `WW_DECODE_ARENA`

- Rejected 2026-12-05, kept default-off ([A/B](../benchmarks/reports/arena-ab-20261205.md): 25k C6 −8 to −14 %, expert fills up to 3.2× per token). Reuse waits for the pool's all-stream reader epoch, exactly as strong as the pool's with `WW_FREE_ALL_DEVICES=1`.
- Without that flag (side streams unregistered) or with `WW_ASYNC_TRANSIENTS=1`, the arena is refused at boot (logged) and the engine runs without it. MoE peer-collect destinations, other-device buffers and cached vectors stay pooled.
- `/metrics` gains `decode_arena` (enabled, bytes, high water, hits, grows, fallbacks, evicted/aged/released buffers, decode expert fills) whenever the variable is set. [Design](notes/decode-arena-2026-12-05.md)

### `WW_DECODE_ARENA=2`

- Scope: decode-step transients that only the owner device's legacy stream touches.
- They are bump-allocated as 256-byte-aligned slices from a few per-device chunks and reused as soon as they are dropped.
- There is **no fence**: stream order alone orders the old uses before the new ones.
- Deployed 2026-12-05 (E3, image `tp2-r68c-20261205`, with `WW_DECODE_ARENA_MIB=128`): six-stream 404k coding +11.2 to +11.8 %, host forward −8.6 ms per step, 25k C6 +6 %, 400k essays +12 to +13 %, needles 5/5, expert fills ×0.99–1.01, outputs identical, poison-mode lifetime run clean. [Report](../benchmarks/reports/e3-e4-20261205.md).
- Each decode step starts by resetting chunks with no live slice to empty. Drafter rings and frequencies, device-pair compressor pending rows and their rollback copies (they outlive the step), plus every v1 bypass (peer-collect destinations, two-home exchange buffers, other-device buffers, cached vectors) take the pooled path.
- Steps with sessions on two homes, and allocations from a thread other than the one that opened the step, run pooled (counted).
- Enabled only when every allow-listed decode flag has its audited value; otherwise refused at boot (logged). The audited values ([audit](notes/nowait-arena-audit-2026-12-05.md)):
  - unset or `0`: `WW_ASYNC_TRANSIENTS`, `WW_DECODE_TP`, `WW_DECODE_PEER_MOVE`, `WW_DECODE_PIPELINE`, `WW_MOE_CUDA_GRAPH`, `WW_CPU_EXPERTS`, `WW_DEFER_FINISH`, `WW_PREFETCH`, `WW_LOOKAHEAD_PROBE`, `WW_EXPERT_PARALLEL_DRAFT`, `WW_HOMES_THREADS`, `WW_SYNC_FREE`;
  - unset or `1`: `WW_EXPERT_STAGED`;
  - unset, `0` or `1`: `WW_RESIDENT_NOWAIT`.
- `WW_DECODE_ARENA_POISON=1` (diagnostic): NaN-fill returned slices on the main stream, canary the 256-byte pads, check at every step start and abort on an overrun. `/metrics` gains `decode_arena_v2` (bytes, per-step high water, hits, grows, fallbacks, oversize requests, foreign-thread allocations, disabled steps, survivors, consolidations, per-class counts and bytes).
- `WW_ALLOC_TRACE` tags chunk growth `[arena2-grow]` and over-cap misses `[arena2-fallback]`. [Design](notes/decode-arena-v2-2026-12-05.md)

### `WW_DECODE_ARENA_MIB`

- The 128 MiB deployed cap holds the 404k coding step with no fallback (25k: ~0.03 % fallbacks). 256 MiB was as fast but raised coding expert fills ×1.08.
- v2: chunks of at least 64 MiB (and at least the bytes already owned), clamped to the cap. A request that fits nowhere and cannot grow takes the pooled path (`arena_v2_fallbacks`).
- v1: at the cap the oldest idle buffers that cannot serve the request are freed to admit a new size class. If that is not enough the request falls back to the pooled path (`arena_fallbacks`), so the step never fails because of the cap.
- The high-water mark is logged in 32 MiB steps.

### `WW_PEER_OUTPUT_RING`

- Lever F1.
- **Not promoted 2026-12-06** ([report](../benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md)): the ordering test passes and outputs are identical, but coding gained only +1 % (step −0.8 to −1.2 ms). Coding fills ×1.13 and the 25k VRAM floor fell; with `=2` the ring holds 72–90 MiB. Keep 0.
- `<slots>` (1–8; 2 = layer parity) persistent grow-only per-device destinations for the decode peer collect (`forward_resident`, the sync-free and NOWAIT fix-up collects, and the general `forward` decode collect) instead of a `pooled_buffer` per layer parked in `retired_collect`. Prompt layers keep the pooled path.
- The collect copy and its scatter readers run on the primary's legacy stream, so reuse is ordered by stream order; the ring clears stale transfer-stream marks (`ds_moe_peer_unmark_compact`) and joins explicitly (counted `slot_waits`) only if a writer ever runs on another stream than the slot's last reader.
- Slots are allocated through the plain pooled path (used VRAM) and handed back to the pool by the allocation-pressure path. Refused (logged) with `WW_MOE_CUDA_GRAPH`, `WW_HOMES_THREADS`, `WW_DECODE_PIPELINE` or `WW_DEFER_FINISH` set.
- `/metrics` gains `peer_output_ring` (ring bytes per device, hits, grows, fallbacks, slot waits, releases, stale transfer marks cleared) whenever the variable is set. [Design](notes/peer-output-buffers-2026-12-05.md)

### `WW_MEMINFO_CACHE`

- **Mode 2 deployed 2026-12-07 (r73, image `tp2-r73-20261207`, with `WW_RES_ACQUIRE_LITE=1`; strict + pre-query defaults).**
- Verify boot (`WW_MEMINFO_CACHE_VERIFY=1`, prime + C6 + C1 + 25k):
  - in-step `max_overestimate_bytes` 0 / 62.0 MiB (device 1, set once during the boot warm-up, no later peak; gate 64 MiB);
  - r74 identified the 62 MiB as the default cuBLAS 13.1 workspace (64 MiB per handle) that `cublasCreate` allocates when the `WW_HC_SIDE_STREAM` side dense context is created lazily in the first decode step (`CUBLAS_WORKSPACE_CONFIG=:4096:2` → 6 MiB; fix planned: create the side contexts at init / tracked `cublasSetWorkspace`);
  - would-be-served share 0.93–0.97 in every phase, 0 `alloc_failure`, 0 resync races, outputs identical;
  - the r71-era ~450 MiB wave-tail overestimate did not recur.
- Bracket (with LITE): C1 404k step 23.02 / 23.09 → 22.93 ms, C6 404k `forward_ms` 53.86 / 53.83 → 52.65, fills ×1.00; nsys C6: `cudaMemGetInfo` in `res_acquire` 16.9 → 0.27 per step, on the critical path 0.58 → 0.03 ms, `res_acquire` on the path 1.24 → 0.08 ms, host on the path −1.57 ms, traced step 66.21 → 64.48 ms.
- [r73 report](../benchmarks/reports/r73-host-upload-argmax-20261207.md).
- Mode 1 history: Lever F3, **rejected as built 2026-12-06** (same report): the verify mode measured a 442 MiB in-step overestimate on device 0 (at coding-wave tails; gate 64 MiB).
- The later CPU reading of the V1 log attributes it to a finished session's attention free credited before the driver showed it, but the +442 / −462 MiB pair equally fits an untracked ~450 MiB transient; not resolved without a GPU capture. Do not enable; `WW_MEMINFO_CACHE_VERIFY=1` is safe for diagnosis.
- `1`: inside a decode step the expert cache's `capacity()` estimates free VRAM as the last driver value minus the tracked change since (net plain `cudaMalloc`/`cudaFree` bytes from the `release_trace.cuh` wrappers, plus the slot mempool's reserved bytes) instead of calling `cudaMemGetInfo`.
- A real query resyncs on each device's first check of every decode step, every `WW_MEMINFO_CACHE_EVERY` (8) estimates, after more than `WW_MEMINFO_CACHE_DRIFT_MIB` (64) of tracked change, when the estimate falls below half the expert headroom, outside the decode scope and after any reclaim, preflight drain or pressure pass.
- Each in-step resync records estimate − driver (`max_overestimate_bytes`, logged per 16 MiB step). `WW_MEMINFO_CACHE_VERIFY=1` queries every time but keeps the anchor for up to `EVERY` checks and compares each would-be estimate (the drift a served estimate would have had). The native allocation count is armed only once the setting is accepted.
- Refused with `WW_ASYNC_TRANSIENTS=1` or `WW_POOL_SLACK_FREE=1`. `/metrics` gains `meminfo_cache`. [Design](notes/peer-output-buffers-2026-12-05.md).
- **`2`** (C6 host path, 2026-12-06, not GPU-validated): anchored estimator that never credits a free: `anchor − charged plain allocations − pool growth` since the last driver query, so it can exceed the driver only by allocations the engine does not see (measured by `VERIFY`).
- `WW_MEMINFO_CACHE_STRICT` (default 1) serves it only while nothing tracked (plain alloc/free counts, pool reserve) moved since the anchor, so every capacity decision equals the driver query's; `0` serves the conservative formula after allocations too. Any failed device allocation (plain or stream-ordered) since the anchor forces a real query and drops the anchor.
- `WW_MEMINFO_CACHE_PREQUERY` (default 1) takes each device's anchor in the route wait (`res_wait`) when it could not serve the coming check and the router event is still pending, so the query sits where the host blocks anyway. `/metrics` `meminfo_cache` adds `mode`, reasons `moved`/`alloc_failure`/`prequery`, `prequery_skipped_router_ready`, `prequery_not_needed`.
- Target: the 16.5 `cudaMemGetInfo` per C6 404k step in `res_acquire` (0.58 ms on the critical path, r71 trace). [Design and A/B plan](notes/c6-host-path-2026-12-06.md)
- **Untracked-creation hook (2026-12-07):** every dense context creation (`cublasCreate`) bumps a per-device counter after it returns.
  - An anchor taken before the bump is dropped at its next check (both modes; not servable for the pre-query).
  - `real_by_reason` gains a 12th entry `untracked`.
  - r76 verify boot (V0, side contexts created at boot): no in-step overestimate at all on either device (`max_overestimate_bytes` empty; production r75: 0 / 62.0 MiB), `untracked` 0 after boot and in every phase, no lazy creation line.
- [note](notes/eager-side-contexts-2026-12-07.md) [report](../benchmarks/reports/r76-gate-policy-contexts-20261207.md)

### `WW_FREE_BATCH`

- The idle-pool reclaim in `capacity()` (and the pool trim) retires its plain buffers behind one all-stream fence per batch (`ds_free_batch`) instead of one fence per buffer: the same buffers and the same `cudaFree` calls, ~30 fewer CUDA API calls per freed buffer (14 event records, 14 stream waits, event create/destroy).
- When the caller re-measures free memory next (`capacity()`, `reserve_storage`), the batch polls its fence (every ~4 µs, at most ~80 queries for a 21-buffer reclaim) for up to `WW_FREE_BATCH_SPIN_US` (default 15) µs per buffer, so the re-measure sees the frees as the per-buffer path usually did.
- If the streams stay busy past that window, fewer frees are visible and `capacity()` may evict more (residency only). Needs `WW_FREE_ALL_DEVICES=1` and no `WW_ASYNC_TRANSIENTS`; otherwise per-buffer.
- Deployed 2026-12-05 (candidate r68): six-stream 404k coding +4.1 to +5.0 % in 3/3 A/B/A brackets (313.6 / 314.1 / 315.0 tok/s), host forward −3 ms per step, 25k C6 +1 to +2 %, 400k essays +6 %; outputs identical, expert fills unchanged. [Flags report](../benchmarks/reports/candidate-r68-flags-20261205.md) [Design](notes/acquire-host-time-2026-12-05.md)

### `WW_SLOT_TABLE_BATCH`

- Flat on the GPU (2026-12-05: coding 300.3 vs 300.5 tok/s, 25k −0.4 %); not promoted. [Flags report](../benchmarks/reports/candidate-r68-flags-20261205.md)

### `WW_RES_ACQUIRE_LITE`

- C6 host path.
- **Deployed 2026-12-07 (r73, together with `WW_MEMINFO_CACHE=2`; measured only as that pair, numbers in the [`WW_MEMINFO_CACHE` record](#ww_meminfo_cache)).** Fills ×0.99–1.00 against the controls, outputs identical. [r73 report](../benchmarks/reports/r73-host-upload-argmax-20261207.md).
- Cheaper host bookkeeping in `res_acquire`, every residency decision unchanged (CPU equivalence test `touch_lite_matches_touch`):
  1. the decode rank-first eviction pass (`WW_EVICT_RANK_FIRST`) is skipped while no rank shard is resident (`rank_bytes == 0`), instead of scanning the whole eviction order per eviction (2–5 µs at 600–1500 evictable slots).
  2. an LFU hit of a full slot takes one mutable slot lookup, no sibling lookups while no rank shard is resident, and no order removal for pinned keys once the hot-set load has taken them out of the order (40–52 → 9–10 ns per hit in `acquire_host_bench`).
  3. a decode miss filled from its pinned cold copy skips `checkpoint_parts` (12 tensor-name lookups) and `release_host_pages` (9 `madvise(MADV_COLD)` calls on checkpoint pages that upload never read).
- GPU work and its order are identical; (3) only drops page-cache hints for pages this upload did not touch. [Design and A/B plan](notes/c6-host-path-2026-12-06.md)

### `WW_COLD_PROMPT`

- The pinned copies are DMA'd into a per-device VRAM staging ring (`WW_COLD_RING` slots, default 256 × 13.3 MB) on a copy stream.
- They run with the S8B kernels from VRAM on a side stream. `WW_COLD_CTAS` caps their CTAs (0 = none).
- Reading the weights straight over PCIe was latency-bound (~5 GB/s) and rejected

### `WW_FUSE_RESIDUAL`

- Not used across an Engram apply, the layer-20 device move or a decoder skip. Bit-identical. Deployed: 1 (round 22).

### `WW_EXPAND_PREPARE_V2`

- **Deployed 2026-12-07 (r75, image `tp2-r75-20261207`).** Identity 100 cases bit-identical; C1 404k step 22.27–22.31 → 21.57 ms, C6 `forward_ms` 51.09–51.24 → 50.49; nsys `expand_prepare` 15.8 → 6.3 µs (C6) / 14.2 → 5.4 µs (C1) per launch, family 1.19 → 0.47 ms on the C6 path ([r75 report](../benchmarks/reports/r75-kernel-levers-20261207.md)).
- Roofline item #4: `1` (exactly) selects `expand_prepare_v2` / `prepare_v2` for every fused expand/prepare and every mix-updating branch prepare (FP32 decode and BF16 prompt entries, deferred-finish slices; the readout `ds_hc_final` is unchanged).
- Same CTA per row, same per-element FP32 ops and reduction order; the row's `x`, four old streams and `norm` weights are loaded into registers before the first store and the pointers are `__restrict__` (every call site passes disjoint buffers), so the ~40 serialized load→store round trips per thread (20 expand + 20 output) become 2–3 load waves.
- SASS (decode `expand_prepare<true,f32,f32>`): loads before the first store 10 → 101 of 121, 2,213 → 2,184 instructions, 96 → 128 registers, 0 spills; `prepare<true,true,f32>`: output loop loads 20 → 0, 48 → 80 registers. The v1 kernels' SASS is byte-identical to `main`. Bit-exact by construction; ignored GPU identity test `cuda_expand_prepare_v2_matches_v1`.
- [Design + A/B plan](notes/expand-prepare-v2-2026-12-07.md)

### `WW_GROUP_ATTN`

- Bit-identical to the per-session launches (kernel test `cuda_grouped_sparse_fast_matches_per_session`). Deployed: 1 (round 23).

### `WW_QKV_PREP_FUSE`

- **Deployed 2026-12-07 (r75).** Identity 23.6 M outputs bit-identical (after fixing the test's non-injective 128-row ring slot map); C1 step −0.36 ms, C6 `forward_ms` −0.4 to −0.5; nsys q/kv prep 1.16 → 0.76 (C6), 0.74 → 0.41 (C1), target-layer launches 240 → 120 ([r75 report](../benchmarks/reports/r75-kernel-levers-20261207.md)). Roofline item #7.
- `1` (exactly), on the grouped decode route with grouped rotations (`forward_group`, `graph_head`/`graph_tail`, `forward_group_tp` owner): the window-key norm, query rotation and window packing (`normalize_rows` + 2 × `transform_heads`) run as one `qkv_prep` launch, and the window-row copies + output rotation (`window_rows` + `transform_heads`) as one `window_out_rot` launch.
- The q norm uses `normalize_rows_v2` (inputs kept in registers, unrolled serial sum; same `remote` TP-input store). The q norm itself cannot join the q rotation: `wq_b` sits between them. q/kv prep launches per layer 6 → 3 (240 → 120 per forward pass).
- Same per-element FP32 ops, order and rounding points (serial feature-order norm sum in thread 0, verbatim rotation/QDQ); old kernels untouched (SASS byte-identical). 0 spills, ≤ 40 registers. Ignored GPU identity test `cuda_qkv_prep_fuse_matches` ([design, exactness, A/B plan](notes/qkv-prep-fuse-2026-12-07.md))

### `WW_FAST_ATTN_V2`

- **Deployed 2026-12-07 (r75).**
- Identity 410 M output floats + scratch bit-identical (after fixing the test's 1-byte-misaligned cache case, which faulted v1 itself); C1 step −0.82 ms, C6 `forward_ms` −3.1, 25k forward −3.3; nsys attention core 5.57 → 2.24 ms (C6), 1.66 → 0.82 (C1), `fast_qk_g2` 6.7 µs at 10 rows (v1 23.3) ([r75 report](../benchmarks/reports/r75-kernel-levers-20261207.md)).
- Stage A of the attention-core plan: the grouped decode core (`WW_GROUP_ATTN`, and the TP head-split launch) runs `fast_keys_g2` / `fast_qk_g2` / `fast_pv_g2` (`native/attention_fast_v2.cuh`) with v1's `fast_softmax_g`.
- Data movement only: q converted to BF16 once per CTA into shared memory (was 8 scalar FP32 loads + 8 conversions per MMA), K and V/P tiles staged with 16-byte `cp.async` and read with `ldmatrix` (V `.trans`; was strided 2-byte loads), the key gather moves 8–16 B per lane with one warp per key and 32 keys per CTA (was one 256-thread CTA per key, 1–2 B per thread).
- Same scratch layout.
- Each output element keeps v1's operation sequence (same BF16 RN conversions, same `mma.sync` per (head lane, key/feature) in the same k order, same scale `fmaf`s and divisor): bit-identical by construction, to be proven by the ignored GPU test `cuda_fast_attn_v2_matches_v1` (whole scratch + outputs, 1/6/36/48/128 rows, 64 and 32 heads, exhaustive fp8/BF16 conversion rows).
- Shared memory: qk 32,768 B (3 CTAs/SM), pv 10,752 B (6 CTAs/SM); keys 64 registers (4 CTAs/SM); 0 spills. Only `1` enables it. [Design, exactness and A/B plan](notes/attention-core-v2-2026-12-07.md)

### `WW_FAST_ATTN_V3`

- **Deployed 2026-12-08 (r79, image `tp2-r79-20261208`) with the 16-row threshold** (v3 for grouped launches of ≥ 16 rows, v2 below): see `WW_FAST_ATTN_V3_MIN_ROWS`. r77 history: **measured 2026-12-07, not adopted at every launch.**
- GPU identity: `cuda_fast_attn_v3_matches_v2` / `_v1` bit-identical at 64 / 32 / 16 / 48 heads (both GPUs), the production entry points (`cuda_grouped_sparse_fast_matches_per_session`, `cuda_tp_head_split_attention_matches_single_gpu` with a peer) too.
- Warm bracket, 2 samples: C6 `forward_ms` −0.44 / −0.53, 25k +1.4 / +1.3 %, but C1 step +0.08 / +0.10 ms (fewer CTAs at ~7 rows); on top of the promoted r77 set (XB): C6 −0.49, 25k +1.7 %, C1 +0.08. Fails the design's C1 gate (≤ +0.05). Next: dispatch v3 only above a row threshold. [Report](../benchmarks/reports/r77-warm-kernels-20261207.md).
- Design: `1`: head-group sharing in the grouped decode attention core (stage B-lite; `WW_GROUP_ATTN` and the TP head-split launch).
- `fast_qk_g3` / `fast_pv_g3` (`native/attention_fast_v3.cuh`) run one CTA per (64-key tile, row) and per (64 features, row) covering all `nheads / 16` head groups.
  - v2 ran one CTA per 16-head group that re-read the same K / V rows from L2.
  - So K and V cross L2 → shared memory once instead of 4× (2× on the TP half).
  - q is streamed in 64-dim chunks (64 heads × 64 dims BF16 per stage) next to the K chunk.
  - v2's `fast_keys_g2` and v1's `fast_softmax_g` are reused; same scratch layout.
- Each output element keeps v2's (= v1's) operation sequence: same BF16 RN q conversion, same `mma.sync` per (head lane, key/feature) in the same k order into a per-group accumulator, same per-tile scale `fmaf` and divisor; CPU fragment + ring-hazard model in `tools/check_attention_v2_fragments.py`; to be proven by the ignored GPU tests `cuda_fast_attn_v3_matches_v2` / `_v1`.
- Model L2 reads at 37 rows: qk + pv 267 → 121 MB. Shared memory qk 32,768 B, pv 18,432 B; 80 registers, 0 spills, 3 CTAs/SM. Wins over `WW_FAST_ATTN_V2`; only `1` enables it (`2`, a fused stage B, is not implemented: see the doc). [Design, exactness, SASS and A/B plan](notes/attention-core-v3-2026-12-07.md)

### `WW_FAST_ATTN_V3_MIN_ROWS`

- Chosen per launch; both kernels are bit-identical to v1, so outputs are unchanged. Aim: keep v3's C6 gain (r77: `forward_ms` −0.44 / −0.53, 25k +1.3 %) without its C1 cost (+0.08 / +0.10 ms at ~7–10 rows, where v3's 4× fewer CTAs under-fill the SMs). Runtime-switchable like `WW_FAST_ATTN_V3`.
- `/metrics` `fast_attn_v3_launches` / `fast_attn_v2_launches` count grouped launches per version (host counters; a captured graph counts once).
- **Deployed 2026-12-08 (r79): `16` in Compose with `WW_FAST_ATTN_V3=1`.** Warm bracket C / 16 / 32 / C: C1 18.69 / **18.66** / 18.74 / 18.75 ms, C6 `forward_ms` 37.71 / **37.28** / 37.48 / 37.69, 25k 738.6 / **747.1** / 745.2 / 737.7, hashes identical; v3 launches 0 in C1 (both thresholds), 77 % of C6 launches at 16 and 49 % at 32 (trimmed 17–31-row steps go to v2).
- Cold nsys gate: C6 attention family 1.75 / 1.72 → 1.46 ms, C6 `forward_ms` over the phase 38.62 / 38.63 → 38.14. [Report](../benchmarks/reports/r79-exactness-v3-20261208.md) [A/B plan](notes/attention-core-v3-2026-12-07.md#14-row-threshold-ww_fast_attn_v3_min_rows)

### `WW_H_BF16`

- Prompt chunks keep the four residual streams in BF16 (BF16-exact values, half the bytes); residual, Engram, capture and readout kernels are templated on storage; the hyper-connection projection uses a custom FP32-accumulating kernel (new output class: GSM8K 98.5 %, HumanEval 159/164). Deployed: 1 (round 28, −3.3 % at fresh 196k on 12k chunks).

### `WW_PREFILL_COPY_HIDE`

- **Measured r80, rejected:** identical outputs, prime −0.8 s (gate −10), `SLICES=16` +3 s; the moved x push collides with the cold-expert H2D uploads ([r80](../benchmarks/reports/r80-prefill-round-20261208.md) §5.1).
- (1) MoE x staging: the r78 capture shows the prompt router read-back D2H (0.59 MB, owner legacy stream) starting 1 µs after the 125.8 MB x push ends, 1.94 ms after its top-k, in all 431 matched layers of the three captures (1.84–2.11 ms), and the host's route wait and the shared expert (queued behind the D2H) wait with it: ~38.9 ms per chunk.
- The staging is now issued right after the read-back is queued (`moe::stage_hidden`, `ds_moe_peer_stage_sliced`) and cut into `WW_PREFILL_COPY_HIDE_SLICES` (1–16, default 8) row slices on the link's stage stream (same events: `x_free`, `x_src_ready`, `x_staged`; the peer's expert groups gather arbitrary rows, so it still waits for the last slice). Needs `WW_EARLY_STAGE=1`.
- (2) Head-parallel attention mirror (window/compressed pages + index picks, 7.3 + 25.2 MB per layer). It was on the owner's legacy stream between its page build and its heads.
  - It now runs on a registered owner copy stream (`ds4_attn_flash_peer_rot_hidden`); the owner's heads overlap it and the owner joins after them.
  - The picks are copied only when they changed: 3 of 18 per chunk. One persistent peer buffer per runtime (`copy_hide::PeerPicks`) is keyed on selection epoch, state, picks buffer, devices and span.
- (3) Layer-20 hand-off (503 MB `cudaMemcpyPeer` + host sync): sliced on a registered destination copy stream, event-ordered, no host wait (`ds_copy_peer_f32_hidden`; declined to the sync copy without stream tracking, i.e. needs `WW_FREE_ALL_DEVICES=1` or async transients). Prefix-checkpoint stores stay synchronous (design only).
- `/metrics`: `prefill_copy_hide_{x_stages,slices,mirrors,picks_copies,picks_skipped,handoffs,handoff_bytes,handoff_sync}`. Tests: CPU `copy_hide::tests::*`; mock case `prefill-copy-hide` (with and without stream tracking, negative controls); GPU (ignored) `cuda_prefill_copy_hide_copies_match`, `cuda_prefill_copy_hide_matches`.
- [Design, inventory and A/B plan](notes/prefill-copy-hiding-2026-12-08.md)

### `WW_PROMPT_PEER_WORK`

- **Deployed 2026-12-08 (r82).** Identity `cuda_prompt_rebalance_matches` (tokens, KV + DSpark snapshots per checkpoint, RAM tier) identical; cold alone 203.7 s vs controls 205.6 / 205.0 / 204.7, `prompt_hc_side_tails` 10,026 per prime, hashes identical, decode flat. [r82 report](../benchmarks/reports/r82-prefill-kernels-20261208.md).
- Prompt chunks (prefill lever 3, owner-only work): the hyper-connection projection (`hc_proj_parts` + `hc_proj_sum`, BF16 streams) and `mix_update` of every fused residual boundary run on the owner's side stream.
  - This is the `WW_HC_SIDE_STREAM` mechanism (`prompt_rebalance::hc_tail`).
  - So the FFN input, router, x push and attention q-path no longer queue behind them (~0.4 ms × ≥ 37 boundaries per chunk).
  - Expected −1.2 to −2 s on the prime, bound −3 s.
- The BF16 projection's split-sum scratch is kept with the tail until the join; prompt lanes and graph captures keep the legacy order. Same kernels and inputs: bit-identical.
- The shared expert, the residual and the HC projection stay on the owner device: on the peer they need the exact x (the peer has only the FP16 push), 708 MB of shared-expert weights on GPU 1, a 252 MB f32 return per layer, or the 503 MB `h` (rejected with numbers in the note). `/metrics`: `prompt_hc_side_tails`. [Note and A/B plan](notes/prompt-owner-rebalance-2026-12-08.md)

### `WW_PREFIX_STORE_ASYNC`

- **Deployed 2026-12-08 (r82).** Identity as for [`WW_PROMPT_PEER_WORK`](#ww_prompt_peer_work) (RAM tier keys, LRU order and bytes identical); cold alone 203.4 s vs controls 205.6 / 205.0 / 204.7, prime gap sum 14.3 → 12.6 s, 42 stores per prime all landed (`failed` / `sync_fallback` 0), first C6 wave after the prime 498 / 542 tok/s vs 467–471 / 507–511, hashes identical.
- [r82 report](../benchmarks/reports/r82-prefill-kernels-20261208.md).
- Prefix-checkpoint stores (2.5 s per six-client prime, between chunks) become D2H copies on a per-device (unregistered) store stream into a pinned image in the `encode_snapshot` layout:
  - ring copies first; the ring device's legacy stream waits for them (the next chunk overwrites the rings);
  - compressed rows in 16 MiB pieces behind;
  - the engine thread waits for the copies after the next chunk's forward, and a worker assembles the entry;
  - `PrefixCache::land` publishes it (target, then the DSpark sidecar) in store order.
- Every tier lookup and synchronous store lands in-flight stores first; the prefix-wait probe counts them as present. Synchronous store for prompt lanes, device-held pending rows, or any copy error. Bytes identical. Two grow-only pinned slots (~1.1 GB each at 404k). `/metrics`: `prefix_store_{async,async_bytes,sync_fallback,landed,land_waits,failed}`.
- [Note](notes/prompt-owner-rebalance-2026-12-08.md) §3

### `WW_ENGRAM_RETURN_SLICED`, `WW_ENGRAM_RETURN_SLICES`

- **Deployed 2026-12-08 (r82).** Identity as for [`WW_PROMPT_PEER_WORK`](#ww_prompt_peer_work); cold alone 203.5 s vs controls 205.6 / 205.0 / 204.7, 410 sliced returns (1,640 slices) per prime, hashes identical. [r82 report](../benchmarks/reports/r82-prefill-kernels-20261208.md).
- The Engram `wkv` tensor-parallel return (layers 1 and 14, 314.6 MB, exposed 11.6 ms per chunk; r78's "layer-20 hand-back") in token slices (1–8): the peer packs slice *k*, the owner's transfer stream copies it, the owner interleaves it and applies the Engram update to those rows while the later slices are in flight (`ds_tp_project_sliced`, `ds_tp_land_slice`).
- The GEMMs are not sliced (same algorithm choice); pack / copy / interleave are element-wise and the apply is row-local: bit-identical. Prompt chunks of ≥ 1024 rows with an uploaded TP matrix; else the unsliced path. Expected −2.5 ms per Engram layer, ≈ −1 s per prime; the copy itself stays exposed (early-issue design in the note). `/metrics`: `engram_return_{sliced,slices}`.
- [Note](notes/prompt-owner-rebalance-2026-12-08.md) §4

### `WW_EARLY_STAGING`

- Decode resident MoE entry (idle-ledger lever N1): the route and x staging copies to the peer are issued right after the router top-k, before the shared expert, on the link's own non-blocking peer stream (`ds_moe_peer_stage_decode`), event-ordered after the router/x producers (owner legacy stream) and the buffers' earlier readers (peer legacy stream); the peer's legacy stream waits for them.
- Removes the once-per-layer implicit dependency of the owner's descriptor build on the staging copies. Same bytes, kernels and arithmetic: bit-identical. Not the prompt-path `WW_EARLY_STAGE`. Audited for arena v2 (allow-listed, `0`/`1`; poison boot clean).
- Deployed 2026-12-06 (r69, image `tp2-r69-20261206`, with `WW_FETCH_SPLIT=1`): alone, C1 404k +4.7 % (step 27.8 → 26.6 ms), C6 404k `forward_ms` −1.4 ms, 25k C6 +3.1 %, outputs identical; nsys: staging copies end 33 µs (C6) / 22 µs (C1) after the top-k instead of 97 / 63, the owner build's implicit binding on the copies is gone, the shared expert is not delayed.
- [Report](../benchmarks/reports/r69-early-staging-fetch-split-20261206.md) [note](notes/early-staging-2026-12-06.md)

### `WW_HC_SIDE_STREAM`

- Decode steps (FP32 streams, no decode-graph mode), at each fused residual boundary (`WW_FUSE_RESIDUAL=1`):
  - the hyper-connection projection of the new streams (`stable_dot` + split sum) and the deferred `mix_update` run on a per-device non-blocking side stream with its own dense context;
  - they overlap the next branch (router or attention), instead of running between `expand_prepare` and that branch on the legacy stream.
- Only the next residual op reads `mix` or writes `h`; it (and the Engram apply, the layer-20 move and every exit of the layer loop) makes the legacy stream wait for the side stream first, and the side's buffers live until then. Same kernels and inputs: bit-identical.
- Removes ~8 µs per fused boundary (77 per step) from the owner's chain: traced upper bound −0.63 ms (C1) / −1.37 ms (C6) per step. Audited for arena v2 (allow-listed, `0`/`1`; poison boot clean).
- Deployed 2026-12-06 (r70, image `tp2-r70-20261206`, with `WW_PROMPT_BUFFER_RELEASE=1` and `WW_HOP_FUSION=staging,tp`). Alone:
  - C1 404k step 26.45 / 26.27 → 25.38 ms (+4.2 %), C6 404k `forward_ms` 61.1 → 59.6, 25k flat, outputs identical;
  - nsys: matched legacy tail sequences 77 → 0.8 per step, the owner-expand tail on the C6 critical path 1.40 → 0.09 ms;
  - but the router GEMM (+0.9–1.7 µs) and attention `mx_project` launches beside the tail (+2.4–3.8 µs) are slower at C6.
- [Report](../benchmarks/reports/r70-c1-levers-20261206.md) [note](notes/c1-levers-2026-12-06.md), lever 2
- **Side contexts at boot (deployed 2026-12-07, r76, image `tp2-r76-20261207`):** with the flag on (with `WW_FUSE_RESIDUAL=1` and no decode graph mode), `Runtime::open` creates both side dense contexts and the side stream/events next to the legacy contexts.
  - This happens before the warm-up and before any meminfo anchor, instead of in the first decode step. That `cublasCreate` was the 62 MiB in-step overestimate of the r73 verify boot.
  - Against production-image controls ([report](../benchmarks/reports/r76-gate-policy-contexts-20261207.md)): hashes identical, fills ×1.00, boot time flat.
  - C1 step 19.55 / 19.52 against 19.65 / 19.60 ms; C6 `forward_ms` 40.97 / 41.12 against 41.36 / 41.18.
- Only the time of the allocation moves: byte-identical. The lazy creation stays as a fallback and drops the device's meminfo anchors. Each creation logs `dense context: device=… role=… cublasCreate took … of untracked VRAM`. An invalid value is now a boot error. [note](notes/eager-side-contexts-2026-12-07.md)

### `WW_CUBLAS_WORKSPACE_MIB`

- **32 since 2026-12-08 (r79), restoring bit-exactness.**
  - r78 found that 8 MiB made cuBLAS choose another algorithm for a prompt-path GEMM: the 100k needle outputs (seed 3901, 400 tokens) changed (depth 0.3 answered, 0.95 empty, against r68c's 0.3 empty / 0.95 answered), invisible to every other fixture.
  - 32 MiB (or unset) reproduces r68c's hashes.
  - r79 cold bracket on `tp2-r77-20261207` (controls 8 / X 32 / 8, `abxn`): all prime / C6 / C1 / 25k hashes identical, needle = r68c under 32 (controls = the r77 class), prime 204.6 / **205.8** / 206.0 s, C1 18.76 / **18.66** / 18.80 ms, C6 `forward_ms` 39.37 / **38.38** / 38.48, 25k 713.9 / **736.6** / 737.8 (AC1 perturbed by host load, see report), Xid unchanged.
  - Boot lines: untracked 2.0 MiB (legacy) / 0 (side) as with 8, tracked 32 MiB per context = +48 MiB per GPU.
- The 100k needle is now an identity gate (`tools/needle_hash.py`, warm phase `needle`, cold kind `abxn`). [Report](../benchmarks/reports/r79-exactness-v3-20261208.md). r76 history: **deployed 2026-12-07 (r76, X4) with 8.**
- Boot lines: `cublasCreate` took 2.0 MiB (legacy) / 0 MiB (side) of untracked VRAM instead of 66 / 64 MiB, so the in-process `CUBLAS_WORKSPACE_CONFIG=:64:1` takes effect: 130 → 2 MiB untracked + 16 MiB tracked per GPU (−112 MiB). Hashes identical in every phase (prime included), prime wall +0.3 %, C1 19.59 against 19.55 / 19.52 ms, C6 `forward_ms` 40.88 against 40.97 / 41.12.
- [Report](../benchmarks/reports/r76-gate-policy-contexts-20261207.md).
- `<n>` or `<legacy>,<side>` (each 1..=1024): every dense context gets an engine-owned cuBLAS workspace of that many MiB, allocated through the tracked `cudaMalloc` wrapper (the meminfo accounting sees it) and installed with `cublasSetWorkspace` after creation and again after every `cublasSetStream` (which resets a handle to the default pool).
- The cuBLAS default pool is shrunk to `CUBLAS_WORKSPACE_CONFIG=:64:1` before the first `cublasCreate` unless that variable is already set (an explicit value wins; logged). Today each handle's `cublasCreate` allocates a 64 MiB untracked default workspace (cuBLAS 13.1, r74 Job 3); with two handles per GPU (`WW_HC_SIDE_STREAM=1`) `8` frees ~112 MiB per GPU and `64,8` ~56.
- The side contexts never run a cuBLAS GEMM (decode only, and a decode batch with more than one row is a verification, which never takes the `WW_PREFILL_BLAS` path), so their size is output-inert.
- The legacy contexts run the prompt-path `cublasGemmEx` (`WW_PREFILL_BLAS=1`, prompt batches above 128 rows of FP32/BF16 weights): a smaller workspace can make cuBLAS choose another algorithm (split-K), which can change prompt outputs and prime time. The A/B therefore requires identical `rows[*].sha256` and prime within 1 %; fallback `64,8`.
- The cuBLASLt prompt path (`WW_PREFILL_LT`) is unaffected (its 16 MiB algorithm workspace is already in the tracked `lt.scratch`). [note](notes/eager-side-contexts-2026-12-07.md)

### `WW_HOP_FUSION`

- Decode cross-device hops become P2P stores into persistent landing buffers on the consuming GPU (plain `cudaMalloc` at boot, ~5.4 MiB per GPU at 48 rows, never pooled, grown or freed) plus a 64-bit monotonic sequence number published with a system-scope release; the consumer's legacy stream runs a one-CTA poller where the event wait was.
- `staging`: the MoE route/x staging (push on the owner's hop side stream right after the top-k, no `ready` pair, no copies; subsumes `WW_EARLY_STAGING` in fused layers).
- `tp`: the TP-dense `wq_b`/`wo_b` input push and the peer half projected locally and pushed into the owner's return landing (`WW_HOP_FUSION_TP_RETURN=direct`: stored straight into it for modes 3/4/7), `interleave` with split inputs. Rows above the landing bound, captures and a disabled process take the event path per call (counted).
- Same fp32 bytes (decode wires are never BF16): bit-identical. Refused for the process with `WW_DECODE_TP`, `WW_DECODE_PIPELINE`, `WW_HOMES_THREADS`, two homes, `WW_CPU_EXPERTS`, `WW_SYNC_FREE`, `WW_MOE_CUDA_GRAPH`, `WW_DECODE_GRAPH`, `WW_PEER_OUTPUT_RING`, `WW_ASYNC_TRANSIENTS`. Audited for arena v2 (`staging`, `tp`, `collect`). `/metrics`: `hop_fusion_*`.
- Timeouts (`WW_HOP_FUSION_TIMEOUT_MS`, [review](notes/native-timeouts-2026-12-13-review.md)):
  - a timeout fails the step through the error path at its end, turns fusion off for the process and counts `hop_fusion_timeouts`;
  - the later waits of that step on the same GPU stop on the abort word after 100 µs instead of spinning their own bound (`hop_fusion_aborts`, not a failure of its own).
- Stage 0 (2026-12-06, GPUs 1/2): no race in any positive mode, both negative controls saw stale data, `store-flag-poller` 13.4 / 12.9 / 7.0 µs faster than copy + event at 40 / 160 / 512 KiB, `CAN_FLUSH_REMOTE_WRITES` 0.
- Deployed 2026-12-06 (r70, image `tp2-r70-20261206`, mode `flag`, `WW_HOP_FUSION_TP_RETURN=direct`): alone, C1 404k step 26.45 / 26.27 → 24.77 ms (+6.7 %), C6 404k `forward_ms` 61.1 → 60.2, 25k flat, outputs identical, 0 timeouts / order violations; nsys: cross-device hop latency on the critical path 2.39 → 0.44 ms (C1) and 3.13 → 0.54 ms (C6), TP wire copies off the path.
- Wide verifications above the 48-row landing bound fall back per call (0 at C1, ~1.5 % of calls at C6 coding, ~20–26 % at 25k).
- `collect` (stage 2) deployed 2026-12-06 (r71, image `tp2-r71-20261206`, push mode).
  - The peer pushes its expert-output rows into the owner's persistent collect landing (5.6 MiB per GPU at 48 rows; total landing 11.1 MiB).
  - The owner polls one flag instead of `done` + copy into a pooled destination.
  - C1 404k step 23.75 / 23.74 → 23.03 ms (275.2 tok/s); C6 404k `forward_ms` 54.97 / 54.89 → 53.76; 25k C6 +2.8–3.4 %.
  - Outputs identical, poison boots clean, 0 timeouts / violations / `collect_fallback_other`.
  - nsys: hop latency on the C1 critical path 0.45 → 0.08 ms, collect wire copies off the path, `cudaMalloc` / `cudaFree` 5.9 / 7.5 → 1.3 / 1.8 per C6 step.
- [r71 report](../benchmarks/reports/r71-collect-rows-20261206.md) [Report](../benchmarks/reports/r70-c1-levers-20261206.md) [design + implementation notes](notes/r4-9-hop-fusion-2026-12-06.md)

### `WW_HOP_FUSION_ROWS`

- Landing row bound (1..=128); default max over n = 1..`WW_MAX_SEQS` of n x (width(n) + 1), width(1) = `WW_SPEC_K_SOLO`, else `WW_SPEC_K` (production 36 with the released drafter, K = 5: boot line `rows <= 36`; 48 with the 1017 code head, K = 7).
- r71 (2026-12-06) measured `128`, not deployed:
  - row fallbacks at C6 coding 1.5 → 0 %, at 25k 26 → 8 % (staging) and 19 → 6 % (TP);
  - but C1, C6 `forward_ms` and 25k flat (23.72 vs 23.75 / 23.74 ms; 54.76 vs 54.97 / 54.89; 569.8 vs 565.9 / 563.0);
  - also with `collect` (landing 29.5 MiB per GPU).

### `WW_SPLIT_ARGMAX`

- **Deployed 2026-12-07 (r75, batched selection).** Identity incl.
- `wrong_tie` negative control; poison clean; C6 `finish_ms` 1.89–1.92 → 1.46, C6 forward and C1 flat; nsys: head wire and its `interleave` gone, 1 `score_rows` per GPU and 1 `finish_split` per step, but step-tail host on the C6 path +0.10 ms (2/2 captures), kept under the keep-gains rule ([r75 report](../benchmarks/reports/r75-kernel-levers-20261207.md)).
- Target token selection from per-half candidates (C1 next levers L3).
- The tensor-parallel vocabulary head's halves stay on the GPUs that computed them (`ds_tp_project_split`, same input copy and `ds_project` calls as `ds_tp_project`: identical logits).
  - This replaces the 2.3 MB (C1) / ~11 MB (C6) logits return copy + `interleave`.
  - Each GPU reduces its half with `score_parts` on global ids (same Gumbel key for sampled rows).
  - Only the peer's 253 winners per row (2 KB) cross the link, on an owner copy stream (events `start` / `peer_done` / `landed`, persistent 1 MiB buffers per GPU, no host sync).
  - `finish_split` merges on the owner.
- `best` is a total order (value, then smaller id; any non-finite logit → −1), so ids are identical for greedy and sampled rows.
- `1`: greedy and sampled rows split; `greedy`: sampled sessions gather the full rows first (counted). Resident decode only: prompt chunks, the first (upload) call, full-weight decode and captures take today's path. The drafter head keeps its copy (its Markov chain is sequential per position). Audited for arena v2 (`0`/`1`/`greedy`).
- Decode steps select every split session of a head pass in one batched call (`ds4_split_select_batch`: one peer `score_rows` over all rows with per-session temperature/seed/row range, one candidate copy, one merge, one id read-back; branch `experiment/r73-followups`, not yet measured).
- `/metrics`: `split_argmax_steps`, `split_argmax_full_heads`, `split_argmax_selects`, `split_argmax_batches`, `split_argmax_fallback_sampled`. Measured 2026-12-07 (r73), not promoted then (per-session form). Exact (identity test incl. the `wrong_tie` negative control, poison boot 544,333 checks / 0 failures, hashes identical, `fallback_sampled` 0).
- Bracket: C1 404k step 23.03 (controls 23.02 / 23.09: flat), C6 `forward_ms` 53.42, `finish_ms` 1.91 → 1.77.
  - nsys: the head's ≥ 2 MB PtoP and its `interleave` are gone; head-tail window 288 → 262 µs (C1) and 737 → 552 µs (C6); both-idle in the tail 50 → 17 µs (C1).
  - But at C6 the per-session selection round trips put +0.30 ms of step-tail host and +0.11 ms of `cudaEventSynchronize` on the traced path (step 66.21 → 66.60 ms, design doubt 2).
  - The 0.11 ms `cudaEventSynchronize` is a capture artefact: GXC-c6's first step has NVTX ranges for 26 of 40 layers, so its route read-back waits were charged as unranged pre-step syncs, see [split argmax §10](notes/split-argmax-2026-12-07.md).
- Re-opened with the batched selection and deployed in r75 (above). [r73 report](../benchmarks/reports/r73-host-upload-argmax-20261207.md) [Design + A/B plan](notes/split-argmax-2026-12-07.md)

### `WW_HOP_FUSION_TP_RETURN`

- That order relies on kernel-boundary visibility of peer stores, which the PTX memory model does not state (review 2026-12-06); stage 0's `store-signal-kernel` mode was clean (512-hop two-chain stress with SM hogs, 0 errors) and the TP identity test passes with `direct`, so production uses it (r70).

### `WW_HOP_FUSION_COLLECT`

- `direct`: the fused collect's rows are stored into the owner's collect landing by the peer's expert passes (`rotate_output`, plain stores). A separate one-thread signal kernel publishes them.
- `push` (default): the rows are written to the peer's own output and pushed by a kernel that publishes itself.
- Opt-in for the same reason as `WW_HOP_FUSION_TP_RETURN=direct` (review M1: kernel-boundary visibility of remote stores is not stated by the PTX model). Switch only after stage 0's `store-signal-kernel` passes.
- r71 (2026-12-06): exact (identity test, poison boot, hashes) but **much slower**. The expert passes' remote `rotate_output` stores over PCIe stretch them:
  - collect wait per layer 17 → 256 µs at C1 and 49 → 903 µs at C6;
  - C1 step 32.5 ms (+37 %), C6 `forward_ms` 91.5 (+67 %).

### `WW_HOP_FUSION_STAGING`

- `direct` (needs `staging`; R4-9 §10.13): in a fused decode staging layer the producers store the payload into the peer's staging landing themselves: the router top-k kernel the packed routes (`ds_moe_route_topk_to`), the FFN-input kernel (`expand_prepare` / `prepare`, the last writer of `x`) the activations, each element once with a plain store of the same fp32 value.
- A one-thread signal kernel on the owner's legacy stream publishes; no push kernel, no hop side stream, no `SideJoin`. A layer whose `x` producer did not store it (record mismatch) keeps direct routes and pushes `x` alone on the side stream. Counted as `hop_fusion_staging_direct` / `hop_fusion_staging_direct_x_push`.
- Bit-identical. r72 (2026-12-06) measured it on r71 production: exact (hashes, poison, identity test), push launches −40 per step, but C1 step flat (23.06 vs 23.19 / 23.02 ms) and C6 `forward_ms` +0.9 ms: the remote `x` stores lengthen `expand_prepare` at C6 (≈ 15 → 22 µs). Not deployed.

### `WW_HOP_FUSION_STAGING_X_ROWS`

- The knob for C6 if the owner-side store of a ~1 MB `x` inside `expand_prepare` costs more than the push it replaces. r72: `16` with staging + TP input direct keeps C6 flat (53.52 vs 53.62 / 53.60 ms) but C1 is flat too (23.05 ms). Not deployed.

### `WW_HOP_FUSION_TP_INPUT`

- `direct`: the fused `wq_b` input is stored into the peer's TP-input landing by the q norm (`ds4_attn_normalize_to`). A one-thread signal replaces the input push.
- `wo_b`'s input (`wo_a`, mode-dependent last writers incl. cuBLAS) keeps the push.
- Counted as `hop_fusion_tp_input_direct`. Bit-identical. r72: with direct staging, C1 23.02 ms (controls 23.19 / 23.02), C6 `forward_ms` +0.35 ms, 25k +1.6 / +2.2 %; push launches 167 → 88 per C1 step, but the traced C1 step is flat (the removed pushes were off the critical path). Not deployed.

### `WW_UPLOAD_STREAM`

- `attn`: in grouped decode attention (`WW_GROUP_ATTN`/`_ROT`/`_WIN`, non-TP, not prompt chunks), the three small per-layer H2D uploads move to a non-blocking copy stream.
  - The uploads: rotary angles, `FastTok` descriptors, window-ring pairs.
  - They are copied from a per-device ring of pinned host slots into persistent device slots (96 x 32 KiB per GPU, boot `cudaMalloc`, never pooled or in an arena).
  - The legacy stream waits the copy's event before the consumer kernel instead of running the copy itself.
  - Why: each legacy copy cost a kernel → copy-engine → kernel switch, 3–6 µs; 0.418 ms per C1 step traced.
- A slot is rewritten only after its previous consumer (event recorded on the legacy stream after it) and its previous copy (host waits, counted as a ring stall). `attn,route`: also the router read-back D2H, on the copy stream after a `topk_done` event (the shared expert follows `route_topk` directly). Same bytes before the same kernels: bit-identical.
- Uploads above 32 KiB (more than 128 rows) and captures fall back per upload. Refused (boot line, flag inert) with `WW_DECODE_GRAPH`, `WW_HOMES=2`, `WW_HOMES_THREADS`, `WW_CPU_EXPERTS`, `WW_SYNC_FREE`, `WW_ASYNC_TRANSIENTS`. Audited for arena v2 (allow-listed, `attn`/`attn,route`). `/metrics` `upload_stream_{uploads,waits,ring_stalls,fallbacks,route_reads}`.
- **`attn,route` deployed 2026-12-07 (r73, image `tp2-r73-20261207`).** Identity test ok (negative control reads the poisoned ring), poison boot 496,074 checks / 0 failures.
- Bracket against C / D (C1 23.02 / 23.09 ms, C6 `forward_ms` 53.86 / 53.83):

  | Arm | C1 step ms | C6 `forward_ms` | 25k |
  |---|---|---|---|
  | `attn` | 22.85 | 53.30 | |
  | **`attn,route`** | **22.63** | **53.21** | **586.6 (+2.3 / +1.1 %)** |

  - Ring stalls 0, waits = uploads, fallbacks 0 in coding and C1 (oversize uploads only in prompt / 25k phases); outputs identical.
  - nsys (`--pairs`): the small-H2D kernel pairs in owner attention 0.43 → ~0 ms per C1 step; the route read-back (`copy2`) pairs 0.29 → 0.
  - Owner-attention back-to-back idle 0.83 → 0.51 ms per C1 step (~21 → 13 µs per layer); host +0.1 ms (C1) / +0.3 ms (C6) per step; traced step C1 25.25 → 24.60 ms.
- The critical-path walker leaves most of an `attn,route` step unresolved (it does not follow the read-back on the copy stream). [note](notes/upload-stream-2026-12-07.md) [plan](notes/c1-next-levers-2026-12-06.md) §5

### `WW_PEER_PAGES`

- Stores count against `WW_PEER_PAGES_MIB` (default 4096); over budget a source keeps the full copy. Exact. Deployed: 1 (round 30).

### `WW_WARMUP_DECODE`

- With `WW_WARMUP`, the boot warm-up runs three parts:
  1. the boot prompt keeps the drafter on and decodes ~16 tokens;
  2. three forced lookup verifications of 16, 64 and `WW_LOOKUP_K` tokens, each capped at `WW_LOOKUP_K` (default 32, so 16/32 tokens; 16/64/128 at the deployed 128);
  3. one wave of 6 concurrent 2,304-token sessions (clamped to `WW_MAX_SEQS`), in which two short sessions finish after ~8 tokens and the other 4 decode ~8 more.
- No prefix-store reads or writes, all sessions dropped; decode failures are logged and non-fatal (a single-client failure skips the wave). If the CUDA context is unusable afterwards boot fails; `WW_WARMUP_DECODE=0` is the escape hatch.
- `0` = the prompt-only warm-up, which still resets the target-batch metrics and the step-timing window (arithmetic unaffected). Deployed 1 in Compose 2026-12-05: boot +4.9 s, outputs identical including the first wave; first-wave TTFT and decode unchanged within noise. [Flags report](../benchmarks/reports/candidate-r68-flags-20261205.md)
- [Decode warm-up](notes/decode-warmup-2026-12-05.md)

### `WW_RANK_DROP`

- Prompts fill free VRAM with rank shards up to `WW_MOE_HEADROOM_MIB` and kept them, so later decode ran at the memory edge (synchronous slot frees, `cudaMemGetInfo` per transient allocation): C4 decode after a fresh 60k prompt 448 vs 416 tok/s; prompts unchanged (the next prompt rebuilds its shards). Deployed: 1 (round 31).

### `WW_PROMPT_BUFFER_RELEASE` (`WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB`, 128; `WW_PROMPT_BUFFER_RELEASE_IDLE_STEPS`, 1)

- R4-1c.
- **Deployed 2026-12-06** (r70, image `tp2-r70-20261206`). Alone:
  - coding expert fills ×0.59, C6 404k `forward_ms` 61.1 → 58.3, C1 404k step −0.25 / −0.43 ms, 25k flat, prime +0.3 %;
  - outputs identical, `failures` 0;
  - ~7.7 GiB released per pass after a 404k prompt, both GPUs together: TP staging 3.0, dense 1.6, kernel scratch 1.6, peer link 1.3, cold scratch 0.4 GiB (rank I/O 0 at `WW_FULL_TAIL_ROWS=524288`);
  - nsys: host time on the C6 critical path 9.7 → 4.6 ms (fewer expert fetches).
- [Report](../benchmarks/reports/r70-c1-levers-20261206.md).
- At a scheduler step with no prompt in progress (after `IDLE_STEPS` such steps in a row, and after the boot warm-up), free the grow-only buffers a prompt chunk sized that hold more than the floor:
  - the TP2 prompt rank I/O (`tp2::Workspace::io`, 1.64 GiB per GPU at chunk 12288);
  - the TP-dense staging (`parallel_dense` links, 1.5–3.7 GiB per GPU);
  - the dense contexts' cuBLASLt prompt scratch / BF16 input / split-K partials (~0.8 GiB);
  - the MoE kernel scratch (~0.8 GiB);
  - the cold-group scratch and the expert-parallel peer link's buffers.
- None of them is reclaimable by the expert cache (only the transient pools are), so at chunk 12288 they shrink the cache for the whole decode phase (R4-1 arm P: chunk 512 cut coding fills ×0.71). Every free takes its buffer's growth rule or a stricter one (`ds_free` all-stream fence; the peer link drains both GPUs, the cold scratch its stream); the next prompt regrows them.
- Memory placement only: outputs identical by construction. Refused (logged) unless `WW_FREE_ALL_DEVICES=1`, or with `WW_DECODE_GRAPH`/`WW_MOE_CUDA_GRAPH` set. Logs `prompt buffers released: …` per pass above 64 MiB; `/metrics` gains `prompt_buffer_release` (passes, failures, bytes per class) whenever the variable is set.
- [Design and A/B plan](notes/prompt-buffer-release-2026-12-06.md)

### `WW_STABLE_DOT_WS`

- **Deployed 2026-12-07 (r75, with `WW_ROUTE_TOPK_V2`).**
- Identity 570,224 outputs bit-identical (launch counter checked) ([r75 report](../benchmarks/reports/r75-kernel-levers-20261207.md)).
  - The pair: C1 step −0.43 ms, C6 `forward_ms` −1.4, 25k forward −2.0.
  - nsys router `stable_dot` 1.45 → 0.44 ms on the C6 path (37 → 15 µs per launch).
  - All on-path `stable_dot` 2.27 → 1.07: design gate ≤ 0.6 not met. The C1 HC launch moved onto the path, +0.14 ms: R/TB sweep next.
- Kernel-roofline item #6.
- Mode 5/6 projections run a weight-stationary `stable_dot` overload (`native/mxfp8.cuh`, tag `WeightStationary`; same nsys short name).
  - Which projections: router `ffn.gate` BF16 384 × 5,120, hyper-connection `hc_*_fn` FP32 24 × 20,480, compressor, indexer, drafter router.
  - A CTA keeps 8 (≤ 16 rows) or 16 (> 16 rows) weight rows of one 1,024-column split in registers and streams 8 tokens' activations once.
  - Before, every weight row's CTA re-read them.
- Same `parts`, same `mx_sum`.
- **Bit-exact by construction**: every (row, token, split) partial is the same `fmaf` chain over j = start + tid + 128·i, the same shfl-down tree and `(p0+p1)+(p2+p3)`. Modelled L2 traffic at C6 router 330 → 38 MB, HC 92 → 19 MB. Ignored GPU test `cuda_stable_dot_ws_matches`. [Design](notes/stable-dot-ws-2026-12-07.md)

### `WW_STABLE_DOT_WS_R`

- **Deployed 2026-12-07 (r77, with `WW_STABLE_DOT_WS_TB=4`).**
- Warm 9-pair sweep (R × TB ∈ {4, 8, 16}²):
  - R8/TB4 best: C1 step −0.10 / −0.11 ms in 2 samples, C6 and 25k flat;
  - R4/TB4 C1 −0.7 % but C6 +0.3 %; R16 pairs and R8/TB16 not better.
- nsys (cold):
  - C1 HC/residual dot family 0.47 → 0.38 ms (4.8–5.5 µs per launch, was 5.4–6.6);
  - C6 router + HC on the path 0.94 / 0.93 → 0.87 ms;
  - the C6 router launch is wider and slower per launch (15.8 → 17.4 µs, fewer launches), path flat.
- [Report](../benchmarks/reports/r77-warm-kernels-20261207.md). A value that does not divide the matrix's rows falls back to the automatic choice. Bit-exact for every value (a thread's columns, `fmaf` chain, shuffle tree and combine do not depend on R). Ignored GPU test `cuda_stable_dot_ws_tiles_match`; experimental, not measured.
- [Design](notes/dense-grouped-launches-2026-12-07.md)

### `WW_DENSE_GROUPED`

- **Measured 2026-12-07 (r77), not adopted:** warm bracket flat (C6 `forward_ms` 37.92 against 37.87 / 37.88, C1 18.85 against 18.87 / 18.86); identity `cuda_dense_grouped_matches` bit-identical (260 grouped launches). [Report](../benchmarks/reports/r77-warm-kernels-20261207.md). Decode/verification only.
- Independent dense projections that read one input run as one grouped launch sequence (`ds_project_grouped`, kernels in `native/dense_grouped.cu`, same nsys short names). The groups:
  - `wq_a` + `wkv` on `x` every layer (one `prepare` + one `mx_project` + one `mx_sum` instead of three each);
  - every span's `indexer.wq_b` (on `qr`) and every span's `indexer.weights_proj` (on `x`) across the step's sessions on the 8 indexed layers (also drops the per-span input-row copies);
  - each span's compressor `wkv` + `wgate` on the 3 ratio-2 compressor layers.
  - The last two need `WW_STABLE_DOT_WS=1`.
- Each job keeps its standalone split count, token tiling, partial layout and rounding: **bit-exact**. C6 ≈ 356 fewer kernel launches and 72 fewer D2D copies per step, C1 ≈ 126 fewer. Ignored GPU test `cuda_dense_grouped_matches`; experimental, not measured. [Design](notes/dense-grouped-launches-2026-12-07.md)

### `WW_PDL`

- Decode target forward only: the dense, residual/norm, attention entry/tail, hop and MoE-entry kernels launch with programmatic stream serialization.
- Each kernel waits for its predecessor before its first global access.
- Each kernel is compiled twice and the launch picks one. Off, the plain instantiation runs (SASS byte-identical to the pre-PDL kernel).
- Bit-exact by construction. `check` = race amplifier for the identity test, only in `pdl-check` builds.
- [Note](notes/pdl-decode-2026-12-12.md)

### `WW_ROUTE_TOPK_V2`

- **Deployed 2026-12-07 (r75).** Identity 58,896 words bit-identical; ncu: v1 spilled 42 KB (C1) / 566 KB (C6) of local loads per launch; nsys 11.5 → 3.3 µs (C6), 10.6 → 4.0 µs (C1), family 0.45 → 0.09 ms ([r75 report](../benchmarks/reports/r75-kernel-levers-20261207.md)).
- `route_topk_kernel` overload (tag `RegisterState`, same nsys short name) with the per-lane top-6 state in registers and the 12 logits + biases loaded up front: the baseline's dynamically indexed insertion kept `tc/ts/te` in a 72-byte local frame (186 LDL / 253 STL in SASS; v2: 0 / 0).
- Identical selection, ties, order and weights (same insertion scan with static indices, same merge). Ignored GPU test `cuda_route_topk_v2_matches`. [Design](notes/stable-dot-ws-2026-12-07.md)

### `WW_DECODE_INDEX_MMA`

- Deployed: **3 since 2026-12-07 (r74, image `tp2-r73-20261207`)**; 1 from round 33 to r73.
- `3` (R3-4) adds the multi-row scorer (internal mode 5): dense decode scans of ≥ 2 rows and ≥ 16,384 keys score each key tile once for all of a session's rows, with mode 2's MMA sequence and epilogue order, so the scores are bit-identical to mode 2; single rows, gathered candidate rows and context-parallel scans keep mode 2.
- See [multirow-index-scorer-2026-12-06.md](notes/multirow-index-scorer-2026-12-06.md). Measured 2026-12-06: scorer −35 to −45 % per launch, C6 404k `forward_ms` −0.95 ms, C1 step −0.21 ms, hashes identical; held back by one unattributed stall at an nsys capture stop ([report](../benchmarks/reports/r3-kernels-20261206.md)).
- Cleared 2026-12-07 (r74) ([report](../benchmarks/reports/r74-trace-scorer-alloc-20261207.md)):
  - 5 light-nsys gate boots (mode 3 ×3, mode 1 ×2, capture stops 5–7 s) and 2 `abx` boots with GPU core dumps and the symbolising hang watchdog, all clean (no hang, core, fatal line or Xid change);
  - bracket on production C / X / C: C1 404k step 22.51 / 22.51 → **22.23 ms (285.1 tok/s)**, C6 `forward_ms` 53.40 / 53.04 → **51.68**;
  - 25k 578.0 inside the controls (586.1 / 578.8), hashes identical, fills ×0.99–1.03.

### `WW_INDEX_SCORE_EPILOGUE`

- **Deployed 2026-12-07 (r77, image `tp2-r77-20261207`).** GPU identity: modes 6 and 7 bit-identical to mode 5 on both GPUs (59.1 M scores each).
- Warm bracket: C6 404k `forward_ms` 37.89 / 37.87 → 37.44, C1 step 18.91 / 18.87 → 18.77 ms, 25k flat, outputs identical; nsys (cold): indexer score family on the C6 path 1.60 / 1.61 → 1.26 ms, `score_mma_rows` 67.9 → 49.7 µs and 76.6 → 58.8 µs per launch (the −0.5 ms family target was set on r75's 2.29 ms family).
- `3` not measured. [Report](../benchmarks/reports/r77-warm-kernels-20261207.md). Earlier text: Applies only where `WW_DECODE_INDEX_MMA=3` picks the multi-row scorer (internal mode 5).
- `2` (internal mode 6): a quad-relay epilogue in `score_mma_rows(QuadRelay<true>, …)`. The B columns are permuted so that each lane's MMA output holds eight consecutive heads of its two keys, and the per-key chain `fmaf(max(0, dot·scale), w_h, s)`, h = 0..31 from 0, travels across the quad (3 hand-offs) instead of gathering the dots into one lane.
- Per row and 16-key tile: SHFL 64 → 6, LDS 72 → 18 (B fragments as 16-byte loads), issued instructions 325 → 221, HMMA 32 unchanged, 100 registers, no spills.
- `3` (internal mode 7): the same relay without the column permutation (30 shuffles, 241 instructions), the fallback if mode 6's one extra assumption (an MMA element does not depend on its column) fails. Both are bit-identical to mode 5 by construction (same dots, same chain order). GPU test `cuda_index_score_epilogue_matches_mode3`.
- Single rows, gathered rows and context-parallel scans keep mode 2. [Design, proof, SASS and A/B plan](notes/scorer-epilogue-2026-12-07.md)

### `WW_RANK_RECLAIM`

- Why off: with the expert cache at its headroom the reclaim fired every layer and synchronized the GPU (~234 ms per 8k chunk).
- Off, shortfalls evict a shard instead. 196k cold prompts −2.8 s.
- [Results](../benchmarks/experiment-ledger.md)

### `WW_STEP_TIMING`

- `/metrics` `step_timing` carries the same sums cumulatively (`steps`, `draft_ms_sum`, `forward_ms_sum`, `finish_ms_sum`, `sessions_sum`, `rows_sum`, `draft_tokens_sum`; diff two samples). Switchable at runtime (`/admin/flags`); after a runtime flag change the log line ends in ` generation=N`

### `WW_HEAD_TOKEN_TILES`

- **Deployed 2026-12-07 (r77, image `tp2-r77-20261207`).** Warm bracket, 2 samples: C6 `draft_ms` 5.72 → 5.42, draft + forward + finish −0.22 / −0.26 ms, 25k +0.5 / +0.8 %, C1 flat, outputs identical; nsys (cold): `tail: head+drafter mx_project` on the C6 path 1.52 / 1.56 → 1.27 ms, critical path 40.33 → 39.93 ms. [Report](../benchmarks/reports/r77-warm-kernels-20261207.md).
- With `8` a 33–64-row C6 head reads its 341 MB weight half once per CTA wave instead of 2× (target, 4 tiles) or 6× (drafter, 1 tile; ncu r75: 1.22 GB read, 3.6×). Overrides `WW_HEAD_ROW_TILES` when set. Bit-exact (each token is one column of the same `m16n8k16` sequence over the same split-K ranges).
- Ignored GPU test `cuda_head_token_tiles_matches` (rows 1–128); experimental, not measured. [Design](notes/dense-grouped-launches-2026-12-07.md)

### `serve --chunk-size`

- Physical prompt compute batch size.
- **16384 measured r82, rejected** ([r82 report](../benchmarks/reports/r82-prefill-kernels-20261208.md) §6): prime 208.6 s vs controls 204.7–205.6, C6 / C1 / 100k needle outputs change (prime hashes did not), and the 25k phase failed twice with a 743 MiB kernel-scratch OOM on device 0 (VRAM is sized for 12,288-row chunks); no Xid.
- Prefix KV checkpoints are 64-token aligned and independent of this size. The engine stores sparse geometric checkpoints plus the final reusable block to bound snapshot memory on long prompts; changing prefill batching no longer changes warm-prefix alignment.

### `WW_VERIFY_MX_TILES_UPTO`

- **Deployed 2026-12-07 (r75, `48`).** Re-screen after r73 removed the host hold: C6 `forward_ms` −0.85 to −1.0 (`40`: −0.77 to −0.92), C1 flat; nsys owner attn `mx_project` 4.90 → 3.58 ms, shared expert 2.65 → 2.05 on the C6 path ([r75 report](../benchmarks/reports/r75-kernel-levers-20261207.md)). Identical sums.
- In the C6 404k capture the four-tile launches at 33–40 rows took 1.5–2× the one-tile launches at 25–31 rows.
- Measured 2026-12-06 with one tile at 33–40 rows ([owner-phase kernels](notes/owner-phase-kernels-2026-12-06.md), [R3-2/R3-4 report](../benchmarks/reports/r3-kernels-20261206.md)):
  - `wq_b` / `wo_b` 41 / 38 → 21.5 µs, `wo_a` 37 → 32 µs;
  - but C6 404k `forward_ms` flat (66.9 / 66.1 against 66.6 / 66.2), C1 and 25k flat;
  - not deployed then, because the host held the step.
- Decode graphs add a switch at `n + 1`

### `WW_PREFIX_OVERLAP`

- At each new foreground admission, the probe compares exact token prefixes at checkpoints still pending on earlier ready resident prefills.
- `target_rows` counts the deepest match per entrant beyond its actual restore.
- `draft_mode_rows` also requires a draft-enabled donor if the entrant uses a drafter. A future sidecar still requires a complete drafter window. These are potential rows at admission. Cancellation, publication, cache eviction and wait time determine any realized saving. No prompt text or prefix identifiers are logged by the probe.

### `WW_PREFIX_PENDING_PIN`

- **Measured r81 ([report](../benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md) §5.1):** after an arrival-ordered cold wave, identical re-sends lose: the pins hold RAM the final checkpoints need (C6 wave 1: 6 disk restores, 417 tok/s; pins off 4, 463; rr 1, 512; 12 final pins capped, 0 consumed).
- `1`: when a prompt finishes, pin two of its prefix checkpoints (target + DSpark sidecar each) in the RAM prefix tier so other prompts' checkpoints cannot evict them:
  - `last_compute`: the last full-chunk checkpoint, which an agent's next, longer turn restores;
  - the final one, which an identical re-send restores.
- A pin ends at the first of:
  - a later admission restores the entry;
  - a step ends with no prompt prefilling (pinned entries then move to the newest end of the LRU);
  - pins would exceed 3/4 of `WW_PREFIX_RAM_MIB` (final-checkpoint pins dropped first, then the oldest `last_compute` pins).
- With pins held, a store that only fits by evicting a pinned entry stays out of RAM (disk only). Fixes r80's arrival-order wave-1 disk restores (early finishers' 404k checkpoints aged out). Counters in `/metrics` `prompt_order` (`prefix_restored_from_ram/disk`, `prefix_pins*`). Speed and placement only. [Design](notes/prompt-order-v2-2026-12-08.md)

### `WW_IDLE_OWN_OUTPUT`

- Cold prefill also ends a step at assistant ends and stores there.
- Each finished response is prefilled at idle, as the next prompt will re-send it, up to its end block. The next turn restores there (exact; session N).
- Round 3 limits (untested on a GPU):
  - only for conversations whose re-sends were proven to match (checked at admission by key; `WW_IDLE_OWN_OUTPUT_FIRST`);
  - long-step replays only while the conversation is alone (`WW_IDLE_OWN_OUTPUT_STEP_ROWS`);
  - a RAM-tier budget (`WW_IDLE_OWN_OUTPUT_RAM_WATERMARK`).
- [Design and build](notes/turn-ttft-floor-and-own-output-2026-12-11.md#25-built-branch-featureown-output-prefix-2026-12-11-cpu-only-not-yet-on-a-gpu), [round 3](notes/turn-ttft-floor-and-own-output-2026-12-11.md#10-round-3-built-branch-featureown-output-r3-2026-12-11-cpu-only)
