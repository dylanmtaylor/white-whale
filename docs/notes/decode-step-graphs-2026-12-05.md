<!-- status: rejected
conclusion: Decode-step CUDA graphs bucketed by row count (`WW_DECODE_GRAPH=1`); prototype, not live.
link: ../../benchmarks/reports/profile-coding-404k-20261205.md
-->
# Design: decode-step CUDA graphs bucketed by row count (TODO item 1, step 3, 2026-12-05)

Status: design plus a compile-clean prototype on branch `experiment/decode-step-graphs`, behind
`WW_DECODE_GRAPH=1` (default 0). No GPU run yet; nothing here is a performance claim. The prototype
captures the **routing-insensitive FFN-entry segment of every resident decode layer** (expand →
FFN prepare → router GEMM → top-k → route read-back start → shared expert), one graph per
(device, layer, row bucket). A full-step graph is not achievable without the changes listed in
§2 and §7; this note says what blocks it and in what order to remove the blockers. §0 gives the
corrected expected value (the prototype: 0–2 % realistically) and §8 the recommendation. Revised
after an independent review of `fec0925`.

Why: at six clients and ~400k tokens the decode step is latency-bound (`research-vllm-gap-2026-12-05.md`
§2): ~12 verification rows per step, ~120 launches per MoE layer pass, each GPU busy 35–42 %, about
1.0 s of launch latency and 1.6 s of host code per 12 GPU-seconds (round 38). vLLM runs the
step as one `FULL_DECODE_ONLY` graph (capture sizes 1 2 4 6 8 12 16 24 32 36). MoE-group graphs
(`WW_MOE_CUDA_GRAPH`, ledger) were flat at 25k because that regime is bandwidth-bound.

All line numbers refer to this branch.

## 0. Expected value (read first)

Corrected after an independent review of `fec0925`; this replaces the "10–20 % at 400k prose"
expectation the TODO item carried.

- **The prototype segment saves at most 3–4 % in theory and realistically 0–2 %.** It removes about
  20 of the ~120 launches of an MoE layer pass, but all of them come *before* the route read-back,
  and the host then blocks on that read-back for ~346 µs of a ~1.7 ms layer anyway. Launches saved
  ahead of a host wait mostly turn into more waiting. The segment is worth GPU time only as a
  correctness and infrastructure step (capture plumbing, arena, fallback accounting) for the
  segments below.
- **A step-level miss fallback replays ≈0 % of 400k-prose steps.** At 0.40 misses per layer a
  40-layer step has ~16 misses on average (the upload ledger, 3,654 uploads per 6 s, implies ~34 per
  step). The chance of a miss-free step is about e^-16, effectively zero. Option (a) of §2.1.4
  ("re-run the step eagerly on any miss") therefore never replays on prose.
- **10–20 % at 400k is only possible with miss handling inside the graph.** Even that is doubtful:
  option (b) (graph-safe cold path reading the expert from pinned host memory over UVA) replaces a
  232 µs copy-engine upload with SMs pulling 12.7 MB over PCIe, about 0.3–0.5 ms per miss, which is
  probably a net loss per miss unless promotion moves off the critical path.
- **Middle option (no device-side routing needed):** keep the existing per-layer route read-back
  and decide per layer. After the host has the routes and has done its acquires, it replays a
  *post-routing* graph (descriptor builds, expert kernels on both GPUs, collect, finish, FFN
  expand, next layer's attention head) only when the layer has no miss, and runs eagerly
  otherwise. Under Poisson with 0.4 misses per layer, about e^-0.4 ≈ 67 % of prose layers are
  miss-free. This keeps the host wait but removes the launches and host code after it on two
  thirds of the layers.
- **Coding (production) may differ.** The pinned hot set is code-tuned, so on the 404k coding
  fixture steps may be mostly miss-free. Misses per step there are unmeasured (TODO item 1.1).
  They decide whether stage D is worth building at all.

## 1. The resident decode step today

Configuration: the harness production profile (`benchmarks/harness/production.env`). It differs
from `compose.yml` in ways that matter here: `WW_FUSE_RESIDUAL=1`, `WW_GROUP_ATTN/ROT/WIN=1`,
`WW_DECODE_DEVICE_PAIRS=1`, `WW_GPU_EMBED=1` and `WW_REUSE_QUANT=1`. Both profiles set
`WW_GPU_DISPATCH=1`, `WW_GPU_SLOT_TABLE=1`, expert-parallel staged decode, the fused MoE and packed
decode, and leave `WW_RESIDENT_NOWAIT`, `WW_SYNC_FREE` and `WW_LAZY_CAPACITY` unset. Every launch,
async copy and event record goes through `ds_stream()` (`native/stream.cuh:8`). That is the legacy
stream unless `ds_capture_streams[device]` is set, and before this branch nothing set it.

### 1.1 Step prologue (`decode_group`, `src/model.rs:1307` → `forward_batch`, `src/batch.rs:90` → `forward_layers`, `src/batch.rs:714`)

| Step | Where | Kind |
|---|---|---|
| Drafter proposals: a separate GPU forward with 3 MTP stages, each with draft attention and a host-router MoE (`Layer::Draft` misses the resident gate, so it does a blocking `scores`), then head and argmax, then `to_host` | `src/model.rs:1234`, `src/draft.rs:105` | host syncs per stage |
| Embedding (`WW_GPU_EMBED=1`: gather from a mapped pinned table, ids uploaded through the pinned ring) | `src/residual.rs:210` | H2D, `ds_pinned_h2d` may `cudaEventSynchronize` on slot reuse (`native/dense.cu:540`) |
| `initial_mix`: host `Vec` → `to_device` | `src/residual.rs:339` | H2D through the pinned ring |
| New `h`/`mix` buffers from the pool (addresses change every step) | `src/runtime.rs:1214` | allocation (pool hit, or `cudaMalloc` on a miss) |

### 1.2 Per layer (40×; layers 0–19 owned by GPU 1, 20–39 by GPU 2)

| # | Operation | Where | Capturable as-is? |
|---|---|---|---|
| 1 | Layer 20 only: `move_activation` of `h` and `mix`, a **blocking D2H `cudaMemcpy` + H2D** (decode does not use the bf16 wire) | `src/batch.rs:770`, `src/runtime.rs:1374` | No (host round trip). `ds_copy_peer_f32_async` exists (`WW_DECODE_PEER_MOVE`) |
| 2 | Layers 1 and 14: Engram `apply`. `ds_engram_unpack` is a **synchronous pageable `cudaMemcpy`** (`native/engram.cu:73`), then `wkv` projection and apply | `src/batch.rs:793` | No (sync H2D of host-gathered rows) |
| 3 | Layers 37–39: feature capture for the drafter (`ds_hc_capture`) | `src/batch.rs:802` | Yes |
| 4 | Attention input: `prepared` from the previous layer's fused `expand_prepare(attn)`, else `prepare(attn)` | `src/batch.rs:807` | Yes (stable_dot + mx_sum + hc kernels) |
| 5 | `wq_a` projection (3 kernels), q normalize; `wq_b` is **tensor-parallel** (`ds_tp_project`, owner/peer events and side transfer streams, `native/parallel_dense.cu:402`); `wkv` projection plus normalize | `src/attention.rs:2328–2415` | Kernels yes; `wq_b` needs the peer's capture stream joined via fork/join |
| 6 | Per session (`apply_span`, `src/attention.rs:3157`): `device_freqs` **H2D whenever pos changes** (`:3193`, the pinned ring, i.e. per step), x/qr slices (pool + `ds_copy_f32` D2D on the legacy stream), q rotate, window-row pack, compressor `append_source` on owner layers 2/8/14/20, indexer `select` on index layers, `sparse_fast` attention (4 kernels), window copy (1–2 `cudaMemcpyAsync`, the count depends on ring wrap), output rotate | `src/attention.rs:3157–3675` | No. Scalars are passed by value (pos, width, window slot, tile), grids depend on the growing width, plus per-step H2D, pool allocations and grow-only buffers (`Buffer::grow`: `cudaMalloc` + sync copy) |
| 6a | Grouped attention (`WW_GROUP_ATTN=1`): one `ds4_attn_sparse_fast_group` launch and `ds4_attn_window_rows`, but three per-step `rt.to_device` uploads (freqs `:2446`, `FastTok` descriptors `:2550`, window pairs `:2584`) | `src/attention.rs:2446–2584` | Closer: the descriptors are already data. Uploads must become stream-ordered copies into fixed buffers |
| 6b | Compressor (layers 2, 8, 14; ratio 2): with `WW_DECODE_DEVICE_PAIRS=1` it pools pairs on the GPU (`ds4_attn_pool_pairs_split`). Without it, **36 synchronous D2H pulls per step** (`rt.to_host(&kv/&gates)`, `src/attention.rs:1547`). Pair completion and `append_resident` (`:1669`, H2D freqs, indexer `wk`, pack) **depend on pos parity** | `src/attention.rs:1494–1712` | Branchy: the kernel sequence varies by step |
| 6c | Indexer `select` (layers 2/8/14/20 and 24–36): `index_ids` → scores → rank → sort → `chronological_ids`. Width = (pos+rows)/ratio grows every token, and grid x depends on it. Wide sorts use **`cub::DeviceTopK::MaxKeys` with no stream, i.e. stream 0** (`native/attention_index.cuh:295`) | `src/attention.rs:1782`, `:2045` | No (shape changes per token; stream-0 CUB) |
| 7 | `wo_a` (8 groups) and `wo_b` (tensor-parallel) | `src/attention.rs:2613–2615` | Kernels yes; `wo_b` multi-device |
| 8 | Attention-branch expand and FFN prepare: `expand_prepare(ffn)` (fused: `ds_hc_expand_prepare` + hc projection (stable_dot + mx_sum) + `ds_hc_mix_update`) or `expand` + `prepare` | `src/batch.rs:841–871`, `src/residual.rs:412` | **Yes** (prototype segment) |
| 9 | Engram gather for the next layer (layers 0 and 13), host only (rayon over the token history) | `src/batch.rs:878` | Host work; depends only on token ids, known before the step |
| 10 | MoE `forward`: `weighted` pool buffer, outer `PeerWork::begin` (event record on the owner, wait on the peer) | `src/moe.rs:5610`, `:5662` | Events are capturable; the allocation is not |
| 11 | Router GEMM `gate.weight` | `src/moe.rs:5701` | **Yes** (prototype) |
| 12 | `forward_resident` (`src/moe.rs:3332`): `ensure_resident_scratch` / `desc_storage` (grow-only; growth runs **`cudaDeviceSynchronize` on both devices**, `:1608`) | `src/moe.rs:3394–3398` | Grow outside the step |
| 13 | GPU top-k `ds_moe_route_topk`, then `router.start_ptr`: D2H of the packed routes to pinned memory plus an event (`native/moe.cu:1305`) | `src/moe.rs:3404–3428` | **Yes** (prototype; the event becomes an external event-record node) |
| 14 | Shared expert: w1 and w3 (`linear_dev_reuse`) projections, SwiGLU, w2: 10 kernels with mode-4 MXFP8 (prepare + mx_project + mx_sum each) | `src/moe.rs:4633` | **Yes** (prototype) |
| 15 | Inner `PeerWork::begin`, `prepare_peer` (growth: `cudaDeviceSynchronize` both devices), `ds_moe_peer_routes` and `ds_moe_peer_stage` (event + `cudaMemcpyPeerAsync` on the peer stream) | `src/moe.rs:3433–3480`, `native/moe.cu:1900–2030` | Copies and events yes; growth no |
| 16 | **`router.scores()` → `cudaEventSynchronize`**: the per-layer host wait (`res_wait`) | `src/moe.rs:3562` | **No: the central blocker** |
| 17 | Host routes; per side `cache.capacity()` (**`cudaMemGetInfo`** + pool attributes, may reclaim transients with `cudaFree`, `src/moe.rs:1534`); `cache.acquire` per unique expert (LFU `touch`, on a miss evict + upload + `ds_slot_table_set`, `:1841`); descriptor build (`ds_moe_build_decode`, a device kernel) | `src/moe.rs:3568–3770` | Builds yes; capacity/acquire/upload no |
| 18 | `ds_moe_run_resident` on owner and peer over device descriptors padded to `max_jobs`/`max_rows` (fixed grids for a given batch); its scratch grows with a raw `cudaMalloc` | `src/moe.rs:3789`, `:3817`; `native/moe.cu:1195` | Kernels yes, growth no |
| 19 | Peer collect: compact pool buffer, `ds_moe_peer_end` (peer event, owner waits), `ds_moe_peer_collect` with **host-built destinations passed by value** (`Destinations` struct, `native/moe.cu:2028`) | `src/moe.rs:3836–3860` | No as written; `ds_moe_peer_collect_dev_n` (device destinations and count) exists on the nowait/sync-free path |
| 20 | `ds_moe_finish` | `src/moe.rs:3924` | Yes |
| 21 | FFN-branch expand and next-layer attention prepare (`expand_prepare(attn)` when fused) | `src/batch.rs:930–945` | Yes |

### 1.3 Step tail

`readout`, then the vocabulary head (`mode 7`, tiles chosen by row count, `src/runtime.rs:1800`),
then per-session sampling (`rt.sample`: argmax on the device, D2H of `rows` ids, `src/runtime.rs:1527`),
`finish_verify` (host state), and `draft.observe` (`src/draft_attention.rs:201`, H2D of angles,
`ds_draft_store`).

### 1.4 Classification

- **Capturable as-is** (kernels and async copies already on `ds_stream()`, shapes fixed by row
  count): the residual and hyper-connection kernels, every non-TP dense projection, router GEMM
  plus GPU top-k, shared expert, MoE finish, the peer route/activation staging copies and their
  events, the device descriptor builder and the resident expert kernels at their padded upper bound,
  feature capture, readout and head.
- **Must move out of the step** (host syncs or allocations): the per-layer route read-back and host
  routing (16–17), `cudaMemGetInfo` capacity queries and acquire/upload/evict (17), every grow-only
  scratch (12, 15, 18, attention `Buffer::grow`, dense `Context` buffers), the pinned-ring uploads
  (`device_freqs`, grouped-attention descriptors, `initial_mix`), the layer-20 host move (1), the
  Engram unpack (2), compressor pulls when `WW_DECODE_DEVICE_PAIRS=0` (6b), the host-built collect
  destinations (19), the drafter's host-router MoE, and the LFU bookkeeping between kernels.
- **Varies per step:** row count (sessions × (1 + proposals)); per-session verification length;
  routed experts and therefore misses; per-session pos, which drives RoPE tables, window slot and
  ring wrap, compressor pair completion and parity, indexer width (and with it grids, tile counts,
  sort strategy and the filtered/unfiltered switch near 16k); the drafter's proposals (token ids
  only, already device data after embedding).

## 2. Design

### 2.1 Target: one graph per (device pair, row bucket) for the whole backbone step

1. **Buckets.** Pad the step to vLLM's sizes (1 2 4 6 8 12 16 24 32 36, `WW_DECODE_GRAPH_BUCKETS`).
   Never pad across a dense-kernel switch: MXFP8 projections reuse decoded weights over
   `WW_VERIFY_MX_TILES` fragments from 32 rows (`native/dense.cu:713`), and `WW_DOT_TILE=1`
   switches stable-dot tiles at 12 and 32. A step whose padding would cross a switch uses its exact
   row count as its own bucket (25–31 rows today). Padded rows compute on zeros and are never read
   back.
2. **Fixed inputs.** All per-step data goes into fixed device buffers by stream-ordered copies
   issued before the replay: token ids (embedding), `h`/`mix`, per-session pos/len/window
   slot/width, `FastTok` descriptors (grouped attention already builds them), page and pick-table
   pointers via a device-side pointer table, and Engram rows (the gather needs only token ids, so it
   runs on the host before the launch and its H2D goes into a fixed buffer). Kernels that take pos
   or width by value read them from that buffer instead, and launch with a grid bounded by the
   bucket's maximum width with early exit. That is a kernel change in attention, the indexer and
   the compressor.
3. **Device-side routing.** `WW_GPU_DISPATCH`/`WW_GPU_SLOT_TABLE` already route and build
   descriptors on the GPU from the slot table. Inside the graph, the builder runs with
   `skip_missing=1` and the expert kernels run at the padded `max_jobs`/`max_rows` (fixed grids,
   as the nowait path does), followed by `ds_moe_peer_collect_dev_n` (device destinations and
   count). The routes of all 40 layers are appended to a device route log copied to pinned memory
   once at the end of the step, and LFU touches are applied on the host after the step. That
   changes LFU timing by at most one step, with no effect on correctness because no slot is evicted
   during a replay.
4. **Misses.** A missing expert cannot be uploaded inside a replay. Two options, to be measured:
   (a) the builder counts misses into a device flag. After the replay the host reads the 40
   per-layer counts (one D2H) and, if any is non-zero, restores the step's host-side attention
   state (snapshot taken before the launch: windows, pending pairs, picks/width) and re-runs the
   step eagerly. KV writes at positions pos..pos+rows are overwritten with identical-or-corrected
   values. This costs a full extra step per miss, so it is only viable if misses are rare per step
   (about 0.4 per layer on prose today, ~16–34 per step, so **≈0 % of prose steps would replay**;
   §0). (b) Graph-safe cold path: misses run a kernel that reads the expert straight from its
   pinned host copy over UVA (the cold plan already pins cold experts for the CPU-expert path),
   and the miss is logged and promoted after the step. This keeps the replay, but SMs pulling 12.7
   MB over PCIe take ~0.3–0.5 ms per miss against a 232 µs copy-engine upload today, so it is
   probably a net loss per miss unless promotion moves off the critical path. (c) The per-layer
   middle option of §0: keep the read-back, replay a post-routing graph only on miss-free layers
   (~67 % of prose layers). (c) needs no device-side routing and is the cheapest form that applies
   to prose; (a) only makes sense if coding steps turn out to be mostly miss-free.
5. **Eager fallback** whenever a step cannot replay: uncaptured bucket (first sighting warms,
   second captures), rows above the largest bucket, a scratch or table address that moved since
   capture (fingerprint check), an allocation needed (growth happens on the eager path, which then
   invalidates by fingerprint), prefill/mixed steps, or a capture that failed. Fallbacks are counted
   by reason. Two-home steps (sessions on both homes) run `forward_layers_lanes` and are outside
   this design until TODO item 1.4. The fused residual (`WW_FUSE_RESIDUAL=1`, the harness
   production profile) is supported.
6. **Two devices.** One multi-device graph per bucket. Recording starts on the layer-0 owner's
   capture stream. `ds_moe_peer_begin`/`ds_moe_peer_end` and `ds_tp_project` already express every
   cross-device dependency as event record/wait on `ds_stream()`; under capture these become
   cross-device graph edges, provided the peer's capture stream is joined (fork: record on the
   origin capture stream, the peer capture stream waits; join at the end). The replay is ordered
   against eager work on both devices with an event from the peer's legacy stream into the
   owner's legacy stream before `cudaGraphLaunch`, and one back afterwards. The owner/peer
   alternation is unchanged; what disappears is the host's issue time between the phases (two
   homes, item 4 in TODO, needs exactly this).

### 2.2 What the prototype implements (`WW_DECODE_GRAPH=1`)

The largest segment that is capturable today without kernel changes and is **single-device**
(none of its weights is tensor-parallel: `gate` 384×5120, `shared_experts.w1/w3` 2304×5120 and
`hc_ffn_fn` 24×20480 are all below the 32M-element TP threshold):

```
expand_prepare(ffn)            # or expand + prepare(ffn) without WW_FUSE_RESIDUAL
router GEMM (gate.weight)
ds_moe_route_topk              # into an arena buffer instead of the descriptor storage
router read-back start         # pinned D2H + cudaEventRecordExternal node
shared expert w1, w3, SwiGLU, w2
```

That is about 20 launches and 8 Rust helper calls (each with `format!` plus `HashMap` lookups) per
layer, about 800 launches per step, replaced by 40 `cudaGraphLaunch` calls plus one D2D copy per
layer (the attention output into the fixed input). Everything else stays eager, including the
per-layer route read-back.

Pieces:

- `native/decode_graph.cu`: `ds_dg_capture_begin/end` point this thread's `ds_capture_streams[device]`
  at a private stream and record with `cudaStreamCaptureModeThreadLocal`, so any synchronous or
  allocating call made inside the segment fails the capture instead of being baked in (the
  fallback then runs eagerly).
  - Strict mode (`WW_DECODE_GRAPH_STRICT`, default 1) makes the capture stream a *blocking*
    stream. A launch that bypasses `ds_stream()` and lands on the legacy stream then fails with
    `cudaErrorStreamCaptureImplicit` instead of running once at capture time and being missing from
    every replay. Node counts cannot detect that, because it is missing equally from every bucket.
    This assumes no other host thread enqueues legacy-stream work on the device during the
    recording.
  - The stream is created unregistered (not `ds_create_stream`). It never runs work, so the
    allocator's lifetime fences need not join it, and recording no longer holds the non-reentrant
    lifetime mutex while Rust host code runs.
  - `ds_dg_capture_end` clears only capture-related errors (`cudaErrorStreamCapture*`,
    `cudaErrorCapturedEvent`), so an unrelated pending error still reaches its owner.
  - `ds_dg_launch` replays into the legacy stream, so the graph is ordered with the surrounding
    eager work like the kernels it replaces.
  - Also stream-ordered copy/zero helpers and the scratch epoch.
- `native/dense.cu`: `ds_dense_scratch_epoch()` is bumped whenever a projection `Context` buffer is
  reallocated (an address a graph may hold).
- `native/moe.cu` `ds_moe_router_start`: inside a capture the ready event is recorded with
  `cudaEventRecordExternal`, so the host can wait on it after a replay. Outside a capture, behaviour
  is unchanged.
- `src/runtime.rs`: `Dev` gains a `borrowed` flag (views into the arena are neither pooled nor freed);
  `Runtime::buffer` bump-allocates from the arena while `graph_cursor` is set; `vector_ptr` never
  places a newly cached vector in the arena. While a recording is open (`decode_graph::capturing()`,
  a thread-local flag), the host entry points that would reach the allocator fail *before any
  native call*: pool allocation, weight upload (`linear_dev`), memory reservation
  (`MoeCache::reserve_storage`) and expert acquire. That fails the capture and the segment runs
  eagerly. A pooled `Dev` dropped during a recording is parked and returned to its pool afterwards
  (`release_capture_drops`). `Runtime::drop` destroys the graphs first, before the dense contexts
  and the expert cache (router read-back buffer and event) they reference.
- `src/decode_graph.rs`: flag and bucket policy, a per-device arena, the per-(device, layer, bucket,
  verification) slot state machine, the `FfnEntry` hand-off to `moe::forward`, and the counters.
  - Lifecycle: first sighting is an eager warm-up; the second records and launches; later ones
    replay.
  - A fingerprint mismatch, before a replay or during a recording, drops the graph and recaptures
    (`stale`; it does not count as a failed attempt).
  - A node count different from the first recording is discarded and the key stays eager
    (`node_mismatch`).
  - Three failed recordings leave the key eager for the process.
  - Inputs outside the arena (arena unavailable, wrong shape, bucket too large for the scratch, so
    the cursor can never run out halfway) run the original eager FFN entry (`input_mismatch`)
    instead of failing the step.
  - An executable graph is never leaked on an error path: the fingerprint is taken before the slot
    leaves the map, and launch failures destroy the graph.
  - `WW_DECODE_GRAPH_MAX` counts executable graphs only.
- `src/batch.rs` `forward_layers`: a step is eligible when it is not prefill, not a decoder skip,
  not bounded replay, has no Engram prefetch channel and no BF16 streams, is a verification step
  (or a single row), and the MoE takes the resident path (`moe::decode_graph_eligible`). The fused
  residual is supported. A single home (`WW_HOME`, or `WW_HOMES=2` with every session on one home)
  goes through `forward_layers` and is eligible (untested). Two-home steps never reach this code. For such
  a step `h` and `mix` are adopted into the arena at layer 0 and again after the layer-20 move, and
  the FFN entry runs through `decode_graph::ffn_entry`.
- `src/moe.rs`: `graph_ffn_segment` (the recorded sequence). `forward` takes the entry's logits
  instead of re-running the router GEMM, and `forward_resident` takes the entry's packed routes and
  shared output instead of top-k, read-back start and shared expert. If the layer leaves the
  resident path, the entry is discarded (counted) and the eager path recomputes from the same
  logits.
- `/metrics` (JSON) gains `decode_graph` only when the flag is on:
  - `graph_replays`, `graph_captures`, `graphs` and `graph_nodes`
  - `real_rows` and `padded_rows`
  - `routes_verified` and `routes_mismatched`
  - `graph_fallbacks` by reason: `warmup`, `capture_failed`, `capture_disabled`, `stale`,
    `entry_unused`, `graph_limit`, `input_mismatch`, `node_mismatch`, `ineligible`, `rows_over_max`

  All counts are per layer segment (40 per step).
- `WW_DECODE_GRAPH_TRACE=1` logs each recording with its node count.
- `WW_DECODE_GRAPH_VERIFY=1` (debug) compares, on every replayed layer of the waiting resident
  path, the pinned route read-back released by the graph's external event with a synchronous copy
  of the routes. `routes_mismatched` must stay 0.
- `WW_DECODE_GRAPH_MAX` (default 2048) caps the executable graphs held.
- `benchmarks/harness/gen_override.py`/`override.yml` pass the six `WW_DECODE_GRAPH*` variables
  through (unset by default).

With the flag unset the binary behaves as before. Every new branch is gated on the flag, a
borrowed `Dev`, an active cursor or an active capture; `/metrics` omits the new field.

## 3. Memory

- **Arena** (prototype), per device, sized for the largest bucket R = 36:
  - `h`: R·4·5120 floats
  - `mix`: R·24
  - attention output: R·5120
  - segment scratch: R·16384 (the segment needs 15,269 per row plus alignment)
  - Total ≈ 1.51 M floats ≈ **6.1 MB per device, 12.1 MB in total**, taken once from the transient
    pool (`rt.buffer_on`, i.e. through `reserve_transient`). That is under one 12.7 MB expert slot
    for both GPUs together.
- **Executable graphs:** about 20 nodes each; at most (20 layers × ~17 buckets) ≈ 340 per device.
  Their device-side footprint is driver-managed and **unmeasured**. The validation run must
  sample free VRAM (the harness `vram_sampler`) and compare against the flag-off arm.
- **Full step** (target): fixed transient arenas per bucket replace the pool for everything inside
  the step. Rough upper bound per bucket at R = 36:
  - residual streams (2.9 MB)
  - attention per-session work buffers (index scores at 512k width dominate; reuse the existing
    `attention_scratch` workspace sized for the max bucket, not per bucket)
  - expert scratch at `max_rows = 216` (`ds_moe_run_resident`: 216 × (8·5120 + 2·2304) × 4 B ≈ 39 MB,
    already persistent today)
  - peer staging (already persistent)

  Buckets can share one arena because steps are serialized; only the largest bucket sets the size.
  The constraint "no reduction of expert-cache room" means the arena must fit inside the existing
  4 GiB headroom without growing it.

## 4. Correctness

- **Bit identity is expected** for the prototype: the same kernels with the same arguments in the same
  order. The only differences are buffer addresses and, when padding, extra rows in the same launches.
  Every kernel in the segment computes rows independently for a fixed kernel shape: hc kernels per
  row, stable_dot tile 4 (or the `WW_DOT_TILE` tile, which the bucket rule keeps fixed), mx_project
  tiles fixed by the bucket rule, split counts depending only on the weight shape (`mx_splits`),
  `mx_sum` element-wise, top-k one warp per token, SwiGLU element-wise. The route read-back copies the
  padded rows too, but the host reads only `batch` rows.
- Ordering: the arena's scratch is rewritten by the next layer's replay on the same device. All
  readers of the previous layer's outputs are on that device's legacy stream, or on the peer
  (staging copy, collect) behind `ds_moe_peer_end`, which makes the owner stream wait for the
  peer's `done` before the next layer is issued. Each device has its own arena, so the layer-20
  boundary is covered.
- The validation must still prove identity (§6). The kernels' per-row independence is reasoned
  from the code, not tested on a GPU.

## 5. Risks

- **`ds_stream()` is thread-local.** Capture covers only the recording thread. Any segment code
  that hands work to another thread, or switches device and launches there, would escape the
  capture: on the other device `ds_stream()` is the legacy stream, so the work runs once at capture
  time and is missing from replays. The prototype's segment is single-device and single-threaded.
  Strict mode catches legacy-stream use on the recording device. Comparing node counts across
  buckets does *not* catch it, because such a launch is missing from every bucket equally; a
  different count across recordings only catches nondeterministic segments (`node_mismatch`).
  For the full step, the peer's capture stream must be set and joined (fork/join) before any peer
  work, and strict mode must cover the peer as well.
- **Strict mode and other threads:** a blocking capture stream turns *any* legacy-stream launch on
  that device during the recording into an error, including one from another host thread. Today
  all CUDA work runs on the inference worker. If that changes (prompt threads, CPU-expert
  publishers), use `WW_DECODE_GRAPH_STRICT=0`.
- **Allocator lifetime mutex:** this was a possible deadlock in `fec0925`. The recording held
  `ds_lifetime_mutex` while Rust ran, and with `WW_FREE_ALL_DEVICES=1` a tracked free, evict or
  stream creation on the same thread would re-lock it. It is fixed twice over: the capture stream
  is unregistered so no lock is held, and the Rust allocate/reserve/upload/acquire entry points fail
  before any native call while recording.
- **Process-wide scratch epoch:** any dense-scratch growth on either device, including a larger
  prefill chunk, marks every graph stale. Each destroy synchronizes that device's legacy stream
  (`ds_dg_destroy`), so the next decode step pays up to ~40 host syncs and 40 recaptures. This
  settles once the largest prefill shape has run. It is acceptable for a prototype; a per-device
  epoch, or `cudaGraphExecUpdate` in place of destroy plus recapture, would remove it.
- **Launches that bypass `ds_stream()`:** `cub::DeviceTopK::MaxKeys` gets no stream
  (`native/attention_index.cuh:295`); `ds_copy_f32` D2D/D2H use a synchronous `cudaMemcpy`
  (`native/dense.cu:547`); `ds_copy_peer_bf16` calls `cudaStreamSynchronize(nullptr)`; the
  `cudaMemcpy2DAsync(..., nullptr)` calls in `native/parallel_dense.cu` are prefill-only. All of
  these are outside the prototype segment and must be fixed before attention can be captured.
- **cuBLAS/cub inside capture:** decode projections never reach cuBLAS (modes 4–7). The cuBLAS path
  (`native/dense.cu:759`) rebinds to `ds_stream()`, but capture also needs a fixed workspace
  (`cublasSetWorkspace`); CUB's temp storage is a pool buffer and must come from the arena.
- **Pinned-host reads:** `WW_GPU_EMBED=1` gathers from a mapped pinned table, and that is
  capturable (a kernel read). The pinned-ring H2D (`ds_pinned_h2d`) does a host `memcpy` into the
  ring at call time, so a replay would re-copy stale contents; it must never run inside a capture.
  Under ThreadLocal mode its `cudaEventSynchronize` fails the capture, which is the safety net.
  Graph memcpy nodes require pinned host memory; the router buffer is `cudaMallocHost`.
- **Router event:** an event recorded in a capture is only usable by graph-internal waits. The
  external-record flag makes the host wait valid after replay; `WW_DECODE_GRAPH_VERIFY=1` checks
  it. This is the one native behaviour change on the capture path. Graphs reference the event and
  the pinned buffer, so they are destroyed first at teardown (`Runtime::drop`).
- **Address stability:** dense `Context` scratch (epoch), router pinned buffer (pointer) and arena
  base are fingerprinted. Weights and cached vectors are never freed (`matrices`/`vectors` only grow).
  The expert-scratch and descriptor-storage growth paths are outside the segment. A future,
  larger segment must add each new captured resource (desc storage, slot tables, peer staging) to
  the fingerprint, or pre-size it.
- **LFU/eviction bookkeeping:** today it runs on the host between the route read-back and the builds.
  It stays eager in the prototype. For the full step it must become post-step accounting from a
  device route log (§2.1.3); expert slots must not be evicted while any captured graph that could
  reference them by slot-table lookup is queued (the slot table is read at run time, so only the
  slot memory's lifetime matters, the same as today).
- **Capture-time side effects:** a failed capture may have run host code (cache lookups) but no GPU
  work. The first sighting of every key runs eagerly so that weight uploads and scratch growth happen
  outside a capture; vector-cache misses inside a capture fail the capture and leave the cache
  unchanged.
- **Graph count:** buckets × layers × devices; exact 25–31-row buckets add 7 per layer. Capped by
  `WW_DECODE_GRAPH_MAX`.
- **The Xid 31 investigation (TODO item 2)** is open. Graph replays change launch timing, and any
  new CUDA error or Xid during validation must stop the run (release-trace image rules apply).

## 6. Measurement plan and GPU validation commands (for a later agent)

GPUs 1 and 2, 600 W per GPU, fixed CPU cap, one session, arms alternated A1 (flag off) / B (flag on) / A2 (flag off),
≥3 measured waves per arm, fresh isolated prefix tier per arm (the harness wipes `prefix-scratch` on
`server_up`), prime seconds reported separately from decode. No change to `WW_MOE_HEADROOM_MIB` or
the cache size: the arena is the only extra memory.

**Primary metric: per-layer phase time and step time, not aggregate tok/s.** The expected effect
is 0–3 % (§0), and aggregate tok/s varies ±8 % wave to wave at 400k × 6, so three waves cannot
resolve it. Run every arm with
`WW_PREFILL_TIMING=1 WW_DECODE_PHASE_WINDOW=200 WW_STEP_TIMING=1`:

- `WW_PREFILL_TIMING=1` turns on the `phase` split. Despite the name it accumulates decode layers
  too (`expand`, `residual`, `moe`, `router_wait`, `shared_expert`, `attention`, `acq_miss_sum`).
- `WW_DECODE_PHASE_WINDOW=200`, new on this branch and off by default, prints that split as a
  `prefill-timing decode-window steps=200 ...` log line every 200 decode steps. Without it,
  decode-only waves never flush the split.
- `WW_STEP_TIMING=1` gives draft / forward / finish per decode step.

Compare `expand` + `moe` + `router_wait` per window (divide by 40 × steps for per-layer) and step
`forward` time between arms, plus nsys `res_wait` and kernel gaps from `profile.sh`. Aggregate
tok/s is the consistency check only.

**Hang watchdog** (required while the flag is on): a capture bug can stall the worker. Run this
beside every B arm; it polls every 60 s and, after three polls without a new decode step while
requests are active, dumps host stacks and stops the container:

```sh
KEY=$(grep -E '^(LITELLM_MASTER_KEY|DSV41_API_KEY)=' ~/llm/models/.env | head -1 | cut -d= -f2-)
last=-1; still=0
while sleep 60; do
  m=$(curl -s -m 10 -H "Authorization: Bearer $KEY" http://127.0.0.1:8001/metrics) || continue
  steps=$(echo "$m" | python3 -c 'import json,sys; print(json.load(sys.stdin)["batch_steps"])')
  active=$(echo "$m" | python3 -c 'import json,sys; print(json.load(sys.stdin)["active"])')
  if [ "$active" -gt 0 ] && [ "$steps" = "$last" ]; then still=$((still+1)); else still=0; fi
  last=$steps
  if [ $still -ge 3 ]; then
    pid=$(docker inspect -f '{{.State.Pid}}' dsv41-flash-exl3)
    sudo eu-stack -p "$pid" > out/hang-$(date +%s).stacks 2>&1   # or: sudo gdb -p "$pid" -batch -ex 'thread apply all bt'
    docker stop -t 30 dsv41-flash-exl3; break
  fi
done
```

The host-stack step needs root; run it as a `! sudo` step if the agent cannot.

Build the image from this branch (CPU build is already verified):

```sh
cd /tmp/ds4-decode-graphs            # or a fresh worktree of experiment/decode-step-graphs
git log --oneline -1                 # record the commit
nice -n 19 env CARGO_BUILD_JOBS=6 CUDA_HOME=/usr/local/cuda \
  WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
  cargo build --release --locked --features recipe-prefill,flashinfer-prefill
docker build --label "org.opencontainers.image.revision=$(git rev-parse --short HEAD)" \
  -t ds4-flash-rs:decode-graph-$(git rev-parse --short HEAD) .
export WW_IMAGE=ds4-flash-rs:decode-graph-$(git rev-parse --short HEAD)
cd benchmarks/harness
```

1. **Smoke and correctness first** (short, stop on any error or Xid):
   ```sh
   KEEP=1 CLIENTS="1 6" WAVES=3 VARY=7 env -u SHELLOPTS bash decode.sh dg-smoke WW_DECODE_GRAPH=1 WW_DECODE_GRAPH_TRACE=1
   curl -s -H "Authorization: Bearer $(grep -E '^(LITELLM_MASTER_KEY|DSV41_API_KEY)=' ~/llm/models/.env | head -1 | cut -d= -f2-)" \
     http://127.0.0.1:8001/metrics | python3 -m json.tool | sed -n '/decode_graph/,/}/p'
   docker logs dsv41-flash-exl3 2>&1 | grep -E 'decode-graph capture|decode graph capture failed' | sort | uniq -c | head -50
   ```
   Expect `graph_replays` ≫ `graph_captures`, `capture_failed` = 0, `node_mismatch` = 0,
   `input_mismatch` = 0, `stale` near 0 after warm-up, and every trace line showing `graph_nodes`.
   Then a one-off router-event check: rerun C1/C6 with `WW_DECODE_GRAPH_VERIFY=1` and confirm
   `routes_verified` > 0 and `routes_mismatched` = 0. The verify run is slower by design; do not time
   it. Then the identity check: run the same
   command with the flag off (`WW_DECODE_GRAPH=0`) and compare the per-prompt hashes from
   `edit_scaling.py` (`*_sha256` in `out/dg-smoke-c1.jsonl` versus the flag-off file). C1 must
   match exactly. C6 hash sets must match as well as A1 matches A2.
   Also run `WW_DECODE_GRAPH_BUCKETS=36` (maximum padding) at C1 and compare hashes; this checks the
   row-independence claim directly.
2. **400k × 6 essays** (the target regime), A/B/A:
   ```sh
   WORDS=127000 CLIENTS=6 WAVES=3 env -u SHELLOPTS bash long_ctx.sh dg-A1-400k WW_DECODE_GRAPH=0
   WORDS=127000 CLIENTS=6 WAVES=3 KEEP=1 env -u SHELLOPTS bash long_ctx.sh dg-B-400k WW_DECODE_GRAPH=1
   # before stopping B: fetch /metrics as above and save it next to the jsonl
   WORDS=127000 CLIENTS=6 WAVES=3 env -u SHELLOPTS bash long_ctx.sh dg-A2-400k WW_DECODE_GRAPH=0
   ```
   Add `WW_PREFILL_TIMING=1 WW_DECODE_PHASE_WINDOW=200 WW_STEP_TIMING=1` to all three arms and run the watchdog beside B.
   Primary: per-layer phase and step `forward` times (B against the mean of A1 and A2, against the
   A1–A2 spread). Checks: aggregate tok/s, `content_sha256` per request across arms, `xids=0`,
   `request_errors=0`, and prime seconds (prefill must be unaffected: it is ineligible). Also
   record misses per step (`acq_miss_sum` per decode window), which feeds the stage D decision.
3. **25k C6** (must hold 529–591 tok/s):
   ```sh
   CLIENTS="6" WAVES=5 VARY=7 env -u SHELLOPTS bash decode.sh dg-A1-25k WW_DECODE_GRAPH=0
   CLIENTS="6" WAVES=5 VARY=7 env -u SHELLOPTS bash decode.sh dg-B-25k WW_DECODE_GRAPH=1
   CLIENTS="6" WAVES=5 VARY=7 env -u SHELLOPTS bash decode.sh dg-A2-25k WW_DECODE_GRAPH=0
   ```
4. **400k needle gate** with the flag on, plus the `.vram` samples of both arms (graph memory):
   ```sh
   env -u SHELLOPTS bash quality.sh dg-B-quality WW_DECODE_GRAPH=1   # needles at 100k/400k; GSM8K/HumanEval if the probe is configured
   ```
5. Optional: `profile.sh dg-B WW_DECODE_GRAPH=1` to confirm launch gaps shrink in the FFN-entry
   region (`res_wait` should not grow).

6. Repeat item 2 on the 404k **coding** fixture (`tools/long_decode.py --histories ... --clients 6
   --output 768 --rounds 6`, TODO item 1.1) to measure misses per step where production runs.

Record results in `benchmarks/experiment-ledger.md` as a new round. Keep the flag default off unless
B shortens the per-layer phase/step time beyond the A1/A2 spread at 400k and holds 25k.

## 7. What remains for a full-step graph (in order) and effort

| Stage | Work | Estimate |
|---|---|---|
| A (done here, needs GPU validation) | FFN-entry segment per layer | 0.5–1 day validation |
| B | Post-MoE + next-layer attention head segment: `ds_moe_finish`, `expand_prepare(attn)`, `wq_a`, normalize, `wkv`; `wq_b`/`wo_b` through `ds_tp_project` need multi-device capture (peer capture stream + fork/join) | 1 week |
| C | Attention body: device-side per-session descriptors (extend grouped attention's `FastTok`), pos/width/window slot read from device buffers, grids bounded by bucket max width, indexer width on the device, `DeviceTopK` on `ds_stream()` with arena temp storage, compressor pair completion and window wrap via conditional graph nodes or always-run kernels with device predicates, fixed buffers for freqs. Kernel changes, so bit identity must be re-proved | 1–2 weeks (highest risk) |
| D | Expert dispatch in the graph: nowait-style build with `skip_missing`, padded launches, `collect_dev_n`, device route log + post-step LFU, descriptor/peer storage pre-sized and fingerprinted, **plus the miss path** (per-layer middle option, or in-graph cold reads; §0) | 1–2 weeks (miss path alone 1–2 weeks) |
| E | Layer-20 move (`ds_copy_peer_f32_async` in the graph), Engram (host gather before launch + fixed-buffer H2D, apply in the graph), embedding ids and `initial_mix` from fixed buffers, readout/head/feature capture in the graph; then one multi-device graph per bucket with legacy-stream fences | 3–5 days |
| F | Validation: identity, 400k/25k A/B/A on phase times, needle gate, Xid soak | 3–5 days, gated by the open Xid 31 work (TODO item 2) |

Honest total: **about 4–8 weeks** for a full-step backbone graph. Stage C and stage D's miss path
are 1–2 weeks each, and GPU validation waits on the Xid investigation. (The first version of this
note said 2–3 weeks; its table summed to 10.5–18.5 working days and understated C and D.) The
drafter's three host-synchronised MTP stages are out of scope: they keep their own host-router
MoE and would need the same treatment separately.

## 8. Recommendation

1. Smoke-test the prototype on a GPU (§6 items 1–3 with phase timing, the verify run and the
   watchdog) as a correctness and infrastructure check, not for speed.
2. **Build the routing-free attention + dense segment next (stages B–C).** Two-home decode (TODO
   item 1.4) needs exactly that segment replayed per home, and it has no miss problem. It is the
   part worth building regardless of how the miss question resolves.
3. **Defer stage D's miss policy** until misses per step are measured on the 404k coding fixture
   (TODO item 1.1, §6 item 6). Production is coding and the pinned set is code-tuned, so coding
   steps may be mostly miss-free, which makes the simple step-level fallback (a) viable there. On
   prose, only the per-layer middle option (§0) replays a meaningful share of layers.
