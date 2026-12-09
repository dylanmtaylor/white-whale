<!-- status: rejected
conclusion: Decode graphs stage B/C (`WW_DECODE_GRAPH=2`, lever F9); not live.
link: ../../benchmarks/reports/f9-graph-stage-bc-20261206.md
-->
# Decode graphs, stage B/C: the routing-free attention + dense segment per layer (`WW_DECODE_GRAPH=2`, 2026-12-06)

Lever F9 of [the E0 re-ranking](../../benchmarks/reports/e0-r68c-c1-20261205.md) (§C), aimed at the single-client gap:
at C1 404k native takes **26.7 ms per step** against vLLM's **18.6 ms** with full decode graphs (§B), about
0.2 ms per layer of launch and host latency across 40 layers. Predecessor: the stage A prototype and design
[`decode-step-graphs-2026-12-05.md`](decode-step-graphs-2026-12-05.md) (`WW_DECODE_GRAPH=1`, branch
`experiment/decode-step-graphs`, `3c82c64`).

**Status.** Branch `experiment/decode-graph-stage-bc` (from `main` `15e797b`, `main` `de0b787` merged in `8e37136`).
The prototype is ported onto main (commit "Port the decode-step graph prototype"), and stage B/C is implemented behind
`WW_DECODE_GRAPH=2`. `WW_DECODE_GRAPH` unset or `0` keeps the production path unchanged. `=1` is the prototype,
with the same segment and state machine as `3c82c64`.

**Measured on the GPUs 2026-12-06 (01:51–02:57 PST): correct, not promoted, merged default-off**
([report](../../benchmarks/reports/f9-graph-stage-bc-20261206.md)).

- **The driver accepts the multi-device captures** (head 19 nodes, tail 37 nodes on both GPUs). Identity holds in
  every boot (prime, C6 and C1 404k coding, 25k C6), with `VERIFY=1` (45,440 route read-backs, 0 mismatches), with
  maximum padding (`WW_DECODE_GRAPH_BUCKETS=31,36`), with the injected capture failure (`capture_failed` = 1, then
  normal replays) and with arena poison (391,740 checks, clean). No fault, no hang, Xid 17 → 17.
- **The §7 gating measurement says the low end applies:** at C1 404k both GPUs are idle only 1.14 ms per step inside
  the segments `=2` captures (C6: 0.76 ms); the host waits 9.2 ms per C1 step in `res_wait`.
- **A/B/A (C / G / C):** C1 404k 220.2 / **223.3** / 220.6 tok/s, step 26.59 / **26.23** / 26.54 ms (−0.33 ms,
  +1.3 %, with every C1 step fully replayed on all 40 layers); C6 341.6 / 345.4 / 341.6; 25k 526.6 / 525.6 / 524.8.
  Fills fail (C1 ×1.16, coding ×1.05), and the C1 free-VRAM floor is 200–270 MiB below the controls.
- **Conclusion:** launch and host overhead of the attention + dense segment is not on the C1 critical path; the C1
  step is paced by GPU work and the owner/peer dependency chain. B2 (one graph per layer) and fence trimming cannot
  recover more than the measured ~0.3 ms plus the remaining ~1 ms of both-idle time.

Summary:

- **What `=2` captures.** Per (device, layer, row bucket) there are two graphs.
  - The **head**: `wq_a`, `q_norm`, the tensor-parallel `wq_b` (nodes on both GPUs), `wkv`, `kv_norm`, the grouped
    query rotation and the window packing.
  - The **tail**: grouped sparse attention, window-ring writes, output rotation, `wo_a`, the tensor-parallel
    `wo_b`, then the stage A FFN entry (expand and FFN prepare, router GEMM, top-k, route read-back start, shared
    expert).
- **What stays eager between them** is the per-session body:
  - the compressor on layers 2/8/14/20;
  - the index selection on layers 2/8/14/20/24/28/32/36;
  - descriptor collection and window bookkeeping (host only);
  - one ~3.5 KB table upload per layer.
- **How positions reach the graphs.** Per-session values become data in fixed device tables:
  - the rotary rows (one upload per device per step);
  - the attention descriptors (`FastTok`: positions, window spans, ring, pick and cache pointers);
  - the window-ring (destination, source) pairs.

  With those, one tail graph per (device, layer, bucket, descriptor column count) serves any position. The column
  count is 640 on every compressed layer once a session passes 1,024 tokens, and 128 on layers 0–1.
- **The indexer and compressor keep host-side geometry** (§2.3). Their grids, tile split, sort strategy and CUB
  `DeviceTopK` sizes follow each session's context length, and the compressor's row count follows the pair
  parity. Device-side geometry for them exceeds the ~300-line bound (§2.4), so `=2` captures everything up to
  and after them. §8 lists exactly what remains.
- **Expected value (§7, an estimate, not measured).**
  - C1 404k: 2–6 ms per step (26.7 → about 21–25 ms), gated by one `=0` nsys measurement (§7).
  - C6 404k: 0–3 ms of ~71 ms. That step is GPU-paced: the host already waits 33.9 ms per step in `res_wait`.
    C6 steps above 36 rows fall back to eager.

## 1. The per-layer sequence today (resident decode, production flags)

**Configuration**: `benchmarks/harness/production.env`. The flags that shape this path:

- residual and attention grouping: `WW_FUSE_RESIDUAL=1`, `WW_GROUP_ATTN/ROT/WIN=1`, `WW_FAST_ATTN=1`;
- index and compressor: `WW_GPU_INDEX=1`, `WW_DECODE_INDEX_MMA=1` (score mode 2), `WW_BATCH_TOPK=1`,
  `WW_DECODE_DEVICE_PAIRS=1`, `WW_GPU_COMPRESS=1`;
- tensor-parallel projections: `WW_TP_DENSE=1` (the decode TP projection never uses the BF16 wire, which is for
  prompts > 128 rows only);
- `WW_FUSED_GEMV` unset, so an MXFP8 projection is three launches: `prepare`, `mx_project`, `mx_sum`;
- MoE and arena: `WW_GPU_DISPATCH=1`, `WW_GPU_SLOT_TABLE=1`, `WW_DECODE_ARENA=2`.

Line numbers refer to this branch. Ops are API calls on the engine thread: launches, async copies, event
records/waits. Counts are approximate; the C1 step was never profiled (the E0 report says so).

**Class** (the meaning of the last column in the tables below):

- **C**: capturable as-is (kernels and async copies on `ds_stream()`, shapes fixed by the row count).
- **F**: capturable once its buffers are fixed (stable addresses across replays).
- **V**: varies per step. What varies is named.

### 1.1 Step prologue (once per step)

| # | Operation | Where | Ops | Class | `=2` |
|---|---|---|---:|---|---|
| P1 | Embedding: id upload (pinned ring) + gather | `src/batch.rs:736`, `src/residual.rs:210` | 2 | V (token ids) | eager |
| P2 | `initial_mix` upload | `src/batch.rs:737`, `src/residual.rs:339` | 1 | F | eager |
| P3 | `h`/`mix` into the fixed arena (`adopt`: D2D + pad zero) | `src/batch.rs:759` | 3–4 | F | eager (new copies) |
| P4 | Rotary tables of the step's rows, plain and compressed base (`step_tables`) | `src/decode_graph.rs` `step_tables` | 1 per device | V (positions) → data | eager upload, read by the graphs |

### 1.2 Per layer, from the residual input to the router output

The eager attention is `attention::forward_group` (`src/attention.rs:2327`). Single-session decode goes through
the same function (`attend` → `forward_dev`, `src/batch.rs:73`).

| # | Operation | Where | Ops (owner + peer) | Class | `=2` |
|---|---|---|---:|---|---|
| L1 | Layer 20 only: `move_activation` of `h` and `mix` (a blocking D2H + H2D), then `adopt` on GPU 2 | `src/batch.rs:789–794` | 4–6 + 2 host syncs | V (host round trip) | eager |
| L2 | Layers 1 and 14: Engram apply. `ds_engram_unpack` is a synchronous pageable `cudaMemcpy`, followed by the `wkv` projection and apply | `src/batch.rs:812`, `src/engram.rs:106` | ~6 + 1 sync | V (host-gathered rows) | eager |
| L3 | Layers 37–39: drafter feature capture | `src/batch.rs:821` | 1 | C | eager |
| L4 | Attention input. Normally the fused `prepared` from the previous layer's `expand_prepare(attn)`; `prepare(attn)` eagerly on layers 0, 1, 14, 20 | `src/batch.rs:826` | 0 / ~4 | C | eager, then **one D2D into the fixed `x`** |
| L5 | `wq_a` (MXFP8, 3) + `q_norm` (1) | `src/attention.rs:2340, 2361` | 4 | C | **head graph** |
| L6 | `wq_b`, tensor-parallel (`ds_tp_project`). Owner: event record, peer copy on the peer transfer stream, owner half (3), wait, interleave. Peer: wait, half (3), done event | `src/attention.rs:2414`, `native/parallel_dense.cu` `ds_tp_project` | ~16 | F (TP staging, fingerprinted by `staging_epoch`) + needs the peer joined into the capture | **head graph** (multi-device) |
| L7 | `wkv` (3) + `kv_norm` (1) | `src/attention.rs:2420` | 4 | C | **head graph** |
| L8 | `o` buffer; rotary rows uploaded **per layer** (`rt.to_device(&host)`) | `src/attention.rs:2430, 2458` | 1 | V (positions) → fixed table | head (`o` from the head region); the table is uploaded once per step (P4) |
| L9 | Grouped query rotation + window packing (`ds4_attn_transform` ×2) | `src/attention.rs:2473, 2490` | 2 | F (freqs) | **head graph** |
| L10 | Per session `apply_span` (`src/attention.rs:3532`): `device_freqs` (uploads when the position changes, i.e. once per step per device and base), `x`/`qr` slices (pool + D2D) on compressor/index layers, window checks, ring `on()`, sink pointer, `FastTok` collection (host) | `src/attention.rs:3568–3960` | 0–3 per session | V (pos, width, window slot, picks/cache pointers) → data | eager body; slices become **views** of the fixed `x`/`qr` (no copy) |
| L11 | Compressor (layers 2/8/14 ratio 2, layer 20 ratio 1): `compressor.wkv` + `wgate` (3+3), `pool_pairs_split` (1; the pair count depends on position parity and rows), `append_resident`: normalize, `indexer.wk` (3), normalize, **per-call rotary upload**, 2 transforms, `prepare_tail` (may regrow the session's compressed cache), pack | `src/attention.rs:3692` → `1494`, `1606`, `1681` | ~16 per session | **V**: row count `n = (carry + rows) / 2` follows parity; append growth is a `cudaMalloc` + copy | eager body |
| L12 | Index selection (layers 2/8/14/20 and 24/28/32/36), `select` (`src/attention.rs:1794`) → `device_select` (`:2057`). Steps: picks `writable` (grows with `n × 512`); `indexer.wq_b` (3) and `weights_proj` (3); query rotation (1); workspace `rt.buffer`; tiles of `2,097,152 / width` rows; per tile `ds4_attn_index_select` (`native/attention.cu:877`): `index_ids` (grid `width/256 × rows`, `pos` by value), `score_mma_keys` (grid `width/slots × rows`), `rank_positions`. The selection then depends on the tile shape: one CUB `DeviceTopK` per row when `wide_index_sort` (`width ≥ 8192` and `rows ≤ 2` or `width ≥ rows × 8192`: layer 20 at 404k, ratio-2 sources at low row counts); tiled `select_tile` ×2 with `WW_BATCH_TOPK` (filtered layers 24–36, width 16,384); otherwise a segmented radix sort. Then `chronological_ids`; layer 20 adds `rank_blocks` and a second selection over `width/8` blocks with keep 2048 | as listed; `native/attention_index.cuh:62` (`wide_index_sort`), `:68` (`use_tiled_selection`), `:299` (`DeviceTopK`) | ~12–40 per session | **V**: width (= visible compressed rows, +rows/ratio per step) sets every grid, the tile split, the sort strategy, CUB's `num_items` and temp bytes; `pos` by value | eager body |
| L13 | Grouped attention: descriptors uploaded (`rt.to_device`), workspace `scratch()` (grow-only), `ds4_attn_sparse_fast_group` (4 kernels; grid `cols × total`, `cols` = max over sessions of `span + width` rounded to 64) | `src/attention.rs:2562–2575` | 1 + 4 | F (workspace fingerprinted) + V (descriptors → table; `cols` → key) | descriptors in the **per-layer table upload**; kernels in the **tail graph** |
| L14 | `finish_span` per session: window epoch/`next_pos`, ring sizing (no launch once sized), (ring slot, packed row) pairs; pairs upload + `window_rows` | `src/attention.rs:3444`, `:2581–2601` | 1 + 1 | V (ring slots by position, ring wrap) → table | bookkeeping in the body; pairs in the **table**, kernel in the **tail graph** |
| L15 | Grouped output rotation + FP8 QDQ | `src/attention.rs:2620` | 1 | F (freqs) | **tail graph** |
| L16 | `wo_a` (8 groups, MXFP8, 3) + `wo_b` tensor-parallel (~16) | `src/attention.rs:2625–2627` | ~19 | F + peer join | **tail graph** (multi-device) |
| L17 | `expand_prepare(ffn)` (fused: expand+prepare kernel, hc projection, mix update) | `src/batch.rs:919`, `src/residual.rs:412` | ~4 | C | **tail graph** (stage A segment) |
| L18 | Router GEMM `gate.weight` | `src/moe.rs:6092` (`graph_ffn_segment`: `:5052`) | 2–3 | C | **tail graph** |
| L19 | GPU top-k, read-back start (pinned D2H + event; inside a capture the event is an external record node, `native/moe.cu:1341`) | `src/moe.rs:3695–3708` | 3 | C | **tail graph** |
| L20 | Shared expert w1, w3, SwiGLU, w2 | `src/moe.rs:3710` → `:5017` | ~10 | C | **tail graph** |
| L21 | `PeerWork::begin`, peer routes/stage, **route read-back wait** (`router.scores` → `cudaEventSynchronize`, the per-layer host wait), acquisition, builds, experts, collect, finish | `src/moe.rs:3718–`, `:3849` | ~40–60 | routing-dependent (stage D) | eager |
| L22 | `expand_prepare(attn)` for the next layer | `src/batch.rs:991` | ~4 | C (routing-free given L21) | eager (stage D boundary) |

Owner-device ops per non-index layer from L5 to L20: about 73 eager (27 head, 46 attention tail + FFN entry). Under
`=2` they become ≈ 25 runtime calls: the `x` D2D, two `ds_dg_launch_peer` calls (each ≈ 10 runtime calls plus 4
`ds_stream()` device lookups: event record/wait on both legacy streams, three `cudaSetDevice`, the launch) and the
table upload (≈ 3: device set, pinned-ring slot wait/record, async copy).
Index and compressor layers keep their body (L11–L12) eager.

### 1.3 What varies per step and where it goes

| Varies | Today | `=2` |
|---|---|---|
| Row count (sessions × (1 + proposals)) | grids of every kernel | bucket key (vLLM sizes `1 2 4 6 8 12 16 24 32 36`; exact 25–31, never padding across the 32-row MXFP8 tile switch) |
| Verification vs single-row decode | `mx_tiles`, the TP `prefill` flag | key (`rt.verification`) |
| Each session's position → rotary angles | per-layer and per-session uploads | one table per device per step (padded with the last row) |
| Position → window slot, ring wrap, `span`/`decode`, window position for the layer-local switch (`FIRST_LOCAL_DECODER = 21`) | scalars in `FastTok`, host-built pairs | per-layer descriptor/pair table (data) |
| Session context → pick width, compressed-cache and pick pointers (the cache regrows; the picks buffer regrows) | `FastTok` fields | table (data) |
| Max `span + width` over sessions → attention `cols` | kernel grid | tail key (640 or 128 at long context; other values below 1,024 tokens) |
| Index width, tile split, sort strategy, CUB sizes; `pos` by value in `index_ids`/`rank_blocks` | host-side geometry | **eager** (§2.3) |
| Compressor pair count/parity, append growth | host-side | **eager** (§2.3) |
| Routed experts, misses | host acquisition after the read-back | eager (stage D) |

## 2. Design

### 2.1 Segments and keys

Per backbone layer of an eligible step:

```
x (prepared input) ──D2D──▶ fixed x
head graph   (device, layer, bucket, verification, Head)
   wq_a, q_norm, wq_b[TP], wkv, kv_norm, rotate q, pack window rows  → fixed qr, q, kv, o, packed
eager body   per session: apply_span (compressor, index select, FastTok) ; finish_span (pairs)
             → table [FastTok × bucket | pairs × bucket] ──H2D──▶ fixed table
tail graph   (device, layer, bucket, verification, Tail{cols})
   sparse_fast_group(table, bucket, cols), window_rows(table pairs, bucket), rotate o,
   wo_a, wo_b[TP], expand_prepare(ffn), router GEMM, top-k, read-back start (external event), shared expert
moe::forward picks up logits/routes/shared output (stage A hand-off), waits on the read-back event as today
```

**Padding.** Padded rows (`rows..bucket`) take one descriptor each: a copy of the last real descriptor (finite reads)
with their own `q`/`out` rows. Their window pair writes into a fixed 1 KiB dummy ring row. Every kernel is
row-independent for a fixed shape (stage A §4 argued this for the dense kernels and the bucket rule; the grouped
attention and transform kernels index by `blockIdx` = token). Real rows therefore compute exactly what the eager
path computes. Identity has to be proved on the GPU (§9).

**Eligibility** (step level; `Ineligible` × 40 otherwise): stage A's rules plus `attention::graph_eligible`:

- grouped attention, rotations and window writes, fast attention, GPU index, no `WW_DECODE_TP`;
- every session at position ≥ 64 and without a replay window.

These are exactly the conditions under which `forward_group` takes the grouped `rotations` + `collect` route for
every span.

### 2.2 Device-side tables (implemented)

- **Rotary table.** `[plain base × R rows | compressed base × R rows]` of `ROPE = 64` floats per row, R = the
  largest bucket. It is built on the host from the same `rotary_freqs` and uploaded once per step per device
  (`step_tables`, `attention::graph_freqs`). The head reads `freqs + (compressed ? R·64 : 0)`, and so does the
  tail's output rotation.
- **Descriptor/pair table.** `[FastTok × R | (ring slot ptr, packed row ptr) × R]`, 24 words per row, 3,456 bytes at
  R = 36. It is built by the eager body and uploaded once per layer with the existing pinned-ring path. That is one
  `cudaMemcpyAsync` on the legacy stream, ordered after the previous layer's tail replay that read the table.
  `ds4_attn_sparse_fast_group` and `ds4_attn_window_rows` already take their per-token data from device memory, so
  no kernel source changes were needed.

### 2.3 Why the indexer and compressor stay eager

- **Index selection (L12).** `width` grows by `rows / ratio` every step, and from it:
  - every grid (`index_ids`, `score_mma_keys`, `rank_positions`, `rank_blocks`);
  - the tile split (`2,097,152 / width` rows per tile: at 404k, 5 rows per tile for layer 20 and 10 for the
    ratio-2 sources);
  - the selection strategy (`wide_index_sort` / `use_tiled_selection`);
  - CUB `DeviceTopK`'s `num_items`, internal launch configuration and temp-storage size, all chosen on the host;
  - `pos` itself is passed by value to `index_ids` and `rank_blocks`.

  The workspace is an arena-v2 slice (a fixed region would be needed), and the picks buffer regrows with
  `n × 512`.
- **Compressor (L11).** The appended row count depends on the pair parity carried across steps. The append may
  regrow the session's compressed cache (`prepare_tail`, a `cudaMalloc` + copy). Its rotary rows are uploaded per
  call.

### 2.4 Options for capturing them, with costs

1. **Per-width buckets (C1 and small C), ~400–500 lines, 3–4 days + GPU exactness.**
   - Pad each source's width up to a multiple of 8,192 (ratio 1: a new bucket every ~8k tokens, i.e. every ~1,400
     C1 steps; ratio 2: every ~16k tokens). Pass the visible length per row from a device table: `index_ids` and
     `rank_blocks` read `pos` from memory.
   - Masked columns already rank 0 and sort last (`index_order` never yields 0 for a valid id), so top-512 is
     unchanged. Padding costs ≤ 2 % more scoring at 404k.
   - The tile split, sort strategy and CUB sizes are then fixed per (row bucket, width bucket). The index body
     becomes a third graph per index layer (after the eager compressor on layers 2/8/14/20, before the tail).
   - Also needed:
     - a fixed `DeviceTopK` workspace and picks buffer per device, fingerprinted;
     - clamping the padded width to the key buffer's capacity (the MMA scorer reads keys by id, but only ids < visible);
     - LRU eviction of graphs for old width buckets.
   - At C6 the key would be the tuple of every session's (rows, width bucket). Per-session verification lengths
     vary every step, so this does not replay at C6.
2. **Fixed-maximum grids with early exit (C6), 1–2 weeks.**
   - One grouped indexer launch over all rows, each row with its own key pointer and visible length from a table.
     Grids are sized for the maximum width (512k / ratio) and exit early per block.
   - CUB `DeviceTopK` cannot take per-row lengths from memory, so this needs a custom exact radix select (ties in
     position order). That is F7's kernel (one-pass radix select over the score tile), 3 days on its own.
   - Cost: at 404k the early-exit blocks are ~20 % idle launches (the grid sized for 512k).
3. **Compressor device counts, ~250 lines, 2–3 days.**
   - Always run the pooling and the `indexer.wk` projection over the maximum `(1 + rows) / 2` rows (row-independent;
     extra rows wasted). The pack kernel takes the real count from a device word, and the cache tail is pre-reserved
     one step ahead.
   - Needs verification-rollback tests (pending rows, `Verification::pending_dev`).

None of these is bounded by ~300 lines. `=2` therefore captures everything before and after them. On the 28 layers
without a compressor or index selection, the eager body launches nothing: the descriptors are pure host work. Those
layers are host-free between the two graphs, apart from the table upload.

### 2.5 Arena interaction (decode arena v2 stays production)

- **Fixed per-device storage, outside both decode arenas.** It is taken once through the pooled path
  (`rt.pooled_buffer`, `arena_bypass`), so it is never a v1/v2 slice, and held for the process. Layout per device,
  for R = 36:

  | Region | Size |
  |---|---|
  | `h` | R·4·5120 |
  | `mix` | R·24 |
  | `x` | R·5120 |
  | rotary | 2·R·64 |
  | table | R·24 |
  | dummy row | 256 |
  | head region | 67,584 per row: `qr` 1280, `q` 32768, `kv` 512, `o` 32768, `packed` 256 |
  | tail region | 28,581 per row: `wo_a` 8192, `wo_b` 5120, FFN-entry transients 15,269 |

  plus `h`/`mix` snapshots (R·4·5120 + R·24, used only before an eager in-region run of a segment that updates
  them in place, §4). That is **19.6 MiB per device** (head region 9.3 MiB, tail region 3.9 MiB, snapshots 2.8 MiB),
  held permanently (≈ 1.5 expert slots per GPU). A unit test checks the
  region sizes against every bucket.
- **Segments bump-allocate from their region** (`Runtime::graph_cursor`), so a replay sees the capture's
  addresses.
  - The head region holds the head outputs until the tail has consumed them.
  - The next layer's head rewrites them only after this layer's tail, in legacy-stream order.
  - The peer reads only TP staging.
- **The eager body runs with the cursor off.** Its index workspace, compressor transients and slices stay
  arena-v2 slices, as today.
- **The arena-v2 per-site proof still holds.** No graph reads or writes an arena slice: the graphs touch only
  fixed regions, session-owned rings/caches/picks, weights, cached vectors and TP staging. Replays run on the
  owner's legacy stream, and the two-device fence (§5) orders peer legacy work like the eager TP projection did.
  `WW_DECODE_GRAPH` is therefore not on the v2 allow-list (unlisted flags do not refuse v2).
- **Fingerprints** (any change drops the graph and recaptures; `stale`):
  - the process-wide dense-scratch epoch;
  - the TP staging epoch (new: `parallel_dense::staging_epoch`, bumped on every staging regrowth);
  - the arena base;
  - the router read-back buffer (FFN entry);
  - the **device address** of the grouped-attention workspace (tail). The workspace handle keeps its address when
    the buffer regrows, so the handle cannot be used.

### 2.6 Special layers

- **Layer 0.** `h`/`mix` are adopted into the arena after the embedding, and `prepare(attn)` runs eagerly. Layers
  0–1 have no compressed source: plain rotary base, `width = 0`, `cols = 128`.
- **Engram (layers 1, 14).** The gather is host-side after layers 0/13. The apply works in place on the arena
  `h` before the attention prepare, eagerly (its unpack is a synchronous pageable copy), so it is unaffected.
- **Layer 20.**
  - The blocking `move_activation` stays eager, then `h`/`mix` are adopted into GPU 2's arena. GPU 2 gets its own
    rotary upload on its first layer.
  - The tensor-parallel peer flips: GPU 1 becomes the peer.
  - Layer 20 is also the ratio-1 compressor and the candidate-block indexer, so its body is the heaviest.
- **Layer-local switch (layers ≥ 21).** `window_pos` is 0 for a replayed fresh window. It is a descriptor field, so
  it is data.
- **Last layer (39).** No special case: the MoE, expand, readout and head stay eager.
- **Drafter.** Out of scope: its MTP stages keep their host-routed MoE.
- **Two homes.** Steps with sessions on both homes run `forward_layers_lanes` and are never planned.

### 2.7 The hand-off to the host read-back

As in stage A, the tail's `ds_moe_router_start` records the read-back event as an **external event-record node**
(`cudaEventRecordExternal`). After the replay, `forward_resident` waits on that event exactly as today
(`router.scores`, `src/moe.rs:3849`), takes the graph's routes and shared output (`FfnEntry`), and starts the peer
staging behind the replay on the legacy stream. `WW_DECODE_GRAPH_VERIFY=1` compares the released read-back with a
synchronous copy on every replayed layer (`routes_verified` / `routes_mismatched`).

## 3. Multi-device capture (new in `=2`)

`wq_b` and `wo_b` are tensor-parallel, so the head and tail graphs have nodes on both GPUs.

- **Recording.**
  - `ds_dg_capture_begin_peer(device, peer)` points this thread's `ds_stream()` for *both* devices at private
    streams. Only the owner's stream begins capture.
  - The projection's copies do **not** use the Link's transfer streams while recording: those are registered with
    the allocator's lifetime tracker, whose all-stream fence (`join_readers`, `native/pool_lifetime.cuh`) records an
    event on every registered stream and would be illegal on a capturing stream if another thread freed memory.
    `ds_tp_project` takes this thread's two **unregistered side streams** instead (`ds_dg_side_stream`, created
    with the private streams before the capture begins). The side streams and the peer stream join the recording
    through the projection's own event waits (fork), and are joined back by the owner waiting on the peer's
    done/output events.
  - An unjoined stream fails `EndCapture` (`cudaErrorStreamCaptureUnjoined`), and the segment runs eagerly.
  - After every recording, successful or not, `ds_dg_streams_capturing` checks `cudaStreamIsCapturing` on both
    private streams, both side streams and every live TP transfer stream. If any is still capturing, `=2` is
    disabled for the process (logged; `/metrics` `disabled: true`; every later segment runs eagerly as
    `capture_disabled`, and held graphs are destroyed), because eager work on such a stream would be captured or
    fail.
  - `WW_DECODE_GRAPH_INJECT_FAIL=1` (smoke test): the first head recording launches an empty kernel on the legacy
    stream right after `wq_b`, once the peer has joined. With strict recording this invalidates a multi-device
    capture, so the failed-capture path, the eager rerun and the stream check run once (`capture_failed` = 1,
    `disabled` must stay false).
  - Inside a recording, the TP projection's `cudaMemcpyPeerAsync` calls become `cudaMemcpyAsync(…, Default)` (UVA
    memcpy nodes, same bytes; `tp_peer_copy`). Outside a recording they are unchanged.
- **Replay: `ds_dg_launch_peer`.**
  - Before the launch, the owner's legacy stream waits for an event recorded on the peer's legacy stream. The
    graph's peer nodes are ordered only after its own owner nodes, and this keeps them behind earlier peer work.
  - After the launch, the peer's legacy stream waits for an event recorded behind the replay on the owner. The
    replay's last owner node joins all its peer nodes.

  So the replay is ordered exactly like the eager projection's use of both legacy streams. Cost per replay ≈ 10
  runtime calls (two records, two waits, three device switches, the launch, the device query) plus 4 `ds_stream()`
  device lookups.
- **Risk.** Multi-device graphs from stream capture are new in this repository; the MoE-group graphs were
  single-device. If instantiation or launch is rejected on this driver, every head/tail counts `capture_failed` and
  runs eagerly (correct, no gain). The fallback design is to split each segment at its TP projection into
  per-device graphs and keep `ds_tp_project` eager: four graphs per layer, ~16 eager ops left.

## 4. Implementation (`WW_DECODE_GRAPH=2`)

| Piece | Where |
|---|---|
| Mode switch (`0`/`1`/`2`), counters, generic segment state machine (`cached`: warm-up → record → replay; `stale` / `graph_limit` / `capture_failed` (3 attempts) / `node_mismatch` / `capture_disabled`), regions, fingerprints, `layer()` (head → body → table → tail), `step_tables`, `begin_step` | `src/decode_graph.rs` |
| `graph_eligible`, `graph_head`, `graph_body` (calls the unchanged `apply_span` / `finish_span`; zeroes failed sessions' rows as `forward_group` does), `graph_table`, `graph_tail`, `graph_freqs`, `rotary_compressed` | `src/attention.rs` (after `forward_group`) |
| Step plan, `begin_step`, the `=2` branch of the layer loop (`=1` and eager branches unchanged) | `src/batch.rs` `forward_layers` |
| Peer capture stream, `ds_dg_launch_peer` | `native/decode_graph.cu` |
| `tp_peer_copy` (capture-only UVA copies) | `native/parallel_dense.cu` |
| TP staging epoch | `src/parallel_dense.rs`, `Runtime::tp_staging_epoch` |
| `Runtime::tensor_parallel` | `src/runtime.rs` |

- **Strict recording** (`WW_DECODE_GRAPH_STRICT`, default 1). Both private streams are *blocking*, so a launch that
  bypasses `ds_stream()` on either device fails the recording instead of going missing from replays. This assumes
  no other host thread enqueues legacy-stream work on those devices during the microseconds of a recording (the
  same assumption as stage A; prompt threads are scoped and joined before decode). Use
  `WW_DECODE_GRAPH_STRICT=0` if that changes.
- **Node-count check.** `=1` keeps stage A's single count. `=2` keeps one count per (segment kind, verification,
  bucket), **not per layer**: the first layer recorded for a (kind, verification, bucket) sets the reference and
  every other layer's recording must match it (`node_mismatch` disables that key). This assumes every backbone layer
  records the same kernel sequence for a segment, which holds for the production weights (same shapes, the TP split
  on every `wq_b`/`wo_b`). A layer whose segment legitimately differs (another projection mode, a non-TP matrix,
  tail `cols` other than the reference layer's, e.g. layers 0–1 at 128 against 640) would be disabled as a false
  mismatch and run eagerly; then key the reference by layer as well (or by `cols` for the tail). `/metrics` reports
  the first count per kind.
- **Deadlock guard (from stage A).**
  - The private streams are unregistered, so no lifetime mutex is held while Rust runs.
  - The thread-local `capturing()` flag makes pool allocation, weight upload, memory reservation (including TP
    staging growth through `reserve_transient`) and expert acquisition fail before any native call.
  - Drops during a recording are parked as whole `Dev`s, so a v2 slice returns to its arena and a pooled buffer to
    its pool after the recording.
- **Fallbacks.**
  - Step-level: `ineligible` and `rows_over_max` count 40 per step.
  - Per segment: `warmup`, `stale`, `graph_limit`, `capture_failed`, `capture_disabled`, `node_mismatch`.
  - Per layer: `input_mismatch` (arena missing or inputs elsewhere: the original `forward_group`, in the attention
    arena class and phase range as `forward_layers` runs it, + eager FFN entry) and **`span_error`** (new: a session
    failed, so the table has fewer descriptors than the bucket and the same tail runs eagerly over the real
    descriptors, exactly `forward_group`'s launch).
  - **`region_failed`**: an eager in-region run failed (warm-up, stale, graph limit, disabled key, or the run after
    a failed recording). It no longer fails the step. Head: nothing was updated in place, so the original eager
    layer runs. Tail and `=1` FFN entry: `h`/`mix` are snapshotted before every eager in-region run (never before a
    replay) and restored. Then the attention tail runs over pooled buffers (the grouped attention rewrites `o` before
    rotating it; the window writes repeat the same rows) followed by the original FFN entry, without a graph entry
    (the MoE recomputes the router). A genuine CUDA fault fails again in the fallback and propagates as before.
  - A single-session step keeps `forward_dev`'s semantics: a session error fails the call.
- **`/metrics` `decode_graph`** (present only when the flag is 1 or 2):
  - `mode`, `disabled`;
  - `graph_replays` / `graph_captures` with `replays_by_segment` / `captures_by_segment` (`ffn`, `head`, `tail`);
  - `graphs` and `graph_nodes` / `nodes_by_segment`;
  - `real_rows` / `padded_rows`;
  - `table_uploads`;
  - `routes_verified` / `routes_mismatched`;
  - `graph_fallbacks` by reason.

  `WW_DECODE_GRAPH_TRACE=1` logs each recording with its segment and node count.
- **Graph count.** 20 layers × ≤ 17 buckets × (1 head + 1–2 tails) per device ≈ 700–1,000 per device at most. In
  practice a C1 session touches 3–6 buckets (~250–500 graphs in total). `WW_DECODE_GRAPH_MAX` (default 2048) caps
  them. Their driver memory is unmeasured (§9).
- **Unchanged default.** Every new branch is gated on `mode() == 2`, a planned step, an active cursor or an active
  recording. The two native additions are no-ops unless a recording is open (`tp_peer_copy`) or `=2` launches a
  graph (`ds_dg_launch_peer`).

## 5. Correctness argument (to be proved on the GPU)

- **Same kernels, same order, same arguments for real rows**, against `forward_group`'s grouped decode path
  (`src/attention.rs:2340–2627`) and the FFN entry:
  - the head is lines 2340–2490 minus the per-layer rotary upload, whose values come from the same function;
  - the body calls the unchanged `apply_span`/`finish_span` with `pre`/`collect`, as `forward_group` does;
  - the tail is lines 2562–2627 plus stage A's segment.

  Differences:
  - buffer addresses;
  - rotary and descriptor tables uploaded once per step or layer instead of per layer;
  - `x`/`qr` session slices are views instead of copies (same data);
  - padded rows.
- **After a session error**, the eager path switches to per-span rotations and window copies on later layers,
  while `=2` keeps the grouped kernels with the same per-row arithmetic. Zeroed rows stay zero through the output
  QDQ (the scale floor is `1e-4 / 448`; at most a signed zero changes). This only affects requests that already
  failed.
- **Ordering.**
  - The table and rotary uploads are legacy-stream copies issued after the previous replay that read them.
  - The `x` D2D precedes the head on the same stream.
  - The peer reads only staging, fenced by §3.

## 6. Memory

- **Fixed arena:** 19.6 MiB per device at R = 36 (unit-tested bound: 16–22 MiB). It grows linearly with the largest
  bucket, ~0.5 MiB per row.
- **Executable graphs:** unmeasured. Sample free VRAM in the validation (harness `vram_sampler`) against the flag-off
  arm.
- **No change** to `WW_MOE_HEADROOM_MIB` or the cache size; the fills-per-token gate applies.

## 7. Expected value (estimate, not a measurement)

**Launch economics, per layer on the owner** (§1.2; corrected after review):

- ~73 eager API calls (head ~27, attention tail + FFN entry ~46), plus ~15 Rust helper calls (`format!`, map
  lookups);
- become ≈ 25 runtime calls on a body-free layer: `x` D2D, two `ds_dg_launch_peer` (≈ 10 runtime calls + 4 device
  lookups each), table upload (≈ 3);
- saving ~48 calls × 2.5–4 µs plus ~20–40 µs of Rust ≈ **0.14–0.23 ms of host time per layer**. Index and
  compressor layers (12 of 40) save about the same on their head and tail but keep their ~16–40 body calls per
  session.

**GPU-side inter-kernel gaps** shrink by about 1 µs per kernel for ~50 graph kernels per layer: ≈ 2 ms per step.

**C1 404k: 2–6 ms per step (26.7 → about 21–25 ms, +8 to +27 % tok/s).**

- Low end (≈ 2 ms): the step is GPU-paced and only the inter-kernel gaps go.
- High end: the host is on the critical path from the read-back to the next router. The host does acquisition,
  launches the experts, then issues the next layer's attention while the small 7-row MoE runs. Saving 0.14–0.23 ms
  on each of 40 layers bounds it at 5.6–9 ms; ≈ 6 ms is the realistic ceiling because part of that host time
  overlaps GPU work already.
- **Gating measurement (before any A/B).** One `nsys` capture of `=0` at C1 404k (production image, `WW_NVTX=1`,
  `nsys-light.yml`, the E0 runner) analysed with `benchmarks/harness/analysis/nsys_wait_split.py` and
  `nsys_range_api.py`. Per step, measure `res_wait` and the **both-GPUs-idle time inside the `attention` and
  expand ranges** (host issuing the layer's attention/dense launches while neither GPU runs). That idle is what
  `=2` can remove. If it is below ~2 ms per step, the low end applies and the A/B is not worth its GPU time until
  stage B2 and C1-index exist. If it is ~5 ms or more, the high end is in reach.

**C6 404k: 0–3 ms of ~71 ms (0–4 %).** The host already waits 33.9 ms per step in `res_wait`, because the owner
GPU's attention/indexer phase (`attn_q` 15.7 ms inside the wait) paces the step. Host time saved before a wait
becomes more waiting. What remains is the inter-kernel gaps, minus the fences. Steps above 36 rows (404k coding
mean ~41) fall back (`rows_over_max`) unless the buckets are raised (~0.5 MiB per row per device).

**25k C6:** flat. It is bandwidth-bound and mostly above 36 rows.

## 8. What remains, in order, with effort

| Item | Work | Estimate |
|---|---|---|
| GPU validation of `=2` | §9 | 1–2 sessions |
| B2: one graph per layer on the 28 layers without a body | Build the descriptors before the head (their pointers are fixed region offsets) and record head + tail as one graph: −1 launch and −4 fence calls per layer | 0.5 day |
| Fence trimming | Skip the pre-fence when nothing was queued on the peer since the last fence (track a per-step peer-work flag) | 0.5 day |
| C1-index | Per-width index buckets with device `pos` (§2.4 option 1) | 3–4 days + GPU exactness |
| C-compressor | Device row counts for the compressor (§2.4 option 3) | 2–3 days |
| C6-index | Grouped indexer with fixed-maximum grids + custom exact top-k (§2.4 option 2; shares F7's kernel) | 1–2 weeks |
| Buckets above 36 for C6 | Raise the bucket set to 64/84; arena +~25 MiB per device | 0.5 day + VRAM gate |
| Stage D | Post-routing segment: builds, experts, collect, finish, `expand_prepare(attn)`; the miss policy of stage A §0 | 2–4 weeks |

Honest total to a C1-complete backbone graph (everything but routing): about **2–3 weeks** after this commit. A C6
full step (stage D included) still needs the 4–8 weeks of stage A §7.

## 9. GPU validation plan (2-sample cap)

Build the image from this branch (`cargo build --release --locked --features recipe-prefill,flashinfer-prefill`,
then `docker build -t ds4-flash-rs:decode-graph-bc-<sha> .`). Use GPUs 1 and 2, the harness production profile, a
fresh prefix tier per arm, at most 2 rounds/waves per measurement. Run the hang watchdog of stage A §6 beside every
flag-on arm. Watch Xids (stop on any new Xid or fatal line, release-trace rules).

1. **Identity first** (stop on any mismatch).
   - `decode.sh dg2-id WW_DECODE_GRAPH=2 WW_DECODE_GRAPH_TRACE=1` at C1 and C6 (`CLIENTS="1 6" WAVES=2 VARY=7`),
     against the same with `WW_DECODE_GRAPH=0`. Compare the per-prompt `*_sha256`: C1 must match exactly, and C6
     hash sets must match as well as the A1/A2 controls match.
   - Check `/metrics` `decode_graph`:
     - `replays_by_segment.head` and `.tail` ≫ captures;
     - `capture_failed = 0`, `node_mismatch = 0`, `input_mismatch = 0`, `span_error = 0`, `region_failed = 0`,
       `disabled: false`;
     - `stale` near 0 after warm-up.
   - **`capture_failed` on every head/tail means multi-device graphs are rejected:** record the CUDA error from the
     log and switch to the split design (§3).
   - Repeat C1 with `WW_DECODE_GRAPH_BUCKETS=36` (maximum padding, row independence); hashes must equal the `=0`
     arm.
   - Repeat C1/C6 once with `WW_DECODE_GRAPH_VERIFY=1` (not timed): `routes_verified > 0`,
     `routes_mismatched = 0`.
   - Once, a short C1 smoke with `WW_DECODE_GRAPH_INJECT_FAIL=1`: the log shows the injected launch and one
     `decode graph capture failed … segment Head`; `/metrics` shows `capture_failed = 1`, `disabled: false`,
     `region_failed = 0`; hashes equal the `=0` arm; later heads replay normally.
2. **A/B/A at C1 404k and C6 404k** (coding fixture, `tools/long_decode.py --histories … --clients 1|6 --output 768
   --rounds 2`), `WW_STEP_TIMING=1 WW_MOE_STATS=0`, with A1 `=0` / B `=2` / A2 `=0`.
   - **Primary metric: step ms.** C1 has no `WW_STEP_TIMING` line (it counts ≥ 2 sessions), so use the wave decode
     span / `batch_steps` delta as in the E0 report.
   - Secondary: tok/s, hashes against A1, prime seconds (prefill is ineligible and must not move).
   - Run the §7 gating measurement (`=0` nsys at C1 404k) before this A/B; with `=2`, one more capture shows how
     much of that idle time went.
3. **25k C6** (`decode.sh`, `CLIENTS=6 WAVES=2`), B against A: must hold within noise. Record the
   `rows_over_max` share.
4. **Poison run with arena v2** (`WW_DECODE_ARENA_POISON=1 WW_DECODE_GRAPH=2`, C1 + C6, one wave each): zero poison
   findings, `arena_v2_fallbacks` and `survivors` unchanged against the control.
5. **Needles** (`quality.sh dg2-quality WW_DECODE_GRAPH=2`, 100k/400k).
6. **VRAM**: free-VRAM minima of B against A (graph memory + 2 × 19.6 MiB), and fills per token ≤ 1.05× control.
7. **Faults**: Xid before/after each arm, no `core.*`, no fatal line, watchdog silent.

Promotion rule as usual: keep `=2` default off unless B shortens the C1 step beyond the A1–A2 spread, C6 and 25k
hold, identity holds and there are no faults.

## 10. Risks

- **Multi-device graphs** (§3): untested here. The failure mode is safe (eager, counted).
- **Strict recording vs other threads**: the swap/prefix threads must not use the legacy stream of either GPU
  during a recording. Recordings are rare (a few hundred per process), but a collision fails that thread's call.
  Validate with `STRICT=1`; switch to `0` if any non-engine error appears.
- **Prefill growth after capture**: dense contexts and TP staging regrow on a larger prompt, every graph goes
  stale, and each destroy synchronizes the device (up to ~80 syncs and recaptures once). This settles after the
  largest chunk shape has run.
- **The two-device fence** may serialize peer work that the eager path let overlap (peer legacy work issued after
  the replay waits for the whole replay). Expected to be negligible because the MoE peer work already waits on the
  owner, but visible in nsys if not.
- **Xid 31** (TODO item 2): replays change launch timing. Any new CUDA error or Xid stops the run.
