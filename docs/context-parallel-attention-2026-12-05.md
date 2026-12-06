# Context-parallel decode attention and indexing (F8), design and stage 1 (2026-12-05)

Status: design plus a stage-1 prototype behind `DS4_CP_INDEX=1` (default off), branch
`experiment/context-parallel-attention`. Nothing here has run on a GPU yet. This note supersedes
[`context-parallel-attention.md`](context-parallel-attention.md) (November) for decode.

**Summary.**

- Two numbers in the brief are wrong for this checkpoint:
  - The KV is not ~36 GB at six × 404k. The four compressed sources (layers 2, 8, 14 at ratio 2 and layer 20 at
    ratio 1) are shared by every later layer, so a 404k session holds ~0.72 GB of compressed rows. Six sessions hold
    ~2.6 GB on GPU 1 and ~1.8 GB on GPU 2 (the unit test `six_full_sessions_reserve_only_their_live_compressed_bytes`
    gives 3.25 / 2.18 GiB at 524k). The November note counted 584 + 132 B per token per layer for 21 layers.
  - The owner's 15.7 ms of attention plus indexer is not 15.7 ms of splittable work. That range (`attn_q`) also
    holds the dense projections (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, compressor, indexer projections) and the
    sparse attention itself.
- Decode attention is context-independent: every row gathers 512 selected rows plus the 128-row window. **The only
  context-dependent decode work is the indexer scan of layers 2, 8, 14 and 20:** ~6.0 of the 6.4 GPU-ms of indexer
  scoring and top-k per 404k six-client step (E0).
- **Stage 1 splits exactly that scan across the GPUs, exactly, and is implemented here.** Expected: −0.5 to +2.5 ms per
  ~71 ms six-client 404k step as built, +1.5 to +2.8 ms with the per-layer batching of stage 1a; +0.1 to +0.4 ms at
  C1 404k; 0 at 25k (gated off).
- **Stage 2 (sharded attention with a partial-softmax merge) is not recommended for decode.** It must ship all 64
  heads' queries to the peer and the partial outputs back: 9.5 MB per layer at 36 rows in fp32, ~360 MB per step.
  That is 6.6 ms at the measured 54 GB/s, against at most ~3.3 ms of attention kernel time saved.
- **No prefix-tier format change is needed for any stage.** The snapshot payload is chronological and
  placement-agnostic.

## (a) Decode attention and indexer today, per layer

Production decode flags: `DS4_GPU_INDEX=1`, `DS4_DECODE_INDEX_MMA=1` (score mode 2), `DS4_PACKED_INDEX=1`,
`DS4_BATCH_TOPK=1`, `DS4_PREFILL_SAMPLED_TOPK=1`, `DS4_FAST_ATTN=1`, `DS4_GROUP_ATTN/ROT/WIN=1`,
`DS4_DECODE_DEVICE_PAIRS=1`, `DS4_GPU_COMPRESS=1`.

Line numbers below are on this branch, `src/attention.rs` unless another file is named.

**Layer ownership and sources.**

- `Runtime::stage_owner` (`src/runtime.rs:1520`) puts layers 0–19 on GPU 1 and layers 20–39 on GPU 2.
- `source()` (`:1777`) maps layers to compressed sources:
  - 2–7 → source 2, 8–13 → source 8 and 14–19 → source 14, all at ratio 2 (compressor pairs);
  - 20–39 → source 20 at ratio 1;
  - layers 0–1 have a window only.
- Only the source's owner layer appends rows. Indexer selection runs at the owner layers 2, 8, 14 and 20 and at layers
  24, 28, 32 and 36 (`:3240`). Every other layer reuses the last `state.picks`.

**Per layer, all sessions of the step** (`forward_group`, `:2354`; host range `attn_q` `:2366`):

1. `wq_a` (`:2367`) and q-norm. Then `wq_b` (`:2441`, the TP-dense split under `DS4_TP_DENSE=1`), and `wkv` (`:2447`)
   with kv-norm.
2. Grouped rotation of the queries (`:2500`) and packing of the window rows (`:2517`).
3. Per span (session), `apply_span` (`:3196`):
   - **Compressor append**, owner layers only (`append_source` `:1502`, called at `:3356`). Then
     `compressor.wkv`/`wgate`, device pair pooling (ratio 2), and `append_resident` (`:1689`): norm, `indexer.wk`,
     k-norm, rotary, then `ds4_attn_pack_compressed` (`:1735`). This appends 584 B of value and 132 B of key per new
     compressed row to `Source.values` / `Source.keys` (`Rows`, one device buffer per source and session).
   - **Indexer `select`** (`:1802`), run under `Class::Indexer` (`:3370`):
     - `indexer.wq_b` (`:1875`) and `weights_proj` (`:1881`), then rotation;
     - `device_select` (`:2084`), which tiles the rows at ≤ 2,097,152 scored keys per tile and calls
       `ds4_attn_index_select` (`:2185`) → `select_index_data` (`native/attention.cu:877`).
     - `index_ids` (`:889`): `id = col`, or -1 at or beyond the row's causal limit `(pos+t+1)/ratio`.
     - Scoring: `launch_index_scores` (`:895`), i.e. `score_mma_keys` (`attention_score.cuh:158`). It reads 132 B per
       key and gives one score per key, independent of the other keys in the MMA tile.
     - Rank keys: `index_order` (`attention_index.cuh:3`).
     - Top-512: `sampled_selection` (`attention_index.cuh:233`) for more than one row, otherwise `DeviceTopK` per row
       (`sort_index_rows` `:281`).
     - `chronological_ids<512>` (`attention.cu:920`) writes `state.picks`.
     - Layer 20 only: `rank_blocks` (`:924`), the best 2,048 eight-row blocks, and `chronological_ids<2048>` (`:927`)
       give `device_blocks`. Layers 24–36 then score only those 16,384 rows ("filtered").
   - Attention descriptor (`FastTok`, `:3621`): window ring, compressed values, picks.
4. `ds4_attn_sparse_fast_group` (`:2594`): `fast_keys` gathers 512 picked rows (fp8 latent + BF16 rope, 584 B each)
   and the window, then `fast_qk`, `fast_softmax` with sink, `fast_pv`.
5. Window ring updates (`finish_span` `:3108`, grouped `:2628`), output rotation (`:2647`), then `wo_a` (`:2652`) and
   `wo_b` (`:2654`).

**Sizes at 404,151 tokens.**

| Item | Rows | Per session | Context-dependent at decode? |
|---|---:|---:|---|
| Source 2 / 8 / 14 values (584 B) + keys (132 B) | 202,075 each | 118.0 + 26.7 MB each | stored, not scanned per step except the keys |
| Source 20 values + keys | 404,151 | 236.0 + 53.3 MB | as above |
| Window rings (40 layers × 2 × 128 × 512 × BF16) | 256 | 10.5 MB | no |
| **Total per session** | | **~0.73 GB** (six: GPU 1 2.64 GB, GPU 2 1.77 GB) | |

Per step, one session with r = 7 rows (six clients ≈ 36 rows):

| Work per indexed layer | Layers 2 / 8 / 14 (W = 202k) | Layer 20 (W = 404k) | Layers 24–36 | Depends on context |
|---|---|---|---|---|
| Index query + weights | r × 16,512 B = 116 KB | same | same | no |
| Keys scanned | 26.7 MB | 53.3 MB | 16,384 × 132 B = 2.2 MB per row (gathered) | **yes** (W) |
| Scores / ranks | r × W × 4 / × 8 = 5.7 / 11.3 MB | 11.3 / 22.6 MB (tiles of 5 + 2 rows) | r × 16,384 | **yes** (W) |
| Top-512 (+ layer 20: top 2,048 of W/8 blocks) | sampled select over W | + segmented sort over 50.5k blocks | over 16,384 | **yes** (W) |
| Attention gather (512 picks + 128 window) per row | 512 × 584 B + 128 × 1 KB ≈ 430 KB | same | same | **no** |
| Attention compute per row | 64 heads × 640 keys × 512 dims | same | same | **no** |

E0 kernel time per six-client 404k step (both GPUs, [e0-r68c-c1](../benchmarks/reports/e0-r68c-c1-20261205.md)):

- indexer scoring 3.5 GPU-ms and top-k/select 2.9 GPU-ms;
- attention `fast_*` 5.6, flash-sparse 0.9 and q/kv prep 1.6.

The 25k step spends 0.6 ms on scoring, so ~6 GPU-ms of the indexer is the context tax. Of that, the filtered layers
24–36 are ~6 % (2.4M of 38.8M scored key-rows at 36 rows). **What scales with context is the unfiltered scan of layers
2, 8, 14 and 20: ~6.0 GPU-ms per step, all of it on the layer owners.**

## (b) Sharding

- **Block size: 8,192 token positions** (`DS4_CP_INDEX_BLOCK`, a multiple of 16), i.e. 4,096 rows of a ratio-2
  source and 8,192 rows of source 20. The same token block maps to the same GPU in every source.
- **Constraints.**
  - Compressor pairs (2k, 2k+1) never straddle a block.
  - The layer-20 candidate blocks (8 rows) never straddle a shard block.
  - The 128-row window is unaffected: the owner keeps it whole.
  - 404k is 49 blocks, so the two halves differ by at most one block (≤ 2 %).
- Smaller blocks balance short histories better but add sync segments. 8,192 matches the November note and keeps the
  shard sync at one segment per step.
- **Ownership is absolute: device slot 0 of the pair (GPU 1) owns the even blocks and slot 1 (GPU 2) the odd ones**
  (`Shards::owner_of`). The layer owner of source 20 is therefore the odd-block GPU. That does not matter for
  correctness, and it keeps a stage-2 layout balanced across sources.
- Local layout per GPU is compact: local row `l` ↔ global row `(l / B) · 2B + p · B + l mod B` (`Shards::global_of` /
  `local_of` / `local_count`; tested against brute force).
- **Appends.** Only the GPU owning the newest block appends a row. In stage 1 the owner still appends every row to its
  full history (unchanged code), and the peer copies only rows of its parity that it has not seen.
  - **Prompts:** decode only. The owner writes the prompt's keys as today, and the first long decode scan copies the
    peer's blocks over once. That is ~27 MB for source 20 at 404k: a single P2P gather, ~0.5–1 ms, once per session
    and source.
  - **Verification rollback** (`Rows::truncate`) lowers the shard's synced count.
  - **Restores** produce fresh `Rows`, so the shard rebuilds lazily.
  - In stage 1c and later the prompt writes each chunk's rows to the owning GPU directly.
- **Prefix tier.** `attention_snapshot.rs` stores chronological rows: `DS4ATT01`, windows, then per source the values,
  keys and the pending pair. This has no device placement, so **no format change and no namespace bump are needed.**
  - **Store:** `Rows::append_snapshot` gathers each device's blocks into their chronological offsets (one D2H per
    segment).
  - **Restore:** a block-strided upload from the immutable prefix image (`PackedRows::Prefix`) to each device.
  - Existing stored prefixes stay restorable, and a restore can place blocks on both GPUs. Stage 1 needs none of this
    (the owner keeps the full copy).

## (c) Per-layer protocol (stage 1, as built)

Native code: `native/attention_cp_index.cuh`, included in `attention.cu`. Rust: `src/attention_cp_index.rs`,
`cp_index::select`, which `select` calls just before the owner-only scan.

| # | Stream | Step | Reads → writes |
|---|---|---|---|
| 0 | host | Grow the peer shard if needed (`GpuBuffer::prepare`, reserved through the MoE cache). Take the link from the peer's `Pool` and reserve link growth on both GPUs. The owner workspace comes from `rt.buffer` (arena, `Class::Indexer`), sized for the owner's local width (about half today's) | |
| 1 | owner → peer | **begin**: `ds_moe_peer_begin` (record `ready` on the owner's legacy stream after the append and the index q/w projections; the peer's legacy stream waits) | |
| 2 | peer | **shard sync**: `cp_gather_rows` reads the new peer-parity rows from the owner's key history over P2P (kernel, not a DMA on a legacy stream) | owner keys → shard |
| 3 | peer, per tile | **stage** q (r × 32 × 128 f32) and w (r × 32) with `cp_stage_words`, then `cp_tile` with the unchanged scorer on compact ids. Rank with global positions (`cp_rank_positions`), local top-512 with the same selector choice (sampled or `DeviceTopK`/segmented), layer 20: `cp_rank_blocks` + local top-2048. Finally `cp_copy_top` **pushes** r × 512 (+ r × 2048) u64 keys into the owner's candidate buffer (P2P store) | owner q, w, shard → peer work → owner candidates (peer half) |
| 4 | owner, per tile | `cp_tile` on the owner's own blocks of its full history (global ids) | keys, q, w → owner work → owner candidates (owner half) |
| 5 | peer → owner | **end**: `ds_moe_peer_end` (record `done` on the peer, the owner's legacy stream waits). Also runs on every error path after begin (`cp_index::run`) | |
| 6 | owner | **merge**: `select_tile<4>` over 2 × 512 keys per row → 512; `chronological_ids<512>` → `state.picks`. Layer 20: `select_tile<16>` over 2 × 2,048 → `chronological_ids<2048>` → `device_blocks` | candidates → picks, blocks |

- Peer work is enqueued before the owner's tiles, so the two halves run concurrently.
- One link exists per owner GPU, holding the `PeerEvents` pair, the peer's staging and workspace (grow-only), and the
  owner's candidate buffer. It lives in the peer device's `Pool` (`Pool::cp_index`); reclaim under memory pressure
  drops it after draining both streams.

**Arena v2 rules.**

- Owner arena buffers read by the peer (q, w) and the persistent key history are read only between begin and end.
  The owner's legacy stream waits on `done` before `select` returns, so the next arena hand-out is ordered after the
  peer's reads. This is rule 3 of the arena audit: joined before the issuing call returns.
- The only owner memory the peer writes is the link's persistent candidate buffer: grow-only, never arena or pool.
  Its next peer write waits on the next begin's `ready`, which the owner records after the previous merge.
- Peer-side buffers (shard, staging, workspace) are persistent and used only on the peer's legacy stream.
- The allow-list therefore does not need to refuse `DS4_CP_INDEX=1`. This claim needs the poison-mode run (validation
  step 5) before it is relied on.
- The ordering argument is checked by a CPU model in `cp_index::tests`: vector clocks for both streams, events, and a
  hazard check per buffer. It covers three calls in a row, an injected failure at each step (the peer is always joined
  before return), and a negative control (removing the join is detected).

**Exchange per indexed layer.**

| Payload | Size | 7 rows (C1) | 36 rows (C6) |
|---|---|---:|---:|
| q + w to the peer (peer reads) | r × 16,512 B | 116 KB | 594 KB |
| Candidates to the owner | r × 512 × 8 B | 29 KB | 147 KB |
| Layer 20 block candidates | r × 2,048 × 8 B | 115 KB | 590 KB |
| Shard delta | ≤ r / ratio × 132 B | < 1 KB | < 5 KB |
| **Per step** (layers 2/8/14/20) | | **0.69 MB** | **3.55 MB** |
| Time at the measured 54 GB/s one-way (`experiment-ledger.md`: 54 GB/s, 6.9 MB in 129 µs) | | 13 µs | 66 µs |
| Time at 25 GB/s (the brief's PCIe 4.0 assumption) | | 28 µs | 142 µs |

- **Bandwidth is negligible; latency dominates.** As built there is one begin/end pair per session per indexed layer:
  24 round trips per six-client step, and 4 at C1.
- The owner waits for the longer of its own half and the peer's path (stage ~5–10 µs, then the half scan, then the
  push), plus the merge kernels (~5–10 µs each, two or four per span).
- Host submission adds ~10 API calls per span-layer (~30–40 µs). The host waits ~34 ms per step in the route
  read-back, so it is mostly hidden.
- Stage 1a batches all spans of a layer into one exchange.

## (d) Bit-identity

**Stage 1 is exact.** The merge returns the unsharded selection bit for bit, for three reasons:

- **Scores are bit-identical.** One score per key depends only on that key's 132 bytes, the row's query and the
  weights, not on the key's column or its MMA tile neighbours. The masked-lane rule reads row 0, which exists in both
  layouts.
- **Rank keys are unique and carry the tie rule:** score bits in `total_cmp` order, then `~position`, so equal scores
  prefer the earlier position (`index_order`; CPU twin `cp_index::order_key`).
- **Union property.** A key in the global top 512 is beaten by fewer than 512 keys overall, so also within its shard.
  It is therefore in its shard's local top 512, and the top 512 of the union is the global top 512. The same holds for
  the 2,048 candidate blocks: each eight-row block lies entirely in one shard, and the +∞ rule for the block holding the
  causal limit is applied by its owner.

CPU tests cover 5k-row histories with 1–3 score levels, ±0, −∞, NaN ordering, partial visibility, and all winners on
one side. Hashes must therefore match flag on vs off.

**Stage 2 would not be bit-identical.** Merging per-shard (max, sum, unnormalised output) in FP32 associates the softmax
sums differently from the single pass. The November phase-0 test (`cuda_sparse_fast_split_kv_merge_matches_single_pass`)
measured a worst difference of 0.001–0.004 on outputs of magnitude 0.2–0.7, from BF16 rounding of differently associated
sums. Acceptance for such a stage would be:

- a new output class;
- 400k needles 5/5;
- the GSM8K-200 / HumanEval-164 probe within noise of 98.5 / 96.3 %;
- essay and coding hashes stable across boots within the new class;
- no gate on equality with today's hashes.

## (e) Memory

**Today (six × 404k).**

- GPU 1 holds 2.64 GB of compressed rows (sources 2/8/14 + windows 0–19), GPU 2 holds 1.77 GB.
- The expert cache fills the rest: minimum free 160–520 MiB in E0. The pin plan assumes this split.
- For scale: `DS4_DECODE_TP` mirrored ~2.6 GB of rows to the peer and lost 20 % at six × 400k, because the mirror
  displaced ~200 expert slots.

**Stage 1 adds, per GPU at six × 404k:**

- The peer shards hold half the keys:
  - GPU 2 holds the odd blocks of sources 2/8/14: 6 × 3 × 13.3 MB = **240 MB**;
  - GPU 1 holds the even blocks of source 20: 6 × 26.7 MB = **160 MB**.
- One link per direction:
  - the peer's workspace for its widest tile, r × W/2 × 24 B + CUB temp: **~20–30 MB**;
  - staging (< 0.3 MB);
  - the owner's candidate buffer: n × 61 KB, < 1 MB.
- The owner's per-call indexer workspace (arena) roughly halves: the largest call goes from ~46 MiB to ~24 MiB. That
  lowers the arena's indexer-class high water and gives back ~20 MiB.
- **Net +~0.2 GB on GPU 1 and +~0.25 GB on GPU 2**, i.e. ~15–20 expert slots of 13.3 MB per GPU. This is about a tenth
  of what sank `DS4_DECODE_TP`, but not free. The fills gate decides.

**Stage 1c** (the owner drops its copy of the peer's blocks) makes the keys net negative:

- GPU 1: 6 × (40 + 26.7) MB = 400 MB instead of 480 MB;
- GPU 2: 400 MB instead of 320 MB.

**Stage 2** (values sharded too) balances everything at ~2.2 GB per GPU: −0.44 GB on GPU 1, +0.44 GB on GPU 2. That is
~33 slots moving between the GPUs, so the hot-set plan (`cold-local.json`, parity pins) would need a re-plan, not a
redesign.

## (f) Expected gain

**Stage 1 as built, six clients at 404k (~71 ms step).**

- **Removed from the owners' critical path:** half of ~6.0 GPU-ms ≈ 3.0 ms. This is optimistic for the top-k part:
  the sampled selector's fixed kernels (6 launches per call) do not halve, and there are now two calls.
- **Added:**
  - 24 round trips × ~20–40 µs ≈ 0.5–1.0 ms;
  - merge kernels ≈ 0.3–0.5 ms;
  - peer queueing: the peer's legacy stream may still hold earlier work, e.g. expert-fetch copies, when `ready`
    arrives;
  - ~1 ms of host submission, mostly hidden in the route wait.
- **Realistic range −0.5 to +2.5 ms per step (−0.7 % to +3.5 %).**

**Stage 1a** (one exchange per layer for all sessions): overhead ~0.25 ms, range **+1.5 to +2.8 ms**.

**C1 at 404k** (7 rows, 26.7 ms step):

- the splittable indexer is roughly 1.2 GPU-ms per step (rows scale scoring; top-k is per call), so half is ~0.6 ms;
- overhead is 4 round trips ≈ 0.15–0.25 ms;
- range **+0.1 to +0.4 ms (0.4–1.5 %)**.

**25k:** off (`DS4_CP_INDEX_MIN_ROWS`, default 65,536 rows), so 0.

**Stage 2 (attention sharding)** saves at most ~3.3 ms (half of 5.6 + 0.9 attention GPU-ms) at six clients and costs:

- q to the peer (all 64 heads: 131 KB per row in fp32, 65.5 KB in BF16), plus
- partials back (64 × 514 floats: 131.6 KB per row),
- per layer for the 38 layers that read compressed rows: **9.5 MB per layer at 36 rows, 359 MB per step**, which is
  **6.6 ms at 54 GB/s** (14 ms at 25 GB/s), or 3.3 ms with BF16 queries and FP16 partials.

All of it is on the critical path between the attention core and `wo_a`. The net is −3 to +0 ms, so stage 2 is not
worth building for decode. That agrees with the November re-estimate (~5 % at best together with dense) and with E4
(two-home decode), which showed the owner-side alone time does not shrink by moving work alone.

F7 (one-pass radix select / fused threshold) attacks the same ~6 GPU-ms and composes with stage 1: F7 makes each half
cheaper, and stage 1 halves what F7 leaves.

## (g) Staged plan

| Stage | Content | Effort | Validation |
|---|---|---|---|
| **1 (this branch)** | Split the unfiltered decode scans of layers 2/8/14/20 by block. The owner keeps its full key history; the peer has a persistent compact shard synced by deltas. One exchange per session per layer. Exact | done (prototype) | See below |
| 1a | One begin/end per layer for all spans: concatenate the spans' rows, one peer tile list, one merge | 1–2 days | Identity (hashes), A/B/A |
| 1b | Peer work on a dedicated non-blocking peer stream (the `DS4_STAGE_STREAM` pattern) so it never queues behind the peer's legacy-stream copies | 0.5 day | As 1, plus nsys: no owner wait on unrelated peer work |
| 1c | The owner drops the peer's blocks: split the filtered layers 24–36 by candidate owner, prompt writes per block, snapshot gather from both devices | 2–3 days | Identity, prefix store/restore round trip, needles, fills |
| 2 | Values sharded, per-shard partial attention (`ds4_attn_sparse_fast_partial`, `ds4_attn_merge`, both in the tree since November), q broadcast and partials back | 1–1.5 weeks | New output class: needles, GSM8K/HumanEval, cross-boot hash stability. **Not recommended** (f) |
| 3 | Prefix tier: block-strided restore upload and per-device snapshot gather; format unchanged, no namespace bump | 1–2 days (needed only by 1c/2) | Store on one layout and restore on the other, byte-equal payloads |
| 4 | Placement and migration: per-session parity layout recorded in `AttentionState`, lazy shard build on restore or flag flip (stage 1 already does this), live-disk swap by whole blocks, hot-set re-plan for the shifted KV | 2–3 days (only with 1c/2) | Swap/restore under load, fills, VRAM minima |

## What stage 1 implements, and what it does not

**Implemented.**

- `DS4_CP_INDEX=1` (default 0), `DS4_CP_INDEX_BLOCK` (8,192 tokens) and `DS4_CP_INDEX_MIN_ROWS` (65,536 rows, at
  least 32,768).
- The split runs for decode (`!target_prefill`) selections at layers ≤ 20 with a visible history of at least the
  minimum, on a two-GPU runtime, when the prompt-time peer scan is not in use (`peer_id == 0`).
- The peer shard is persistent per source and session (`Rows::cp_shard`): grown geometrically up to the session's
  planned limit, synced by deltas, and lowered on rollback.
- The exact two-sided selection with merge, for picks and the layer-20 candidate blocks.
- Fallbacks:
  - link or peer allocation unavailable → the unchanged owner-only scan;
  - a CUDA error after begin → the peer is joined and the error propagates.

**Not implemented.**

- Prompts: the prompt keeps the owner-only scan and the TP2 peer index.
- The filtered layers 24–36.
- Per-layer batching across sessions (1a), the dedicated peer stream (1b), and dropping the owner's copy (1c).
- Any change to attention, KV values, windows or the prefix tier.

Sessions created without the flag are untouched: no shard is ever made, and no link is ever opened.

## Build and test evidence (CPU only)

- `cargo build --release --locked --features recipe-prefill,flashinfer-prefill`: ok. No new warnings; the remaining
  warnings predate the branch.
- `cargo test ... --no-run`: ok.
- `CUDA_VISIBLE_DEVICES= cargo test --release ...`: 179 passed, 0 failed, 63 ignored. Ten of them are new in
  `attention::cp_index::tests`:
  - block ownership and partition;
  - shard segments;
  - block geometry;
  - `order_key` against `total_cmp` plus the position tie rule;
  - candidate merge equal to `best()` with ties;
  - candidate-block merge equal to the unsharded block ranking;
  - tiling equal to `device_select`;
  - the protocol model, its failure paths and its negative control.
- `git diff --check`: clean.

## GPU validation plan for stage 1 (≤ 2 samples per measurement)

GPUs 1 and 2 are production; every step below needs an operator window with production stopped.

1. **Model-free two-GPU selection test.**
   - Command:
     `cargo test --release --locked --features recipe-prefill,flashinfer-prefill cuda_cp_index_matches_the_unsharded_scan -- --ignored --nocapture --test-threads=1`.
   - Run it twice: with `DS4_PREFILL_SAMPLED_TOPK=1 DS4_BATCH_TOPK=1` (the production selectors) and with both unset.
   - The test compares picks and layer-20 blocks with the unsharded `ds4_attn_index_select`. It uses random keys with
     2 % duplicated rows, ratios 1 and 2, 1–14 rows, blocks of 4,096/8,192/16,384, score modes 1 and 2, multi-tile
     calls and a two-step shard sync. Pass: equal arrays.
2. **Identity.** On the coding fixture (C6 404k, cold prime), run production vs production + `DS4_CP_INDEX=1`. All
   hashes must be equal, because stage 1 is exact. Check the boot log for
   `context-parallel decode index active (owner …)`.
3. **A/B/A with `DS4_STEP_TIMING=1`**, C6 404k coding, 2 waves per arm: forward ms per step, tok/s, and fills per token
   (`/metrics`). Also run a C1 404k pair. Read the result against the (f) range. A clear regression rejects it;
   flat-with-gain-elsewhere keeps it (house rule).
4. **400k needles 5/5** with the flag, and the 25k C6 phase unchanged (the flag is inactive there by design).
5. **Arena poison run** (`DS4_DECODE_ARENA_POISON=1`) with the flag on, one coding wave: no canary mismatch. This
   confirms the joined-read argument in (c) on the GPU.
6. **Faults:** Xid count before and after, no core, no `recovery=exhausted`, and VRAM minimum free in the coding phase
   no lower than the control by more than the ~0.25 GB accounted in (e).
7. If 2–6 pass, an nsys light trace of one coding wave sizes 1a/1b: owner wait on `done` per span-layer, and peer
   queueing behind unrelated work.
