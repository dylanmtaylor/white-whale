<!-- status: rejected
conclusion: Context-parallel decode indexing (F8, `WW_CP_INDEX`): exact, not promoted.
link: ../benchmarks/reports/f8-f2b-20261206.md
-->
# Context-parallel decode attention and indexing (F8), design and stage 1 (2026-12-05)

Status: design plus a stage-1a prototype behind `WW_CP_INDEX=1` (default off), branch
`experiment/context-parallel-attention`. Revised 2026-12-06 after review: per-layer batching (stage 1a), score mode 2
only, shard sizing, back-off and counters, link handling, allow-list entry. **GPU-measured 2026-12-06: exact, not promoted** (C6 and C1 404k flat, fills ×1.02, −0.3 GiB on the GPU 1 coding floor; [report](../benchmarks/reports/f8-f2b-20261206.md)); merged into `main` default-off. This note supersedes
[`context-parallel-attention.md`](notes/context-parallel-attention.md) (November) for decode.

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
- **Stage 1 splits exactly that scan across the GPUs, exactly, and is implemented here as stage 1a:** one exchange per
  layer for all sessions of the step (4 handshakes per step instead of 24). Expected at six clients × 404k (~71 ms
  step): **+1.5 to +2.7 ms per step** (owner indexer GPU time ~6.0 → ~3.0 ms, minus ~0.3–0.6 ms of exchange and merge,
  minus whatever the peer's legacy stream queues ahead of the peer half). C1 404k: +0.1 to +0.3 ms. 25k: 0 (gated
  off). The per-session first version (stage 1 as first committed) was reviewed at +0.5 to +1.5 ms and replaced.
- **Stage 2 (sharded attention with a partial-softmax merge) is not recommended for decode.** It must ship all 64
  heads' queries to the peer and the partial outputs back: 9.5 MB per layer at 36 rows in fp32, ~360 MB per step.
  That is 6.6 ms at the measured 54 GB/s, against at most ~3.3 ms of attention kernel time saved.
- **No prefix-tier format change is needed for any stage.** The snapshot payload is chronological and
  placement-agnostic.

## (a) Decode attention and indexer today, per layer

Production decode flags: `WW_GPU_INDEX=1`, `WW_DECODE_INDEX_MMA=1` (score mode 2), `WW_PACKED_INDEX=1`,
`WW_BATCH_TOPK=1`, `WW_PREFILL_SAMPLED_TOPK=1`, `WW_FAST_ATTN=1`, `WW_GROUP_ATTN/ROT/WIN=1`,
`WW_DECODE_DEVICE_PAIRS=1`, `WW_GPU_COMPRESS=1`.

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

1. `wq_a` (`:2367`) and q-norm. Then `wq_b` (`:2441`, the TP-dense split under `WW_TP_DENSE=1`), and `wkv` (`:2447`)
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

- **Block size: 8,192 token positions** (`WW_CP_INDEX_BLOCK`, a multiple of 16), i.e. 4,096 rows of a ratio-2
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

## (c) Per-layer protocol (stage 1a, as built)

Native code: `native/attention_cp_index.cuh` (included in `attention.cu`); the MMA scorer gained a per-row key pointer
(`score_mma_keys(..., row_keys)`, null everywhere else). Rust: `src/attention_cp_index.rs`
(tests in `attention_cp_index_tests.rs`).

**Queueing.** Grouped decode (`WW_GROUP_ATTN=1`, production) builds a `cp_index::Batch` per layer in `forward_group`
(layers 2, 8, 14, 20). Each span's `select` projects its index queries/weights exactly as today (per-span GEMMs, so no
arithmetic changes), then `cp_index::queue` instead of scanning:

- refuses (owner scan for that span) when the score mode is not 2, during the span's back-off, when the link cannot
  be opened, or when the shard cannot be allocated (then it drops the shard and backs off `WW_CP_INDEX_BACKOFF`
  selections, default 64 ≈ 64 steps; this stops a failing allocation from evicting experts every indexed layer);
- takes the link out of the peer's pool **before** growing the shard, so the shard's `reserve(peer)` cannot reclaim
  the link it is about to use;
- grows the shard (first allocation 1.5× the need, capped at the session's planned limit; geometric after);
- records the job: key history, shard, delta to sync, picks/blocks destinations, the q/w buffers (kept alive).

A span that fails later in `apply_span` is removed from the batch before its state is reset. After the span loop and
before the grouped attention launch, `cp_index::run_layer` runs the batch (inside `Class::Indexer`). Non-grouped
decode and the `WW_DECODE_TP` path use a batch of one, run at once.

**The exchange (one per layer):**

| # | Stream | Step | Reads → writes |
|---|---|---|---|
| 0 | host | Row descriptors (`CpRow`: q, w, both key pointers, picks/blocks destinations, causal limit; 56 B per row) and shard-sync descriptors (`CpSync`, one per session with new peer rows) uploaded in one arena H2D on the owner stream. Per-side row tiles: greedy, rows × widest local history ≤ 2,097,152 (the unsharded bound). Workspaces sized per side; link growth reserved on both GPUs; owner staging + workspace from the arena | |
| 1 | owner → peer | **begin** (`ds_moe_peer_begin`): `ready` on the owner after all spans' appends, projections and the upload; the peer's legacy stream waits | |
| 2 | peer | **sync**: one `cp_sync_rows` launch copies every session's new peer-parity rows from the owner histories (P2P reads) | owner keys → shards |
| 3 | peer | **stage**: one `cp_stage_rows` launch copies q, w, key pointer (shard) and limit of every row | owner desc, q, w → peer staging |
| 4 | peer, per tile | `cp_index_ids` (compact ids), `score_mma_keys` (per-row shard), `cp_rank_positions` (global positions), the unchanged selector choice (sampled / segmented / `DeviceTopK`) for the local top-512, `cp_copy_top` **pushes** into the owner's candidate buffer; layer 20 also `cp_rank_blocks`, local top-2048, push | → owner candidates (peer half) |
| 5 | owner | **stage** (one launch) and the same tiles on the owner's blocks of the full histories (global ids) | → owner candidates (owner half) |
| 6 | peer → owner | **end** (`ds_moe_peer_end`: `done` on the peer, the owner waits; on a failed event call it drains the peer device). Also on every error path after begin | |
| 7 | owner | **merge**: `select_tile<4>` over all rows' 2 × 512 candidates and `cp_chronological<512>` writing each row to its session's picks; layer 20 adds `select_tile<16>` + `cp_chronological<2048>` → blocks. 2 (4) launches per layer | candidates → picks, blocks |

Link handling: one link per owner GPU, stored in the peer's `Pool`. It goes back to the pool after success **and when
`begin` reports unavailable** (the batch then runs the unsharded `device_select` per job); it is dropped (both devices
drained) only after a CUDA error. Reclaim under pressure (`Pool::reclaim`, `trim_index`) drops an idle link and counts
only its peer-side bytes for that device (`Link::peer_bytes`; the small owner candidate buffer is freed as well).

**Arena v2.** `WW_CP_INDEX` is on the allow-list as `Audited::Either` (`0`/`1`; test
`cp_index_runs_with_the_arena`), on this argument:

- owner arena buffers read by the peer (q, w, the descriptors) are read only between begin and end, and the owner's
  legacy stream waits on `done` (or the peer was drained) before the selection returns, i.e. before the buffers drop;
- the only owner memory the peer writes is the link's persistent candidate buffer (not arena, not pooled); the next
  exchange's peer writes wait on its `ready`, recorded after the previous merge;
- peer buffers (shards, staging, workspace) are persistent and used on the peer's legacy stream only; shard growth
  (`cudaMemcpy` + `cudaFree` on the peer) is host-synchronous.

**This must be confirmed on the GPU with `WW_DECODE_ARENA_POISON=1` (validation step 5) before any A/B is read.**
The CPU ordering model (`protocol_*` tests: vector clocks for both streams, events, host drains, a hazard check per
buffer) covers repeated exchanges, a shard reallocation and a link reclaim between exchanges, an injected failure at
sync / stage / peer tile / owner tile / end (the peer is always joined or drained before return), and two negative
controls (a missing join, an undrained shard write) that the model must catch.

**Exchange size per layer** (q/w read by the peer, candidates pushed back, layer-20 block candidates):

| | 7 rows (C1) | 42 rows (C6, 6 × 7) |
|---|---:|---:|
| q + w + descriptors to the peer (r × 16.6 KB) | 116 KB | 697 KB |
| candidates back (r × 4 KiB; layer 20 + r × 16 KiB) | 29 / 143 KB | 172 / 860 KB |
| per step (layers 2/8/14/20) | 0.69 MB | 4.1 MB |
| at the measured 54 GB/s (`experiment-ledger.md`) / at 25 GB/s | 13 / 28 µs | 76 / 164 µs |

Handshakes: **4 per step** (was 24 at six clients in the first version). The owner waits at `end` for the peer's
extra path (P2P staging, ~15–25 µs, plus the push), not for the halves themselves, which run concurrently.

## (d) Bit-identity

**Stage 1 is exact.** The merge returns the unsharded selection bit for bit, for three reasons:

- **Scores are bit-identical in score mode 2** (the BF16 MMA scorer, production decode with
  `WW_DECODE_INDEX_MMA=1`). One score per key depends only on that key's 132 bytes, the row's query and the
  weights, not on the key's column, the scanned width, the tile's row count or its MMA neighbours. The masked-lane
  rule reads row 0, which exists in both layouts. **Other modes are refused** (the split falls back to the owner
  scan, counted as `unsupported_mode`): the packed scorer (mode 1) picks its `<8>`/`<16>` variant from
  `rows ≥ 4 && width ≥ 65536 && width·rows ≥ 524288` (`attention_score.cuh:281`), so a half-width scan can round
  differently from the full one (review finding; e.g. ratio 2 at 200k: global 100k → `<8>`, local 50k → `<16>`).
- **Rank keys are unique and carry the tie rule:** score bits in `total_cmp` order, then `~position`, so equal scores
  prefer the earlier position (`index_order`; CPU twin `cp_index::order_key`).
- **Union property.** A key in the global top 512 is beaten by fewer than 512 keys overall, so also within its shard.
  It is therefore in its shard's local top 512, and the top 512 of the union is the global top 512. The same holds for
  the 2,048 candidate blocks: each eight-row block lies entirely in one shard, and the +∞ rule for the block holding the
  causal limit is applied by its owner.

Batched rows are padded to the tile's widest local history; the shorter rows see masked columns (key 0), which the
union argument already covers. CPU tests cover 5k-row histories with 1–3 score levels, ±0, −∞, NaN ordering, partial
visibility (the padded rows), and all winners on one side. Hashes must therefore match flag on vs off.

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

**Today (six × 404k).** GPU 1 holds 2.64 GB of compressed rows (sources 2/8/14 + windows 0–19), GPU 2 1.77 GB; the
expert cache fills the rest (E0 minimum free 160–520 MiB). For scale: `WW_DECODE_TP` mirrored ~2.6 GB of rows to the
peer and lost 20 % at six × 400k by displacing ~200 expert slots.

**Stage 1a adds:**

- **Shards (session-owned, not reclaimable under pressure).** Half of each long session's keys on the other GPU, first
  allocated at 1.5× the need and capped at the session's planned limit (524k tokens → 131k rows per ratio-2 source,
  262k for source 20): GPU 2 holds sources 2/8/14 for GPU 1's layers, ≤ 6 × 3 × 17.3 MB ≈ **310 MB**; GPU 1 holds
  source 20, ≤ 6 × 34.6 MB ≈ **210 MB**. They live and die with the session (like the history itself); a failed
  allocation drops the shard and backs off. `/metrics` `cp_index.shard_bytes` reports the live total.
- **Links** (reclaimable, one per owner GPU, in the peer's pool): peer staging (42 rows × 16.6 KB) plus the peer
  workspace for its largest tile, ≤ 2,097,152 × 24 B + CUB temp ≈ **50 MB** per GPU; owner candidates 42 × 61 KB ≈
  2.6 MB.
- **Owner arena**: the per-tile workspace stays ≤ ~50 MB (one tile at a time), as today.
- **Net: ≈ +0.26 GB on GPU 1 and ≈ +0.36 GB on GPU 2** at six × 404k (~20–27 slots of 13.3 MB). A tenth of what sank
  `WW_DECODE_TP`, but the fills gate decides; stage 1c (the owner drops its copy of the peer's blocks) makes the keys
  net neutral (GPU 1 400 MB instead of 480 MB, GPU 2 400 MB instead of 320 MB).

**Shard rebuilds.** A session restored from the prefix tier (or new to the flag) has no shard; its first long
exchange copies the peer's half of each key history: ~67 MB per 404k session (3 × 13.3 MB to GPU 2, 26.7 MB to GPU 1),
by P2P reads on the peer stream, **on the owner's critical path** (the owner waits at `end`). At ~25–50 GB/s that is
~1.5–3 ms once per session and source; a six-session restore wave pays ~400 MB in its first step. Counted as
`cp_index.shard_rebuilds` / `shard_rebuild_bytes` (deltas: `shard_delta_bytes`, ≤ 1 KB per session and step). Stage 1c
moves the rebuild to the prompt/restore path.

**Stage 2** (values sharded too) would balance everything at ~2.2 GB per GPU (−0.44 / +0.44 GB): a hot-set re-plan, not
a redesign.

## (f) Expected gain, with launch counts

Kernel launches of the unfiltered decode index work per six-client 404k step (6 sessions × 7 rows), counted from the
code paths with the production selectors (sampled top-512 for > 1 row; a `DeviceTopK` call counted as ~3 kernels; the
sampled rescue cascade 3–4 `select_tile` launches at 202k–404k):

| | Layers 2/8/14 (each) | Layer 20 | Per step | On the owner | Event API calls |
|---|---:|---:|---:|---:|---:|
| Unsharded today (per session: 1 tile; layer 20: tiles of 5 + 2 rows) | 66 | ~294 | **~492** | ~492 | 0 |
| Stage 1 as first committed (per session) | ~162 | ~474 | **~960** (+~470; the review counted ~650 incl. host calls) | ~460 | 96 |
| **Stage 1a** (per side: 3 tiles of ≤ 20 rows at 101k; 5 tiles of ≤ 10 rows at 202k) | 71 (owner 34, peer 35, merge 2) | ~181 (owner 88, peer 89, merge 4) | **~394** (−~100) | **~190** | 16 |

C1 404k (7 rows): unsharded 11 per ratio-2 layer and ~49 at layer 20 (82 per step); stage 1a 27 and ~41 (122 per
step, +40), with the owner's share at ~50. Host submission at ~3–4 µs per launch is therefore about neutral at six
clients and +0.15 ms at C1; the host waits ~34 ms per step in the route read-back, so it is mostly hidden.

**Six clients at 404k (~71 ms step):**

- removed from the owner: ~half of ~6.0 GPU-ms of indexer work ≈ 3.0 ms (the sampled selector's fixed kernels do not
  halve, but they now run per batch tile instead of per session);
- added: 4 handshakes × ~30–50 µs, 2–4 merge kernels per layer (~0.1–0.2 ms in total), the peer staging path (~20 µs
  per layer), and any peer legacy-stream work queued ahead of the peer half (unknown; stage 1b removes it);
- **estimate +1.5 to +2.7 ms per step (~2–4 %)**; a mixed-length batch pays for its longest session per tile (none on
  the coding fixture, where all six are ~404k).

**C1 404k:** ~0.4–0.6 ms of indexer halved, ~0.25–0.35 ms of handshakes and merges: **+0.1 to +0.3 ms (≤ 1 %)**.
**25k:** off (`WW_CP_INDEX_MIN_ROWS`, default 65,536 rows).

**Stage 2 (attention sharding)** saves at most ~3.3 ms (half of 5.6 + 0.9 attention GPU-ms) at six clients and costs
q to the peer (all 64 heads: 131 KB per row fp32, 65.5 KB BF16) plus partials back (64 × 514 floats: 131.6 KB per row)
for the 38 layers that read compressed rows: 9.5 MB per layer at 36 rows, **359 MB per step = 6.6 ms at 54 GB/s**
(3.3 ms with BF16 queries and FP16 partials), all on the critical path between the attention core and `wo_a`. Net −3
to +0 ms: not worth building for decode (agrees with the November re-estimate and with E4).

F7 (one-pass radix select / fused threshold) attacks the same ~6 GPU-ms and composes with stage 1a.

## (g) Staged plan

| Stage | Content | Effort | Validation |
|---|---|---|---|
| 1 | Split the unfiltered decode scans of layers 2/8/14/20 by block, owner keeps its full history, persistent delta-synced peer shards, exact merge | done | below |
| **1a (this branch)** | One exchange per layer for all sessions: row descriptors, one sync and one staging launch per side, row tiles across sessions, one merge for the layer | done | below |
| 1b | Peer work on a dedicated non-blocking peer stream (the `WW_STAGE_STREAM` pattern), so it never queues behind the peer's legacy-stream copies | 0.5 day | identity; nsys: no owner wait on unrelated peer work |
| 1c | The owner drops the peer's blocks: split the filtered layers 24–36 by candidate owner, prompt writes and restore uploads per block (no lazy rebuild), snapshot gather from both devices | 2–3 days | identity, prefix store/restore round trip, needles, fills |
| 2 | Values sharded, per-shard partial attention (`ds4_attn_sparse_fast_partial`, `ds4_attn_merge`), q broadcast, partials back | 1–1.5 weeks | new output class gates. **Not recommended** (f) |
| 3 | Prefix tier: block-strided restore upload and per-device snapshot gather; format unchanged, no namespace bump | 1–2 days (with 1c/2) | store on one layout, restore on the other, byte-equal payloads |
| 4 | Placement and migration: per-session parity layout, lazy shard build on restore or flag flip (1a does this), live-disk swap by whole blocks, hot-set re-plan | 2–3 days (with 1c/2) | swap/restore under load, fills, VRAM minima |

## What stage 1a implements, and what it does not

**Implemented.** `WW_CP_INDEX=1` (default 0), `WW_CP_INDEX_BLOCK` (8,192 tokens), `WW_CP_INDEX_MIN_ROWS` (65,536,
at least 32,768), `WW_CP_INDEX_BACKOFF` (64). Decode (`!target_prefill`) selections at layers ≤ 20 with a visible
history of at least the minimum, score mode 2, two-GPU runtime, no prompt-time peer scan; one exchange per layer in
grouped decode, a batch of one otherwise. Persistent peer shards per source and session (1.5× first allocation,
capped; delta sync; rollback lowers the synced count; allocation failure drops it and backs off). Exact merge for picks
and layer-20 candidate blocks. Fallbacks: mode ≠ 2, back-off, link or peer memory unavailable → the unchanged
owner-only scan; a CUDA error after begin → the peer is joined or drained and the error propagates. `/metrics`
`cp_index` (present when the variable is set): exchanges, jobs, rows, peer/owner tiles, unavailable, unsupported mode,
shard allocation failures, back-off skips, shard rebuilds and their bytes, delta bytes, live shard bytes, link bytes.

**Not implemented.** Prompts (they keep the owner scan and the TP2 peer index), the filtered layers 24–36, a dedicated
peer stream (1b), dropping the owner's copy (1c), any change to attention, KV values, windows or the prefix tier.
Sessions without the flag are untouched: no shard, no link, no batch.

## Build and test evidence (CPU only)

- `main` (`de0b787`) merged cleanly; `cargo build --release --locked --features recipe-prefill,flashinfer-prefill` and
  `cargo test ... --no-run`: ok, no new warnings.
- `CUDA_VISIBLE_DEVICES= cargo test --release ...`: 199 passed, 0 failed, 64 ignored. New since the first version:
  mode refusal, descriptor layout against the native structs, first shard allocation, `ShardState` rollback mid-block
  with rewritten keys and resync (and that a missed rollback leaves stale rows), side tiling within the key budget,
  the batched ordering model with shard reallocation, link reclaim, failing `end` and a second negative control, and
  the arena allow-list test `cp_index_runs_with_the_arena`.
- `git diff --check`: clean.

## GPU validation plan for stage 1a (≤ 2 samples per measurement)

GPUs 1 and 2 are production; every step needs an operator window with production stopped.

1. **Model-free two-GPU test**: `cargo test --release --locked --features recipe-prefill,flashinfer-prefill
   cuda_cp_index_matches_the_unsharded_scan -- --ignored --nocapture --test-threads=1`, once with
   `WW_PREFILL_SAMPLED_TOPK=1 WW_BATCH_TOPK=1` and once without. Cases: (2, 200,000 tokens, 7 rows, 8192) alone; six
   ratio-2 sessions of different lengths (150k–404k) in one batch; ratio 1 with layer-20 blocks for 404k/131k/70k
   sessions in one batch; 4,096- and 16,384-token blocks; 14 rows. Each case: partial shard sync, full exchange,
   then a rollback into the last peer block with rewritten keys and a resync. Pass: picks and blocks equal to the
   unsharded `ds4_attn_index_select` for every session, shard rows equal to the owner's.
2. **Identity**: production vs production + `WW_CP_INDEX=1` on the coding fixture (C6 404k, cold prime): all hashes
   equal; boot log shows `context-parallel decode index active`; `/metrics` `cp_index.exchanges` ≈ 4 per step,
   `unavailable` and `unsupported_mode` 0.
3. **A/B/A with `WW_STEP_TIMING=1`**, C6 404k coding (2 waves per arm), plus a C1 404k pair: forward ms per step,
   tok/s, fills per token, `shard_rebuild_bytes` in the measured waves (should be 0 after wave 0). Read against (f).
4. 400k needles 5/5; the 25k C6 phase unchanged (inactive by design).
5. **Arena poison run** (`WW_DECODE_ARENA_POISON=1`) with the flag on, one coding wave: no canary mismatch (this
   confirms the allow-list entry).
6. Faults: Xid before/after, no core, no `recovery=exhausted`; VRAM minimum free in the coding phase no lower than the
   control by more than the ~0.3 GB in (e); `shard_alloc_failures` 0.
7. If 2–6 pass: an nsys light trace of one coding wave (owner wait on `done` per layer, peer queueing) to size 1b.
