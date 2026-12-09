<!-- status: open
conclusion: Owner-only work, async prefix stores and sliced Engram return are live since r82; §4.4 (Engram early issue, ~1 s on the prime) is open.
link: ../../benchmarks/experiment-ledger.md#open-items-2026-12-09
-->
# Prompt path: owner-only work, async prefix stores, sliced Engram return (2026-12-08)

> **Measured and deployed (r82, 2026-12-08, [report](../../benchmarks/reports/r82-prefill-kernels-20261208.md) §2, §5.2–5.4).** `cuda_prompt_rebalance_matches` passed
> (C / X1 / X2 / X3 / all / C identical). Cold prime vs controls 205.6 / 205.0 / 204.7 s: `WW_PROMPT_PEER_WORK=1`
> 203.7, `WW_PREFIX_STORE_ASYNC=1` 203.4 (store gaps 2.74 → 1.03 s, 42 stores landed, 0 failed, the chunk after a
> store point not slower), `WW_ENGRAM_RETURN_SLICED=1` 203.5; with indexer v2 182.6 s. All hashes identical, decode
> flat. All three are default on in production (`tp2-r82-20261208`). Pinned host memory of the store slots was not
> sampled. The text below is the pre-measurement design.

Branch `experiment/prompt-owner-rebalance` (from `main` 79580a7 = r80 round). CPU-only work: nothing here has run on
the GPUs. Three boot-only flags, **default off**; with a flag unset every call site takes its previous path (same
calls, same arguments). Inputs: [r78 prefill profile](prefill-profile-2026-12-08.md) (per chunk: the peer idles 7–9 ms
per layer while the owner runs residual / hyper-connection (HC) / router / shared expert, ~4 ms in the owner tail;
prime classes owner-alone ~50 s, peer-alone ~26 s), [r78 report](../../benchmarks/reports/r78-quality-prefill-20261208.md)
§6 lever 3, [r80 copy hiding](prefill-copy-hiding-2026-12-08.md) (§2.1 read-back mechanism, §6 store design, §7 Engram
return; r80 report §5.1: freed copy time was taken by exposed cold-expert uploads), [c1 levers](c1-levers-2026-12-06.md)
(lever 1: shared expert on the peer; lever 2: the HC side stream).

Out of scope (another agent): the prompt indexer kernels (scorer/select, `attention.rs` indexer path,
`attention_score.cuh`, `attention_index_batch`). Nothing here touches them.

## 1. Summary

| # | Flag | What it does | Exact because | Expected on the 204 s prime |
|---|---|---|---|---:|
| 1 | `WW_PROMPT_PEER_WORK=1` | Prompt chunks: the HC projection + mix update of every fused residual boundary on the owner's side stream (the decode `WW_HC_SIDE_STREAM` mechanism), so the next branch input, the router, the x push to the peer and the attention q-path no longer queue behind them. **The shared expert, the residual and the HC projection stay on the owner device** (moving them to the peer has negative net, §2) | same kernels, same inputs, other stream; the next reader joins | **−1.2 to −2 s** (bound −3.0 s); not the −5 to −10 s of the r78 estimate (§2.5) |
| 2 | `WW_PREFIX_STORE_ASYNC=1` | Prefix-checkpoint stores: D2H on a per-device store stream into a pinned image, assembly off the engine thread, publication when the bytes landed | the image is the `encode_snapshot` byte layout, copied from the same addresses | **−2.0 to −2.4 s** (bound −2.5 s) |
| 3 | `WW_ENGRAM_RETURN_SLICED=1` | Engram `wkv` TP return (layers 1, 14): the peer's pack, the 314.6 MB copy and the owner's interleave + Engram apply in token slices (`WW_ENGRAM_RETURN_SLICES`, 1–8, default 4); the GEMMs are not sliced | element-wise pack / copy / interleave over sub-ranges; the apply is row-local | **−0.8 to −1.2 s** (the copy itself stays exposed: hiding it needs an early issue, §4.4) |

Together **−4 to −5.6 s** expected (bound ~−7.7 s), below the r78 lever-3 estimate. The r78 "residual / HC 14 s vs 1 s,
shared expert, dense halves" view counts device time, but most owner-only time is either required on the owner (it
needs the 503 MB residual streams `h`) or already overlaps the host's descriptor build (§2.2).

## 2. Item 1: owner-only work (`WW_PROMPT_PEER_WORK=1`)

### 2.1 The owner-only window per layer (r78 profile, chunk at ~218k)

Per layer the owner runs, between the dense halves and the experts (peer idle 7–9 ms): `interleave` of the `wo_b`
halves → fused `expand_prepare_v2` (FFN input) → **HC projection (`hc_proj_parts` + `hc_proj_sum`) + `mix_update`** →
`f32_to_half` → router gate + `route_topk` + read-back D2H (waits ~1.9 ms behind the 125.8 MB x push, r80 §2.1) →
shared expert (queued behind the D2H) while the host waits for the routes and builds the descriptors (~2.5 ms) → the
host launches both GPUs' expert groups. In the owner tail (peer idle ~4 ms): last collect slice → `finish_peer` →
fused `expand_prepare` (next attention input) → **HC projection + `mix_update`** → attention q-path.

Sizes at 12,288 rows (`WW_H_BF16=1`, prompt streams are BF16): `h` 12288 × 4 × 5120 × 2 B = **503.3 MB**; x (FFN /
attention input, f32) 251.7 MB, its FP16 staging copy 125.8 MB; shared expert 2304 × 5120 MXFP8 (w1, w3, w2).

### 2.2 Candidates

| Candidate | Data the peer needs | Return | Owner ms saved / layer | Cost / layer | Decision |
|---|---|---|---:|---:|---|
| (a) shared expert on the peer | exact x: the peer has only the **FP16** push (x is BF16-representable but FP16 is not: values below 2⁻¹⁴ lose bits, range ±65504), so +126 MB BF16 x on 0→1 (2.3 ms of link, the link r80 found exposed); its weights for layers 0–19: 20 × 35.4 MB = **708 MB on GPU 1 permanently** (−53 decode expert slots) or 35.4 MB H2D per layer on GPU 1's PCIe (the cold-ring link, r80 doubt 1) | `finish_peer` adds an **f32** `shared_out` (`bf16(sum + shared)`, `native/moe.cu:2434`), so a fixed-order exact return needs its own f32 collect slot: **251.7 MB 1→0 = 4.6 ms** of link, at the end of the peer's experts, beside the 126 MB collect the owner's tail waits for | ≤ 2.0 (S 0.55 ms + its GEMMs ~1.45 ms) — **but not on the critical path**: it runs while the host waits for the routes and builds descriptors (r80 §2.1: it starts when the push ends, the peer's groups ~2.5 ms later) | the peer's expert part already ends 2–4 ms after the owner's (r78): +2 ms compute on the later side, +4.6 ms return, +2.3 ms input | **Rejected** (net ≈ +4 to +7 ms per layer). Also C1 lever 1's VRAM objection holds |
| (b) HC projection + mix update off the owner's chain | none on the same GPU: a **side stream** (the projection reads `h`, writes 24 controls per row) | none | ~0.4 per fused boundary (`hc_proj_parts` reads `h`, 503 MB ≈ 0.31–0.35 ms at ~1.5 TB/s, + `hc_proj_sum` + `mix_update`), on the chain to the peer's start (FFN boundary) and to the attention start (attention boundary) | contention with the router GEMM / q-path (both memory-bound) | **Built** |
| (b′) HC projection on the peer | `h`: 503 MB per boundary (9.2 ms of link) | 24 × 4 B per row | 0.4 | 9.2 | Rejected |
| (c) residual (`expand_prepare`, Engram apply) on the peer | `h` both ways (2 × 503 MB per layer) | `h` | ~0.8–1.0 per boundary | 18 ms of link | Rejected |
| (c′) row-split residual (half the rows' streams resident on the peer) | per layer: attention-input half (126 MB) to the owner, attention-output half back, FFN-input half to the owner (the router needs all rows), the owner's routed outputs for the peer rows back | — | ~1.7 per layer (half of R) | ≥ 4 × 63–126 MB of P2P per layer + attention / MoE ownership restructure | Not built (a design, not a flag) |
| dense halves | already split on both GPUs (`wq_b`, `wo_b`, Engram `wkv`); the owner-only dense is the router gate (~0.1 ms) and the shared expert | — | — | — | nothing to move |

Why the HC side stream was decode-only: `hc_side_eligible` (`src/residual.rs`) required `!target_prefill && !b16`.
`h_bf16()` is true only on prompt chunks, so `!b16` was implied by `!target_prefill`; the BF16 projection
(`ds_hc_proj_b`) uses its own split-sum scratch (`parts`) instead of the side dense context, and the decode tail kept
only the projection output and `h_inv` alive. Nothing else in the prompt path blocks it: every reader of `mix` /
writer of `h` already joins (residual entry points, Engram apply, the layer-20 move, `HcJoinGuard`), and the
bounded-replay slice of `h` and `mix` at layer 20 follows a (joining) `prepare` (layer 20 is never fused: `next == 20`
is excluded). Decode graphs never run on prompts. The one real exclusion is the prompt lanes (`WW_PROMPT_LANES=2`):
`ds_stream()` is the lane's stream there while `ds_hc_side_begin` orders against the legacy stream; lanes keep the
legacy order.

### 2.3 What changed

- `src/prompt_rebalance.rs` `hc_tail` (`:98`): the dispatch rule (pure, CPU-tested). Prompt chunks → `PromptSide`
  under `WW_PROMPT_PEER_WORK=1` (FP32 or BF16 streams, any decode-graph mode); decode keeps the c1 rule; capture,
  graph-segment warm-up **and an entered prompt lane** → legacy.
- `src/residual.rs` `expand_prepare_to` (`:702`): uses `hc_tail`; `hc_tail_on_side` (`:539`) runs the BF16 projection
  through `projection_parts` (`:202`) and keeps `parts` with the tail (`HcPending.keep = [projection, h_inv, parts]`)
  until the join; FP32 keeps the side dense context. Counter `prompt_hc_side_tails`.
- The native side-stream protocol (`ds_hc_side_begin/end/join`, `native/residual.cu`) is unchanged.

### 2.4 Exactness and lifetime

- Same kernels (`hc_proj_parts`, `hc_proj_sum`, `mix_update`), same launch shapes, same inputs: `h` after the fused
  kernel (the side stream waits on the legacy stream's `src` event recorded after it), `h_inv`, and `mix`, which no
  other op touches until the join (attention and the MoE read only the branch input `x`; layers 37–39 `capture` and
  `trace_act` read `h`, read/read). No atomics; bit-identical.
- Buffers: `projection`, `parts`, `h_inv` are pooled prompt buffers (`rt.buffer`, no decode arena on prompts) held in
  `HcPending` until `hc_join` enqueued the legacy wait; their pool fences are recorded after it. The side stream is
  registered (`ds_create_stream`), so `WW_FREE_ALL_DEVICES=1` fences include it.
- One pending tail per thread (`HC_PENDING`): the next residual op joins first; a pending tail on GPU 0 is joined by
  the layer-20 move before GPU 1's first boundary.

### 2.5 Expected

Fused boundaries per full chunk: 21 FFN (layers 0–20) + 16 attention (`next` ∉ {1, 14, 20}, the decoder break) = 37
× ~0.4 ms ≈ **15 ms per chunk**, ≤ 3.0 s per prime. The tail now runs concurrently with the router GEMM / `f32_to_half`
(FFN boundary) and the attention `prepare` / `wq_a` (attention boundary), all memory-bound; expect 40–70 % of it:
**−1.2 to −2 s**. Owner GPU time is unchanged (the work moved streams, not devices).

## 3. Item 2: asynchronous prefix-checkpoint stores (`WW_PREFIX_STORE_ASYNC=1`)

### 3.1 Today

`prefill_prepare` (`src/model.rs:1829`) stores at the start of the chunk that begins at a checkpoint:
`store_prefill` → `PrefixCache::store` → `encode_snapshot` (pageable `cudaMemcpy` per window and per compressed row
range, each waiting for the whole legacy queue) → `Vec` → RAM tier (+ disk persist thread). 7 / 11 / 20 / 36 / 63 /
130 / 150 ms at 12k … 404k (linear in the stored length, ~0.7 GB at 404k), 0.42 s per prompt, **2.5 s per prime**,
both GPUs idle meanwhile (r78 §2).

### 3.2 Design (built)

```
store point (engine thread, before the chunk is enqueued), per device d (ascending):
  legacy(d):  ... producers of every stored byte, record src
  store(d):   wait src, ring copies (40 windows, 2 pieces when the live suffix wraps), record guard
  legacy(d):  wait guard                                  <- the next chunk overwrites the rings
  store(d):   compressed rows (values, keys) in 16 MiB pieces, record done
  host:       header and host-resident parts memcpy'd into the pinned image; returns
end of that chunk's forward (engine thread):  host waits done(d) (long complete) -> worker thread
worker:     pinned image -> Vec (0.7 GB memcpy), slot free, send
engine:     PrefixCache::land: save target, then the DSpark sidecar, in store order
```

- `AttentionState::snapshot_copy_plan` (`src/attention_snapshot.rs:134`): the parts of the `encode_snapshot(pos)`
  image in payload order (same checks; header and host-resident rows as host bytes; each live ring as
  `Window { dev, ring, start = next_pos − n, rows = n }`; each device-resident row range via
  `Rows::snapshot_part` (`src/attention.rs:745`)). `None` (synchronous store) for a device-held pending compressor row
  (`WW_DECODE_DEVICE_PAIRS`; never at chunk-aligned checkpoints) or an empty state.
- `src/prefix_store.rs`: `CopyPlan::check` (parts tile `[0, len)`), `schedule` (per device: windows, then ranges),
  `issue` (`:256`), `finish` (`:327`), the two grow-only pinned slots (`Stager::acquire` `:188`, `busy` until the
  worker copied the image out), `PIECE_BYTES` (`:232`).
- Native (`native/attention.cu:476–551`): `ds4_store_begin`, `ds4_store_window` (the ring split of
  `ds4_attn_window(.., DEVICE_TO_HOST)`, async), `ds4_store_copy`, `ds4_store_mark(guard)`, `ds4_store_wait`,
  `ds4_store_drain`, `ds4_store_pinned_alloc/free` (`cudaHostAllocPortable`).
- `src/model.rs`: `store_prefill` (`:1736`) tries `store_prefill_async` (`:1783`) when the flag is on and no prompt lane
  is in use; `finish_store_copies` (`:1816`) runs after the forward of `prefill_run` (`:1956`), at the start of every
  `step_batch` (`:1360`) and after the idle-tool store (`:1255`).
- `src/prefix.rs`: `needs_encode` (`:560`, the first half of `store`; `block` = land in-flight stores first), the
  `Inflight` queue, `push_inflight`, `land` (`:600`); `best_present` counts an in-flight key as present (`:233`);
  `restore_at`, `read_draft`, `store`, `write_draft` land (blocking) first; `Drop` lands.

### 3.3 Reuse points (r80 §6) and how each is respected

| Reuse point | Rule |
|---|---|
| **Window rings**, overwritten by the next chunk of the same session (layer *L*'s ring at layer *L*) | the ring copies are first on the store stream; `ds4_store_mark(guard = 1)` makes the ring device's legacy stream wait for them before the chunk is enqueued. Cost: the ring copies (5.2 MB, ~0.3 ms after the previous chunk's tail) |
| **Compressed rows**, append-only below the stored length, reallocated on growth | the next chunk writes only above `len` (ratio-2 pairs complete at `pos/2`, the stored count); a growth frees through `cudaFree`, which waits for the device; the prompt reserves `prompt + WINDOW` rows at `begin_prefill`, so a growth inside a prompt chunk does not occur; the host waits for every store copy at the end of the chunk that follows the store point, before any decode / suspend / drop can touch the session |
| **Pending compressor rows** | none at chunk-aligned checkpoints; host-held rows are copied into the image at the store point; a device-held row → synchronous store |
| **Prefix-wait donors / restores** | the entry is published when its bytes landed (`land`), never at enqueue; `best_present` (the prefix-wait probe) counts in-flight keys as present, so the probe answers as the synchronous store would; every lookup (`restore_at`, `read_draft`) and every synchronous store lands all in-flight stores first (blocking), so RAM-tier insertion order equals the synchronous order (CPU test) |
| **DSpark sidecar** | snapshotted synchronously at the store point (as today), written right after its target when it lands; a failed target publishes neither |
| **Pinned slots** | reused only after the worker cleared `busy`; the GPU copies into a slot are waited for before its worker starts; `GpuPending::drop` waits for un-finished copies (teardown), declared before the slots in `Model` |
| **Allocator stream tracking** | the store streams are **not** registered (`cudaStreamCreateWithFlags`): they touch no pooled / transient allocation; registered, every pooled buffer freed after a store point would wait for the whole store copy before its reuse (mock-tested) |
| **Prompt lanes** | not used with `WW_PROMPT_LANES=2` (both chunks of a pair are prepared before either runs, on lane streams): synchronous store |

The 16 MiB pieces bound how long a small D2H queued behind the store on the same copy engine (the router read-back,
r80 §2.1) can wait: one piece (~0.3–0.6 ms), not the 0.7 GB image.

### 3.4 Exactness

Stores move bytes: the image is assembled from the same device addresses and lengths `encode_snapshot` reads (ring
split identical to `ds4_attn_window`; rows `[0, len)`; host parts byte-identical; little-endian raw layout), in the
same payload order. No kernel runs. The GPU test compares the RAM tier (keys, LRU order, bytes) with the synchronous
arm, and the CPU test compares `land` against synchronous `store` entry for entry.

### 3.5 Expected

Per store point the engine thread keeps: the key hash (as today), the plan (µs), the DSpark snapshot (as today), the
ring guard (~0.3 ms of GPU). The 0.7 GB D2H (pinned, ~14–28 ms) runs under the next chunk; the 0.7 GB memcpy runs on a
worker. **−2.0 to −2.4 s** per prime. Risks: the D2H pieces still share the copy engine with the router read-backs
for the first 1–2 layers of the next chunk at the 196k–404k checkpoints (~0.1–0.3 s per prime worst case); host
memory bandwidth of the worker memcpy. Pinned host memory: 2 slots, grow-only (≤ 2 × ~1.1 GB at 404k; 1.5× growth).

## 4. Item 3: Engram `wkv` TP return (`WW_ENGRAM_RETURN_SLICED=1`)

### 4.1 Today (`ds_tp_project`, `native/parallel_dense.cu:463`)

`wkv`: 25,600 output rows × 6,144 cols, 12,288 tokens, TP halves (12,800 rows each), BF16 wire. Owner: pack input
(151 MB) → its GEMM half. Peer: input copy (151 MB, 2.7 ms) → unpack → GEMM half → `pack_bf16` (629 MB → 314.6 MB,
~0.6 ms) → owner transfer stream: **314.6 MB copy (5.7 ms)** → owner: `interleave` (reads 629 MB + 315 MB, writes
1.26 GB: ~1.4 ms) → `ds_engram_apply_b` (reads 1.26 GB `kv` + 503 MB `h`, writes `h`: ~1.4 ms) → layer 1 / 14 attention.
After the peer GEMM: ~0.6 + 5.7 + 2.8 = **9.1 ms** before layer 1 / 14 can start; the copy is fully exposed (r80 §2:
11.6 ms per chunk for both layers, r78 mislabelled it the layer-20 hand-back).

### 4.2 Design (built): slice the copy, not the GEMM

`ds_tp_project_sliced` (`native/parallel_dense.cu:547`) is `ds_tp_project` up to and including the peer's GEMM (same
buffers, launches and order; the owner's GEMM is enqueued where `ds_tp_project` enqueues it). Then for slice *k*
(tokens `bounds[k]..bounds[k+1]`, `prompt_rebalance::engram_bounds`): the peer packs that slice's elements and records
`pd[k]`; the owner's (registered) transfer stream waits `pd[k]`, copies the slice and records `od[k]`. Nothing waits on
the owner's legacy stream. The caller lands slice *k* with `ds_tp_land_slice` (`:633`: legacy waits `od[k]`,
`interleave_range` over that slice's elements) and queues its consumer, slice by slice
(`ParallelDense::project_sliced`, `src/parallel_dense.rs:442`; `Runtime::linear_dev_tp_sliced`,
`src/runtime.rs:3245`; the consumer is the row range of `ds_engram_apply(_b)`, `EngramRows::apply_sliced`, `src/engram.rs:172`). Eligible: flag
on, prompt chunk, matrix uploaded and tensor-parallel, ≥ 1024 rows; else `linear_dev` + one apply, as before. A
failure after the enqueue drains both devices (`ds_tp_drain_pair`), as `ds_tp_project` does.

### 4.3 Exactness and lifetime

- GEMMs: not sliced (one `ds_project` per side, same M, N, K: the same cuBLASLt / CUTLASS choice).
- `pack_bf16`, the copy and `interleave_range` are element-wise; the slices tile `[0, n)` in order (CPU test of
  `engram_bounds`; native argument checks).
- `apply` is row-local (one block per token and stream; the three ordered sums run over that row only), so a launch
  over rows `[t0, t1)` writes exactly those rows of the full launch.
- Buffers and events: the link's grow-only staging (unchanged); `pd[k]` / `od[k]` are the link's `WW_WOB_SLICES`
  events, created lazily on the right device; every slice is landed inside the same Rust call, before any other TP
  call on the link re-records them. `peer_wire` (input and output wire) and `home_parts` are reused by the next TP
  call only after the owner's legacy stream waited for every `od[k]` (as `ds_tp_project` waits `output_ready`).

### 4.4 Expected, and the bigger lever not built

With 4 slices: pack of slice 0 (0.15 ms) + the copy (5.7 ms; pack *k*+1 hides under copy *k*) + the last slice's
interleave + apply (0.7 ms) = 6.55 ms instead of 9.1 → **−2.5 ms per Engram layer**, −5 ms per chunk, **≈ −1.0 s**
(8 slices ≈ −1.2 s). The copy itself stays exposed. Hiding it needs the projection issued **before** layer 1 / 14:
`kv` depends only on the token ids, so the peer's half could run in layer 0's (13's) peer-idle window and its return
land under that layer's experts — but the issue would need dedicated link buffers and events (another TP call in
between re-records `output_ready` and reuses `peer_wire` / `home_parts`: +1.26 GB on the owner, +~1.2 GB on the peer),
the 151 MB input copy would collide with the x push on 0→1 (the r80 lesson), and the owner's GEMM half would move into
the owner-only window. A cheaper partial: the peer unpacks the Engram records itself (42.5 MB H2D on its own PCIe
instead of the 151 MB P2P input; same `unpack` → `pack_bf16` → `unpack_bf16` bits), −2 ms per Engram layer; GPU 1's
inbound PCIe carries the cold-expert ring. Neither is built.

## 5. Tests

- CPU (`cargo test`): `prompt_rebalance::tests::{flags_parse_strictly, hc_tail_dispatch, engram_bounds_tile_tokens_in_order,
  engram_sliced_only_on_wide_tp_prompt_calls, stats_absent_unless_a_flag_is_on}`;
  `prefix_store::tests::{plan_tiles_the_image_and_schedules_windows_before_ranges_per_device, pieces_tile_each_range_in_order,
  slots_are_reused_only_after_their_worker_finished, slot_capacity_grows_geometrically_and_never_shrinks}`;
  `prefix::tests::async_store_lands_in_order_when_its_bytes_arrive` (in-flight key counts as present for the prefix-wait
  probe; non-blocking land keeps an unready store and everything behind it; a lookup waits for the bytes (30 ms) and
  finds the entry; target then sidecar; tier equal to the synchronous sequence entry for entry, order and bytes; a
  failed or vanished worker publishes nothing); the existing `residual::tests::hc_side_*` (decode rule unchanged).
- Mock harness (`env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>`), each with `WW_FREE_ALL_DEVICES=1` and `=0`:
  - `prefix-store`: the store stream waits for the producers; a wrapping live suffix is two copies with the right
    ring offsets, a non-wrapping one is one; the legacy stream waits the ring copies (guard) but not the row copies;
    `done` follows every copy; marks are released by `ds4_store_wait`; the pool's reuse fence does not include the
    store stream; invalid arguments queue nothing. **Negative controls**: without the guard the legacy stream is not
    ordered after the ring copy; a copy on a stream that did not wait for the producers starts before them.
  - `engram-return`: invalid slice plans are refused before anything is queued; input copy + 4 slice copies with exact
    byte ranges tiling the bf16 landing; slice *k*'s copy waits only for the peer's pack of slice *k* (slice 0 leaves
    before the last slice is packed); the owner's legacy stream is not held by the return; landing *k* waits copy *k*,
    interleave then apply per slice, the apply of slice 0 runs before the last slice landed; with stream tracking the
    owner transfer stream is in the reuse fence. **Negative control**: the unsliced `ds_tp_project` consumer waits for
    the whole return.
  - Mutation check (done once, not committed): dropping the ring guard (`ds4_store_mark` ignoring `guard`) and landing
    every slice on the last slice's event each abort the harness at the corresponding assertion.
- GPU, ignored: `model::batch::tests::cuda_prompt_rebalance_matches` (weights): a 3 × 12288 + 77-token prompt through
  arms C / X1 / X2 / X3 / all / C on one model (12,288-row prompt chunks through the full layer body): identical
  greedy tokens, KV and DSpark snapshots at every checkpoint, and RAM prefix tier (keys, LRU order, bytes) against C;
  the two C arms agree; each on arm counts its path (`prompt_hc_side_tails`, `prefix_store_async` = `landed`,
  `failed` 0, `engram_return_sliced`) and the off flags count nothing.

## 6. REVIEW-CHECKLIST

- [ ] Flags unset: `hc_tail` returns the c1 decode rule (`hc_side_eligible` is `hc_tail(true, false, …) == DecodeSide`,
      the existing tests pass unchanged); `store_prefill` never calls `store_prefill_async`;
      `linear_dev_tp_sliced` returns `Ok(None)` before allocating; `/metrics` has no `prompt_hc_side_tails` /
      `prefix_store_*` / `engram_return_*` keys.
- [ ] Prompt HC side: every reader of `mix` / writer of `h` in `forward_layers` joins first (residual entry points,
      Engram apply, layer-20 move, `HcJoinGuard`); the bounded-replay slice follows a joining `prepare`; lanes and
      captures stay legacy; `parts` kept until the join on every path of `hc_tail_on_side`.
- [ ] Store: ring guard before the chunk is enqueued; host wait for every store event after that chunk's forward and at
      every step start; `best_present` counts in-flight keys; every tier read lands first; synchronous `store` lands
      (blocking) before inserting; failed copy / worker publishes neither target nor sidecar; store streams
      unregistered; pinned slots freed only when not busy and after pending stores waited.
- [ ] Engram: GEMMs unsliced; bounds validated natively; `pd`/`od` created on the right device; all slices landed in
      the same call; drain on error; the apply launch per row range uses the right `h` (BF16 elements) and `kv`
      offsets (`t0 · 4 · DIM`, `t0 · 5 · DIM`).
- [ ] No new `cudaStreamSynchronize` / `cudaDeviceSynchronize` on the per-layer path (error paths only); the store's
      host waits are at chunk end, on events already complete.
- [ ] Indexer kernels and `attention.rs` indexer path untouched.
- [ ] `gen_override.py` EXTRA has the four keys; `override.yml` regenerated (161 production, 118 experimental).
- [ ] Secrets: no `sk-` in the diff.

## 7. A/B plan (GPU agent)

Build (worktree `/tmp/ds4-prompt-balance`, branch head):

```
cd /tmp/ds4-prompt-balance && docker build --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" \
  -t ds4-flash-rs:prompt-rebalance-20261208 .
```

Identity first (GPUs 1, 2; production stopped):

```
cd /tmp/ds4-prompt-balance
set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WW_TEST_PACK=<pack> \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
  cuda_prompt_rebalance_matches -- --ignored --nocapture
```

Cold arms (r80 driver: copy `arm.sh`, `session.sh`, `check.py`, `needle_hash.py`, `prime_chunks.py`,
`core-compose.yml`, `nsys-light.yml` from `benchmarks/results/agents/r80-20261208`, set `O`), **order C / X1 / X2 / X3 / C**,
each a fresh boot with an empty prefix tier; two samples max per GPU measurement, ±8 % noise band quoted:

```
O=benchmarks/results/agents/prompt-rebalance-20261208
I="WT=/tmp/ds4-prompt-balance,WW_IMAGE=ds4-flash-rs:prompt-rebalance-20261208"
env -u SHELLOPTS bash $O/session.sh \
  "PC1:primet,$I,WW_PREFILL_TIMING=1" \
  "PX1:primet,$I,WW_PREFILL_TIMING=1,WW_PROMPT_PEER_WORK=1" \
  "PX2:primet,$I,WW_PREFILL_TIMING=1,WW_PREFIX_STORE_ASYNC=1" \
  "PX3:primet,$I,WW_PREFILL_TIMING=1,WW_ENGRAM_RETURN_SLICED=1" \
  "PC2:primet,$I,WW_PREFILL_TIMING=1" \
  "QC1:prompts,$I" "QXA:prompts,$I,WW_PROMPT_PEER_WORK=1,WW_PREFIX_STORE_ASYNC=1,WW_ENGRAM_RETURN_SLICED=1" "QC2:prompts,$I" \
  "AC1:abxn,$I" "AXA:abxn,$I,WW_PROMPT_PEER_WORK=1,WW_PREFIX_STORE_ASYNC=1,WW_ENGRAM_RETURN_SLICED=1" "AC2:abxn,$I"
```

- `primet`: six-client 404k cold prime wall (`prime_wall_s`) and the per-chunk host split
  (`benchmarks/harness/analysis/prefill_timing.py`): X2 removes the 7–150 ms gaps between chunks (prime span − sum of
  chunk `total_ms`: 2.6 s → ~0.2 s); X3 lowers `engram_apply_ms` (14.3 ms per chunk at r80) and `attention_ms` of layers 1 /
  14; X1 lowers `expand_ms` / `moe_ms` slightly. Per-layer owner / peer ms: one `primens` arm each for C and X1
  (`CAPS="100:8"`, `nsys_prefill.py`): owner-alone and peer-alone per chunk, the HC kernels on a second stream of GPU 0
  overlapping the router / q-path, the Engram return as 4 copies with the interleave + apply between them.
- `prompts`: single-prompt TTFT at 60k / 196k / 505k (r80 controls 4.79–5.18 / 15.67–16.82 / 45.79–48.68 s).
- `abxn`: prime hashes 6/6, C6, C1, 25k identical to the controls and the 100k needle hashes = r68c (r79 class);
  decode phases unaffected (no flag acts on decode: X1 only on `target_prefill` boundaries, X2 only at prompt
  checkpoints, X3 only on prompt `wkv` calls).
- Gates: hashes identical everywhere; per item against both controls: X1 ≤ −1 s, X2 ≤ −1.5 s, X3 ≤ −0.6 s (expected
  −1.2 to −2 / −2.0 to −2.4 / −0.8 to −1.2); `/metrics`: `prompt_hc_side_tails` ≥ 37 × chunks, `prefix_store_async`
  = 6 × 7 stores with `landed` equal and `failed` / `sync_fallback` 0, `engram_return_sliced` = 2 × 198 (the chunks
  of ≥ 1024 rows: 32 × 12288 + 10752 per prompt); Xid count unchanged; no `FAULT-*` / `HANG-*` / core; boot / VRAM unchanged except ~2 GB pinned
  host memory under X2.

## 8. Doubts

1. **Item 1 contention.** The side tail reads 503 MB beside the router GEMM / `f32_to_half` / q-path. If those slow
   by more than the tail's 0.4 ms the gain vanishes; the nsys arm shows it. The bigger owner-only items (shared
   expert, residual) are structurally the owner's.
2. **Item 2 copy engine.** The store's D2H pieces share GPU 0's / GPU 1's D2H engine with the router read-backs for the
   first layers of the next chunk at the large checkpoints. 16 MiB pieces bound each wait; if `router_wait` /
   `moe_ms` of the chunks after 196k / 393k / 404k checkpoints rise visibly, try 4 MiB pieces.
3. **Item 2 `cudaFree` reliance.** A compressed-row growth inside the chunk after a store point (not expected:
   prompts reserve their length) relies on `cudaFree`'s device-wide wait (as r80 did for the attention scratch).
4. **Item 3 is the small half** of the Engram cost: the 5.7 ms copy stays exposed. §4.4 has the early-issue design.
5. **Pinned memory**: two slots up to ~1.1 GB each at 404k (1.5× growth); the host keeps a 32 GB reserve.
6. The GPU identity test compares outputs at checkpoints and greedy tokens, not per-layer activations; any difference
   in `h` reaches the KV of later layers, so a silent per-layer difference that leaves all KV bytes and tokens equal is
   not credible, but it is not a per-layer proof.
