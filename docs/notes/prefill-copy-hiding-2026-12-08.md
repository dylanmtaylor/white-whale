<!-- status: rejected
conclusion: Prefill lever 1, hiding the exposed prompt copies (`WW_PREFILL_COPY_HIDE`); rejected in r80.
link: ../../benchmarks/reports/r80-prefill-round-20261208.md
-->
# Prefill lever 1: hiding the exposed prompt copies (`WW_PREFILL_COPY_HIDE`, 2026-12-08)

> **r80 GPU result (2026-12-08):** identity tests pass; prime −0.8 s against the controls (gate −10 s), `SLICES=16` +3 s. The x push now overlaps the cold-expert H2D ring uploads: exposed P2P −32 ms per chunk, exposed H2D +41 ms (doubt 1). Rejected; [r80 report](../../benchmarks/reports/r80-prefill-round-20261208.md) §5.1.

Branch `experiment/prefill-copy-hiding` (from `main` 66b49bd = production r77 + the r78 prefill profile). CPU-only
work: nothing here has run on the GPUs yet. Default off; with the flag unset every call site takes its previous path
(same calls, same arguments). Inputs: [r78 prefill profile](prefill-profile-2026-12-08.md),
[r78 report §5–6](../../benchmarks/reports/r78-quality-prefill-20261208.md), and the r78 nsys sqlite exports in
`/tmp/r78/nsys` (re-queried for this note; they embed the API key and are not committed).

## 1. Summary

| # | Copy (r78, per full chunk at 218k) | Exposed | What changes under the flag | Expected on the 204-chunk prime |
|---|---|---:|---|---:|
| 1 | MoE x staging owner → peer, 125.8 MB × 20 | 38.8 ms | Issued **after the router read-back** instead of before it, in 8 row slices on the same stage stream | **≤ −7.9 s** |
| 2 | Head-parallel mirror on the owner's legacy stream: picks 25.2 MB × 18, pages 7.3 MB × 20 | 8.2 + 2.6 ms | Owner copy stream (owner heads overlap it); picks copied only when they changed (3 of 18) | −1.4 s (picks), owner-side only for the pages |
| 3 | Layer-20 hand-off 503 MB (`cudaMemcpyPeer` + host `cudaStreamSynchronize`) | 9.3 ms (+ ~6 ms host blocked before the copy, +0.55 ms launch gap after) | Stream-ordered on a registered destination copy stream, sliced, no host wait | 0 to −2 s (depends on how much of the next chunk's owner-only start overlaps it) |
| 4 | Prefix-checkpoint stores between chunks | 2.5 s per prime | **Not implemented** (design in §6) | (−1 to −2 s possible) |

Expected total **−9 to −11 s** on the 204 s prime; the gate (−10 s) is reachable but not certain. Two r78
attributions are corrected (§2): the "unsliced x broadcast" cost is not the link time itself but a copy-engine
head-of-line block of the router read-back, and the "layer-20 hand-back, 314.6 MB × 2" is the Engram `wkv`
tensor-parallel return at layers 1 and 14 (not moved here; §7).

## 2. Copy inventory (prime, per full chunk)

Measured from the three r78 captures (`N-p20/p100/p188.sqlite`, 8 + 8 + 5 full chunks; numbers are per chunk at
218k unless noted). "Exposed" = no kernel on either GPU while the copy runs (union over the copy's interval).
Streams: CUPTI files a peer copy under the source device's context, so the stream ids in the capture are not the
issuing streams; the issuing stream below is from the code. File:line are on this branch.

| Copy | Size × per chunk | Link / exposed ms | Issued from (file:line) | Stream | Consumer | Moved? |
|---|---|---:|---|---|---|---|
| MoE x staging (half x, owner → peer) | 125.8 MB × 20 | 46.4 / 38.8 | `moe.rs` `forward` (`WW_EARLY_STAGE`, 7888) → `moe.cu` `ds_moe_peer_stage_early` (2891) | link `x_stream` (peer, non-blocking, `WW_STAGE_STREAM=1`), after `x_free` (peer legacy) and `x_src_ready` (owner legacy, right after `f32_to_half`) | peer expert groups (`recipe_rows`/`dof_gemm`), every row | **yes (1)** |
| Router read-back (packed routes, D2H) | 0.59 MB × 20 | — (blocked) | `moe.rs` `RouterRead::start` → `ds_moe_router_start(_up)` (prompt reads stay on the legacy stream) | owner legacy | host route wait (`read.scores`), then the shared expert queued behind it | ordering only |
| Expert-output collect (peer → owner) | 31.5 MB × 80 (4 slices / layer) | 46.0 / 17.9 | `moe.cu` `peer_collect_copy` (2272) | link `xfer` (owner) | `finish_peer` per slice | no (already sliced) |
| Attention-output halves (peer → owner) | 15.7 MB × 80 | 22.7 / 15.3 | `parallel_dense.cu` 276 (`WW_WOB_SLICES`) | owner transfer | owner `interleave` | no |
| `wo_b` input halves (both ways) | 25.2 MB × 80 each | 38.7 + 38.0 / 9.7 + 9.6 | `parallel_dense.cu` 234 / 248 | owner / peer transfer | per-slice GEMMs | no |
| **Engram `wkv` TP return** (r78: "layer-20 hand-back") | 314.6 MB × 2 (layers 1, 14) | 11.6 / 11.6 | `engram.rs` 128 `linear_dev` → `parallel_dense.cu` `ds_tp_project` 502 | owner transfer | `interleave`, then `ds_engram_apply` | no (§7) |
| Engram `wkv` TP input | 151.0 MB × 2 | 5.6 / 0 | `parallel_dense.cu` 484 | peer transfer | peer half GEMM | no (hidden) |
| Layer-20 hand-off of the four residual streams (+ `mix`) | 503.3 MB × 1 | 9.3 / 9.3 | `batch.rs` 796 → `runtime.rs` `move_activation` (2410) → `dense.cu` `ds_copy_peer_f32` (750: `cudaMemcpyPeer` + `cudaStreamSynchronize`) | legacy peer copy, host blocked | layer 20 `hc_proj_parts` (GPU 1) | **yes (3)** |
| Head-parallel picks mirror (owner → peer) | 25.2 MB × 18 (layers 2–19) | 8.1 / 8.1 | `attention.rs` `apply_span` → `attention.cu` `ds4_attn_flash_peer_rot` (1090) → `ds4_attn_flash_mirror` (1032) | **owner legacy** | peer flash heads (`flash_indices`) | **yes (2)** |
| Head-parallel page mirror (window + compressed) | 7.3 MB × 20 | 2.6 / 2.6 | same | owner legacy | peer flash heads | **yes (2)** |
| Wide-index selected keys (indexer layers) | 14.6–16.2 MB × ~3 | 0.8 / 0.8 | `attention_peer_index.cuh` 161 | owner legacy | peer index scorer | no (small) |
| `wq_b`-side TP input (attn_q) | 31.5 MB × 20 | 11.2 / 0 | `parallel_dense.cu` | transfer | peer GEMM | no (hidden) |
| Cold experts, pinned host → each GPU | 13.3 MB × ~350 per GPU | 81 + 84 / 9.9 + 9.7 | `moe.cu` cold ring (`ds_cold_stage`) | cold streams | expert groups | no |
| `x_full ← x_home` D2D (`wo_b` TP, each GPU) | 201.3 MB × 20 per GPU | 5 + 5 / 4 + 4 | `parallel_dense.cu` 226 / 239 (`cudaMemcpy2DAsync`, legacy) | legacy | owner / peer half GEMM | no (kernel change) |
| Engram records upload (pageable `cudaMemcpy`) | 42.5 MB × 2 | 2.8 / 2.8 | `engram.rs` `ds_engram_unpack` | legacy, host-synchronous | `ds_engram_unpack` | no (small) |
| Prefix-checkpoint store (D2H, pageable `cudaMemcpy` per buffer) | ~0.7 GB at 404k | 2.5 s per prime (between chunks) | `model.rs` `prefill_step` 1546 → `store_prefill` 1508 → `prefix.rs` `store` 510 → `attention_snapshot.rs` `encode_snapshot_with_tail` 59 → `attention.cu` `ds4_attn_read` | legacy, host-synchronous | host RAM tier (disk write already in the background) | no (§6) |

### 2.1 Why the x staging is exposed (the real mechanism)

The staging already runs on its own non-blocking peer stream (round 30) and starts right after `f32_to_half`, so it
should overlap the owner's router and shared expert. It does not: in **all 431 matched layers** of the three
captures, the router read-back D2H (0.59 MB, owner legacy stream) starts 1 µs after the x push ends
(median 1.95 ms, range 1.84–2.11 ms after its `route_topk`), i.e. it waits for the copy engine behind the push.
Everything behind it waits too: the host blocks in `cudaEventSynchronize` (route wait) for the whole push, and the
shared expert (`unpack_weight`, `quantize_input`) is queued behind the D2H on the same legacy stream and starts
0.03 ms after the push ends. The peer's expert groups are launched by the host after the routes arrive, ~2.5 ms
later. So per layer ~1.94 ms of owner work and of the peer's start is lost: **38.9 ms per chunk**, which is the
38.8 ms "exposed" in r78 (`benchmarks/harness/analysis/nsys_readback_stall.py`: D2H start − top-k end, D2H start − push
end, per layer). Slicing alone does not remove it (the D2H would wait for at most one slice instead of all of
them, ~0.3 ms); ordering the push behind the read-back does.

### 2.2 What the peer needs

The peer's expert work in a full-slot prompt layer is one recipe group per device (`whole_layer_groups`), built from
host descriptors that cover all tokens routed to the peer's experts in expert-major order: it gathers arbitrary rows
of x. No peer kernel can start on a prefix of the rows, and the routes (host read-back) gate the launch anyway. So
the slices are not consumed per slice: one event after the last slice, as before. Per-slice events would need the
peer's groups split by token range, which changes the job partition (not in scope, and the launches would grow).

## 3. The changes (flag on)

### 3.1 MoE x staging (`src/moe.rs` `stage_hidden`, `native/moe.cu` `ds_moe_peer_stage_sliced`)

`forward` no longer stages at the link open when the flag is on (`hidden_stage`); it stages right after the router
read-back is queued: after `cache.router.start(...)` in the GPU-router branch (and after a prelaunched read-back),
after `router.start(&logits)` in the overlap-router branch, after the synchronous logits read in the third branch,
and before `forward_prompt_device` (device descriptors, not production). A last call after the routing block makes
sure the staging happens before `ds_moe_peer_stage_bytes` looks for the early copy on any future branch.

The native call is `ds_moe_peer_stage_early` with `WW_STAGE_STREAM=1`, plus slices:

```
peer legacy:   ... record x_free
owner legacy:  f32_to_half, gate GEMM, top-k, read-back D2H, record x_src_ready, [shared expert ...]
x_stream:      wait x_free, wait x_src_ready, copy slice 0..n-1 (row order), record x_staged
peer legacy:   wait x_staged, [expert groups, launched by the host after the routes]
```

Slices: `WW_PREFILL_COPY_HIDE_SLICES` (1–16, default 8): 8 × 1536 rows × 10,240 B = 15.7 MB each
(`ds_copy_hide_slice`: `[rows·i/n, rows·(i+1)/n)`, mirrored by `copy_hide::slice_plan`). They bound how long any
copy that becomes ready on the same engine during the push (cold-expert uploads, which now start while the push
runs) waits: one slice (~0.3 ms) instead of the whole push.

Expected: the read-back completes ~0.2 ms after the top-k, the shared expert and the host's descriptor build start
~1.9 ms earlier per layer; the push ends ~0.2 ms later than today (it now follows the gate GEMM and top-k), still
before the host can launch the peer's groups (~2.5 ms after the routes). Upper bound −38.9 ms per chunk; on the
prime ≤ −7.9 s.

### 3.2 Head-parallel mirror (`src/attention.rs` `apply_span`, `native/attention.cu`)

`ds4_attn_flash_peer_rot_hidden` = `ds4_attn_flash_mirror_hidden` + the peer heads:

```
owner legacy:  ..., flash pages (window, compressed), record flash_src_ready, [owner heads], wait flash_copied (join)
peer legacy:   ... record flash_dst_ready, ..., wait flash_copied, peer heads
mirror stream: wait flash_src_ready, wait flash_dst_ready, page copies, [picks copy], record flash_copied
```

The mirror stream is per owner device, created with `ds_create_stream` (registered for the all-device fences).
Before: the owner's legacy stream waited for `flash_dst_ready` (peer progress) and ran the copies itself between its
page build and its heads. Now its heads overlap the copies (they read the same page slices and picks, read-only; the
copy reads only `[swa, q)` of the scratch, the heads write only `q`, `result`, `lse` and the index slices after it),
and the owner joins `flash_copied` after queueing its heads (`ds4_attn_flash_peer_join`), so the next owner writer
of the sources (next layer's pages, next selection, a scratch growth) is ordered after the copy.

Picks reuse (`copy_hide::PeerPicks`, `Runtime::peer_picks`): the index picks change only at the selection layers
(2, 8, 14 in the prompt path; `source()`), yet r78 copies them at every layer 2–19. The peer now keeps one persistent
picks buffer per runtime (pooled `Dev` on the peer, grown by replacement, released with the other prompt buffers in
`Runtime::release_prompt_buffers`) and the copy is skipped when the held copy's key equals the wanted one:
`PicksKey { epoch, state, src, src_dev, dst_dev, pos, batch, width }`, where `epoch` is bumped by every index
selection (`select()` entry and the selection block of `apply_span`), and a selection layer always copies. The key
is invalidated before the call and re-held only after the mirror and join were queued without error. 15 of 18 picks
copies skipped per chunk (−6.8 ms per chunk exposed, −1.4 s per prime). The page copies stay (they change every
layer); with the copy stream the peer still waits for them, so their gain is owner-side only.

### 3.3 Layer-20 hand-off (`src/runtime.rs` `move_activation`, `native/dense.cu` `ds_copy_peer_f32_hidden`)

```
source legacy (GPU 0):  layer 19 expand, record src_ready
dest legacy (GPU 1):    record dst_free, wait done, [layer 20 hc_proj_parts ...]
hand-off stream (GPU 1, registered): wait src_ready, wait dst_free, 8 slices (256 B granules), record done
host:                   returns at once (no cudaMemcpyPeer, no cudaStreamSynchronize)
```

Both `h` (503 MB) and `mix` take it. Without stream tracking (`ds_track_streams()` false: neither
`WW_FREE_ALL_DEVICES=1` nor async transients) it returns 1 and the caller takes the synchronous copy (counted
`prefill_copy_hide_handoff_sync`): only the tracked fences order the dropped source's reuse after the copy.

## 4. Exactness

Every change moves the same bytes from the same source addresses to the same destination addresses before the same
consumers; no kernel, launch shape or arithmetic changes. The x slices tile `[0, bytes)` exactly (CPU test against
the native plan); the picks skip only when the peer buffer holds bytes copied from the same picks buffer with no
selection anywhere in between (the epoch is process-wide, so even another session's selection forces a copy);
the hand-off slices tile the `n` floats. The default path is unchanged: with the flag unset `hidden_stage` is false,
`apply_span` allocates the per-call peer picks and calls `ds4_attn_flash_peer_rot` with the same arguments,
`move_activation` takes `ds_copy_peer_f32`, and `picks_written()` is a no-op. The native `Buffer` gained one event
field (`flash_src_ready`), unused on the default path.

## 5. Lifetime and ordering

- **New streams** (`x_stream` already existed; per-owner mirror stream; per-destination hand-off stream) are all
  created with `ds_create_stream`, so `join_readers` (deferred `ds_free`, pool reissue snapshots,
  `ds_scratch_snapshot`) sees them under `WW_FREE_ALL_DEVICES=1`. They live for the process (like the other side
  streams).
- **Peer-written buffers**: x staging writes the link's persistent `x_early` (grow-only, freed only by
  `ds_moe_peer_release` after draining both devices); the mirror writes the peer's persistent attention scratch, the
  persistent peer page store and the persistent `PeerPicks` buffer (or, when the picks cache does not apply, the
  per-call pooled picks buffer exactly as today); the hand-off writes a pooled destination whose first reader is the
  destination legacy stream after `done` and whose return to the pool is fenced by the tracked streams. No new
  non-persistent peer-written buffer is read by a different stream than before.
- **Sources**: x half is held by `forward` until after `PeerWork::finish` (the owner waits for the peer's `done`,
  which follows `x_staged`); the mirror sources are joined by the owner's legacy stream right after its heads; the
  hand-off source is dropped at return and its reuse waits for the all-stream fence (which includes the hand-off
  stream). A peer scratch growth in the mirror drains the mirror streams first (the old buffer may still be a copy
  target); the owner scratch is freed only through `cudaFree`, which synchronizes the device.
- **Errors**: x staging and the hand-off drain their stream if a copy was issued and a later call failed
  (`UnjoinedTransfer` / explicit `cudaStreamSynchronize`); a failed mirror or join drains both GPUs
  (`ds4_attn_drain_pair`), as before; the picks key stays invalid after any error.
- **No new host syncs on the chunk path**: none of the three adds a host wait; the hand-off removes one per chunk.
  (The mirror's growth drain is a host sync on the rare growth of the peer scratch.)
- **The LSE fix** (`flash_lse_fits`, `stride_out_lse`) is untouched: the heads launch code is the same function.
- **VRAM**: +25 MB on GPU 1 for the persistent picks; the hand-off can leave the previous `h` (503 MB on GPU 0)
  unreissuable until its fence completes, so the pool may allocate a second `h`-sized buffer once (it then
  alternates). The x staging needs no new memory.

## 6. Prefix-checkpoint stores (not implemented)

`prefill_step` stores the session's KV snapshot at a checkpoint **immediately before that session's chunk that
starts at the checkpoint**, synchronously: `encode_snapshot_with_tail` reads each window ring, the four compressed
sources and their pending rows with pageable `cudaMemcpy` D2H (each waits for the whole legacy queue of its
device), into a freshly reserved ~0.7 GB `Vec` (404k). The reuse points that an asynchronous store must respect:

1. **Window rings** (40 × ≤ 127 rows × 512 × 2 B = 5.2 MB): overwritten by the very next chunk of the same session
   (layer *L*'s ring at layer *L*), i.e. within milliseconds. They must be captured first (D2D into a staging buffer
   on each legacy stream, ~0.2 ms, or D2H before the chunk).
2. **Compressed sources** (values + keys, ~0.7 GB at 404k): append-only below `pos` (the next chunk writes rows
   ≥ `pos`), but a growth reallocates them (`GpuBuffer::writable` → `Buffer::grow` → `cudaFree`). An async D2H of
   rows `[0, pos)` is safe until the next growth of that source; the growth must first wait for the store's event.
3. **Pending compressor rows**: none at chunk-aligned checkpoints (multiples of 12288 and of the ratios).
4. **Readers of the store**: the RAM tier insert and the prefix-wait donors (`PendingPrefix`, `WW_PREFIX_WAIT_MS`)
   expect the entry right after the store point; a delayed insert changes their timing (correct, but a scheduler-side
   change in `model.rs`).

A design: at the store point, D2D the rings into a per-session staging buffer on each legacy stream, then queue the
source and staging D2H copies on a registered copy stream into pinned host memory after an event from each legacy
stream; the session keeps a `PendingStore` (pinned buffers, events) that is completed (event wait + `Vec`
assembly + `prefix.save`) at the next `prefill_step` of any session or before any other access to that session
(suspend, snapshot, drop), and source growth joins it. Not done here: it is ≤ 2.5 s, it touches `model.rs`
`prefill_step` / the prefix-wait machinery that the chunk-interleaving work is changing, and its lifetime surface
(suspend / resume / cancel while a store is pending) needs its own review. A cheaper partial (pinned bounce + copy
stream instead of pageable `cudaMemcpy`, still synchronous) would cut the D2H part only.

## 7. Not moved (next levers)

- **Engram `wkv` TP return**, 314.6 MB at layers 1 and 14, 11.6 ms per chunk fully exposed (−2.4 s per prime if
  hidden). Hiding it needs the peer's projection in row slices with per-slice returns (as `WW_WOB_SLICES` does for
  `wo_b`); that is exact only if `ds_project` gives identical rows for a smaller M in this mode, which must be checked
  on the GPUs (cuBLASLt may pick another algorithm per M, cf. the r78 `WW_CUBLAS_WORKSPACE_MIB` finding).
- `x_full ← x_home` D2D in the `wo_b` TP path (201 MB per GPU per layer, ~8 ms per chunk exposed in total): the
  GEMM could read the owner half in place (kernel / layout change).
- Owner tail after the last collect slice (r78 lever: start the tail on the first slices), Engram records upload
  (2.8 ms), wide-index keys (0.8 ms).

## 8. Tests

- CPU (`cargo test`): `copy_hide::tests::{flag_parsing_is_strict_and_slices_are_bounded,
  x_slice_plan_partitions_rows_in_order_and_matches_native, handoff_rows_use_256_byte_granules,
  picks_copy_needed_only_after_a_selection_or_a_key_change, stats_map_every_native_counter}`.
- Mock harness (`env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>`), case `prefill-copy-hide`, run with
  `WW_FREE_ALL_DEVICES=1` and `=0`:
  - x staging: a read-back D2H is queued on the owner's legacy stream first; for 4 / 1 / 64 slices every slice runs on
    the one stage stream (not legacy), after the read-back and the peer's readers, in row order, tiling source and
    `x_early` exactly; the owner's legacy stream is not held; the peer waits past the last slice; the consumer gets
    the early copy with no further copy; capacity checked before issue; a failed slice drains the stream.
    **Negative controls**: fault 1 (peer released after the first slice) and fault 2 (no source wait) are caught by
    the same checks.
  - hand-off: 8 slices on the registered destination stream after both legacy streams, no host wait, the
    destination waits past the last slice, and `ds_scratch_snapshot` (the reuse fence of a dropped source) is
    ordered after the copy; **negative control**: a copy on an unregistered stream is not covered by the same
    fence. Without tracking: declined (1), nothing issued.
  - mirror (flashinfer archives): pages (+ store) + picks on the owner's copy stream after both legacy streams, the
    owner not held until the join, the peer waits past the last copy, `copy_picks` 0 skips only the picks;
    **negative control**: fault 3 (peer released before the picks copy) is caught; a peer scratch growth drains the
    copy stream.
- GPU, ignored:
  - `copy_hide::tests::cuda_prefill_copy_hide_copies_match` (no weights): one 12288-row chunk; x staging (sliced
    8/3/16/1) vs `ds_moe_peer_stage_early`, hand-off (503 MB) vs `ds_copy_peer_f32`, mirror (pages, page store,
    picks at pos 233,472, `copy_picks` 1/0) vs `ds4_attn_flash_mirror`: byte-identical destinations; each with a
    late producer (20 ms spin on the source's legacy stream) and a consumer on the destination's legacy stream
    queued right after, which must see the late data; negative control: x staging without its source wait must miss
    it.
  - `model::batch::tests::cuda_prefill_copy_hide_matches` (weights): A/B/A (flag forced off / on / off) on one
    model, a 3 × 12288 + 77-token prompt: identical greedy tokens and identical target + DSpark snapshots at every
    prefix checkpoint; the off arms must agree with each other; the on arm must count x stages, mirrors, skipped
    picks and hand-offs.

## 9. REVIEW-CHECKLIST

- [ ] Flag unset: `hidden_stage == false`, `apply_span` takes `ds4_attn_flash_peer_rot` with the per-call picks,
      `move_activation` takes `ds_copy_peer_f32`; `/metrics` has no `prefill_copy_hide_*` keys.
- [ ] Every new stream comes from `ds_create_stream` (`x_stream`, `mirror_streams[dev]`, `handoff_streams[dev]`).
- [ ] x staging: `x_src_ready` is recorded after `router.start` on every branch that has a read-back; the safety call
      after the routing block runs before `ds_moe_peer_stage_bytes`; `prepare_peer(EarlyInput)` still precedes it.
- [ ] `x_early` (persistent) is the only peer-written destination; the peer legacy stream waits `x_staged` before
      the expert groups (the threaded worker launches them later on the host).
- [ ] Mirror: the copy stream waits both `flash_src_ready` and `flash_dst_ready`; the peer waits `flash_copied`
      before its heads; the owner joins after its heads and before any later writer; the join failure drains both.
- [ ] Picks skip: epoch bumped at every selection (both `select()` and the selection block), key re-held only after
      success, any key field change copies, a selection layer always copies.
- [ ] Peer picks buffer: persistent `Dev` in `Runtime`, replaced (key cleared) on size/device change, released in
      `release_prompt_buffers` (between steps).
- [ ] Hand-off: declines without stream tracking; no host wait; destination waits `done`; events destroyed after
      use (released by the driver when complete).
- [ ] No new `cudaStreamSynchronize` / `cudaDeviceSynchronize` on the per-layer path (only error paths and the rare
      peer scratch growth).
- [ ] FlashInfer launch, LSE layout and the head-parallel arithmetic untouched.
- [ ] Secrets: no `sk-` in the diff.

## 10. A/B plan (GPU agent)

Build (worktree `/tmp/ds4-prefill-copies`, branch head):

```
cd /tmp/ds4-prefill-copies && docker build --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" \
  -t ds4-flash-rs:copy-hide-20261208 .
```

Identity first (GPUs 1, 2; production stopped):

```
cd /tmp/ds4-prefill-copies
CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WW_FREE_ALL_DEVICES=1 \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
  cuda_prefill_copy_hide_copies_match -- --ignored --nocapture
set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WW_TEST_PACK=<pack> \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
  cuda_prefill_copy_hide_matches -- --ignored --nocapture
```

Cold arms (prefill path, so every arm is a fresh boot with an empty prefix tier; the r78 driver kinds), order
**C / X / C** for each measurement, two samples max per GPU measurement, ±8 % noise band quoted:

```
O=benchmarks/results/agents/copy-hide-20261208   # copy session.sh/arm2.sh/check.py/watchdog.sh/core-compose.yml from r78-20261208, set O
I="WT=/tmp/ds4-prefill-copies,WW_IMAGE=ds4-flash-rs:copy-hide-20261208"
env -u SHELLOPTS bash $O/session2.sh \
  "PC1:primet,$I,WW_PREFILL_TIMING=1" "PX1:primet,$I,WW_PREFILL_TIMING=1,WW_PREFILL_COPY_HIDE=1" "PC2:primet,$I,WW_PREFILL_TIMING=1" \
  "QC1:prompts,$I" "QX1:prompts,$I,WW_PREFILL_COPY_HIDE=1" "QC2:prompts,$I" \
  "AC1:abx,$I" "AX1:abx,$I,WW_PREFILL_COPY_HIDE=1" "AC2:abx,$I" \
  "BX1:nhash,$I,WW_PREFILL_COPY_HIDE=1"
```

- `primet`: six-client 404k cold prime wall time (`prime_wall_s`) and the per-chunk host split (`prefill_timing.py`):
  `moe_ms` per chunk should drop ~35–40 ms, `MOVE20` to ~0, the prime by ≥ 10 s.
- `prompts`: single-prompt TTFT at 60k / 196k / 505k (r78: 5.16 / 15.83 / 48.28 s fresh).
- `abx`: prime + C6 + C1 + 25k C6: the decode phases must be unaffected (the flag only touches prompt chunks:
  head-parallel prompt attention, full-slot prompt MoE layers, the prompt layer-20 hand-off).
- `nhash`: the 100k needle content/reasoning hashes must equal the r77 production hashes (r78 B-arms).
- Optional: one `primens` arm (nsys, `CAPS="20:8"`) with the flag on: the read-back D2H should start ~0.2 ms after
  `route_topk` and the shared expert right after it; picks copies 3 per chunk; no `cudaMemcpyPeer` in the hand-off.

Gates: prime −10 s or better against both controls; hashes identical (prime 6/6, C1, C6, 25k, 100k needle);
`/metrics` `prefill_copy_hide_handoff_sync` 0, `x_stages` ≥ 20 × the 198 full chunks (the 128-row decoder replays of the checkpoint chunks stage too), `picks_skipped` = 15 × the head-parallel chunks (≈ 198; the 32-row tails are not head-parallel);
Xid count unchanged (519); no `FAULT-*` / `HANG-*` / core. If the prime gains less than ~7 s, check the nsys arm for
cold-upload waits behind the slices (try `WW_PREFILL_COPY_HIDE_SLICES=16`) before rejecting.

## 11. Doubts

1. **Copy-engine mapping.** The evidence (431/431 layers) shows the read-back waits for the push; the fix assumes
   the D2H and the push share an engine/channel in submission order. If the driver instead blocks the D2H for another
   reason that ordering also removes, fine; if the push now delays something else (cold-expert H2D uploads that start
   during the push on GPU 1's inbound link), the slices bound it to ~0.3 ms, but the A/B must show it.
2. **Peer start.** The push now ends ~0.2 ms later. If the host's descriptor build got faster than ~2.5 ms, the peer
   would wait for x; the gain would shrink by that.
3. **Hand-off gain is uncertain**: GPU 0's next-chunk start (embed, Engram records upload, layer 0's owner-only work)
   is short before head-parallel attention needs GPU 1, which is busy with the copy + layer 20.
4. **VRAM**: an extra `h`-sized pool buffer on GPU 0 may appear once (hand-off source not yet reissuable).
5. **Picks key**: identity of the attention state is its address; reuse needs the same address, picks buffer,
   span and devices and no selection anywhere since the copy, so a recycled address cannot alias in practice, but
   the guarantee is the epoch, not the address.
6. The x staging slices are counted but no overlap time is measured (`_overlapped_ms` would need events read back
   on the host, i.e. a sync); use the nsys arm instead.

## MERGE-NOTES (candidate/r80, 2026-12-08)

Merged on `origin/main` 66b49bd, in order: `experiment/prefill-interleave` (c71f106, fast-forward; docs + simulator
only), `experiment/prefill-copy-hiding` (d6af37f, clean), `experiment/prompt-arrival-order` (0782153; it already
contains c71f106). All flags default off; CPU-only, nothing measured on the GPUs.

- **Only conflict:** `benchmarks/harness/gen_override.py` `EXTRA` (both branches inserted keys). Resolved as the sorted
  union: main's list + `WW_HEAD_PARALLEL_MIXED`, `WW_PREFILL_COPY_HIDE`, `WW_PREFILL_COPY_HIDE_SLICES`,
  `WW_PROMPT_ORDER`; no key that main removed as a production default reappears, none of the four is in
  `production.env`. `override.yml` regenerated (159 production, 113 experimental; byte-identical on rerun).
- **Auto-merged, read end to end:** `docs/engine.md` (one row each for `WW_PREFILL_COPY_HIDE`, `WW_PROMPT_ORDER`,
  `WW_HEAD_PARALLEL_MIXED`; the `WW_HEAD_PARALLEL_PREFILL` row carries the mixed-step note), `src/attention.rs`
  (the head-parallel gate in `forward_group` has the `head_parallel_mixed()` clause; `apply_span` has the hidden
  mirror, persistent peer picks and join; `select` bumps the picks epoch), `src/api.rs` (`prompt_order` metrics
  field + sample beside the copy-hide counters), `src/model.rs` `step_batch` (arrival mask, deferred/chunk stats,
  first-token watch), `src/moe.rs` `stage_hidden` and its five call sites, `src/runtime.rs` `move_activation` hidden
  hand-off and the `peer_picks` field (both constructors) and its release. Nothing dropped or duplicated.
- **Follow-up fix (own commit):** the copy-hide branch's test-only `extern` declared `ds_moe_peer_prepare` with
  `kind: i32`, a new `clashing_extern_declarations` warning against `moe.rs`. It now uses `moe::PeerStorage`
  (made `pub(crate)`); the call values are unchanged (`EarlyInput` = 1, `Staging` = 2).
- **Interaction to watch in the A/B:** with `WW_PROMPT_ORDER=arrival` (implies `WW_HEAD_PARALLEL_MIXED=1`) most
  head-parallel prompt chunks share a step with decode, and decode index selections go through `select`, which
  bumps the picks epoch. The persistent peer picks then get recopied more often: correct (the epoch is the
  guarantee), but the `picks_skipped` = 15 x head-parallel-chunks gate in section 10 only holds for the
  copy-hide-alone arm, not for a combined arm.
- **Verification (merged tree):** `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`
  366 + 10 passed, 98 + 1 ignored (origin/main: 355 + 10, 96 + 1); warnings identical to origin/main (11 bin + 4
  test, same list); `tests/run_moe_pressure.sh` exit 0 (both `prefill-copy-hide` modes ok);
  `python3 -m unittest discover -s tests` 89 OK (main 88); `tools/check_attention_v2_fragments.py` passes; no `sk-`
  in the diff except the doc checklist line.
