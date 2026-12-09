<!-- status: promoted
conclusion: Attention uploads and the router read-back on a copy stream (`WW_UPLOAD_STREAM=attn,route`); promoted in r73.
link: ../../benchmarks/reports/r73-host-upload-argmax-20261207.md
-->
# Upload stream: attention uploads and the router read-back off the legacy stream (`WW_UPLOAD_STREAM`, 2026-12-07)

> **Result (r73, 2026-12-07): `attn,route` promoted** (live on `tp2-r73-20261207`). Identity ok after a test-only fix to the negative control's input size; poison 496,074 / 0. C1 404k step 23.02 / 23.09 → 22.63 ms, C6 `forward_ms` → 53.21, 25k +1–2 %; `attn` alone 22.85 / 53.30. nsys: small-upload pairs 0.43 → ~0 and route read-back pairs 0.29 → 0 ms per C1 step, owner-attention back-to-back ~21 → ~13 µs per layer, host +0.1 (C1) / +0.3 (C6) ms. [Report](../../benchmarks/reports/r73-host-upload-argmax-20261207.md)

CPU-only implementation of levers L1 and L1b of [C1 next levers](c1-next-levers-2026-12-06.md) §5. No GPU, container or harness was touched. Branch `experiment/upload-stream` = `main` (`fae6d6b`, r71) + `docs/c1-next-levers`. Default off: with the flag unset every call path is the one before this branch.

## 1. What it fixes

At C1 each owner attention layer puts three small pinned H2D uploads on the legacy stream between its kernels (`src/attention.rs` `forward_group`):

| Upload | Size | Consumer |
|---|---|---|
| rotary angles (`rotary_freqs` per span row) | rows × 256 B | `ds4_attn_transform` × 3 (queries, window packing, outputs) |
| `FastTok` descriptors | rows × 80 B | `ds4_attn_sparse_fast_group` |
| window-ring pairs (dst, src pointers) | rows × 16 B | `ds4_attn_window_rows` |

Each upload costs a kernel → copy-engine → kernel switch of 3–6 µs on an in-order stream: 0.418 ms of the 1.43 ms of on-path back-to-back time per traced C1 step (0.61 at C6). The router read-back D2H between `route_topk` and the shared expert adds 0.22–0.28 ms of the same kind.

## 2. Flag

| `WW_UPLOAD_STREAM` | Behaviour |
|---|---|
| unset, empty, `0` | today's path: no stream, no ring, no event, no extra call |
| `attn` | the three attention uploads through the ring (L1) |
| `attn,route` (or `route,attn`) | also the router read-back on the copy stream (L1b) |

Anything else (including `route` alone and repeats) is a startup error. Boot line: `upload stream: attn,route (ring 96 x 32 KiB pinned + device per GPU, non-blocking copy stream)`.

**Refused** (boot line `upload stream: off (<FLAG>=<value>: <why>)`, flag inert, `src/upload_stream.rs:80`): `WW_DECODE_GRAPH` ≠ 0 (graphs keep their own fixed tables and capture the router buffer), `WW_HOMES=2`, `WW_HOMES_THREADS=1` (two issuing threads), `WW_CPU_EXPERTS=1`, `WW_SYNC_FREE=1`, `WW_ASYNC_TRANSIENTS=1`. Production r71 satisfies all of them.

## 3. Mechanism

### 3.1 Per device (`native/upload.cu`, booted once by `Runtime::open` → `upload_stream::init`)

- `up`: a non-blocking stream from `ds_create_stream` (`native/upload.cu:89`): a registered reader stream for the `WW_FREE_ALL_DEVICES=1` lifetime fence.
- A ring of `SLOTS = 96` slots of `SLOT_BYTES = 32 KiB`. Slot `s` pairs:
  - a pinned host region (`cudaHostAlloc`),
  - a persistent device region (plain `cudaMalloc` at boot: never pooled, never in decode arena v1/v2, never grown, never released between steps; freed only by `ds_upload_shutdown` in tests),
  - two events: `copied[s]` (recorded on `up` after the copy) and `consumed[s]` (recorded on the legacy stream after the slot's last consumer).
- `topk_done` (L1b): one event.

Every region is at a 32 KiB offset (alignment ≫ 256 B). 3 MiB pinned + 3 MiB device per GPU.

### 3.2 One attention upload (`ds_upload_stage`, `native/upload.cu:117`; Rust `upload_stream::stage`, `src/upload_stream.rs:198`; call sites `src/attention.rs:2601`, `:2731`, `:2765` through `stage_upload`, `:2424`)

```
host     : s = next
           query copied[s]; not done -> ring stall (counted), cudaEventSynchronize(copied[s])   (host WAR)
           memcpy(host[s], words)
up       : wait consumed[s]                                    (device WAR: previous readers of dev[s])
up       : H2D host[s] -> dev[s]; record copied[s]
legacy   : wait copied[s]                                      (RAW, right before the consumer launch)
legacy   : consumer kernel(s) read dev[s]
host     : Slot dropped -> legacy: record consumed[s]          (ds_upload_release, native/upload.cu:167)
```

Stream/event picture for one owner layer (`→` = event edge):

```
legacy : normalize_rows | wait copied[a] | transform q | transform kv | ... | wait copied[b] | sparse_fast_group | rec consumed[b] | ...
         | wait copied[c] | window_rows | rec consumed[c] | transform o | ... (end of forward_group) rec consumed[a]
up     : wait consumed[a'] | H2D a | rec copied[a] | wait consumed[b'] | H2D b | rec copied[b] | ... | H2D c | rec copied[c]
                 ↑ a' = the slot's use 96 uploads ago
```

The host issues the copy long before the legacy stream reaches the wait (the host runs ~140 µs ahead in owner attention; the copy engine is otherwise idle there), so the wait is already satisfied when it is reached and the legacy stream runs kernel → kernel.

`Staged` (`src/attention.rs:2407`) is either today's `Dev` (`rt.to_device`) or the ring `Slot`; it is held exactly where the `Dev` was held (`step_freqs` until the output rotation, `tok_dev` and `table` until their block ends), so `consumed` is recorded after every consumer is enqueued.

**Fallbacks** (counted, per upload, `stage` returns `None` → `rt.to_device`): upload larger than 32 KiB (> 128 rows of angles) or empty; a capture or side stream installed on the issuing thread (`ds_capture_streams[device]`, `native/upload.cu:121`); device not booted. The next slot's previous `Slot` is still held on the host (review 2026-12-07: without this guard a copy into it would wait only the generation-before's `consumed` record and could overwrite the bytes under a reader still to be enqueued; unreachable today, ≤ 3 slots are held per device, but no longer argued only from the call sites); the stage falls back until the release. Prompt chunks never stage (`stage_upload` checks `!target_prefill`; the three sites are on the grouped decode path anyway). The TP attention path (`forward_group_tp`), the decode-graph tables and the drafter's attention keep their own uploads.

### 3.3 The router read-back (`attn,route`; `ds_moe_router_start_up`, `native/upload.cu:191`; `RouterRead::start_ptr`, `src/moe.rs:1189`)

```
legacy : route_topk | rec topk_done | shared expert (mx_project, ...) | ...           (no D2H between them)
up     : wait topk_done | D2H packed/logits -> host | rec ready
host   : ... launches the shared expert ... | cudaEventSynchronize(ready) (scores, unchanged) | routes
```

- `topk_done` is recorded exactly where today's D2H was enqueued, so `ready` completing still implies the legacy stream passed that point. The comment's invariant at the router wait in `moe::forward` ("the router read waited for this device's stream, which orders the previous staged collect") holds unchanged.
- Decode reads only: `forward_resident` (`src/moe.rs:4231`; the source is the persistent descriptor storage, whose next writer, the next layer's top-k, is enqueued after this layer's host wait) and `moe::forward`'s two decode branches (`src/moe.rs:7412`, `:7433`; arena slices, see §5). That covers the drafter's MoE router reads too (same code; exact). Prompt prelaunch, the decode-graph FFN entry and two-home reads pass `decode = false` and stay on the legacy stream.
- A legacy read that follows an `up` read into the same pinned buffer makes the legacy stream wait the earlier `ready` first (`native/upload.cu:220`): two writers of the buffer are never in flight on different streams. An `up` read after a legacy read is ordered by `topk_done` (recorded after the legacy D2H).
- Capacity growth keeps its `cudaEventSynchronize(ready)`; `ds_moe_router_free` synchronizes `ready` before freeing (either stream).

## 4. Ring sizing

- **Need.** The host waits every MoE layer's router read (`scores`) before issuing the next layer. That read completes only after the legacy stream passed the layer's `route_topk`, which follows the layer's attention consumers and their `consumed` records. So when the host stages layer L+1's uploads, every slot of layers ≤ L on that device is free: at most 3 slots per device are in flight (one layer's rotary, descriptor and pair uploads). Layers 0–19 and 20–39 use different devices' rings.
- **Provision.** 96 slots = 32 layers × 3, ≫ 3. A stall needs the host to be ≥ 96 uploads ahead of the copy stream, which the router wait rules out on every resident decode path (incl. `WW_RESIDENT_NOWAIT`, which still waits the route read). `upload_stream_ring_stalls` should stay 0; a stall is still correct (bounded host wait on enqueued work, no deadlock: the copy it waits for depends only on earlier-enqueued legacy work).
- **Slot size.** 32 KiB = 128 rows of rotary angles (`upload_stream_slot_holds_a_128_row_layer`). Production decode is ≤ 48 rows (C6: 6 × 8) and ≤ 10 rows at C1; lookup verification above 128 rows falls back per upload.

## 5. Exactness and lifetimes

- **Same bytes, same kernels.** The host vectors are built by the unchanged code (`rotary_freqs` loop, `FastTok` words, pair words) and copied byte-for-byte (`memcpy` then H2D) instead of via `ds_pinned_h2d` (also a `memcpy` into pinned memory + H2D). The consumers, their launch shapes, grids and every reduction are unchanged; only the address of three small read-only inputs changes. The router read moves the same bytes into the same pinned buffer.
- **Read after write:** the consumer is enqueued after the legacy stream's wait on `copied[s]`, recorded after the copy.
- **Write after read:** device slot: the copy waits `consumed[s]`, recorded on the legacy stream after the previous use's consumers (`Slot` drop, every exit incl. errors). If `consumed` cannot be recorded, the release drains the legacy stream instead (`native/upload.cu:175`). Pinned slot: rewritten only after `copied[s]` (previous copy) completed.
- **Implicit legacy synchronization** does not apply to `up` (`cudaStreamNonBlocking`); no hidden ordering is added or removed. Today's `ds_pinned_h2d` is also asynchronous on the legacy stream, so no synchronous copy (and no implicit drain) disappears.
- **Arena v2** (allow-list entry `WW_UPLOAD_STREAM`, `Audited::UploadStream`, `src/decode_arena_v2.rs:194`): `attn` allocates fewer slices (the three upload buffers are gone) and the copy stream touches no arena slice. `route`: the copy stream reads `packed` / `logits` (arena slices in `moe::forward`) after `topk_done`; the slice drops only after the host waited `ready` (`scores`) or, on any other exit between the start and the wait, after `RouterDrain`'s drop waited it (`src/moe.rs:1230`; declared after the slice, so it drops first). Poison run in the A/B.
- **Prompt-buffer release** (`WW_PROMPT_BUFFER_RELEASE=1`) frees grow-only buffers between steps; the ring is fixed-size and boot-allocated, not registered with it, and nothing of it grows.

## 6. Interactions

| Feature | Interaction |
|---|---|
| Hop fusion (`staging,tp,collect`, production) | None on the attention side. Route: the staging push is forked after `route_topk` as before; the router wait still orders the retired collect (above). |
| HC side stream (production) | Its section installs `ds_capture_streams[device]` only around the projection; an upload staged inside it would fall back (none is). |
| Fetch split, early staging | Other streams, other buffers; no interaction. |
| Prompt-buffer release | §5: ring not grow-only, not registered. |
| `WW_FREE_ALL_DEVICES=1` (production) | `up` is a registered reader: each lifetime fence also records/waits its tail (one more reader per device, like the hop/HC side streams). |
| Decode graphs | Refused at boot; at run time a capture stream makes every stage and route read fall back. |
| Two homes, per-home threads, CPU experts, sync-free, async transients | Refused at boot. |
| TP decode attention (`WW_DECODE_TP`) | Unaffected (its own uploads; also refused by arena v2). |

## 7. Counters (`/metrics`, top level, only with the flag on; `src/upload_stream.rs:224`, `src/api.rs:510`)

`upload_stream_uploads` (H2D copies on `up`), `upload_stream_waits` (legacy waits; = uploads), `upload_stream_ring_stalls` (host waited a pinned slot; expect 0), `upload_stream_fallbacks` (legacy uploads while on; expect 0 at C1 after warm-up), `upload_stream_route_reads` (`attn,route`: read-backs on `up`, ≈ 40 per target step + drafter reads).

## 8. Deviations from the plan (c1-next-levers §5)

1. **Per-upload ring instead of a per-step two-parity slab.** Each upload takes the next slot with its own `copied`/`consumed` events. No step-boundary bookkeeping (`dev_free`/`host_free[parity]` at layer 19/39), no `graph_freqs` table: the rotary rows are today's per-span vector, so exactness is byte equality by construction. Cost: one copy per upload as today (no batching of the three per layer: they are produced at different points of the layer, the descriptors and pairs only after the per-span loop).
2. **The legacy wait is issued inside `stage`**, i.e. immediately before the consumer launch at all three sites (no other legacy work is enqueued between them).
3. **Counters:** the plan's `upload_stream_copies` is `upload_stream_uploads`; added `_ring_stalls` and `_route_reads`.
4. **Route scope:** every decode router read in `forward_resident` and `moe::forward` (target and drafter MoE), not `ds_moe_router_start`'s prelaunch call site the plan cites (`src/moe.rs:6791` is the prompt prelaunch). The old native function is untouched; the flag-on path calls `ds_moe_router_start_up`.
5. **Refusals** follow hop fusion's list shape (boot line, flag inert) instead of a startup error for `WW_DECODE_GRAPH`.
6. **Teardown:** `Runtime::drop` drains the copy streams; the ring itself stays allocated for the process (later runtimes in the same process reuse it), like the hop landings.

## 9. Tests (CPU only)

- `CUDA_VISIBLE_DEVICES= cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (`CARGO_TARGET_DIR=/tmp/ds4-upload-stream-target`, `CUDA_HOME=/usr/local/cuda`, `WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff`): **264 passed, 76 ignored** (main binary), 10 passed, 1 ignored (`hop_fusion_stage0`). New:
  - `upload_stream_parses_only_attn_and_attn_route`, `upload_stream_refuses_unaudited_paths`, `upload_stream_slot_holds_a_128_row_layer`;
  - `upload_stream_ring_bookkeeping_model`: a protocol model of the ring (random interleavings of host stages, copy-stream and legacy-stream progress) asserting read-after-write, device and host write-after-read, and that the host stalls only when it is ≥ SLOTS uploads ahead;
  - `upload_stream_runs_with_the_arena` + the generic allow-list test extended (`1`, `route`, `attn,`, `attn;route`, `yes` refuse v2);
  - ignored GPU test `cuda_upload_stream_matches_legacy` compiles.
- `env -u SHELLOPTS bash tests/run_moe_pressure.sh <target>/release/build/ds4-flash-rs/<hash>/out/libds4.a`: all cases pass, including the new `upload-stream` (`tests/moe_pressure.cu:998`): the copy is one H2D on `up` after `up` waited `consumed`; `copied` recorded on `up` after it; the legacy stream waits `copied` (its clock ≥ the copy's); `consumed` recorded on the legacy stream at release; a full trip round the ring makes the slot-0 copy wait its consumer's clock; a busy host slot is a counted stall with one host event wait; oversize, empty and capture-stream uploads fall back with no copy; no H2D ever goes to the legacy stream; the skip-wait test switch removes only the legacy wait; route: `topk_done` on the legacy stream at the top-k clock, `up` waits it, D2H + `ready` on `up`, the legacy stream is not held; a later legacy read waits the `up` read's `ready`; a capture stream keeps the read on it; growth drains `ready`; drain and shutdown. A deliberately wrong assertion in the new case aborted the harness (exit 134, negative control).

## 10. GPU commands (GPU owner)

1. **Identity**, no server running, both inference GPUs:
   ```sh
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WW_TEST_PACK=<pack> CUDA_HOME=/usr/local/cuda \
     WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
     WW_GROUP_ATTN=1 WW_GROUP_ROT=1 WW_GROUP_WIN=1 WW_FAST_ATTN=1 \
     cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
     cuda_upload_stream_matches_legacy -- --ignored --nocapture
   ```
   Layers 0, 2, 20 × (1 session × 1 row, 6 sessions × 4 rows), 80-token histories, two consecutive decode steps per run (the second reads the first's KV/window writes), off/on alternating four times: all outputs bit-identical, exactly 6 ring uploads per on run, none per off run, no fallback. Negative control: ring poisoned (0xff = NaN), `up` held 2 ms by a spin kernel, legacy wait skipped → the rotated queries contain NaN; with the wait → bit-identical to the legacy upload. L1b: the read-back lands identical bytes on `up` and on the legacy stream. Stop if any of it fails.
2. **Poison boot** before the bracket: X2 (`attn,route`) with `WW_DECODE_ARENA_POISON=1`, cold prime + one C6 wave, clean.
3. **A/B, C / X1 / X2 / C**, one boot per arm, one session, 600 W, fresh prefix tier, production.env + `WW_STEP_TIMING=1 WW_MOE_STATS=0` (2-sample cap: two measured waves/rounds per workload, no more):
   - C = production r71 (image built from this branch, flag unset);
   - X1 = C + `WW_UPLOAD_STREAM=attn`;
   - X2 = C + `WW_UPLOAD_STREAM=attn,route`;
   - C again.

   Per boot: prime (1); C6 404k `tools/long_decode.py --clients 6 --output 768 --rounds 2`; C1 404k `tools/long_decode.py --clients 1 --output 768 --rounds 2`; 25k `tools/edit_scaling.py --clients 6 --waves 2 --vary 7`. override.yml passes `WW_UPLOAD_STREAM` (bare key). Check the boot line and that arena v2 stayed enabled.
4. **Gates:**
   - `rows[*].sha256` identical in every arm and workload;
   - poison clean; no Xid, core or fatal line; fills ≤ 1.05×;
   - `/metrics`: `upload_stream_ring_stalls` = 0, `upload_stream_fallbacks` unchanged between the end of warm-up and the end of the C1 run, `upload_stream_waits` = `upload_stream_uploads`, `upload_stream_route_reads` > 0 only in X2;
   - **C1 step −0.25 ms or better beyond the C–C spread** (r71 spread 0.01 ms; expected −0.30 to −0.40);
   - C6 `forward_ms` flat or better (quote the ±8 % wave band for C6 tok/s); 25k flat.
5. **nsys gate** (one light capture of X1 or X2 at C1 and C6, `WW_NVTX=1`), `benchmarks/harness/analysis/nsys_idle_ledger.py <sqlite> --pairs` against GX1C-c1 / GX1-c6:
   - owner-attention gaps per layer down from ~20 µs; the `normalize_rows → small H2D → transform_heads`, `transform_heads → small H2D → fast_keys_g` and `fast_pv_g → small H2D → window_rows` pairs (0.418 ms per C1 step) gone, i.e. < 0.05 ms; no kernel → copy → kernel switch left on the legacy stream in owner attention; no `small H2D` copies on the path;
   - new `cudaStreamWaitEvent`-bound pairs ≤ 1 µs on average;
   - X2: `route_topk → prepare` ≤ 1.5 µs and no route read-back D2H pairs on the legacy stream.
6. **Promotion:** keep-gains rule. Take X2 if it is not worse than X1 anywhere, else X1. Then the usual flow (`production.env`, `gen_override.py` EXTRA → production key, override.yml, profile, `engine.md`, `~/llm` template + `sync` ×2), not on this branch.

## 11. REVIEW-CHECKLIST (self-audit)

**Default path**
- [x] Flag unset/empty/`0`: `upload_stream::attn()`/`route()` are one atomic load and false; `stage_upload` calls `rt.to_device` exactly as before (`src/attention.rs:2424`); `RouterRead::start_ptr` calls the unchanged `ds_moe_router_start` (`src/moe.rs:1189`); `RouterDrain::arm` returns `None` (`on_up` stays 0) and issues nothing; `init` allocates nothing (`src/upload_stream.rs:115`); `drain` makes no CUDA call; `/metrics` omits the fields.
- [x] Parse: only unset/empty/`0`/`attn`/`attn,route`; anything else is a startup error (`src/upload_stream.rs:60`, unit test).

**Ordering**
- [x] RAW: legacy waits `copied[s]` right before the consumer (`native/upload.cu:154`); `copied` recorded on `up` after the copy.
- [x] Device WAR: `up` waits `consumed[s]` before the copy (`native/upload.cu:147`); `consumed` recorded on the legacy stream by `Slot`'s drop after every consumer (`native/upload.cu:175`, `src/upload_stream.rs:184`); held like the `Dev` it replaces (`src/attention.rs:2601`, `:2731`, `:2765`); release failure drains the legacy stream.
- [x] Host WAR: query/synchronize `copied[s]` before the `memcpy` (`native/upload.cu:137`), counted as a ring stall.
- [x] Held-slot guard (review 2026-12-07): a slot whose `Slot` has not been released is never re-staged (`held[s]`, fallback counted); mock case asserts it, and fails with the guard disabled.
- [x] No host sync added on the success path (the ring-stall wait replaces `ds_pinned_h2d`'s identical slot wait; `RouterDrain` waits only on error exits; the route read's host wait is today's `scores`).
- [x] Route: `topk_done` at the old D2H position, `up` waits it, D2H + `ready` on `up` (`native/upload.cu:212`); legacy-after-`up` read waits `ready` (`:220`).
- [x] No deadlock: every wait points to earlier-enqueued work; `up` runs only copies (and the test hold kernel).

**Memory and lifetime**
- [x] Ring: `cudaHostAlloc` + `cudaMalloc` at boot, fixed size, never pooled/arena/grown/released between steps (`native/upload.cu:82`); `up` from `ds_create_stream` non-blocking (`:89`).
- [x] Arena v2 allow-list entry with the argument (`src/decode_arena_v2.rs:194`); route slices protected by `scores` / `RouterDrain` (`src/moe.rs:1230`, `:7412`, `:7433`).
- [x] Teardown drains `up` (`src/runtime.rs:3337`).

**Scope**
- [x] Decode only (`!target_prefill`), grouped non-TP attention; captures/side streams fall back (`native/upload.cu:121`, `:195`); refusal list (`src/upload_stream.rs:80`).
- [x] Kernels, launch shapes and host vectors unchanged.

**Tests / observability**
- [x] Counters in `/metrics` (`src/api.rs:510`, `:530`).
- [x] Mock case `upload-stream` + negative control; CPU suite green.
- [ ] GPU identity test, poison boot, A/B, nsys: GPU owner (§10).
- [x] `gen_override.py` EXTRA bare key, `override.yml` regenerated (one line added); `docs/engine.md` row.
- [x] `git diff | grep 'sk-'`: no secrets.

## 12. Doubts

1. **Is the wait really free?** The plan's premise is that a `cudaStreamWaitEvent` on an already-completed event costs well under a kernel → copy → kernel switch. That is the usual behaviour, but the nsys gate is what proves it (new wait-bound pairs ≤ 1 µs). If a satisfied cross-stream wait still costs a few µs on this driver, the gain shrinks; a fallback design is to upload the next layer's rotary table one layer ahead (positions are known at step start) so the wait sits further from the consumer.
2. **Copy-engine latency at C6.** At C6 the host is less far ahead in attention (it spends longer in `res_wait`, but the owner attention host issue per layer is longer too); a copy that has not landed when the legacy stream reaches the wait still costs a gap (but only one copy-engine round trip, not the in-stream switch twice).
3. **L1b converts poorly at C1** (the MoE entry is host-gated, c1-next-levers §3.2): the device-side saving is ~7–8 µs per layer, but the host reaches `res_wait` at the same time as before. X2 vs X1 may be flat; promote by the keep-gains rule.
4. **Lifetime fence cost.** With `WW_FREE_ALL_DEVICES=1` every fence also joins `up` (one record + wait per device). Fences are rare in steady decode with arena v2, but the host-API count rises slightly.
5. **Not built:** the next-step position-only uploads during the drafter window (c1-next-levers §2.2, last row); the drafter's own attention uploads (`draft_attention.rs`), the TP attention path and the negative control on `FastTok`/pairs (poisoned pointer words would fault, so the control uses the rotary table).
6. The GPU identity test builds its 80-token histories through `forward_dev` with `target_prefill = false` (as the existing grouped test does at small positions); if that path rejects an 80-row first forward on some layer, shorten `HISTORY` to just above 64.
