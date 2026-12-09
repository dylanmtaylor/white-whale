<!-- status: rejected
conclusion: Two prompt lanes stage 1 (`WW_PROMPT_LANES`); default-off code, rejected in r80.
link: ../../benchmarks/reports/r80-prefill-round-20261208.md
-->
# Two prompt lanes, stage 1 (`WW_PROMPT_LANES`, 2026-12-08)

> **r80 GPU result (2026-12-08):** identity, activation traces, slot-table verify and memcheck pass; no lane kernel on stream 0; go-on failed (pair / serial 0.89–0.98 wall, 0.92 per pair step; gate 0.85): the lanes barely overlap (one host thread, doubt 4) and checkpoint chunks do not pair. [r80 report](../../benchmarks/reports/r80-prefill-round-20261208.md) §2, §4.

Branch `experiment/prompt-lanes`: `experiment/prefill-copy-hiding` (d6af37f) + `experiment/prefill-interleave` +
`experiment/prompt-arrival-order` merged (`gen_override.py` EXTRA merged as the union). Stage 1 of
[prefill-interleave-2026-12-08.md](prefill-interleave-2026-12-08.md) (the GO design): two sessions' prompt chunks per
scheduler step, each on its own CUDA streams per GPU. **CPU work only: built, unit-tested and mock-tested; nothing has
run on the GPUs.** Default `1` (unset) is today's path, untouched.

## 1. Summary

- `WW_PROMPT_LANES=2`: `step_batch` takes the step's prompt chunks (every prefilling session under
  `WW_PROMPT_ORDER=rr`, the two earliest arrivals under `arrival`), prepares each (prefix stores first, as today),
  pairs the pairable ones in issue order and runs each pair through **layers 0–19 as lanes A and B**: one engine
  thread, lane B issued half a layer behind lane A, each half with its lane's resources installed and its lane's
  streams entered. Layer 20 onwards (the 503 MB hand-off, the bounded-replay tail, the decoder layers of a
  128-row tail, the logits) then runs per chunk on the legacy streams, lane A first. Unpaired chunks run alone
  through today's `prefill_step` body.
- **Both lanes leave the legacy stream.** Each lane has one **blocking** stream per GPU (`cudaStreamDefault`, created
  with `ds_create_stream`, so every all-stream fence sees it). Lane streams have no implicit ordering with each other
  (the overlap), and any operation that still reaches the legacy stream waits for both lanes and is waited for by
  both: **a missed legacy call is a barrier, never a race.** This is the safety net for the "implicit ordering audit"
  the design calls the main risk. The audit still converted every explicit legacy use on the prompt path (§4),
  including two that would have serialised every layer: the FlashInfer prompt attention launch (`nullptr` stream)
  and the hot S8B expert group (`recipe_group`'s default `st = nullptr`).
- **Lane-private resources are swapped, not re-plumbed.** Lane B is a second set of the same objects (dense contexts,
  TP link set, MoE kernel scratch / router read-back / peer link / retired collect, attention workspace, persistent
  peer picks), held in `runtime::lanes::Lanes` and exchanged with the runtime's own fields (`mem::swap`, no CUDA
  call) while lane B is issued. Every code path finds lane B's objects where it finds lane A's, so lane B runs
  exactly lane A's code. Native per-device singletons on the prompt path are indexed by lane
  (`ds_lane_slot()`: descriptor stages, prompt descriptors, attention mirror streams).
- **Shared and fenced:** expert slots and their table, the transient pool, the deferred frees, the pinned upload
  ring, the peer-index cache, the **cold-expert stream** (see §3: a per-lane one would cost 3.2 GiB per GPU).
  New cross-lane fences: a slot fill or a lazily uploaded weight vector inside a lane makes the other lane's stream
  wait (`ds_prompt_lanes_publish`); a slot freed inside a lane retires behind every registered stream
  (`ds_pool_free`); slots are never refilled in place inside a lane.
- **Lane tags** (negative control in production code): dense contexts, MoE peer links and cold streams carry the
  lane that owns them; a native entry point called by the other lane fails (`cudaErrorIllegalState`, counted in
  `prompt_lanes.lane_tag_violations`) instead of sharing scratch.
- Memory: lane B's boot objects are measured at boot (log line, `/metrics prompt_lanes.boot_bytes`); its grow-only
  buffers grow on its first chunks and are logged after the first pair and in `/metrics` (`lane_b_bytes`,
  `lane_b_peak_bytes`). Admission reserves lane B's missing bytes through the cache's reserve path before each pair;
  a refused reservation runs the pair as two singles. No stream tracking or a creation error → one lane, logged,
  no boot failure. `WW_PROMPT_BUFFER_RELEASE` frees lane B's buffers with the others (class `lane_b`).
- Tests: 12 new CPU tests (scheduler, issue order, refusals, admission), mock case `prompt-lanes` (stream protocol,
  publish fence, fenced slot free, lane tags with negative controls, join, drain; with and without stream tracking),
  two ignored GPU tests (`cuda_prompt_lanes_streams_ordering`, no weights; `cuda_prompt_lanes_matches_serial`,
  weights). Full CPU suite 378 passed / 0 failed / 100 ignored; `tests/run_moe_pressure.sh`: exit 0.

## 2. Structure and issue order

```
step_batch (WW_PROMPT_LANES=2, not warming, >= 2 chunks this step)
  run = prompt_lanes::run_order(prefilling, mask)       rr: slot order; arrival: two earliest, earliest = lane A
  for i in run: plan[i] = prefill_prepare(session i)    prefix store at a checkpoint, shape, replay decisions
  groups = prompt_lanes::group(run, chunk_pairable)     pairs in issue order, the rest Single
  Pair(a, b) -> prefill_pair: admission (reserve lane B's missing bytes), forward_prompt_pair, prefill_finish x 2
  Single(i)  -> prefill_run (= today's prefill_step after prepare)
  the main loop skips every slot of `run` (its result is set), then decodes as today
```

`chunk_pairable` (`prompt_lanes_forward.rs:129`): lane B open, not the warm-up, bounded replay on and the chunk
> 128 rows, no DSpark observe rows (no feature capture), not interruptible, layer-staged home, Engram rows from the
prefetch worker (`WW_OVERLAP_PREFILL_ENGRAM=1`), full-slot expert path (`moe::prompt_full_path`: no TP2 rank
threads). With production settings every prime chunk pairs except each prompt's 32-row last chunk (runs alone):
in the six-client 404k prime that is 99 pair steps and 6 singles.

Issue order of a pair (`prompt_lanes::issue_plan`, 20 layers): per layer L `A.attn(L)`, `B.moe(L-1)`, `A.moe(L)`,
`B.attn(L)`, then `B.moe(19)`. The attention half is `forward_layers`' loop body from the top through the FFN
input (`note_staging_x`); the MoE half is the rest (router, experts, expand into the next layer's input). The host
blocks in a MoE half on that lane's router read-back; by then the other lane's previous half is queued on its own
streams (checked by `issue_plan_skews_lane_b_by_half_a_layer`).

```
            GPU 0 (owner, layers 0-19)                       GPU 1 (peer)
lane A  ==  stream A0 (blocking, registered)                 stream A1 (blocking, registered)
lane B  ==  stream B0                                         stream B1
            |  per lane: dense ctx (cuBLAS + LT scratch), TP link set (+ its 4 transfer streams),
            |  MoE scratch, router read-back, PeerEvents (+ xfer / x_stream / stage_stream),
            |  attention workspace (owner + head-parallel peer workspace), peer picks,
            |  descriptor stage pair, attention mirror stream
legacy  ==  stream 0: decode, layers 20-39 tails, prefix stores; any stray legacy op = barrier with A and B
shared  ==  cold stream (+ copy stream): A's and B's cold groups queue in issue order; slots; pool; pinned ring

host:  enter(A) A.attn(L) | enter(B) B.moe(L-1) | enter(A) A.moe(L) | enter(B) B.attn(L) | ... | leave
       join: legacy0/1 wait mark(A0,B0)/(A1,B1)  ->  tails (legacy, lane A resources)  ->  decode group
fences across lanes: publish (fill by X: stream_other waits mark_X), slot free (retire stream waits every
registered stream), shared cold stream (FIFO), stray legacy ops (blocking-stream barrier). Nothing else.
```

## 3. Per-lane resources

Bytes per GPU at chunk 12,288 from the R4-1c inventory ([prompt-buffer-release](prompt-buffer-release-2026-12-06.md),
computed, not measured) unless marked. GPU 0 = owner of layers 0–19 (both lanes), GPU 1 = peer.

| Resource | Lane A (today) | Lane B | GPU 0 | GPU 1 | Where (this branch) |
|---|---|---|---:|---:|---|
| Compute stream per device | lane A stream (was the legacy stream) | lane B stream | 0 | 0 | `native/lanes.cu:66` `ds_prompt_lanes_prepare`, `:95` `ds_prompt_lane_enter` |
| Dense context: cuBLAS handle + workspace | legacy context, tag 0 | `Role::PromptLaneB`, legacy workspace size, tag 1 | 64 MiB untracked + 8 MiB (`WW_CUBLAS_WORKSPACE_MIB=8`), measured at boot | same | `runtime_lanes.rs:145` `open_prompt_lanes`, `dense_contexts.rs:36`, `dense.cu:98` `lane_tag`, `:114`, `:973`/`:1319` `LANE_CHECK` |
| Dense prompt scratch (LT MXFP8 scratch, input/output/partial) | in the legacy context | in lane B's context | 0.80 GiB | 0.80 GiB | `dense.cu:429` `ds_dense_buffer_bytes` |
| TP-dense link set (9 staging buffers × 2 links, events, transfer streams) | `Runtime::parallel` | second `ParallelDense` | 1.54 GiB (head-parallel) | 1.54 GiB | `runtime_lanes.rs` `LaneResources::parallel`, `parallel_dense.rs` `device_bytes` |
| MoE kernel scratch (`DeviceCache::scratch`) | per device | `LaneMoe` | 0.78 GiB | 0.78 GiB | `moe.rs:944` `LaneMoe`, `:1009` `swap_lane` |
| Router read-back (pinned host + event) | per device | `LaneMoe` | host | host | same |
| Expert-parallel peer link `PeerEvents` (staging, routes, x_early, metadata, `xfer`/`x_stream`/`stage_stream`, slice events) | `DeviceCache::peer_link`, tag 0 | `LaneMoe`, tag 1 | metadata | up to ~0.75 GiB | `moe.rs` `PeerWork::begin`/`open` (tag at creation), `moe.cu:2213` `lane_tag`, `:2884` |
| Retired collect / weighted (lifetime = next router read of the lane) | per device | `LaneMoe` | transient | transient | `moe.rs` `swap_lane` |
| Expert-cache policy inputs (prompt tokens left, full-slot path) | per device | `LaneMoe` | — | — | `prompt_lanes_forward.rs:310` `lane_start` |
| Attention workspace (owner scratch + head-parallel peer workspace: pages, indices, LSE, `flash_*` events) | `Runtime::attention_scratch` | second `Workspace` | ~0.2–0.5 GiB (FlashWorkspace at 12,288 rows; not inventoried) | same | `attention.rs:1915` `device_bytes`, `runtime_lanes.rs` |
| Persistent peer picks (`WW_PREFILL_COPY_HIDE`) | `Runtime::peer_picks` | second `PeerPicks` | — | 25 MB | `runtime_lanes.rs` |
| Recipe descriptor stage (2 pinned buffers + events) | `descriptor_stages[0][d]` | `[1][d]` | host | host | `recipe_prefill.cu:146` |
| Device prompt descriptors (`WW_GPU_PROMPT_DESC`, refused) | `prompt_descs[0][d]` | `[1][d]` | — | — | `moe.cu:3254` |
| Attention mirror stream (`WW_PREFILL_COPY_HIDE`) | `mirror_streams[0][d]` | `[1][d]` | 0 | 0 | `attention.cu:1142` |
| Transients (`h`, `mix`, `x`, `y`, q/o halves) | pooled | pooled (shared pool, fenced) | ~1.5 GiB | ~0.8 GiB | `Runtime::pools` |
| **Lane B total, grow-only** | | | **~3.3–3.6 GiB** | **~3.9–4.1 GiB** | + boot objects ~72 MiB per GPU; + transients from the shared pool |

**Not per lane, on purpose:**

| Shared resource | Why it is safe with two lanes | Cost |
|---|---|---|
| Cold-expert stream (`ColdStream`: copy stream, 256-slot ring = **3.17 GiB per GPU**, cold scratch) | Its copies and kernels run on its own two streams; it waits for the issuing lane (`ready` on `ds_stream()`) and the lane waits for it (`done`). Ring slots recycle on events recorded on its own stream, so the fence stays single-stream. `ds_cold_stage` and `ds_recipe_group_cold` of one group are issued back to back (no lane switch inside `run_group`). Untagged. | The two lanes' cold groups queue FIFO on one stream per GPU (each GPU's cold work is PCIe-bound anyway). A per-lane ring would add 3.17 GiB per GPU (the interleave design assumed ~0.2 GiB) |
| Expert slots, eviction order, LFU, pins, slot table | Host-serialised by construction (one engine thread issues both lanes; a lane's peer-expert worker joins before its MoE half returns; `&mut DeviceCache` is exclusive). **Fills:** `acquire_for_group` publishes the fill to the other lane's stream (`moe.rs:2727`). **Frees:** inside a lane `ds_slot_free` retires behind every registered stream of every device (`moe.cu:1147` → `ds_pool_free`), so a slot the other lane's issued group still reads is never reused early. **In-place refill** of an evicted slot is off inside a lane (`moe.rs:2366`, `:2778`). **Slot-table clears** (`WW_GPU_SLOT_TABLE=1`): an eviction inside a lane writes the shared table entry to 0 on the lane's stream; it is published like a fill (`table_update`, `end_table_batch`), so every table write is ordered after the other lane's earlier writes (without it a clear by one lane and a refill of the same entry by the other were unordered, and the table could end at 0 for a resident expert: decode builders skip its rows while the host plan counts it resident). Prompt groups bake slot pointers into host descriptors; no prompt-path kernel reads the device slot table at execution time (`WW_GPU_PROMPT_DESC` is refused) | A publish fence per upload; with the static cold plan (hot set pinned, cold experts ring-read) the prime should upload ~nothing |
| Transient pool | `WW_FREE_ALL_DEVICES=1` (required): a returned buffer is reissued only after an all-stream fence snapshot taken after its drop completes (`scratch_lifetime_fencing`); lane streams are registered | none |
| Deferred frees (`ds_free`), grow-only buffer frees | `join_readers` covers every registered stream | none |
| Pinned upload ring (`ds_pinned_h2d`) | A slot is rewritten only after `cudaEventSynchronize` on the event of its last copy (whatever stream) | host may wait for the other lane's copy |
| Peer-index cache (`Pool::peer_index`, TP2 index) | Checked out per scan; `ds4_index_peer_finish` host-synchronises the scanning lane's peer stream before it returns (now `ds_lane_or_legacy()`, `attention_peer_index.cuh:108`), so the next scan (either lane) starts on an idle mirror; three mirrors keyed by session | a host sync per indexer layer (existed before) |
| Lazily uploaded weight vectors (`Runtime::vector_ptr`) | Published to the other lane (`runtime.rs:2965`). Matrices / TP halves upload with `ds_upload` (`cudaDeviceSynchronize`) | rare after boot |
| Epilogue counters | keyed per (device, stream) | none |
| Hand-off stream (`WW_PREFILL_COPY_HIDE` layer 20) | layer 20 runs after the join, one chunk at a time | none |

## 4. The implicit-ordering audit (what was converted)

Every call on the prompt path that named the legacy stream or used a legacy-only call, and what it does now
(identical when no lane is entered: `ds_lane_or_legacy()` is `nullptr` then, `ds_lane_slot()` is 0):

| Call | Before | Now | Why it matters |
|---|---|---|---|
| FlashInfer prompt attention (`flash_mla.cu:39`, `:42`) | stream `nullptr` | `ds_lane_or_legacy()` | **every layer, both GPUs**: would have been a barrier per head-parallel attention |
| Hot S8B expert group (`recipe_prefill.cu:291` `ds_recipe_group`, `:283` device descriptors, `:485` rank group) | `recipe_group`'s default `st = nullptr` | `ds_lane_or_legacy()` | **every layer, both GPUs** |
| `wo_b` / `wq_b` TP 2-D copies (`parallel_dense.cu:226`, `240`, `306`, `316`, `360`, `366`, `371`, `378`) | `nullptr` | `ds_lane_or_legacy()` | every layer |
| BF16 peer copy syncs (`parallel_dense.cu:625`, `630`), recipe `transfer_tile` / `peer_copy` (`recipe_prefill.cu:791`–`810`), staged-commit error paths (`:734`, `:776`, `moe.cu:1272`), peer-index finish (`attention_peer_index.cuh:108`), peer-link teardown (`moe.cu:2595`) | `cudaStreamSynchronize(nullptr)` | the lane's stream | host waits must cover the lane's work (legacy-sync semantics over blocking streams are not relied on) |
| Engram records upload (`engram.cu:76`) | pageable `cudaMemcpy` | `cudaMemcpyAsync` on the lane stream inside a lane | layers 1 and 14 of each lane |
| Descriptor stages, prompt descriptors, mirror streams | per device | per (lane, device) | host coupling / shared buffers |
| cuBLASLt MXFP8 prompt GEMM (`prefill_dense.cuh:200`, `WW_PREFILL_LT=1`, production) | `cublasLtMatmul(..., nullptr)` | `ds_lane_or_legacy()` | **every dense prompt projection, both GPUs** (found in review: library stream argument, missed by the launch/copy sweeps; a barrier, not a race) |

Sweeps run over `native/*.cu{,h}` (kernel launches and runtime calls only; library calls with an explicit stream argument were missed by them, see the cuBLASLt row) (scripts in the session, results): no kernel launch without an explicit stream
except the decode-graph canary; no `cudaMemcpyAsync` / `cudaMemsetAsync` / `cudaMemcpyPeerAsync` / `cudaMemcpy2DAsync`
/ `cudaEventRecord` / `cudaMallocAsync` / `cudaFreeAsync` on stream 0 except the decode HC side stream; CUB calls pass
`ds_stream()`. Remaining legacy-stream operations reachable inside a lane are synchronous calls on growth or rare
paths (attention `Buffer::grow`'s preserve copy, `cudaFree` on growth, pageable expert uploads
`ds_moe_upload_parts`, `ds_upload`); they are barriers with both lanes (correct, slower), mostly on the first pair.

## 5. Exactness

- Each lane runs `forward_layers`' loop body for one bounded-replay prompt chunk (`lane_attention`,
  `prompt_lanes_forward.rs:325`; `lane_moe`, `:442`; `lane_tail`, `:497`), call for call: the same functions with
  the same arguments in the same order, the same rows per GEMM (chunks are never concatenated: no shared split-K
  plan), the same bounded replay (`write_last_source` with retain 0 / 128 at layer 20, the slices, the layer-20
  move), the same Engram apply points (rows from a per-lane prefetch worker, two workers), the same fused residual
  and `WW_Y_BF16` decisions. The branches `forward_layers` takes only for decode (graph buckets, grouped spans,
  features) are excluded by `chunk_pairable`.
- Lane B reaches its scratch through the same fields (swapped), so no two lanes share a scratch, staging, link or
  workspace buffer while a pair is in flight (lane tags fail any native call that would). The cuBLAS workspace size is
  the legacy size for lane B's contexts (`Role::PromptLaneB` → `legacy_mib`), so the library sees the same handle
  configuration (r78: workspace size changes the algorithm choice).
- Expert placement is not arithmetic (hot = pinned slot, cold = ring copy of the same pinned bytes; a slot is an
  address). Head-parallel on/off is bit-exact and unchanged (per step as today).
- What is not argued away: kernels whose result depends on timing (order-dependent float atomics) or a library
  heuristic that depends on the stream. The prime's hashes are identical across boots today, and the GPU identity
  test (§8) compares the pair against the serial run bit for bit.
- Prefix stores run in `prefill_prepare` before any chunk of the step is issued (synchronous reads of the session's
  own KV); the KV a chunk appends is its own session's. Sessions share no attention state.
- `prefill_step` was split into `prefill_prepare` / `prefill_apply` / `prefill_run` / `prefill_finish`
  (`model.rs:1752`–`1856`) with the same calls in the same order; `WW_PROMPT_LANES` unset never reaches the lane code
  (`lanes_now()` is 1, `select_lanes(…, 1)` is `select`, nothing is tagged, no lane is entered).

## 6. Lifetime

- Peer-written buffers are persistent and single-owner per lane (lane B's `PeerEvents`, TP staging, attention peer
  workspace, peer picks); nothing peer-written is shared between lanes except the cold ring (written by its own copy
  stream, recycled on its own events).
- Pooled transients: reissue only behind the all-stream epoch fence (registered lane streams included).
- Expert slots: fill published, free retired behind every stream, no in-place refill inside a lane (§3).
- Errors: a failing half drains both lanes (`ds_prompt_lanes_drain`) before that lane's buffers drop; the other lane
  continues and completes; the failed session gets the error (no partial KV commit: it is failed as a whole). A lane
  that cannot be entered aborts the pair (both drained, both fail). The join failing fails both.
- Lane B resources are installed only between `lane_enter(1)` and the next `lane_enter(0)` / `lane_leave`; the pair
  loop always ends in `lane_leave` (lane A installed, legacy streams), so decode, prefix stores, prompt release and
  the tails never see lane B.
- `WW_PROMPT_BUFFER_RELEASE`: `release_prompt_buffers` (between steps, no prompt in flight) also swaps lane B in,
  releases the same classes plus its attention workspace and peer picks, swaps back (`runtime_lanes.rs:284`).

## 7. Interactions

| Feature | With `WW_PROMPT_LANES=2` |
|---|---|
| Decode steps | Unchanged; run after the pairs on the legacy streams (joined); never see lane B resources |
| `WW_PROMPT_ORDER=rr` | All prefilling sessions run a chunk; pairs in slot order, an odd one alone |
| `WW_PROMPT_ORDER=arrival[:N]` | The two earliest arrivals pair (lane A = earliest); the guard has nothing to yield and is not consulted (`select_lanes`) |
| `WW_HEAD_PARALLEL_MIXED`, `decoders_active` | Unchanged (per step) |
| `WW_PREFILL_COPY_HIDE` | x staging: per lane (link's `x_stream`); attention mirror: per lane (`mirror_streams[lane][dev]`); picks cache: per lane (`PeerPicks` swapped; the picks epoch is process-wide, so the other lane's selection forces a copy); layer-20 hand-off: after the join, shared stream |
| `WW_HC_SIDE_STREAM` | Decode only; `ds_hc_side_begin` refuses while a lane is entered |
| `WW_UPLOAD_STREAM` | The ring declines while a lane's streams are installed (prompt chunks never used it: `target_prefill`) |
| Decode graphs / hop fusion / arena v2 | Prompt chunks are outside all three (unchanged); lane enter refuses while a capture stream is installed |
| Boot warm-up | Never pairs (round robin, one lane) |
| `WW_PREFILL_TIMING` | One line per pair: `lanes=2 a: pos=… rows=… b: …` (phase sums cover both chunks; `prefill_timing.py` needs a lanes mode) |
| Refused at boot | `WW_HOMES=2`, `WW_HOMES_THREADS=1`, `WW_PIPELINE_PREFILL=1`, `WW_MOE_CUDA_GRAPH=1`, `WW_POOL_TRIM=1`, `WW_CPU_EXPERTS=1`, `WW_GPU_PROMPT_DESC=1`, `WW_DEFER_FINISH=1`, `WW_PREFETCH=1` (production refuses none: tested) |
| Falls back to one lane | No stream tracking (`WW_FREE_ALL_DEVICES` unset and sync transients), any lane-B creation error |

## 8. Tests

- CPU (`cargo test`, `CUDA_VISIBLE_DEVICES=`): 378 passed, 0 failed, 100 ignored (bin); 10 passed (lib). New:
  `model::prompt_lanes::tests::{parses_strictly, refuses_unaudited_settings_only_when_on (incl. production.env),
  pairs_in_issue_order_with_an_odd_one_out, unpairable_chunks_run_alone_and_the_rest_still_pair,
  run_order_is_slot_order_for_rr_and_arrival_order_for_arrival, issue_plan_skews_lane_b_by_half_a_layer,
  admission_reserves_only_what_lane_b_lacks, boot_lines, lane_scheduling_keeps_every_output_and_pairs_as_expected
  (six 34-chunk prompts: 99 pairs + 6 tails; odd counts), a_session_finishing_mid_pair_hands_its_lane_to_the_next,
  arrival_with_two_lanes_runs_the_two_earliest}`, `runtime::lanes::tests::tags_and_publish_are_inert_without_lanes`,
  `dense_contexts` creation line for `prompt-lane-b`. The scheduler tests drive the real `select_lanes` /
  `run_order` / `group` in a mocked step loop with per-session hash chains (outputs independent of lanes and order).
- Mock (`env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>`, exit 0), case `prompt-lanes`
  (`tests/moe_pressure.cu` `prompt_lanes_protocol`), with stream tracking: 4 blocking streams; enter installs both
  devices' lane streams, nested enter and an installed capture stream are refused; A/B/A/B launches on both devices
  land on their lane's stream with **no wait and no record**; the publish fence is the only cross-lane wait (lane B
  on that device only); a slot freed in lane B is retired behind both lanes' streams on both devices (**negative
  control**: the same free outside a lane is not fenced against lane B's stream); **negative controls**: lane A's
  peer link in lane B, lane B's link and cold stream in lane A are refused and counted (3), untagged links never;
  join makes both legacy streams wait for all four lane streams; drain syncs four streams. Without stream tracking:
  `prepare` returns `cudaErrorNotSupported` and nothing is installed.
- GPU, ignored (§9): `runtime::lanes::tests::cuda_prompt_lanes_streams_ordering` (no weights) and
  `model::prompt_lanes_forward::tests::cuda_prompt_lanes_matches_serial` (weights).

## 9. Stage-1 GPU plan (GPU agent)

Build: `docker build --label org.opencontainers.image.revision=$(git rev-parse HEAD) -t ds4-flash-rs:prompt-lanes-<sha> .`
in the worktree. Production stopped for the identity tests (GPUs 1, 2).

1. **Ordering (no weights):**
   `WW_FREE_ALL_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 cargo test --release --locked --features recipe-prefill,flashinfer-prefill cuda_prompt_lanes_streams_ordering -- --ignored --nocapture`.
   Lane B reads lane A's late write only with the publish fence (7), reads the stale 0 without it (negative
   control); two 100 ms lane kernels finish in < 150 ms (overlap); a legacy kernel after both sees both flags.
2. **Identity (weights):** `set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR;`
   `WW_PROMPT_LANES=2 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WW_TEST_PACK=<pack> cargo test … cuda_prompt_lanes_matches_serial -- --ignored --nocapture`:
   two prompts × (4 × 12,288 + 77); serial / pairs / serial on one model; KV snapshots at every checkpoint and the
   first tokens bit identical; pairs > 0; lane-tag violations 0. Run it once more with `WW_SLOT_TABLE_VERIFY=1`
   and a small `WW_MOE_CACHE_GIB` so evictions happen inside the pairs; the check runs in decode steps (`model.rs`
   after `forward_batch`), so let each arm decode a few tokens and require `0 mismatched entries` and no
   `resident no-wait: plan mismatch` line. Then the per-lane activation traces: the same
   pair with `WW_ACT_TRACE=1`, `grep 'act-trace lane=a '` / `lane=b ` against the serial run's traces of the same
   chunk (strip the prefix; the labels are `forward_layers`' labels). Then `compute-sanitizer --tool racecheck` and
   `--tool memcheck` on a 2 × 4k pair (`WW_PREFILL_CHUNK=4096`).
3. **Go-on measurement** (stage-1 gate of the design): two cold sessions, 2 × 60k then 2 × 196k, as a pair vs the
   same two serially on the same boot (`/metrics prompt_lanes.pair_ms_sum` vs the two single chunks' `prefill-timing`
   lines; `WW_PREFILL_TIMING=1`), plus one nsys capture of a pair step (`WW_NVTX=1`): lane B kernels only on lane B
   streams, no lane-B kernel on stream 0. **Go if a pair step ≤ 0.85 × the serial pair and the traces are identical.**
   Read `lane_b_peak_bytes` and the first-pair log line for the measured lane B working set.
4. **Cold A/B** (only after a go), C / X / C, fresh boot per arm, two samples max per arm, ±8 % band:
   A = r77 production env; X = candidate image `WW_PROMPT_LANES=2`; A' = candidate image unset (proves the off path).
   Workloads: six-client cold 404k prime (`six_streams.py --seed 26611502719397 --input 404000 --output 128`), 100k
   needle hash (seed 3901), C1 / C6 404k decode and the 25k C6 phase after the prime.
   Gates: prime **−15 s or better** against both controls; prime hashes **6/6**; 100k needle content and reasoning
   hashes identical; decode phases within noise (expert fills read after the prime); uploads per chunk
   (`prefill-timing uploads_x1000`, cold hits) within 10 % of A; Xid count unchanged, no core / fatal / hang;
   recovered OOM retries not above A; VRAM floor per phase; `prompt_lanes.lane_tag_violations` 0;
   `prompt_buffer_release.released_bytes.lane_b` > 0 after the prime.

## 10. REVIEW-CHECKLIST self-audit (the design's 15 items)

| # | Item | Status |
|---|---|---|
| 1 | No lane B launch reaches the legacy stream | Done by construction (lane streams installed; sweeps in §4); stray synchronous calls are barriers (blocking streams). nsys check is in the GPU plan |
| 2 | Every per-device prompt singleton per lane or fenced | Done for `PeerEvents`, `prompt_descs`, `Link` staging, `Context::lt`, head-parallel workspace, kernel scratch, descriptor stages, mirror streams; `ColdStream` shared and fenced (§3); `PinnedRing` shared (event-fenced); `counts_mirrors` decode-only; `select_tile` / index scratch come from the swapped workspace or the pool |
| 3 | Same cuBLAS(Lt) workspace size per handle | Done (`Role::PromptLaneB` = legacy size) |
| 4 | Transient pool fenced across lanes | Done by the existing all-stream epoch (`WW_FREE_ALL_DEVICES=1` required; registered streams). GPU memcheck pending |
| 5 | Eviction never frees a slot the other lane's issued group reads | Done: fenced free + no in-place refill inside a lane; the 2-slot GPU unit test of the design is not written (the mock covers the fence) |
| 6 | Chunks never concatenated | Done (one chunk per lane) |
| 7 | Bounded replay per lane, layer-20 move per lane, Engram per lane | Done (two prefetch workers, per-lane `write_last_source` / slices) |
| 8 | Prefix stores / `debug_sync` vs both lanes | Stores run before the pair; `debug_sync` is a device sync (both lanes) |
| 9 | Error in one lane | Done: drain both, fail that session, continue the other |
| 10 | Fallbacks + metrics | Done: one prompt, unpairable chunks, admission refusal, no stream tracking, creation error; `steps_two`, `fallback_one`, lane B bytes. `interruptible` tool prompts never enter `step_batch`'s lanes (idle tool path); `capture_features` chunks are unpairable |
| 11 | `prompt_release` frees lane B | Done (class `lane_b`, omitted while zero) |
| 12 | `WW_PREFILL_TIMING` / NVTX per lane | Partly: one timing line per pair with both chunks; NVTX ranges are not lane-labelled; `prefill_timing.py` / `nsys_prefill.py` not extended |
| 13 | Flag off: byte-identical | By construction (§5); A' arm in the A/B |
| 14 | Refusal table | Done (9 settings) |
| 15 | Tests: traces, hashes, sanitizer, back-to-back primes; simulator re-run on a pair capture | Written: identity + ordering tests; the trace diff, sanitizer runs and the `prefill_pipeline_sim.py extract` re-run are GPU-plan steps |

## 11. Doubts (read before the GPU run)

1. **Anything not lane-private that could alias.** Lane-private objects reached through the swapped fields are safe
   as long as no code path caches one of their raw pointers elsewhere. Tagged and checked: dense contexts, peer
   links, cold streams. **Not tagged** (a stray cached pointer would alias silently): TP `Link` objects and their
   staging, attention `Buffer`s (workspace), the router read-back buffer, the kernel scratch pointer, `PeerPicks`.
   I found no static caching them (grep of statics in `native/` and `src/`), but this is the class the Xid 31
   history comes from; racecheck/memcheck on a pair is mandatory.
2. **Shared native singletons left:** `pinned_rings` (correct, host-coupled), `counts_mirrors` (decode), `FetchSplit`
   (decode), `deferred[16]` finish (refused), `hc_side` (decode), `handoff_streams` (post-join), the slot-free side
   streams (not used inside a lane), `epilogue_counters` (per stream), `PEER_PAGES_BYTES` (accounting), the picks
   epoch (forces copies), `STAGING_EPOCH` / `dense_scratch_epoch` (graph invalidation), `phase` timers (mixed),
   `LOOKAHEAD` (`WW_LOOKAHEAD_PROBE` diagnostic mixes lanes).
3. **Shared cold stream** serialises the two lanes' cold groups per GPU. If the go-on measurement shows lane B
   waiting on it (nsys: lane B's `done` waits), a per-lane ring at `WW_COLD_RING=64` (0.8 GiB) is the next
   experiment.
4. **Host coupling.** One thread issues both lanes and blocks ~11× per layer per lane (router read-back, the
   peer-index finish, descriptor counts). The half-layer skew is the only mitigation; if the host is the critical path,
   the gain shrinks toward the single-stream result. The peer-index finish host-syncs the lane's peer stream each
   indexer layer.
5. **Barriers that remain** (correct, slower): growth paths (first pair after boot or after a prompt release:
   lane B's buffers all grow inside the measured prime), pageable expert uploads, attention buffer growth.
6. **First-pair cost.** Lane B's cuBLASLt plans, peer link, TP staging and workspace are created on the first pair at
   serving time (the warm-up never pairs). The first pair of every prime after a prompt release regrows lane B.
7. **Memory.** Lane B adds ~3.3–4.1 GiB per GPU (computed) on a prime that runs at the 1 GiB headroom; admission
   takes it from the expert cache. If LFU evicts layer 0–19 experts, uploads per chunk rise (gate in §9).
8. **Code duplication.** `lane_attention` / `lane_moe` mirror `forward_layers`' prompt body; any later change to
   `forward_layers` must be mirrored until stage 2 shares the per-layer body (a refactor of `forward_layers` was
   avoided to keep the default path byte-identical).
9. **Legacy-stream semantics.** Correctness of stray calls relies on the legacy default stream's implicit
   synchronisation with blocking streams (documented CUDA behaviour; `cuda_prompt_lanes_streams_ordering` mode 3
   checks it on these GPUs).
10. **Expected gain is the design's** (simulated −38 to −45 s, realistic −25 to −35 s); nothing here measures it.
