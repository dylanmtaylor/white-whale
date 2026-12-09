<!-- status: rejected
conclusion: Prefill lever 2, cross-session chunk interleave: CPU simulation GO, but the built stage 1 (prompt lanes) failed its gate in r80.
link: ../../benchmarks/experiment-ledger.md#open-items-2026-12-09
-->
# Cross-session prompt-chunk interleave: design and CPU simulation (2026-12-08)

Branch `experiment/prefill-interleave` (from `main` `66b49bd`). **CPU-only study: no GPU, no container, no engine
code.** Inputs: the r78 prime profile ([docs/notes/prefill-profile-2026-12-08.md](prefill-profile-2026-12-08.md),
[r78 report](../../benchmarks/reports/r78-quality-prefill-20261208.md) §5–6), the three r78 nsys captures of the
six-client cold 404k prime (`/tmp/r78/nsys/N-p{20,100,188}.sqlite`, 27 whole chunks at ~37–73k, ~209–233k and
~381–404k) and the untraced timing run `T`. New: `benchmarks/harness/analysis/prefill_pipeline_sim.py`, its derived
templates `benchmarks/results/agents/r78-20261208/prefill-pipeline-templates.json.gz` (no prompts or keys) and its
output `prefill-pipeline-sim.{txt,json}` there.

Scope: the prompt scheduler and the per-chunk pipeline across sessions. Prompt-path copies and stream placement
(x broadcast slicing, layer-20 hand-off, prefix stores) belong to `experiment/prefill-copy-hiding` and are not
changed here. The two levers combine; section 3 says how.

## Summary

- **The pipeline as asked (chunk A in layers 0–19 while chunk B runs layers 20–39 with GPU 2 as owner) has almost
  nothing to overlap.** With bounded replay (`WW_PREFILL_BOUNDED_REPLAY=1`, `FIRST_LOCAL_DECODER = 21`), a prompt
  chunk runs all 12,288 rows through layers 0–19 and the layer-20 attention input, then writes layer 20's last
  source. After that it keeps only 128 rows (48 of the 204 chunks), or none (156 chunks skip the decoder). After the
  hand-off a chunk has **12.5 ms** of work (9.4 ms of it the hand-off copy itself), or **77–134 ms** on the 48
  chunks that keep 128 rows. Over the prime that is 5.6 s. **Simulated: 203.3 → 198.7 s (−4.6 s), below the 10 s
  bar. NO-GO for the layer-20 two-stage pipeline.**
- **The overlap worth having is between two sessions' chunks in layers 0–19.** Both chunks keep GPU 0 as owner; each
  runs on its own CUDA streams and its own peer-link and staging buffers, so each GPU fills the gaps where it waits
  for the other GPU with the other chunk's work. Simulated prime (two chunks per step, from two different sessions):
  **158.0–164.9 s (−38 to −45 s)**, against a floor of 143.6 s (GPU 0's busy time). Making each GPU the owner of
  one of the two chunks (the "each GPU owns one, is peer of the other" variant) adds only another 1.5–8 s. It also
  needs per-session prompt homes, and `WW_HOMES=2` already changes outputs even when run serially. Not proposed.
- **The streams are what make it work.** If both chunks are queued on the same in-order (legacy) stream per GPU,
  interleaved layer by layer, the simulator gives **−6.5 to −8 s**. That reproduces the measured null result of the
  same-prompt `WW_PIPELINE_PREFILL` (2026-11-30: "the owner's stream is the critical path"). Splitting each layer
  into 8 alternately issued phases on one stream gets −18 to −28 s, with more fragile host code.
- **Arrival order (lever 6)** does not change the wall in the ideal case (203.3 s). It cuts the mean first token
  **201.8 → 118.7 s (−41 %)**, and the first stream gets its first token at 34 s. As the engine is today it costs wall
  time: head-parallel prompt attention turns off in any step with a decoding session. That gives 220–223 s
  (128-token outputs) or 242 s (long outputs). Keeping head-parallel on for the prompt chunk of a mixed step brings
  it back to 206–208 s with a mean of 120–121 s. Arrival order plus two lanes: **157.5–164.8 s wall, mean first token
  105–110 s**.
- **Memory:** the second lane needs its own prompt working set, about **+4.5–5 GiB per GPU** with every
  grow-only prompt buffer doubled. Doubling only the cross-GPU buffers and sharing the GPU-local scratch in strict
  alternation gives **~3–3.5 GiB**. The prime leaves ~1 GiB headroom (the expert cache fills the rest), so the cache
  gives that memory up through its reserve / OOM-evict path. Keep `WW_PROMPT_BUFFER_RELEASE=1`. It never fires
  while a prompt is in flight. The lane-2 buffers must be registered with it.
- **Cost: 13–18 engineering days** for the stream version. The bulk is the per-lane stream audit and the
  per-lane native state (peer link, descriptors, staging, scratch, transient-pool fences), plus a 2–3 day GPU
  prototype gate first. **GO for a stage-1 prototype** of the two-lane design (not the layer-20 pipeline). Gate:
  pair step ≤ 0.85× the serial pair and per-lane activation traces identical. If the prototype shows < 10 %, stop
  and take lever 6 alone (1–2 days, lossless).

## 1. Per-chunk timeline per GPU today

The profile names the devices container-locally: GPU 0 = host GPU 1, GPU 1 = host GPU 2. `stage_owner(layer)` is
GPU 0 for layers 0–19 and GPU 1 for 20–39 (`src/runtime.rs`). `forward_layers` moves `h` / `mix` to GPU 1 at layer
20 (`move_activation_bf16`, the 503 MB P2P 0→1 copy). Head-parallel attention (`WW_HEAD_PARALLEL_PREFILL`) splits
the heads 32/32 for every chunk, and the full-slot expert parallelism splits the experts even/odd. The KV,
compressed sources and index selection stay on the owner; the peer reads mirrors (`src/attention.rs`,
`forward_group_tp`).

Split at the layer-20 hand-off (from the templates: per-chunk GPU busy union, both / one / neither, exposed copies;
ms per chunk, means of the captured chunks):

| Phase | Position | Wall | GPU 0 busy | GPU 1 busy | both | GPU 0 alone | GPU 1 alone | copy only | nothing |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| layers 0–19 (+ layer-20 input) | 37–73k (7) | 885 | 633 | 504 | 391 | 241 | 112 | 121 | 20 |
| | 209–233k (7) | 1007 | 748 | 618 | 503 | 243 | 115 | 123 | 23 |
| | 381k, keeps 128 rows (5) | 1142 | 867 | 738 | 617 | 250 | 121 | 128 | 26 |
| after the hand-off | skip-decoder chunks (156 of 204) | **12.5** | 0 | 1.7 | 0 | 0 | 1.7 | 9.4 (the hand-off copy) | 1.4 |
| | 128-row chunks (48 of 204) | **77–134** | 15–18 | 34–49 | 1–5 | 10–17 | 28–47 | 27–52 | 7–22 |

Idle time per chunk at ~218k: **GPU 0 is idle 259 ms of 1007** (GPU 1 alone 115, copy only 123, nothing 23),
**GPU 1 is idle 389 ms** (GPU 0 alone 243, copy 123, nothing 23). Per layer (÷ 20, ~50 ms with the indexer layers
averaged in) that is ~13 ms idle on GPU 0 and ~19.5 ms on GPU 1. Most of it comes in 0.5–10 ms gaps; GPU 1 also
has 108 ms per chunk in gaps of 10 ms or more (the owner-only stretches plus the indexer layers). The layer
anatomy from the profile, at ~41 ms for a layer without an indexer:

| Step in a layer | GPU 0 (owner) | GPU 1 (peer) | Link |
|---|---|---|---|
| attention, head-parallel | heads 0–31, TP `wq_b` / `wo_a` halves | heads 32–63 | attention-output halves 1→0, `wo_b` exchanges |
| owner phase | residual / HC update, router, dense + shared expert | **idle 7–9 ms** | x broadcast 125.8 MB 0→1 (38.8 ms per chunk exposed) |
| experts | even experts (+ cold ring) | odd experts, 2–4 ms longer | collect 4 slices 1→0 |
| owner tail | last slice, `finish_peer`, residual, dense | **idle ~4 ms** | — |
| indexer layers (4 per chunk) | 35–80 ms blocks on both GPUs | | |

So the critical path is GPU 0's layers 0–19. GPU 1 never owns anything big in a prompt chunk. The 48
decoder-carrying chunks give it 34–49 ms of owner work at the very end.

Note on the profile's copy table: the two 314.6 MB P2P 1→0 copies labelled "layer-20 hand-back" run at ~49 ms and
~690 ms into a ~1010 ms chunk, between the routers of layers 0/1 and 13/14. These are the Engram apply points of
layers 1 and 14, not layer 20. In the captures the only layer-20 copy is the 503 MB hand-off at ~997 ms.

Host (engine thread, from the captures' CUDA runtime rows): time **not** inside a synchronising call (event / stream
/ device sync, synchronous `cudaMemcpy`) is 150–270 ms per skip chunk (17–27 %) and 410–470 ms on the final
decoder-carrying chunks (36–38 %). Of that, `cudaLaunchKernel*` is 39 / 129 / 252 ms at ~37k / 209k / 381k. Over the
prime it adds up to 49 s, 24 % of 203 s. The "~10 %" estimate is too low. The thread blocks in about 230
`cudaEventSynchronize` per chunk (~11 per layer: the prompt descriptor counts, `ds_prompt_desc_counts` /
`ds_desc_counts_wait`; EP group ordering, staging-ring and pinned-ring slots).

## 2. Design

### 2.1 Which pipeline

| Option | What overlaps | Simulated prime | Verdict |
|---|---|---:|---|
| Layer-20 two-stage (as asked) | chunk i's post-hand-off work with chunk i+1's layers 0–19 | 198.7–198.8 s (−4.6 s) | NO-GO: < 10 s; the stage after layer 20 is 12.5 ms |
| **Two lanes, same owner, per-lane streams** (`pairs2`) | two sessions' layers 0–19, each GPU fills its waits with the other lane | **158.0–164.9 s (−38 to −45 s)** | **GO for stage 1** |
| Two lanes, one in-order stream per GPU, per layer | same, but issue order fixed per layer | 195.2–196.8 s (−6.5 to −8 s) | matches the 2026-11-30 null result |
| Same, 4 / 8 issue phases per layer, lane B skewed half a phase | | 183.2–191.2 / 175.8–184.9 s | fallback if streams cannot be made safe |
| Two lanes, owner swapped for the second lane | each GPU owns one chunk, is peer of the other | 152.3–157.1 s (pairs), 153.9–160.6 s (continuous) | +1.5–8 s over same-owner; needs per-session prompt homes (KV of layers 0–19 on GPU 1, `WW_HOMES=2` decode, which changes outputs even serially (ledger E4) and was rejected again on speed in round 31). Not proposed |

Why the same owner: the session's attention state for layers 0–19 (KV, compressed sources, indexer cache) lives on
GPU 0 and the decode path expects it there. A second lane on GPU 0 changes where nothing is stored. It only changes
*when* kernels run. GPU 0's own work (143.6 s) remains the floor. GPU 1 (118.9 s) has 25 s of slack, so the owner
swap's balanced floor (131.3 s) is the most it could add.

### 2.2 Structure

- **Step shape.** `Model::step_batch` collects the prefilling sessions and pairs them in round-robin order (oldest
  two with lever 6). For each pair it calls a new `forward_prompt_pair` (in `src/batch.rs`, next to
  `forward_layers_lanes`), then the next pair, then the decode group as today. A pair is two single-session chunks
  of ≤ 12,288 rows each, never merged into one GEMM (merging changes shapes and split-K plans). An odd session out
  runs alone through today's `forward_layers`. A pair steps both lanes layer by layer on one engine thread. Lane B
  is issued half a phase behind lane A (A attention, B owner tail of the previous layer, A owner phase, B attention,
  …), so when the host blocks on one lane's counts the other lane already has work queued on its own streams.
- **Streams.** Lane A keeps today's streams (legacy stream per device, plus its cold / transfer / stage / TP side
  streams). Lane B gets a full set of **non-blocking** streams per device: compute, cold, collect transfer, x stage,
  TP link. The issuing hook already exists: `ds_stream()` returns the thread-local `ds_capture_streams[device]`
  (`native/stream.cuh`, used for decode-graph capture). Set it to lane B's stream while issuing lane B and restore
  it afterwards (a guard type). Everything lane B launches through `ds_stream()` then lands on its streams. Every
  native side stream that is a per-device singleton (`PeerEvents::xfer`, `x_stream`, `stage_stream`, the
  `ColdStream`, the TP `Link` streams) gets a per-lane instance.
- **Implicit ordering audit (the main risk).** Today's prompt path relies on the legacy default stream's implicit
  synchronisation with blocking streams. The profile names it ("a peer copy on the peer's legacy null stream also
  held back the primary's null stream", `moe.cu` comments). Lane B on non-blocking streams loses that. Every
  ordering lane B needs has to be an explicit event: x ready → peer experts, collect slices → `finish_peer`,
  attention halves → `wo_b`, layer-20 move, Engram rows (P2P 1→0 at layers 1/14). It also has to cover the
  synchronous calls (`cudaMemcpy` D2H in `ds_moe_*`, `cudaFree` / `ds_free` fences, `debug_sync`). Some calls
  still synchronise the legacy stream, and a legacy-stream call made while lane B is issued would serialise
  against lane A. Those must go to lane B's stream or be fenced on purpose.
- **Dependencies between the lanes:** none in the arithmetic. Different sessions share no KV, compressor or window
  state; the same-prompt divergence of 2026-11-30 came from a shared CSA compressor source between consecutive
  chunks of one prompt. The scheduling dependencies are resource reuse: each lane's buffers are reused only by that
  lane's next layer, in stream order, and the step ends with both lanes complete (one `join` per pair before the
  decode group or prefix stores).
- **Per-lane state** (one instance per lane, per device unless noted):

  | State | Where | Today | Lane B |
  |---|---|---|---|
  | Expert-parallel peer link: `staging`, `routes`, `peer_meta` / `primary_meta`, `x_early`, events, slice events | `native/moe.cu` `PeerEvents` (one per device pair) | single-buffered, event-fenced | **second instance**: x landing, routes and metadata are written by one GPU and read by the other; sharing them would serialise lane B's broadcast behind lane A's peer experts |
  | Prompt descriptors (`rows`, `jobs`, `cold`, `counts`, pinned `host_counts` / `host_cold`, `counts_ready`) | `PromptDesc prompt_descs[16]` | one per device | per (device, lane): the counts read-back of lane A must not be overwritten by lane B's build |
  | Counts mirror | `CountsMirror counts_mirrors[16]` | one per device | per lane |
  | TP-dense staging (9 buffers × 2 links) | `src/parallel_dense.rs` `Link` | grow-only, 1.54 GiB head-parallel | **second set** (cross-GPU wires) |
  | cuBLASLt prompt scratch + handle | `native/dense.cu` `Context::lt` | one per GPU, 0.8 GiB | per lane, or alternated (2.4). **Workspace size identical per handle:** r78 showed `WW_CUBLAS_WORKSPACE_MIB` changes algorithm choice |
  | MoE kernel scratch | `moe.rs` `DeviceCache::scratch` | 0.78 GiB | per lane or alternated |
  | Cold ring (`ds_cold_stage`) + cold scratch | `recipe_prefill.cu` `ColdStream`, `dense.cu` `PinnedRing` | one ring per device | per lane (the ring recycles slots after its own group's kernels; a second consumer stream breaks that fence) |
  | Head-parallel peer workspace (pages, indices, LSE) | attention, persistent | one per device | per lane (the 2026-12-05 Xid 31 was an LSE stride overwriting indices in exactly this workspace) |
  | Transients (`h`, `mix`, `x`, `y`, q/o halves) | `Runtime::pools` | stream-ordered reuse on one stream | **pool frees must be fenced against the lane stream that used the buffer** (or one pool per lane): with two streams a block freed by lane A could otherwise be handed to lane B while A's kernels still read it. The `WW_POOL_TRIM` Xid 31 (ledger) was this class |
  | Expert-cache slot acquisition | `DeviceCache::acquire_for_group` (`group_start` clock) | protects the current group | must protect both lanes' in-flight groups: lane B's eviction must not free a slot lane A acquired whose kernels have not run |
  | Engram gather worker | `with_prefetched_engrams` | one worker per chunk | one per lane (two threads; pure CPU reads of mmapped rows) |
  | Phase timers / NVTX / `prefill-timing` | `runtime::phase` | global per chunk | per lane (otherwise the timing log interleaves) |

- **Exactness argument.** Each chunk runs the same kernels on the same shapes and inputs as when it runs alone. Its
  routes, `x`, `h`, `mix` and scratch are its own (per-lane buffers, or alternation fenced by events). Expert
  placement does not change arithmetic: hot / cold comes from the static cold plan (`WW_COLD_PLAN`), and a slot
  is only an address. The remaining sources of difference are kernels whose result depends on *timing* (atomics
  with order-dependent float sums) and library heuristics that depend on the stream or workspace. The prime hashes
  are identical across boots today, which argues against the first. The second is the cuBLASLt workspace size
  (r76/r78) and must be identical per lane. The check: per-lane activation traces (`trace_act`, as
  `forward_layers_two_chunks` has) identical to the serial run, layer by layer, on a two-session 24k + 24k pair.
- **Host thread.** One engine thread is enough on throughput: 49 s of non-blocked host time over a 158–165 s prime
  is ~30–31 %. The constraint is latency. The host blocks ~11 times per layer per lane on events, so before each
  blocking wait on lane A, lane B's next phase must already be queued (the half-phase skew). Two issuing threads
  (`WW_HOMES_THREADS`-style) are not needed. They would also break the single-thread invariants that
  `decode_arena_v2`, `hop`, `upload_stream` and `moe/peer_ring` refuse to boot without.
- **Decode interaction.** Unchanged in kind: prompt pairs run first in the step, then the decode group. Hop-fusion
  landings are decode-only (`moe::staging_x_target` returns null under `target_prefill`). The HC side stream and the
  upload stream are decode paths. `residual::hc_join` is a no-op on the prompt path but has to join both lanes if
  that ever changes. Head-parallel stays on in a pair: each lane's attention call is a single span, and
  `decoders_active` is per step as today. The first token of a finished session still waits for the rest of its
  step (today 6.1 s). With pairs the step is three pair-steps (~1.5 s each) instead of six chunks, so that wait is
  about 3 s. Returning after each pair-step would shorten it further but makes more mixed steps (head-parallel off;
  see lever 6).
- **Fallbacks.** Run one lane when only one prompt is prefilling, when `capacity()` cannot reserve lane B's
  working set (section 4), when either chunk needs features (`capture_features`, the DSpark observe rows), or for
  `interruptible` tool prompts. An error in one lane fails that session only (the `Lane.dead` pattern of
  `forward_layers_lanes`), after joining both lanes' streams.

## 3. Expected prime time and first-token times

`prefill_pipeline_sim.py simulate` (output in `results/agents/r78-20261208/prefill-pipeline-sim.txt`). Calibration:
round robin replays to **203.3 s** against the measured 203.5 s span. GPU busy 143.6 / 118.9 s (profile: 145 / 121).

| Schedule | Prime, loose / strict deps | Mean first token (server) | First stream | Notes |
|---|---:|---:|---:|---|
| `rr` (today) | 203.3 / 203.3 s | 201.8 s | 196.1 s | measured client 204.4 / 204.2 s |
| `stage2` (layer-20 pipeline) | 198.7 / 198.8 | 197.2 | 192.1 | −4.6 s |
| `lanes2` (continuous two lanes) | 155.4 / 162.6–163.5 | 154.3 / 161.4 | 150.3 / 157.1 | upper bound of the lane design |
| **`pairs2`** (two-lane pair steps, the proposed shape) | **158.0 / 164.9** | 156.7 / 163.6 | 152.0 / 158.7 | **−38 to −45 s** |
| `pairs2-1stream` (one in-order stream, per layer) | 195.2 / 196.8 | | | −6.5 to −8 s |
| `pairs2-1s-u4` / `-u8` (4 / 8 phases per layer) | 183.2 / 191.2, 175.8 / 184.9 | | | |
| `pairs2-swap` (owner swapped for lane B) | 152.3 / 157.1 | | | not proposed |
| `fcfs-ideal` (arrival order, no decode effect) | 203.3 | **118.7** | **34.0** | −41 % mean |
| `fcfs-pairs2` (two oldest sessions as a pair) | 157.5 / 164.8 | **105.0 / 110.0** | 52.6 / 55.1 | both levers |

Arrival order with the finished sessions decoding during the remaining prompts (analytic, from the measured chunk
times). Head-parallel is off for the chunk of any step with a decoder (+17–23 %, ledger round 21), plus ~30 ms of
decode per step:

| Variant | Prime | Mean first token |
|---|---:|---:|
| 128-token outputs (the r78 fixture: ~18 steps each) | 219.7–223.2 s | 126.9–128.6 s |
| long outputs (a decoder in every step) | 241.9 s | 138.0 s |
| 128-token outputs, head-parallel kept on for the prompt chunk | 206.0 s | 120.1 s |
| long outputs, head-parallel kept on | 208.4 s | 121.3 s |

How the model works and where it is optimistic:

- **Model.** Tasks are each GPU's kernel-busy segments, the P2P copies per direction and the exposed host / local
  copies per GPU, taken from the captures. A task depends on the previous task of its resource, and on what it
  waited for whenever its resource sat idle before it. *Loose* uses only those edges. *Strict* adds a barrier at
  every measured state change. A chunk alone replays its measured timeline exactly. Two chunks on one GPU are
  serialised.
- **Not in the model:** slow-down from two lanes' kernels sharing SMs and HBM bandwidth when they do overlap;
  host-issue coupling beyond the skew; extra cold-expert uploads if the cache shrinks (section 4); the 128-row
  decoder tail chunks pairing with full chunks. Realistic expectation: **−25 to −35 s** (strict `pairs2` derated by
  roughly a third), consistent with r78's lever estimate (−20 to −35 s).
- **Combining with copy hiding** (`experiment/prefill-copy-hiding`). Hiding the exposed copies takes "copy only"
  time out of a single chunk. The lanes fill the same gaps with the other chunk's work. Together they are
  sub-additive: the floor is GPU 0's 143.6 s either way. Expect the second lever to add roughly half its stand-alone
  gain. Re-run the simulator on captures of whichever lands first.
- **Mean first token:** two lanes move every session's prefill end forward (mean −38 to −45 s, the six still finish
  together). Arrival order spreads them (mean −83 s). Both: mean −92 to −97 s, first stream at ~53–55 s.

## 4. Memory

A second chunk in flight needs a second working set. Per-GPU estimate at 12,288 rows, from the R4-1c inventory
(`docs/notes/prompt-buffer-release-2026-12-06.md`; computed, not measured):

| Class | GPU 0 (owner both lanes) | GPU 1 (peer both lanes) | Double or alternate |
|---|---:|---:|---|
| TP-dense staging (head-parallel) | 1.54 GiB | 1.54 GiB | double (cross-GPU) |
| cuBLASLt prompt scratch | 0.80 | 0.80 | alternate possible (GPU-local) |
| MoE kernel scratch | 0.78 | 0.78 | alternate possible |
| Expert-parallel peer link | small (metadata) | 0.75 | double (cross-GPU) |
| Cold ring + cold scratch | ~0.2 | ~0.2 | double (ring fence) |
| Transients (h 0.5, x / y 0.5, q/o halves, routes) | ~1.5 | ~0.8 | per lane (pooled; reclaimable) |
| **Total, all doubled** | **~4.8 GiB** | **~4.9 GiB** | |
| **Total, scratch alternated** | ~3.2 GiB | ~3.3 GiB | |

- The prime runs at the 1 GiB cache headroom (`WW_MOE_HEADROOM_MIB=1024`). r78's lowest free VRAM was 278 / 166 MiB
  in the 400k needles, so the memory has to come out of the expert cache. Reserve lane B's grow-only buffers
  through the cache's reserve path (as TP staging already does), not through the OOM-and-retry path. That path
  worked in r78 (29 recovered retries) but is not something to schedule on. 4.8 GiB is ~370 experts of 13.3 MB per
  GPU. LFU should evict decode-only experts of layers 20–39 first, since the bounded-replay prime does not touch
  them. If it evicts layer 0–19 experts, every prompt chunk re-uploads them: up to ~82 ms of extra PCIe per chunk
  per GPU, i.e. up to −17 s of the gain in the worst case. Gate it (section 5: uploads per chunk).
- Admission: start lane B only if the reserve succeeds. Otherwise the pair runs serially (one lane, today's path).
  Above ~400k tokens the 128-row decoder tails and the bigger indexer working set are the tightest point. Check the
  VRAM floor in the A/B.
- **`WW_PROMPT_BUFFER_RELEASE`: keep it on.** `release_prompt_buffers` runs only between scheduler steps with no
  prompt in flight (`prompt_release::due`), so it never runs inside a pipelined prime. Register lane B's classes
  (second TP link set, second peer link, per-lane LT / kernel / cold scratch) in `prompt_release` so they are freed
  after the prime too. Otherwise decode permanently loses ~3–5 GiB of cache per GPU, which undoes R4-1c (coding
  fills ×0.59 → back up). Lane B buffers are created lazily on the first pair step, so single prompts (agent turns)
  never pay for them.

## 5. Risk, effort, stages, A/B

**Risk** (the prompt path's Xid 31 history is all lifetime / cross-GPU-write bugs, and this change adds a second
writer to every one of those structures):

- Peer-written buffers: the 2026-12-05 Xid 31 was the head-parallel LSE stride overwriting window indices in the
  persistent peer workspace (`docs/notes/flash-mla-lse-stride-fix-2026-12-05.md`). Round 12's chunk-16384 run hit a CE
  write fault (`FAULT_PDE`, GPU 1, "updating attention window failed with error 719", ledger) with event-ordered
  copies off. The pool-trim run faulted on a pooled buffer read after free. Asynchronous TP2 peer prefill faulted
  until `WW_TP2_ASYNC_PEER=0`. Every per-device singleton in the table of 2.2 that is missed becomes a
  cross-lane write race. These show up as Xid 31 (wrong address) or as silent output changes.
- Implicit legacy-stream ordering lost on lane B (2.2). Silent corruption is the likely failure, not a crash. The
  per-lane trace identity test and `compute-sanitizer --tool racecheck/memcheck` on a small pair are mandatory.
- Memory: cache evictions of prompt-layer experts (section 4).
- Benefit risk: the 2026-11-30 attempt measured no gain. The simulator attributes that to the single in-order
  stream (−6.5 to −8 s modelled), but the explanation is unproven until stage 1 measures it.

**Effort** (realistic, stream version): stage-1 prototype 2–3 days. Then lane-stream plumbing and the implicit
ordering audit 4–5; per-lane native state (peer link, descriptors, counts, cold ring, LT handle, scratch,
head-parallel workspace, pool fences, slot protection) 4–5; scheduler, `forward_prompt_pair`, fallbacks, metrics,
`prompt_release` classes 2; tests 2–3. **Total 13–18 days** including the GPU A/B, more if a fault hunt starts.
Lever 6 alone: 1–2 days (scheduler order + head-parallel gate for mixed steps), lossless, CPU-testable.

**Stage plan**

0. *(this document, CPU)* Simulator go/no-go. Result: layer-20 pipeline **NO-GO** (−4.6 s); per-layer single-stream
   interleave **NO-GO** (−6.5 to −8 s); two-lane streams **GO** (−38 to −45 s simulated).
1. *(GPU, 2–3 days, prototype behind `WW_PROMPT_LANES=2`, not production quality)* Lane-B streams via the
   `ds_capture_streams` hook, second `PeerEvents` / `PromptDesc` / TP link / LT context, everything else alternated
   or serialised by events. Measure two cold sessions (2 × 60k, then 2 × 196k) paired against the same pair run
   serially on the same boot, plus one nsys capture of a pair step. **Go if the pair step ≤ 0.85× the serial pair
   and the per-lane traces are identical. Otherwise stop and do lever 6 only.**
2. *(8–11 days)* Full per-lane state, pool fences, slot protection, admission, fallbacks, `prompt_release`
   registration, metrics, tests.
3. *(1–2 days)* A/B and qualification.

**A/B plan** (cold arms only, fresh boot per arm; two samples per arm, A/B/A bracket, quote the ±8 % band):

- Arms: A = production r77 env; B = candidate image, `WW_PROMPT_LANES=2`; A' = candidate image with the flag
  unset (must equal A: proves the off path is untouched).
- Workloads: the six-client cold 404k prime (`six_streams.py --seed 26611502719397 --input 404000 --output 128`),
  `six_cold.py --seed 880001`, the 100k needle hash (`needle_hash.py`, seed 3901), C1 / C6 404k decode and the 25k
  C6 phase after the prime.
- Gates: **prime −15 s or better** (both B samples, against both A brackets); **prime output hashes identical 6/6**;
  **100k needle content and reasoning hashes identical** to A; decode phases (C1, C6, 25k) within the noise band,
  with expert fills read after the prime to show the cache recovered; **Xid count unchanged, no core / fatal /
  hang**; recovered OOM retries not above A; uploads per chunk (`prefill-timing` `uploads_x1000`, cold hits) within
  10 % of A; VRAM floor recorded per phase.
- Lever 6 is an independent arm: prime wall ≤ A + 5 s with head-parallel kept on (simulated +2.7 to +5.1 s), the first-token distribution
  (expect mean ~120 s, first ~34 s), identical hashes.

## 6. REVIEW-CHECKLIST (implementer)

- [ ] No lane B launch reaches the legacy default stream: grep every `cudaStream_t` argument on the prompt path for
      `0` / `nullptr` / `cudaStreamLegacy` / `cudaStreamPerThread`, and every synchronous `cudaMemcpy` /
      `cudaMemset` / `cudaFree` reachable from `forward_prompt_pair`. nsys of a pair step shows lane B kernels only
      on lane B streams.
- [ ] Every per-device singleton in `native/moe.cu`, `recipe_prefill.cu`, `dense.cu`, `parallel_dense.cu`,
      `attention*.cu` that a prompt chunk writes is per lane or explicitly fenced: `PeerEvents`, `prompt_descs`,
      `counts_mirrors`, `ColdStream`, `PinnedRing`, `Link` staging, `Context::lt`, the head-parallel peer
      workspace, the MoE kernel / cold scratch, `select_tile` / index scratch.
- [ ] Each lane's cuBLASLt handle has the same workspace size as today's (`WW_CUBLAS_WORKSPACE_MIB`); no lane falls
      back to the cuBLAS default pool.
- [ ] Transient pool: a block freed by one lane is not handed to the other lane before the freeing lane's stream has
      passed its last use (stream-ordered free with an event, or one pool per lane). Test with
      `WW_ASYNC_TRANSIENTS=0` (production) and under `compute-sanitizer --tool memcheck`.
- [ ] Expert-cache eviction never frees a slot that the other lane acquired for an issued-but-not-run group.
      Unit test with a 2-slot cache and two lanes.
- [ ] Chunks are never concatenated: each lane's GEMMs keep their 12,288-row (or tail) shapes; no shared split-K
      plan between lanes.
- [ ] Bounded replay per lane: `write_last_source` and the 128-row retain, `advance_deferred_windows` for skip
      chunks, the layer-20 move per lane, Engram rows per lane (two gather workers).
- [ ] Prefix-checkpoint stores and `store_prefill` run only after both lanes joined (or after the storing lane's
      stream is fenced); `debug_sync` joins both lanes.
- [ ] Error in one lane: both lanes' streams are joined before any buffer is dropped; the other session's chunk is
      either completed or its session is failed cleanly (no partial KV commit).
- [ ] Fallback to one lane when the lane B reserve fails, when only one prompt prefills, for `interruptible`
      prompts and for `capture_features` chunks. Metrics: pair steps, single fallbacks, lane B bytes.
- [ ] `prompt_release` frees lane B classes after the prime; `release_prompt_buffers` still refuses to run with a
      chunk in flight; the new classes appear in the `prompt buffers released:` line.
- [ ] `WW_PREFILL_TIMING` and NVTX ranges are per lane (`lane=a|b` field) so `prefill_timing.py` /
      `nsys_prefill.py` still work; `nsys_prefill.py` chunk windows overlap under pairs (extend it).
- [ ] Flag off (`WW_PROMPT_LANES` unset): byte-identical behaviour and no extra allocations (A' arm).
- [ ] Refusal table entries (as `hop.rs`, `upload_stream.rs`, `decode_arena_v2.rs` have): refuse to boot with
      `WW_HOMES=2`, `WW_HOMES_THREADS=1`, `WW_PIPELINE_PREFILL=1`, `WW_MOE_CUDA_GRAPH=1`, `WW_POOL_TRIM=1`
      until audited.
- [ ] Tests: per-lane `trace_act` identity against the serial run (2 × 24k pair, then a 404k prefix pair); prime
      hashes 6/6; 100k needle hash; compute-sanitizer racecheck + memcheck on a 2 × 4k pair; three back-to-back
      cold primes with no Xid.
- [ ] Re-run `prefill_pipeline_sim.py extract` on a pair-step capture and compare measured against simulated (the
      model's credibility for the next round).

## Files

- `benchmarks/harness/analysis/prefill_pipeline_sim.py`: `extract` (nsys sqlite + timing logs → templates) and
  `simulate` (the schedules above). Regenerate with:
  ```
  R=benchmarks/results/agents/r78-20261208
  python3 benchmarks/harness/analysis/prefill_pipeline_sim.py extract $R/prefill-pipeline-templates.json.gz \
      $R/T.server.log.gz /tmp/r78/nsys/N-p20.sqlite:$R/N.server.log.gz \
      /tmp/r78/nsys/N-p100.sqlite:$R/N.server.log.gz /tmp/r78/nsys/N-p188.sqlite:$R/N.server.log.gz
  python3 benchmarks/harness/analysis/prefill_pipeline_sim.py simulate $R/prefill-pipeline-templates.json.gz \
      --json $R/prefill-pipeline-sim.json
  ```
- `benchmarks/results/agents/r78-20261208/prefill-pipeline-templates.json.gz` (27 chunk templates, 73,156 tasks, the
  204 untraced chunk times), `prefill-pipeline-sim.txt`, `prefill-pipeline-sim.json`.
