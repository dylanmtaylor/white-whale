<!-- status: promoted
conclusion: Prompt buffer release (`WW_PROMPT_BUFFER_RELEASE`, R4-1c); live since r70.
link: ../../benchmarks/reports/r70-c1-levers-20261206.md
-->
# Prompt buffer release (`WW_PROMPT_BUFFER_RELEASE`, R4-1c, 2026-12-06)

Round 4 item R4-1c (follow-up of [R4-1](../../benchmarks/reports/r4-1-tp-dense-20261206.md)). Branch
`experiment/prompt-buffer-release`, cut from `main` at `466a26c`. **Status: built and tested on the CPU only
(unit tests plus the mocked native harness). Nothing here has run on a GPU, and the sizes below are computed from
the code, not measured.** Default off: with the flag unset or `0`, no code path changes.

## The finding it follows

R4-1 arm P (`--chunk-size 512`, TP dense on) against three production controls (chunk 12288):

- coding fills ×0.71, prime-phase decode fills ×0.70, C1 fills ×0.85;
- C6 404k `forward_ms` −1.29 ms;
- free-VRAM floors 0.5–1.5 GiB higher.

The prime costs +120 % at chunk 512, so the chunk itself cannot move. The hypothesis: buffers sized by the prompt
chunk stay allocated after the prompt and take memory the expert cache would otherwise hold for the whole decode
phase.

## Why the expert cache cannot use this memory today

`DeviceCache::capacity()` budgets `resident + cudaMemGetInfo free − WW_MOE_HEADROOM_MIB` (capped by
`WW_MOE_CACHE_GIB`). With `WW_LAZY_CAPACITY=1` it runs only when a layer must upload an expert.

- **Reclaimable:** the transient pools (`rt.buffer`, capped by `WW_TRANSIENT_POOL_MIB`). A short `capacity()` frees
  idle pool buffers first (`reclaim_rank_headroom`), so pooled prompt leftovers are already returned on demand.
- **Not reclaimable:** every buffer below. Each is a plain `cudaMalloc` that grows only, and its owner never shrinks it.
  The pressure path (`run_pressure`) trims only pooled scratch, the idle peer index and the decode arena.

So, answering the item's question: `WW_LAZY_CAPACITY=1` does see freed memory at the next miss
(`cudaMemGetInfo`), but nothing frees these buffers.

## Inventory

Sizes are per GPU, for one chunk of B rows. The model sizes are hidden 5120, K = 6 routes per token, `wq_b`
32768 × 1280, `wo_b` 5120 × 8192, head 129280 × 5120. Both GPUs hold the same classes, because layers 0–19 are
owned by the first GPU and layers 20–39 by the second, so each GPU is the owner of one half and the peer of the other.

| # | Buffer | Owner / allocation | Grows with | B = 12288 | B = 512 | Decode needs | Freed today | Released by this flag |
|---|---|---|---|---:|---:|---:|---|---|
| 1 | TP2 prompt rank I/O | `moe/tp2.rs` `Workspace::io` (`grow_rank_io`, plain, on the layer's peer) | (x + K·x) = 7 · B · 5120 · 4 B | **1.64 GiB** | 70 MiB | 0 (prompt-only) | never (`WW_RANK_DROP` frees the shards, not this) | yes |
| 2 | TP-dense staging | `parallel_dense.rs` `Link` × 2, 9 `Staging` each (`grow`, plain, reserved through the cache) | `wo_b` halves: home_input / peer_input B·8192 f32, home_parts B·5120, wires B·2048; after a **mixed** step (decoders active, so no head-parallel path) `wq_b` gathers B·32768 into home_parts and B·16384 into peer_parts | **1.54 GiB** (head-parallel only); **up to 3.81 GiB** after a mixed 12288-row step | 64–160 MiB | a few MiB (`wq_b`/`wo_b` at ≤ 60 rows); the head gather is 60 · 129280 · 4 = 31 MB | never ("only grows") | yes |
| 3 | Dense prompt GEMM scratch | `dense.cu` `Context::lt.scratch` (cuBLASLt MXFP8 workspace, one per GPU) | the largest wide prompt GEMM. `wq_b`'s half: x B·1280 + W 16384·1280 + **result B·16384·4** + 16 MiB | **0.80 GiB** | 70 MiB | 0 (prompt-only) | never | yes |
| 3b | Dense BF16 input, split-K partials | `Context::short_input`, `Context::partial` | B · cols · 2 for BF16-weight (mode 1/6) prompt GEMMs; partials for ≤ 128-row prompt or decode GEMMs | not determined from the code (depends on which BF16 matrices run as wide prompt GEMMs) | small | small | never | yes, above the floor |
| 4 | MoE expert-kernel scratch | `moe.rs` `DeviceCache::scratch` (`ensure_scratch`) | one prompt group's routed rows · ~61 KB (recipe layout) | **0.78 GiB** (R4-1 A1 log: `resource=kernel-scratch device=0 requested_bytes=840698112`, i.e. 13,804 rows) | ≤ 0.18 GiB | ~69 MiB (C6: ~360 rows · 192,512 B) | never | yes |
| 5 | Cold-group scratch | `recipe_prefill.cu` `ColdStream::scratch` (`ds_cold_scratch_prepare`) | cold rows of one prompt group | ≤ the kernel scratch (data-dependent) | small | 0 | never | yes |
| 6 | Expert-parallel peer link | `moe.cu` `PeerEvents` (`staging`, `routes`, `x_early`, metadata) | peer rows · 5120 f32 on full-slot prompts (the boot warm-up's two 12288-row chunks, tails, the 25k prompts) | up to ~0.75 GiB (36,864 peer rows · 20 KiB) | small | ~4 MB | never | yes |
| — | Transient pools | `Runtime::pools` | per chunk | ≤ 12 GiB | — | — | **reclaimed by `capacity()` on demand** | no (already reclaimable; `WW_POOL_TRIM` exists) |
| — | Attention scratch / FlashInfer pages | `attention.rs` `rt.attention_scratch` | window pages (history + B) · 584 B plus compressed pages, which scale with the **context**; query slices are capped at 256 rows | ~7 MB chunk-dependent + ~60 MB at 404k (the same at chunk 512) | same | same | never | no: not chunk-scaled |
| — | Peer index / context-parallel index | `attention_peer_index`, `attention_cp_index` | context | context-scaled | same | same | pressure path | no |
| — | Decode arena v2 chunks | `decode_arena_v2` | decode, capped at 128 MiB | 128 MiB | same | same | pressure path | no (decode-only, untouched) |
| — | Prompt descriptors | `moe.cu` `PromptDesc` | B · K | — | — | — | — | no: `WW_GPU_PROMPT_DESC` is off in production |
| — | Rank shards | expert slots | — | — | — | — | `WW_RANK_DROP=1` | no (done) |
| — | Indexer workspace (E5) | `rt.buffer` / arena per `device_select` call | decode rows × context width | 46 MiB live peak | same | same | at return | no: transient, not prompt-resident |

**E5 ("indexer workspace diet", `experiment/indexer-workspace-diet`).** E5 chunks the *decode* indexer's per-call
workspace (24 B × rows × W, 46.2 MiB at 404k). It was parked because, under arena v2, only the live call's
workspace counts. It is a decode transient, not a prompt-resident buffer, so it plays no part in this delta. The
item text calls it `WW_INDEXER_WORKSPACE`; the branch's flag is `WW_INDEX_CHUNK`.

## Reconciliation with R4-1

- **Order of magnitude.** Classes 1–4 alone hold **4.8 GiB per GPU** at chunk 12288 with head-parallel prompts only,
  and up to **7.0 GiB** after mixed steps. At chunk 512 they hold 0.2–0.5 GiB. The prime ends in mixed steps: client 1
  finished prefill at 199 s and the other five kept prefilling 12288-row chunks until 205.7 s with client 1 decoding,
  so the mixed-step TP gather sizes are likely reached. The R4-1 report's suspect, TP staging (its "~1.6 GB `wq_b`
  output stage" is exactly this mixed-step `home_parts`), is real, but it is one of four holders of similar size. The
  largest single holder, the rank I/O, was not on the suspect list.
- **Why the floors moved by only 0.5–1.5 GiB.** A free-VRAM floor does not measure these buffers. The expert cache
  grows until free memory reaches the 1 GiB headroom in every arm, so the floor reflects transient peaks below the
  headroom, not cache size. In P the floors sit at ~1,000 MiB (the headroom); in the controls, pool transients dip
  below it. The memory shows up instead as cache size, hence fills: P's prime-phase fills fall ×0.70 already in the
  first 128 decode tokens.
- **Which buffers explain the fills.** All four main classes are resident through every decode phase, and none of
  them is released by any existing path, so the code cannot attribute the ×0.71 between them. The release log line
  (`prompt buffers released: tp_staging=… dense=… rank_io=… kernel_scratch=… cold_scratch=… peer_link=…`) and the
  `/metrics` block give the exact per-class bytes on the first GPU boot. That boot settles the attribution; this
  document does not claim it.
- **What remains unexplained.** P also changes the output class (`ce714d6d`) and the drafter acceptance, so part of
  P's C6 gain is not memory. The fills are the clean signal. The flag cannot reach P's state exactly either:
  decode-sized remnants (below the floor) and the boot warm-up's pool buffers stay. The expected outcome is "toward
  ×0.71", not equal to it.

## Mechanism

`Model::step_batch` (`src/model.rs`), next to `WW_RANK_DROP` and `WW_POOL_TRIM`:

1. Every prompt chunk sets `prompt_buffers_dirty` (`prefill_step`).
2. At the start of a scheduler step, when `prompt_release::due(idle_steps, streak, dirty, any admitted,
   unsuspended, unfinished session is prefilling)` holds, `Model::release_prompt_buffers` calls
   `Runtime::release_prompt_buffers(floor)` (`src/runtime.rs`). `WW_PROMPT_BUFFER_RELEASE_IDLE_STEPS` (default 1,
   added in review) requires that many consecutive steps without a prompt in flight, so back-to-back agent turns can
   skip the free/regrow cycle (A/B arm).
4. After a releasing pass, the next `prompt_release::COLLECT_STEPS` (64) steps call
   `Runtime::collect_released_frees` (non-blocking `ds_free_collect` per device) until no deferred free is left
   (added in review, see "Review 2026-12-06").
3. The end of the boot warm-up does the same, because the warm-up prompt is two production chunks.

`Runtime::release_prompt_buffers` frees, above `WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB` (default 128):

| Class | Code | Free |
|---|---|---|
| TP staging | `ParallelDense::release_above` → `Link::release_above` → `Staging::release_with` (`src/parallel_dense.rs`) | `ds_free`; bumps `STAGING_EPOCH` |
| Dense | `ds_dense_release_prompt` (`native/dense.cu`) | `ds_free` (deferred); bumps the dense scratch epoch; drops the LT executor's input-reuse marker |
| Rank I/O | `tp2::Workspace::release_io_above` (`src/moe/tp2.rs`) | `ds_moe_free` (= `ds_free`) |
| Kernel scratch | `DeviceCache::release_kernel_scratch_with` (`src/moe.rs`) | `ds_moe_graph_release` + `ds_free` |
| Cold scratch | `ds_cold_scratch_release` (`native/recipe_prefill.cu`) | drains the cold stream, then `ds_free` |
| Peer link | `ds_moe_peer_release` (`native/moe.cu`) | drains both GPUs, then `cudaFree` each released buffer; clears the early-input marker |

Then `meminfo_invalidate` runs, so the next capacity check asks the driver.

Nothing else changes:

- The next prompt chunk, or the first decode layer for decode-sized needs, regrows each buffer through its
  existing growth path, the same path the first prompt after boot takes (`reserve` / `reserve_transient`, OOM
  recovery, preflight).
- The expert cache grows into the freed memory at its next miss.
- Arithmetic, kernels, shapes and buffer contents are untouched, so outputs are identical by construction. A
  regrown buffer is written before it is read, as on first use.

The flag is refused (logged) unless `WW_FREE_ALL_DEVICES=1`, or when `WW_DECODE_GRAPH` or `WW_MOE_CUDA_GRAPH` is
set. Captured graphs would hold the kernel-scratch or peer-link addresses, which have no epoch of their own. All three
conditions hold in production.

## Lifetime argument

The invariant: at the release point no prompt chunk is in flight. The engine thread is between scheduler steps, so
no TP projection, MoE peer link (`PeerWork`), prompt group, cold group or rank dispatch is open or will be
enqueued before the release returns. Prompt threads (`WW_PROMPT_THREADS`) join inside their layer call. Every
earlier use is already enqueued on some stream. Each free then takes **the same fence its growth path uses, or a
stricter one**:

- **TP staging, kernel scratch, rank I/O.** Growth frees the old buffer with `ds_free`. Release uses the same call.
  Under `WW_FREE_ALL_DEVICES=1`, `ds_free` joins every registered compute and copy stream of both GPUs
  (`join_readers`, including the stage, transfer and prompt-staging streams) behind one event, and the `cudaFree`
  waits for that event. Readers on the peer's copy engine (rank I/O peer DMA, TP wires) are covered.
- **Dense scratch.** Growth uses a plain `cudaFree`, which waits only for the owner's legacy stream. Release uses the
  deferred all-stream `ds_free` (stricter). The epoch bump retires any captured decode-graph address.
- **Cold scratch.** Growth runs `cudaStreamSynchronize(cold stream)` and then `cudaFree`. Release runs the same
  drain, then `ds_free` (stricter).
- **Peer link.** Growth runs `cudaDeviceSynchronize` on both GPUs and then `cudaFree`. Release does exactly that,
  only when something is above the floor. The early-input marker (`x_early_src`) is cleared with its buffer, so a
  later stage cannot take the "already copied" shortcut into freed memory (mock test).
- **Double frees.** Ownership leaves the struct (null pointer, zero capacity) before each free, so an error can
  never free twice, and the regrowth path sees a fresh buffer.
- **Address caches.** `STAGING_EPOCH` and the dense scratch epoch move on every release, as on every growth.
  `ds_moe_graph_release` forgets graphs keyed by the old kernel scratch. The LT executor's `last_valid` and
  `last_scratch` are cleared.
- **Arena v2.** Its allow-list is not affected. The released buffers are plain allocations that never come from the
  arena or the pool, and the release runs outside the decode arena scope (before the step's decode). Decode's
  regrowth of the kernel scratch (~69 MiB) or the peer staging is a plain `cudaMalloc`, as on any batch widening
  today. The arena counts only pooled and arena requests, so `arena_v2_foreign_thread` and the disabled-step
  counters do not move.
- **Errors.** A failed pass is logged (`prompt buffer release failed`) and counted (`failures`). Buffers whose free
  was not submitted stay owned. A CUDA error from a drain is sticky, and the next operation reports it through the
  existing fault paths.

### Cost per prompt

- **After a long prompt:** one deferred free per released buffer (about 30 `ds_free` calls). If the peer link holds a
  prompt-sized buffer, add one drain of both GPUs. At this point the GPUs are already idle or nearly so: the last
  prefill step sampled its token.
- **The next long prompt:** it reallocates about 5–7 GiB per GPU in about 30 `cudaMalloc` calls (ms). Its `reserve`
  calls evict expert slots to make room, as the first prompt after boot does. The prime never pays this cost: no
  release runs while any of its six prompts is prefilling.
- **Short agent turns** (tails of 1–200 tokens): buffers stay below the floor, so a pass releases nothing and makes
  no CUDA call except the per-device FFI checks. The exception is the kernel scratch, which can cross 128 MiB on a
  wide tail; then it costs one `cudaMalloc` + one deferred free per turn.
- **Typical agent turns (review correction).** A tool-result turn of more than ~2.2k new tokens already puts the
  peer-link staging above 128 MiB (peer rows ≈ 3 × tokens, 20 KiB each), and the TP staging / LT scratch cross the
  floor near 4k. So at C6 a release pass with buffers to free happens about once per turn, not only after long
  prompts. See "Review 2026-12-06" for the estimate.

## Tests (CPU)

`CUDA_VISIBLE_DEVICES= CARGO_TARGET_DIR=/tmp/ds4-r4-1c-target cargo test --release --locked --features
recipe-prefill,flashinfer-prefill`: **238 passed, 66 ignored** (9 new; 237 before the review).

- `runtime::prompt_release::tests` (`src/prompt_release.rs`): flag and floor parsing, the refusal list, the
  scheduler decision (only with a dirty mark and no prefill in flight), and the floor (A1's 840,698,112-byte kernel
  scratch is released, C6 decode's ~69 MiB is not). Also covers the per-class totals and the log line.
- `runtime::parallel_dense::tests::prompt_release_frees_only_buffers_above_the_floor_and_moves_the_epoch`: a
  12288 × 32768 gather is freed on its device, the epoch moves, a second release is a no-op, a decode-sized head
  gather stays, and the freed staging regrows on the next projection.
- `moe::tests::prompt_release_frees_only_prompt_sized_kernel_scratch`: decode scratch kept (and
  `can_reuse_capacity` still holds), prompt scratch freed with bookkeeping cleared, and `can_reuse_capacity` then
  forces a fresh driver query.
- `moe::tp2::tests::prompt_release_frees_rank_io_above_the_floor`: 12288-row I/O (1,761,607,680 B) is freed;
  512-row I/O (73,400,320 B) stays.
- **GPU-only (ignored), extended:** `runtime::tests::wide_mxfp8_checks_groups_scales_and_workspace_reuse` now also
  checks that `ds_dense_release_prompt` frees the LT workspace, that the growth estimate becomes the full workspace
  again, and that the regrown projection is bit-identical. Run with
  `WW_PREFILL_LT=1 WW_TEST_DEVICE=1 cargo test --release --features recipe-prefill,flashinfer-prefill -- --ignored wide_mxfp8`.
- **Mocked native harness:** `tests/run_moe_pressure.sh <libds4.a>`, new mode `prompt-release`, run with
  `WW_FREE_ALL_DEVICES=0` and `=1`. It checks that:
  - the peer link frees nothing and does not drain when every buffer is under the floor;
  - above the floor, both GPUs are drained before the staging's `cudaFree` (asserted inside the `cudaFree` wrap);
  - small routes stay;
  - a second pass is a no-op;
  - the released staging regrows without a drain;
  - a released early-input buffer forces a real copy on the next stage;
  - the cold scratch drains its stream before its deferred free, is collected, and regrows.

  The script also needed `-include native/release_trace.cuh`, which `build.rs` passes and the script did not.
  Before that fix it no longer compiled on `main` (`ds_release_trace_exit` undefined in `cpuexp.cu`). All modes pass.

## REVIEW-CHECKLIST

- [ ] Default off: with `WW_PROMPT_BUFFER_RELEASE` unset, `config()` is `None`. Neither the scheduler hook nor
  the warm-up hook calls into the runtime. The `prompt_buffers_dirty` store is the only new work per chunk.
- [ ] The release point is reached only with no admitted, unsuspended, unfinished session in prefill (the same
  predicate as `WW_RANK_DROP` and `WW_POOL_TRIM`), plus the end of the warm-up.
- [ ] Each class's free is its growth's fence or stricter (table above). The peer link drains both GPUs before
  the first free.
- [ ] Ownership is cleared before every free (Rust `mem::take`/`replace`; native nulls before `cudaFree`/`ds_free`).
- [ ] Epochs: `STAGING_EPOCH` and the dense scratch epoch bump per released buffer; `ds_moe_graph_release` runs
  for the kernel scratch; graphs are refused anyway.
- [ ] The LT executor's input-reuse marker is invalidated (`last_valid`, `last_scratch`).
- [ ] The early-input marker is cleared with `x_early`.
- [ ] Every regrowth path handles a null buffer with capacity 0: `Staging::grow_with`, `Buffer::resize`,
  `ensure_scratch`, `grow_rank_io` (reserves the full size when `old_bytes == 0`), `ds_cold_scratch_prepare`,
  `grow_peer_buffer` (no drain for a null pointer).
- [ ] Arena v2 untouched: no pooled or arena buffer is released, and the release runs outside the decode scope.
- [ ] Refusal list: `WW_FREE_ALL_DEVICES=1` required, `WW_DECODE_GRAPH` and `WW_MOE_CUDA_GRAPH` must be unset or
  `0`.
- [ ] `gen_override.py` EXTRA lists both keys as bare keys; `override.yml` was regenerated, not hand-edited.

## Review 2026-12-06 (adversarial, CPU only)

Corrections and additions to the text above; the code changes are on this branch.

- **Rank I/O is not a production holder.** Production runs `WW_FULL_TAIL_ROWS=524288` (`production.env`, compose
  template), so every prompt below 512k new tokens takes the full-slot path (`set_prompt_full_path`), and
  `tp2::eligible` never runs the rank shards. `tp2::Workspace::io` is therefore never allocated in production; the
  1.64 GiB in the inventory is the `WW_FULL_TAIL_ROWS`=8192 default's figure. The expert-parallel peer link
  (class 6, ~0.75 GiB per link at chunk 12288, one link per GPU) and the kernel scratch are the MoE holders. The
  release log settles the per-class split.
- **Deferred frees were not issued.** Under `WW_FREE_ALL_DEVICES=1`, `ds_free` only queues the pointer behind its
  all-stream event; `cudaFree` runs when a later `ds_free`/`ds_free_batch`/`ds_free_collect` on the same device
  finds the event complete. Within one pass the earlier entries are collected by the later calls, but the last ones
  per device stay queued until something unrelated frees on that device. Decode under arena v2 rarely does, so the
  expert cache could not see those bytes (in practice a short `capacity()` reclaiming idle pool buffers would
  usually collect them, at the cost of freeing those too). Fix: `collect_released_frees` on the following steps.
- **Peer-link drains.** Each GPU's link drains both GPUs, so a pass with both links above the floor runs four
  `cudaDeviceSynchronize`. At a step start the previous step has already read its sampled tokens back, so only
  asynchronous tails (expert uploads on the stage streams, peer collects) are waited for; expected well under 1 ms
  each, worst case the longest in-flight copy. The synchronous `cudaFree` of the peer buffers and the later
  deferred `cudaFree`s are implicitly device-synchronizing as well.
- **Floor vs wide verifications.** With `WW_LOOKUP_K=128`, a C6 verification can be up to ~6 × 129 rows: the TP head
  gather is then 774 × 129280 × 4 B = 400 MB and the resident kernel scratch several hundred MB, both above 128 MiB.
  They are freed at the next pass and regrown by the next wide verification (one cycle per turn, not per step).
  A 512 MiB floor arm keeps them.
- **`cudaFree` is not legacy-stream-only.** Plain `cudaFree` synchronizes the device in practice; the dense growth
  path is therefore not weaker than claimed. The release path is still at least as strict.

### Thrash / stall estimate at C6 (six agents, computed, not measured)

Per turn with > ~4k new tokens, both GPUs: one pass frees ~1–3 GiB per GPU (peer link, TP staging, LT scratch,
kernel scratch); ~20 `ds_free` (~15 CUDA API calls each, < 1 ms host), 4 device drains (~0.1–2 ms with idle GPUs),
synchronous peer-link `cudaFree`s (~1–2 ms), deferred `cudaFree`s on the next steps (~2–4 ms, device-synchronizing).
The next turn's first chunk regrows them (~10–20 `cudaMalloc`, ~2–6 ms) and evicts the expert slots that grew into
the space (cheap host work; the cost is the misses those slots no longer absorb). Total ≈ 5–15 ms of engine-thread
time per turn, charged to one step of all six streams. At one turn every ~2–5 s across six agents that is ~0.1–0.7 %
of wall time; at a C6 step of ~25–40 ms a single step stretches by up to ~40 %. Classified Minor; the idle-steps
and floor arms below bound it.

## A/B plan (GPU, not run)

Build an image from this branch (default off, so production behaviour is identical). The harness follows R4-1:
`arm.sh`/`session.sh` from `benchmarks/results/agents/r4-1-tp-dense-20261206/`, kind `abx`, with the cold six-client
404k prime, C6 404k `--rounds 2`, C1 404k `--rounds 2` and 25k C6 `WAVES=2`. Every boot uses `production.env` +
`WW_MOE_STATS=0 WW_STEP_TIMING=1`, 600 W, a fresh prefix tier, core dumps and the hang watchdog.

```bash
O=<results dir>; W=/tmp/ds4-r4-1c; IMG=ds4-flash-rs:tp2-r68d-pbr-20261206
C="WT=$W,WW_IMAGE=$IMG,WW_STEP_TIMING=1"; K="CHECK=--off,CHECK=--arena2"
env -u SHELLOPTS bash $O/session.sh \
  "C1:abx,$C,$K" \
  "X1:abx,$C,WW_PROMPT_BUFFER_RELEASE=1,$K" \
  "C2:abx,$C,$K"
# second sample only if X1 is ambiguous (2-sample cap): "X2:abx,...WW_PROMPT_BUFFER_RELEASE=1" then "C3"
```

Review arms (only after X passes the gates, same C / X / C bracketing): `WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB=512`
(keeps wide-verification and short-turn buffers) and `WW_PROMPT_BUFFER_RELEASE_IDLE_STEPS=32` (~1 s at C6; skips
back-to-back turns). Read `prompt_buffer_release.releasing_passes` per phase to see how often each arm cycles.

Order C / X / C, with at most 2 samples per arm (the per-wave band is ±8 %).

**Gates for X:**

| Gate | Pass |
|---|---|
| Outputs | `rows[*].sha256` identical to the controls in every phase (prime, C6, C1, 25k) |
| Prime wall | within +3 % of the control mean |
| Coding fills (`decode_arena.decode_expert_fills`, phase delta) | fall toward ×0.71 of the control mean (pass ≤ ×0.95; the ×0.71 of P is the reference) |
| Free VRAM after the prime | +0.5–1.5 GiB expected; read the `<arm>.vram` sample right after the prime. The phase floors may stay near the 1 GiB headroom (see Reconciliation) |
| C6 404k tok/s, `forward_ms` | up or flat (P: `forward_ms` −1.3 ms) |
| 25k C6 | flat (within 3 %) |
| Faults | no Xid (`journalctl -k`), no core, no fatal line, no `recovery=exhausted`, hang watchdog silent, arena v2 counters clean |
| Release health | `prompt_buffer_release.failures == 0`. `released_bytes` per class is recorded for the attribution table, along with the server-log lines `prompt buffers released: …` (expect ~9.5–14 GiB in the first pass after the prime, both GPUs together) |

Add a 400k essay arm (`essay`) only if X passes; it alternates long cold prompts with decode, the case where the
regrowth cost per prompt is largest.

## Doubts

- **Sizes are computed, not measured.** The mixed-step TP gather (up to 3.8 GiB per GPU) depends on how many
  12288-row chunks ran with decoders active, and the dense BF16 input buffer (3b) depends on which BF16 matrices run
  as wide prompt GEMMs, which the code alone does not show. The release log settles both.
- **The pool trim may matter too.** If the warm-up left the 12 GiB pool cap's worth of idle buffers, they are
  reclaimable but cost a reclaim per miss. Only `WW_POOL_TRIM=1` frees them eagerly. It is not part of this flag;
  it would be a separate arm.
- **Regrowth on alternating long prompts.** Each long prompt after decode reallocates ~5–7 GiB per GPU and evicts
  decode slots for it in its first chunk. That eviction would happen anyway: today the space is simply never given
  back. The cost is one-off `cudaMalloc` latency per prompt. The essay arm measures it.
- **Floor choice.** 128 MiB keeps decode-sized buffers (the ~69 MiB C6 kernel scratch, the head gather), but a
  long-tail agent turn can still push the kernel scratch across the floor and pay one malloc/free per turn. If the
  log shows frequent small passes, raise the floor (`WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB=256`).
- **No metrics for expert-cache size.** Fills are the proxy. A resident-bytes gauge would make the A/B more direct;
  it was left out to keep the change minimal.

## GPU results (r70, 2026-12-06)

- The LT-workspace extension of `wide_mxfp8_checks_groups_scales_and_workspace_reuse` passes on GPU 1.
- **Bracket, X2 against the controls:**
  - coding fills ×0.59 (gate ≤ ×0.95, reference ×0.71);
  - C6 `forward_ms` 61.1 → 58.3;
  - C1 step −0.25 / −0.43 ms;
  - 25k flat, prime +0.3 %, outputs identical, `failures` 0.
- **Releases:**
  - 8.75 GiB after the boot warm-up and ~7.7 GiB after each 404k turn, both GPUs together: TP staging 3.0, dense 1.6, kernel scratch 1.6, peer link 1.3, cold scratch 0.4 GiB. Rank I/O is 0, as the review predicted.
  - Releasing passes: prime 3, C6 coding 1, C1 0, 25k 2. No per-turn thrash.
- **Free VRAM right after the prime did not rise.** With `WW_LAZY_CAPACITY=1` the expert cache absorbs the freed memory during the prime, so the effect shows as fills, not free VRAM.
- Allocation-retry lines were 8 against 4 / 2. There was no OOM or recovery.
- **nsys:** host time on the C6 critical path 9.7 → 4.6 ms.
- **Promoted on `tp2-r70-20261206`.**
- **Not run:** the 400k essay arm and the floor-512 / idle-32 arms. [r70 report](../../benchmarks/reports/r70-c1-levers-20261206.md)
