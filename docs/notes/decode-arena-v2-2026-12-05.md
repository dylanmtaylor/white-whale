<!-- status: promoted
conclusion: Per-step bump arena (`WW_DECODE_ARENA=2`, E3); live.
link: ../../benchmarks/reports/f2-resident-nowait-20261205.md
-->
# Decode arena v2: per-step bump arena with same-stream reuse (`WW_DECODE_ARENA=2`, 2026-12-05)

Experiment E3 of [the vLLM-gap plan](vllm-gap-experiments-2026-12-05.md). Branch `experiment/decode-arena-v2`, cut
from `candidate/r68` (`30112b9`). **Status (2026-12-05 22:40 PST): GPU-validated and deployed with `WW_DECODE_ARENA_MIB=128`
([E3 report](../../benchmarks/reports/e3-e4-20261205.md)). The text below is the pre-GPU design note.** Off in the binary when unset; on in Compose (`WW_DECODE_ARENA=2`). `WW_DECODE_ARENA=1` (v1) and the unset/`0` path are
unchanged (see "Identity").

## Why v1 lost, and what v2 changes

v1 (`docs/notes/decode-arena-2026-12-05.md`, [A/B report](../../benchmarks/reports/arena-ab-20261205.md)) kept the pool's
all-stream reader fence. A returned buffer was reissued only after a snapshot of every stream on both GPUs had
completed, so the arena had to hold two to three layers of transients. With size classes that accepted at most
1.5× a class, it never settled on a working set: high water equalled the cap on both GPUs, with ~45 grows and ~44
evictions per 404k step at 512 MiB. At 1 GiB, the room it took from the expert cache cost more than it saved. 25k
C6 fell 12–14 % and expert fills per token tripled.

v2 removes both causes:

1. **No fence.** A slice is reusable the moment its `Dev` is dropped. Every use of an eligible buffer is
   enqueued on the owner device's legacy stream before the drop, and every use of the next slice over the same
   bytes is enqueued on that stream after it. Stream order alone therefore orders the old reads before the new
   writes, and the working set is the **live** peak, not two to three layers.
2. **Exact-size bump slices, reset every step.** Requests are bump-allocated from a few large chunks as
   256-byte-aligned slices: the size rounded up to 256 bytes, plus a 256-byte tail pad. Freed ranges coalesce,
   and a freed range at a chunk's bump pointer lowers it. At the start of every decode step, each chunk with no
   live slice is empty. Shape changes between steps (rows, contexts, sessions) cannot fragment the arena or
   strand a class, which was v1's failure.

Buffers that the main-stream rule does not cover take the pooled path, exactly as today.

### Why "reset per step" alone is not enough: the per-step sum

A pure bump arena (no reuse inside a step) would need the **sum** of every decode allocation in a step. The
per-row, per-layer bytes come from the site table below:

- per row: residual inputs 2×20 KiB, `wq_a` 5 KiB, `wq_b` 128 KiB, `wkv` 2 KiB, `o` 128 KiB, `wo_a` 32 KiB,
  `wo_b` 20 KiB, MoE `weighted` 120 KiB, shared expert 38 KiB, router 1.5 KiB, small items ~2.5 KiB;
- total ≈ **517 KiB per row per layer**.

| | 404k coding (6 sessions, ~41 rows, max ~84) | 25k C6 (~63 rows, max ~290) |
|---|---:|---:|
| Per-layer buffers, mean rows × 40 layers | 41 × 517 KiB × 40 ≈ **828 MiB** | 63 × 517 KiB × 40 ≈ **1.24 GiB** |
| Indexer `device_select` workspaces (8 selecting layers × ~5.5 sessions, ≤ 46.4 / 48 MiB each) | **~1.2–2.0 GiB** (sizing trace: 1,245 MiB/step on misses alone) | ~0.1–0.3 GiB (one tile per session) |
| Step level: logits, features, sampling, drafter | ~70–100 MiB (logits ≤ 41.4 MiB, drafter ≤ 20.7 MiB) | ~60–200 MiB (logits up to ~150 MiB) |
| **Sum per step (both GPUs)** | **≈ 2.1–2.9 GiB** | **≈ 1.5–1.8 GiB** (≈ 6 GiB on a 290-row step) |
| Decode allocations per step | ~1,300 (v1 saw 1,253 hits + 45 grows per 404k step) | ~1,300 |

That is 6–11× the 256 MiB cap. A per-step bump arena without reuse inside the step would fall back on most of
the step after the first few layers. The reset point therefore stays, but it is no longer the only reuse
point: v2 also reuses a range inside the step as soon as its slice drops. That needs no additional proof
obligation beyond the one the reset already needs (next section), because the rule is the same: all uses were
enqueued before the drop, on the same stream as the next user.

### The working set v2 has to hold (live peak)

The estimates below come from the sizing maxima at the rows that produce them. They are estimates, not
measurements; `arena_v2_live_high_water` and `arena_v2_high_water` will measure them.

| Phase (per device) | 404k, max ~84 rows | 25k, max ~290 rows |
|---|---|---|
| Carried for the whole pass: `h`, `mix`, captured features | ~3.4 + 5.2 MiB (features on GPU B only) | ~12 + 18 MiB |
| Attention phase: `x`, `qr`, `q` (`wq_b`), `o`, `down`, plus one `device_select` workspace at a time (dropped per session) | GPU A ≈ 1.7 + 11 + 11 + 2.7 + ~23 ≈ **50 MiB**; GPU B with the 46.4 MiB workspace ≈ **75–80 MiB** | ≈ 6 + 38 + 38 + 9.5 + ≤ 48 ≈ **110–140 MiB** (typical 63-row steps ≈ 25–35 MiB) |
| MoE phase: `x`, `weighted`, shared-expert buffers, `y` | ≈ 20 MiB | ≈ 60 MiB |
| Step tail on GPU B: logits plus readout | ≈ 41.4 + 5 ≈ 50 MiB | the 150 MiB logits exceed the 64 MiB slice limit and go pooled; ≈ 30 MiB |
| Drafter on GPU B (start of step) | ≈ 20.7 + small | same |
| **Expected high water** (bump extent, pads and holes included) | **~64 MiB on GPU A, 64–128 MiB on GPU B** | **~128–192 MiB on the worst steps**, ~64 MiB typical |

At the default 256 MiB cap, v2 should not hit the cap on either fixture. The cost to the expert cache is the
high water, held permanently: about 5–10 slots of 13.3 MB per GPU at 404k, and up to ~15 at 25k, against v1's
~40 at 512 MiB. That is why the gate is fills per token ≤ 1.05× the control.

## Mechanism

### Allocation and return (`src/decode_arena_v2.rs`, `Runtime::arena2_buffer`)

- **Per device**: `Pool.arena2`, under the pool's mutex. Chunks are allocated with `buffer_new_plain`, the same
  path as a pooled miss: `reserve_transient` (or try-first with `WW_RESERVE_ON_FAIL=1`), `new_plain_scratch`,
  the large-scratch preflight, and the Reservation/Physical OOM recovery.
- **Request path**:
  1. Best fit among the freed ranges of all chunks.
  2. Otherwise the bump pointer of the first chunk with room.
  3. Otherwise grow by one chunk, if the cap allows.
  4. Otherwise take the pooled path, counted as `arena_v2_fallbacks`.
- **Slices**:
  - 256-byte-aligned (chunks come from `cudaMalloc`, which is at least 256-byte aligned) with a **256-byte tail
    pad**. A `cudaMalloc`'d buffer normally has slack after `len` (allocation granularity, oversized pool hits),
    so a kernel's small tail overrun is harmless today. The pad keeps that true when slices are packed.
  - `Dev.len` is exactly the request, and kernels address only `len`.
- **Return**: `Dev::drop` gives the range back under the pool mutex. No event, no `cudaFree`, no snapshot.
  `Dev::release` on a slice is the same as a drop (it cannot free part of a chunk).
- **Requests above `WW_DECODE_ARENA_MAX_SLICE_MIB`** (default 64) take the pooled path (`arena_v2_oversize`).
  - The 404k `device_select` workspace (46–48 MiB, ~44 per step) stays in.
  - The 25k step logits (~150 MiB, one per step) and the warm-up's widest verifications go pooled. They save
    at most one or two allocator calls per step but would pin the arena at its cap.

### Growth, cap and consolidation

- **New chunk size**: the request rounded up to 2 MiB, raised to at least 64 MiB and at least the bytes already
  owned, then clamped to what the cap leaves. The usual sequence is 64 → 64 → 128 MiB, so a 256 MiB cap is
  reached in at most three chunks.
- **Hard cap** `WW_DECODE_ARENA_MIB`, default 256 MiB per device. A request that fits no chunk and cannot grow
  takes the pooled path and is counted. The step never fails because of the arena. A failed chunk allocation
  also falls back to the pooled path for that request (logged), since the request is smaller than the chunk.
- **Consolidation at the reset.** If the last step had a fallback because no chunk held a contiguous range for
  the request, and nothing is live at the reset, every chunk is handed back and the next growth allocates one
  chunk. Its size is the bytes owned plus that request, capped.
  - Handed-back chunks are freed through `ds_free` (deferred behind its fence). They were used only on their
    device's legacy stream.
  - The largest chunk only grows, so this happens at most a few times per process (`arena_v2_consolidations`,
    logged).
  - This is how "one or a few chunks, grown to the per-step high-water mark" is reached without a fixed size
    guess.
- **Never shrunk**, except by the OOM-recovery last resort. `release_pressure` → `release_arena_idle` runs only
  after every evictable expert slot is gone:
  - it frees v2 chunks with no live slice;
  - a chunk with live slices is retired (it serves nothing new) and freed when its last slice returns;
  - counters: `arena_v2_released_chunks`, `arena_v2_retired_chunks`.
- **Accounting**: chunk bytes are used VRAM from the moment they are allocated. `capacity()` measures free
  memory plus resident slots, so arena bytes are never counted as available. They are never in `Pool::idle`, so
  `reclaim`, `trim`, `trim_scratch_checked` and `reclaim_drained_plain` cannot free them. A decode shortfall
  then evicts an LFU expert slot instead of freeing a transient, which is v1's intent without v1's working-set
  size.

### Scope, reset point and ownership

- **Scope.** `Model::step_batch` (`src/model.rs`) opens the decode scope before drafting and closes it after the
  last decode group, as v1 does. Prompt chunks run earlier in the same step, outside the scope, and `buffer`
  also requires `!target_prefill`.
- **Reset point.** `set_decode_arena_scope(true)` → `Arena::begin_step(thread)` on every device's pool:
  - closes the previous step's sizing counters;
  - resets every chunk without a live slice to empty;
  - counts survivors (`arena_v2_survivors`; the first eight are logged);
  - may consolidate;
  - makes the calling thread the **owner** of that device's arena for the step.

  `set_decode_arena_scope(false)` clears the owner.
- **Ownership.** `Arena::allocate` serves only the owner thread. An allocation from any other thread takes the
  pooled path (`arena_v2_foreign_thread`). In `candidate/r68` the scheduler thread issues every decode
  allocation, so this should stay 0. On the two-home threads branch (`experiment/two-home-threads`) a lane
  runtime's helper thread would fall back pooled, which is safe by construction; the counter shows what it
  costs.
- **Two homes.** If the step's sessions span two homes, v2 sits the whole step out (`arena_v2_disabled_steps`).
  Two-home steps interleave both lanes on both GPUs (TP peer halves, home exchanges, and on the threads branch
  two issuing threads per legacy stream), and the per-site proof below covers only single-home steps.
  `WW_HOMES=2` therefore runs exactly as today whenever its steps actually use both homes.
- **Eligibility is an allow-list** (`decode_arena_v2::ALLOW_LIST`). v2 turns on only when every flag that the
  per-site audit depends on has its audited value. Any other value, including one the engine itself would read
  as off (`WW_PREFETCH=yes`), makes `Runtime::open` log `decode arena v2: WW_DECODE_ARENA=2 refused …
  <FLAG>=<value> is outside the audited decode path` and run without v2 (`/metrics` `enabled: false`). Audited
  values:

  | Flag | Audited value | Why the audit depends on it |
  |---|---|---|
  | `WW_ASYNC_TRANSIENTS` | unset/`0` | transients retire through their own CUDA pool |
  | `WW_DECODE_TP` | unset/`0` | the peer reads owner attention buffers on its own stream |
  | `WW_DECODE_PEER_MOVE` | unset/`0` | the layer-20 copy reads the source on the destination's stream; the source drops on return |
  | `WW_DECODE_PIPELINE` | unset/`0` | pipelined decode not audited |
  | `WW_MOE_CUDA_GRAPH` | unset/`0` | non-blocking graph stream (joined), graph cache keyed by raw `x`/`weighted` pointers |
  | `WW_CPU_EXPERTS` | unset/`0` | host threads and side streams read the MoE input |
  | `WW_DEFER_FINISH` | unset/`0` | finish slices enqueued after the call returns, with raw pointers |
  | `WW_PREFETCH` | unset/`0` | the prefetch keeps a decode buffer (`packed`, in `cache.look`) past its call |
  | `WW_LOOKAHEAD_PROBE` | unset/`0` | lookahead routing not audited |
  | `WW_RESIDENT_NOWAIT` | unset/`0`/`1` (since 2026-12-05) | audited in [nowait-arena-audit](nowait-arena-audit-2026-12-05.md): the no-wait layer joins the peer like the waiting path and adds no arena allocation; the earlier reason ("skips its peer join") was wrong |
  | `WW_SYNC_FREE` | unset/`0` | the sync-free MoE publishes its input to CPU expert threads (inert without `WW_CPU_EXPERTS` anyway) |
  | `WW_EXPERT_PARALLEL_DRAFT` | unset/`0` | the drafter's peer expert path not audited |
  | `WW_EXPERT_STAGED` | unset/`1` | unstaged expert parallelism has the peer read owner buffers directly |
  | `WW_HOMES_THREADS` | unset/`0` | per-home issuing threads would take arena ownership from each other |

  `production.env` satisfies all of them. v2 does **not** require `WW_FREE_ALL_DEVICES=1`: it registers
  nothing with the lifetime tracker and takes no fence. `WW_HOMES=2` is handled per step (above), not refused.
- **Prelaunched router.** `set_decode_arena_v2_step` also drops every device's `Prelaunched` router
  (`moe.rs`). Its match key is a raw `x` pointer, which address reuse makes more likely to collide. It is
  prompt-only today, and a mismatch already drops it the same way.

### Why the reset point (and every drop) is a safe reuse point

The claim is that bytes handed out again are first touched by work that the owner device's legacy stream
orders after every earlier use. That holds because of the following.

1. **The `Dev` invariant**: the engine enqueues no work on a buffer after dropping it. The pooled path relies on
   the same invariant (without `WW_FREE_ALL_DEVICES` the pool reuses immediately, with no fence at all). The
   audit found no decode path that keeps a raw pointer to a transient after its call (`tok_dev` descriptors
   hold pointers used only by kernels enqueued in the same call). The two pointer-keyed caches
   (`Prelaunched.x_ptr`, the prefill executor's `last_input`) are prompt-only.
2. **One issuing thread per device per step**, the owner. Its API calls are serialized by program order, so the
   drop, the pool-mutex handoff and the next allocation are ordered on the host, and so are the uses each one
   enqueued. A drop on another thread (a `Dev` moved there) is ordered after the uses by the move itself.
3. **Every use of an eligible buffer is on the owner's legacy stream, or is joined back into it before the
   issuing call returns, or is host-synchronous.** The site table proves this per site. "Joined back" means an
   event recorded after the off-stream use and waited on by the owner's legacy stream (`cudaStreamWaitEvent`).
   Every later legacy-stream operation, including the next user's first write, then runs after that use.
4. **No CUDA graph capture** is active in this build (`ds_capture_streams[]` is never set), so `ds_stream()` is
   the legacy stream on every decode launch. The CUB `DeviceTopK` call in the wide-sort selection path
   (`native/attention_index.cuh`) now passes `ds_stream()` in its execution environment
   (`cuda::std::execution::env{cuda::stream_ref{ds_stream()}, …}`). It used to default to stream 0, which is
   the same stream outside capture, so behaviour is unchanged; the change removes a latent hazard for graph
   capture.

So, at the reset: the previous step's decode groups enqueued every use of every slice that was dropped, and
anything still live is a survivor whose range stays occupied. Prompt chunks that run between the two decode
scopes use only pooled buffers, and they cannot reference a dropped slice.

**The drafter between target steps.** In r68 learned drafting runs *inside* the scope, at the start of
`step_batch`, on the owner thread and on layer 39's device. The work drafting does at prompt time
(`draft.observe` in `prefill_step`) runs outside the scope and is pooled. The drafter's long-lived state goes
through the pooled path (see "Exclusions"):

- the KV rings;
- the restored rings;
- `proposal_freqs`.

Nothing of the drafter therefore straddles a reset. A future asynchronous drafter (another thread) would fall
back pooled as foreign allocations. One on the same thread but on a side stream would need this audit redone.

**Warm-up.** `Model::warm_up` decodes through `step_batch`, so the arena grows during warm-up to the warm-up's
per-step peak, which is typically 16-wide lookups on six sessions (~100 rows). The widest single-session
verifications (lookup 64/128) produce buffers well under the slice limit, except possibly the logits. The
post-warm-up `trim_pools` does not touch the arena. This is the intended behaviour: the chunks are already
there when the first request arrives. Their size is bounded by the cap, and warm-up shapes are close to 25k
shapes.

## Site table

Line numbers are `candidate/r68` (`30112b9`) unless marked "branch". Two independent read-only audits of the
production decode path (production flags, single home) produced the "Readers / proof" column. Notation:

- R = rows in the step, r = one session's rows, S = sessions, W = indexer width.
- "Legacy" means the owner GPU's legacy stream, and "host-sync" means the host waits for the copy before
  returning.

| Site | Shape | Readers / proof of main-stream-only use within the step | Lifetime | v2 |
|---|---|---|---|---|
| `residual.rs:366` `prepare` input (attn, ffn) | R·5120 | Legacy. TP-dense: the peer transfer stream copies it as projection input, then the chain `owner.done` → peer copy → `input_ready` → peer projection → `peer.done` → owner transfer → `output_ready`; the owner legacy stream waits on `output_ready` before returning (`parallel_dense.cu:419–450`). MoE: the peer reads it with `cudaMemcpyPeerAsync` on the **peer's legacy stream** in `ds_moe_peer_stage` (`moe.cu:2040`); `ds_moe_peer_end` records `done` there and the primary's legacy stream waits on it (`moe.cu:1957–1961`), at `moe.rs:4115` / `work.finish()` `:6385` (the `PeerWork` drop covers error paths) | layer | **arena** |
| `residual.rs:431–432` `expand_prepare` input, `h_inv`; `:192–193` hc projection parts; `embed` `:223–225`, `initial_mix` `:344`, `readout` `:536` | R·5120, R, ~R·24, n·2·5120 | Legacy (`residual.cu`); the token-embedding table is pinned host memory | layer / pass (`h`, `mix`) | **arena** |
| `runtime.rs` `linear_dev` outputs (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, router gate, shared w1/w3/w2) | as v1 | Legacy (`ds_project`, `cublasSetStream(ds_stream())`). Split matrices (`wq_b`, `wo_b`, head): the peer half is joined back as for `prepare` | call / layer | **arena** |
| `runtime.rs` `to_device`, `slice`, `copy_into`, sampling `tmp`/`ids`, `markov` | as used | Pinned-ring H2D (`cudaMemcpyAsync` on `ds_stream()`) or a blocking copy; D2D `cudaMemcpy`; kernels on legacy; read-backs host-sync | call | **arena** |
| `runtime.rs` `move_activation` (layer-20 handoff, decode) | R·5120 | Default branch: a host-sync D2H of the source, then `to_device` on the destination. The source is read synchronously before the call returns. `WW_DECODE_PEER_MOVE=1` (async peer copy) is refused | layer 20 | **arena** |
| `attention.rs:2418` `o`, `:2446` freqs, `:2463` packed, `:2550` `tok_dev`, `:2584` window table, `:2328` `qr`, `:2402` `q`, `:2408` `kv`, `:2613` `down`, `:2615` output | R·32768 … | Legacy. `tok_dev` holds raw pointers to q/out/ring/picks, used only by the grouped kernel enqueued in the same call; q/kv/qr drop after the last launch | call | **arena** |
| `attention.rs:3206/3213/3280` `apply_span` slices, `current` | r·… | Legacy | `forward_group` | **arena** |
| `attention.rs:1852/1861` index queries/weights, `:2108` `device_select` workspace | r·4096, r·32, `ds4_attn_scan_bytes(W, r)` | Legacy (`ds4_attn_index_select`; CUB top-k without a stream = stream 0, see above). The peer index scan (`peer_index::Scan`) needs `peer_id != 0`, which only prompts set (`attention.rs:1881–1886`), so it never runs in decode | call (per session) | **arena** |
| `attention.rs:1510/1520` compressor `wkv`/`wgate` (`project`/`linear_dev_reuse`) on ratio-2 decode with device pairs | r·512 | Legacy, but kept as `SharedDev` pending rows and in `Verification::pending_dev` **across steps** | steps | **pooled** (`step_outliving`, branch `attention.rs:1514/1528`) |
| `attention.rs:1643–1644` rollback copies of host pending rows | 512 | Legacy; kept in the verification mark and as pending rows | steps | **pooled** (`step_outliving`, branch `:1655–1656`) |
| `attention.rs:1614` `uploaded`, `:1620` pooled pairs, `:1683/1692` indexer keys/freqs, `:1510` on other ratios, `:1515/1547` host round trips | small | Legacy or host-sync | call | **arena** |
| `moe.rs:5820` `weighted` | R·6·5120 | Primary legacy: resident kernels, `scatter_peer`, `ds_moe_finish`. The peer writes its own link staging, never `weighted`. In decode it is never moved into `retired_weighted` (prompt reduce only) | call | **arena** |
| `moe.rs:5902` router logits, `:4904–4911` shared `gate`/`up`/`shared_out` | R·384, R·2304, R·5120 | Legacy; the router D2H plus a host event wait in the general path | call / returned as `y` | **arena** |
| `moe.rs:4106/6080` peer-collect `compact` | rows·5120 | In decode, written by `cudaMemcpyPeerAsync` on the **owner's** legacy stream (`peer_collect_copy`, `moe.cu:1571–1572`; the off-stream `xfer` path is prompt-only). Stream-safe, but stored in `retired_collect` and dropped at the next MoE call, so the last layer's buffer lives into the next step | layers / steps | **pooled** (`pooled_buffer`, as v1) |
| `moe.rs:5611/5613/5751` two-home exchange `w`, `x`, `recv` | rows·K·5120 | Both homes | layer | **pooled** (as v1; v2 is off in two-home steps anyway) |
| `runtime.rs` `buffer_on(peer)` / `on_device(peer)`; `attention.rs` peer pages, decode-split mode | — | Other device or link | — | **pooled** (bypass, as v1) |
| `runtime.rs` `vector_ptr` | — | Process lifetime | — | **pooled** (bypass, as v1) |
| `batch.rs:781` features, `:942` selected, `:962–964` logits, `:987/995` per-item slices | R·15360, …, R·129280 | Legacy on GPU B; consumed in the same step (`scores`, `draft.observe` → `ds_draft_store` on legacy); `Target` drops at the end of `decode_group` | step | **arena** (the logits go pooled when larger than the slice limit) |
| `draft_attention.rs:239` DSpark rings | 128·256 per stage | Legacy, but they live with the session | session | **pooled** (`step_outliving_buffer`, branch `:240`) |
| `draft_attention.rs:194` restored rings | same | Restored from the prefix cache | session | **pooled** (`step_outliving`, branch `:194`) |
| `draft_attention.rs:297` `proposal_freqs` | width·64 | Legacy; cached **across steps** until the position range changes | steps | **pooled** (`step_outliving`, branch `:299`) |
| `draft.rs:134/137/399–400`, `draft_attention.rs:302–332`, `confidence.rs:118`, drafter `linear_dev` and MoE (`EXPERT_PARALLEL_DRAFT=0`: single device) | drafter shapes | Legacy on GPU B; read-backs host-sync | call | **arena** |
| `engram.rs:115/116/127` `packed`, `embeddings`, `kv` | rows·… | Rayon threads gather from host memory into a host `Vec` only. Upload is a pageable `cudaMemcpy` on legacy; kernels on legacy. The prefetch thread is prompt-only | call | **arena** |
| Persistent storage (windows, compressed sources, `GpuBuffer`s, `attention_scratch`, MoE `ensure_scratch`, descriptors, link staging, slots) | — | Not pool buffers | — | unaffected |

Expert slots (`ds_slot_free` on a non-blocking side stream joined from both GPUs' legacy streams) and slot
uploads/promotes write slot memory, never transients.

**Exclusion mechanism.** `Runtime::step_outliving_buffer(len)` and `Runtime::step_outliving(|rt| …)` set a
v2-only bypass. v1 and the default path treat them as `buffer` (v1 behaviour is unchanged). The v1 bypass
(`pooled_buffer`, `buffer_on`/`on_device` to another device, `vector_ptr`) applies to v2 as well.

**Survivor safety net.** If a site that outlives the step was missed, its slice is still never reissued while
it is live. Its range stays occupied, it is counted (`arena_v2_survivors`) and logged, and its chunk cannot be
consolidated. A missed **off-stream reader**, by contrast, would be a real race. The bit-identity gate and the
`WW_DECODE_ARENA_POISON=1` run below are what would catch it.

## Poison mode (`WW_DECODE_ARENA_POISON=1`, the GPU-run lifetime check)

Only with `WW_DECODE_ARENA=2`. At boot each device gets a 4 MiB pinned host buffer (8,192 slots of 512 bytes).

- **Hand-out:** the slice's tail past the request (rounding slack plus the 256-byte pad) is filled with the
  canary byte `0xA5` on the main stream.
- **Drop** (`poison_return`): on the main stream, ordered after every earlier use and before any reuse, the tail
  is copied into a pinned slot (`ds_arena_snapshot_async`) and the request bytes are filled with `0xFF` (NaN for
  f32 and BF16). A late or unjoined reader of the old contents then reads NaN, and the row hashes change.
- **Next step start** (`set_decode_arena_v2_step`): the device's main stream is synchronized
  (`ds_arena_sync`) and every copied tail must still be all canary. On a mismatch the server logs
  `decode arena v2 POISON CHECK FAILED: device=… chunk=… offset=… class=… request_bytes=… tail_bytes=…: byte k
  past the request is 0x.., not the canary 0xa5 (a kernel wrote past its buffer)` and aborts the process.
- Returns past 8,192 per step and device are counted unchecked (`arena_v2_poison_unchecked`); checked ones
  are counted in `arena_v2_poison_checked`.

The mode costs one canary memset per allocation, one D2H copy and one NaN memset per return, and one stream
synchronization per step.
It is a diagnostic: never measure speed with it.

## Counters (`/metrics` → `decode_arena_v2`, present whenever `WW_DECODE_ARENA` is set)

- `enabled`;
- `arena_v2_bytes` (backing bytes) and `arena_v2_high_water` (largest per-step bump extent, summed over
  devices' maxima);
- `arena_v2_hits`, `arena_v2_grows`, `arena_v2_fallbacks` (over cap, or a chunk allocation failed),
  `arena_v2_oversize`, `arena_v2_foreign_thread`, `arena_v2_disabled_steps`, `arena_v2_survivors`,
  `arena_v2_consolidations`, `arena_v2_released_chunks`, `arena_v2_retired_chunks`,
  `arena_v2_poison_checked`, `arena_v2_poison_unchecked`;
- `classes[]` for `indexer`, `attention`, `moe`, `drafter` and `other`. Each has cumulative `allocs`, `bytes`
  and `fallbacks`, plus `last_step_allocs` and `last_step_bytes`, and `max_step_live_bytes` (the largest live
  bytes of that class within one step). Per-step averages are cumulative ÷ `devices[].steps`.

  Classes are set by `Runtime::with_arena_class` around `attend` and `moe::forward_dev` (`batch.rs`), around
  `select` (indexer, `attention.rs`), and around learned drafting and `draft.observe` (`model.rs`). Everything
  else is `other` (residual, sampling, logits, features);
- `devices[]`: `arena_v2_bytes`, `arena_v2_high_water`, `arena_v2_live_high_water`,
  `arena_v2_last_step_high_water`, `arena_v2_limit` and `steps`.

The server log prints `decode arena v2: device=… step_high_water_bytes=… step_live_peak_bytes=…` each time the
high water crosses a 32 MiB step. The v1 block (`decode_arena`) is also present. It carries
`decode_expert_fills`, which counts in both arms.

## Expected saving

These are estimates from the profiles, not measurements.

- **Allocator calls per 404k step.** Today, with `WW_LAZY_CAPACITY=1` (production): ~456 fresh `cudaMalloc`
  and a similar number of `ds_free`s, each free fenced with `join_readers`.
  - With v2 after warm-up: **~0 from the arena**, plus chunk growth only when the high water rises.
  - The excluded pooled sites remain, mostly pool hits: peer-collect `compact` (≤ 1 per layer), drafter
    `proposal_freqs` (one per drafted session per step), and compressor pending rows (layers 2/8/14, two per
    session, plus rollback copies).
  - The pool's idle set during decode is then a few small buffers, so `capacity()` reclaims almost nothing and
    re-allocations follow. Expect **≲ 40 allocator calls per step**.
  - The 25k C6 step has ~109 misses per step today; expect **≲ 20**.
- **Milliseconds**, from the [404k profile](../../benchmarks/reports/profile-coding-404k-20261205.md) (light
  trace, before lazy capacity):
  - Costs: 852 `cudaFree` (14.2 ms, 15.0 ms inside both-GPUs-idle windows), 490 `cudaMalloc` in attention
    (11.0 ms), ~12.7 ms of event bookkeeping (mostly the per-free fence) and 3.6 ms of `cudaMemGetInfo`.
  - The profile's lever-1 estimate for removing the churn on the critical path was 15–22 ms traced. Lazy
    capacity already took ~6 ms of that (forward 80.5 → 74.2 ms).
  - Estimate: **~7–13 ms per 404k step untraced** (roughly 7–13 % of the ~95 ms step), with ~20 ms as a traced
    upper bound. **~2–5 ms per 25k step.**
- **New host cost**: about 1,300 arena operations per step (BTreeMap range work and a `thread::current()` per
  allocation) at well under 1 µs each, so < 1 ms per step.
- **Risks** that could cancel the gain:
  1. Expert-cache room equal to the high water (5–15 slots per GPU expected).
  2. Removing host time can expose GPU dependency waits (4.5 ms per step today).
  3. A missed off-stream reader. This is a correctness risk, not a speed one; the gates below catch it.

## Identity

- **Unset.** (Setting the variable to `0` or `1` adds the `decode_arena` and `decode_arena_v2` blocks to
  `/metrics`; everything else below holds for `0` too.)
  - `arena2_enabled` is false: `set_decode_arena_scope` never touches the v2 arena, `buffer` never takes its
    branch, and every `Dev` has `slice: None`.
  - `Dev::drop` and `Dev::release` take the old code after one `None` check.
  - `step_outliving*` and `with_arena_class` only toggle fields.
  - `set_decode_arena_two_homes` stores one bool per step.
  - `release_arena_idle` returns v1's value when v2 is off.
  - `alloc_trace` tags are unchanged.
  - `/metrics` is unchanged when the variable is unset.
- **`1` (v1).** `decode_arena::config` still returns v1's config, and v2's `config` returns `None` for `1`. The
  v2 bypass is ignored by v1 (`v1.step_outliving_buffer(…)` is still a v1 arena buffer; tested).
- **Kernels.** No kernel, kernel argument or launch order changes. Buffer contents at hand-out are as undefined
  as with a pool hit. Outputs should be bit-identical with `=2`; the GPU gate below must confirm that.
- **Alignment.** v2 slices are 256-byte aligned. Pooled `cudaMalloc` buffers are at least 256-byte aligned too.
  No decode kernel is known to need more, but that is part of what the hash gate checks.

## GPU validation plan

For the agent that owns GPUs 1 and 2. Nothing was run on a GPU for this change.

**Setup.**

- Build an image from `experiment/decode-arena-v2` with the production Dockerfile.
- Harness: `production.env` (r68: `WW_LAZY_CAPACITY=1`, `WW_FREE_ALL_DEVICES=1`), `NO_RESTORE=1`, 600 W per
  GPU, `WW_STEP_TIMING=1`, GPU core dumps on (no `skip_abort`).
- `gen_override.py` passes `WW_DECODE_ARENA`, `WW_DECODE_ARENA_MIB` and `WW_DECODE_ARENA_MAX_SLICE_MIB`
  through.
- Snapshot `/metrics` after the prime, after the coding waves and at the end. Take per-phase deltas of
  `decode_arena_v2` and `decode_arena.decode_expert_fills`.

**0a. Model-free two-GPU canary (before any boot).**

```bash
cd /tmp/ds4-arena-v2
WW_TEST_DEVICE=0 WW_TEST_PEER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
  nice -n 19 env CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
  cuda_decode_arena_v2_peer_read_needs_a_join_before_drop -- --ignored
```

`cuda_decode_arena_v2_peer_read_needs_a_join_before_drop` (`src/runtime.rs`, `#[ignore]`):

1. Slice A of a real v2 arena chunk is filled with `0x3f` bytes on the owner's main stream.
2. A tracked non-blocking stream on the peer is held behind a host-function gate, then a
   `cudaMemcpyPeerAsync(dst ← A)` is queued on it.
3. A is dropped and B is taken; the test asserts B has the same address, and B is NaN-filled on the owner's main
   stream before the gate opens.
4. Two runs:
   - **(a) Negative control (no join):** `dst` must be all NaN. This proves the harness sees a premature
     reuse.
   - **(b) Joined:** an event recorded after the peer copy is waited on by the owner's main stream before the
     drop, which is the join every arena-served off-stream use has. `dst` must be all `0x3f`.

It needs no model and no `WW_FREE_ALL_DEVICES`. The v1 test
(`cuda_decode_arena_does_not_reuse_while_peer_side_stream_reads`, with `WW_FREE_ALL_DEVICES=1`) still applies to
v1 only.

**0b. Lifetime run (one boot, before the A/B).**

- Settings: `WW_DECODE_ARENA=2 WW_DECODE_ARENA_POISON=1` (optionally plus `WW_BUFFER_FILL=nan`, which also
  NaN-fills at hand-out).
- Run the cold coding prime and two coding waves, then two 25k C6 waves.
- Every row hash must equal the gap report's A1 hashes (coding) and the 25k hashes of earlier reports
  (`ef32e79f 84a2d8c9 780e7ece 8c521acc 807d203e aeaae55a`).
- The server must not log `POISON CHECK FAILED` (it aborts on one).
- `arena_v2_poison_checked` > 0, `arena_v2_poison_unchecked` ≈ 0, `arena_v2_survivors` = 0,
  `arena_v2_foreign_thread` = 0, no CUDA error, Xid count unchanged.
- Stop on any difference.

**1. A/B/A on the 404k coding fixture**, same image and session.

- Arms:
  - A1: `WW_DECODE_ARENA=0`;
  - B: `WW_DECODE_ARENA=2`;
  - A2: `WW_DECODE_ARENA=0`.

  `=0` is the off path but publishes `decode_expert_fills`.
- Runner: `benchmarks/results/agents/vllm-gap-coding-20261205/arm.sh native-coding <label> WW_DECODE_ARENA=…`
  with a fresh `WW_BENCH_OUT`.
- Workload:
  1. Cold prime: `six_streams.py --seed 26611502719397 --input 404000 --output 128`.
  2. `long_decode.py --histories …/vllm-gap-coding-20261205/histories.json --clients 6 --output 768
     --rounds 6`.
  3. 25k C6 on the same boot: `decode.sh` with `CLIENTS=6`.

**Gates.**

| Gate | Pass |
|---|---|
| Bit identity | Every `rows[*].sha256` in B equals A1 and A2, and the gap report's A1 hashes (coding 42/42); 25k rows identical. Any difference is a lifetime bug: stop, then rerun B with `WW_DECODE_ARENA_POISON=1` and use the class counters to localise it |
| Speed (coding) | Median upstream tok/s of waves 1–6, and `step-timing` forward ms, for B against the mean of A1 and A2. Report it either way; reject on a regression beyond the control spread |
| Expert fills | `decode_expert_fills` per committed token in B ≤ **1.05×** the controls, for coding and for 25k. The arena may take no cache room beyond its high water |
| 25k C6 | B within **3 %** of the controls' mean (v1 lost 12–14 % here) |
| Arena behaviour | `arena_v2_high_water` per device logged and **under the cap**; `arena_v2_fallbacks` ≈ 0 after the first wave; `arena_v2_hits` ≫ `arena_v2_grows`; `arena_v2_consolidations` ≤ 2 per device; `arena_v2_survivors` = 0; `arena_v2_foreign_thread` = 0; `arena_v2_disabled_steps` = 0 (single home) |
| Allocator calls | From `WW_ALLOC_TRACE=1` on one extra B boot (it costs ~2 %): fresh allocations per 404k step ≲ 40 (A: ~456), with `[arena2-grow]` only during warm-up or the first waves |
| VRAM minima | From the `.vram` sampler: B's minimum free per phase ≥ the controls' minimum − 100 MiB; no `MoE allocation OOM … recovery=exhausted` |
| Faults | Xid count unchanged, no CUDA error, no `Could not retire` |

**2. Essays check.** `long_ctx.sh` (`WAVES=3`, `arm.sh native-essay`), A/B. Hashes identical, tok/s not lower
(allocator-only cuts were flat on essays in rounds 34–36), fills ≤ 1.05×. Run the 400k needle gate once on B.

**3. Tuning, only if a gate fails on room rather than correctness.**

- If fills exceed 1.05× or 25k misses its 3 %, rerun B with `WW_DECODE_ARENA_MIB=128`. Large steps then fall
  back pooled, and the counters show which class.
- If `classes[indexer].max_step_live_bytes` dominates, that is E5's case (indexer workspace diet).
- Set the final cap at the measured `arena_v2_high_water` per device × 1.25, rounded up to 64 MiB, provided
  `arena_v2_fallbacks` stays ≈ 0.

**Optional profile.** One light nsys capture of B on the coding fixture (`nsys-light.yml`): `cudaFree` and
`cudaMalloc` per step near zero, and `res_acquire` host time down by the freed churn.

## Implementation

- `src/decode_arena_v2.rs` (new, `runtime::decode_arena_v2`): configuration and the eligibility allow-list, `Class`, the
  per-device `Arena`, the process-wide counters and `/metrics` stats. The `Arena` covers chunks, best-fit reuse
  of freed ranges, the bump pointer, coalescing, the step reset with owner thread and survivors,
  consolidation, the cap and slice limit, and last-resort release with retired chunks. Unit tests:
  - configuration (v2 only, defaults, validation);
  - the allow-list (every flag at a non-audited value refuses);
  - 256-byte alignment, disjointness and the tail pad;
  - immediate reuse of freed ranges, best fit, coalescing back to empty;
  - step reset with survivors kept occupied;
  - owner-thread rule (another thread, and between steps);
  - growth sizes, cap and over-cap fallback;
  - oversize requests never grow or consolidate;
  - consolidation (blocked by survivors, not repeated at the cap);
  - per-class and per-device accounting across steps;
  - last-resort release and retired chunks;
  - fake 404k-shaped steps (40 layers × six indexer workspaces). The footprint is back to zero at every reset,
    the peak is identical every step and equals the live peak, and one 64 MiB chunk holds it.
- `src/runtime.rs`:
  - `Pool.arena2` and `Dev.slice`, with the fence-free return in `Dev::drop`/`release`;
  - `Runtime::arena2_buffer` (served ahead of v1's branch in `buffer`; v1 and v2 are exclusive);
  - `set_decode_arena_v2_step` (the reset point) and `set_decode_arena_two_homes`;
  - `step_outliving_buffer` / `step_outliving`, `with_arena_class` / `set_arena_class`;
  - boot-time config, allow-list check, poison buffers and log lines;
  - v2 chunks in `release_arena_idle`.
  - Tests (fake device): `decode_arena_v2_scope_bypasses_and_fence_free_reuse` (scope, every bypass, reuse
    with no snapshot and no malloc, `release`, `target_prefill`, two-home step, reset, v1 and default
    unaffected, every allocation freed once) and `decode_arena_v2_over_the_cap_falls_back_to_the_pool`.
- Poison mode: `poison_return` and the step-start check (`src/runtime.rs`), `ds_arena_snapshot_async` /
  `ds_arena_sync` (`native/dense.cu`), unit test `poison_records_tails_and_finds_an_overrun`. Allow-list test:
  `enabled_only_with_every_allow_listed_flag_at_its_audited_value`. Two-GPU canary (ignored):
  `cuda_decode_arena_v2_peer_read_needs_a_join_before_drop`.
- `native/attention_index.cuh`: the CUB `DeviceTopK` environment carries `ds_stream()`. `src/moe.rs`:
  `MoeCache::clear_prelaunched`.
- `src/attention.rs` (compressor pending rows and rollback copies → `step_outliving`; indexer class),
  `src/draft_attention.rs` (rings, restored rings and `proposal_freqs` → step-outliving), `src/batch.rs`
  (attention and MoE classes), `src/model.rs` (two-home detection before the scope; drafter class),
  `src/api.rs` (`/metrics`), `src/decode_arena.rs` (`WW_DECODE_ARENA=2` is "not v1").
- `docs/engine.md` flag rows; `benchmarks/harness/gen_override.py` / `override.yml` pass through
  `WW_DECODE_ARENA_MAX_SLICE_MIB`.
