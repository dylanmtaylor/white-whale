<!-- status: promoted
conclusion: Dense prefill scratch evict-and-retry; live since r81.
link: ../../benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md
-->
# Prefill scratch recovery (2026-12-08)

Branch `fix/prefill-scratch-evict-retry`. On by default: this is a robustness fix, not a lever. Only *where* and
*when* memory is allocated changes, and outputs stay the same. **GPU-validated and promoted in r81** (section 6a):
production `ds4-flash-rs:tp2-r81-20261208`.

## 1. The failure

[r80](../../benchmarks/reports/r80-prefill-round-20261208.md) section 7, also seen in r79 needle phases. The sequence:

1. A 100k needle prompt is prefilled. MoE allocation OOMs during it are recovered (`recovery=retry`).
2. `WW_PROMPT_BUFFER_RELEASE` frees about 7.4 GiB of grow-only prompt buffers.
3. The 400-token decode takes that memory back for expert slots, leaving GPU 2 with 204 MiB free.
4. The next prompt's first chunk reaches layer 0. The head-parallel `wq_b` split projection (`project_split`) regrows the
   dense cuBLASLt prompt workspace with a plain `cudaMalloc` (`native/dense.cu` `Buffer::resize`).

`project_split` had already reserved `ds_dense_growth` bytes through `MoeCache::reserve`, which is a preflight eviction
toward an estimate. When the `cudaMalloc` still failed (fragmentation, or the estimate fell short of the margin), nothing
retried it. The request returned HTTP 500 `split project layers.0.attn.wq_b.weight: allocated: out of memory`.

No Xid and no CUDA fatal error occurred, and the server kept serving. The error appeared only in the HTTP body; the server
log had no line for it.

## 2. The fix

**Prepare, then project.** The native `ds_dense_prepare` (`native/dense.cu:1008`) grows a dense context's three grow-only
buffers to what one call of a given shape uses, *before* that call is enqueued:

- the cuBLASLt prompt workspace,
- the BF16 input copy,
- the split-K partials.

Sizes come from `dense_need` (`native/dense.cu:966`), which mirrors the `resize` calls of `ds_project` and
`ds_project_groups`. `ds_dense_growth` is now the net of the same plan (`ds_dense_need_growth`, `:991`).

`Buffer::resize` (`:59`) reports a refused `cudaMalloc` through `malloc_oom`. By that point the old allocation has been freed
exactly once, the buffer is empty (`ptr` null, `cap` 0) and no GPU work has been submitted, so calling prepare again is
safe. A regrown cuBLASLt workspace drops the executor's quantized-input reuse, because a new allocation can land at the
old address.

The projection itself then finds its buffers large enough and allocates nothing. This is why the retry never replays
submitted work or the one-shot context flags (`y_bf16`, `x_bf16`, `reuse_input`).

**Rust side.** `runtime::prepare_dense_scratch` (`src/runtime.rs:624`) does four things in order:

1. Computes the net growth; returns if it is 0.
2. Reserves it, the same preflight eviction as before.
3. Calls `ds_dense_prepare` through `scratch_recovery::grow_with_recovery` (`src/scratch_recovery.rs`).
4. If the cudaMalloc was refused, runs the expert cache's pressure pass and calls prepare once more. Recovery triggers
   only on a refused cudaMalloc (`malloc_oom`), never on any other error. The pressure pass targets the bytes still
   missing (recomputed after the failure) plus `WW_SCRATCH_RECOVERY_MARGIN_MIB`, and is run by
   `MoeCache::recover_scratch` (`src/moe.rs:1174`).

Each recovery logs one line:

```
scratch recovery: dense-scratch layers.0.attn.wq_b.weight device=2 needed 805 MiB, evicted 12 slots
```

A failed retry logs `scratch recovery failed: …` instead. `/metrics` counts these as `scratch_recoveries` and
`scratch_recovery_failures` (top level). The paths that already had their own retry now feed the same counters and the
same log line: attention buffers, TP staging, pooled scratch, and MoE `allocation` / `prepare_storage`.

**Sliced halves.** Under `WW_HALVES_CONCURRENT=1` with `WW_WOB_SLICES=4` (production), `ds_tp_project_halves` projects
in token slices. `ds_tp_halves_rows` (`native/parallel_dense.cu:198`) returns the slice length, and the halves prepare and
its reservation use it, so the workspace is the size the slices use, as the projection always allocated it.

One deliberate change: before, the reservation for these calls was estimated for the full chunk. That over-reserved by
about the slice count (preflight eviction of expert slots the growth did not need). Every slice is at least 249 tokens,
so it stays on the wide cuBLASLt path and never needs the other buffers.

**Request error logging.** `src/api/request_errors.rs` writes one line, at the point where the error is produced, for every
request that ends in an error response:

```
request error id=<msg-…|chatcmpl-…|-> phase=<request|queue|admit|resume|prefill|decode> class=<class>: <error text>
```

The scheduler logs step, admission and resume errors with the response id (`src/api/scheduler.rs:196, 607, 667`). The
phase comes from the session's state *before* the step. `src/api.rs` logs the errors it produces before an id exists
(`logged_error`: 401, 400, 429 and worker failures), with id `-`.

`/metrics` `request_errors` has `total`, `out_of_memory` (the text contains "out of memory"), `internal`, `bad_request`,
`overloaded` and `unauthorized`.

## 3. Inventory of growth sites (prompt path)

The current tree; "retry" means one evict-and-retry after a refused cudaMalloc.

| Site | Native | Rust caller | Before | Now |
|---|---|---|---|---|
| Dense: single-device projection | `dense.cu:59` (`Buffer::resize`) | `runtime.rs:3335` (`linear_dev`) | reserve only | **retry** (`prepare_dense_scratch`) |
| Dense: head-parallel group range, owner / peer | `prefill_dense.cuh:130` (`lt.scratch`) | `runtime.rs:3746`, `:3914` | **nothing** (not even a reserve) | **retry** |
| Dense: TP grouped halves | `dense.cu:59` | `runtime.rs:3836` | reserve only | **retry** |
| TP dense: `project`, `project_split` (the r80 site), `project_halves` | `dense.cu:59`, `prefill_dense.cuh:130` | `parallel_dense.rs:407`, `:557`, `:628` | reserve only | **retry** (halves at slice size) |
| TP staging (link inputs, parts, wires) | `ds_alloc_f32` | `parallel_dense.rs:224` `Staging::grow` → `runtime.rs:591` | retry (`finish_transient_allocation`) | retry, now logged and counted |
| Attention `Buffer::grow` (KV, workspace, head-parallel peer scratch, mirrors) | `attention.cu:51` via `ds4_attn_prepare_buffer` | `attention.rs:497` `GpuBuffer::prepare` → `:539` `prepare_buffer` | retry (`recover_plain`) | retry (`recover_scratch`, the same pass with no margin), counted |
| `ds4_attn_upload` / `ds4_attn_window` / attention kernel scratch grows | `attention.cu:410`, `:433`, … | after `writable`/`prepare` | always pre-sized, so the grow is a no-op | unchanged |
| TP2 prompt index peer stage / mirror | `attention_peer_index.cuh:147`, `:153` | `attention_peer_index.rs:137` | OOM fell back silently to the owner-only index | **retry** first (flag `ds4_index_peer_malloc_oom`), then the same fallback |
| Context-parallel index (`WW_CP_INDEX`, off) | `attention_cp_index.cuh:313`, `:325` | `attention_cp_index.rs:497` | falls back (no request error) | unchanged, see section 7 |
| Peer link buffers (`grow_peer_buffer`) | `moe.cu` `ds_moe_peer_prepare` | `moe.rs:7016` `prepare_peer` → `prepare_storage` (`:6993`) | retry | retry, counted |
| Prompt descriptors | `moe.cu:3381` `pd_allocate` | `moe.rs:3696` `prepare_storage` | retry | retry, counted |
| Kernel scratch, cold scratch / ring, shard builder, slot table | `moe.cu`, `recipe_prefill.cu` | `moe.rs:1971`, `:2039`, `:2057`, `:2499`, `tp2.rs:701` via `allocation` (`moe.rs:1893`) | retry | retry, counted |
| Pooled transient scratch | `ds_alloc_f32` | `runtime.rs:2079` `new_plain_scratch` | retry (reservation, then physical) | retry, counted |
| Split argmax state (first sampled token) | `sample.cu:181` | `runtime.rs:2948` `split_state` | reserve, then a hard error | **retry** on both GPUs |
| Decode-only (grouped dense jobs, decode descriptors, peer output ring), boot-only (hop, upload, weights) | | | | unchanged |

**One-shot flags on a failed prepare (review fix).** `linear_dev_split` (the r80 `wq_b` site) sets the one-shot
`y_bf16` flag on both contexts *before* `project_split`. Before this branch the failure happened inside `ds_project`,
which consumes the flag on entry; a prepare that fails after its retry now fails *before* the projection, so the flag
would stay set and the next request's first wide prompt GEMM on that context would write BF16 into an FP32 output.
`linear_dev_split` therefore clears it on both contexts (`ds_dense_y_bf16_clear`) whenever `project_split` fails
(also covering the older staging-growth and peer-first failure points). `x_bf16` (group ranges) is set after the
prepare and `reuse_input` is always cleared by `linear_dev_reuse`, so they need nothing.

## 4. Eviction rules (why the recovery is safe)

`recover_scratch` is `DeviceCache::release_pressure(resource, target, Pressure::Plain { reclaim: target }, u64::MAX)`,
the same pass, arguments and target semantics that `MoeCache::recover_plain` gave attention buffers before and that
`recover_allocation` gives every MoE allocation. Nothing new is evictable:

- **In-flight readers.** A victim's slot goes through `ds_slot_free`, which retires it behind the slot-lifetime fence:
  a stream-ordered free, or all registered streams of every device under `WW_FREE_ALL_DEVICES=1` and prompt lanes.
  The pass measures with `ds_slot_pool_release`, which synchronizes every execution device and then collects deferred
  plain frees with `force`. A slot an enqueued pass still reads is therefore freed only after that pass. The mock case
  checks this: the slot stays allocated while its fence is pending and is freed only after both GPUs drained.
- **Pinned and protected slots.** `can_evict_key` skips the pinned hot set and the full slots a peer rank thread may
  still read (`protect_full_layer`).
- **`decoders_active`.** This only steers which shard is chosen first in `eviction_candidate_matching`. It applies
  exactly as today.
- **Order.** Idle transient pools are reclaimed first (`reclaim`), then idle pooled scratch and the idle peer index,
  then up to the initial slot count of LFU victims, re-measuring physical free bytes after every batch. The decode
  arena's idle buffers go last.
- **meminfo.** `release_pressure` calls `meminfo_invalidate` first, so the `WW_MEMINFO_CACHE=2` estimate is re-anchored
  by a real query at the next capacity check instead of going stale.
- **Graphs.** Reserve and prepare run only outside a decode graph recording, as before: `reserve_storage` refuses inside
  a recording, and prompt growth never happens there.
- **Prompt buffer release.** `WW_PROMPT_BUFFER_RELEASE` frees these exact buffers between prompts through `ds_free`, a
  deferred, fenced free. The regrow on the next prompt is where r80 failed, and now has the retry. The recovery pass
  also collects any of those deferred frees still pending on the device (`ds_collect_plain_pressure(force)`), so bytes
  released but not yet returned count toward the target.

## 5. Tests (CPU)

- `scratch_recovery::tests` covers three things:
  - the retry decision: no retry on success or on a non-OOM error, exactly one retry after a refused malloc, no retry
    when the pressure pass fails, and target = remaining + margin;
  - the counters;
  - the log line.
- `api::request_errors::tests` covers the line format (newlines escaped), the OOM classification and the per-class
  counts.
- `api::tests::...` (the "bad session" scheduler test) asserts that a failing step logs
  `request error id=… phase=prefill class=internal: bad session`.
- `attention::tests::attention_growth_retries_only_failed_malloc` is adapted to the counted recovery.
- The mock case `dense-scratch-recovery` (`tests/moe_pressure.cu`, run by `tests/run_moe_pressure.sh` with
  `WW_FREE_ALL_DEVICES=1`) checks the native side:
  - the second cudaMalloc of a regrow is refused, giving `malloc_oom = 1`;
  - the old partials are freed once and the input regrow is kept;
  - nothing is launched;
  - an evicted slot whose fence is pending stays allocated, and is freed only after both GPUs drained;
  - the retry allocates only the missing buffer;
  - the projection then allocates nothing;
  - destroying the contexts frees every buffer once (no double free).

Commands:

```sh
CUDA_VISIBLE_DEVICES= CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill
env -u SHELLOPTS bash tests/run_moe_pressure.sh <target>/release/build/ds4-flash-rs/<hash>/out/libds4.a
```

## 6. GPU validation plan

1. **Reproduce without the fix.** Use the production image, `production.env`, and the r80 `arm.sh` kind `abxn`: two
   100k needle prompts with 400-token decodes between them. Sample `nvidia-smi` free memory at each prompt start. Pass
   condition: the second needle prompt returns HTTP 500 `… out of memory` while the decode left at most about 300 MiB
   free. It reproduced in 2 of 8 needle phases on r80. Repeat the phase up to 4 times, or force pressure by lowering
   `WW_MOE_HEADROOM_MIB` for this arm only.
2. **With the fix (candidate image).** Run the same sequence. Expected:
   - every needle returns 200;
   - the output hashes match the control's successful needles (`needle_hash.py`), bit for bit;
   - at least one `scratch recovery: dense-scratch … evicted N slots` line in the server log, with `scratch_recoveries`
     ≥ 1 and `scratch_recovery_failures` 0 in `/metrics`;
   - no `request error` line;
   - `request_errors.total` 0.
3. **Unchanged phases.** On the same boot compare against an r79 control:
   - prime wall time, C1 and C6 decode, and the 25k run, within the ±8 % band (two samples);
   - all hashes identical.

   Recovery runs only on a refused cudaMalloc, so steady-state work is the same except that prepare runs before each
   growing projection, a host-side size check. The sliced halves now size the workspace to the slice, as the projection
   always did.
4. **Error line.** Send one oversize request (HTTP 400) and one with a bad key (401). Check one `request error … class=…`
   line each, and the matching `/metrics` counts.

## 6a. GPU result (r81, [report](../../benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md) §2–4)

- **Step 1, reproduction: not reproduced.** Seven boots on the production side (production image with production
  env, `WW_MOE_HEADROOM_MIB=256`, r80's `WW_PREFILL_TIMING=1`, that plus headroom 0, the r80 image itself, and an
  external VRAM hog leaving 202 MiB on both GPUs before the second needle): 52 cold 100k needle prompts, all HTTP 200.
  The lowest free VRAM before a prompt was 270–350 MiB (r80's failure: 204 MiB).
- **Step 2, candidate:** the same flows (production env, headroom 256, hog): every needle 200, every (seed, depth)
  hash identical to production's (seed 3901 = r68c), `scratch_recovery_failures` 0, `request_errors.out_of_memory` 0.
  23 / 194 / 6 recoveries were counted, all on the paths that already retried (kernel scratch, peer / TP staging,
  pooled scratch); **no `scratch recovery: dense-scratch` line**, because the dense regrow never failed. The dense retry
  is verified by the mock case and the unit tests only.
- **Step 4, error lines:** a 400 (`max_tokens` beyond the context) and a 401 each logged one line,
  `request error id=- phase=request class=bad_request: …` / `class=unauthorized: …`, and `/metrics request_errors`
  counted `total 2, bad_request 1, unauthorized 1`.
- **Step 3, unchanged phases (cold C / X / C):** prime 204.9 / 204.8 / 205.7 s, C1 18.68 / 18.66 / 18.67 ms,
  C6 forward 39.86 / 39.79 / 39.81, 25k 742.8 / 746.1 / 744.6, fills within 0.97–1.01, all hashes identical, Xid
  unchanged. The slice-sized halves reservation, group-range preflight and peer-index retry show no measurable effect.

## 7. Doubts and open points

- The physical failure was not reproduced on a GPU (r81, 7 boots, section 6a). The mock covers the native protocol; the
  Rust decision is unit-tested with closures.
- The context-parallel index (`WW_CP_INDEX`, off in production) still falls back to the owner-only path on OOM, with no
  retry and no request error. Adding a retry needs the expert cache inside `Native::begin`.
- The peer index retry changes behaviour under pressure. Previously an OOM there silently used the owner-only index;
  now it first evicts expert slots to keep the TP2 prompt index. Both paths give the same picks. The eviction costs
  re-fetches only when it was needed.
- The halves reservation (`wo_b`, production `WW_WOB_SLICES=4`) is now slice-sized instead of chunk-sized, so fewer
  slots are evicted preflight when that workspace regrows. Residency and timing can shift slightly; outputs cannot.
  Watch the prime wall time and expert fills in step 3 of the GPU plan.
- The head-parallel group-range projections (`ds_project_groups`) had no reservation at all. They now reserve their
  growth (preflight eviction) like every other dense call.
- `WW_FUSED_GEMV=1` (off in production): the shared plan no longer counts a BF16 input copy the fused launch does not
  use, so the reservation there gets smaller (more accurate).
- The margin (`WW_SCRATCH_RECOVERY_MARGIN_MIB`, 512 in production) evicts up to growth + 512 MiB when a recovery runs.
  That is the setting the transient scratch recovery already uses; it adds headroom against an immediate second OOM.

## REVIEW-CHECKLIST

- [ ] `Buffer::resize` reports `malloc_oom` only for `cudaErrorMemoryAllocation`, after freeing the old buffer once.
- [ ] `ds_dense_prepare` sizes match `ds_project` / `ds_project_groups` / sliced halves for every mode (0–7, wide path,
      fused).
- [ ] The projection after prepare allocates nothing, so no submitted work or one-shot flag is replayed.
- [ ] Recovery triggers only on `malloc_oom`, retries once, targets remaining + margin, and logs and counts each attempt.
- [ ] Eviction is `release_pressure` unchanged: fences, pinned set, `protect_full_layer`, meminfo invalidation.
- [ ] Every error response logs exactly one `request error` line (scheduler or `logged_error`, never both).
- [ ] No production flag changed; `production.env`, `deploy/` and override files untouched.
