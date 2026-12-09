<!-- status: promoted
conclusion: Side contexts created at boot and a tracked cuBLAS workspace; live since r76.
link: ../../benchmarks/reports/r76-gate-policy-contexts-20261207.md
-->
# Eager side contexts and a tracked cuBLAS workspace (2026-12-07)

Branch `experiment/eager-side-contexts` (from main `d3a0c33`). CPU-only round: built and unit-tested,
**not GPU-validated**. Follows r74 Job 3
([report](../../benchmarks/reports/r74-trace-scorer-alloc-20261207.md#job-3-the-62-mib-untracked-allocation)).

## 1. Problem

In the r73 verify boot (`WW_MEMINFO_CACHE=2`, `WW_MEMINFO_CACHE_VERIFY=1`), the largest in-step
overestimate was 62.0 MiB on device 1. The gate is 64 MiB. r74 Job 3 traced it:

- `Runtime::ensure_hc_context` creates the `WW_HC_SIDE_STREAM` side dense context lazily, in the
  first decode step of the boot warm-up.
- That creation calls `ds_dense_create` → `cublasCreate`. In cuBLAS 13.1 on the RTX PRO 6000,
  `cublasCreate` allocates a 64 MiB default workspace outside the engine's tracked `cudaMalloc`
  wrappers.
- An anchor taken earlier in the same step does not see it.

The side handles never run a GEMM, so the 64 MiB per GPU is also wasted VRAM. Each GPU has two
handles (legacy and side), so cuBLAS holds 128 MiB of untracked workspace per GPU today.

## 2. What changed

| # | Change | Where | Default | Output effect |
|---|---|---|---|---|
| 1 | Side dense contexts are created in `Runtime::open`, right after the legacy contexts, when `WW_HC_SIDE_STREAM=1`, `WW_FUSE_RESIDUAL=1` and `WW_DECODE_GRAPH` is 0. This is the static part of the lazy condition: the side tail runs only from `expand_prepare` (fused boundaries), and under a graph mode the side stream is never eligible. The creation happens before the warm-up and before any meminfo anchor. The side stream and its two events are created there too (`ds_hc_side_prepare`). The lazy path in `ensure_hc_context` remains as a fallback. | `src/runtime.rs:1697` (call), `:3170` `create_hc_contexts`, `:3197` `ensure_hc_context`; `src/dense_contexts.rs` `eager_hc_devices`; `native/residual.cu:516` `ds_hc_side_prepare` | **on** with `WW_HC_SIDE_STREAM=1` | none. The same objects with the same flags are created earlier. Kernels, launch shapes and inputs are unchanged. |
| 2 | `WW_CUBLAS_WORKSPACE_MIB=<n>` or `<legacy>,<side>` (each 1..=1024). Each context gets an engine-owned workspace through `ds_dense_set_workspace`: a `Buffer` allocated with the tracked `cudaMalloc` wrapper, then `cublasSetWorkspace`. The workspace is re-applied after every `cublasSetStream`, because that call resets the handle to the default pool. The cuBLAS default pool is shrunk to `CUBLAS_WORKSPACE_CONFIG=:64:1` (64 KiB) before the first `cublasCreate` (`main`, repeated in `open`). An explicit `CUBLAS_WORKSPACE_CONFIG` wins and is logged. | `native/dense.cu:147` `ds_dense_set_workspace`, `:960` re-apply in `ds_project`; `src/dense_contexts.rs` `parse_workspace` / `configure_cublas_pool`; `src/main.rs:122`; `src/runtime.rs:1689` | **off** (unset = cuBLAS default pool, today's behaviour) | side contexts: none (§4). Legacy contexts: the prompt GEMM algorithm may change (§4), so the A/B gates it. |
| 3 | Defensive invalidation. Every `ds_dense_create`, at boot or at serving time, goes through `create_dense_context`, which calls `meminfo::note_untracked(device)` after `cublasCreate` returns. `Sample::untracked` carries the per-device count. When it changes, the anchor is dropped and the check goes to the driver, in both modes. A changed count also makes the anchor unservable for the pre-query. `real_by_reason` gains a 12th entry, `untracked`. At boot no anchor exists yet, so the call has no effect. | `src/runtime.rs:310` `create_dense_context`; `src/moe/meminfo.rs:497` `note_untracked`, `decide`/`decide_anchored`/`servable`; `src/moe.rs:810` `meminfo_sample` | on (inert unless a context is created at serving time) | none |
| 4 | Diagnostic: `ds_dense_create` measures the driver's free bytes across `cublasCreate` (`ds_dense_create_bytes`). Each creation logs a line such as `dense context: device=D role=legacy\|hc-side\|hc-side (lazy, serving time) cublasCreate took N bytes (X MiB) of untracked VRAM, workspace …`. | `native/dense.cu:126`; `src/dense_contexts.rs` `creation_line` | on (4 lines per boot, 2 `cudaMemGetInfo` per creation) | none |

**Behaviour changes beyond timing (default-on, review 2026-12-07):**
- **Expert cache budget.** There is no budget fixed at boot: `DeviceCache::capacity()` (`src/moe.rs`)
  recomputes `min(WW_MOE_CACHE_GIB, resident + driver free − WW_MOE_HEADROOM_MIB)` at every
  call. The hot set (`WW_HOT_PIN=1`, `load_hot_set`) is loaded in `open` **before** any dense
  context (legacy or side), so the pinned set is unchanged. The 64 MiB per GPU (about 5 full slots of
  12.7 MiB) now leaves the free-VRAM term before the warm-up prompt instead of at the warm-up's first
  decode step. Only the warm-up prompt sees 64 MiB less; from the first decode step on both versions
  hold the same 64 MiB, and a free-bound cache then evicted ~5 slots to restore its headroom anyway.
  Expected effect: at most a few slots of different LFU content after the warm-up (residency only,
  outputs unaffected). The A/B gates it with a production-image control (§6).
- The side stream is a registered lifetime reader (`ds_create_stream`) from boot, so the per-pointer
  `ds_free` fences of the warm-up prompt include one more (idle) stream. From the first decode step on
  this was already the case.
- Boot time: the two side `cublasCreate` calls (and stream/event creation) move from the warm-up's
  first decode step to `open`; the lazy path had no device synchronisation, so nothing else moves.
  Expected net change in boot + warm-up time: ~0. A `cublasCreate` failure (e.g. OOM) now fails the
  boot instead of the first decode step.
- An invalid `WW_HC_SIDE_STREAM` value is now a boot error. Before, it failed at the first fused
  decode boundary.
- The flag's announcement line is printed at boot.

## 3. Lazy allocator inventory

Production settings: r74 `production.env` (`WW_HC_SIDE_STREAM=1`, `WW_PREFILL_LT=1`,
`WW_PREFILL_BLAS=1`, `WW_MEMINFO_CACHE=2`, `WW_WARMUP=1`, `WW_UPLOAD_STREAM=attn,route`,
`WW_HOP_FUSION=staging,tp,collect`; no `WW_SPLIT_ARGMAX`, no `WW_DECODE_GRAPH`, no
`WW_MOE_CUDA_GRAPH`).

The cache's question is whether an object can allocate memory the wrappers do not see **inside a
decode step, after that step's anchor**. Only there can an estimate be served:
- Outside the decode scope every check is real (`OutOfScope`).
- Every step's first check is real (`NewStep`).

| Object | Created at | Tracked? | When | Can fire after an anchor (in-step)? | Action |
|---|---|---|---|---|---|
| Legacy dense context `cublasCreate` (64 MiB default workspace) | `src/runtime.rs:1692` → `native/dense.cu:126` | no (cuBLAS internal); with `WW_CUBLAS_WORKSPACE_MIB` only a 64 KiB pool remains, and the workspace is tracked | boot (`open`) | no | already eager |
| **HC side dense context** `cublasCreate` (64 MiB) | was `ensure_hc_context` (first decode step); now `src/runtime.rs:3170` from `open` | no (as above) | **was: first decode step of the warm-up. Now: boot** | was **yes** (the r73 62 MiB). Now only the fallback, which drops the anchor (change 3) | **moved to init** |
| HC side stream + 2 events | `native/residual.cu:527` `ds_hc_side_begin` (first use); now also `:516` `ds_hc_side_prepare` from `open` | stream/events: no device allocation of note | was: first decode step. Now: boot | negligible (no measurable bytes: J3b's residual 6 MiB = 8 MiB pool − 2 MiB slack) | moved to init (deterministic, cheap) |
| cuBLASLt handle `cublasLtCreate` | `native/prefill_dense.cuh:139`, at the first wide prompt GEMM per context | the Lt handle takes no workspace (the 16 MiB algorithm workspace is in the tracked `lt.scratch`) | first prompt chunk with more than 128 rows: the boot warm-up prompt (24,776 tokens) on each legacy context. The side contexts never run a prompt GEMM. | no: prompt chunks are outside the decode scope, and the next decode check is `NewStep` | not moved (fires at the warm-up prompt, before the first decode step; moving it would also create unused Lt handles on the side contexts) |
| cuBLAS / cuBLASLt kernel modules (lazy module loading) at the first GEMM | inside cuBLAS, first `cublasGemmEx` / `cublasLtMatmul` | no | prompt chunks only (decode never runs a cuBLAS GEMM, §4) | no | none |
| Engine kernel modules (`CUDA_MODULE_LOADING=LAZY`) and `cudaFuncSetAttribute` (e.g. `native/attention_score.cuh:373` for `WW_DECODE_INDEX_MMA=3`, `native/recipe_prefill.cu:103`) | first launch of each kernel | no | boot warm-up (it exercises the decode and verification shapes) | in principle yes, at a kernel's first use mid-step. Bounded by the embedded device code, ~1.8 MiB in total (r74), below the 2 MiB granule slack | none (option: `CUDA_MODULE_LOADING=EAGER`, which costs boot time; unmeasured) |
| Split-argmax state (`ds4_split_new`: 3 buffers, a stream, events) | `src/runtime.rs:2772` `split_state` → `native/sample.cu:171` | buffers yes (wrapped `cudaMalloc`, `moe_cache.reserve` first); stream no | first split selection, `WW_SPLIT_ARGMAX` only (**not production**) | tracked bytes trigger `Moved` (strict) or are charged; the stream is negligible | not moved (not production; `half` is known only at the first selection) |
| Hop-fusion landings, flags, counters, side stream | `crate::hop::init` (`src/runtime.rs:1707` → `native/hop.cu:263-277`) | yes | boot | no | already eager |
| Upload ring + copy stream | `crate::upload_stream::init` (`src/runtime.rs:1710` → `native/upload.cu:89`) | yes | boot | no | already eager |
| `ParallelDense` fences/streams (`WW_TP_DENSE`) | `src/runtime.rs:1703` → `native/parallel_dense.cu:35` | streams/events only | boot | no | already eager |
| Prompt-path recipe state: cold stream/ring, shard builder, rank uploads (pinned host), peer sync | `native/recipe_prefill.cu:313`, `:358`, `:542`, `:663`, `:953` | device buffers yes (wrapped); pinned host is not VRAM | first prompt chunk | no (prompt scope) | none |
| Decode graphs (`cudaGraphInstantiate`) | `native/decode_graph.cu:156`, `native/moe.cu:547` | no | `WW_DECODE_GRAPH` / `WW_MOE_CUDA_GRAPH` only (**not production**; MoE graphs are refused with arena v2 / prompt release) | yes if enabled | none (documented) |

The only cuBLAS / cuBLASLt handle that was created lazily in a decode step is the HC side context.
It now exists at boot.

## 4. Workspace semantics and risk

**Which GEMMs run on which handle in production:**
- **Side contexts (`with_hc_context`):** decode only (`hc_side_eligible`, `src/residual.rs:670`:
  `!target_prefill`). The projection is `linear_dev(hc_*_fn)`, which is FP32, so packed mode 5
  (`stable_dot` + `mx_sum`). `projection_mode` (`native/dense.cu:792`) maps mode 5/6 to the
  `cublasGemmEx` path only when `wide_blas && prefill && batch > 128`. In decode, `prefill` is
  `!verification`, and `verification` is true for any step with more than one item or row
  (`src/model.rs:1688`). A non-verification decode step therefore has exactly one row, so the side
  handle never runs a cuBLAS GEMM. This agrees with the r74 cuBLAS API log (no GEMM on those
  handles). **The side workspace size is output-inert.**
- **Legacy contexts:** they run `cublasGemmEx` for prompt batches above 128 rows of FP32/BF16 (mode
  5/6) weights under `WW_PREFILL_BLAS=1`: the HC projections (24 × 16,384, a split-K candidate)
  and other stable-mode matrices in prompt chunks. cuBLAS chooses the algorithm partly by the
  workspace available. With less workspace it may pick another split-K or another kernel. That
  changes the order of the reduction, so **prompt outputs may change** (and therefore decode
  outputs). It can also make prime slower. If cuBLAS has no algorithm that fits, it falls back to a
  slower one that needs less workspace; `CUBLAS_STATUS_NOT_SUPPORTED` would be a boot-time failure
  of the warm-up prompt, which is loud.
- **cuBLASLt prompt path** (`WW_PREFILL_LT=1`, MXFP8 mode 4): it uses its own 16 MiB
  `algorithm_bytes` in the tracked `lt.scratch`. It is unaffected by either setting.

**Semantics** (from the cuBLAS documentation, not verified on this GPU):
- `cublasSetWorkspace` applies to the handle's current stream.
- `cublasSetStream` resets the handle to the default pool. Hence the re-apply in `ds_project`
  after every `cublasSetStream` (a host-only call, well under 1 µs per prompt GEMM).
- The default pool is allocated inside `cublasCreate` and is not freed when a user workspace is
  set. So the VRAM saving comes from `CUBLAS_WORKSPACE_CONFIG=:64:1`, which the engine sets.
- cuBLAS reads that variable when a handle is created; setting it in-process before the first
  `cublasCreate` is the usual practice (e.g. after the library is loaded).
- The r74 J3b control showed that the default pool follows `CUBLAS_WORKSPACE_CONFIG`
  (`:4096:2` → 6 MiB visible).

**Expected VRAM, per GPU** (two handles):

| Setting | cuBLAS default pools | Engine workspaces (tracked) | Freed |
|---|---|---|---|
| unset | 2 × 64 MiB | 0 | 0 |
| `8` | 2 × 64 KiB | 2 × 8 MiB | ~112 MiB |
| `64,8` | 2 × 64 KiB | 64 + 8 MiB | ~56 MiB |

**Recommendation:**
- Primary X arm: `WW_CUBLAS_WORKSPACE_MIB=8`. This is the size the r74 control boot used. It
  saves the most, and its only risk is the legacy prompt GEMM choice, which the hash and prime gates
  catch.
- If the hashes differ or prime regresses by more than 1 %, fall back to `64,8`. That keeps the
  legacy contexts at 64 MiB, the measured default size, so the heuristics most likely see the same
  workspace (not proven: the default pool could be split into several buffers). The side contexts
  still save 56 MiB per GPU, with no output risk.
- Do not use `WW_CUBLAS_WORKSPACE_MIB` together with a decode graph mode without review. A
  captured GEMM bakes the workspace pointer into the graph. It is the same buffer for the handle's
  lifetime, but a legacy-stream GEMM running concurrently with a replay on another stream would
  share it. Today's default pool has the same property, and no production GEMM is captured.

## 5. Tests (CPU)

- `CUDA_VISIBLE_DEVICES= cargo test --release --locked --features recipe-prefill,flashinfer-prefill`
  (`CARGO_TARGET_DIR=/tmp/ds4-cublas-ws-target`): **291 passed, 0 failed, 79 ignored**, plus
  10 passed / 1 ignored. Baseline main `d3a0c33`: 284 + 10. The 7 new tests:
  - `dense_contexts::tests::workspace_setting_parses_strictly`: unset/empty, `n`, `legacy,side`,
    range and format errors.
  - `dense_contexts::tests::default_pool_is_shrunk_only_when_the_engine_owns_the_workspace`
  - `dense_contexts::tests::side_contexts_are_created_eagerly_exactly_when_the_lazy_path_could_fire`
  - `dense_contexts::tests::creation_lines_name_the_untracked_bytes`
  - `runtime::tests::side_contexts_exist_before_the_first_decode_step` (fake CUDA). This covers:
    - `create_hc_contexts` (the call `open` makes) creates both side contexts with the flag on, and
      none with it off or under a graph mode;
    - the decode step's `ensure_hc_context` then creates nothing and leaves the meminfo counters
      alone;
    - the lazy fallback still creates a context and calls the invalidation hook for that device
      only.
  - `runtime::tests::dense_contexts_get_their_roles_workspace`: legacy, side and lazy each get
    their role's tracked size, no size when unset, and the hook runs on every creation.
  - `meminfo::tests::untracked_library_allocation_drops_the_anchor`: Net, strict and non-strict;
    same step and next step. Checks that the anchor is dropped, it is not servable, no comparison is
    made against the stale anchor, and the new anchor serves again.
- `env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>`: **pass**. New mock case
  `dense-workspace`, which wraps `cublasCreate_v2`/`SetStream_v2`/`SetWorkspace_v2`/`GemmEx`/
  `Destroy_v2` and `cudaGetDeviceProperties`. It checks:
  - without a workspace the call order is unchanged (`create, stream, gemm`);
  - with one, the workspace is a tracked mock allocation, installed after `create` and re-applied
    after every `stream` before the `gemm`, and installed only once;
  - `cublasDestroy` runs while the workspace is still allocated, and the workspace is freed after
    it;
  - `ds_hc_side_prepare` creates the side stream/events, is idempotent, keeps the caller's device,
    and leaves `ds_hc_side_begin` nothing to create.
- `cargo build --release`: no new warnings.

## 6. A/B (GPU, for the owner of the GPUs)

**Image.** The Dockerfile copies the worktree's `target/`, so build without `CARGO_TARGET_DIR`:

```bash
cd /tmp/ds4-cublas-ws
nice -n 19 env CARGO_BUILD_JOBS=6 CUDA_HOME=/usr/local/cuda \
  WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
  cargo build --release --locked --features recipe-prefill,flashinfer-prefill
docker build --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" \
  -t ds4-flash-rs:tp2-r73-eagerws-$(git rev-parse --short HEAD) .
```

**Arms** (r74 `session.sh` / `arm.sh` kind `abx`, copied into a new results directory; production
env plus `WW_STEP_TIMING=1`). Cap: 2 samples, bracketed C / X / C.

Change 1 is default-on, so every arm on the new image (V0, C1, C2) already has it. Its gate needs
**production-image controls** in the same session: `P1` / `P2` on `ds4-flash-rs:tp2-r73-20261207`
(the current production image, `WW_DECODE_INDEX_MMA=3`), bracketing `C1`.

```bash
I=ds4-flash-rs:tp2-r73-eagerws-<sha>; P=ds4-flash-rs:tp2-r73-20261207; W=/tmp/ds4-cublas-ws
env -u SHELLOPTS bash session.sh \
  "V0:abx,WT=$W,WW_IMAGE=$I,WW_STEP_TIMING=1,WW_MEMINFO_CACHE_VERIFY=1" \
  "P1:abx,WT=$W,WW_IMAGE=$P,WW_STEP_TIMING=1" \
  "C1:abx,WT=$W,WW_IMAGE=$I,WW_STEP_TIMING=1" \
  "P2:abx,WT=$W,WW_IMAGE=$P,WW_STEP_TIMING=1" \
  "X1:abx,WT=$W,WW_IMAGE=$I,WW_STEP_TIMING=1,WW_CUBLAS_WORKSPACE_MIB=8" \
  "C2:abx,WT=$W,WW_IMAGE=$I,WW_STEP_TIMING=1"
# optional second X sample, or the fallback if X1 fails identity / prime:
#   "X2:abx,WT=$W,WW_IMAGE=$I,WW_STEP_TIMING=1,WW_CUBLAS_WORKSPACE_MIB=64,8"
```

- **V0** (eager creation alone, workspace unset, verify on):
  - The boot log must show four `dense context:` lines at boot, about 64 MiB each, and **no**
    `hc-side (lazy, serving time)` line.
  - `meminfo_cache.max_overestimate_bytes` (in-step) must be **≤ 8 MiB** on both devices. It was
    62 MiB on r73.
  - `real_by_reason[11]` (`untracked`) must be 0. The r73/r74 `mv.py` names only 11 reasons and
    silently skips index 11: read it from the raw `metrics-*.json`.
- **Gates for change 1 (C vs P, default-on):** identical `rows[*].sha256` in every phase; expert
  fills (`expert_stats` / fills per phase) ×1.00 ± noise; C6 404k `forward_ms` and the C1 404k step
  within the ±8 % band of both P; free VRAM after boot equal within 2 MiB (the 64 MiB per GPU is
  taken either way by then); boot-to-ready time flat.
- **Gates for X vs C:**
  - identical `rows[*].sha256` in every phase (prime, C6, C1, 25k), against C1/C2 and the r73/r74
    references;
  - **prime within 1 %** (`prime_wall_s`; this is the phase that runs the legacy cuBLAS GEMMs);
  - free VRAM after boot (`*.vram`, `nvidia-smi` per GPU) **+56 MiB or more per GPU**, about +112
    expected with `8`. The boot's `dense context:` lines should show about 0 MiB taken by
    `cublasCreate` and `workspace engine-owned 8 MiB (tracked)`;
  - C6 404k `forward_ms` not worse than C (the ±8 % noise band; quote both C);
  - C1 404k step not worse;
  - no Xid, no fatal line.
- **What to quote:** the per-device `dense context:` lines (C and X); free VRAM after boot per GPU;
  `prime_wall_s`; `forward_ms`; the C1 step; the hash comparison; V0's `max_overestimate_bytes` and
  `untracked` count.

## 7. REVIEW-CHECKLIST

- [x] Eager creation is guarded by the same static condition the lazy path needs
  (`WW_HC_SIDE_STREAM=1`, graph mode 0). It runs after the legacy contexts and before
  `hop::init` / `upload_stream::init` / the warm-up. It restores the runtime's device afterwards.
- [x] The lazy path is kept. It goes through `create_dense_context`, so the hook fires.
- [x] The hook is called **after** `cublasCreate` returns: an anchor taken before it is dropped, and
  one taken after it includes the bytes.
- [x] Both meminfo modes and the pre-query `servable` honour `untracked`. The new reason is appended
  (index 11), so existing `real_by_reason` consumers are unaffected (`zip`).
- [x] `ds_dense_set_workspace` is tracked (wrapper `cudaMalloc` via `Buffer`), set once, and
  re-applied after every `cublasSetStream`. Prompt release (`ds_dense_release_prompt`) does not
  touch it. The first allocation does not bump `dense_scratch_epoch`. `~Context` destroys the
  handle before its members, so the workspace outlives the handle.
- [x] `CUBLAS_WORKSPACE_CONFIG` is set only when the flag is set and the variable is unset. It is
  set in `main` while the process is single-threaded.
- [x] The flag is unset by default. It is in `gen_override.py` EXTRA, and `override.yml` was
  regenerated by the script.
- [x] No change to `TODO.md`, the ledger, reports, `deploy/`, `production.env`, or the hand-edited
  `override.yml`. `src/confidence.rs` and `src/round_trace.rs` are untouched.
- [ ] GPU: V0 / C / X / C as in §6.

## 8. Doubts

1. **Whether cuBLAS 13.1 accepts `:64:1` and frees nothing else** is only inferred: from the docs,
   from J3b's `:4096:2` behaving as documented, and from common practice. If it ignored the value,
   X would show no VRAM gain (the boot lines and `.vram` would reveal this) but would still be
   correct. A malformed value could in principle make `cublasCreate` fail, which would be a loud
   boot error.
2. **Legacy prompt GEMM identity at 8 MiB** is unknown until the hash gate runs. J3b ran at 8 MiB but
   did not compare hashes. Use `64,8` if it fails. Even `64,8` is not proven identical: cuBLAS's
   default pool may expose a different per-GEMM size than one 64 MiB user buffer.
3. **Lazy module loading** of engine kernels first used mid-step remains an untracked in-step source,
   up to ~1.8 MiB in total. It is unchanged by this round and is below the granule slack.
4. The create-time measurement (`cudaMemGetInfo` around `cublasCreate`) includes any concurrent
   allocation by another process. It is a diagnostic only.
5. **When cuBLAS reads `CUBLAS_WORKSPACE_CONFIG`** is not verified. `libcublas` is linked
   dynamically (`build.rs`), so it is loaded before `main`; the in-process `set_var` only works if
   cuBLAS reads the variable at `cublasCreate` (as assumed in §4), not in a load-time constructor.
   J3b set it in the container environment, before the process started, so it does not prove the
   in-process path. The X boot's `dense context:` lines answer it directly (`cublasCreate took ~0`
   vs ~64 MiB). If it is read too late, X is still correct but holds 64 MiB default + the engine
   workspace per handle (VRAM worse than C, not better).
6. **Determinism.** cuBLAS documents bit-wise reproducibility per architecture when a handle uses a
   single stream; the multi-stream caveat (needs `:16:8` / `:4096:2` or a user workspace) does not
   apply because every handle here issues on one stream (legacy null stream; the side handle on the
   side stream; `ds_capture_streams` is thread-local and only set for decode graphs and the side
   tail). This matches the stable prime hashes across boots today. With an engine workspace, every
   GEMM sees one fixed buffer size, which is also reproducible; `:64:1` is not one of the
   documented reproducibility settings, but no GEMM runs on that pool (the only `cublasSetStream`
   site, `ds_project`, re-installs the workspace).
7. The meminfo hook is process-wide per device. A second `Runtime` creating contexts (tests only)
   would drop the first runtime's anchors once. That is harmless.
