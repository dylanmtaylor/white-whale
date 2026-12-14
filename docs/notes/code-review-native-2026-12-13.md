<!-- status: record
conclusion: Read-only review of native/ (20.9k lines, main adeeecf6). No High finding. Three Medium: a hop timeout in one wait makes every later wait of the step spin its full 10 s bound (up to ~40 min per failed step); the speculative-sampling verifier commits the drafter's token when a request's temperature is a tiny positive float (s/tp overflows); the slow decode builder (code default, WW_FAST_BUILD unset) races on its shared missing counter. Twelve Low: latent bounds (ring copy, residual int offsets, null padding expert), NaN handling (half collect, router), counter and seq bookkeeping, duplicated bodies, warnings. Build: every .cu except flash_mla and recipe_prefill compiles with -Xptxas -v: no spills, at most 168 registers.
link: ../../tools/test_gpu.sh
-->
# Code review: `native/` CUDA kernels (2026-12-13)

Independent read-only review of the engine's CUDA kernels, for whoever schedules kernel fixes or the next GPU test
session. Nothing was changed; every finding is a proposal.

## 1. Scope and method

- **Tree:** `main` `adeeecf6`, `native/` (20,938 lines: `attention*.cuh`, `moe.cu`, `dense*.cu`, `hop.cu`, `sample.cu`,
  `decode_fuse.*`, `decode_graph.cu`, `upload.cu`, `engram.cu`, `residual.cu`, `homes.cu`, `lanes.cu`, `pdl.*`,
  `cpuexp.cu`, `confidence.cu`, `draft_attention.cu`, `flash_mla.cu`, `recipe_prefill.cu`, the headers).
- **Configuration assumed:** the production profile `deploy/profiles/tp2-prefill.yml` (`WW_DECODE_FUSE=hop`, PDL on,
  `WW_SPEC_SAMPLING=1`, `WW_HALF_COLLECT=1`, `WW_ROUTE_TOPK_V2=1`, `WW_FAST_BUILD=1`, `WW_RESIDENT_DISPATCH` unset).
- **Method:** decode hot path first (router, builders, experts, [hop](../glossary.md#hop) publish and spin, dense
  projections, sample and verify, drafter), then the prompt chunk (attention, prefill dense, window ring, upload) and
  the restore copies. Every out-of-bounds candidate was checked against its Rust launch site; most were bounded there
  and are not listed.
- **Labels:** "verified" = the failing step was traced in the source on both sides; "suspected" = plausible, one link
  not traced.
- **Compiler check (CPU only):** each `.cu` except `flash_mla.cu` and `recipe_prefill.cu` (feature-gated, external
  sources) with the `build.rs` flags plus `-Xcompiler -Wall,-Wextra -Xptxas -v,-warn-spills,-warn-lmem-usage`
  (`-arch=sm_120f`, CUDA 13.5). Results in [F15](#f15-build-hygiene).

## 2. Summary

| ID | Severity | Finding | File:line | Trigger |
|---|---|---|---|---|
| [F1](#f1-a-hop-timeout-makes-every-later-wait-spin-its-full-bound) | Medium | After the first hop timeout, every later wait of the step still spins its full bound | `native/hop.cu:191-203`, `native/decode_fuse.cuh:113-128` | Peer GPU faults or a producer is skipped on an error path (verified) |
| [F2](#f2-spec-sampling-verifier-follows-the-drafter-at-a-tiny-temperature) | Medium | `s/tp` overflows to +inf for a tiny positive temperature; every round commits the draft token | `native/sample.cu:765,775,797-805,814` (split copy `:861,912,957,997-998`) | API temperature in (0, ~1e-37] with `WW_SPEC_SAMPLING=1` (verified) |
| [F3](#f3-shared-missing-counter-race-in-the-slow-decode-builder) | Medium | `missing = 0` by thread 0 races with other warps' `atomicAdd(&missing, c)`; no barrier between | `native/moe.cu:1738-1750` | `WW_FAST_BUILD` unset (the code default) or more than 682 tokens (verified) |
| F4 | Low | Padding rows and jobs take a null expert when the device has no slot in the layer; `rotate_input_at` and `prepare_down_row` dereference it | `native/moe.cu:1803-1814,2064-2082,290,431` | `WW_RESIDENT_DISPATCH=1` on a layer whose experts on one device are all cold; the shipped cold plans leave 270+ resident per layer (suspected) |
| F5 | Low | `ds4_attn_window` copies `rows - first` rows to ring slot 0 without a `rows <= ring_rows` check, despite the comment "may exceed ring capacity" | `native/attention.cu:437-460` | A caller passing more than 256 rows; every caller caps at `2*WINDOW` (verified latent) |
| F6 | Low | `int` row offsets `t * channels * width` and `start * channels * width` overflow at 104,858 rows | `native/residual.cu:112` (and `expand`, `broadcast`, `capture_features`, `ds_hc_final`) | Prompt chunks above 104,857 tokens; today capped at 12,288 (verified latent) |
| F7 | Low | FP16 collect clamps NaN to -65504 and Inf or outliers to ±65504, hiding a non-finite expert sum | `native/moe.cu:3275` | `WW_HALF_COLLECT=1` (production) with a non-finite or > 65504 partial sum (verified) |
| F8 | Low | Router top-k never selects a NaN score; with fewer than K finite scores it emits expert `0x7fffffff`, which no builder matches, leaving stale rank slots | `native/moe.cu:2465,2493` (all four copies) | NaN router logits (verified by reading) |
| F9 | Low | Fused spinners store `st->timeouts = t` from several CTAs; the page value can go backwards | `native/decode_fuse.cuh:131-136` | Two or more CTAs time out together; detection still works (verified) |
| F10 | Low | The hop flag is a plain `st.release.sys` overwrite; the sequence only moves forward if a channel's producers are stream-ordered | `native/hop.cu:118-120,471-474` | Staging producers on the side stream and the legacy stream without the side join (suspected) |
| F11 | Low | A stale launch error makes `ds_hop_push` return before `g->seq` is committed, although the push was enqueued and will publish that seq | `native/hop.cu:477-480` | A non-sticky error left by an earlier unchecked launch (verified by reading) |
| F12 | Low | CPU-expert handshakes: the GPU stream wait has no bound, and the host-path mailbox write relies on an earlier host sync not stated in the code | `native/cpuexp.cu:128,217-233` | The CPU pool dies; or a future submit without the preceding route read-back (suspected) |
| F13 | Low | Expert passes launch on a literal `nullptr` stream while builders and finish kernels use `ds_stream()`; `epilogue_counters` checks capture only at first allocation | `native/moe.cu:2298,2302,2413,3029,3057,750-756` | A prompt lane or a decode-graph capture reaching these passes (not reached today) |
| F14 | Low | Duplicated kernel bodies without a text or identity test; one copy already drifted | `native/sample.cu:350-352` vs `:386-388`; `native/moe.cu` `finish`, `finish_gather`, `finish_peer`; `native/attention_fast.cuh` softmax triplet | Any edit to one copy |
| [F15](#f15-build-hygiene) | Low | Compile warnings, dead helpers, local-memory stack frames on non-production variants | see section | Build |

## 3. Medium findings

### F1. A hop timeout makes every later wait spin its full bound

- **Protocol step:** the poller (`hop_poll_kernel`, `native/hop.cu:191-203`) and the fused consumer spin
  (`fuse_spin_cta`, `native/decode_fuse.cuh:113-128`) record a timeout and proceed with stale landing data. Neither
  reads `accum[ACCUM_TIMEOUTS]` or any "step poisoned" word before it starts spinning.
- **Host side:** the host reads the timeout only at step end (`crate::hop::check_step`, `src/model.rs:3953`,
  `src/hop.rs:636-656`); `disable()` takes effect from the next step. The step is failed correctly, so this is a
  liveness issue, not a correctness issue.
- **Failing scenario:** GPU B faults (Xid) or an error path skips one producer. Each remaining consumer wait on GPU A
  then spins `WW_HOP_FUSION_TIMEOUT_MS` (default 10,000 ms):
  - about 6 waits per layer (staging, collect, two TP returns each for `wq_b` and `wo_b`) × 43 layers ≈ 258 waits;
  - fused spinners not resident in the first wave time out once more per wave;
  - estimate (not measured): up to ~40 minutes before `forward_batch` returns, with GPU A's legacy stream blocked.
- **Evidence:** verified by reading both loops and `check_step`; the timeout default is in `tools/configuration.toml`
  (`WW_HOP_FUSION_TIMEOUT_MS`).
- **Suggested bounded fix:** one sticky device word per device (set with `st.release.sys` beside the timeout count,
  cleared by the host in `check_step`). Both spin loops read it once before spinning and skip the wait when set. Cost
  on the healthy path: one `ld.acquire.sys` per wait, already paid by the first flag load if the word shares its line.
- **Test to add:** a one-GPU kernel test in the `hop` group of `tools/test_gpu.sh`: launch 10 pollers on flags nobody
  publishes with a 50 ms timeout, then assert the total wall time is under ~100 ms (today ~500 ms). No current GPU test
  covers a timeout cascade.

### F2. Spec-sampling verifier follows the drafter at a tiny temperature

- **Index and arithmetic:** `spec_verify_rows` (`native/sample.cu:765`) accumulates `max_sum(a, {s/tp, 1.f})`. The
  guard at `:814` only checks `!(tp > 0.f)`.
- **Failing scenario:** a request with `temperature` = 1e-40 passes the API check (`src/api.rs:502-507`, range
  [0, 2], cast to f32: a subnormal, not 0). Production has `WW_SPEC_SAMPLING=1`. For a logit s ≈ 20:
  - `s/tp` = +inf, so `a.m` = +inf and `max_sum` gives `a.s` = NaN (`expf(inf - inf)`);
  - every `P` at `:775` is NaN, so `r > 0` is never true and `pick` stays `INT_MAX`;
  - `px` is NaN, so `u*qx < px` is false (reject), and `:805` sets `token = x`, the drafter's token.
  - Every verified row commits a token drawn from the Markov drafter instead of the target distribution.
- **Range:** f32 overflow needs `tp` < about s / 3.4e38, so roughly 1e-37 and below. `tp` = 1e-30 is still finite and
  behaves as greedy. The draft side (`tq` = `tp` × the draft temperature factor) breaks the same way through `b`.
- **Not affected:** the plain sampler (`:784`, `s - tp*noise` for `tp < 1`) and greedy requests.
- **Why the gates miss it:** the identity gates run greedy (temperature 0); the spec-sampling kernel tests use
  ordinary temperatures.
- **Evidence:** verified by reading `:755-810`, the split copy (`:861`, `:912`, `:957`, `:997-998`) has the same
  arithmetic.
- **Suggested bounded fix:** treat `temperature < 1e-6` as greedy at the API or in `spec_sampling::Request` (one host
  comparison), or require `isfinite(s/tp)` in both verifier copies.
- **Test to add:** in `spec_sampling_kernels` (`tools/test_gpu.sh spec_sampling_kernels`): `ds4_spec_verify` with
  `tp` = 1e-40 on a row whose draft token differs from the argmax; expect the argmax or `token == -1`, never `x`.

### F3. Shared `missing` counter race in the slow decode builder

- **Protocol step:** `build_decode_descriptors` (`native/moe.cu:1738-1750`):

  ```cpp
  if (e == 0) missing = 0;
  ...
  if (skip_missing && c > 0 && slots[e] == 0ull) {
      atomicAdd(&missing, c);
  ```

  The first `__syncthreads()` is at `:1754`, after the `atomicAdd`. A late warp 0 overwrites other warps' adds.
  The fast and dispatch builders initialise before their barrier (`:1842`, `:1998`) and are not affected.
- **When it runs:** `WW_FAST_BUILD` unset (the code default; the production profile sets 1), or `batch * 6 >
  FAST_ROUTES` (4096, so more than 682 tokens) with it on (`:1943-1948`).
- **Effect (verified by reading the callers):** `counts[2]` under-reports. The resident no-wait path builds its fix-up
  from the host plan and only compares (`src/moe.rs:7623-7640`), so the race gives false "plan mismatch" lines and can
  mask a real slot-table/host-map disagreement, which that counter exists to catch. No other decode caller of
  `counts[2]` from this kernel was found.
- **Suggested bounded fix:** move `missing = 0` before a `__syncthreads()` ahead of the count loop, as the fast
  builder does (one barrier in a one-CTA kernel).
- **Test to add:** the builder tests in `src/moe/dispatch_tests.rs` (`ds_moe_build_decode` with `skip_missing=1`)
  with `WW_FAST_BUILD` unset and a slot table missing many experts, repeated ~1,000 times, asserting `counts[2]`
  equals the host count every time. `compute-sanitizer --tool racecheck` on that test also flags it.

## 4. Low findings, details

- **F4 null padding expert.** Padding rows `[total_rows, max_rows)` take `dummy`, the first non-null slot of the
  layer on this device, or `nullptr` when none. `rotate_output_row` skips padded rows (`output < 0`), but
  `rotate_input_at` (`moe.cu:290`) and `prepare_down_row` (`:431-432`) read `suh`/`svh` of the row's expert. The
  dispatch builder never falls back to a cold address. Fix: fall back to `my_cold`, or skip padded rows in both
  helpers. Test: a dispatch test with one device's layer fully cold.
- **F5 ring copy bound.** `ds4_store_window` rejects `rows > ring_rows`; `ds4_attn_window` should too (one check).
- **F6 residual offsets.** Use `size_t(t) * channels * width`; the prompt chunk cap (`src/model.rs:5349`) keeps it
  latent.
- **F7 half collect.** Propagate NaN explicitly (`isnan(acc) ? acc : clamp`), and count clamps if outliers above 65504
  are possible in this model's hidden states (not checked).
- **F8 router NaN.** Treat NaN as -inf in the candidate insert or emit a defined expert; the result today is stale rank
  slots in `weighted`.
- **F9 timeout page.** Have the host read `accum`, or use `atomicMax` on the page word.
- **F10 flag overwrite.** `atom.max.release.sys` would make the flag monotone regardless of stream order.
- **F11 seq commit.** Commit `g->seq` before `HOP_TRY(cudaGetLastError())`.
- **F12 CPU-expert waits.** A bounded wait is not available on `cuStreamWaitValue32`; the external runtime's watchdog
  (250 ms rescue) is the only bound. State the host-sync precondition at `ds_cpuexp_submit`.
- **F13 streams.** Pass `ds_stream()` to the expert passes; refuse `epilogue_counters` during a capture on every call.
- **F14 duplicated bodies.** `markov_parts2` skips a non-finite value where `markov_parts` invalidates the row
  (drafter only, verified afterwards). Other copies without a text test: `finish` / `finish_gather` / `finish_peer`
  (`moe.cu`), `fast_softmax` / `_g` / `_tree` (`attention_fast.cuh`), the FP8 power-of-two group quantise-dequantise
  (five copies in the attention files), `spec_verify_rows` vs `spec_verify_part`/`spec_verify_finish` (`sample.cu`). The
  router and builder copies already have text tests; extend that pattern.

### F15. Build hygiene

| Check | Result |
|---|---|
| Spills | None (`0 bytes spill stores` in every function) |
| Registers | Highest 168 (`stable_dot<*, 16, *>` in `dense.cu`, at its launch bound); `expand_prepare_v2` 126–128 |
| Local memory | 72 B stack in the V1 `route_topk_kernel` and its fused V1 variants (production runs V2: 0 B); 32–64 B in `ib_sample`, `ib_merge`, `sample_threshold`, `merge_thresholds` (`attention.cu`); 48 B in `fetch_split_view` (`moe.cu`) |
| nvcc warnings | `attention.cu:170,180,181,192,193` unused helpers (`rope_row`, `qload`, `ostore`); `sample.cu:427` unused `runner` |
| Host warnings | `dense.cu:142,156` `snprintf` may truncate the GPU name message; `dense.cu:1455` truncates the BLAS error text (271 bytes into 256); `moe.cu:970` unused `meta_size` |
| Not compiled | `flash_mla.cu` and `recipe_prefill.cu` (external FlashInfer and recipe sources; both use `--use_fast_math`, so prompt and decode attention and MoE differ at the bit level by design) |

## 5. Checked and found sound

- **Hop and fused publish:** per-CTA barrier, `fence.sc.sys`, counter atomic, the last CTA resets with `atomicExch`
  then `fence.sc.sys` and `st.release.sys`; consumers spin with `ld.acquire.sys` and read landing data with plain
  loads after a CTA barrier (no `.nc`, `cp.async` or TMA on landing buffers); u64 cyclic sequence compare.
- **Last-CTA reductions** (`fuse_last_cta`, fused expert epilogue, split argmax): fence, barrier, atomic, reset; the
  reads use `__ldcg`.
- **PDL:** every converted kernel waits before its first dependent read; pollers and spinners never trigger early.
- **Bounds:** vocab 129,280 tails (`i < cols`), split halves, the KV and index records (`size_t` offsets at 1M tokens),
  shared-memory tile sizes (cols ≤ 640), `Descriptors`/`GatherMap`/`Destinations` capacities, `FAST_ROUTES` and
  `DISPATCH_ROUTES` host checks, `-1` index sentinels (every consumer tests `< 0`).
- **Alignment:** float2/float4 loads on 584-, 132- and 1,024-byte records, mailbox float4, `prep` float2 gated on
  `x & 7`.
- **RNG:** Philox uniforms are strictly inside (0, 1), so no `log(0)`.

## 6. Status of the Medium findings (2026-12-13)

Fixed on branch `fix/native-timeouts` (not merged). The CPU tests pass (engine `cargo test`, 2026-12-13: 816 passed, 0 failed); the GPU arms are written and listed in
[`tools/test_gpu.sh`](../../tools/test_gpu.sh) ("Native code review fixes") but not yet run (no GPU session).

| ID | Status | Fix | Tests |
|---|---|---|---|
| F1 | fixed (2026-12-13) | Per-step abort word: later waits of a failed step stop within one poll | CPU `hop_fusion_abort_word_ends_a_failed_step_within_one_poll`; GPU `cuda_hop_timeout_aborts_the_step` |
| F2 | fixed (2026-12-13) | Greedy floor at the request boundary; non-finite normaliser rejects in both verifier copies | CPU `a_tiny_request_temperature_is_greedy`, `a_tiny_temperature_is_greedy_on_every_wire`, `a_tiny_temperature_rejects_the_draft_and_commits_the_target_token`; GPU tp = 1e-40 arms |
| F3 | fixed (2026-12-13) | Barrier after `missing = 0` in the slow builder | GPU `cuda_slow_builder_counts_every_missing_route`, then racecheck |

Correction (2026-12-13, [review of these fixes](native-timeouts-2026-12-13-review.md)): aborted waits no longer count
as timeouts (with main's R1 checks they failed the next healthy step), and the abort word is read only after 100 µs of
spinning, not on every poll. The F1 bullets below describe the branch as first written.

### F1 fix

- **Word:** one per device, `accum[16]` (its own 128-byte line), 0 at boot.
- **Epoch:** the host starts a new one per step (`ds_hop_step_begin`, called from `hop::clear_direct`; host only, no
  launch). Every wait carries it; `HopSpin` keeps its 48 bytes (`kind` and `timing` are now `u16`, plus a `u32` epoch).
- **Timeout:** the first wait that times out stores the epoch with `st.release.sys` after its status writes.
- **Spin:** every poller and fused spin loads the word once per spin iteration (`ld.acquire.sys`) and stops when it
  holds the step's epoch. A wait whose flag is already reached loads nothing more.
- **Counting:** aborted waits go to the new status word `aborts`; `ds_hop_counters` adds them to the timeout count, so
  `hop::check_step` fails the step as before (no change in `src/model.rs`).
- **Bookkeeping:** sequence numbers and `pending` are untouched; an aborted wait consumes its number like a timed-out
  one.
- **GPU test:** ten pollers at the 10 s bound must finish in < 15 s (~100 s before); a new step's first wait still times
  out; eight fused CTAs abort.

### F2 fix

- **Request boundary:** `temperature` and the thinking temperature below 1e-6 become 0 (greedy) on every wire
  (`spec_sampling::request_temperature`, two lines in `api::prepare`; [API.md](../../API.md#sampling)).
- **Kernels:** in `spec_verify_rows` and `spec_verify_finish`, a draft row whose normaliser is not finite rejects. Its
  token is a draw from P with the residual key (`spec_verify_fallback`): the target's argmax at a tiny tp.
- **Acceptance:** a non-finite P(x) or Q(x) never accepts.
- **Models:** the reference `verify_row` and the split CPU model follow; the split stays bit-identical to the single
  block.

### F3 fix

- `__syncthreads()` after `missing = 0` in `build_decode_descriptors`.
- Siblings checked: the fast builder and the resident-dispatch builder initialise before their first barrier;
  `ncodes` (`cpuexp.cu`) and `s_taken` (`attention_index_batch.cuh`) are correct.
- GPU test: 2,000 builds with `WW_FAST_BUILD` unset (48 and 700 tokens), `counts[2]` equal to the host's miss count
  every time; then `compute-sanitizer --tool racecheck` on it (command in `tools/test_gpu.sh`).

### SASS and registers

`tools/sass_diff.py --base origin/main`, extended to `sample.cu`, `parallel_dense.cu` and `decode_fuse.cu` (CUDA 13.5,
`-arch=sm_120f`): 474 functions compared, only the touched kernels differ.

| Kernel | Instructions | Registers (`-Xptxas -v`) |
|---|---|---|
| `hop_poll_kernel` (both PDL instantiations) | 74–76 → 106–108 | 16 → 20 |
| Spin consumers: `hop_interleave_split(FuseSpin)`, `scatter_peer_spin`, `prepare(FuseSpin)`, `mx_project(FuseRound)` with `Spin` | +47 each (+34 on two `mx_project` tiles) | unchanged |
| `build_decode_descriptors<384, 6>` | +1 | 40 → 40 |
| `spec_verify_rows` | 1,955 → 2,438 (the fallback path) | 40 → 48 |
| `spec_verify_finish` | 1,090 → 1,597 (the fallback path) | 40 → 46 |

- No touched function spills or has a stack frame.
- The `mx_project(FuseRound)` instantiations without the spin are byte-identical: `HopSpin` kept its size.
