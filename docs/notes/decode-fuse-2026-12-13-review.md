<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/decode-fuse (960e952d on origin/main 3e03ef82), CPU only. No correctness defect found in the three groups: the folded hop waits keep the poller's stream positions, flag words, sequence numbers and memory order (spin loop SASS = the poller's: LDG.E.64.STRONG.SYS + CCTL.IVALL per poll, same 4 us / +32 ns / 256 ns backoff, then BAR.SYNC), the direct TP-return publish is hop_push_kernel's last-CTA pattern instruction for instruction, the dependency graph stays acyclic (every spin waits for a producer enqueued earlier on the other GPU), PDL cannot run a spin ahead of its predecessor (wait first, trigger last), and the entry tails reproduce the separate launches' arithmetic, order and geometry. SASS claims reproduced: 402 old functions identical, 36 new; parallel_dense.cu's 5 kernels identical up to the anonymous-namespace hash; no .nc loads, no spills. Fixes on review/decode-fuse-fixes: the GPU prep test now feeds special inputs (the 2^32 CPU check compares an emulation, while prepare rounds with F2F then F2FP and the fused path with one F2FP), the plan gains step 1b (cold six 404k prime + ~10 min C6, all groups on) before the bracket, a dated correction in note §8. Open: every CTA of a spinning consumer polls a system-scope flag with an L1 invalidation (perf risk for hop), the residency bound counts threads only (67 % of the register-limited CTA capacity for the spinning projections today), timeouts count per CTA.
link: planning-gap-round2-2026-12-13.md
-->
# Review: exact decode launch fusion (`feature/decode-fuse`), 2026-12-13

Independent CPU-only review for whoever runs the [GPU plan](../../benchmarks/harness/plans/decode-fuse.md) or merges
the branch. Design and evidence: [note §8](planning-gap-round2-2026-12-13.md#8-built-the-exact-launch-fusion-groups-2026-12-13).

## 1. Verdict and branches

**MERGE-with-fixes.** The fixes are a test, a plan step and a dated correction; no engine code changed. The GPU gates
(§6) decide promotion; nothing found here blocks them.

| Branch | Commit | Content |
|---|---|---|
| `feature/decode-fuse` | `960e952d` | reviewed (base `origin/main` `3e03ef82`) |
| `review/decode-fuse-fixes` | `ef27450a` + this note | fixes F1, F2, F9 on the feature branch |

Tests: see §7.

## 2. Findings

| # | Severity | Where | Finding | Action |
|---|---|---|---|---|
| F1 | medium, fixed (test) | `prep_rounding_is_bit_identical_for_every_f32`; `cuda_decode_fuse_kernels` | The 2^32 check compares two calls of one Rust emulation (`bf16_rn` once vs twice, one NaN rule per run). The kernels differ in instructions: `prepare` rounds with `F2F.BF16.F32`, then `F2FP.BF16.F32.PACK_AB`; the fused projection with one `F2FP`. A different NaN or subnormal rule between the two instructions would change B operand bits, and the GPU test's inputs (`(u - 0.5) * 3`) contain no subnormal, tie, signed zero, Inf or NaN | special-input arms added to `cuda_decode_fuse_kernels` (finite specials, then Inf / NaN payloads, modes 4 and 7, PDL off and on); docstring and note §8 corrected |
| F2 | medium, fixed (plan) | plan step 1 | Every identity test is one request at a time. The forward-progress risk of `hop` (a spinning consumer holds up to half of a device's thread slots, the poller held one) shows only under multi-client and mixed prompt + decode load | plan step 1b: cold six 404k prime and two C6 arms (~10 min), all groups on from boot, gates S1–S5 |
| F3 | medium, open (perf) | `fuse_spin_cta` | Every CTA's thread 0 polls with `LDG.E.64.STRONG.SYS` + `CCTL.IVALL`: the TP-input spin of `wq_b`'s peer half is 512 CTAs on one flag line, tight for the first 4 µs, then ≤ 256 ns apart. One hot L2 line and repeated L1 invalidation on every SM with a spinner, beside the HC side stream's kernels | none now; the bracket measures it. If `hop` loses: let only CTA 0 poll for the first 4 µs and start the others in the backoff |
| F4 | low, open | `ds_hop_spin_fits` | The bound counts threads only. For the spinning projections registers bind: `mx_project(FuseRound, Spin)` uses 40–56 registers (9 CTAs = 1,152 threads per SM at 56), so "half the threads" is ≤ 1,128 CTAs = 67 % of the CTA capacity, not 50 %. The push it protects (26 registers × 256) still fits beside it. Today's grids: 512 CTAs (`wq_b` peer half), `prepare` / interleave / scatter a few | none now; use `cudaOccupancyMaxActiveBlocksPerMultiprocessor` per kernel if a spin kernel grows |
| F5 | low, documented | `fuse_spin_cta` | A timeout is counted once per timed-out CTA (`atomicAdd`), so `hop_fusion_timeouts` is no longer a count of waits. Every CTA must record (a CTA can time out while CTA 0 does not), so this stays | note §8 correction; plan S2 |
| F6 | low, open (perf) | `src/moe.rs` `forward` | With `entry` the router top-k runs before `WW_FETCH_EARLY`'s layer-start mark instead of after it: in-place refill copies queued after the mark also wait for the top-k (a few µs). Correctness unaffected | none |
| F7 | nit | `ds_fuse_counter` | The entry counter slot is chosen by "legacy or redirected stream". Correct while the HC side stream is the only redirected stream that runs an entry tail in an armed step; a second concurrent redirected stream would share a counter (a `mix` tail could then skip its update) | none; keep in mind when adding a stream |
| F8 | nit | `route_topk_kernel(FuseSum)` non-V2 | `STACK:72`, as the separate non-V2 kernel; production uses V2 (`STACK:0`) | none |
| F9 | nit, fixed | plan | "the entry consumer's rows run serially in one CTA" contradicts the built geometry (8 warps / 64-thread groups in parallel) | reworded |

## 3. Hop: spin-at-kernel-start hazards

**Who writes each flag:**

| Folded wait | Spinning consumer (device, stream) | Producer (device, kernel, stream) | Producer enqueued |
|---|---|---|---|
| TP input | peer: `prepare(FuseSpin)` or `mx_project(FuseRound, Spin)`, legacy | home: `hop_push_kernel` (legacy, side 0) or `hop_signal_kernel` after the q norm's remote store (`x_direct`) | before the wait (`ds_hop_wait_take` refuses otherwise) |
| TP return | home: `hop_interleave_split(FuseSpin)`, legacy | peer: `mx_sum(FusePublish)` (direct) or `hop_push_kernel` / `hop_signal_kernel`, legacy | before |
| Collect | primary: `scatter_peer_spin` (first chunk), legacy | peer: `hop_push_kernel` (legacy) or `hop_signal_kernel` (direct) | before |

- **Same device, same stream:** never; every producer is on the other GPU.
- **Cycles between the GPUs:** none. Every wait is enqueued after its producer in host order (the `pending` slot), and
  the fused kernels sit at the stream positions of the pollers they replace; the graph is the acyclic one of
  R4-9 §2.4.
- **SM starvation on the consumer's device:** the only producers the spin can starve are earlier-enqueued work on
  other streams of the same device that the other GPU waits for (the hop side-stream staging push, 32 CTAs × 256).
  The residency bound leaves half the thread slots (≥ 33 % of CTA slots, F4); the push and the HC side stream fit.
  Prompt-lane and fetch work finishes on its own; nothing else spins (prompt lanes do not fuse). Plan step 1b
  exercises it.
- **PDL:** every spinning kernel starts with `ww_pdl_wait<Pdl, false>` (or `<Pdl, !Spin>`), so it spins only after
  its predecessor completed; a dependent launches early only after all predecessor CTAs triggered, so the spinner
  cannot hold slots its predecessor needs. It triggers last, so its successor's CTAs are not resident during the
  spin. The predecessor is never the producer (other GPU).
- **SASS (spin loop):** `hop_interleave_split(FuseSpin)` against `hop_poll_kernel`: the same
  `LDG.E.64.STRONG.SYS` + `CCTL.IVALL` per poll, `0xfa1` (> 4,000 ns) threshold, `NANOSLEEP` with +0x20 up to 0x100,
  the timeout compare; plus one `YIELD` in the loop and the CTA predicate, then `BAR.SYNC`. `CCTL.IVALL`
  invalidates the SM's L1 for the other warps' loads after the barrier. Timeout path: `ATOMG.ADD` instead of
  load-add-store, then the poller's `MEMBAR.SC.SYS` status writes.
- **Publish (`mx_sum(FusePublish)`):** `hop_publish` token for token (`__syncthreads`, thread 0 `__threadfence_system`,
  `atomicAdd` on the producer's per-kind counter, last CTA `atomicExch(0)`, `__threadfence_system`,
  `st.release.sys`); SASS matches `hop_push_kernel`'s tail. A system fence per CTA after the barrier makes every
  CTA's remote stores visible to the peer before its arrival. The counter is reset before the release, so the next
  producer of the kind (same stream, after this grid) starts at zero; a one-CTA grid publishes at `prev == 0`.
  The counter is shared with the push of the same kind; the two never overlap (same legacy stream, alternation
  enforced by `pending`).

## 4. Prep and entry exactness

- **Prep:** the `RoundB` path reads the same `float2` (index `(token * groups + group) * cols + tile * 16 + 2 *
  (lane % 4)`, `+ 8`) that `prepare` would have stored as BF16, token guard `token < batch`, 8-byte alignment and
  `cols % 16` checked at the launch site; quantised prefill input excluded. Single RNE rounding = double RNE for
  every finite input (rounding a BF16-exact value is the identity); the instruction mix is F1.
- **q norm:** a row is 5 whole CTAs of the sum (1280 / 256), the row counter picks the last one; `fuse_last_cta`
  (fence, barrier, counter, fence) makes the other 4 CTAs' sums visible; the row body is `norm_row` as in
  `normalize_rows_v2`; the split-sum order is `fuse_sum_elem` = `mx_sum`'s body (SASS of `mx_sum` unchanged).
- **Router:** the row bodies are verbatim copies (text-compared); one warp per token, ties broken by the same
  `(oc > c || (oc == c && oe < e))` shuffle merge; ≤ 8 tokens else the separate launch.
- **Mix:** one CTA of 64 × tokens threads; group t's threads 32–47 are lanes 0–15 of warp 2t + 1, so the `0xffff`
  shuffles see the same lanes as the separate block t. The early trigger is safe: a dependent's
  `griddepcontrol.wait` waits for this grid's completion and flush wherever the trigger sits.
- **Counters:** reset by the last CTA before its trigger; a dependent touches them only after its wait.
- **Placement:** the router routes are written at the gate projection instead of the Router step: the previous
  layer's readers of the packed routes (staging push on the side stream, read-back) are joined or waited on by the
  host before the next layer is enqueued, so moving the write earlier on the legacy stream is safe (F6 for the cost).

## 5. Fallbacks, flag, conventions

- A step can mix fused and unfused launches (grid bound, path, batch caps); exact either way. The mask is read once
  per step (`arm`); `ds_fuse_on` reads the thread-local mask.
- Every wait handed over is either folded or flushed as the plain poller at the same position (`flush_spin`, the
  interleave / scatter fallbacks); every signal is folded or launched after the projection (`ds_project_fused`).
- Decode-graph recording declines every group; the MoE CUDA graph captures only expert launches (no tail or hop).
- Parse: unknown names, `prep;hop`, `Prep`, an empty item (`prep,`) are refused; repeats and surrounding whitespace
  are accepted; empty is off. Runtime flag, test, env registry, `configuration.toml` / CONFIGURATION.md (check
  clean), `gen_override` + `override.yml`, the TP2 profile pass-through, the arena allow-list entry and test,
  API.md counters: present. No pre-rename literal, no rotation-tool mention.
- SASS and resources (my run of `tools/sass_diff.py --base origin/main`): 402 identical, 36 new, exit 0. Fused
  kernels: registers 24–56 (96 for the head's 8-tile projection, no spin variant), no local memory or spill, no
  `LDG.CONSTANT` (the landings are written during the spinning kernel's lifetime, so a non-coherent load would be
  a defect).

## 6. GPU gates, in order

| # | Gate | Plan |
|---:|---|---|
| 1 | `cuda_decode_fuse_kernels` (now with special inputs) | step 1 |
| 2 | `cuda_hop_fusion_tp_wire_matches_copy`, push return, then `WW_HOP_FUSION_TP_RETURN=direct` | step 1 |
| 3 | `cuda_hop_fusion_collect_matches_copy` | step 1 |
| 4 | `cuda_decode_fuse_identity` (2k and 34k prompts, every arm, PDL on and off) | step 1 |
| 5 | Forward-progress stress: cold six 404k prime + two C6 arms (~10 min), all three groups on from boot; 0 timeouts, 0 order violations, hashes equal, C6 p99 step in the noise band | step 1b |
| 6 | Held bracket (C1 planning, two seeds) and the code-edit fixture | steps 2–3 |

## 7. Tests run

| Suite | Result |
|---|---|
| `tools/sass_diff.py --base origin/main` | 402 identical, 36 new, exit 0 |
| `parallel_dense.cu` SASS, base vs head | identical (5 kernels; names differ only in the anonymous-namespace hash) |
| `python3 -m unittest discover -s tests -p 'test_*.py'` | 371 OK (5 skipped) |
| Docs checks | clean |
| Engine `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (host lock) on `ef27450a` | 774 passed, 124 ignored; integration 6 + 14 passed (1 ignored). The new special-input arms are GPU-only (ignored here; they compile) |

## 8. Timeout check placement (addition, 2026-12-13)

Runtime review R1 ([code review §3.1](code-review-runtime-2026-12-13.md#31-r1-hop-fusion-timeout-check-runs-too-early))
found that a timeout of a step's last pollers failed the next step. `hop` is in production, so the fix applies to it.
Fixed on `fix/runtime-step-checks`:

| Check | Where (`decode_group`, `src/model.rs`) | Sees |
|---|---|---|
| Early (`hop::StepCheck::Early`) | After the target forward is enqueued, before any read-back | Timeouts of pollers that ended before the forward's last host wait (layer 39's route read-back): the fast failure |
| Late (`hop::StepCheck::Late`) | After the group's results were read back (`finish_decode`), before `step_batch` returns | Every poller of the step, on both GPUs |

- **Why the late check is complete:** each consumer waits on its own legacy stream, folded or not, and the
  tensor-parallel head reads both GPUs' last layer. The read-back is therefore ordered after every poller of the step.
- **What a late timeout does:** every result of the group becomes the step error ("found after the read-back" in the
  message). The scheduler streams only after `step_batch` returns and drops a failed session without storing its
  prefix, so no token of the step leaves the engine. Fusion is then off for the process, as before.
- **Semantics:** each timeout fails exactly one step, the one it happened in. Cost: one more read of the pinned status
  pages per decode group; no host synchronization.
- **Not covered:** a target forward that fails before its read-back (the step already fails). A poller enqueued
  before that error may still be spinning, so its timeout can also fail the next step. Unchanged by this fix.
- **Tests:**
  - `model::tests::hop_timeout_in_a_last_poller_fails_its_own_step`: CPU model of the step sequence. A late timeout in
    step 2 fails step 2 and leaves steps 1 and 3 healthy. The early check alone fails step 3.
  - `model::tests::cuda_hop_late_timeout_fails_its_own_step`: GPU, checkpoint, production decode path. The test hook
    `ds_hop_test_stall_wait` makes the step's last collect wait spin to its bound. The test asserts that this step
    fails through the late check with no tokens, and that the next request completes
    ([tools/test_gpu.sh](../../tools/test_gpu.sh), decode-fuse section). Not yet run on the GPUs.
