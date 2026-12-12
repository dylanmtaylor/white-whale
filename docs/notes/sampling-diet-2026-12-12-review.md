<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/sampling-diet (c6d1023a on 544ceb5c), merged with origin/main 70dfce51 as review/sampling-diet-rebased (merge 275a62b1, fix 2b206cbe). WW_SPEC_VERIFY_SPLIT is bit-identical to ds4_spec_verify by reading the actual kernels: same per-thread fold, same shuffle-down tree, same 8-warp fold order, same contraction (SASS of the built sample.o checked: every max_sum combine has the same FMUL/FFMA shape and fused operand in spec_verify_rows, spec_verify_norm, spec_verify_part and spec_verify_finish), Gumbel-max winner under the same total order, same Philox counters, one draw per entry. One fix: the normaliser grid put rows on blockIdx.z (hardware limit 64): latent today (<= 17 rows per call), now on y, with a 70-row case in the kernel test. WW_SPEC_SAMPLING_DEVICE is correct as far as traced (no host consumer reads the placeholder history before resolve; Engram is the only host token consumer in the forward) but its ceiling is ~0.05-0.08 ms; gate it on step ms as the plan says and drop it if it misses. The checkpoint identity test must run with production.env exported (arena v2, HC side stream, hop fusion), not only the listed flags. Cargo 667 + 6 + 14 OK and Python 333 OK (5 skipped) on the merge 275a62b1; fix 2b206cbe not yet compiled (GPU session P held the host for 1.5 h): build and run spec_verify_split_kernel before merging. GPU order: spec_verify_split_kernel, spec_sampling_device_kernels (peer path on by default), cuda_spec_sampling_verify_split_matches under production.env, then the step-3 bracket.
link: planning-gap-ledger-2026-12-12.md
-->
# Review: sampling-path diet (`WW_SPEC_VERIFY_SPLIT`, `WW_SPEC_SAMPLING_DEVICE`), 2026-12-12

Independent CPU-only review of `feature/sampling-diet`, for whoever runs the step-3 GPU session or merges the branch.

- Design and exactness argument: [ledger §10](planning-gap-ledger-2026-12-12.md#10-built-the-split-verification-and-device-resident-draft-ids-2026-12-12).
- Plan: [planning-gap-round, step 3 as built](../../benchmarks/harness/plans/planning-gap-round.md).

## 1. Verdict and branches

**MERGE-with-fixes.** The fix is pushed. No finding blocks the GPU tests or the bracket.

| Branch | Commit | Content |
|---|---|---|
| `feature/sampling-diet` | `c6d1023a` | reviewed (base `544ceb5c`) |
| `review/sampling-diet-rebased` | merge `275a62b1` | `origin/main` `70dfce51` merged; conflicts in `src/runtime_flags.rs` (`FLAGS` count: 66 + 2 + 3 = 71) and `gen_override.py` (`EXTRA` union); `CONFIGURATION.md`, `override.yml`, notes index regenerated |
| | `2b206cbe` | fix F1 (normaliser grid) |
| `review/sampling-diet` | this note | on top of the rebased branch |

Tests on the merge `275a62b1`: `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` 667 + 6 + 14 passed (117 + 1 ignored GPU tests), `python3 -m unittest discover -s tests` 333 OK (5 skipped). No GPU run. **Fix `2b206cbe` (8 lines of `sample.cu`, a test case in `runtime.rs`) is not yet compiled:** a GPU session held the host for the whole review window and the rule is no build beside it. Before merging: the same `cargo test` on `2b206cbe`, then `spec_verify_split_kernel` (its 70-row case exercises the new grid).

## 2. Exactness of the split, against the kernels

Read from `native/sample.cu`; for (a) also checked in the SASS of the `sample.o` the cargo build produced (`cuobjdump -sass`). `sample.cu` is built without `--use_fast_math` (build.rs), so `-fmad=true`, IEEE division and full `expf`/`logf`.

| Item | Single block (`spec_verify_rows`) | Split | Same bits? |
|---|---|---|---|
| (a) Per-thread fold | Thread t = 32 w + l folds `max_sum(a, {s/tp, 1})` over ids t, t + 256, … (`blockDim.x` = 256); b likewise with `t/tq`, in the same loop | `spec_verify_norm`: block (w, p or q, row), lane l, ids 32 w + l, + 256, …; `s/t` with t = tp or tq | Yes: same ids, same order, same IEEE division (MUFU.RCP + Newton + slow path in both) |
| (a) Warp tree | `block_max_sum`: `__shfl_down_sync` d = 16, 8, 4, 2, 1, `v = max_sum(v, n)` | Same loop, same full mask, 32 active lanes | Yes: identical code; `__shfl_down` in both (no `__shfl_xor`) |
| (a) 8-warp fold | Thread 0: `t = warps[0]; for i in 1..8: t = max_sum(t, warps[i])` | `spec_norm`: the same loop over the stored warp states, in `spec_verify_part` and `spec_verify_finish` | Yes: same order |
| (a) FMA contraction | `max_sum` = `a.s*expf(a.m-m) + b.s*expf(b.m-m)`: contractible | Same inlined function | Yes in the built SASS: per-thread folds (b.s = 1) compile to `FMUL, FMUL, FFMA` with b's `expf` scale fused; every variable-s combine (tree and 8-warp fold) to `FMUL, FMUL, FMUL, FFMA` = `fma(a.s, e_a, round(b.s*e_b))`, in all four kernels. Accumulators are fp32 everywhere; no explicit intrinsics in either |
| (b) Draw method | Gumbel-max: residual `logf(r) - logf(-logf(u))`, bonus `s/tp - noise` (or `s - tp*noise`), reduced with `best` (value desc, id asc, id < 0 absorbing) | Same expressions verbatim, same `best`, per contiguous range, then `best` over the parts | Yes: no prefix sum / inverse CDF anywhere. `best` is associative and commutative here: a winner with a valid id never carries NaN (residual values are finite for r > 0 and u in (0, 1); bonus g is kept only if finite), ids are unique, `{-inf, INT_MAX}` is the identity |
| (c) Bonus row | a computed and unused; b = -inf; `token == INT_MAX` → -1 | Normaliser blocks write `{-inf, 0}` for rows ≥ `rows_q`; bonus path reads neither | Yes |
| (c) Acceptance | Thread 0: P(x), Q(x), `philox(row, 0, 2, 0)`, empty residual keeps x | Copied verbatim into `spec_verify_finish` with the same a, b | Yes |
| (d) Philox | `philox_uniform(make_uint4(v, row, 1, 0))` residual, `(v, row, 0, 0)` bonus, `(row, 0, 2, 0)` acceptance; key = seed | Same calls, same `row` (blockIdx.y instead of .x, same value) | Yes; each entry is visited once, residual drawn only when r > 0, as before |

**Exactness statement:** for the same p, q, draft, rows, temperatures and seed, `ds4_spec_verify_split` at any 1 ≤ N ≤ 256 writes the same `out` floats as `ds4_spec_verify`, provided nvcc keeps the contraction choice it makes today for the shared inline `max_sum` (checked in the current build; any later change of `max_sum` or the build flags should re-run `spec_verify_split_kernel`). The CPU models in `src/spec_verify_split/tests.rs` match the kernels' index arithmetic; they do not model contraction, which is why the SASS check above matters.

## 3. Findings (ranked)

| # | Sev. | Where | Finding | Status |
|---|---|---|---|---|
| F1 | Low (latent) | `native/sample.cu` `spec_verify_norm` launch | Grid `dim3(8, 2, rows)`: `gridDim.z` is limited to 64, so a verification of more than 64 rows fails to launch (step error). Today `spec_verify` is called per session with ≤ `MAX_DRAFT_WIDTH` + 1 = 17 rows, so unreachable | **Fixed** `2b206cbe`: rows on y (`dim3(8, 2*rows)`, row = y >> 1, which = y & 1), rows ≤ 32767 refused; `spec_verify_split_kernel` gains a 70-row case |
| F2 | Medium (test) | `tools/test_gpu.sh`, `cuda_spec_sampling_verify_split_matches` | The listed env is not the production decode path: production also sets `WW_DECODE_ARENA=2`, `WW_HC_SIDE_STREAM=1`, `WW_HOP_FUSION=staging,tp,collect` (and more). The feed adds a cross-device event wait, a peer copy and a pooled landing buffer: exactly where arena v2 and side-stream hazards live | Run the test with `benchmarks/harness/production.env` exported (§5) |
| F3 | Low (value) | `WW_SPEC_SAMPLING_DEVICE` | Ceiling ≈ the 0.086 ms read-back gap minus the 0.048 ms draw that A still waits for on the GPU. The host does have work to overlap (the rest of the drafter loop, `plan_decode`, the embedding upload, layer-0 attention), so it is not zero, but ~600 lines for ≤ 0.05–0.08 ms. The plan's SF gate (a further −0.03 ms on equal-token runs) is the right test; drop the flag (or leave it off and undocumented in the profile) if it misses at either seed | Gate as planned |
| F4 | Low (perf) | `ds_spec_feed_scatter` | Device A's stream waits for B's whole legacy-stream tail at embedding time (event recorded then), not for the draw. Anything enqueued on B between the draw and the embedding delays A's embedding. Recording an event right after the draw kernels (in `ds_spec_feed_read`, before the D2H) and waiting on that would be tighter | Note; only if F3 passes |
| F5 | Low (latent) | `Pending::host` | The pinned ring slot is not generation-checked: after 16 further publishes on the device, a late first `host()` would read another draw's ids. Unreachable today: a `Pending` lives from the draw to the same step's resolve, and a step publishes ≤ ⌈sessions / 16⌉ times | Note |
| F6 | Info | failed chain (id -1) | Read-back path: `ids_from_host` fails the whole `propose_many` at the draw. Feed path: the forward embeds token 0 for that row, then only that session's round fails at `resolve_feed`. Both surface as errors; the feed's is narrower. Engram and embedding see the same 0, so the wasted rows are consistent | Acceptable |
| F7 | Info (perf) | `spec_verify_norm` | The normaliser keeps each thread's 505-step dependent `max_sum` chain (division + two `expf`) by design; it is the split's floor. Already the plan's kill-rule suspect; the NT capture should show `spec_verify_norm` separately | Measure |

### Checked and fine

- **Three launches (item 2):** all on `ds_stream()` of the verify device, so ordered. Scratch = `ds4_spec_verify_split_floats(rows, N)` floats (rows × 32 + rows × N × 2; ≤ 35 KiB) from `Runtime::buffer`, the same path and lifetime as `out` (arena v2 slice in decode, used only on the owner's legacy stream, dropped after the launches: allowed by the arena rules). Still one read-back, `2 × rows` floats; no new sync. With the feed, the draft upload is skipped (the device ids are the same floats: `float(id)`, ids < 2^24).
- **Placeholder history (item 3):** between the draw and `resolve_feed`, `session.ids[pos+1..]` holds zeros. Traced every reader: `plan_decode` (only `< 129280` checks), `history()` (range check), `residual::embed_fed` (scattered), the Engram gather at layers 0 and 13 (patched window, `engram_window`), no other host token consumer in `forward_layers` (no hash-routed MoE in this model). The precomputed-Engram paths (`engram_rows`) are prompt-only. `finish_decode`, lookup, `spec_probe`, `round_trace`, prefix store and swap all run after resolve or on committed rows only; `suspend` drops the draft.
- **Fallbacks:** decided per decode group by `feed_on_device` (one home, not the pipelined lanes, `WW_GPU_EMBED=1`, decode `h` not BF16 (`h_bf16` is prefill-only), no capture recording) and mirrored by guards (`ensure!` in the lanes path and `embed_fed`), so a mismatch errors rather than embeds placeholders. Each eager resolve is counted (`device_feed_eager`). `capturing()` is never true at the decision point (captures are inside the forward; `WW_DECODE_GRAPH` is off in production); the embedding runs before graph adoption.
- **Stream ordering of the feed:** D2H on B's legacy stream behind the draw; scatter waits B → A by event, peer copy into a pooled landing buffer on A's stream; `Pending::drop` waits for the scatter fences before the pooled `ids` free on B. Ring and fence slots wait for their previous use before reuse.
- **Runtime flips (item 4):** split read once per verification (any value gives the same bits); feed read once per draw, and a stored round resolves by what it stored. Both validated at boot, default off, empty in the deploy profile, absent from `production.env`. Counters are plain adds into the existing `spec_sampling` record; names agree in `/metrics`, `API.md`, `CONFIGURATION.md`.

## 4. GPU test adequacy (item 5)

- `spec_verify_split_kernel_matches_the_single_block` **is** the direct kernel-level test: same p/q/draft/seed into both kernels, all `2 × rows` output floats compared bitwise, N ∈ {1, 7, 32, 64, 256}, 40 synthetic cases (two at the full vocabulary; −inf, P = Q, NaN, peaked, invalid id; now one 70-row case). It does not see the normaliser floats (not outputs of either kernel); a normaliser difference shows only when it flips a token or an acceptance, which random inputs rarely do. The SASS check of §2 covers that gap for this build.
- `cuda_spec_sampling_verify_split_matches` (≥ 200 steps, two concurrent sessions, six arms) is a strong end-to-end identity test: any differing draw changes the committed tokens at that step. With F2 fixed (production env) it is sufficient.
- Optional, stronger on real inputs (not built): a debug flag that, on every split verification, also runs `ds4_spec_verify` on the same buffers and compares the two `out` read-backs bitwise (≈ 20 lines in `Runtime::spec_verify`), run through one planning T = 1 seed: thousands of real p/q rows instead of 40 synthetic ones.

## 5. GPU test order (serving profile stopped)

```bash
env -u SHELLOPTS bash tools/test_gpu.sh spec_verify_split_kernel -- --nocapture
env -u SHELLOPTS bash tools/test_gpu.sh spec_sampling_device_kernels   # the script sets WW_TEST_PEER=1: peer path included -- --nocapture
# production decode path for the checkpoint test (F2): export production.env, then the extra flags of tools/test_gpu.sh
set -a; . benchmarks/harness/production.env; set +a
env -u SHELLOPTS bash tools/test_gpu.sh cuda_spec_sampling_verify_split_matches -- --nocapture
```

`tools/test_gpu.sh` runs `cargo test` in the calling environment, so the exported settings reach `Model::open`; `production.env` is plain `KEY=value` lines. Then the plan's step 3 unchanged.

## 6. Plan step 3 (item 6)

The plan's gates are right and need no change:

- **Identity first:** T = 1 committed-text hash equal to both neighbouring controls per seed and arm; `plan1` greedy hash `bd69ad3e1899` unchanged (the greedy path never reaches `spec_verify` or the draw, so any change there is a harness or boot effect, not these flags).
- **Speed on step ms, not tok/s:** with identical tokens the step count is equal, so step ms resolves the expected −0.5 ms far better than tok/s inside the ±8 % two-sample band; at the brief's −0.5 ms ≈ +3 % (a ~17 ms C1 step), the plan's S ≤ −0.4 ms is ≈ +2.4 %, above the brief's ≥ +1.5 % at both seeds. Keep the kill rule (S better than −0.25 ms at neither seed).
- **SF:** a further −0.03 ms at both seeds, else promote S alone (F3).
- **Guards:** C1 404k, C6, 25k, needle, Xid as listed.
