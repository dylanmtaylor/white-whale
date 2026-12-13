# Split-verify normaliser levers e1 + e2: identity tests and held bracket (plan, 2026-12-13)

**Status: run in session AA (2026-12-13, [report](../../reports/session-aa-20261213.md)): GPU identity tests pass; `WW_SPEC_VERIFY_PREFETCH=8` promoted (−0.20 / −0.15 ms per step), the hoist not promoted. Earlier: built, not run** (branch `feature/verify-normaliser`, [note §6](../../../docs/notes/planning-gap-round2-2026-12-13.md#6-built-the-split-verify-normaliser-levers-e1--e2-2026-12-13)).
GPU plan for rank 2 of the [round-2 plan](planning-gap-round2.md): prove the two runtime flags bit-exact on the GPU,
then measure them on one held engine with runtime flips. Nothing here has used a GPU.

| Flag (runtime, default off) | Lever | What it changes |
|---|---|---|
| `WW_SPEC_VERIFY_HOIST_Q=1` | e1 | The q half of the split normalisers runs on a side stream of the drafting GPU right after the draw; the verification runs the p half and joins it with an event |
| `WW_SPEC_VERIFY_PREFETCH=8\|16` | e2 | Each normaliser lane loads 8 or 16 entries into registers before folding them in the plain order |

Both act only while `WW_SPEC_VERIFY_SPLIT` is on (production: 64).

| Step | What | GPU time |
|---:|---|---:|
| 0 | Image from the branch (or `main` after the merge): `deploy/build-image.sh host` | CPU, ~15 min |
| 1 | GPU identity tests (kernel arms, end-to-end arms) | ~20 min |
| 2 | Held bracket: harness arms `C B C` (`plan1` greedy identity), then planning C1 T = 1 at two seeds, arms `C H P8 P16 B C` | ~2 h |
| 3 | Read, decide, record | CPU |

**Constraints:** as in the [round-2 plan](planning-gap-round2.md): one GPU job at a time, `env -u SHELLOPTS`, every
command < 10 min (long runs in the background, polls ≤ 60 s), seed bases 1000 and 20261210 (one sample each: two
samples in total), the harness identity pins `WW_PREFIX_TURN_STEPS=0` and `WW_THINK_STYLE=none`, a new Xid or fatal
line stops the session, production restored by the exit trap.

**Skip rule:** if the round-2 step-1 trace shows `spec_verify_norm` below 0.12 ms per step (the round-2 plan's D3),
the lever cannot reach its bar: record that and skip step 2.

## Step 1: GPU identity (~20 min)

Production stopped (`tools/ww down`). Commands in [`tools/test_gpu.sh`](../../../tools/test_gpu.sh), section "Split
verification and device feed":

| Test | Arms | Pass |
|---|---|---|
| `spec_verify_split_kernel_matches_the_single_block` (one GPU, no checkpoint) | 40 cases × 5 block counts × (plain, prefetch 8, prefetch 16, hoisted at 0 / 8 / 16); refusals of depths 4 and 32; a dropped hoist joined once | every output float equal to `ds4_spec_verify`; 0 mismatches |
| `cuda_spec_sampling_verify_split_matches` (checkpoint, both GPUs) | control, split 32 / 7, feed, split + feed, split 64 with hoist / prefetch 16 / hoist + prefetch 8 / hoist + prefetch 16 + feed, hoist without the split, control | every step's committed tokens equal the control's; `verify_hoisted_rounds` = steps on hoist arms, `verify_prefetch_rounds` = steps on prefetch arms, `verify_hoist_declined` = 0 |

A failure stops the plan: the lever is a defect until the test passes.

## Step 2: held bracket (~2 h)

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=c1,plan1 RESTORE=always \
  BOOT_ENV="WW_PREFIX_TURN_STEPS=1" WW_BENCH_OUT=<out> \
  setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
  C B:WW_SPEC_VERIFY_HOIST_Q=1,WW_SPEC_VERIFY_PREFETCH=16 C > <session>/V.out 2>&1 < /dev/null &
```

Then a session `hold.sh` patterned on [session U's](../../results/agents/session-u-20261213/hold.sh) on the held
engine: flip with `python3 -I benchmarks/harness/warm_bracket.py flip --base $B '<spec>'`, read `/admin/flags` back
after each flip, `/metrics` before and after each run, `touch <out>/RELEASE` at the end.

| Arm | Flip spec |
|---|---|
| `C` | `C` (production: split 64, both levers off) |
| `H` | `H:WW_SPEC_VERIFY_HOIST_Q=1` |
| `P8` | `P8:WW_SPEC_VERIFY_PREFETCH=8` |
| `P16` | `P16:WW_SPEC_VERIFY_PREFETCH=16` |
| `B` | `B:WW_SPEC_VERIFY_HOIST_Q=1,WW_SPEC_VERIFY_PREFETCH=16` |

Per seed: a discarded warm-up pass `W` (control), then the arms in order, halves A
(`plan-configurator-state,plan-rust-async`) and B (`plan-fastapi-review,plan-dashboard-spec`) each, `--temperature 1
--seed-base <seed>`:

| Seed | Order |
|---|---|
| 1000 | `W C H P8 P16 B C` |
| 20261210 | `W C B P16 P8 H C` |

~6.5 min per arm (session U), 14 arms + 2 warm-ups ≈ 1 h 45 min, plus the boot and harness arms.

## Step 3: gates and decision

Per arm, halves A + B combined (as `u_table.py` of session U): step ms = decode s / batch steps, decode tok/s,
tokens per step; each lever arm against the average of the seed's two controls.

| Gate | Check | Pass |
|---|---|---|
| G1 greedy identity | harness arms `C B C`, `plan1` | hash equal to the control |
| G2 T = 1 identity | per-task text hashes of every arm of a seed | all equal; `spec_sampling` `steps`, `proposed`, `accepted`, `residual_resamples` deltas equal |
| G3 the arm ran | `/metrics` `spec_sampling` deltas | `verify_hoisted_rounds` = `verify_split_rounds` on `H` and `B`; `verify_prefetch_rounds` = `verify_split_rounds` on `P8`, `P16`, `B`; `verify_hoist_declined` = 0 |
| G4 faults | Xid before and after, fatal-line grep | unchanged, none |

| Outcome | Decision |
|---|---|
| An arm −0.08 ms per step or better at both seeds, G1–G4 pass | Promote the best such arm (the simplest on a tie within 0.03 ms): `deploy/profiles/tp2-prefill.yml`, `production.env`, CHANGELOG, ledger |
| Best arm between −0.05 and −0.08 ms | Keep default-off; record; reopen with the next trace |
| No arm better than −0.05 ms at either seed | Reject both levers; record the reopen trigger (a trace showing the normaliser above 0.15 ms per step) |
| Any identity gate fails | Defect: stop, keep off, debug against the step-1 tests |
