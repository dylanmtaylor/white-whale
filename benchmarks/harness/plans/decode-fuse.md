# Exact decode launch-fusion groups (`WW_DECODE_FUSE`): identity tests and held bracket (plan, 2026-12-13)

**Status: run in [session AB](../../reports/session-ab-20261213.md) (2026-12-13): `hop` promoted (−0.24 / −0.17 ms per planning step), `prep` rejected (+0.89 / +0.94 ms), `entry` flat (off); every gate and the step-1b stress passed.** Built on branch `feature/decode-fuse` ([note §8](../../../docs/notes/planning-gap-round2-2026-12-13.md#8-built-the-exact-launch-fusion-groups-2026-12-13)).
GPU plan for step 4 of the [round-2 plan](planning-gap-round2.md) (ranked up by
[session Z](../../reports/session-z-20261213.md)): prove the three groups bit-exact on the GPU, then measure each on one
held engine with runtime flips. Nothing here has used a GPU.

| Group (`WW_DECODE_FUSE=`, runtime, default off) | Joins | Launches saved per layer (layer sequence) | Per step in the NT2 trace (40 target layers) |
|---|---|---:|---:|
| `prep` | `prepare -> mx_project` (every plain packed projection) | 10 | 413 |
| `hop` | TP-input poller -> the peer's first projection launch, TP-return poller -> interleave, collect poller -> first scatter; direct TP return's signal -> its split sum | 7 | 286 |
| `entry` | `mx_sum ->` q norm, router top-k, 2 × HC mix update | 4 | 156 |
| all three | | 21 | 855 |

Modelled (replay of session Z's NT2 capture, `FUSE_LAYERS=1`, [note §8](../../../docs/notes/planning-gap-round2-2026-12-13.md#8-built-the-exact-launch-fusion-groups-2026-12-13)):
−0.25 to −0.47 ms (`prep`), −0.21 to −0.39 (`hop`), −0.14 to −0.24 (`entry`), −0.40 to −0.79 (all) per planning step at
`GPU_SCALE` 0.92 / 0.825. The model keeps GPU work unchanged; the fused kernels add some (every CTA of a spinning
consumer polls the flag, the entry consumer waits for the whole split sum in its last CTA), so the measured gain can be
smaller.

| Step | What | GPU time |
|---:|---|---:|
| 0 | Image from the branch (or `main` after the merge): `deploy/build-image.sh host` | CPU, ~15 min |
| 1 | GPU identity tests (kernels, hop wires, end to end) | ~45 min |
| 1b | Forward-progress stress: cold six 404k prime and ~10 min of C6 coding decode, all three groups on from boot (added by the [review](../../../docs/notes/decode-fuse-2026-12-13-review.md)) | ~25 min |
| 2 | Held bracket: harness arms `C A C` (`plan1` greedy identity), then planning C1 T = 1 at two seeds, arms `W C prep hop entry all C` and the reverse | ~2 h 15 min |
| 3 | One code-edit fixture arm pair on the same held engine | ~15 min |
| 4 | Read, decide, record | CPU |

**Constraints:** as in the [round-2 plan](planning-gap-round2.md): one GPU job at a time, `env -u SHELLOPTS`, every
command < 10 min (long runs in the background, polls ≤ 60 s), seed bases 1000 and 20261210 (one sample each), the
harness identity pins `WW_PREFIX_TURN_STEPS=0` and `WW_THINK_STYLE=none`, `WW_PDL=1` stays on in every arm
(production), a new Xid or fatal line stops the session, production restored by the exit trap.

## Step 1: GPU identity (~45 min)

Production stopped (`tools/ww down`). Commands in [`tools/test_gpu.sh`](../../../tools/test_gpu.sh), section "Decode
launch fusion":

| Test | Arms | Pass |
|---|---|---|
| `cuda_decode_fuse_kernels` (one GPU, no checkpoint) | prep: modes 4 and 7, 1 / 3 / 8 / 40 rows, token tiles 1–8, plus special inputs (subnormals, signed zeros, ties; then infinities and NaN payloads); entry: q norm (with and without the remote copy), HC mix, router top-k (both kernels), plain and weight-stationary dots; PDL off and on; a tail of another shape | every output bit equal to the separate launches; launches saved counted; the other-shape tail not claimed |
| `cuda_hop_fusion_tp_wire_matches_copy` (two GPUs, `WW_TEST_PACK`), twice: push return, then `WW_HOP_FUSION_TP_RETURN=direct` | modes 2 / 3 / 4 / 7, both owners, 1 / 8 / 48 rows, flag and event mode, each with `WW_DECODE_FUSE` off, `hop`, `prep,hop`; peer held 20 ms, landings poisoned | output equal to the copy path; the negative control keeps the poison (72 skipped waits); no timeout or violation |
| `cuda_hop_fusion_collect_matches_copy` (two GPUs) | copy, fused, direct, no-wait, and fused / direct / no-wait with `hop` armed; 6 tokens (folded) and 48 tokens (above the residency bound: plain poller) | `weighted` and the final output equal to the copy path; the negative controls see the poison |
| `cuda_decode_fuse_identity` (checkpoint, both GPUs, production.env's `WW_*`) | ~2k and ~34k prompts; off / prep / hop / entry / all with PDL on, all and off with PDL off | tokens and target attention snapshot equal to the first arm; ≥ 200 decode steps; launches saved > 0 exactly for the armed groups (printed per step) |

A failure stops the plan: the group is a defect until its test passes. A failure in one group does not block the
others (they are switched separately).

## Step 1b: forward-progress stress (~25 min; review 2026-12-13)

The identity tests run one request at a time. The `hop` group's spinning consumers hold up to half of a device's
thread slots while they wait for the other GPU (the one-CTA poller held one slot), so the multi-client, mixed
prompt-and-decode load must run with it before any timing: the cold six 404k prime (prompt lanes beside decode) and
the C6 coding phase, all three groups on from boot, two C6 arms back to back (~10 min of C6 decode).

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 PRIME=cold PHASES=c6 RESTORE=always \
  BOOT_ENV="WW_DECODE_FUSE=prep,hop,entry" WW_BENCH_OUT=<out> \
  setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
  F1:WW_DECODE_FUSE=prep,hop,entry F2:WW_DECODE_FUSE=prep,hop,entry > <session>/S.out 2>&1 < /dev/null &
```

| Gate | Check | Pass |
|---|---|---|
| S1 progress | the prime and both C6 arms complete; no request error | 6/6 prime hashes and every C6 hash equal to the reference |
| S2 no stalled spin | `/metrics` `hop_fusion_timeouts` and `hop_fusion_order_violations` before and after (a timeout now counts once per timed-out CTA); engine log | 0 and 0; no "timeout" line; fusion still on at the end |
| S3 no slow spin | C6 step-time p99 (`/metrics` `step_time_ms`) against the production controls of session U | within the ±8 % C6 noise band |
| S4 the groups ran | `decode_fuse_*_launches` deltas, `decode_fuse_declined_*` | prep, hop, entry all > 0; capture declines 0; grid and path declines recorded |
| S5 faults | Xid count before and after, fatal-line grep | unchanged, none |

A timeout or a stall fails `hop` (the plan continues with `prep` and `entry` only); a hash failure is a defect as in
step 1.

## Step 2: held bracket (~2 h 15 min)

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=c1,plan1 RESTORE=always \
  BOOT_ENV="WW_PREFIX_TURN_STEPS=1" WW_BENCH_OUT=<out> \
  setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
  C A:WW_DECODE_FUSE=prep,hop,entry C > <session>/F.out 2>&1 < /dev/null &
```

Then a session `hold.sh` patterned on [session U's](../../results/agents/session-u-20261213/hold.sh) on the held
engine: flip with `python3 -I benchmarks/harness/warm_bracket.py flip --base $B '<spec>'`, read `/admin/flags` back
after each flip, `/metrics` before and after each run, `touch <out>/RELEASE` at the end.

| Arm | Flip spec |
|---|---|
| `C` | `C` (production: `WW_DECODE_FUSE` unset) |
| `prep` | `prep:WW_DECODE_FUSE=prep` |
| `hop` | `hop:WW_DECODE_FUSE=hop` |
| `entry` | `entry:WW_DECODE_FUSE=entry` |
| `all` | `all:WW_DECODE_FUSE=prep,hop,entry` |

Per seed: a discarded warm-up pass `W` (control), then the arms in order, halves A
(`plan-configurator-state,plan-rust-async`) and B (`plan-fastapi-review,plan-dashboard-spec`) each, `--temperature 1
--seed-base <seed>`:

| Seed | Order |
|---|---|
| 1000 | `W C prep hop entry all C` |
| 20261210 | `W C all entry hop prep C` |

~6.5 min per arm (session U), 14 arms + 2 warm-ups ≈ 1 h 45 min, plus the boot and the harness arms.

**Step time:** per arm, halves A + B combined, as `u_table.py` of session U (decode s / batch steps, decode tok/s,
tokens per step), cross-checked with `/metrics` `step_time_ms` (`p50`, `mean` of the arm's last 256 steps, read after
each half). The launches saved per step come from the `/metrics` deltas: `decode_fuse_*_launches` / `decode_fuse_steps`.

## Step 3: code-edit fixture (~15 min)

On the same held engine after step 2: `tools/edit_scaling.py --clients 1 --waves 3 --vary 7` (25.6k-token edits, the
`decode.sh` fixture; first wave discarded) for arms `C`, `all`, `C`, flipped as above. Gate: aggregate tok/s of `all`
not below the lower control by more than the ±2 % noise band of `decode.sh` (net-benefit rule).

## Step 4: gates and decision

| Gate | Check | Pass |
|---|---|---|
| G1 greedy identity | harness arms `C A C`, `plan1` | hash equal to the control |
| G2 T = 1 identity | per-task text hashes of every arm of a seed | all equal; `spec_sampling` `steps`, `proposed`, `accepted` deltas equal |
| G3 the arm ran | `/metrics` deltas per arm | `decode_fuse_<group>_launches` / `decode_fuse_steps` within 10 % of the table above for each armed group, 0 for the others; `decode_fuse_declined_capture` = 0; `declined_grid` and `declined_path` recorded |
| G4 faults | Xid before and after, fatal-line grep, `hop_fusion_timeouts` | unchanged, none, 0 |

Per group, each lever arm against the average of the seed's two controls:

| Outcome | Decision |
|---|---|
| A group −0.1 ms per step or better at both seeds, G1–G4 pass, step 3 flat or better | Promote that group (`WW_DECODE_FUSE` lists every promoted group): `deploy/profiles/tp2-prefill.yml`, `production.env`, CHANGELOG, ledger |
| `all` −0.1 ms or better at both seeds while a single group is below the bar | Promote the groups whose arms are at −0.05 or better at both seeds together, provided `all` minus the excluded ones is still −0.1 (judged from the arms; no new run) |
| A group between −0.05 and −0.1 ms | Keep it default-off; record; reopen with step 9 (optimistic dispatch), which removes the per-layer route wait that caps fusion (`PGR`) |
| A group worse than +0.05 ms at either seed | Reject it; record the reopen trigger (a trace showing its launches on the critical path) |
| Any identity gate fails | Defect: stop, keep off, debug against the step-1 tests |
