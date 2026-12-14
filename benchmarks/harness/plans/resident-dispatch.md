# Resident dispatch (`WW_RESIDENT_DISPATCH`): GPU tests and held bracket (plan, 2026-12-13)

**Status: built, not run** (branch `feature/resident-dispatch`, [note](../../../docs/notes/resident-dispatch-2026-12-13.md)). **2026-12-13: run in [session AD](../../reports/session-ad-20261213.md): steps 1–2 and 4 (guards warm on the bracket boot) run, step 3 (miss-heavy) dropped; gates 1–4 pass; rejected at +3.88 / +4.07 ms per planning step (C6 404k +34 ms, C1 404k +7.5 ms), ~1.0–1.2 ms per host-served route.**
GPU plan for step 9 of the [round-2 plan](planning-gap-round2.md): prove the dispatched decode MoE layer bit-exact on the
GPU, measure what its upper-bound grid and its PCIe-read misses cost, then measure it on one held engine with runtime
flips, alone and on top of the fusion groups. Nothing here has used a GPU.

| Arm | Flags (runtime, idle-only) | Modelled ms per planning C1 T = 1 step (NT2 replay, `GPU_SCALE` 0.825 / 0.92) |
|---|---|---|
| `C` | production (both unset) | — |
| `D` | `WW_RESIDENT_DISPATCH=1` | −0.31 / −0.48 at no device cost; −0.25 / −0.40 at 2 µs per expert projection |
| `F` | `WW_DECODE_FUSE=prep,hop,entry` | −0.79 / −0.40 ([note §8](../../../docs/notes/planning-gap-round2-2026-12-13.md#8-built-the-exact-launch-fusion-groups-2026-12-13)) |
| `DF` | both | −1.49 / −1.23 at no device cost; −1.38 / −1.09 at 2 µs (`DF` − `F`: −0.70 / −0.83, −0.59 / −0.69) |

The model keeps the miss copies as they are; a miss read over PCIe can cost +0 to +95 µs more per miss layer than
today's copy (estimate, [note §5.2](../../../docs/notes/resident-dispatch-2026-12-13.md#52-misses-read-over-pcie)),
which the miss-heavy step measures.

| Step | What | GPU time |
|---:|---|---:|
| 0 | Image from the branch (or `main` after the merge): `deploy/build-image.sh host` | CPU, ~15 min |
| 1 | GPU tests: kernels (the unified-addressing premise first), the padding cost, end-to-end identity with forced misses | ~45 min |
| 2 | Held bracket, planning C1 T = 1 at two seeds: `W C D F DF C` and the reverse | ~2 h 20 min |
| 3 | Miss-heavy arms on the same engine: a coding phase, then planning half A, `C` and `D`, both seeds | ~45 min |
| 4 | Guards: C6 404k (`c6`) and C1 404k (`c1`) arms `C D C`, one cold boot | ~1 h |
| 5 | Read, decide, record | CPU |

**Constraints:** as in the [round-2 plan](planning-gap-round2.md): one GPU job at a time, `env -u SHELLOPTS`, every
command < 10 min (long runs in the background, polls ≤ 60 s), seed bases 1000 and 20261210 (one sample each), the
harness identity pins `WW_PREFIX_TURN_STEPS=0` and `WW_THINK_STYLE=none`, `WW_PDL=1` stays on in every arm
(production), a new Xid or fatal line stops the session, production restored by the exit trap. Both flags are
flipped between runs only (the dispatch flag is idle-only).

## Step 1: GPU tests (~45 min)

Production stopped (`tools/ww down`). Commands in [`tools/test_gpu.sh`](../../../tools/test_gpu.sh), section
"Resident dispatch":

| Test | What | Pass |
|---|---|---|
| `cuda_resident_dispatch_kernels` (no checkpoint; one GPU, the gather part both) | the cold-plan allocator's memory mapped at its host address on every device; the expert pass with cold-served experts against an all-VRAM pass on the same bytes (1 / 3 / 8 tokens, parity −1 / 0, plain and packed decode, PDL off / on); counts and report; the left-out branch; the P2P gather against the copy + scatter | every output bit equal; counts and report exact; left-out slots untouched; gather equal |
| `cuda_resident_dispatch_padding_cost` (one GPU) | padded against fitted grid, 1–9 tokens, parity −1 and 0 | prints µs per pass; both grids write the same bits |
| `cuda_resident_dispatch_identity` (checkpoint, both GPUs, production.env's `WW_*` plus the cold plan) | ~2k and ~34k prompts; arms off / on / on with forced misses / off with forced misses / on with every fusion group / off; ≥ 200 decode steps | tokens and target attention snapshot equal to the first arm; dispatched layers > 0 exactly in the "on" arms; host-served routes and promotions > 0 in the forced-miss "on" arm; 0 unserved routes |

- **The mapping check fails:** stop. The miss path needs a device-readable cold plan (`ds_cold_alloc` with
  `cudaHostAllocMapped`, a separate change).
- **Padding cost:** the difference at 3 tokens, parity 0 (planning C1's shape: ~8 jobs of ~20 per device) is the
  replay's `R_EXPERT_US` × 2 (two projections per pass). Above 4 µs per pass: stop before step 2 and re-plan (the
  modelled gain falls below the bar; the device-side launcher of note §5.1 comes first).
- **Any identity failure:** the lever is a defect; stop and debug against the kernel test.
- **Then a 10-minute C6 stress (review gate, before step 2):** one boot with `WW_RESIDENT_DISPATCH=1`, six concurrent
  long-context agents, the cache forced to evict (a smaller `WW_MOE_CACHE_GIB`, or the test's forced-miss eviction
  every few steps), the flag flipped off and on at two idle points. Pass: `resident_dispatch_unserved_routes` 0,
  `resident_dispatch_promotions` and `miss_routes` > 0, no "missing LRU slot" or Xid line, `expert_cache` resident
  bytes flat after the waves ([review](../../../docs/notes/resident-dispatch-2026-12-13-review.md)).

## Step 2: held bracket (~2 h 20 min)

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=c1,plan1 RESTORE=always \
  BOOT_ENV="WW_PREFIX_TURN_STEPS=1" WW_BENCH_OUT=<out> \
  setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
  C A:WW_RESIDENT_DISPATCH=1 C > <session>/R.out 2>&1 < /dev/null &
```

Then a session `hold.sh` patterned on [session U's](../../results/agents/session-u-20261213/hold.sh) on the held
engine: flip with `python3 -I benchmarks/harness/warm_bracket.py flip --base $B '<spec>'`, read `/admin/flags` back
after each flip, `/metrics` before and after each run, `touch <out>/RELEASE` at the end.

| Arm | Flip spec |
|---|---|
| `C` | `C` |
| `D` | `D:WW_RESIDENT_DISPATCH=1` |
| `F` | `F:WW_DECODE_FUSE=prep,hop,entry` |
| `DF` | `DF:WW_RESIDENT_DISPATCH=1,WW_DECODE_FUSE=prep,hop,entry` |

Per seed: a discarded warm-up pass `W` (control), then the arms in order, halves A
(`plan-configurator-state,plan-rust-async`) and B (`plan-fastapi-review,plan-dashboard-spec`) each, `--temperature 1
--seed-base <seed>`:

| Seed | Order |
|---|---|
| 1000 | `W C D F DF C` |
| 20261210 | `W C DF F D C` |

~6.5 min per arm (session U), 10 arms + 2 warm-ups ≈ 1 h 20 min, plus the boot, the prime and the harness arms.
If the fusion groups' own bracket ([decode-fuse plan](decode-fuse.md)) has already promoted some groups, `C` and `D`
carry them and `F` / `DF` add only the rest.

**Read per arm** (halves A + B combined, as `u_table.py` of session U): decode tok/s, tokens per step, step ms;
`/metrics` deltas of `decode_moe.resident_dispatch_layers` (per step: 40 per target forward), `_miss_layers`,
`_miss_routes`, `_promotions`, `_declined_*`, `expert_cache.hits` / `misses` (fills), `step_time_ms`.

## Step 3: miss-heavy arms (~45 min)

The planning arms of step 2 run with a warm LFU (5.8–6.5 misses per step, session AA). After a coding phase the LFU
holds coding experts and the first planning task misses more. On the held engine, per seed:

| # | Run | Arm |
|---:|---|---|
| 1 | `app_build.py --tasks <one coding task> --history 40000` (greedy, ~3 min) | `C` |
| 2 | planning half A at T = 1 | `C` |
| 3 | the same coding task | `C` |
| 4 | planning half A at T = 1 | `D` |

Compare 2 and 4 (same text by the identity gate): step ms, misses per step (`expert_cache.misses`), host-served
routes per step. Seed 20261210 repeats 1–4 with `D` first.

## Step 4: guards (~1 h)

One cold boot, harness arms on the 404k fixtures:

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 PRIME=cold PHASES=c6,c1 RESTORE=always WW_BENCH_OUT=<out> \
  setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
  C D:WW_RESIDENT_DISPATCH=1 C > <session>/G.out 2>&1 < /dev/null &
```

F2b lost +2.0 ms at 404k because the read-back was already hidden there; this path has no wait at all, but it pays
the padded grid (C6: ~44 rows, a bound of ~264 jobs per device) and reads misses over PCIe.

## Step 5: gates and decision

| Gate | Check | Pass |
|---|---|---|
| G1 greedy identity | harness arms `C A C`, `plan1`; step 4's `c6` / `c1` digests | hash equal to the control |
| G2 T = 1 identity | per-task text hashes of every arm of a seed | all equal; `spec_sampling` `steps`, `proposed`, `accepted` deltas equal |
| G3 the arm ran | `/metrics` deltas | `resident_dispatch_layers` per target step 40 (± declines) in `D` / `DF`, 0 in `C` / `F`; `_unserved_routes` 0; `_declined_*` recorded |
| G4 faults | Xid before and after, fatal-line grep, `hop_fusion_timeouts` | unchanged, none, 0 |
| G5 fills | `expert_cache.misses` per step, `D` against `C` | ≤ × 1.05 (the round-2 gate; promotions land a few layers later than today's uploads) |

| Outcome | Decision |
|---|---|
| `D` −0.15 ms per step or better at both seeds against the seed's control average, G1–G5 pass, step 3's `D` not worse than its `C` by more than 0.1 ms, step 4 within the noise band (C6 aggregate ±2 %, C1 404k step +0.1 ms at most) | Promote `WW_RESIDENT_DISPATCH=1`: `deploy/profiles/tp2-prefill.yml`, `production.env`, CHANGELOG, ledger; make the flag not idle-only |
| `DF` − `F` −0.15 ms or better at both seeds while `D` alone is below the bar | Promote together with the fusion groups (`F` must pass its own plan) |
| −0.05 to −0.15 ms | Keep default off; record; reopen after the device-side launcher (padding) or a measured miss cost |
| Worse than +0.05 ms at either seed, or a guard fails | Reject; record the cause (padding, misses, host lead) and the reopen trigger |
| Any identity gate fails | Defect: stop, keep off, debug against the step-1 tests |

## Time budget

| Step | GPU time | Boots |
|---|---:|---:|
| 1 | ~45 min | — (test binary) |
| 2 + 3 | ~3 h | 1 |
| 4 | ~1 h | 1 |
