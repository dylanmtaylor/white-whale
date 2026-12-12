# Programmatic dependent launch on the decode chains: probe, identity and warm bracket (plan, 2026-12-12)

**Status: promoted in session U (2026-12-12), [note §11](../../../docs/notes/pdl-decode-2026-12-12.md#11-measured-promotion-bracket-session-u-2026-12-12): planning T = 1 +1.83 to +1.91 % against the control average at both seeds on identical text; `WW_PDL=1` in production on `white-whale:e2b992d`.** Before it: lean build run in session T (2026-12-12), [note §10](../../../docs/notes/pdl-decode-2026-12-12.md#10-measured-lean-build-session-t-2026-12-12): L1 passes (flag-off cost gone), L2 identity passes (racecheck not completed: memory guard), L3 speed gate fails narrowly (+2.24 / +1.27 % against the two controls); merged into `main` default-off afterwards (2026-12-13, L4, with `mix_update`'s early trigger, review F2). Session U decides promotion with a second seed on that build.** Before it: run in session R (2026-12-12), [note §8](../../../docs/notes/pdl-decode-2026-12-12.md#8-measured-session-r-2026-12-12): step 2 fails (flag-off cost), steps 0, 1 (identity) and 3 pass; racecheck not run. Lean build ready on `feature/pdl-lean` ([note §9](../../../docs/notes/pdl-decode-2026-12-12.md#9-lean-flag-off-path-2026-12-12)): run the section "Lean build (session S)" below next.** GPU plan for the [PDL note](../../../docs/notes/pdl-decode-2026-12-12.md): settle whether the driver
honours the attribute on the engine's legacy decode stream, prove `WW_PDL` exact, then measure it on one held engine
with runtime flips. Image built from `feature/pdl-decode` (or a later `main` with it merged). Nothing here has used a
GPU.

| Step | What | GPU time |
|---:|---|---:|
| 0 | Probe `cuda_pdl_probe` (one GPU): honoured on the legacy stream? | ~5 min |
| 1 | Identity `cuda_pdl_decode_identity` (arms 0 / 1 / check / 0), then the racecheck recipe | ~35 min + ≤ 45 min |
| 2 | Default-path guard: the new image at `WW_PDL=0` against the production image | ~45 min |
| 3 | Held warm bracket, runtime flips `C` / `P` (`WW_PDL=1`): guards, `plan1`, planning T = 1 at two seeds, mixed | ~2 h |
| 4 | Read, decide, record | CPU |

**Constraints:** as in the [planning-gap round](planning-gap-round.md): one GPU job at a time, `env -u SHELLOPTS`, every
command < 10 min (long runs in the background, polls ≤ 60 s), two samples per T = 1 measurement at seed bases 1000 and
20261210, the harness identity pins `WW_PREFIX_TURN_STEPS=0` and `WW_THINK_STYLE=none`, a new Xid or fatal line stops
the session, production restored by the exit trap.

## Step 0: is the attribute honoured on the legacy stream? (~5 min)

Production stopped (`tools/ww down`), then the probe command in [`tools/test_gpu.sh`](../../../tools/test_gpu.sh) (PDL
section): `cuda_pdl_probe`, `--nocapture`.

| Result | Verdict |
|---|---|
| Non-blocking stream not honoured (the test fails) | Stop: the driver or the build does not support PDL here |
| Legacy stream honoured (`secondary entry … before the primary's end`) | Go: steps 1–4 |
| Legacy stream NOT honoured | `WW_PDL=1` is inert in production (`ds_stream()` is the legacy stream). Run step 1 anyway (identity of the check arm still exercises the waits on the HC side stream, which is a created stream), skip step 3, and record the reopen condition: a per-thread or created decode stream, which changes the legacy-stream implicit synchronization and needs its own audit (C1 note stage 1a, +3 days) |

## Step 1: identity and racecheck (~35 min + ≤ 45 min)

The identity command in [`tools/test_gpu.sh`](../../../tools/test_gpu.sh) (PDL section: production.env's `WW_*`
settings without the container paths, filter `cuda_pdl_decode_identity`, `--nocapture`).

| Gate | Pass |
|---|---|
| Tokens and target attention snapshot, every arm against the first `0` arm, ~2k and ~34k prompts | equal |
| Decode steps per arm | ≥ 200 |
| PDL launches per arm (printed) | > 0 in the `1` and `check` arms, 0 in the `0` arms |
| `pdl_refused` (`/metrics` is not served in the test; the printed launch count stands in) | launches in the `1` arm ≈ the `check` arm |
| Xid before / after | unchanged |

Then the racecheck recipe of the same section (`WW_TEST_PDL_RACECHECK=1`, a few check-mode steps of the short prompt,
converted kernels only). Gate: 0 hazards reported. Budget 45 min; if the model load under the sanitizer exceeds it,
record the time and skip (the ledger already lists full-model racecheck as infeasible above 20 min per arm).

A failure stops the plan: record the first differing token, the arm and the log line in the ledger.

## Step 2: the default path on the new image (~45 min)

Every converted kernel now runs `griddepcontrol.wait` (a no-op without the attribute), a `__constant__` load at entry
and `launch_dependents` at exit, even at `WW_PDL=0`. Cold boots, A/B/A on images, production flags:

```bash
WW_IMAGE=white-whale:<production sha> STOP_PRODUCTION=1 PRIME=cold PHASES=c1,plan1 \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C
WW_IMAGE=white-whale:<pdl sha> STOP_PRODUCTION=1 PRIME=cold PHASES=c1,plan1 \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C
```

Gate: `plan1` hash `2bb91304ddcd` on both; C1 404k step within the control spread (±0.1 ms). A regression here is a
cost of the build, not of the flag: fix it (e.g. drop the trigger or the check-mode constant) before step 3.

## Step 3: held warm bracket (~2 h)

**Boot and guards** (production flags; `C` = the boot value `WW_PDL` unset, `P` = `WW_PDL=1` at runtime):

```bash
WW_IMAGE=white-whale:<pdl sha> STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=c6,c1,25k,plan1,needle \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C P:WW_PDL=1 C P:WW_PDL=1
```

- After each arm keep `/metrics` `pdl_mode`, `pdl_steps`, `pdl_launches`, `pdl_launches_last_step`, `pdl_refused`
  (absent until the first `P` arm).
- `plan1` is the greedy planning identity (`2bb91304ddcd`, turn steps pinned off) in every arm.

**Then planning T = 1 on the held engine** (halves A and B at both seeds, arms C, P, C per seed; flips through
`python3 -I benchmarks/harness/warm_bracket.py flip --base $B '<spec>'`, read `/admin/flags` back after each):

| # | Runs | Approx. min |
|---:|---|---:|
| 1–6 | Seed 1000: C, P, C, each halves A and B | 6 × 3–5 |
| 7–12 | Seed 20261210: C, P, C, each halves A and B | 6 × 4–6 |
| 13 | Mixed prefill + decode, arms C and P (`python3 tools/mixed_prefill_decode.py --seed <fresh> --waves 3`) | 2 × 5 |
| 14 | `touch <out>/RELEASE`: report and restore | 2 |

The first pass of a text after a hold starts is 0.2–0.5 ms slow (session M): open each seed with a control.

## Step 4: gates and decision

| Gate | Measure | Pass |
|---|---|---|
| G1 identity | `plan1` hash in every arm = `prime-plan1` = `2bb91304ddcd`; the r82 digests in `c6`, `c1`, `25k`, `needle` | every hash equal |
| G2 speed | planning C1 T = 1 step ms and tok/s, P against both neighbouring C arms, both seeds | **≤ −0.2 ms per step, or ≥ +1.5 % tok/s, at both seeds** |
| G3 guards | C1 404k step, C6 404k forward, 25k C6, needle 2/2, mixed decoders and cold TTFT | C1 ≤ C spread + 0.1 ms; C6 ≤ +0.5 ms; 25k ±1 %; mixed decoders ±2 %, cold TTFT ≤ +5 % |
| G4 faults | Xid before and after, fatal-line grep, `pdl_refused` | unchanged, none, 0 |

**Decision:**

| Result | Verdict |
|---|---|
| G1–G4 pass | Promote `WW_PDL=1` (`deploy/profiles/tp2-prefill.yml`, CHANGELOG, ledger), then the stage-2 scope of the note (§6: attention core, expert pass) |
| G2 between −0.1 and −0.2 ms at both seeds, guards flat | Keep default off; extend the scope (note §6) and re-measure the larger set |
| G2 > −0.1 ms at both seeds | Close the launch lever at planning; record with the probe result and the per-step launch count |
| G1 or G4 fails | Reject; record the arm and the first difference |

## Lean build (session S)

Added 2026-12-12 after session R. The lean build is `feature/pdl-lean`
([note §9](../../../docs/notes/pdl-decode-2026-12-12.md#9-lean-flag-off-path-2026-12-12)): each converted kernel has
two instantiations, picked at launch, and the plain ones are SASS byte-identical to `main` (`tools/sass_diff.py`).
`WW_PDL=check` exists only in `pdl-check` builds. Run the steps in this order; a failed gate stops the sequence.

| Step | What | GPU time |
|---:|---|---:|
| L0 | CPU, before GPU time: `python3 tools/sass_diff.py --base origin/main` exits 0 on the commit the image is built from | – |
| L1 | Step 2 again: the lean image at `WW_PDL` unset against the production image | ~60 min |
| L2 | Identity, then racecheck, on a `pdl-check` build | ~35 min + ≤ 45 min |
| L3 | Short bracket, one seed: `C P C` on the held lean image | ~60 min |
| L4 | Merge and promote, or record | CPU |

**L1, flag-off guard.** Build the image without `pdl-check` (`deploy/build-image.sh host` never sets it). Run cold
boots A/B/A: production, lean, production.

```bash
for img in white-whale:<production sha> white-whale:<lean sha> white-whale:<production sha>; do
  WW_IMAGE=$img STOP_PRODUCTION=1 PRIME=cold PHASES=c6,c1,25k,plan1 \
    env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C
done
```

| Gate | Pass |
|---|---|
| `plan1` hash | `2bb91304ddcd` on all three |
| C1 404k step, C6 404k forward, 25k C6 tok/s, `plan1` tok/s | lean within ±0.3 % of the mean of the two production arms, on each |

Outside ±0.3 % while the SASS check passes: the cost is host-side (`ww_launch`'s per-launch preload check and
selection). Record it and stop before L2.

**L2, identity and racecheck.** Use `tools/test_gpu.sh --pdl-check` (the check arm needs the feature): the identity
command of the PDL section, then the racecheck recipe with a test binary built with `pdl-check`. Gates as in step 1
(tokens and snapshots equal in 0 / 1 / check / 0, PDL launches > 0 exactly in the PDL arms, 0 hazards).

**L3, short bracket.** Hold the lean image (`HOLD=1`, phases `c1,plan1`), arms `C P:WW_PDL=1 C`. Then planning
C1 T = 1 at seed 1000 only, halves A and B, arms C, P, C, opening with a control.

| Gate | Pass |
|---|---|
| Hashes | `plan1` `2bb91304ddcd` in every arm |
| Speed | planning T = 1, P against both neighbouring C arms: **≥ +1.5 % tok/s** |
| Guards | C1 404k ≤ C spread + 0.1 ms; `pdl_refused` 0; Xid unchanged |

**L4, decision.**

| Result | Verdict |
|---|---|
| L1–L3 pass | Merge `feature/pdl-lean` into `main` and promote `WW_PDL=1` in `deploy/profiles/tp2-prefill.yml` (CHANGELOG, ledger, workstation) |
| L1 passes, L3 below +1.5 % | Merge with the default off (it now costs nothing) and record the gain |
| L1 fails | Do not merge; record the cost and its source |

## Records

- A report in `benchmarks/reports/`, raw data under `benchmarks/results/agents/<session>/`, a ledger entry and the
  open-item line "PDL on the decode chains".
- The note gets a dated measurement section (never a rewrite).
