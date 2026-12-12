# Programmatic dependent launch on the decode chains: probe, identity and warm bracket (plan, 2026-12-12)

**Status: run in session R (2026-12-12), [note §8](../../../docs/notes/pdl-decode-2026-12-12.md#8-measured-session-r-2026-12-12): step 2 fails (flag-off cost), steps 0, 1 (identity) and 3 pass; racecheck not run.** GPU plan for the [PDL note](../../../docs/notes/pdl-decode-2026-12-12.md): settle whether the driver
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

## Records

- A report in `benchmarks/reports/`, raw data under `benchmarks/results/agents/<session>/`, a ledger entry and the
  open-item line "PDL on the decode chains".
- The note gets a dated measurement section (never a rewrite).
