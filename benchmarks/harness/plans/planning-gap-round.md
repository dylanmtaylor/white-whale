# Planning-gap round: trace, lookup arms, then the ranked levers (plan, 2026-12-12)

**Status: steps 1 and 2 run in [session O](../../reports/session-o-20261212.md) (2026-12-12): the T = 1 trace re-targets step 3 to a split `spec_verify_rows`; no lookup arm promoted. Step 3 run in [session Q](../../reports/session-q-20261212.md) (2026-12-12): `WW_SPEC_VERIFY_SPLIT=64` promoted, the device feed not; steps 6 (balance) measured, not promoted, and 7 (graphs) killed in the same session. Steps 4, 5, 8, 9 not run.** GPU plan for the [planning-gap ledger](../../../docs/notes/planning-gap-ledger-2026-12-12.md):
planning C1 T = 1, vLLM 188.0 against White Whale 161.8 tok/s (session H P). Nothing here has used a GPU.

**Order.**

1. Step 1: one nsys capture of a production solo planning T = 1 step, to confirm the decomposition (≤ 20 min).
2. Step 2: runtime-only lookup arms on one held boot (~1.5 h). Step 2b (optional): the released head at the
   production gate (~45 min).
3. Steps 3–9: the engineering items in rank order, each with its own build, gates and kill rule.

**Constraints (every step).**

| Rule | Detail |
|---|---|
| One GPU job at a time | `WW_GPU_LOCK`; never beside a CPU build (oomd, 2026-12-09) |
| Scripts | `env -u SHELLOPTS bash …` |
| Command length | Every command < 10 min. Planning T = 1 runs are half sets: half A = `plan-configurator-state,plan-rust-async`, half B = `plan-fastapi-review,plan-dashboard-spec` (3–6 min each, session M) |
| Samples | Two per T = 1 measurement: seed bases 1000 and 20261210, each = halves A + B. A/B/A brackets on identical text (the first pass of a text after a hold starts is 0.2–0.5 ms slow: discard it or open with a control, session M) |
| Identity pins | The harness pins `WW_PREFIX_TURN_STEPS=0` and `WW_THINK_STYLE=none`. References: planning greedy `2bb91304ddcd` (full set) or per task `bd69ad3e1899` / `2c10e19dcca4` (half A); the r82 digests through `warm_bracket.sh` |
| Faults | A new Xid, a fatal line or a greedy hash difference stops the session. Production is restored by the driver's exit trap (`tools/ww up`); check it is healthy at the end |
| Image | Production `white-whale:a4421c3` unless a step builds a new one |

## Step 1: trace the production T = 1 step (≤ 20 min)

**Why.** The decomposition in the ledger comes from greedy `cap:2` / `cap:7` captures. The production T = 1 step
adds the sampling path (~0.9 ms), which no capture has seen. Ranks 1 and 5 depend on it.

**Command** (verify_rows mode `n` with `NSYS_APP_ARGS`, added on this branch):

```bash
WW_IMAGE=white-whale:a4421c3 STOP_PRODUCTION=1 ARMS="NT=prod@n" \
  NSYS_APP_ARGS="--temperature 1 --seed-base 1000" NSYS_AFTER_TOKENS=3000 NSYS_DUR=4 \
  env -u SHELLOPTS bash benchmarks/harness/verify_rows.sh
```

- Boot ~80 s, the 40k history prefill, 3,000 tokens of decode, a 4 s capture, then restore: ~12–15 min.
- The driver exports the SQLite and runs `nsys_families.py`. Production is restored at exit.

**Analysis (CPU, after the restore; each < 2 min):**

```bash
S=<session dir>/NT.sqlite; A=benchmarks/harness/analysis
python3 $A/nsys_idle_ledger.py $S --pairs > NT.ledger.txt
python3 $A/nsys_launch_ledger.py $S > NT.launch.txt
python3 $A/nsys_drafter.py $S > NT.drafter.txt
python3 $A/nsys_overlap.py $S > NT.overlap.txt
python3 $A/nsys_host_replay.py $S --scenario untraced GPU_SCALE=0.97      # adjust until untraced = 17.07-17.25 ms
python3 $A/nsys_host_replay.py $S GPU_SCALE=<calibrated> > NT.replay.txt
```

**Read and decide:**

| Check | Expected (ledger) | Decision |
|---|---|---|
| D1: host lead (`res_wait` < 10 µs share of layer-steps) and `free` Δ | ≥ 60 %, ≤ −0.7 ms | Holds: ranks 2, 3, 5 stay. Fails (GPU-bound at T = 1): rank 5 parked, ranks 2–3 re-sized from this replay |
| D2: sampling path on the critical path: `markov_sample*` kernels + `ds4_spec_verify` + `ds4_split_gather` + the extra id read-back wait | 0.3–0.6 ms | ≥ 0.4 ms: build rank 1. < 0.25 ms: drop rank 1 and record where the 0.9 ms goes |
| D3: `flag wait (res_launch)` on the path | ~0.5 ms | ≥ 0.3 ms: rank 4 study goes ahead |
| D4: drafter window and tail | ~1.7 ms window, GPU-bound | Re-size rank 7 |

Kernel names for D2 come from `native/sample.cu` (`ds4_markov_sample_batch` launches, `ds4_spec_verify`) and
`ds4_split_gather`; confirm them with `nsys_families.py`'s "other" list before summing.

## Step 2: lookup arms, runtime only (~1.5 h)

**Why.** Ledger §5: lookup rounds are 0.3–0.5 % of planning T = 1 rounds; modelled effect ±0.6 %. The three knobs
are runtime flags (session J); a change applies from the next admitted request, i.e. from the next `app_build.py`
request.

**Boot and hold** (production flags, prime as health check):

```bash
WW_IMAGE=white-whale:a4421c3 STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=needle \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C
```

**Arms** (flip with `python3 -I benchmarks/harness/warm_bracket.py flip --base $B '<spec>'`; read back
`/admin/flags` after each flip):

| Arm | Flip spec | Hypothesis |
|---|---|---|
| C | `C` (reset to boot values) | control |
| L0 | `L0:WW_PROMPT_LOOKUP=0,WW_OUTPUT_LOOKUP=0` | No lookup: learned rounds take the easy positions |
| LO | `LO:WW_OUTPUT_LOOKUP=0` | Prompt lookup only (separates the two sources) |

**Runs** (a session script beside the raw files, patterned on session M's `hold_runs.sh`: `/metrics` before and
after each run, Xid after each run, RELEASE on any failure):

| # | Runs | Approx. min |
|---:|---|---:|
| 1 | L0: greedy half A (identity: `bd69ad3e1899` / `2c10e19dcca4`) | 4 |
| 2–9 | Seed 1000: C, L0, LO, C, each halves A and B at T = 1 | 8 × 3–5 |
| 10–17 | Seed 20261210: C, L0, LO, C, each halves A and B at T = 1 | 8 × 4–6 |
| 18 | `touch <out>/RELEASE`: report and restore | 2 |

**Read per run:** lookup rounds, proposed and accepted (server log `speculative source=` lines; the session's
`lookup_log.py`), tokens per step, rows per step, step ms, tok/s.

**Decision.**

| Result | Verdict |
|---|---|
| L0 ≥ +1.0 % tok/s against both neighbouring controls at both seeds | Candidate for a content-scoped policy only. Next: guards on the default set (T = 1, seed 20261210) and 25k C6 with L0; a global switch is out (25k: −17 % without prompt lookup) |
| L0 within ±1 % | Close: lookup is net-neutral on planning prose. Record in the ledger |
| L0 ≤ −1 % | Close: lookup is a net win on planning prose |

No T = 1 identity gate: lookup on or off changes the sampled text by design.

**Step 2b (optional, one cold boot, ~45 min): the released head at the production gate.** Only if the head-switch
question is reopened (ledger §6).

```bash
WW_IMAGE=white-whale:a4421c3 STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=needle \
  BOOT_ENV="WW_DRAFTER=released" env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C
```

Then planning T = 1 halves A + B at both seeds, the default set T = 1 at seed 20261210, and greedy half A (identity).
Compare with step 2's C runs (another boot: read differences under 2 % as noise). Reopen the head switch only if
released ≥ +2 % on planning at both seeds.

## Steps 3–9: engineering items in rank order

Each item is built as a dispatch-only, runtime-switchable flag where possible ([CONTRIBUTING](../../../CONTRIBUTING.md)),
so its bracket is a held warm bracket. Every build gets its CPU tests and, where kernels change, a GPU identity test
before the bracket.

**Common gates (every item):**

| Gate | Command | Pass |
|---|---|---|
| G1 identity, greedy | `warm_bracket.sh` phase `plan1` per arm (hash `bd69ad3e1899`), and the r82 digests in `c6`, `c1`, `25k`, `needle` | Every hash equal |
| G2 speed, planning T = 1 | Held boot, halves A + B at seeds 1000 and 20261210, order C X C per seed | The item's bar against **both** neighbouring controls at **both** seeds |
| G3 slope (row-dependent items) | `plan1` greedy with `S2@plan1:WW_CONFIDENCE_POLICY_SOLO=cap:2` and `S7@plan1:…=cap:7` flips, controls and arm | Slope not worse than control + 0.03 ms per row |
| G4 guards | `PHASES=c6,c1,25k,needle` in the same bracket | C1 404k step ≤ control spread + 0.1 ms; C6 404k forward ≤ +0.5 ms; 25k C6 within ±1 %; needle 2/2 |
| G5 faults | Xid before and after, fatal-line grep, no `class=out_of_memory` | Unchanged, none |

**Bracket command (runtime-flag items):**

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=c6,c1,25k,plan1,needle \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C X1:<FLAG>=1 C X2:<FLAG>=1 C
```

Then the T = 1 halves on the held engine as in step 2 (arms C, X, C per seed).

| Step | Item (ledger rank) | Modelled | Effort | Item gate (G2 bar) | Kill rule | Notes |
|---:|---|---:|---|---|---|---|
| 3 | Sampling-path diet (1): device-resident sampled ids, one launch per position triple, split verify | −0.3 to −0.6 ms (T = 1 only) | 4–7 d | −0.25 ms step at both seeds | < −0.15 ms at either seed; or step 1 D2 < 0.25 ms (not built) | T = 1 identity: with the split verify off, seeded T = 1 per-task hashes equal the flag-off run (same draws). With it on: hashes equal, or the spec-sampling distribution gate (χ², `spec_sampling_kernels`) plus GSM8K-200 T = 1 within 1 point |
| 4 | Async in-layer copies (2), `S` | −0.15 ms | 2–3 d | −0.08 ms on `plan1` and on T = 1 | < −0.05 ms | Bit-exact; C1 404k expected −0.10 |
| 5 | PDL on dense, hop and MoE chains (3) | −0.24 to −0.47 ms | 5–9 d | −0.2 ms on `plan1`, −0.15 at T = 1 | GPU probe first (½ day): if the attribute has no effect on the legacy NULL stream, stop and cost a stream migration separately | Bit-exact by construction; `griddepcontrol.wait` before the first dependent read ([C1 launch removal §2c](../../../docs/notes/c1-launch-removal-2026-12-08.md)) |
| 6 | EP expert balance at decode (4) | −0.2 to −0.4 ms (C3 −0.3 to −0.5) | 3–5 d + study | −0.15 ms on `plan1` and −0.3 ms per C3 step (planning C3 H1 greedy, `c3-runtime-bracket.md` controls) | Flag waits (`res_launch`) on the path fall < 30 % in a trace | Placement is likely boot-only: cold boots C / X / C with `PRIME=warm` on one tier; check the collect summation order for exactness |
| 7 | Decode graphs at planning (5): F9 stage B/C revived, then the expert pass | `A` −0.31 to −0.38; `AB` −0.32 to −0.60 ms | 10–12 d + 8–12 d | `A`: −0.25 ms on top of PDL on `plan1` | Before building: a fresh replay of the step-1 capture with PDL in force shows `A` < −0.25 ms; after: < −0.15 ms measured | 2026-12-12: `WW_DECODE_GRAPH` is now runtime-switchable between 0 and the boot mode, and a flag change recaptures (`feature/decode-graphs-50k`). Measure first with the same-boot bracket of the [decode-graph plan](decode-graph-50k.md); build L2 only on its go ([note §5](../../../docs/notes/decode-graph-50k-2026-12-12.md#5-recommendation-kill-rule-and-gpu-plan)) |
| 8 | Cheaper launches (6), `E` | −0.20 ms | 3–5 d | −0.1 ms on `plan1` | < −0.05 ms | Bit-exact |
| 9 | Drafter kernels (7): fused `markov_parts`; then the drafter dense split | −0.1; −0.2 to −0.3 ms | 2 d; 5–8 d | −0.07; −0.15 ms on `plan1` | Below half the bar | The split must keep the split-K partition count of the full matrix (R4-6 §0.2) to stay bit-exact |

### Step 3 as built: `WW_SPEC_VERIFY_SPLIT` and `WW_SPEC_SAMPLING_DEVICE` (2026-12-12, branch `feature/sampling-diet`)

What was built, why it is exact, and why the per-half verification was not:
[ledger §10](../../../docs/notes/planning-gap-ledger-2026-12-12.md#10-built-the-split-verification-and-device-resident-draft-ids-2026-12-12).
Both flags are runtime-switchable and bit-identical by construction (same draws, same verification arithmetic), so
the T = 1 gate is **identity**, not a distribution gate. Modelled: split −0.5 to −0.58 ms per sampled step, feed
−0.03 to −0.08 ms. One held boot.

1. **GPU tests first** (serving profile stopped; ~15 min):

   ```bash
   env -u SHELLOPTS bash tools/test_gpu.sh spec_verify_split_kernel -- --nocapture
   env -u SHELLOPTS bash tools/test_gpu.sh spec_sampling_device_kernels -- --nocapture
   # then the checkpoint test cuda_spec_sampling_verify_split_matches with the production decode path (command in
   # tools/test_gpu.sh, "Split verification and device feed"); it fails on the first step whose tokens differ
   ```

   Pass: all three green (0 rows differ; every arm's per-step tokens and counters equal the control's). A difference
   stops the step (no bracket).
2. **Image:** `deploy/build-image.sh host` from the branch; production stays on `white-whale:a4421c3`.
3. **Warm bracket** (greedy identity and guards; both flags act only on sampled sessions, so these arms must be flat
   and hash-identical):

   ```bash
   WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=c6,c1,25k,plan1,needle \
     env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C X1:WW_SPEC_VERIFY_SPLIT=32,WW_SPEC_SAMPLING_DEVICE=1 C
   ```

4. **Planning T = 1 on the held engine**, `/metrics` before and after each run:

   | # | Runs | Flip specs | Approx. min |
   |---:|---|---|---:|
   | 1 | Seed 1000, half A: C, S16, S32, S64, C | `S16:WW_SPEC_VERIFY_SPLIT=16` (then 32, 64), `C` | 5 × 3–5 |
   | 2 | Seed 1000, halves A + B: C, S, SF, C (S = the best N of run 1; SF = S + `WW_SPEC_SAMPLING_DEVICE=1`) | | 8 × 3–5 |
   | 3 | Seed 20261210, halves A + B: C, S, SF, C | | 8 × 4–6 |

| Gate | Pass |
|---|---|
| T = 1 identity | Per task and seed, every arm's committed text hash equals both neighbouring controls' (if C ≠ C the run is not deterministic: compare `spec_sampling` `steps` / `proposed` / `accepted` / `residual_resamples` instead) |
| Counters | S, SF: `verify_split_rounds` delta = `steps` delta. SF: `host_roundtrips` delta 0, `device_feed_eager` 0; report `device_feed_stalls` / `device_feed_steps` |
| G1, G4, G5 | As above (`plan1` `bd69ad3e1899`, r82 digests, guards, Xid) |
| G2 speed | S: step ms −0.4 or better against both controls at both seeds (tokens per step are equal: same text). SF: a further −0.03 or better, else promote S alone |
| Kill | S better than −0.25 ms at neither seed (then trace one step: the normaliser kernel's serial fold is the suspect) |

Time: GPU tests ~15 min, build ~10 min (CPU only, not beside a GPU session), bracket ~1.75 h.
Promotion: `WW_SPEC_VERIFY_SPLIT=<N>` (and `WW_SPEC_SAMPLING_DEVICE=1` if SF passes) in `deploy/profiles/tp2-prefill.yml`.

**Program stop rule.** After steps 3–6: if planning T = 1 is not at least 170 tok/s on both seeds (modelled 174–179),
re-trace (step 1) before starting step 7, and re-rank from the new replay.

## Time budget

| Step | GPU time | Boots |
|---|---:|---:|
| 1 trace | 15–20 min | 1 (nsys) |
| 2 lookup arms | ~1.5 h | 1 held |
| 2b released head (optional) | ~45 min | 1 held |
| 3–9 per item | 1.5–2 h (held bracket + T = 1 halves); step 6 ~2.5 h (cold arms); step 7 ~3 h | 1–3 each |

## Records

- Per session: a report in `benchmarks/reports/`, raw data under `benchmarks/results/agents/<session>/`, a ledger
  entry, and an update of the open-item line "Planning-decode gap ledger".
- Step 1 appends a dated measurement section to the ledger note (never a rewrite).
- A promotion gets a CHANGELOG entry and a production restore on the new image.
