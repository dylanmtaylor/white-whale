# C3 runtime bracket: multi-side gate, C3 row slope, turn steps at C3 (plan, 2026-12-11)

**Status: run 2026-12-11 ([session K](../../reports/session-k-20261211.md), K2).** G4 rejected (gate 3: +2.1 % / 0.0 % against its neighbours, control spread 2.5 %); D5 32.81 ms at ~17.8 rows, row slope 0.94 ms (multi gate stays, C3 work = row cost); Part B skipped; Part C: no C3 gain (gate 7), turn steps change greedy text at C3. Deviations: `HOLD_MAX_S=10800` (the 3600 default expires mid-session), G4-1 discarded (OOM episode) without a rerun (G4-2 alone fails gate 3), an HP0 flip step before T1 for the runtime-flag identity check. Design and numbers: [multi-session C3 note](../../../docs/notes/multi-session-c3-2026-12-11.md).
Inputs: [session D](../../reports/session-d-20261210.md), [session G](../../reports/session-g-20261211.md), the
[vLLM planning reference](../../reports/vllm-planning-reference-20261211.md).

**What is known** (note §0–§4):

- Per client at C3 (planning, T = 1) we run 90.8 tok/s against vLLM's 114.8. The C1 tokens-per-step gap is 69 % of
  that, and session I's line owns it. The C3-specific part splits into:
  - prefill overlap, 7.2 % vs 2.6 % of decode time;
  - the stricter multi-side gate (tokens per round 2.70 → 2.65; vLLM flat).
- The decode step grows the same on both engines (+58 % vs +60 %), but vLLM verifies 18 rows in it and we verify ~10.
- The multi-side gate replay (greedy trace) says production `fixed:0.5+survival:0.2` sits on a flat optimum:
  ±0.3 % for 0.4–0.55 at 0.93 ms per row. Only a C3 row cost well below 0.7 ms would move it, and nobody has
  measured the row cost at C3.
- Turn-boundary tail steps (`WW_PREFIX_TURN_STEPS`, built, runtime idle-only) cut the prompt rows each turn computes
  (~7.5k → ~2.6k modelled), so they cut what the other sessions' decode waits for.

**Questions this session answers:**

| | Question | Arm |
|---|---|---|
| A | Does loosening the multi side to the solo side gain at C3? | G4 |
| A | What does a verify row cost at C3? | D5, a diagnostic at vLLM's 18 rows |
| B | Does a gain hold at T = 1? | Only if A gains |
| C | How much per-client C3 decode do turn steps recover through less overlap? | T-H1, T-H2 |

## Constraints

- **One GPU job at a time** (`WW_GPU_LOCK`). Never beside a CPU build or another GPU session (oomd, 2026-12-09).
- **`env -u SHELLOPTS bash`** for every script.
- **Every command < 10 min:** one `turn_ttft.sh` step per invocation, `STEP_TIMEOUT=600`, started with `nohup`.
  - Poll with **one** background waiter (`tail -n 3 <log>` every ≤ 60 s). Do not batch identical polls.
  - Planning H1 at C3 takes ~8 min (turn-TTFT plan: `c3a` 8 min).
- **Runtime arms only** (harness README, "Runtime arm vs boot arm"): one held cold boot, every arm a
  `POST /admin/flags` flip. `WW_CONFIDENCE_POLICY` is switchable from the next decode step; `WW_PREFIX_TURN_STEPS`
  is switchable on an idle engine (the driver flips between steps).
- **Two samples** per measured arm (G4 twice, each between controls); D5 is a one-sample diagnostic.
- **Identity rule:**
  - head-parallel mixed on (production);
  - a fresh C3 run writes each client's solo text;
  - a greedy arm that only changes the gate must reproduce the session's control text byte for byte.
- **Image:** `WW_CONFIDENCE_POLICY` became runtime-switchable after production's `white-whale:79e7cbe` (runtime flags
  round 2), and `WW_PREFIX_TURN_STEPS` landed later still.
  - Use an image built from `main` ≥ `9d8ca5f4`: `deploy/build-image.sh host`, run only when no GPU session and no
    other heavy CPU job is running.
  - Session J's image will do if it is from that tree.
  - The boot step checks the policy flip first (A0 below).

## Setup

```bash
cd ~/llm/white-whale
export WW_IMAGE=white-whale:<sha of main >= 9d8ca5f4> STOP_PRODUCTION=1 HOLD_MAX_S=7200 STEP_TIMEOUT=600
export WW_BENCH_OUT=benchmarks/results/agents/c3-runtime-$(date +%Y%m%d)
mkdir -p $WW_BENCH_OUT
T=benchmarks/harness/turn_ttft.sh
PROD='WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2'   # = boot value, explicit for the record
G4='WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.4+survival:0.2'     # multi side = solo side
D5='WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/cap:5'                       # multi side keeps 5 = vLLM's chain
run() { nohup env -u SHELLOPTS bash $T "$@" > $WW_BENCH_OUT/$(echo "$@" | tr ' =/:+' '_____' | cut -c1-60).log 2>&1 & }
```

Every client step uses `turn_ttft.sh` (`RUN=<label>` names its files, `SET=` flips on the idle held engine first;
every flip resets the other switchable flags to their boot values). Files per run in `$WW_BENCH_OUT/H/`:

- `<label>.jsonl`, `.meta`, `.err`;
- `.metrics-before.json` / `.metrics-after.json`;
- `.engine.log.gz`, `.prefill-timing.txt`;
- `transcripts-<label>/`.

Every step checks Xid and fatal lines and stops the session on either.

## Steps

| # | Command | What | ~min |
|---:|---|---|---:|
| 0 | `run STEP=boot ARM=L BOOT=H` | Cold boot, fresh private tier, production + identity pins + `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1`, `WW_PREFIX_TURN_STEPS=0`, held | 2 |
| A0 | `python3 -I benchmarks/harness/warm_bracket.py flip "S:$D5"` then `flip C` | The policy is switchable on this image: `effective` shows the set value, then the boot value. Else stop: wrong image | 0.5 |
| P1 | `run STEP=c3a RUN=P1` | H1 (`plan-configurator-state,plan-fastapi-review`) at C3, greedy, **first pass** on the empty tier. Identity gate 1. Also the first-pass control of Part C | 8 |
| A1 | `run STEP=c3a RUN=C-1 SET="$PROD"` | Control (repeat regime: prompts restored; same text) | 7 |
| A2 | `run STEP=c3a RUN=G4-1 SET="$G4"` | Multi side = solo side | 7 |
| A3 | `run STEP=c3a RUN=D5 SET="$D5"` | Diagnostic: 18 verify rows when three decode | 8 |
| A4 | `run STEP=c3a RUN=C-2 SET="$PROD"` | Control | 7 |
| A5 | `run STEP=c3a RUN=G4-2 SET="$G4"` | Second sample | 7 |
| A6 | `run STEP=c3a RUN=C-3 SET="$PROD"` | Control | 7 |
| B1–B4 | only if gate 3 passes: `run STEP=c3t2a RUN=B-C-s1000 SET="$PROD"`, `run STEP=c3t2a RUN=B-G4-s1000 SET="$G4"`, `run STEP=c3t1a RUN=B-C-s20261210 SET="$PROD"`, `run STEP=c3t1a RUN=B-G4-s20261210 SET="$G4"` | T = 1, the two seed bases (speed only: at C3 the sampled text depends on overlap timing) | 8 each |
| B5 | only if gate 4 passes: the C6 guard below, C then G4 | `edit_scaling` 25k C6 | 2 × 2 |
| C1 | `run STEP=c3b RUN=P2 SET="$PROD"` | H2 (`plan-rust-async,plan-dashboard-spec`) at C3, greedy, flag off: histories restored from P1, task turns first pass | 8 |
| C2 | `run STEP=c3a RUN=T1 SET=WW_PREFIX_TURN_STEPS=1` | H1, turn steps on: a new snapshot namespace, so a first pass on an empty tier like P1 | 8 |
| C3 | `run STEP=c3b RUN=T2 SET=WW_PREFIX_TURN_STEPS=1` | H2, turn steps on: histories restored from T1, like P2 from P1 | 8 |
| E | `run STEP=end` | Release, restore production, LiteLLM smoke (`pong`), delete the private tier. Its `turn_ttft_report.py` verdict does not apply to this plan (it expects the turn-TTFT steps) | 3 |

- **Total:** ~81 min without Part B; ~117 min with B and the C6 guard (budget table at the end).
- **Part C and the turn-TTFT bracket.** If the [turn-TTFT bracket](turn-ttft-bracket.md) has already decided
  `WW_PREFIX_TURN_STEPS` (promoted or rejected), skip C2–C3 and compare its B-C3 `c3a` / `c3b` (same image) with P1 /
  P2. If it is promoted before this session, boot with `ARM=B` and make the flag-off flip the arm instead.
- **Order.**
  - C1 runs before the flips to turn steps: a flip back to 0 would find the H1 namespace warm.
  - C2 → C3 keep the same pairing as P1 → P2 (cold histories, then restored histories).
  - P1 / T1 is the weaker pair: P1 is also the session's first run, so expert-cache warm-up is in it. P2 / T2 is the
    clean pair.

**C6 guard (B5), on the held boot, by hand** (25k six-client edits; the multi side runs in C6 steps):

```bash
source benchmarks/harness/lib.sh >/dev/null; B=$WW_BENCH_OUT/H
for arm in C:"$PROD" G4:"$G4"; do
  python3 -I benchmarks/harness/warm_bracket.py flip "S:${arm#*:}" --base "$BASE" > $B/e6-${arm%%:*}.flip.json
  since=$(date -Is)
  python3 -I tools/edit_scaling.py --base "$BASE" --clients 6 --waves 2 --vary 7 > $B/e6-${arm%%:*}.jsonl
  docker logs -t --since "$since" white-whale-bench 2>&1 | gzip > $B/e6-${arm%%:*}.engine.log.gz
done
python3 -I benchmarks/harness/warm_bracket.py flip C --base "$BASE"
```

Read wave 1 (wave 0 is the cold warm-up): whole-wave tok/s, the per-request hashes (C = G4), and the `step-timing`
windows with ≥ 5.5 sessions (`forward_ms`).

## Analysis (CPU, after the session)

```bash
python3 -I benchmarks/harness/analysis/c3_split.py $WW_BENCH_OUT/H P1 C-1 G4-1 D5 C-2 G4-2 C-3 P2 T1 T2
python3 -I benchmarks/harness/analysis/c3_split.py $WW_BENCH_OUT/H B-C-s1000 B-G4-s1000 B-C-s20261210 B-G4-s20261210
```

Per run it prints:

- per-client tok/s and per-task hash prefixes;
- the prefill-overlap share, TTFT mean and computed prompt rows per request;
- solo / multi learned rounds (proposed, accepted);
- step per client, and the same with the overlap removed;
- the `step-timing` split of the ≥ 2.5-session windows (draft / forward / finish);
- verify rows per batch step (`/metrics`).

**The C3 row slope** (from D5 against the mean of C-1 and C-2):

- slope = Δ step-timing step ms / Δ verify rows per step at three sessions;
- report it beside the note's model (32.7–33.2 ms at 18 rows) and vLLM's 27.75 ms at 18 rows.

## Gates

| # | Gate | Pass | On failure |
|---:|---|---|---|
| 1 | **P1 identity:** per-client per-task hashes = the solo references (head-parallel mixed report, order configurator, fastapi-review): client 0 `bd69ad` `f2c88b`, client 1 `7623a9` `dfb200`, client 2 `0e0f7a` `8f64b9` | all six equal | Run `STEP=solo1a RUN=S1` and `STEP=solo2a RUN=S2` (+9 min). If they reproduce the references, a C3 run broke identity: **stop**. If they do not, the two-task rotation changed the prompts: S1 / S2 / P1's client 0 become the references, and the session continues |
| 2 | **Gate arms do not change greedy text:** every A run's per-task hashes = C-1's (and = P1's) | equal | **Stop** (the gate or a restore changed greedy output) |
| 3 | **G4 gains at C3, greedy:** per-client mean tok/s of G4-1 and G4-2 against their neighbouring controls (C-1 / C-2 and C-2 / C-3) | ≥ +1.5 % against both neighbours of both samples, and the control spread (C-1, C-2, C-3) < 1 % | Close the lever with the measured numbers (model: +0.3 %); skip Part B |
| 4 | **G4 at T = 1:** B-G4 against B-C at the same seed | ≥ +1.5 % on both seeds | Close the lever |
| 5 | **C6 guard (G4):** 25k C6 wave-1 whole-wave tok/s and ≥ 5.5-session `forward_ms` against C | ≥ −1 % and ≤ +0.3 ms; hashes equal | Do not promote G4 |
| 6 | **C3 TTFT guard (every A and B arm):** per-client TTFT mean against the neighbouring controls | ≤ +10 % | A gate arm cannot move TTFT; a rise means drift, not the lever: discard the arm, rerun it once |
| 7 | **Turn steps at C3:** T1 vs P1 and T2 vs P2: overlap share and per-client tok/s | overlap −30 % or more on both pairs and per-client ≥ +1 % on P2 / T2 | Record "no C3 gain". The turn-TTFT bracket still decides the flag on TTFT, quality and identity |
| — | **Stability** (every step) | Xid unchanged, no fatal line | The driver writes FAULT, releases the boot and restores production |

**Promotion.** G4 is promoted only through gates 3, 4 and 5, then a cold confirmation (production boots cold): one
`warm_bracket.sh C` session with the candidate in `BOOT_ENV` and `PHASES=c6` (a separate < 10 min invocation after a
warm prime), and the template / `production.env` / profile update.

D5 is never a promotion candidate. Turn steps are promoted only by the turn-TTFT bracket.

## Decisions after the session

| Result | Next |
|---|---|
| C3 row slope (D5) ≥ 0.8 ms | The multi gate stays. The C3 work is the row cost: O1 then O2 of the [verify-row kernel plan](verify-row-kernel-bracket.md) Parts B–C, with this plan's A1/A4 (control) and a D5 rerun added to its warm bracket as the C3 gate (C3 H1 greedy step −0.4 ms or more) |
| Slope ≤ 0.6 ms | Re-run `analysis/c3_gate_model.py` with `--row-ms <slope>` on the B2 trace and bracket its best multi side as a runtime arm (same layout as Part A) |
| Gate 7 passes | Feed the C3 numbers into the turn-TTFT promotion decision (C3 agent throughput is a co-benefit) |
| D5 step ≤ ~29 ms (vLLM-like) | The row model is wrong at C3: capture an nsys light C3 with D5 before any engineering |

## Budget

| Part | Runs | ~min |
|---|---|---:|
| Boot + A0 + P1 | 3 | 11 |
| Part A | 6 | 43 |
| Part C | 3 | 24 |
| End | 1 | 3 |
| **Base session** | | **~81** (+9 if gate 1 needs the solo runs) |
| Part B + C6 guard (conditional) | 4 + 2 | 32 + 4 |
