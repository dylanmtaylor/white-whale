# Bracket plan: turn-TTFT round 2 — resident-first cold experts, turn steps re-bracket, own-output reuse (2026-12-11)

**Phase 1 ran 2026-12-11 as [session L](../../reports/session-l-20261211.md):** rank 1 and turn steps promoted, rank 2 rejected. Phase 2 ran as [session N](../../reports/session-n-20261212.md) (not promoted). Phase 3 (round 3, §6 with §6.1) ran
as [session P](../../reports/session-p-20261212.md): not promoted (speed gate), production rolled onto the round 3
image with the flag off. Round 4 (§7) is built on `feature/own-output-r4`, CPU only.

Design, decomposition and models:
[docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md](../../../docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md).
Run order:
- after the engine builds of §0;
- never beside another GPU session or a heavy CPU job (one heavy job at a time: oomd, 2026-12-09).

Measurement rules:
- **Two samples max** per measurement: the two halves H1 / H2, or the two seed bases.
- Every command below finishes in **< 10 min**. Start each with `nohup`, then poll with one background waiter at
  ≤ 60 s. Do not batch identical polls.
- After each step: `xid_count`. Stop the session on any Xid increase, `fatal` or CUDA error line.
- **Runtime flips** on an idle engine wherever the lever allows (`/admin/flags`). Cold boots only where the prefix
  tier must be empty (paired chains, cold picks) or a flag is boot-only (ring / cache size).

**Budget.** Phase 1 ~2.9 h (~150 min of steps + ~12 boots × 1.5 min). Phase 2 ~3.9 h (~225 min of steps, ~13 boots incl. the cold picks and guards), a separate session
after its build. First cuts in phase 1:
- the second ring-arm chain half;
- the KLA controls (use session J's KL);
- the 25k guard.

## 0. Preconditions

### 0.1 Phase 1 build (CPU, before the session)

**Built** on branch `feature/cold-resident-first` (what and why: the note's section 1.4 "Built").

**`WW_COLD_RESIDENT_FIRST`** = `0` (unset / empty, today) | `1` | `probe`. Other values fail the boot.
- `1`: `run_group` (`group_lists`) runs a cold-plan expert from its full slot when this GPU's LFU holds one (peek,
  no LFU stamp or count; guarded from eviction until the group's kernels are issued) in the main-stream hot group,
  and sends only non-resident cold experts through the ring.
- `probe`: today's dispatch, plus counting the ring reads that had a resident slot copy.
- Runtime: `/admin/flags`, `idle_only` (409 while a session is resident or waiting), read once per wide prompt group.
  In `gen_override.py` `EXTRA` and passed through by `deploy/profiles/tp2-prefill.yml`.
- Inert without `WW_COLD_PLAN` + `WW_COLD_PROMPT=1` (production has both). Steps under 128 rows are unchanged.

**Counters to read** (one name per fact):

| Where | Field | Meaning |
|---|---|---|
| `prefill-timing` line (`WW_PREFILL_TIMING=1`), per step | `cold_from_cache=N` | cold-plan experts served from a resident slot (`1` only) |
| | `cold_from_host=N` | cold-plan experts read through the ring (= `cold_hits_x1000_ms`, kept) |
| | `cold_host_resident=N` | of `cold_from_host`, those with a resident slot copy (`probe` only) |
| `/metrics` `expert_cache` (counters since boot, both GPUs) | `cold_from_cache`, `cold_from_host`, `cold_host_resident` | the same, summed; diff before/after a step |

- ρ (resident share of a step's cold set): under `probe` = `cold_host_resident / cold_from_host`; under `1` =
  `cold_from_cache / (cold_from_cache + cold_from_host)`.
- `benchmarks/harness/analysis/prefill_timing.py <log> --min-rows 128` prints both shares per log.
- Counts are per device and summed: a 512-row step's ~1,410 cold reads cover both GPUs.

**CPU tests** (`src/moe.rs` `cold_resident_first_tests`, `src/runtime_flags/tests.rs`):
- `1` puts a resident cold expert in the hot list with the jobs (128-row splits, relative begins) and rows (token,
  output slot, weight bits) its ring entry has under `0`, in route order. The non-resident one keeps the ring entry
  of `0`.
- `0` and `probe` give the same lists (`probe` adds the count only). Peeks run after every acquire of the group.
- Narrow groups (16-row jobs, no split) are identical under all three values: every expert is acquired, no peek.
- A borrowed slot is skipped by every eviction scan. A peek changes no LFU state.
- The runtime value equals the boot parse, is refused while busy, rejects invalid values with the 400 text, and
  resets to the boot value.

**Image:** `white-whale:<sha>` (`deploy/build-image.sh host`) from the branch. `latest` stays on production
(`a56ac98`) until the end.

### 0.2 Phase 2 build (CPU, before the session)

**Built** on branch `feature/own-output-prefix` (what and why: the note's
[section 2.5](../../../docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md#25-built-branch-featureown-output-prefix-2026-12-11-cpu-only-not-yet-on-a-gpu)).
The draft names `WW_PREFIX_TURN_ENDS`, `WW_PREFIX_TURN_ENDS_REPLAY` and `WW_PREFIX_OWN_OUTPUT` became:

| Flag | Values | Effect | Runtime |
|---|---|---|---|
| `WW_IDLE_OWN_OUTPUT` | `0` (default), `1`, `solo` | (b): end clips (needs `WW_PREFIX_TURN_STEPS`), foreground stores at end clips, idle replay of each finished response's rendered next prompt up to its end block E on the cold step rule; `solo` only for a response that finished alone, and admissions drop waiting replays | `/admin/flags`, idle-only (re-keys) |
| `WW_IDLE_OWN_OUTPUT_MAX_ROWS` | `0..=524288`, default 16,384 (`0` = no cap) | (b): the most rows one replay prefills | any time |
| `WW_PREFIX_OWN_OUTPUT_KV` | `0` (default), `1` | (a): delta decode-KV snapshot at each clean finish (RAM tier, own key space); a later prompt with the same first N tokens restores it unless an exact restore reaches N's block. New output class | any time (read at admission) |

All three are in `gen_override.py` `EXTRA` and passed through by `deploy/profiles/tp2-prefill.yml`.

**Counters to read** (`/metrics` `own_output`, API.md):

| Field | Meaning |
|---|---|
| `replays_queued` / `_started` / `_completed` / `_interrupted` / `_dropped` / `_skipped` / `_capped` | (b) replay life cycle |
| `replay_rows`, `replay_ms` | rows the replays prefilled and their host time |
| `replay_end_clips` | started replays whose end is an end clip of a longer next prompt |
| `end_clip_stores` | foreground snapshots stored at an end clip |
| `restores_exact`, `restore_exact_rows_saved` | foreground restores at an end clip (`prefix grid restore=own-output-exact`) |
| `kv_stores`, `kv_store_bytes`, `kv_store_ms` | (a) snapshots stored |
| `kv_restores`, `kv_restore_rows_saved`, `kv_prefer_exact`, `kv_parent_missing` | (a) restores (`prefix grid restore=own-output-kv`), matches an exact restore won, matches whose parent was gone |

- `prefill-timing` lines of replay steps carry `own_output=1`; the engine logs
  `own-output replay tokens=E from=R rows=N end_clip=0|1` per started replay.
- `turn_ttft.py classes` counts `own-output-exact` / `own-output-kv` per class (column "Own-output exact / KV").

**Probes (CPU-built):**
- `quality_multiturn.py --chain 4 --n 200 --exemplars 8 --conc 4 --out F`: 50 conversations of 4 GSM8K questions;
  from the second question on every prompt holds the model's **own** earlier answers (thinking off, greedy).
  `--compare A B` as before (index = chain × 4 + step).
- `tools/needles.py --seed S --own-turn`: per depth, turn 1 copies the first 40 codes (own output), turn 2 asks for the
  passphrase (document needle) and the 7th code of its own answer. A depth passes when both are right.

**CPU tests:** `src/own_output_tests.rs` (planner: a replay's plans equal the next prompt's cold plans to E, full
tuples, every restore it can land on, plus the DSpark window; end clips are store points; rendering; the idle slot's
queueing, supersession and interruption; images; flags), `src/prefix.rs` (key namespaces; a delta restored over its
parent is the full state), `src/attention_snapshot.rs` (delta splice), `src/runtime_flags/tests.rs`,
`tests/test_turn_ttft.py`.

**Image:** `white-whale:<sha>` (`deploy/build-image.sh host`) from the branch; `latest` stays on production.

### 0.3 Common

- `KEY` from `~/llm/lite-llm/.env`, in the shell only.
- Driver: `benchmarks/harness/turn_ttft.sh` (session J's), with `ARM` envs below. Each boot is held, cold, with a
  fresh private tier.
- `SET=WW_X=v` flips on the held boot.
- `STEP=end` restores production.
- Receipts:

  | Source | Values |
  |---|---|
  | Session J L (image `a56ac98`) | planning `2bb91304ddcd` (configurator `bd69ad3e1899`, fastapi-review `f2c88bd52bba`, rust-async `2c10e19dcca4`, dashboard `276dd8351570`); prime 187.2 s; C1 404k 18.66 ms (6.19 tokens/step); C6 42.46 / 37.19 ms; 25k C6 752.0 tok/s |
  | Session J B | g1 `d270793ab7a6` / `0599cd31d267` |
  | Session J paired chains | L-pair / B-pair Σ per session 10.49 / 9.36 / 7.84 / 6.51 → 8.53 / 7.69 / 5.49 / 4.76 s |

## 1. Phase 1 arms (resident-first, ring / LFU, turn steps on top)

All boots: `production.env` + `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1 WW_PREFILL_TIMING=1` + the arm.

| Arm | Boot env on top | Purpose |
|---|---|---|
| **Lp** | `WW_COLD_RESIDENT_FIRST=probe WW_PREFIX_TURN_STEPS=0` | control (= production dispatch) + ρ |
| **LA** | `WW_COLD_RESIDENT_FIRST=1 WW_PREFIX_TURN_STEPS=0` | rank 1 alone |
| **Bp** | `WW_COLD_RESIDENT_FIRST=probe WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` | turn steps control (= session J B) + ρ on narrow tails |
| **BA** | `WW_COLD_RESIDENT_FIRST=1 WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` | turn steps + rank 1 |
| **BAR** | BA + `WW_COLD_RING=96 WW_MOE_CACHE_GIB=82` | rank 2 (boot-only flags) |
| **KA / KLA** | BA / LA, one boot per pick | cold multi-turn clip cost with rank 1 |

## 2. Phase 1 steps (`nohup env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh STEP=<step> ARM=<arm> ...`)

Planning: `P` = `python3 tools/app_build.py --history 40000 ...`. H1 = `plan-configurator-state,plan-fastapi-review`,
H2 = `plan-rust-async,plan-dashboard-spec`. The chains are **session J's B t1a / t1b** (recorded prompts and tool
delays, open loop), so every arm sees the same prompts as session J's L-pair / B-pair.

| # | Step | Boot / flips | Command | ~min | Reads |
|---:|---|---|---|---:|---|
| 1 | boot Lp | Lp | `STEP=boot` | 1.5 | `/metrics` `expert_cache.capacity`, `free -g` |
| 2 | g1 | Lp | `P` H1 greedy | 4.5 | gate 0: per-task hashes = `bd69ad3e1899`, `f2c88bd52bba` (probe = today) |
| 3 | pair-a | Lp | `turn_ttft.py chain --src <J>/B --step t1a` | 7 | control Σ per session; ρ = `cold_host_resident / cold_from_host` on L's 128–1,024-row steps (`prefill-timing`; `/metrics` `expert_cache` diff) |
| 4 | pair-b | Lp | same, `t1b` | 7 | |
| 5 | flip | Lp → `SET=WW_COLD_RESIDENT_FIRST=1` (idle) | `/admin/flags`, then a 1,500-token stream flip attempt (expect 409) | 1 | |
| 6 | g1A | Lp flipped (= LA dispatch) | `P` H1 greedy | 4.5 | **gate 1** (bit-exact): hashes = step 2 and = `2bb91304ddcd`'s H1 digests; decode steps equal per task; 128–1,024-row step MoE median vs step 2–4; `cold_from_cache > 0` (else the flip did not take) |
| 7 | boot LA | LA | `STEP=boot` | 1.5 | |
| 8 | pair-a | LA | chain t1a | 7 | ΔS per session vs Lp (rank 1 alone) |
| 9 | pair-b | LA | chain t1b | 7 | |
| 10 | boot Bp | Bp | `STEP=boot` | 1.5 | |
| 11 | pair-a | Bp | chain t1a | 7 | turn steps control (cross-check with session J B-pair ±5 %); ρ on the ~500-row tails |
| 12 | pair-b | Bp | chain t1b | 7 | |
| 13 | boot BA | BA | `STEP=boot` | 1.5 | |
| 14 | g1 | BA | `P` H1 greedy | 4.5 | **gate 2**: hashes = session J B g1 (`d270793ab7a6`, `0599cd31d267`) |
| 15 | pair-a | BA | chain t1a | 7 | the session criterion BA vs Lp, BA vs Bp |
| 16 | pair-b | BA | chain t1b | 7 | |
| 17 | manyclip | BA, then flip `WW_COLD_RESIDENT_FIRST=0`, then `WW_PREFIX_TURN_STEPS=0` | `quality_multiturn.py --n 6 --conc 1 --vary-exemplars` ×3, exemplar start shifted per run (cold) | 3 × 2.5 | 7-clip cost with / without rank 1 vs one step (session J: +1.83 s) |
| 18 | KA1, KA2 | BA, one boot per pick (picks 1 and 2 of session J `select-turn.json`) | `resend --expect-cold` | 2 × 3 | **gate 3**: sha = session J B (restored) and K; clip cost K − KL |
| 19 | KLA1, KLA2 | LA, one boot per pick | `resend --expect-cold` | 2 × 3 | sha = session J KL; cut first (use session J's KL) |
| 20 | boot BAR | BAR | `STEP=boot` | 1.5 | `expert_cache.capacity` (expect +~320) |
| 21 | pair-a | BAR | chain t1a | 7 | ρ (`cold_from_cache / (cold_from_cache + cold_from_host)`) and narrow-step MoE vs BA |
| 22 | pair-b | BAR | chain t1b | 7 | cut second |
| 23 | prime | BAR | `warm_bracket.sh` `PRIME=cold PHASES=needle` (six cold 404k) with `nvidia-smi` sampled every 1 s | 8 | **VRAM margin ≥ 1.4 GiB** at the peak, no scratch recovery, prime within +3 % |
| 24 | guards | LA (fresh boot `guard-LA-*`) | prime, `PHASES=c1`, `PHASES=c6`, `PHASES=25k` (one per invocation) | 4 × 8 | receipts ±8 %, digests unchanged |
| 25 | end | – | `STEP=end` (production restore, LiteLLM smoke, tiers deleted, report) | 5 | |

## 3. Phase 1 gates and verdict

**Identity (stop on failure):**
- Gate 0: `probe` = today.
- Gate 1: rank 1 is bit-exact. Hashes and decode steps on the runtime flip (step 6); every guard digest on LA
  (step 24).
- Gate 2: rank 1 keeps turn steps' outputs (step 14).
- Gate 3: restored = cold with rank 1 (step 18).

A hash change under rank 1 is a **stop**, not a quality question: the change was designed bit-exact. Bisect with
`probe` vs `1` on one request before anything else.

**Mechanistic** (from the `prefill-timing` lines, 128–1,024-row steps):

| Item | Expectation | Kill if |
|---|---|---|
| ρ (`probe` arms) | 0.5–0.7 | < 0.3 |
| Narrow-step MoE median, LA / BA vs Lp / Bp | 242 → ~75–130 ms at ~512 rows | falls < 20 % |
| BAR vs BA | ρ +~0.06 | no gain, VRAM margin < 1.4 GiB, or any OOM or recovery |

**Session criterion** (note §3), per half:
- Inputs: ΔS per session from the paired chains + Δcold (mean KA − KLA) at p_cold = 1.
- Pass:
  - mean ΔS ≤ −max(0.5 s, 10 % of the base Σ) on both halves;
  - no session ΔS > +0.2 s;
  - many-clip cost (step 17) ≤ the half's mean |ΔS|.
- Comparisons:

  | Comparison | Decides |
  |---|---|
  | LA vs Lp | rank 1 alone |
  | BA vs Lp | turn steps + rank 1 vs production |
  | BA vs Bp | turn steps' increment, re-bracket |

- Expected (note §3): LA −1.2 s, BA −3.3 s per session (N = 4, M = 2 scale; the chains have N = 3–4).

**Guards:**
- C1 / C6 404k step ms and 25k tok/s within ±8 % of session J L;
- prime within +3 %;
- MemAvailable after C6 not lower than session J L's by > 2 GiB;
- Xid 519 → 519.

**Promote:**
- Rank 1 alone if gates 0–1, the LA session criterion and the guards pass (bit-exact: production default `1`).
- Turn steps (default on) if BA passes against Lp **and** against Bp.
- Rank 2 only on a measured ρ gain with the VRAM margin.

## 4. Phase 2 (separate session, after the §0.2 build)

All boots: `production.env` (turn steps, gap 1,024; resident-first) + `WW_STEP_TIMING=1 WW_TIMING_RESTORES=1
WW_PREFILL_TIMING=1` + the arm; each cold, with a fresh private tier (`turn_ttft.sh` arms, `--dry-run` prints them):

| Arm | Env on top | Purpose |
|---|---|---|
| **W** / KW | – (production's schedule) | control; KW = cold pick on a W boot |
| **E** / KE | `WW_IDLE_OWN_OUTPUT=1` | (b) exact replay; KE = cold pick (restored = cold) |
| **Es** | E, flipped `SET=WW_IDLE_OWN_OUTPUT=solo` (idle; same key namespace) | (b) p95-safe mode |
| **O** | `WW_PREFIX_OWN_OUTPUT_KV=1` | (a) decode-KV snapshot, a new output class |

**Commands.** Each line is one `nohup env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh <args>` (< 10 min), polled
by one background waiter at ≤ 60 s; `xid_count` after each; `WW_IMAGE=white-whale:<sha>`, `WW_BENCH_OUT=<session>`.
Preparation: `ln -s ../session-j-20261211/B <session>/J-B` (the recorded chains every arm re-sends). Two samples per
measurement = the two seeds (`TSET=t1`: seed 20261210; `TSET=t2`: seed 1000) × the two halves.

| # | Arguments | ~min | Gate / reads |
|---:|---|---:|---|
| 1 | `STEP=boot ARM=W` | 1.5 | `/metrics` `own_output` absent or all 0 |
| 2–5 | `STEP=pair ARM=W HALF=a\|b SRC=J-B`, then the same with `TSET=t2` | 4 × 7 | control Σ per session (both seeds); ΔS of an arm = `turn_ttft.py pair W/<pair>.jsonl <arm>/<pair>.jsonl` `per_session` |
| 6 | queue `QMT W` (`quality_multiturn.py --n 200 --conc 4`) | 6 | multi-turn GSM8K reference (exemplars, end clips absent) |
| 7 | queue `QMT2 W` (`quality_multiturn.py --chain 4 --n 200 --exemplars 8 --conc 4`) | 4 | chained reference (own answers as history) |
| 8 | `STEP=boot ARM=E` | 1.5 | boot line `own-output reuse: idle replay 1 (max rows 16384)` |
| 9–10 | `STEP=g1 ARM=E`, `STEP=g2 ARM=E` | 2 × 4.5 | greedy planning (the select source); `restores_exact / replays_completed` |
| 11–14 | `STEP=pair ARM=E HALF=a\|b SRC=J-B`, then `TSET=t2` | 4 × 7 | ΔS vs W per session; end-clip restores / eligible user + tool turns ≥ 60 % |
| 15–16 | `STEP=pair ARM=E HALF=a\|b SRC=J-B MIN_GAP=2` | 2 × 8 | replay fits the gap (model: tool ~0.20 s, user ~0.27 s) |
| 17 | queue `QMT E`, `QMT2 E` | 10 | (b) changes multi-turn cold schedules: accuracy within ± 2 points of W, flips ≤ 2:1 one-sided |
| 18 | `STEP=def2a ARM=E`, then `STEP=def2a ARM=E RUN=def2a-solo SET=WW_IDLE_OWN_OUTPUT=solo` | 2 × 8 | other client's C2 p95 ≤ 0.34 s on E or Es (session F) |
| 19 | `STEP=select KIND=own-exact SRC=E` | 0.2 | picks: one +user, one +tool, one more (restore=own-output-exact) |
| 20–21 | `STEP=cold ARM=KE PICK=1\|2 KIND=own-exact` | 2 × 3 | **identity: restored = cold** (sha equal to the E restore) |
| 22–23 | `STEP=cold ARM=KW PICK=1\|2 KIND=own-exact` | 2 × 3 | cold cost of end clips KE − KW (text differs by design: another schedule) |
| 24 | `STEP=boot ARM=O` | 1.5 | boot line `decode-KV snapshots on` |
| 25–28 | `STEP=pair ARM=O HALF=a\|b SRC=J-B`, then `TSET=t2` | 4 × 7 | ΔS vs W; `kv_restores` / follow-on requests ≥ 70 % |
| 29 | queue `QMT2 O` | 4 | (a) quality: chained accuracy within ± 2 points of E (and of W), flips ≤ 2:1 against O |
| 30 | queue `NEEDLE O` (`python3 tools/needles.py --seed 1 --own-turn`), then the same on a fresh E boot | 2 × 4 | every own-turn depth passes (needle and own fact) on O and E |
| 31–32 | `STEP=boot ARM=O BOOT=O2`, `STEP=pair ARM=O HALF=a SRC=J-B` | 1.5 + 7 | **(a) determinism**: texts = step 25 (fresh boot, same seeds) |
| 33–36 | `STEP=guard ARM=E PHASE=c1\|c6`, `STEP=guard ARM=O PHASE=c1\|c6` | 4 × 8 | C1 / C6 404k within ± 8 % of session L; digests unchanged (single-turn: no end clip, no own snapshot) |
| 37 | `STEP=end` | 5 | production restored, smoke, tiers deleted |

`QMT*` / `NEEDLE` / `CHAIN` lines run through a session `queue.sh` as in session L (one held boot, `timeout 580`,
engine log saved per probe).

**Gates:**

| Option | Identity | Quality | Speed |
|---|---|---|---|
| (b) E / Es | restored = cold on every KE pick (stop on a mismatch: the replay or the end-clip store differs from cold) | multi-turn GSM8K and chained GSM8K within ± 2 points of W, flips ≤ 2:1 | session criterion (note §3) vs W on both halves and both seeds; end-clip restores ≥ 60 % of eligible turns; C2 p95 ≤ 0.34 s on E or Es; guards ± 8 % |
| (a) O | flag off unchanged (W digests); two fresh-boot O runs give the same texts | **new output class: quality-gated, not identity-gated** — chained GSM8K within ± 2 points of E, flips ≤ 2:1 against O; every own-turn needle; 0 tool-call parse errors in steps 25–28 | session criterion vs W; `kv_restores` ≥ 70 % of follow-on requests; guards ± 8 % |

**Phase 2 verdict:**

| Arm | Promote if | Kill if |
|---|---|---|
| E (or Es) | every gate of its row holds | any fails (Es only if E fails the C2 p95 alone) |
| O | every gate of its row holds; stays **opt-in** until the user accepts a new output class | any fails |
| H (hybrid: E for outputs ≤ 2,048 tokens + O above) | only after both E and O pass on their own | – |

## 5. Production

- Restored by the driver's exit trap (`tools/ww up`), then the smoke (`pong`; through LiteLLM when `LITELLM_BASE` is set).
- Private tiers are deleted.
- `/home` free space is recorded before and after.
- Production stays on `white-whale:a56ac98` unless a promotion above is decided. A promotion follows the
  leave-service-on-best-config rule: compose + profile + template + live.

## 6. Phase 3: round 3 (separate session, after its build)

Phase 2 ran as [session N](../../reports/session-n-20261212.md): (b) exact, effective for clients that re-send
exactly, not promoted because non-matching re-sends paid for it. Round 3 (note
[§10](../../../docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md#10-round-3-built-branch-featureown-output-r3-2026-12-11-cpu-only))
is built on branch `feature/own-output-r3` (CPU only): proof per conversation, the step bound, the RAM watermark,
whitespace reasoning as empty, the closed-loop protocol in the harness. Image: `deploy/build-image.sh host` on that
branch → `white-whale:<sha>` (`WW_IMAGE`). Budget ~3.3 h (~180 min of steps, 7 boots). (a) stays out (review H1).

**Arms** (`turn_ttft.sh`; boots as §4: production + timers + the arm; round 3 defaults: `FIRST=0`, step rows 1,024,
watermark 50 %):

| Arm | Env on top | Purpose |
|---|---|---|
| **W** | – (production's schedule) | control |
| **E** | `WW_IDLE_OWN_OUTPUT=1` | round 3 at its defaults |
| **Ef** | E, flipped `SET=WW_IDLE_OWN_OUTPUT_FIRST=1` (runtime, any time) | first-turn replay before proof |
| **KE** | E, cold pick | identity re-check on the round 3 image |

**Commands.** Each line is one `nohup env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh <args>` (< 10 min),
polled by one background waiter at ≤ 60 s; `xid_count` after each. Closed-loop steps: user think time 2 s
(`USER_DELAY`), `RESEND=` the client's re-send mode. Two samples = H1 / H2 and the two seeds (20261210, 1000).

| # | Arguments | ~min | Gate / reads |
|---:|---|---:|---|
| 1 | `STEP=boot ARM=W` | 1.5 | `/metrics` `own_output` absent or all 0 |
| 2–3 | `STEP=ud1 ARM=W`, `STEP=ud2 ARM=W` | 2 × 7 | closed-loop greedy control (planning digests = session N's W) |
| 4–7 | `STEP=udt1a\|udt1b\|udt2a\|udt2b ARM=W` | 4 × 7 | closed-loop T 1 control, both seeds |
| 8–9 | `STEP=ud1 ARM=W RESEND=drop-reasoning RUN=udx1`, the same with `ud2` / `udx2` | 2 × 7 | Codex-like control |
| 10 | `STEP=udc6 ARM=W` | 9 | G-b3 control: six sessions at 100k, `/home` writes (`free`, prefix-dir size before / after) |
| 11 | `STEP=boot ARM=E` | 1.5 | boot line `own-output reuse: idle replay 1 (max rows 16384)` |
| 12–17 | steps 2–7 on E | 6 × 7 | **speed**: `turn_ttft.py closed-pair W/<run>.jsonl E/<run>.jsonl`; user TTFT median ≤ 0.30 s on both halves and seeds, every session ΔS ≤ 0 + noise (± 8 %) |
| 18–19 | steps 8–9 on E | 2 × 7 | **mismatching-client cost**: `closed-pair ... --max-session-delta 0.05` passes on both halves (every session ≤ +0.05 s); `skipped_by_reason.mismatch + unproven` = the finished responses, `replays_started` = 0, `waits` = 0 |
| 20 | `STEP=ud1 ARM=E RESEND=space-reasoning RUN=uds1` | 7 | omp-deepseek-like client: `resends_matched` / (`resends_matched` + `resends_mismatched`) ≥ that of `ud1` on E |
| 21 | `STEP=ud1 ARM=E SET=WW_IDLE_OWN_OUTPUT_FIRST=1 RUN=udf1` | 7 | Ef: first-turn replays started; user TTFT of turn 1 vs step 12 |
| 22 | `STEP=ud1 ARM=E SET=WW_IDLE_OWN_OUTPUT_FIRST=1 RESEND=drop-reasoning RUN=udxf1` | 7 | Ef cost on a mismatching client: ≤ one replay per session, ΔS ≤ +0.05 s per session vs step 8 |
| 23 | `STEP=udc6 ARM=E` | 9 | **G-b3**: replays started / queued and `skipped_by_reason` (busy, watermark, step_rows) reported; sessions' Σ TTFT within ± 8 % of step 10 or better; `/home` writes vs step 10 reported; no `requests[].own_output_wait_ms` above 250 ms for a step under the bound |
| 24 | queue `QMT E`, `QMT2 E` | 10 | multi-turn GSM8K 169 and chained 190 (session N), ± 2 points |
| 25 | `STEP=select KIND=own-exact SRC=E` (from steps 12–13), `STEP=cold ARM=KE PICK=1 KIND=own-exact` | 3.5 | **identity: restored = cold** (a mismatch stops the session) |
| 26–27 | `STEP=guard ARM=E PHASE=c1\|c6` | 2 × 8 | C1 / C6 404k within ± 8 % of session L; digests unchanged |
| 28 | `STEP=end` | 5 | production restored, smoke, tiers deleted |

Cuts if over budget: steps 6–7 and 16–17 (the seed-1000 halves) first, then step 22.

**Gates and verdict:**

| Gate | Pass |
|---|---|
| Identity | restored = cold on the KE pick; guard digests unchanged; GSM8K within ± 2 points |
| Speed (exact clients) | steps 12–17: every session ΔS ≤ 0 within noise on both seeds and halves; user TTFT median ≤ 0.30 s |
| Cost (mismatching clients) | steps 18–19: every session ΔS ≤ +0.05 s, no replay started, no wait recorded |
| Load (G-b3) | step 23: sessions within ± 8 % of W or better; skip reasons observable; RAM watermark skips > 0 or held bytes ≤ 50 % of the tier |
| Guards | C1 / C6 ± 8 % |

Promote `WW_IDLE_OWN_OUTPUT=1` (with the round 3 defaults) when every gate passes: production env, profile, template
and live, per the leave-service-on-best-config rule. `Ef` (`FIRST=1`) is promoted instead of `FIRST=0` only if step
21 gains on turn 1 and step 22 passes the cost gate. A failed cost gate keeps the flag off and reopens the
admission-overlap option (note §10.2, "Overlap on a second stream").

### 6.1 Session P amendments (2026-12-12, before GPU time)

Image `white-whale:70dfce5` (`perf/prefill-round3` = `origin/main` `70dfce51`: round 3 with the review fixes, the paged
`white-whale top`). Changes to §6, from the review ([own-output-r3 review](../../../docs/notes/own-output-r3-2026-12-12-review.md))
and from what a held boot can measure:

- **Arms:** W, E and **EF** = a separate E boot with `WW_IDLE_OWN_OUTPUT_FIRST=1` in the boot env (a runtime flip on
  the E boot would re-run prompts the tier already holds: session N's invalid Es arm).
- **Per boot, same order:** `ud1`, `udx1` (`ud1 RESEND=drop-reasoning`, the first-check step right after `ud1`), `ud2`,
  `udx2`, `udt1a`, `udt1b`, `udt2a`, `udt2b`, `udn-a` / `udn-b` (the fixture's own gap: `udsa` / `udsb` with
  `USER_DELAY=0 SEED=777`; greedy re-runs of `ud1` / `ud2` would restore every prompt), `udm1` (M4, `SEED=4242`),
  `udm1s` (its drop-reasoning client alone, `SEED=4243`), `udc6` (W and E only).
- **M3, Codex-like gate:** on E `udx1` / `udx2`: `replays_started` = 0 and `waits` = 0 (the `/metrics` `own_output`
  diff of the step), `skipped_by_reason.unproven + mismatch` = the finished responses, ΔS against W within ± 8 % of
  W's Σ. `--max-session-delta 0.05` is reported, not gated.
- **M4, mixed arm:** `udm1` = `--clients 2` at T 1, client 0 exact, client 1 drop-reasoning (`app_build.py --resend
  exact,drop-reasoning`, a mode per client). Gate for client 1 on E (and EF): no `own_output_wait_ms` > 0 on its
  requests and its user / all TTFT within ± 5 % of the same client on W's `udm1` (the arm-free reference: same
  prompts, same concurrency). `udm1s` (client 1 alone) gives the solo number on each arm.
- **EF promotion:** only if EF's turn-1 user TTFT gains on the exact client and the drop-reasoning client (`udx*`, `udm1`
  client 1) is flat against E.
- **Identity:** the first check's KE pick from E's `ud1` (`select KIND=own-exact SRC=E SRC_STEP=ud1,ud2`), QMT / QMT2
  on the E boot, guards C1 / C6 on E.
- `HOLD_MAX_S=14400` on every boot (a bracket boot holds ~90 min; the 3600 s default would restore production mid-arm).

## 7. Round 4 (separate session, after its build)

Phase 3 ran as [session P](../../reports/session-p-20261212.md): exact, cost gates pass, speed gate fails. Round 4
(note [§12](../../../docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md#12-round-4-built-branch-featureown-output-r4-2026-12-11-cpu-only))
is built on branch `feature/own-output-r4` (CPU only). It makes three changes:
- `WW_IDLE_OWN_OUTPUT_MAX_ROWS` defaults to 24,576;
- the prompt proof: a conversation whose first finished prompt already shows a re-sent reasoning in a tool-call turn
  is credited before any re-send was checked (`/metrics` `own_output.prompt_proofs`);
- the `planning-tools` fixture (`h1t` / `h2t` halves); the Codex-like client also drops the frozen history's
  reasoning (`app_build.py resent_history`), so its prompts match a real Codex.

The restore at 36,864 after a length stop is the chunk grid, not a missing store (note §12.3): nothing to measure
apart from the replay's cap. Image: `deploy/build-image.sh host` on that branch → `white-whale:<sha>` (`WW_IMAGE`).
Budget ~3.5 h (~190 min of steps, 6 boots).

**Arms** (boots as §6.1: separate cold boots, `HOLD_MAX_S=14400`, round 4 defaults: `FIRST=0`, step rows 1,024,
watermark 50 %, max rows 24,576):

| Arm | Env on top | Purpose |
|---|---|---|
| **W** | – (production's schedule) | control |
| **E** | `WW_IDLE_OWN_OUTPUT=1` | round 4 at its defaults |
| **KE** | E, cold pick | identity re-check (the replay compute is unchanged; the KE pick includes a prompt-proof turn-0 replay) |

**Steps per boot, same order on W and E** (`STEP=<step> ARM=<arm>`; `TASKS=` overrides the task list, `RUN=` names
the output):

| # | Step | Purpose |
|---:|---|---|
| 1 | `ud1`, `ud2` | planning halves, 2 s think time: the prompt proof from the 40k frozen history (turn 0 replays) and the length-stop replays under 24,576 |
| 2 | `ud1 TASKS=plan-configurator-state-tools,plan-fastapi-review-tools RUN=udp1`, the same with `h2t`'s tasks as `udp2` | planning-tools halves: first requests end in tool calls |
| 2b | the same two steps with `HISTORY=0` (`RUN=udp1h0`, `udp2h0`) | review r4 F2: no frozen history, so the prompt proof cannot fire (`prompt_proofs` = 0); only the tool round trip proves the conversation, as in a fresh real session |
| 3 | `udx1`, `udx2` (`RESEND=drop-reasoning`) | Codex-like client: its history now has no reasoning either (new prompts: W is the in-session control) |
| 4 | `udt1a`, `udt1b`, `udt2a`, `udt2b` | T 1, two seeds × two halves |
| 5 | `udp1`, `udp2` at T 1: `udt1a TASKS=<h1t> RUN=udpt1a`, `udt2b TASKS=<h2t> RUN=udpt2b` | planning-tools at T 1, one per seed |
| 6 | `udm1`, `udm1s` (`SEED=4242`, `4243`) | mixed exact + drop-reasoning client (M4) |
| 7 | `udc6` (W and E only) | six sessions, G-b3 |
| 8 | E only: `select KIND=own-exact SRC=E SRC_STEP=ud1,ud2`, then `STEP=cold ARM=KE PICK=1 KIND=own-exact`; `QMT E`, `QMT2 E`; `guard PHASE=c1`, `guard PHASE=c6` | identity, quality, guards |
| 9 | `STEP=end` | production restored |

Cuts if over budget: step 5, then `udt2a` / `udt2b` (keep one seed per half: two samples).

**The per-request matched criterion** (`turn_ttft.py closed-pair W/<run>.jsonl E/<run>.jsonl --matched`,
`matched_compare`). It replaces session P's medians of n = 4 user turns, which text divergence dominated (`udt2b`:
a length stop on E where W made tool calls):
- **Pairing:** each E request against the same request on W: same key `<task>/<turn>.<request>` and same prompt
  length, so the conversation is identical up to that request. A diverged request is `unmatched` (reported, not
  scored).
- **Per class:** matched n, median TTFT on each arm, median of the paired deltas.
- **Per session:** matched ΔS = Σ (E − W) over the matched requests. The all-request ΔS of `closed_compare` is
  reported beside it.

**Gates and verdict:**

| Gate | Pass |
|---|---|
| Identity | restored = cold on the KE pick; guard digests unchanged; GSM8K within ± 2 points |
| Speed (exact clients) | steps 1, 2, 4, 5: matched user-turn median delta < 0 **and** matched user median on E ≤ 0.30 s on both halves and both seeds; no session's matched ΔS above +8 % of its W sum; all-request ΔS reported |
| Prompt proof | exact-client steps: `prompt_proofs` > 0 and ≤ the number of tasks (one per conversation; more shows review r4 F1 on a fixture); step 2b: `prompt_proofs` = 0 and the matched user-turn criterion reported separately; and `skipped_by_reason.unproven` below session P's (2 per run on `ud1` / `ud2`); planning-tools steps: first tool continuation `resends_matched`; `replays_capped` = 0 |
| Cost (Codex-like, unchanged from §6.1 M3) | `udx1` / `udx2` on E: `replays_started` = 0, `waits` = 0, **`prompt_proofs` = 0**, `skipped_by_reason.unproven + mismatch` = the finished responses, ΔS within ± 8 % of W's Σ |
| Mixed (unchanged from §6.1 M4) | `udm1` client 1 on E: no `own_output_wait_ms` > 0, user / all TTFT within ± 5 % of W's `udm1` client 1 |
| Load (G-b3) | `udc6`: sessions within ± 8 % of W or better; `/home` writes reported |
| Guards | C1 / C6 ± 8 % |

Promote `WW_IDLE_OWN_OUTPUT=1` with the round 4 defaults when every gate passes: production env, profile, template and
live, per the leave-service-on-best-config rule. A Codex-like step with `prompt_proofs` > 0 is a defect of the
detection rule: it stops the verdict.

## 8. Round 5 (separate session, after its build)

Round 4 ran as [session R](../../reports/session-r-20261213.md): exact, fast, two cost gates fail. Round 5 (note
[§14](../../../docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md#14-round-5-built-branch-featureown-output-r5-2026-12-12-cpu-only))
is built on branch `feature/own-output-r5` (CPU only). Two changes:
- an exact re-send proves a conversation only when the re-sent turn carried a non-empty reasoning; an exact re-send
  of an empty-reasoning turn is neutral (`/metrics` `own_output.resends_neutral`);
- no idle replay step starts while a generation request has arrived but is not queued yet (`own_output.yields`).

Session R's speed, prompt-proof, load and guard results stand (the replay compute is unchanged). This session re-runs
only the failed gates, plus the first check and the identity on the new image. Image: `deploy/build-image.sh host` on
that branch → `white-whale:<sha>` (`WW_IMAGE`). Budget ~1.5 h (~70 min of steps, 3 boots).

**Arms** (separate cold boots as §6.1, round 4 defaults: `FIRST=0`, step rows 1,024, watermark 50 %, max rows 24,576):

| Arm | Env on top | Purpose |
|---|---|---|
| **W** | – (production's schedule) | in-session control |
| **E** | `WW_IDLE_OWN_OUTPUT=1` | round 5 at its defaults |
| **KE** | E, cold pick | identity re-check |

**Steps per boot, same order on W and E:**

| # | Step | Purpose |
|---:|---|---|
| 1 | E only: `ud1` | first check: `prompt_proofs` 2, the turn-0 replay `from=37888 rows=8192`, turn 1 restored at 46,080 (session R: 0.225 s), `resends_neutral` reported |
| 2 | `udx1`, `udx2` (`RESEND=drop-reasoning`) | the Codex-like gate |
| 3 | `udm1`, `udm1s` (`SEED=4242`, `4243`) | the mixed gate |
| 4 | E only: `select KIND=own-exact SRC=E SRC_STEP=ud1`, then `STEP=cold ARM=KE PICK=1 KIND=own-exact`; `guard PHASE=c1` | identity, one guard |
| 5 | `STEP=end` | production restored |

**Gates and verdict:**

| Gate | Pass |
|---|---|
| First check | step 1 as session R (`prompt_proofs` 2, the 8,192-row replay, turn 1 restored at 46,080); `resends_neutral` and `yields` reported |
| Identity | restored = cold on the KE pick (session R sha `f448429daaeb` if the same pick); guard C1 digest unchanged |
| Cost (Codex-like) | `udx1` / `udx2` on E: `replays_started` = 0, `waits` = 0, `prompt_proofs` = 0, `resends_matched` = 0; an empty-reasoning re-send shows as `resends_neutral`, not a proof; ΔS within ± 8 % of W's Σ, or explained by text divergence (request counts differ) with no replay run |
| Mixed | `udm1` / `udm1s` client 1 on E: no `own_output_wait_ms` > 0; user / all TTFT within ± 5 % of W's client 1 |

Promote `WW_IDLE_OWN_OUTPUT=1` with the round 4 defaults when every gate here passes (session R's other gates
stand): production env, profile, template and live, per the leave-service-on-best-config rule. A Codex-like step
with `replays_started` > 0 or a mixed step with a wait > 0 stops the verdict; record the request ids and the
`own-output replay` log lines.
