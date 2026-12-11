# Bracket plan: turn-TTFT round 2 — resident-first cold experts, turn steps re-bracket, own-output reuse (2026-12-11)

**Phase 1 ran 2026-12-11 as [session L](../../reports/session-l-20261211.md):** rank 1 and turn steps promoted, rank 2 rejected. Phase 2 is open.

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

**Budget.** Phase 1 ~2.9 h (~150 min of steps + ~12 boots × 1.5 min). Phase 2 ~3.2 h (~180 min of steps + ~10 boots), a separate session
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

### 0.2 Phase 2 build (after the phase 1 verdict)

**Option (b), `WW_PREFIX_TURN_ENDS=1`** (needs `WW_PREFIX_TURN_STEPS=1`):
- End clips, B = floor64(index after `<｜end▁of▁sentence｜>` + 1), greedy over starts ∪ ends with gap m.
- The idle replay of a finished response targets E_k from the request's `last_prefix`. The 32,768 cap does not
  apply to output-only replays, and length stops are included.
- Delta snapshot at E_k (parent = the request's `last_prefix`).
- `WW_PREFIX_TURN_ENDS_REPLAY=solo|any`: `solo` replays only when no other session is resident.
- Counters `restores_turn_end`, `turn_end_replays`, `turn_end_replay_rows`, `turn_end_misses` (tokens differ at
  E_k).

**Option (a), `WW_PREFIX_OWN_OUTPUT=1`** (opt-in, new output class):
- At response end, a delta snapshot of the live session at its last fed position N, in key namespace `own-v1`
  (rows above the request's `last_prefix`, window, DSpark sidecar; parent pinned). One per session, replaced at the
  next response.
- Restored when the next prompt's ids up to N equal the stored ids.
- Counters `own_restores`, `own_misses`, `own_bytes`.
- Runtime-switchable, idle-only.

**Probes (CPU-built):**
- `quality_chain.py`: chained GSM8K, so each history holds the model's **own** answers. 50 chains × 4 questions,
  greedy, thinking off, `--conc 4`. Per question: answer, correct, sha. `--compare A B` gives accuracy, flips and
  identical texts.
- `needle_own.py`: turn 1, the model summarises a ~30k-token document with 4 needles (~1–2k-token answer); turn 2
  asks for 2 needles (from the document) and 1 fact (from its own summary). 8 documents, greedy.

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

## 4. Phase 2 (separate session, after the §0.2 build; runtime arms on BA-or-promoted production)

| Arm | Env (on top of the phase 1 winner) | Purpose |
|---|---|---|
| **W** | winner | control |
| **E** | `WW_PREFIX_TURN_ENDS=1 WW_PREFIX_TURN_ENDS_REPLAY=any` | exact own-output replay (b) |
| **Es** | as E, `=solo` | p95-safe variant |
| **O** | `WW_PREFIX_OWN_OUTPUT=1` | own-output snapshot (a), new class |
| **KE / KW** | E / W, one boot per pick | restored = cold under end clips; cold cost of end clips |

| # | Step | Boot / flips | Command | ~min | Gate / reads |
|---:|---|---|---|---:|---|
| 1 | boot W, pair-a, pair-b | W | chains t1a / t1b | 1.5 + 14 | control |
| 2 | boot E, g1, pair-a, pair-b | E | `P` H1 greedy, chains | 1.5 + 4.5 + 14 | g1 = W g1 only where no end clip applies (single-turn guards); `restores_turn_end` / eligible ≥ 60 %; ΔS |
| 3 | E long-gap | E | `P` H1 `--temperature 1 --seed-base 20261210 --tool-delay 1.5` (and the user gap at 1.5 s if `app_build.py` exposes it; else tool turns only) | 6 | replay-fits-gap class TTFT (model: tool ~0.20, user ~0.27) |
| 4 | KE1, KE2, KW1, KW2 | one boot each | `resend --expect-cold` of an end-clip-restored request | 4 × 3 | **restored = cold** (sha); end-clip cold cost KE − KW |
| 5 | def2a, def2b | E, then flip `REPLAY=solo` (Es) | default set `--clients 2` | 4 × 8 | other client's p95 ≤ 0.34 s (session F) on E or Es |
| 6 | boot O, pair-a, pair-b | O | chains | 1.5 + 14 | `own_restores` / follow-ons ≥ 70 %; ΔS |
| 7 | O-pair | fresh O boot | chains again | 1.5 + 14 | determinism: texts = step 6 (T = 1 seeded) |
| 8 | quality | O, then flip `WW_PREFIX_OWN_OUTPUT=0` | `quality_chain.py --out ...` both; `needle_own.py` both | 2 × 8 + 2 × 5 | accuracy within ± 2 points (200 Q), flips ≤ 2:1 one-sided, needles kept, 0 tool-call errors in steps 6–7 |
| 9 | guards | O and E (flag-on boots) | `PHASES=c1`, `PHASES=c6` | 4 × 8 | ±8 %; single-turn digests unchanged |
| 10 | end | – | `STEP=end` | 5 | |

**Phase 2 verdict:**

| Arm | Promote if | Kill if |
|---|---|---|
| E (or Es) | restored = cold, end-clip restores ≥ 60 %, session criterion vs W, C2 p95 ≤ 0.34 s | any of these fails |
| O | determinism, quality, hit rate and the session criterion hold; stays **opt-in** until the user accepts a new output class | any of these fails |
| H (hybrid: E for outputs ≤ 2,048 tokens + O above) | only after both E and O pass on their own | – |

## 5. Production

- Restored by the driver's exit trap (`tools/ww up`), then the smoke (`pong`; through LiteLLM when `LITELLM_BASE` is set).
- Private tiers are deleted.
- `/home` free space is recorded before and after.
- Production stays on `white-whale:a56ac98` unless a promotion above is decided. A promotion follows the
  leave-service-on-best-config rule: compose + profile + template + live.
