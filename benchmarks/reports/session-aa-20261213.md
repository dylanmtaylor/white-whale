# Session AA: normaliser prefetch promoted; protect re-test fails again; no room for the adaptive cache (2026-12-13 04:54 – 08:50 PST host clock)

GPU session for three plans:

- the [split-verify normaliser](../harness/plans/verify-normaliser.md) (round-2 item 2);
- the [protect re-test](../harness/plans/burst-order-bracket.md#85-re-test-rr--chain--protect-on-the-fixed-image-plan-2026-12-13)
  on the fixed chain store;
- the [expert-miss plan](../harness/plans/planning-cold-plan.md), steps 1–3 (round-2 items 3 and 5).

Image `white-whale:3e03ef8` = origin/main `3e03ef82`. Raw data:
[results/agents/session-aa-20261213/](../results/agents/session-aa-20261213/).

**Verdict:**

- **Promoted: `WW_SPEC_VERIFY_PREFETCH=8`.**
  - Planning C1 T = 1 step **−0.20 ms** (seed 1000) and **−0.15 ms** (seed 20261210) against the control average.
  - Texts and `spec_sampling` counters identical in every arm.
  - Every lever arm beat the −0.08 ms bar at both seeds. Prefetch 16 and hoist + prefetch 16 are within 0.03 ms of
    prefetch 8 at both seeds, so the simplest one is promoted.
  - The hoist alone (`WW_SPEC_VERIFY_HOIST_Q=1`) gives −0.12 / −0.10 ms and stays off.
- **GPU identity tests pass:**
  - the split kernel: 0 of 6,720 rows differ;
  - end to end: every arm's committed tokens equal the control's, and `verify_hoist_declined` is 0.
- **G-0 passes on the image:**
  - prime = `PRIME_REF`, coding prime = `A1_TURN1`, C1 3/3;
  - planning `c72046787758` with turn steps on, `2bb91304ddcd` with the harness pins;
  - the r82 digests on both burst boots.
- **Not promoted: `WW_PREFIX_PROTECT_LAST=1`** (one pair, R1 P1).
  - The fix works for the essays: pass 2 restores 3/3 from RAM/disk (session X: 0/6) in 0.79 s.
  - The C6 wave is flat: +0.5 %, 6/0 from RAM.
  - The own-output gate fails as in session X: image hits 4 against 5, fallbacks from disk **11 against 2**, user turns
    +0.36 s mean (paired, 28/28 texts equal). With protection on, 37 own-output stores are kept out of RAM (none without).
  - The second pair (R2 P2) was dropped: the gate needs both samples, and P1 already fails it.
- **g2 (adaptive cache) killed by the room probe:**
  - `capacity_free_mib` is 1,039–1,215 MiB per GPU in 11 of 12 control halves (2,048 in one);
  - room beyond headroom + reserve is −1.0 to −2.0 GiB per GPU, and `above_budget` stayed 0.
- **g1 hold-out passes the screen, boot B not run (time):**
  - the seed-1000 plan cuts the seed-20261210 misses by **35.1 %** in the simulation (in-sample 35.2 %), above the
    30 % screen;
  - the two-seed `plans/cold-planning.json` is built and committed;
  - the simulation stays below the 40 % kill line, so boot B (measured misses) is the next session's question.
- Production rolled to `white-whale:3e03ef8` with fifteen flags, verified. Xid 519 → 519; no fatal lines.

## Setup

| Item | Value |
|---|---|
| Code | `perf/prefill-round3` = origin/main `3e03ef82`; branch `session/aa-20261213` for the records |
| Image | `white-whale:3e03ef8` (`sha256:86205b2fc91e`), `flock /tmp/ww-cargo.lock ... deploy/build-image.sh host white-whale:3e03ef8` (`CARGO_BUILD_JOBS=8 nice -n 10`; incremental, 2 min); test binaries `cargo test --no-run` after it |
| Production before | `white-whale:7e6a429`, fourteen flags; idle before the stop (`idle_check.py`) |
| Drivers | [`run.sh`](../results/agents/session-aa-20261213/run.sh), [`hold_v.sh`](../results/agents/session-aa-20261213/hold_v.sh), [`hold_burst.sh`](../results/agents/session-aa-20261213/hold_burst.sh) (session X's), [`hold_st.sh`](../results/agents/session-aa-20261213/hold_st.sh), [`common.sh`](../results/agents/session-aa-20261213/common.sh); analysis [`v_table.py`](../results/agents/session-aa-20261213/v_table.py) ([`v_table.txt`](../results/agents/session-aa-20261213/v_table.txt)), [`p_table.py`](../results/agents/session-aa-20261213/p_table.py) ([`p_table.txt`](../results/agents/session-aa-20261213/p_table.txt)), session X's `x_tbl.py`, `own_attr.py`, `own_pair.py` |
| Xid / `/home` | 519 at the start and the end; 174 GiB free at the start, 149 GiB lowest (boot V), 170 GiB after the stats boot; every private tier deleted |
| Production downtime | 04:59 – 08:21 (tests and harness boots), then the roll at 08:23 (~1.5 min) |

| Time | Stage |
|---|---|
| 04:54 – 04:59 | image + test binaries (CPU) |
| 04:59 – 05:03 | GPU identity tests (`tools/test_gpu.sh`, production stopped) |
| 05:04 – 07:19 | boot V: harness arms C B C = G-0, planning greedy digest, normaliser bracket |
| 07:19 – 07:53 | burst boots R1 (rr + `chain`), P1 (+ protect) |
| 07:54 – 07:58 | R2: released during its C6 phase, data not used |
| 07:59 – 08:21 | stats boot ST |

## 1. GPU identity tests (normaliser levers)

| Test | Result |
|---|---|
| `spec_verify_split_kernel_matches_the_single_block` ([log](../results/agents/session-aa-20261213/T-kernel.log)) | **0 / 6,720 rows differ** (40 cases × block counts × plain / prefetch 8 / 16 / hoisted; draft rows accepted 118, residual draws 53) |
| `cuda_spec_sampling_verify_split_matches`, production.env exported ([log](../results/agents/session-aa-20261213/T-e2e.log)) | passed (219.6 s). One session (363 steps) and two concurrent sessions (368 / 361 steps): every arm's committed tokens and `spec_sampling` counters equal the control's |

G3 counters in the end-to-end test:

- `verify_hoisted_rounds` = `verify_split_rounds` (348 / 629) on every hoist arm with the split;
- `verify_prefetch_rounds` = `verify_split_rounds` on every prefetch arm;
- the hoist without the split counts 0 rounds (the levers act only under the split);
- `verify_hoist_declined` = 0 in every arm.

## 2. G-0 (boot V and the stats boot)

Boot V: `PRIME=cold`, `BOOT_ENV=WW_PREFIX_TURN_STEPS=1`, harness arms `C B C`
(`B` = `WW_SPEC_VERIFY_HOIST_Q=1,WW_SPEC_VERIFY_PREFETCH=16`), phases `c1,plan1`.

| Check | Result |
|---|---|
| Prime (six 404k) | 182.6 s, hashes = `PRIME_REF` |
| Coding prime | 207.1 s, hashes = `A1_TURN1` (2,424,704 reused tokens) |
| C1 404k, `C` / `B` / `C` | 3/3 hashes each; 19.49 / 19.80 / 19.82 ms (control spread 1.7 %; greedy: the levers do not run) |
| `plan1`, `C` / `B` / `C` | 1/1 hash each; 190.2 / 190.5 / 190.9 tok/s |
| Planning greedy, turn steps on (boot V hold) | `d270793ab7a6` / `0599cd31d267` / `458c6f3c5ae2` / `ff26ebf2dfeb` = **`c72046787758`** |
| Planning greedy, harness pins (stats boot ST, after the stats copy) | `bd69ad3e1899` / `f2c88bd52bba` / `2c10e19dcca4` / `276dd8351570` = **`2bb91304ddcd`** |
| r82 digests (burst boots R1, P1) | prime = `PRIME_REF`, C6 waves 0–2 = `A1` on both |

## 3. Normaliser bracket (boot V, held)

Planning C1 T = 1, halves A + B per arm, runtime flips, one held engine.

- Arm order: seed 1000 `W C H P8 P16 B C`; seed 20261210 `W C B P16 P8 H C` (W = discarded control).
- Step ms = decode s / batch steps; Δ against the average of the seed's two controls.
- [`v_table.txt`](../results/agents/session-aa-20261213/v_table.txt).

| Arm | Flags | Seed 1000: step ms | Δ ms | Δ tok/s | Seed 20261210: step ms | Δ ms | Δ tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| C (first) | – | 15.914 | +0.091 | −0.58 % | 16.339 | +0.006 | −0.03 % |
| H | `WW_SPEC_VERIFY_HOIST_Q=1` | 15.701 | −0.121 | +0.77 % | 16.237 | −0.097 | +0.60 % |
| **P8** | `WW_SPEC_VERIFY_PREFETCH=8` | 15.618 | **−0.204** | +1.30 % | 16.187 | **−0.147** | +0.91 % |
| P16 | `WW_SPEC_VERIFY_PREFETCH=16` | 15.615 | −0.208 | +1.33 % | 16.186 | −0.148 | +0.91 % |
| B | hoist + prefetch 16 | 15.591 | −0.232 | +1.48 % | 16.189 | −0.145 | +0.89 % |
| C (last) | – | 15.731 | −0.091 | +0.58 % | 16.328 | −0.006 | +0.03 % |
| Control average | | 15.823 (168.23 tok/s) | | | 16.334 (166.85 tok/s) | | |

- **G2 (T = 1 identity):** within each seed every arm's four task hashes are equal (seed 1000 `a00d51ba1188` /
  `ad56ecebb841` / `583255b1e98f` / `23101452df48`; seed 20261210 `d7830b52e464` / `b5664005cd11` / `c4a358ce880c` /
  `d8386ce87f1e`). Tokens per step 2.662 / 2.725 in every measured arm. `spec_sampling` steps, proposed, accepted and
  residual resamples are equal across arms (seed 1000: 21,001 / 59,482 / 35,791 / 12,834; seed 20261210: 31,362 /
  91,223 / 55,531 / 19,179).
- **G3 (the arm ran):** `verify_hoisted_rounds` = `verify_split_rounds` on H and B; `verify_prefetch_rounds` =
  `verify_split_rounds` on P8, P16 and B; 0 on the controls; `verify_hoist_declined` 0 everywhere.
- **G1:** see section 2. **G4:** Xid 519 → 519, no fatal lines.
- **Noise:**
  - seed 1000's controls differ by 0.18 ms, a downward drift in run order (arms ran C H P8 P16 B C);
  - seed 20261210 ran the reverse order with flat controls (0.011 ms apart), and every lever arm still sits
    0.10–0.15 ms below both;
  - the drift therefore inflates the seed-1000 deltas but does not make them.
- **Decision (plan step 3):**
  - every lever arm is at −0.08 ms or better at both seeds;
  - the best arm is B (−0.232 / −0.145);
  - P8 is within 0.03 ms of it at both seeds (0.028 / 0.002), and so is P16, so the tie goes to the simplest: one flag,
    the shallower unroll. **Promote `WW_SPEC_VERIFY_PREFETCH=8`.**
  - The hoist alone is ~half the prefetch gain and adds nothing measurable on top of it: it stays off.

## 4. Protect re-test (burst boots, plan §8.5)

Held cold boots with emptied tiers; session X's procedure without the agents probe:

- harness pins plus `WW_PREFIX_PENDING_PIN=0 WW_TIMING_RESTORES=1`;
- the prime, C6 `--rounds 2`;
- the 400k essays' two passes;
- the own-output run: `WW_PREFIX_TURN_STEPS=1` and `WW_IDLE_OWN_OUTPUT=1` by flip, six ~370k agent sessions.

R = `WW_PREFIX_EVICT=chain` (production), P = R + `WW_PREFIX_PROTECT_LAST=1`.
Data: [`p_table.txt`](../results/agents/session-aa-20261213/p_table.txt).

| Gate | R1 | P1 | Plan prediction | Pass |
|---|---:|---:|---|---|
| Prime / C6 hashes | `PRIME_REF` / `A1` | `PRIME_REF` / `A1` | equal | yes |
| First warm C6 wave tok/s | 580.9 | 583.8 (+0.5 %) | within ±3 % | yes |
| Wave 1 / wave 2 restores RAM / disk | 6/0, 6/0 | 6/0, 6/0 | 6/0 | yes |
| Essays pass 2 RAM / disk (last TTFT) | 3/3 (0.88 s) | **3/3 (0.79 s)** | P ≥ R's RAM count (3/3) | yes (session X P: 0/6) |
| Essays pass 2 waves, RAM of 12 | 7 | **12** | R 7, P 12 (note §11.4) | yes |
| Essays pass 2 = pass 1 | yes | yes | – | yes |
| Own-output next turns: image hits | 5 (RAM) | 4 (RAM) | ≥ R's | **no** |
| Own-output fallbacks from disk | 2 (+ 8 from RAM) | **11** | ≤ R's | **no** |
| Own-output TTFT median tool / user | 0.73 / 1.47 s | 1.01 / 1.96 s | – | – |
| Paired P1 − R1 (28/28 texts equal) | – | tool +0.11 s mean, user +0.36 s mean (+0.46 median) | – | – |
| `victims_protected` (C6) / `kept_out` (own-output run) | 0 / 0 | 7 / **37** | – | diagnostic |

- **What changed with the fix:** the essays' pass 2 is now exactly the replay's prediction (note §11.4): prime 3/3
  for both arms, waves 12/12 from RAM with protect against 7/12 without. The hand-over fix does what §11 predicted.
- **What did not:** the own-output check is the same as session X's P (4 hits, 11 from disk).
  - During the own-output run, P keeps 37 stores out of RAM; R keeps none.
  - Six protected `last_prefix` entries of ~370k sessions fill most of the 6 GiB tier, so the idle replay images
    land on disk.
  - The fix keeps protection across a restore. It does not make room for the next image.
- **Decision:** not promoted (the own-output gate fails). R2 / P2 dropped (one failing pair decides; the gate is on
  both samples). R2 was released during its C6 phase; its partial data are not used.

## 5. Expert misses (plan steps 1–3)

### Step 1: stats boot and the hold-out screen

- Boot ST: `PRIME=none`, `WW_EXPERT_STATS=/prefix/expert-stats.json`, harness pins.
- Planning T = 1 halves A + B at seed 20261210, then 70 s, then the copy
  ([`ST/runs/expert-stats.json`](../results/agents/session-aa-20261213/ST/runs/expert-stats.json)).
- Simulation ([`sim/`](../results/agents/session-aa-20261213/sim/)), `--rows 2.85 --draft-slots 288`, coding phase 2,000
  steps then planning 4,000:

| Plan | Built from | Scored on | Misses per step: `cold-local` → plan | Reduction |
|---|---|---|---|---:|
| `p1000` | coding × 1 + seed 1000 × 1 | seed 1000 (in-sample) | 7.04 → 4.88 | 35.2 % |
| `p1000` | same | **seed 20261210 (hold-out)** | 7.59 → 5.29 | **35.1 %** |
| `cold-planning.json` (final) | coding × 1 + seed 1000 × 0.5 + seed 20261210 × 0.5 | seed 1000 / 20261210 | 7.04 → 4.89 / 7.59 → 5.31 | 35.2 / 35.0 % |
| `cold-planning.json` (final) | same | coding only (4,000 steps) | 0.38 → 0.64 (second half 0.16 → 0.20) | −68 % (more misses) |

- The hold-out loses nothing against in-sample (the review expected it to shrink), so the screen (≥ 30 %) passes.
- `plans/cold-planning.json` is the two-seed plan now (cold routing share: seed 1000 2.93 %, seed 20261210 3.18 %,
  coding 1.17 %; the provisional one-seed file is kept as `sim/cold-planning-provisional.json`).
- The simulation stays below the 40 % kill line, which applies to **measured** misses (review item 2).
- The simulation also overstates today's misses: the bracket's controls measured 5.8–6.5 per step (sim 7.0–7.6).

### Step 2 (g1 boot B): not run

Dropped for time. Boot B needs a cold prime plus two seeds of arms (~1 h) with production down. It is the first item
of the next session.

### Step 3: room probe (g2)

Read in the normaliser bracket's control and W halves (production settings, after a cold prime and planning
work; [`v_table.txt`](../results/agents/session-aa-20261213/v_table.txt) "room probe").

| Quantity | Value |
|---|---|
| `expert_cache.capacity_free_mib` (sum of both GPUs), 12 halves | 2,078–2,430 in 11; 4,096 in one (W, half B, seed 20261210) |
| Per GPU (driver `mem_total − mem_used`) | 1,037–1,255 MiB in 11 halves, 2,207–2,241 in one |
| Room per GPU = free / 2 − 1,024 (headroom) − 2,048 (reserve) | **−2.03 to −1.86 GiB** (−1.0 GiB in the one) |
| `above_budget` | 0 in every half |

**g2 killed** (room below 1 GiB per GPU in every control half), as the review expected (finding 2). Its G arms and
guards were not run. Reopen trigger: a change that frees ≥ 4 GiB per GPU at planning contexts (the simulation's +4 GiB
point), without lowering the reserve.

## 6. Production roll

- **Image:** `white-whale:latest` and `ds4-flash-rs:ww-env-latest` moved to `white-whale:3e03ef8`.
- **Settings (fifteen flags):**
  - `WW_SPEC_VERIFY_PREFETCH=8` in `deploy/profiles/tp2-prefill.yml` (default 8);
  - `benchmarks/harness/production.env` (+1 line; `override.yml` regenerated);
  - the `ADDED_AFTER_RENAME` lists (`src/env_registry/tests.rs`, `tests/test_ww_env.py`; `env_registry` tests 8/8,
    `tests.test_ww_env` OK);
  - `tools/configuration.toml` (status active, note) + CONFIGURATION.md;
  - the workstation's rotation template plus its sync (committed in that repository).
- **Restart:** `model-cli stop`, then `model-cli switch white-whale`.
- **Verified:**
  - container healthy, image `sha256:86205b2fc91e`, `/health` 200, `tools/ww status` ok;
  - `/admin/flags`: `WW_SPEC_VERIFY_PREFETCH=8`, `WW_SPEC_VERIFY_SPLIT=64`, `WW_PREFIX_EVICT=chain`,
    `WW_PREFIX_RESTORE_ASYNC=1`, `WW_TOKENIZER=fast`, `WW_PDL=1`; hoist and protect unset;
  - a T = 1 chat request answers, with `verify_prefetch_rounds` = `verify_split_rounds` (15) in `/metrics`.
- **Rollback:** `WW_SPEC_VERIFY_PREFETCH=` through `/admin/flags`, or `white-whale:7e6a429` with the profile line
  reverted. No prefix-tier wipe: the prompt path is unchanged.

## 7. What is next

- g1 boot B ([plan](../harness/plans/planning-cold-plan.md) step 3) with the committed two-seed plan:
  - cold prime identity first;
  - kill at < 40 % fewer **measured** misses at either seed.
- Protect: needs room for the next image, not longer protection. Two options:
  - protect only until the conversation's next image is stored;
  - count protected bytes against a cap (e.g. ≤ half the tier).
  - Re-test with the own-output check first, the essays second.
- Round-2 order after this session: step 4 (fusion groups), step 3 (g1 boot B), step 9, step 8.

## Files

| File | What |
|---|---|
| `T-kernel.log`, `T-e2e.log` | GPU identity tests |
| `V/` | boot V: harness arms (`bracket.txt`, `arms.jsonl`, prime JSONL), `runs/` (planning greedy, T = 1 halves, `/metrics` before / after each, flips, `runs.log`) |
| `R1/`, `P1/` | burst boots (`runs/`: prime, C6, essays, own-output run, tier and own-output log lines, `server.log.gz`) |
| `R2/` | released during its C6 phase (not used) |
| `ST/` | stats boot (`runs/expert-stats.json`, T = 1 halves, planning greedy) |
| `sim/` | `p1000.json`, the hold-out output, `make_plan.txt`, `final-plan-sim.txt`, the provisional plan |
| `production-flags.json`, `production-chat.json`, `production-final.txt`, `roll.log` | the roll's checks |
