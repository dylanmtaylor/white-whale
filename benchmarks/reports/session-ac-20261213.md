# Session AC: planning-weighted cold plan and queue pin promoted; drafter batch select flat (2026-12-13 13:01 – 16:17 PST host clock)

GPU session for three plans:

- the [drafter select in one read-back](../harness/plans/drafter-select.md) (`WW_DRAFT_BATCH_SELECT`, round-2 item 8);
- the [context-restore bracket, round 3](../harness/plans/context-restore-bracket.md#round-3-o_direct-reads-and-queue-pins-featurerestore-direct-2026-12-13),
  the queue-pin-only arm that session AB left unjudged (`WW_PREFIX_QUEUE_PIN` without direct reads);
- the [expert-miss plan](../harness/plans/planning-cold-plan.md), boot B (the planning-weighted cold plan g1,
  round-2 item 3).

Image `white-whale:a6c6072` = origin/main `a6c60726` (`bccab1e8` + `WW_DRAFT_BATCH_SELECT` runtime-switchable, docs).
Raw data: [results/agents/session-ac-20261213/](../results/agents/session-ac-20261213/).

**Verdict:**

- **Promoted: `WW_COLD_PLAN=/plans/cold-planning.json` (g1).**
  - Planning C1 T = 1 measured expert misses per step **−44.5 %** (seed 1000) and **−42.0 %** (seed 20261210)
    against boot V's control average (kill line 40 %).
  - Step **−0.53 / −0.52 ms**, tok/s **+3.5 / +3.4 %**; texts and `spec_sampling` counters identical.
  - Prompt path unchanged: prime `PRIME_REF`, coding prime `A1_TURN1`, C1 3/3, `plan1`, planning greedy
    `c72046787758`.
  - Coding guard (C6 404k right after planning): misses per step 98.4 → 70.5, 490.3 → 539.2 tok/s. The simulation's
    "coding misses about double" did not show.
- **Promoted: `WW_PREFIX_QUEUE_PIN=1`** (two pairs on the essays two-pass fixture).
  - Synchronous fallbacks: controls 1 / 0, pin 0 / 0. The pin counts as exercised: the first control had a fallback.
  - Pass-2 last TTFT 0.77 / 0.83 s against 0.81 / 0.81 s (flat); RAM / disk split of the pass-2 prime 3 / 3 in every
    arm.
  - Hashes = pass 1, prompt tokens equal, C6 = r82 digests, C6 tok/s flat (564.8 / 563.0 against 563.9 / 562.8).
- **Not promoted: `WW_DRAFT_BATCH_SELECT=1`.** −0.009 ms per step at both seeds (bar −0.01; expected −0.018),
  identical texts. Kept off and recorded.
- **G-0 on `white-whale:a6c6072`:**
  - prime = `PRIME_REF`, coding prime = `A1_TURN1`, C1 3/3 (harness arms `C S C`, boot V);
  - planning `c72046787758` with turn steps on (boot V hold);
  - `2bb91304ddcd` with the harness pins (boot RP1, after its read-outs);
  - `plan1` 1/1 in every harness arm.
- **Skipped: step 5 (resident dispatch).** The coordinator's message that `feature/resident-dispatch` was merged
  arrived mid-session. A later message from the user moved step 5 to the next session on a merged main, before
  anything of it ran (no merge, no build, no GPU test).
- **Production rolled to `white-whale:a6c6072` with seventeen flags** (`WW_PREFIX_QUEUE_PIN=1` added, `WW_COLD_PLAN`
  changed), verified. Xid 519 → 519; no fatal lines.

## Setup

| Item | Value |
|---|---|
| Code | `session/ac-20261213` from origin/main `a6c60726` |
| Image | `white-whale:a6c6072` (`sha256:223a8b3c6c7a`); `deploy/build-image.sh host white-whale:a6c6072` (`CARGO_BUILD_JOBS=8 nice -n 10`, incremental, 19 s); no GPU tests, so no test build |
| Host lock | The whole session ran inside one `flock /tmp/ww-cargo.lock` ([`session.sh`](../results/agents/session-ac-20261213/session.sh)): the build, every boot and the roll |
| Production before | `white-whale:bccab1e8`, sixteen flags |
| Drivers | [`session.sh`](../results/agents/session-ac-20261213/session.sh) (stage queue), [`hold_v.sh`](../results/agents/session-ac-20261213/hold_v.sh), [`hold_arm.sh`](../results/agents/session-ac-20261213/hold_arm.sh) (sessions Y / AB), [`hold_b.sh`](../results/agents/session-ac-20261213/hold_b.sh), [`stage.sh`](../results/agents/session-ac-20261213/stage.sh) (roll; its step-5 stages were never run), [`common.sh`](../results/agents/session-ac-20261213/common.sh); analysis [`summ.py`](../results/agents/session-ac-20261213/summ.py), [`t_table.py`](../results/agents/session-ac-20261213/t_table.py) ([`t_table_V.txt`](../results/agents/session-ac-20261213/t_table_V.txt), [`t_table_B.txt`](../results/agents/session-ac-20261213/t_table_B.txt)), [`q_table.py`](../results/agents/session-ac-20261213/q_table.py) ([`q_table.txt`](../results/agents/session-ac-20261213/q_table.txt)), session AB's `analyze.py` |
| Xid / `/home` | 519 at the start and the end; 164 GiB free at the start, 202 GiB at the end; every private tier deleted |
| Production downtime | 13:02 – 16:16 (boots V, RC1, RP1, RC2, RP2, B), then the roll (~1.5 min) |

| Time | Stage |
|---|---|
| 13:01 – 13:02 | image `a6c6072` (CPU) |
| 13:02 – 14:34 | boot V: harness arms `C S C` (G-0, G1), planning greedy, drafter-select T = 1 bracket, coding guard reference |
| 14:34 – 15:21 | queue-pin arms RC1, RP1 (+ planning greedy, harness pins), RC2, RP2 |
| 15:21 – 16:14 | boot B: planning-weighted cold plan, identity, T = 1 at both seeds, coding guard |
| 16:15 – 16:17 | production roll |

## 1. G-0 and G1 (boot V)

Boot V: `PRIME=cold`, `BOOT_ENV=WW_PREFIX_TURN_STEPS=1`, harness arms `C`, `S:WW_DRAFT_BATCH_SELECT=1`, `C`, phases
`c1,plan1`.

| Check | Result |
|---|---|
| Prime (six 404k) | 183.3 s, hashes = `PRIME_REF` |
| Coding prime | 214.7 s, hashes = `A1_TURN1` (2,424,704 reused tokens) |
| C1 404k, `C` / `S` / `C` | 3/3 hashes each; 19.35 / 19.60 / 19.73 ms (greedy: the select path is the same) |
| `plan1`, `C` / `S` / `C` | 1/1 hash each; 190.9 / 191.3 / 191.5 tok/s (G1 of the drafter-select plan passes) |
| Planning greedy, turn steps on (boot V hold) | `d270793ab7a6` / `0599cd31d267` / `458c6f3c5ae2` / `ff26ebf2dfeb` = **`c72046787758`** |
| Planning greedy, harness pins (boot RP1, after its read-outs; `WW_PREFIX_QUEUE_PIN=1`) | `bd69ad3e1899` / `f2c88bd52bba` / `2c10e19dcca4` / `276dd8351570` = **`2bb91304ddcd`** |

The boot-V hold was to run the harness-pin digest itself (flip `WW_PREFIX_TURN_STEPS=0`). A driver bug passed `Z`
instead of the flip spec, so the flip was refused and the run was skipped; RP1 ran the digest instead.

## 2. Drafter batch select (boot V, held)

Planning C1 T = 1, halves A + B per arm, runtime flips on one held engine; order `W C S C` at both seeds (`C S C`
reversed is itself). Step ms = decode s / batch steps, Δ against the average of the seed's two controls.

| Arm | Seed 1000: step ms | Δ ms | Δ tok/s | Seed 20261210: step ms | Δ ms | Δ tok/s |
|---|---:|---:|---:|---:|---:|---:|
| W (discarded) | 16.087 | +0.457 | −2.99 % | 16.474 | +0.286 | −1.82 % |
| C (first) | 15.670 | +0.041 | −0.26 % | 16.193 | +0.006 | −0.04 % |
| **S** (`WW_DRAFT_BATCH_SELECT=1`) | 15.620 | **−0.009** | +0.06 % | 16.178 | **−0.009** | +0.05 % |
| C (last) | 15.588 | −0.041 | +0.26 % | 16.181 | −0.006 | +0.04 % |
| Control average | 15.629 (170.30 tok/s) | | | 16.187 (168.36 tok/s) | | |

- **G2 (T = 1 identity):** per seed every arm's four task hashes are equal and equal to sessions AA / AB's (seed 1000
  `a00d51ba1188` / `ad56ecebb841` / `583255b1e98f` / `23101452df48`; seed 20261210 `d7830b52e464` / `b5664005cd11`
  / `c4a358ce880c` / `d8386ce87f1e`). `spec_sampling` steps / proposed / accepted equal across the arms (21,001 /
  59,482 / 35,791 and 31,362 / 91,223 / 55,531).
- **G3 (the arm ran):** `/admin/flags` read `WW_DRAFT_BATCH_SELECT=1` after the flip and unset on the controls.
  `/metrics` has no batch-select counter on this image, so it cannot confirm the path ran.
- **G4:** Xid 519; fatal-line grep empty.
- **Against interpolated controls:** −0.009 ms at both seeds. The controls drift little (0.08 and 0.01 ms).
- **Decision (plan):** above −0.01 ms at both seeds (−0.0094 / −0.0087), so it stays off. This is half the traced
  −0.018 ms and, at seed 1000, inside the control spread. Reopen only together with the device-side gate (b4).

## 3. Queue pin without direct reads (context-restore round 3, "pin exercised" row)

Held cold boots, `PRIME=none`, emptied private tier, `WW_TIMING_RESTORES=1`, session Y / AB's `hold_arm.sh`
(essays pass 1, pass 2, P3a, P3b, C6 guard). C = production; P = `WW_PREFIX_QUEUE_PIN=1`. The first pair differed by
0.04 s in the pass-2 last TTFT, so a second pair ran.

| Arm | Pass-2 last TTFT (s) | Pass-2 prime RAM / disk (async) | Wave max TTFT p1 / p2 (s) | P3b (s) | Sync reads p1 / p2 / end | Pin taken / evictions refused / capped / held | C6 tok/s (median) |
|---|---:|---|---|---:|---|---|---:|
| RC1 | **0.81** | 3 / 3 (3) | 3.60, 2.45 / 0.72, 0.71 | 0.69 | **1** / 1 / 1 | – | 563.9 |
| RP1 | **0.77** | 3 / 3 (3) | 3.44, 2.48 / 0.74, 0.71 | 0.68 | 0 / 0 / 0 | 39 / 3 / 0 / 0 | 564.8 |
| RC2 | **0.81** | 3 / 3 (3) | 3.32, 2.38 / 0.72, 0.72 | 0.67 | 0 / 0 / 0 | – | 562.8 |
| RP2 | **0.83** | 3 / 3 (3) | 3.27, 2.51 / 0.72, 0.70 | 0.70 | 0 / 0 / 0 | 39 / 2 / 0 / 0 | 563.0 |

- **Identity:** in every arm pass 2 (prime and both waves) = pass 1 per client, prompt tokens equal (400,949 …
  401,064), C6 rows = the r82 digests (`A1`).
- **Counters:** `prefix_restore_async` `failed` 0, `unused` 0 in every arm; pins all released (`held` 0 at the end),
  `capped` 0.
- **Pin exercised:** RC1's one synchronous fallback (139.6 ms) was in pass 1, a wave restore. It was a RAM hit at
  queue time, evicted before admission. With the pin, 2–3 such evictions were refused per boot and no fallback
  happened. RC2 had none, so the fallback occurs on some boots only.
- **Pass 2:** the pin does not move it (0.80 s mean against 0.81 s). The 0.04 s of the first pair did not repeat.
- **Decision (plan: "promote if Q removes a synchronous fallback or is flat", hashes, counters, guards ±3 %):**
  removes the fallback when there is one, flat elsewhere: **promoted** (net-benefit rule).

## 4. Planning-weighted cold plan, boot B (planning-cold-plan step 3)

Boot B: `BOOT_ENV="WW_COLD_PLAN=/plans/cold-planning.json WW_PREFIX_TURN_STEPS=1"` (the same turn-step setting as
boot V, so the T = 1 texts compare), `PRIME=cold`, harness arm `C`, phases `c1,plan1`. The engine logged
`cold plan: 4900 experts (60.8 GiB) pinned in 26 s from /plans/cold-planning.json`.

**Identity (prompt path; cold-plan experts take the ring in prompts):**

| Check | Result |
|---|---|
| Prime (six 404k) | 184.0 s, hashes = `PRIME_REF` |
| Coding prime | 207.1 s, hashes = `A1_TURN1` |
| C1 404k | 3/3 hashes, 19.15 ms (boot V's controls 19.35 / 19.73) |
| `plan1` | 1/1 hash, 196.5 tok/s (boot V's controls 190.9 / 191.5) |
| Planning greedy (4 tasks) | **`c72046787758`**, misses per step 4.04 / 5.68 against boot V's 6.96 / 9.43; 191.2 / 202.4 tok/s against 184.3 / 192.9 |

**Planning C1 T = 1** (per seed `W` then `P`, halves A + B), against boot V's control average at the same seed
(misses per step = `expert_cache.misses` delta / `batch_steps` delta):

| Arm | Seed 1000: misses/step | Δ misses | Step ms | Δ ms | Δ tok/s | Seed 20261210: misses/step | Δ misses | Step ms | Δ ms | Δ tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Boot V control average | 6.274 | | 15.629 | | | 6.438 | | 16.187 | | |
| W (boot B, discarded) | 3.388 | −46.0 % | 15.222 | −0.407 | +2.52 % | 3.478 | −46.0 % | 15.701 | −0.486 | +3.01 % |
| **P** (boot B) | 3.482 | **−44.5 %** | 15.098 | **−0.531** | **+3.52 %** | 3.734 | **−42.0 %** | 15.663 | **−0.524** | **+3.35 %** |

- **Texts:** every task hash of W and P equals boot V's control hashes at the same seed; `spec_sampling` counters
  equal (decode is bit-exact).
- **Fetch-split layers per step:** 3.00 / 3.22 against 5.03–5.25 in boot V.
- **Coding guard** (C6 404k `long_decode.py --rounds 4`, right after planning, both boots):

  | Boot | Misses per step | Measured waves tok/s (mean) | Rows |
  |---|---:|---:|---|
  | V (control plan) | 98.4 | 482.9, 481.3, 495.2, 501.7 (490.3) | `A1_TURN1` |
  | B (planning plan) | **70.5** | 527.7, 538.0, 543.5, 547.5 (539.2, +10.0 %) | `A1_TURN1` |

- **Caveat:** the plan compares boot B with boot V, one cold boot apart (~1.5 h). Within boot V the controls moved
  0.08 / 0.01 ms, far below the −0.52 ms seen. The C6 guard depends on what the planning runs left in the cache.
- **Decision (kill rule ≥ 40 % fewer measured misses at both seeds, step ≤ −0.1 ms at both seeds, identity gates,
  coding misses per step not more than doubled):** all pass: **promoted** (a boot change; no prefix-tier wipe, the
  prompt path is unchanged).

## 5. Production roll

- **Image:** `white-whale:latest` and `ds4-flash-rs:ww-env-latest` moved to `white-whale:a6c6072`
  (`sha256:223a8b3c6c7a`).
- **Settings (seventeen flags):**
  - `WW_PREFIX_QUEUE_PIN=1` (new) and `WW_COLD_PLAN=/plans/cold-planning.json` (was `/plans/cold-local.json`) in
    `deploy/profiles/tp2-prefill.yml` and `benchmarks/harness/production.env` (`override.yml` regenerated);
  - `ADDED_AFTER_RENAME` gains `WW_PREFIX_QUEUE_PIN`; a new `CHANGED_AFTER_RENAME` entry maps `WW_COLD_PLAN` back to
    the pre-rename fixture's value (`src/env_registry/tests.rs`, `tests/test_ww_env.py`; `tests.test_ww_env` OK; the
    Rust twin was not compiled in this session);
  - `tools/configuration.toml` (queue pin status active, both notes) + CONFIGURATION.md;
  - the workstation's rotation template plus its sync (committed in that repository).
- **Restart:** `model-cli stop`, then `model-cli switch white-whale` (stage `ROLL` of
  [`stage.sh`](../results/agents/session-ac-20261213/stage.sh), [`roll.log`](../results/agents/session-ac-20261213/roll.log)).
- **Verified:**
  - container healthy, image `sha256:223a8b3c6c7a`, `/health` 200, `tools/ww status` ok;
  - engine log: `cold plan: 4900 experts (60.8 GiB) pinned in 24 s from /plans/cold-planning.json`;
  - `/admin/flags`: `WW_PREFIX_QUEUE_PIN=1`, `WW_DECODE_FUSE=hop`, `WW_SPEC_VERIFY_PREFETCH=8`, `WW_PDL=1`,
    `WW_PREFIX_EVICT=chain`, `WW_PREFIX_RESTORE_ASYNC=1`, `WW_TOKENIZER=fast`; `WW_DRAFT_BATCH_SELECT` and
    `WW_PREFIX_RESTORE_DIRECT` unset ([`production-flags.json`](../results/agents/session-ac-20261213/production-flags.json));
  - a T = 1 chat request answers ([`production-chat.json`](../results/agents/session-ac-20261213/production-chat.json)).
- **Rollback:**
  - the pin: `WW_PREFIX_QUEUE_PIN=` through `/admin/flags`;
  - the plan: boot-only, so `WW_COLD_PLAN=/plans/cold-local.json` in the environment file and a restart;
  - or `white-whale:bccab1e8` with both profile lines reverted.

## 6. What is next

- **Resident dispatch** (step 5 of this session's brief, skipped) on a merged main, in the review's order:
  - `cargo test` on the merge, the `cuda_resident_dispatch_*` tests, the padding cost;
  - the 10-minute C6 stress with evictions forced, then the held bracket.
  - Its controls now carry the planning-weighted plan (planning misses ~3.5 per step instead of ~6.3). The plan's
    modelled miss part shrinks accordingly.
- **Batch select:** only with the device-side gate (b4).
- **Cold plan:** the plan is in-sample for both planning seeds; a third planning fixture or live agent traffic would
  show how much of the −42 to −45 % carries over.

## Files

| File | What |
|---|---|
| `V/` | boot V: harness arms (`C1`, `S`, `C2`), `runs/` (planning greedy `g0-*`, T = 1 halves `t1-*`, coding guard `cg-C`, flips, `/metrics` before / after every run) |
| `RC1/`, `RP1/`, `RC2/`, `RP2/`, `RC1.analyze.json` | queue-pin arms (`runs/`: essays, C6, `/metrics`, `restores.log`, `server.log.gz`; RP1 also `gz-*` greedy) |
| `B/` | boot B: harness arm `C`, `runs/` (greedy `gb-*`, T = 1 halves, coding guard `cg-P`, `fatal-grep.txt` with the cold-plan line) |
| `queue`, `queue3`, `run.log`, `roll.log`, `roll.image`, `idle.log` | stage queue and logs |
| `production-flags.json`, `production-chat.json` | the roll's checks |
