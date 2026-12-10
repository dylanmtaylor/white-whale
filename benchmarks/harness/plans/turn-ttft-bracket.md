# Bracket plan: turn-boundary tail steps (`WW_PREFIX_TURN_STEPS`) and the wide-step floor (2026-12-11)

Design, measured decomposition and identity argument:
[docs/notes/turn-ttft-sub-grid-2026-12-11.md](../../../docs/notes/turn-ttft-sub-grid-2026-12-11.md). Run **after
GPU session H**, never beside another GPU or heavy CPU job (one heavy job at a time: the oomd incident of 2026-12-09).
Nothing here has run. Two samples max per measurement (the two T = 1 seed bases); every command below finishes in
< 10 min and is started with `nohup`, then polled by one background waiter at ≤ 60 s.

## 0. Preconditions (CPU, before the session)

1. Engine: `WW_PREFIX_TURN_STEPS=0|1` (boot-only, requires an active `WW_PREFIX_GRID`, inert in the grid's inert
   configurations) and `WW_PREFIX_TURN_MIN_ROWS` (default 1,024, 128..=12,288): `prefill_rows` horizons gain the
   greedy assistant-start clips in `(last_compute, last_prefix)`; restore candidates gain the clips; snapshot class
   `g2-` with m in the identity; `/metrics` `prefix_grid.restores_turn`, `turn_rows_saved`, `turn_clips`; log
   `prefix grid restore=turn ...` and `prefix turn clips=N prompt=P` per prompt. CPU tests: the grid tests' step
   simulation extended with clips (every clip is a cold step end; resuming at a clip replays the cold split; clips
   are prefix-stable under appended turns; a single-turn prompt has no clips; drafter window identical).
2. Image `white-whale:<sha>` built from that branch (`deploy/build-image.sh host`); `WW_PREFIX_TURN_STEPS` and
   `WW_PREFIX_TURN_MIN_ROWS` in `gen_override.py` `EXTRA`.
3. Tools: `app_build.py` parses `restore=turn` (GRID_RE) and writes a per-request `class` (`first` / `tool` / `user`,
   section 2.1 of the note) in every row; `prefix_grid.py select --kind turn` picks restored `restore=turn` requests
   for the cold re-send; a driver `benchmarks/harness/turn_ttft.sh STEP=<name>` modelled on `prefix_grid.sh`
   (lib.sh `server_up` with a fresh private tier per boot, `--dry-run`, Xid/fatal stop, production restored at exit).
4. `KEY` from `~/llm/lite-llm/.env` in the shell only (never in a file or commit).

## 1. Arms

Every arm is a **cold boot** with an empty private prefix tier, production.env + `WW_STEP_TIMING=1`
`WW_TIMING_RESTORES=1` (timers only).

| Arm | Boot env on top of production | Purpose |
|---|---|---|
| **L** | `WW_PREFIX_TURN_STEPS=0` | control (= production) |
| **B** | `WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_ROWS=1024` | the lever |
| **B5** | `WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_ROWS=512` | gap variant (only if B passes identity) |
| **D** | `WW_PROMPT_BUFFER_RELEASE=0` (turn steps off) | wide-step floor diagnostic |
| **K1-K3** | as B, one boot each | cold re-sends (identity) |
| **KL1-KL3** | as L, one boot each | the same three prompts cold on the control (cold multi-turn tail cost) |

Order: L, B, K1-K3, KL1-KL3, B-C3, B-solo, B5, D, guards (B), default set on B, Lg (default-set control). Expected
~4 h of GPU time (L, B ~29 min each; K + KL ~18; B-C3 ~18; B-solo ~20; B5 ~20; D ~7; guards ~34; default set ~34 per
arm); B5 and D are the first to drop if the window is short.

## 2. Steps (each < 10 min; `nohup env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh STEP=<step> ARM=<arm> > <out>/<step>.log 2>&1 &`)

Planning commands (`P` = `python3 tools/app_build.py --tasks <tasks> --history 40000 --log-cmd ... --transcripts <out>/<arm>-<step>`);
halves `H1` = `plan-configurator-state,plan-fastapi-review`, `H2` = `plan-rust-async,plan-dashboard-spec`.

| Step | Arm(s) | Command | ~min |
|---|---|---|---:|
| boot | each arm | `server_up` + `/metrics` snapshot + `free -g` | 1.5 |
| g1, g2 | L, B | `P` H1 / H2, greedy (identity pass) | 4.5 each |
| t1a, t1b | L, B, B5 | `P` H1 / H2, `--temperature 1 --seed-base 20261210` | 4-5 each |
| t2a, t2b | L, B, B5 | `P` H1 / H2, `--temperature 1 --seed-base 1000` | 4-5 each |
| cold | K1-K3, KL1-KL3 | `prefix_grid.py select --kind turn` on B's g1/g2 (3 requests: one +tool, one +user, one crossing), each re-sent verbatim as the first request of its own fresh boot (`restored` must be 0), on B (K) and on L (KL) | 3 each |
| c3a, c3b | B (fresh boot B-C3) | `P` H1 / H2 `--clients 3`, greedy, fresh tier | 8 each |
| solo1, solo2 | B (fresh boot B-solo) | `P` H1 then H2 with `--solo-client 1`, then `--solo-client 2` (client 0's solo = B's g1/g2) | 4.5 each |
| d1 | D | `P` H1 `--temperature 1 --seed-base 20261210` | 5 |
| prime, c1, c6, 25k | B | `warm_bracket.sh C`, `PRIME=cold` then `PRIME=warm`, one phase per invocation (`PHASES=c1`, `PHASES=c6`, `PHASES=25k`) | 7-9 each |
| def1a, def1b, def2a, def2b | B, then Lg (L boot) | default set, C1 first pass split 3 + 2 tasks; then `--clients 2` split the same way (session F's Σ TTFT and other-client p95 regime) | 7-9 each |

Poll with one background waiter (`tail -n 3 <out>/<step>.log` every ≤ 60 s); do not batch identical polls. After each
step: `xid_count`; stop the session on any Xid increase or a `fatal` / `CUDA` error line.

## 3. Identity gates (stop on any failure)

1. **Flag off reproduces production:** L's g1 + g2 per-task hashes = the planning C1 greedy reference
   `2bb91304ddcd` (configurator `bd69ad3e1899`, fastapi-review `f2c88bd52bba`, rust-async `2c10e19dcca4`, dashboard
   `276dd8351570`).
2. **Restored = cold on the turn-step boot:** each K re-send's output sha256 = the B request it re-sends (three-way
   with B's restored run; the K boot logs `restored=0` and `prefix turn clips=N` with N ≥ 1 for at least two of them).
3. **B is deterministic across boots:** B's g1/g2 per-request hashes recorded as the new turn-step reference; the
   B-solo client-0 hashes (if run) and K's agree. A changed planning hash against `2bb91304ddcd` is **expected** on
   B (multi-turn cold numerics change); only gates 2-5 decide.
4. **Concurrency:** fresh B-C3 per-client task hashes = B-solo (clients 1, 2) and B g1/g2 (client 0), 12/12.
5. **Guards keep the r82 digests** on B: cold 404k prime, C1 404k, C6 404k, 25k. These prompts have no assistant start
   in their last chunk (check `prefix turn clips=0` in the log); a digest change on a zero-clip prompt is a stop.

## 4. Metrics (per arm, per seed base)

Per request class (`first` = exact/history repeat, `tool` = +tool-result turn, `user` = +user turn), from the rows:

| Metric | Source |
|---|---|
| TTFT mean / median / p90 per class, Σ TTFT | `rows[].ttft_s` |
| Recomputed rows per class (prompt − restored), restore kinds (`restore=turn` count) | rows, engine log, `prefix_grid` delta |
| Engine prefill s vs tail rows (fit intercept and slope, as note §2.2); outside-prefill ms (client − engine) | engine `prefill tokens=` lines |
| Restore ms and bytes (RAM vs disk) | `WW_TIMING_RESTORES` samples, `prefix tier=` lines |
| Wide-step floor: engine s of 128-1,000-row tails, L vs D | engine log |
| Store traffic per request (`prefix_store_async_bytes` / requests), stores, landed, land waits | `/metrics` delta |
| RAM tier: `prefix_tier.ram_bytes`, `disk_bytes`, restores from RAM / disk; `free -g` MemAvailable before / after | `/metrics`, host |
| Cold multi-turn tail cost: K re-send TTFT vs KL (same prompts cold on L) | K, KL |
| Decode tok/s per pass (must stay flat: the lever does not touch decode) | rows |

Expected (note §4): B planning T = 1 mean TTFT 1.03 → ~0.57 s, `tool` 1.07 → ~0.46 s (median ~0.37), `user`
~1.07 s, `first` unchanged; stores per request unchanged; K re-sends +0.07 s typical (≤ +0.55 s).

## 5. Guards

- C1 404k and C6 404k tok/s and step ms within ±8 % of the r82 receipts / the latest guard; 25k C6 wave tok/s within
  ±8 %; prime time within +3 %.
- Default set: Σ TTFT on B ≤ Lg (same split); the other client's C2 TTFT p95 ≤ Lg + 10 % (session F: 0.31 s).
- RAM: MemAvailable after the C6 404k guard not lower than L's by > 2 GiB (the lever adds no stores; a larger drop
  means a leak or unexpected retention); `prefix_tier.ram_bytes` ≤ `WW_PREFIX_RAM_MIB`; disk restores in the C6 guard
  reported (not a gate).

## 6. Verdict

- **Stop:** any identity gate (section 3) failing, any Xid, any fatal line.
- **Reject B (kill rule of the note §5):** T = 1 mean TTFT falls by < 0.3 s on either seed base; `tool` median
  > 0.5 s on either; K re-sends > +0.3 s against KL; Σ TTFT or the C2 p95 guard fails; C1/C6/25k
  outside ±8 %.
- **Promote candidate:** identity 1-5 hold, both seed bases meet the TTFT bar, guards pass. B5 is preferred over B
  only if it is better on both seed bases by > 0.03 s mean and its K re-sends stay within the bar.
- **Floor (arm D):** if D's 128-1,000-row tails fall from ~0.27-0.34 s to ≤ 0.15 s, the prompt-buffer release is the
  floor: open a lever for a release floor sized to the tail chunk (`WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB`); otherwise
  record the attribution as open. D is a diagnostic only (one seed base, H1), never promoted from this bracket.
- **Rank 2 (turn-end replay)** is a separate bracket after a promotion of B.

## 7. Production

Restored by the driver's exit trap (`model-cli switch white-whale`), then the LiteLLM smoke (`pong`). The private
tiers are deleted at the end; `/home` free space recorded before and after.
