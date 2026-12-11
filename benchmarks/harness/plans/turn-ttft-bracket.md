# Bracket plan: turn-boundary tail steps (`WW_PREFIX_TURN_STEPS`) and the wide-step floor (2026-12-11)

Design, measured decomposition and identity argument:
[docs/notes/turn-ttft-sub-grid-2026-12-11.md](../../../docs/notes/turn-ttft-sub-grid-2026-12-11.md) (section 7
"Built" for what the engine does), with the corrections of its review
[docs/notes/turn-ttft-sub-grid-2026-12-11-review.md](../../../docs/notes/turn-ttft-sub-grid-2026-12-11-review.md)
folded in below. Run **after GPU session H**, never beside another GPU or heavy CPU job (one heavy job at a time: the
oomd incident of 2026-12-09). **Ran in session J (2026-12-11): rejected by the kill rule** (paired gain 0.278 / 0.341 s, per-step
cold-expert floor ~0.26 s per clip; [report](../../reports/session-j-20261211.md)); B5, C3 / solo, B guards and the default set
were cut after the reject. Two samples max per measurement (the two T = 1 seed bases); every
command below finishes in < 10 min and is started with `nohup`, then polled by one background waiter at ≤ 60 s.
**Budget: ~4.6-5 h** (the step minutes sum to ~245 min, plus ~13 cold boots × 1.5 min and the production restore);
the first cuts are B5 and the default-set control Lg.

## 0. Preconditions

1. **Engine (built, branch `feature/turn-steps`):** `WW_PREFIX_TURN_STEPS=0|1` (default off; in effect only on an
   active `WW_PREFIX_GRID`) and `WW_PREFIX_TURN_MIN_GAP` (default 1,024, 128..=16,384). Both are runtime-switchable
   through `/admin/flags` on an **idle** engine (409 while a session is resident or waiting); the model adopts the
   value at its next admission. Clips are kept in their own list (`Session::clips`): horizons, not store points.
   Snapshots made with the flag on carry a key component with the gap (files stay `g1-*.kv`, one LRU), so neither
   value restores the other's. `/metrics` `prefix_grid`: `turn_min_gap`, `restores_turn`, `turn_rows_saved`,
   `idle_restores_turn`, `idle_turn_rows_saved`, `turn_clips`. Logs: `prefix grid restore=turn tokens=X prompt=P
   rows_saved=R`, `prefix turn clips=N prompt=P from=X [idle]`. With `WW_PREFILL_TIMING=1` every prompt step logs
   `prefill-timing pos= rows= skip_decoder= prompt= reused= clip=` plus the phase split, including the counts
   `uploads_x1000_ms`, `slot_mallocs_x1000_ms`, `slot_evictions_x1000_ms`, `cap_reclaimed_x1000_ms` (value / 1000 =
   count) and the times `upload_malloc_sum_ms`, `upload_evict_sum_ms`, `cap_evict_sum_ms`.
2. **CPU tests (done, `src/prefix_turn_tests.rs`):** the full step plans (`ChunkPlan`: rows, decoder skip, DSpark
   observe, replay) of a restore at a clip equal the cold plans; the previous request's plans up to its
   `last_prefix` equal the next prompt's cold plans up to that clip, and the DSpark window (sidecar) at the clip is
   the cold one; the idle tool replay restored at a clip still has work and runs the next prompt's cold steps up to
   `last`; with no clips every plan equals the pre-flag computation for all 32 rule combinations, with and without a pending decoder restore (64 inputs).
3. Image `white-whale:<sha>` built from the branch (`deploy/build-image.sh host`); `WW_PREFIX_TURN_STEPS` and
   `WW_PREFIX_TURN_MIN_GAP` are in `gen_override.py` `EXTRA`.
4. **Tools (built, branch `feature/turn-ttft-harness`; harness README "Turn-TTFT bracket"):**
   - `tools/app_build.py`: GRID_RE parses `restore=turn`. Every row carries `class` (`first` / `tool` / `user`, note
     section 2.1), `prev_finish` and the `/metrics` `requests[]` fields `prepare_ms`, `engine_ttft_ms` and
     `engine_restored`. The log record adds the `prefill tokens=` and `prefix turn clips=` lines per request.
   - `python3 -I benchmarks/harness/turn_ttft.py classes <boot>/<step>.jsonl...` gives the per-request classes (plus
     `repeat`: restored to its last block), tail rows, TTFT, prepare_ms, engine prefill seconds, restore kind and
     clips, the per-class table and the section 2.2 fit. On the think-style-verify runs it reproduces the note: 125
     requests, 1.033 s, 7,518 rows, 0.316 s + 0.0966 ms/row.
   - `prefix_grid.py select --kind turn --out <out> [--src <out>/B --steps g1,g2]` writes `<out>/select-turn.json`
     with one pick each for +tool, +user, crossing and fallback (`restore=turn` below the previous request's
     `last_prefix`), one task per pick while possible. Categories without a candidate are listed as missing.
   - `prefix_grid.py chain` (= `turn_ttft.py chain --src <boot> --step t1a`) replays one client's recorded request
     chain in order, open loop. It sends the exact recorded messages with the recorded seeds, temperature,
     `max_tokens` and think style, and waits the recorded tool delays.
   - `turn_ttft.py resend --key K [--temperature 1 --seed S] [--prime-prev] [--expect-cold]` re-sends a single
     request.
   - Cold prefill: no request flag bypasses the prefix tier. A cold re-send is the first request of a fresh boot with
     an empty private tier, as in prefix_grid.sh's K boots. The picks share the ~38k-token history, so K and KL are
     one boot per pick (~3 min each).
   - The driver is `benchmarks/harness/turn_ttft.sh [--dry-run] STEP=<step> ARM=<arm>`, with `WW_BENCH_OUT` the
     session directory.
     - Each boot is a held `warm_bracket.sh HOLD=1 PRIME=none` cold boot with a fresh private tier.
     - `SET=WW_X=v` flips runtime flags on the idle engine.
     - An Xid or fatal line stops the session and restores production.
     - `STEP=end` restores production, runs the LiteLLM smoke, deletes the tiers and writes the report.
   - `turn_ttft_report.py <out>` writes the tables, gates, co-criteria and verdict of sections 3-6.
5. `KEY` from `~/llm/lite-llm/.env` in the shell only (never in a file or commit).

## 1. Arms

Every arm is a **cold boot** with an empty private prefix tier, production.env + `WW_STEP_TIMING=1`
`WW_TIMING_RESTORES=1` `WW_PREFILL_TIMING=1` (timers only; the phase split replaces the old arm D, review M2).

| Arm | Boot env on top of production | Purpose |
|---|---|---|
| **L** | `WW_PREFIX_TURN_STEPS=0` | control (= production) |
| **B** | `WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=1024` | the lever |
| **B5** | `WW_PREFIX_TURN_STEPS=1 WW_PREFIX_TURN_MIN_GAP=512` | gap variant (only if B passes identity; first cut) |
| **I** | as B, planning `--history 8000` | idle tool replay on the turn-step schedule (review H1): sessions ≤ 32,768 tokens |
| **K** | as B, one boot | cold re-sends of the picks (identity); one boot when the picks share < 12,288 tokens (one per task) |
| **KL** | as L, one boot | the same picks cold on the control (cold multi-turn tail cost) |

No separate floor arm: the `prefill-timing` lines of L and B attribute the 0.27-0.34 s steps of 128-1,000 rows
(uploads, mallocs, evictions, staging, attention, MoE, `gap_ms`) directly. A `WW_PROMPT_BUFFER_RELEASE=0` arm is
added only if that split points at `upload_malloc` / `cap_*` (review M2: the floor is the same with and without a
preceding release).

Order: L, B, K, KL, B-C3, B-solo, I, B5, guards (B), default set on B, Lg (default-set control).

## 2. Steps (each < 10 min; `nohup env -u SHELLOPTS bash benchmarks/harness/turn_ttft.sh STEP=<step> ARM=<arm> > <out>/<step>.log 2>&1 &`)

Planning commands (`P` = `python3 tools/app_build.py --tasks <tasks> --history 40000 --log-cmd ... --transcripts <out>/<arm>-<step>`);
halves `H1` = `plan-configurator-state,plan-fastapi-review`, `H2` = `plan-rust-async,plan-dashboard-spec`.

| Step | Arm(s) | Command | ~min |
|---|---|---|---:|
| boot | each arm | `server_up` + `/metrics` snapshot + `free -g` | 1.5 |
| g1, g2 | L, B | `P` H1 / H2, greedy (identity pass) | 4.5 each |
| t1a, t1b | L, B, B5 | `P` H1 / H2, `--temperature 1 --seed-base 20261210` | 4-5 each |
| t2a, t2b | L, B, B5 | `P` H1 / H2, `--temperature 1 --seed-base 1000` | 4-5 each |
| pair | L, B | paired chain re-send (review M3): B's t1a/t1b transcripts re-sent in order (prompt ids, open loop, the recorded tool delays) on a fresh L boot and a fresh B boot; same prompts, same order, so the TTFT difference is engine-only | 6-8 per half |
| cold | K, KL | `prefix_grid.py select --kind turn` on B's g1/g2: one +tool, one +user, one crossing request, plus one **fallback** restore (`restore=turn` below the previous request's `last_prefix`, from the default set at C2 if the planning set has none), one prompt per task; each re-sent verbatim (`restored` must be 0) on K and KL; then one K pick re-sent at **T = 1 with a fixed `seed`** on B (restored) and on K (cold) | 3 each |
| c3a, c3b | B (fresh boot B-C3) | `P` H1 / H2 `--clients 3`, greedy, fresh tier | 8 each |
| solo1a, solo1b, solo2a, solo2b | B (fresh boot B-solo) | `P` H1 / H2 with `--solo-client 1`, then `--solo-client 2` (client 0's solo = B's g1/g2) | 4.5 each |
| idle1, idle2 | I | `P` H1 / H2 `--history 8000 --tool-delay 0.5`, greedy, tasks with outputs ≥ 512 tokens so `idle_eligible` is true; then one idle-restored request (`restore=` at the replay's `last`, log `prefix grid restore=... idle`) re-sent cold on a fresh I boot | 5 each + 3 |
| prime, c1, c6, 25k | B | `warm_bracket.sh C`, `PRIME=cold` then `PRIME=warm`, one phase per invocation (`PHASES=c1`, `PHASES=c6`, `PHASES=25k`) | 7-9 each |
| def1a, def1b, def2a, def2b | B, then Lg (L boot) | default set, C1 first pass split 3 + 2 tasks; then `--clients 2` split the same way (session F's Σ TTFT and other-client p95 regime) | 7-9 each |

Poll with one background waiter (`tail -n 3 <out>/<step>.log` every ≤ 60 s); do not batch identical polls. After each
step: `xid_count`; stop the session on any Xid increase or a `fatal` / `CUDA` error line.

## 3. Identity gates (stop on any failure)

1. **Flag off reproduces production:** L's g1 + g2 per-task hashes = the planning C1 greedy reference
   `2bb91304ddcd` (configurator `bd69ad3e1899`, fastapi-review `f2c88bd52bba`, rust-async `2c10e19dcca4`, dashboard
   `276dd8351570`). (CPU side: with no clips every step plan is the pre-flag plan.)
2. **Restored = cold on the turn-step boot:**
   - each K re-send's output sha256 = the B request it re-sends (three-way with B's restored run; K logs
     `restored=0` and `prefix turn clips=N` with N ≥ 1 for at least two picks), including the fallback pick;
   - the seeded T = 1 re-send: sha on B (restored at a clip) = sha on K (cold) (review M1: greedy hashes can not see
     the DSpark window; with `WW_SPEC_SAMPLING=1` proposals consume the seeded stream);
   - per greedy pick, `tokens_per_step` and the batch-step count of B's restored request = K's cold re-send (a
     wrong sidecar shows as lower acceptance only).
3. **B is deterministic across boots:** B's g1/g2 per-request hashes recorded as the new turn-step reference; the
   B-solo client-0 hashes (if run) and K's agree. A changed planning hash against `2bb91304ddcd` is **expected** on
   B (multi-turn cold numerics change); only gates 2-6 decide.
4. **Concurrency:** fresh B-C3 per-client task hashes = B-solo (clients 1, 2) and B g1/g2 (client 0), 12/12.
5. **Guards keep the r82 digests** on B: cold 404k prime, C1 404k, C6 404k, 25k. These prompts have no assistant start
   in their last chunk (no `prefix turn clips=` line for them); a digest change on a zero-clip prompt is a stop.
6. **Idle replay (arm I):** `idle_tool_prefill_tokens` > 0 and `idle_restores_*` / `prefix grid restore=... idle`
   lines present (the replay was not silently stopped by a clip restore), and at least one replay **admitted at a
   clip** (`prefix_grid.idle_restores_turn` > 0, log `prefix grid restore=turn ... idle`): without it the arm never
   ran the clip-start path of review H1 and gate 6 is not met; the idle-restored request's sha = its cold re-send.

## 4. Metrics (per arm, per seed base)

Per request class (`first` = exact/history repeat, `tool` = +tool-result turn, `user` = +user turn), from the rows:

| Metric | Source |
|---|---|
| TTFT mean / median / p90 per class, Σ TTFT; **paired** per-request TTFT difference B − L | rows, pair step |
| Recomputed rows per class (prompt − restored); restore kinds; share of `tool` requests restored at a turn clip | rows, engine log, `prefix_grid` delta |
| Engine prefill s vs tail rows (fit intercept and slope, as note §2.2); outside-prefill ms (client − engine) | engine `prefill tokens=` lines |
| Per-step host split of 128-1,000-row steps: uploads, slot mallocs / evictions, `upload_malloc` / `upload_evict` / `cap_*` ms, staging, attention, MoE, `gap_ms` | `prefill-timing` lines (`prompt=`, `reused=` tie them to requests; `benchmarks/harness/analysis/prefill_timing.py`) |
| Clip steps per prompt and cost per clip (K vs KL) | `prefix turn clips=N`, K, KL |
| Restore ms and bytes (RAM vs disk) | `WW_TIMING_RESTORES` samples, `prefix tier=` lines |
| Store traffic per request (`prefix_store_async_bytes` / requests), stores, landed, land waits | `/metrics` delta |
| RAM tier: `prefix_tier.ram_bytes`, `disk_bytes`, restores from RAM / disk; `free -g` MemAvailable before / after | `/metrics`, host |
| Decode tok/s per pass (must stay flat: the lever does not touch decode) | rows |

Expected (note §4 with the review's numbers): B planning T = 1 mean TTFT 1.03 → ~0.58 s, `tool` 1.07 → ~0.47 s
(median ~0.38), `user` ~1.07 s, `first` unchanged; `tool` recomputed rows median 9,568 → < 1,000; stores per request
unchanged; K re-sends **+0.13-0.15 s** typical against KL (1.3-1.5 clips × ~0.1 s per extra step, review M5), up to
~1.2 s worst case.

## 5. Guards

- C1 404k and C6 404k tok/s and step ms within ±8 % of the r82 receipts / the latest guard; 25k C6 wave tok/s within
  ±8 %; prime time within +3 %.
- Default set: Σ TTFT on B ≤ Lg (same split); the other client's C2 TTFT p95 ≤ Lg + 10 % (session F: 0.31 s). The
  lever adds no idle or background GPU work; the p95 can move only through longer cold tails (review L4).
- RAM: MemAvailable after the C6 404k guard not lower than L's by > 2 GiB (the lever adds no stores; a larger drop
  means a leak or unexpected retention); `prefix_tier.ram_bytes` ≤ `WW_PREFIX_RAM_MIB`; disk restores in the C6 guard
  reported (not a gate).

## 6. Verdict

- **Stop:** any identity gate (section 3) failing, any Xid, any fatal line.
- **Reject B (kill rule of the note §5, with the review's co-criteria, M3):** the TTFT bar alone compares unpaired
  means whose run-to-run spread (0.23-0.29 s) is near the bar, so B is rejected when the **paired** chain re-send
  (step `pair`) shows a mean B − L gain < 0.3 s on either half, or when any mechanistic co-criterion fails:
  - `tool` recomputed rows (prompt − restored): median ≤ 1,000 on both seed bases (today 9,568);
  - `restores_turn` ≥ 80 % of the `tool` requests whose previous request stored its `last_prefix` and whose
    `last_prefix` is ≥ the gap above the previous clip;
  - engine prefill seconds of `tool` requests on the < 1,000-row branch of the §2.2 fit;
  - and, as before: `tool` median > 0.5 s on either seed base; K re-sends > +0.3 s against KL; Σ TTFT or the C2 p95
    guard fails; C1/C6/25k outside ±8 %.
- **Promote candidate:** identity 1-6 hold, the paired gain and the co-criteria hold on both halves, guards pass. B5
  is preferred over B only if it is better on both seed bases by > 0.03 s mean and its K re-sends stay within the bar.
- **Floor:** read from the L/B `prefill-timing` split of 128-1,000-row steps. If the time sits in `upload_malloc` /
  `cap_*` (slot mallocs / evictions > 0 on those steps), open a `WW_PROMPT_BUFFER_RELEASE` arm in a later session
  (`WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB` already exists, default 128); if it sits in uploads / staging of the
  > 128-row expert path (the review's stronger suspect), that is the next lever; otherwise record it as open.
- **Rank 2 (turn-end replay)** is a separate bracket after a promotion of B, with length-stopped outputs excluded
  (review M4: modelled all-class ~0.37 s, not 0.14 s).

## 7. Production

Restored by the driver's exit trap (`tools/ww up`), then the smoke (`pong`; through LiteLLM when `LITELLM_BASE` is set). The private
tiers are deleted at the end; `/home` free space recorded before and after.
