# Session AD: review fixes validated on `white-whale:4c1fe9e`; resident dispatch rejected (2026-12-13 18:38 – 22:59 PST host clock)

GPU validation session for the 2026-12-13 review fixes merged into origin/main `4c1fe9e6`, plus the re-measure items.
It does **not** roll production: production stays on `white-whale:a6c6072` (seventeen flags); the user decides the
roll after the review loop closes its last two areas.

Image `white-whale:4c1fe9e` = origin/main `4c1fe9e6` (`sha256:8ae2350742fa`). Raw data:
[results/agents/session-ad-20261213/](../results/agents/session-ad-20261213/).

**Verdict:**

- **Review fixes validated on `white-whale:4c1fe9e`:** every gate of the brief that ran passed (table below). G-0
  holds (prime, coding prime, C1, `plan1`, both planning digests, r82 digests); the strict environment, the bind-first
  start, the liveness and HTTP limits, the stop-sequence and tool-call rules and the native fixes behave as the
  reviews describe. **Not rolled** (user decision); production is still `white-whale:a6c6072`.
- **Hop + verify re-measure:** planning C1 T = 1 step −0.094 ms (seed 1000) / +0.007 ms (seed 20261210) against the
  production image on a separate boot, identical texts and `spec_sampling` counters, `hop_fusion_timeouts` 0 and
  `hop_fusion_aborts` 0: no cost from the abort word.
- **Restore fixture:** six cached ~401k contexts, pass-2 last TTFT 0.85 s (session AC 0.77–0.83 s), every failure
  counter 0; forced refusals all written through the retry.
- **Resident dispatch (round-2 item 9): rejected.** Gates 1–4 pass (premise, padding −0.0 µs, identity with forced
  misses, 12-minute forced-eviction stress), but each route served from host memory costs ~1.0–1.2 ms: planning C1
  T = 1 +3.88 / +4.07 ms per step, C6 404k +34 ms, C1 404k +7.5 ms. Kept off; reopen trigger in section 7.
- **Deviations:** the graceful down prints no flush line on a clean stop (by code); the resident-dispatch identity
  test needs `WW_TEST_PDL_TOKENS=2400`; boot X's first attempt was lost to another agent's test starting production
  on the GPUs (section 8). **Dropped:** the miss-heavy resident-dispatch arm.

| Gate | Result |
|---|---|
| Image `white-whale:4c1fe9e` built (explicit tag; `latest` untouched) | done |
| Boot timeline (bind-first): `starting: loading` → `starting: warming` → healthy | **pass** (5.6 s / 72 s / 77 s) |
| No `invalid environment` / `unknown WW_* names`; `/admin/flags` = production; new `/metrics` blocks | **pass** |
| G-1: `WW_HOT_PIN=true`, `WW_FAULT_EXIT_SECONDS=30s` fail before the model opens | **pass** (exit 1 in 0.5 s, port free) |
| G-0: prime `PRIME_REF`, coding prime `A1_TURN1`, C1 3/3, `plan1`, planning `c72046787758` / `2bb91304ddcd`, r82 digests | **pass** |
| API conformance (live) | **pass** (9/9) |
| Streamed `stop: ["\n\n"]` per wire (thinking on, tools offered) | **pass** (4/4) |
| Tool call per wire with `stop: [" ", "<"]` | **pass** (4/4, `tool_call_parse_failures` 0 → 0) |
| Slow reader closed by the write deadline | **pass** (165 s, `closed_write_stalled` 0 → 1) |
| SIGKILL of the bench engine → harness restore | **pass** (`production: up` in 81 s) |
| Graceful `tools/ww down` | **pass** with one deviation: exit 0, 10 s, no `engine down`; there is no flush line on a clean stop (by code) |
| `cuda_hop_timeout_aborts_the_step` | **pass** (1 / 9, then 2 / 17) |
| tp = 1e-40 arms (`spec_sampling_kernels`, `spec_verify_split_kernel`) | **pass** |
| `cuda_slow_builder_counts_every_missing_route` + racecheck | **pass** (0 hazards) |
| `cuda_hop_late_timeout_fails_its_own_step` (`WW_HOP_FUSION_TIMEOUT_MS=200`) | **pass** (next request completes) |
| `cuda_decode_fuse_identity` | **pass** |
| Hop + verify re-measure (±0.05 ms, identical texts, timeouts / aborts 0) | **pass** at seed 20261210 (+0.007 ms); seed 1000 −0.094 ms (favourable, inside the cross-boot spread); texts identical; 0 / 0 |
| Restore fixture: pass-2 last TTFT flat vs 0.81 s; `stale` / `panicked` / `persist_failed` / `persist_deferred_dropped` 0 | **pass** (0.85 s; all 0) |
| Six-agent cold burst counters | recorded (refused 0, deferred written 0, dropped 0) |
| Forced refusals (`WW_PREFIX_PERSIST_MIB=1` + `_QUEUE=1`) | **pass** (4 refused, 4 written through the retry) |
| Resident dispatch gate 1 (unified-addressing premise) | **pass** |
| Gate 2 (padding ≤ 4 µs per pass) | **pass** (−0.0 µs at 3 tokens, parity 0) |
| Gate 3 (identity with forced misses incl. `WW_DECODE_FUSE=hop`, residency map) | **pass** (with `WW_TEST_PDL_TOKENS=2400`) |
| Gate 4 (10-minute C6 stress, evictions forced, two idle flips) | **pass** (12.3 min dispatched, unserved 0, no `missing LRU slot`, no growth past budget) |
| Gate 5 (held bracket, promotion bar −0.15 ms at both seeds) | **fail: rejected** (`DH` +3.88 / +4.07 ms per step at seeds 1000 / 20261210, −20.4 / −20.6 % tok/s; C6 404k +34 ms, C1 404k +7.5 ms; identity holds) |
| Xid | 519 → 519 (every boot and test) |
| Production at the end | `white-whale:a6c6072`, healthy (`/health` 200, `tools/ww status` healthy, image `sha256:223a8b3c6c7a`) |

## Setup

| Item | Value |
|---|---|
| Code | origin/main `4c1fe9e6` (the branch this checkout was on); the harness ran from origin/main `b77c5e4e` from 18:46 on (another agent reset the checkout's branch to origin/main mid-session; harness and tests only, the engine is the image) |
| Image | `white-whale:4c1fe9e`, `tools/ww_build.sh deploy/build-image.sh host white-whale:4c1fe9e` (incremental, 72 s); `latest` untouched |
| GPU test binary | `tools/ww_build.sh cargo test --release --locked --features recipe-prefill,flashinfer-prefill --no-run` with `WW_BUILD_TARGET=` (own `target/`: the shared target's binary was cleaned by another checkout's build within a minute), copied to a private path and run directly with `tools/test_gpu.sh`'s environment |
| Control image | `white-whale:a6c6072` (production) |
| Drivers | [`session.sh`](../results/agents/session-ad-20261213/session.sh) (stage queue), [`common.sh`](../results/agents/session-ad-20261213/common.sh) (key in a private header file, timed windows through `tools/ww_measure.py run`), [`boot_a.sh`](../results/agents/session-ad-20261213/boot_a.sh), [`gpu_tests.sh`](../results/agents/session-ad-20261213/gpu_tests.sh) + [`gpu_tests2.sh`](../results/agents/session-ad-20261213/gpu_tests2.sh), [`hold_t1.sh`](../results/agents/session-ad-20261213/hold_t1.sh), [`hold_x.sh`](../results/agents/session-ad-20261213/hold_x.sh), [`api_checks.py`](../results/agents/session-ad-20261213/api_checks.py), [`hold_r.sh`](../results/agents/session-ad-20261213/hold_r.sh), [`hold_rs.sh`](../results/agents/session-ad-20261213/hold_rs.sh), [`hold_rb.sh`](../results/agents/session-ad-20261213/hold_rb.sh), [`guard.sh`](../results/agents/session-ad-20261213/guard.sh); analysis [`t_cmp.py`](../results/agents/session-ad-20261213/t_cmp.py), [`analyze.py`](../results/agents/session-ad-20261213/analyze.py) (session AC's), [`t_table.py`](../results/agents/session-ad-20261213/t_table.py) |
| Prefix tiers | every boot on a private scratch tier, deleted after the boot; the production tier untouched |
| Xid / `/home` | 519 at the start and the end, unchanged after every boot and test; 181 GiB free on `/home` at the start, 176 GiB at the end; every scratch tier deleted |

| Time | Stage |
|---|---|
| 18:38 – 18:43 | image and test binary (CPU) |
| 18:45 – 18:47 | boot A: production compose path on `4c1fe9e`, scratch tier; graceful down; G-1 |
| 18:47 – 18:59 | GPU tests (production down) |
| 18:59 – 19:34 | boot C (`a6c6072`): harness arm, held planning T = 1 |
| 19:34 – 19:37 | boot X, first attempt: out of memory while loading (another agent's test started production on the same GPUs, section 8) |
| 19:42 – 20:39 | boot X (`4c1fe9e`): G-0, planning T = 1, greedy digests, API checks, SIGKILL restore |
| 20:39 – 20:58 | boot R: restore fixture, cold bursts, graceful stop |
| 20:58 – 21:14 | boot RS: resident-dispatch stress |
| 21:14 – 22:57 | boot RB: resident-dispatch harness arms and held bracket |
| 22:57 – 22:59 | production restored (`tools/ww up`), verified |

## 1. Boot checks on the production compose path (boot A)

`tools/ww down` (production), then `WW_TP2_IMAGE=white-whale:4c1fe9e WW_HOST_PREFIX_DIR=<scratch> tools/ww up --no-wait`
(compose.yml + `deploy/profiles/tp2-prefill.yml`, production flags), `/health` and `tools/ww status` every 5 s
([`A/timeline.txt`](../results/agents/session-ad-20261213/A/timeline.txt)).

| Check | Result |
|---|---|
| Bind-first gate | 0.5 s unreachable; 5.6 s – 67.0 s `503 (starting: loading)` (13 samples); 72.1 s `503 (starting: warming)`; 77.2 s `200`. `tools/ww status` showed the same states |
| Log order | `http:` limits line and `listening on 0.0.0.0:8001 (starting: GET /health answers 503 until the engine serves)` at 02:45:41.31, `Opened checkpoint in 68.33s` at 02:46:49 |
| Strict environment | no `invalid environment` and no `unknown WW_* names` line |
| `/admin/flags` | the 45 production settings it reports equal `production.env` (none differs) |
| New `/metrics` blocks | `http` (limits, `closed_write_stalled` …), `prefix_disk_io` (persist pool counters), `prefix_restore_async` (`stale`, `panicked` …), `step_hang_s` 300, `last_step_age_s`, `step_stall_s`, `hop_fusion_aborts` 0, `decode_fuse_*` (11 keys, mode `hop`); `health` 200 |
| A request | chat completion answered (36 prompt tokens, 64 output) |
| Graceful `tools/ww down` | exit 0 in 10 s; no `engine down` line. No prefix flush line either: by the code (`src/api.rs` `end_inference_thread`) `inference thread ended (prefix tier flushed)` is printed only for status 1 (the fault exit); a clean stop joins the thread silently. The brief's "flush line on a graceful down" does not exist; a clean stop's flush is checked by the next boot's `prefix_tier.tmp_files_removed` (not done here: the scratch tier was deleted) |

**G-1 (negative boots).** `docker run` of the image with `production.env` and one bad value, the same mounts and
GPUs, port 8001:

| Value | Exit | Time | Line | Model opened | `:8001` after |
|---|---|---|---|---|---|
| `WW_HOT_PIN=true` | 1 | 0.5 s | `Error: invalid environment (1 setting(s)): WW_HOT_PIN="true" is invalid: accepted 0, 1, 2 or "" (unset)` | no | free |
| `WW_FAULT_EXIT_SECONDS=30s` | 1 | 0.5 s | `Error: invalid environment (1 setting(s)): WW_FAULT_EXIT_SECONDS must be a whole number of seconds from 0 to 86400, got "30s"` | no | free |

## 2. G-0 identity on `white-whale:4c1fe9e` (boot X)

Boot X: `PRIME=cold`, `BOOT_ENV=WW_PREFIX_TURN_STEPS=1`, harness arm `C` with phases `c1,plan1`, then held. Boot C
(`a6c6072`) ran the same steps first.

| Check | Boot C (`a6c6072`) | Boot X (`4c1fe9e`) |
|---|---|---|
| Prime (six 404k) | 188.8 s, = `PRIME_REF` | 185.8 s, = `PRIME_REF` |
| Coding prime | 215.3 s, = `A1_TURN1` | 208.1 s, = `A1_TURN1` |
| C1 404k | 3/3, 18.98 ms | 3/3, 19.03 ms |
| `plan1` | 1/1, 196.3 tok/s | 1/1, 196.3 tok/s |
| Planning greedy, turn steps on | – | `d270793ab7a6` / `0599cd31d267` / `ff26ebf2dfeb` / `458c6f3c5ae2` = **`c72046787758`** |
| Planning greedy, harness pins (`WW_PREFIX_TURN_STEPS=0` flipped on the held engine) | – | `bd69ad3e1899` / `f2c88bd52bba` / `276dd8351570` / `2c10e19dcca4` = **`2bb91304ddcd`** |
| r82 digests (C6 404k rows = `A1`, harness pins) | – | = `A1` (boot R, C6 guard after the essays; also every C6 wave of the stress boot RS, section 7) |

## 3. API checks on the held engine (boot X)

| Check | Result |
|---|---|
| `tools/api_conformance.py --base` (live, both SDKs) | 9 passed, 0 failed |
| Streamed `stop: ["\n\n"]`, thinking on, tools offered, per wire | pass on all four: `/v1/chat/completions` and `/chat/completions` (`deepseek-reasoner`) finish `stop`, `/v1/messages` `stop_sequence`, `/v1/responses` `completed`. No streamed delta and no assembled answer contains `"\n\n"`; the answer ends after its first paragraph; the reasoning is returned (230–275 characters) |
| Tool call per wire, `stop: [" ", "<"]` | pass on all four: `get_weather` with `{"city":"Paris"}` parses (finish `tool_calls` / `tool_use` / `completed`); `tool_call_parse_failures` 0 → 0 |
| Slow reader (4 KiB receive buffer, stops reading a 60,000-token stream) | the request ended by ~100 s (row phase `cancelled`, `requests_cancelled` 1); the connection was closed at 165 s by the 60 s write deadline: `http.closed_write_stalled` 0 → 1; `connections_open` back to the idle level (3 → 2) |
| `docker kill --signal KILL white-whale-bench` | the hold ended at the next poll (`container gone`, `HOLD-EXPIRED`); the harness restored production (`restore_production: tools/ww up`, `RESTORE_IF_EXPIRED=1`) in 81 s; last line `production: up`; `tools/ww status` 200 |
| Liveness counters after the checks | `step_hang_s` 300, `step_stall_s` 0.0, `health` 200, `hop_fusion_timeouts` / `_aborts` 0 / 0 |

The graceful-down check is in section 1 (boot A) and section 6 (boot R).

## 4. Native fix GPU tests (production down)

`tools/test_gpu.sh`'s environment; the checkpoint tests with `production.env`'s `WW_*` first
([`T/`](../results/agents/session-ad-20261213/T/)).

| Test | Result |
|---|---|
| `hop::tests::cuda_hop_timeout_aborts_the_step` | ok (20.4 s): `10 pollers in 10.0008 s, 1 timed out, 9 aborted`; `1 poller + 2 x 4 spinning CTAs in 10.0002 s, 2 timed out, 17 aborted` |
| `spec_sampling_kernels_match_the_cpu_reference` (tp = 1e-40 arm) | ok: `every draft rejected, the target's argmax committed` |
| `spec_verify_split_kernel_matches_the_single_block` (tp = 1e-40 arm) | ok: `every draft rejected, the argmax committed, equal to the single block` |
| `moe::tests::cuda_slow_builder_counts_every_missing_route` (`WW_FAST_BUILD` unset) | ok: `2000 builds, every missing-route count equal to the host's` |
| The same under `compute-sanitizer --tool racecheck` (`build_decode_descriptors`) | ok, **0 hazards** (first attempt rc 127: `compute-sanitizer` not on the driver's `PATH`; rerun with the full path) |
| `model::tests::cuda_hop_late_timeout_fails_its_own_step` (production decode flags, `WW_HOP_FUSION_TIMEOUT_MS=200`) | ok (43.6 s): the stalled step failed (`hop fusion: poller timeout … last wait of the step: true`, fusion disabled for the process); the next request completed (51-token prefill, 0.70 s) |
| `model::tests::cuda_decode_fuse_identity` | ok (161 s): every arm equal; saved launches per step prep 414.0, hop 283.6, entry 154.5 exactly in the armed groups, 0 elsewhere (2k and 34k prompts) |

## 5. Hop + verify re-measure (boots C and X)

Planning C1 T = 1, halves A + B per arm, `W` (seed 1000, discarded) then one measured arm per seed; boot C =
`white-whale:a6c6072`, boot X = `white-whale:4c1fe9e`, the same steps before (section 2). Step ms = decode s / batch
steps ([`t_cmp.py`](../results/agents/session-ad-20261213/t_cmp.py)).

| Seed | C step ms | X step ms | Δ ms | C tok/s | X tok/s | Δ tok/s | Texts | `spec_sampling` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 1000 (W, discarded) | 15.495 | 15.577 | +0.082 | 171.50 | 170.60 | −0.52 % | equal | equal |
| **1000** | 15.216 | 15.123 | **−0.094** | 174.92 | 176.01 | +0.62 % | equal | equal |
| **20261210** | 16.049 | 16.056 | **+0.007** | 169.67 | 169.59 | −0.04 % | equal | equal |

- **Texts:** every task hash equals session AC's control texts at the seed (seed 1000 `a00d51ba1188` /
  `ad56ecebb841` / `583255b1e98f` / `23101452df48`; seed 20261210 `d7830b52e464` / `b5664005cd11` / `c4a358ce880c`
  / `d8386ce87f1e`). `spec_sampling` steps / proposed / accepted / residual resamples equal per arm (21,001 / 59,482
  / 35,791 / 12,834 and 31,362 / 91,223 / 55,531 / 19,179); `fallback_resamples` 0 in every arm.
- **Hop counters at the end of the T = 1 runs:** boot X `hop_fusion_timeouts` 0, `hop_fusion_aborts` 0,
  `hop_fusion_order_violations` 0 (boot C: 0 timeouts; the aborts counter does not exist on `a6c6072`).
- **Gate ±0.05 ms:** seed 20261210 passes (+0.007). Seed 1000's measured arm is −0.094 ms, outside the band in the
  favourable direction; its warm-up arm moved the other way (+0.082). The two boots are one cold boot apart, so the
  spread between them is ~±0.09 ms at seed 1000; the W + measured average is −0.006 ms. Read: **no regression**; the
  fix costs nothing measurable, as expected (the review: +2 instructions per spin, none before 100 µs).
- **Verification step time:** `step_timing` covers multi-session steps only, so C1 gives no verification share. The
  verify path ran identically (`verify_split_rounds` = `verify_prefetch_rounds` = spec steps in both images) and the
  step time is flat at seed 20261210; nothing indicates a change (expected ≤ 1 µs per step).

## 6. Restore fixture round (boot R)

Held cold boot of `white-whale:4c1fe9e`, `PRIME=none`, emptied scratch tier, production flags (`WW_PREFIX_QUEUE_PIN=1`,
async restores) + harness pins + `WW_TIMING_RESTORES=1`; session AC's `hold_arm.sh` steps, then two cold bursts
([`hold_r.sh`](../results/agents/session-ad-20261213/hold_r.sh), read-out [`analyze.py`](../results/agents/session-ad-20261213/analyze.py)).

| Read-out | Boot R | Session AC (pin arms RP1 / RP2; control RC1 / RC2) |
|---|---|---|
| Pass 1 prime (six cold ~401k) | 182.8 s | – |
| **Pass-2 last TTFT** | **0.85 s** (0.85 / 0.40 / 0.84 / 0.84 / 0.40 / 0.39) | 0.77 / 0.83 (0.81 / 0.81) |
| Pass-2 prime RAM / disk (async) | 3 / 3 (3) | 3 / 3 (3) |
| Pass-2 prepare ms / disk restore ms | 10–14 / 155–164 | – |
| P3a / P3b last TTFT | 0.81 / 0.71 s | P3b 0.68 / 0.70 |
| Identity | pass 2 (prime and both waves) = pass 1 per client; prompt tokens equal (400,629 … 401,064) | same |
| C6 404k guard | rows = **r82 digests (`A1`)**; 571.7 tok/s median | 564.8 / 563.0 |
| `prefix_restore_async` at the end | started 14, landed 14, consumed 14, **failed 0, unused 0, stale 0, panicked 0, sync_reads 0** | failed 0, unused 0 |
| Queue pin | taken 40, released 40, evictions refused 5, capped 0, held 0 | 39 / 3 / 0 / 0 |
| `prefix_disk_io` after the fixture | accepted 136 = finished 136; **refused 0, deferred written 0, deferred dropped 0, failed 0, panicked 0**; peak pending 1.46 GB | – |

- **Pass 2:** 0.85 s against 0.77 / 0.83 s with the pin in session AC (one sample; AC's first pair also moved
  0.04 s). Flat within the session-to-session spread; no synchronous fallback.

**Cold bursts** (six new ~401k contexts and one wave each, `long_ctx.sh` with another seed):

| Burst | Prime | Next-turn TTFT (each agent restores its own checkpoint) | `persist_refused` | `deferred_written` | `deferred_dropped` | `overflow` | `failed` | accepted = finished |
|---|---:|---|---:|---:|---:|---:|---:|---|
| B1 (production pool: 2,048 MiB, queue 8) | 182.7 s | 1.88–1.95 s, 333.3 tok/s | 0 | 0 | 0 | 0 | 0 | 180 = 180 |
| B2 (`WW_PREFIX_PERSIST_MIB=1`, `WW_PREFIX_PERSIST_QUEUE=1` via `/admin/flags`) | 182.5 s | 1.98–2.07 s, 337.1 tok/s | **4** | **4** | 0 | 0 | 0 | 224 = 224, pending 0 within 30 s |

- **Forced refusals:** the 1 MiB pool refused 4 persists; all 4 were written through the retry (`persist_deferred_written`
  4), nothing dropped, nothing pending 30 s after the burst. The restore-after-restart half of that gate was not run.
- **Peak pending** stayed 1.46 GB (the burst's peak was below the essays' pass 1); `persist_abandoned` 0.
- **Graceful stop** (`docker stop -t 240`, SIGTERM as `tools/ww down`) after 56 GB of snapshots: 10 s, exit code 0,
  no `engine down` line.

## 7. Resident dispatch (`WW_RESIDENT_DISPATCH`, round-2 item 9), in the review's gate order

### Gates 1–3: GPU tests (production down, with section 4)

| Gate | Test | Result |
|---|---|---|
| 1 premise | `moe::dispatch::tests::cuda_resident_dispatch_kernels` | **ok** (the unified-addressing mapping check on both devices, cold-served pass = all-VRAM pass bit for bit, counts and report, left-out branch, P2P gather = copy + scatter). The path stays eligible |
| 2 padding | `cuda_resident_dispatch_padding_cost` | **3 tokens, parity 0: 117.5 µs padded = 117.5 fitted (−0.0 µs)** (stop line 4 µs). Parity −1: −1.2 to +0.5 µs at 1–9 tokens; parity 0: +0.5 to +2.7 µs at 2–9 tokens, +5.0 µs at 1 token (1 job of 6) |
| 3 identity | `model::tests::cuda_resident_dispatch_identity` (production `WW_*`, `WW_COLD_PLAN=plans/cold-planning.json`) | First run **stopped on its own precondition**, not on a difference: the control repeat arm decoded 1,200 tokens in 199 steps (want ≥ 200; the restored repeat drafts more). Rerun with `WW_TEST_PDL_TOKENS=2400`: **ok** (348 s). Seven arms per prompt (3,576 and 34,706 tokens), 620 / 734 steps each, tokens and target snapshot equal; dispatched layers 39.6 / 40.0 per step exactly in the `on` arms; forced-miss `on` arms 24,056–34,364 host-served routes, 9,896–12,930 promotions, 0 unserved; the `on` + forced misses + `WW_DECODE_FUSE=hop` arm equal too; the residency map consistent after every arm (the test asserts it) |

### Gate 4: 10-minute C6 stress with evictions forced (boot RS)

Boot RS: `WW_RESIDENT_DISPATCH=1`, `WW_MOE_CACHE_GIB=70` (production 80: 11,288 slots for 10,460 pinned, ~830
evictable), production flags otherwise, `PRIME=none`, held ([`hold_rs.sh`](../results/agents/session-ad-20261213/hold_rs.sh)).

| Phase | Flag | Work | Dispatched layers | Miss routes | Promotions | Unserved | Evictions | `resident_experts` / capacity | `above_budget` |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| boot + warm-up | on | – | 1,000 | 3,151 | 514 | 0 | 3,232 | 11,288 / 11,288 | 0 |
| s1 (7.5 min) | on | C6 404k coding: cold prefill + 8 waves | 72,000 | 451,161 | 34,503 | 0 | 57,743 | 11,288 / 11,288 | 0 |
| flip off at idle, s2 (1.5 min) | off | six 100k essay contexts + 2 waves | +0 | +6 | +6 | 0 | 157,324 | 11,288 / 11,288 | 0 |
| flip on at idle, s3 (4.8 min) | on | C6 404k again (restored) + 8 waves | 142,920 | 887,637 | 70,813 | 0 | 216,478 | 11,288 / 11,288 | 0 |

- **Pass:** `resident_dispatch_unserved_routes` 0 throughout; promotions and miss routes > 0; no `missing LRU slot`,
  no fatal line, Xid 519 → 519; the cache never grew past its budget (`resident_experts` = capacity, `above_budget`
  0); both idle flips applied at the first try. During the off phase the dispatch counters still moved by 4 miss layers,
  6 routes and 6 promotions (reports of the last dispatched layers drained after the flip; the H1 hand-over), with
  no eviction failure afterwards.
- **Identity under stress:** every C6 wave of s1 and s3 (18 waves) returned the r82 digests (`A1`) per client.
- **Not a speed read:** with 70 GiB the C6 aggregate is ~150–160 tok/s (production ~570): the cache thrashes by design.


### Gate 5: held bracket (boot RB)

Boot RB: `white-whale:4c1fe9e`, production flags + harness pins, `BOOT_ENV=WW_PREFIX_TURN_STEPS=1`, `PRIME=cold`;
harness arms `C`, `A:WW_RESIDENT_DISPATCH=1`, `C` with phases `c6,c1,plan1` (G1 and the 404k guards, warm on one boot
instead of the plan's cold guard boot), then held planning C1 T = 1 (halves A + B per arm):
`C` = production (hop on), `DH` = `WW_RESIDENT_DISPATCH=1` (with production's hop, what a promotion would run), `D` =
dispatch with `WW_DECODE_FUSE=` (hop off); seed 1000 `W C DH D C`, seed 20261210 `W C D DH C`
([`hold_rb.sh`](../results/agents/session-ad-20261213/hold_rb.sh), tables [`t_table_RB.txt`](../results/agents/session-ad-20261213/t_table_RB.txt),
[`rd_cost.txt`](../results/agents/session-ad-20261213/rd_cost.txt)).

**Guards and G1 (harness arms):**

| Phase | C1 | A (dispatch) | C2 | Hashes |
|---|---:|---:|---:|---|
| C6 404k step ms (forward ms) | 41.10 (38.70) | **75.42** (46.05) | 41.13 (38.68) | 18/18 every arm |
| C1 404k step ms | 18.77 | **26.35** | 18.85 | 3/3 every arm |
| `plan1` greedy tok/s | 194.84 | **150.91** | 195.45 | 1/1 every arm (G1 pass) |

- C6: the `step_timing` finish phase (the host's wait for the device) grew 0.69 → 16.35 s over 474 timed steps
  (+33 ms per step); the forward (enqueue) +7 ms. The device work is longer, not the host lead.

**Planning C1 T = 1:**

#### Seed 1000 (control average 15.171 ms, 175.45 tok/s, 3.899 misses/step; controls 15.220 / 15.123)

| # | Arm | Halves | tok/s | Tokens/step | Step ms | Δ ms vs control avg | Δ ms vs interpolated | Δ tok/s | misses/step | Δ misses | fetch-split layers/step | spec steps / proposed / accepted | Text |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | W | AB | 168.76 | 2.657 | 15.747 | +0.576 |  | -3.81 % | 4.454 | +14.3 % | 3.737 | 21001 / 59482 / 35791 | = control |
| 1 | C | AB | 174.88 | 2.662 | 15.220 | +0.049 |  | -0.32 % | 4.217 | +8.2 % | 3.585 | 21001 / 59482 / 35791 | = control |
| 2 | DH | AB | 139.73 | 2.662 | 19.048 | +3.877 | +3.861 | -20.35 % | 3.724 | -4.5 % | 0.007 | 21001 / 59482 / 35791 | = control |
| 3 | D | AB | 140.67 | 2.662 | 18.921 | +3.750 | +3.766 | -19.82 % | 3.567 | -8.5 % | 0.007 | 21001 / 59482 / 35791 | = control |
| 4 | C | AB | 176.01 | 2.662 | 15.123 | -0.049 |  | +0.32 % | 3.580 | -8.2 % | 3.086 | 21001 / 59482 / 35791 | = control |

control text (1000): a00d51ba1188 ad56ecebb841 583255b1e98f 23101452df48

#### Seed 20261210 (control average 15.705 ms, 173.53 tok/s, 3.923 misses/step; controls 15.720 / 15.689)

| # | Arm | Halves | tok/s | Tokens/step | Step ms | Δ ms vs control avg | Δ ms vs interpolated | Δ tok/s | misses/step | Δ misses | fetch-split layers/step | spec steps / proposed / accepted | Text |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | W | AB | 167.99 | 2.723 | 16.209 | +0.504 |  | -3.19 % | 3.667 | -6.5 % | 3.136 | 31362 / 91223 / 55531 | = control |
| 1 | C | AB | 173.35 | 2.725 | 15.720 | +0.016 |  | -0.10 % | 4.016 | +2.4 % | 3.451 | 31362 / 91223 / 55531 | = control |
| 2 | D | AB | 136.96 | 2.725 | 19.898 | +4.194 | +4.188 | -21.08 % | 3.814 | -2.8 % | 0.003 | 31362 / 91223 / 55531 | = control |
| 3 | DH | AB | 137.85 | 2.725 | 19.769 | +4.065 | +4.070 | -20.56 % | 3.736 | -4.8 % | 0.003 | 31362 / 91223 / 55531 | = control |
| 4 | C | AB | 173.70 | 2.725 | 15.689 | -0.016 |  | +0.10 % | 3.830 | -2.4 % | 3.294 | 31362 / 91223 / 55531 | = control |

control text (20261210): d7830b52e464 b5664005cd11 c4a358ce880c d8386ce87f1e

**Cost per host-served route** (`resident_dispatch_miss_routes`: an expert neither in a slot nor pinned, read by
the expert pass from its pinned cold-plan copy over PCIe):

| Seed | # | Arm | Step ms | Δ ms vs control avg | Host-served routes / step | Miss layers / step | Promotions / step | Δ ms per route |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1000 | 0 | W | 15.747 | +0.576 | 0.00 | 0.00 | 0.00 |  |
| 1000 | 1 | C | 15.220 | +0.049 | 0.00 | 0.00 | 0.00 |  |
| 1000 | 2 | DH | 19.048 | +3.877 | 3.91 | 3.16 | 3.29 | 0.99 |
| 1000 | 3 | D | 18.921 | +3.750 | 3.72 | 3.03 | 3.18 | 1.01 |
| 1000 | 4 | C | 15.123 | -0.049 | 0.00 | 0.00 | 0.00 |  |
| 20261210 | 0 | W | 16.209 | +0.504 | 0.00 | 0.00 | 0.00 |  |
| 20261210 | 1 | C | 15.720 | +0.016 | 0.00 | 0.00 | 0.00 |  |
| 20261210 | 2 | D | 19.898 | +4.194 | 4.09 | 3.25 | 3.38 | 1.03 |
| 20261210 | 3 | DH | 19.769 | +4.065 | 3.99 | 3.19 | 3.31 | 1.02 |
| 20261210 | 4 | C | 15.689 | -0.016 | 0.00 | 0.00 | 0.00 |  |

| Harness phase | C1 | A (dispatch) | C2 | Δ (A − control avg) | Host-served routes / step | Δ ms per route |
|---|---:|---:|---:|---:|---:|---:|
| c6 (step ms) | 41.1 | 75.42 | 41.13 | +34.30 ms per step | 29.48 | 1.16 |
| c1 (step ms) | 18.77 | 26.35 | 18.85 | +7.54 ms per step | 6.12 | 1.23 |
| plan1 (tok/s) | 194.84 | 150.91 | 195.45 | +4.74 ms per step | 4.61 | 1.03 |

- **Every regime pays ~1.0–1.2 ms per host-served route**, linear in the route count: 404k C6 (29.5 routes per step)
  +34 ms, 404k C1 (6.1) +7.5 ms, planning (3.9–4.6) +3.8 to +4.7 ms. The note's estimate was +0 to +95 µs per miss
  *layer* (§5.2): the in-kernel read of a 12.7 MiB expert over PCIe is the cost, about 12 GB/s effective, far below
  the copy engine's upload the waiting path uses (and overlaps).
- The saved route read-backs do not show against this: the planning step has ~3.9 host-served routes, so even the
  modelled −0.31 to −0.48 ms gain is ~4 ms short.
- Dispatch lowered the expert-cache misses per step (3.72 / 3.74 against the controls' 3.90 / 3.92: promotions
  instead of uploads), but the routes served from host memory in the meantime are what costs.
- `D` (dispatch with hop off) costs the same as `DH` (+3.75 / +4.19 ms): the hop fusion does not interact.

**Verdict (plan step 5): reject** — `DH` +3.88 / +4.07 ms per planning step (bar −0.15 ms; kill at +0.05 ms), C6 404k
+34 ms and C1 404k +7.5 ms per step (guards fail); identity holds everywhere (G1, G2 texts and `spec_sampling`
counters, C6 / C1 hashes, `unserved_routes` 0, Xid unchanged). Kept default off, not rolled. **Reopen trigger:** a
miss path that does not read experts over PCIe inside the expert pass (copy-engine upload into a slot before the
pass, as the waiting path does, or a host-served route count near zero at the target context), measured by the
per-route cost above (target ≤ 0.05 ms per route).

## 8. Incidents and deviations

- **Boot X's first attempt died loading (19:37, `CUDA out of memory allocating expert-slot on device 1`).** At
  19:35:02 another agent's Python test suite (worktree `fix/ops-pass4`, `turn_ttft.sh` refused-step test) ran the
  real `tools/ww up` on this host ([`old/`](../results/agents/session-ad-20261213/old/): its `restore.log` was in
  `/tmp/turn_ttft-refused.*`), so production loaded onto GPUs 1 and 2 beside the booting bench engine. Production
  came up; the bench boot failed; Xid unchanged. Ops review passes 4–5 (merged on origin/main during this session:
  refused `turn_ttft` steps touch nothing, a test sandbox, a GPU lock for GPU tests) address exactly this. The rest of
  the session ran under [`guard.sh`](../results/agents/session-ad-20261213/guard.sh) (stop a production container that
  appears while a bench engine runs); it never fired.
- **The checkout's branch was reset under the session** (18:46, another agent's `git reset` to origin/main
  `b77c5e4e`). The image and the test binary were built before; the harness scripts ran from the newer main. The
  records were committed from a separate worktree.
- **Racecheck PATH:** the first racecheck run failed to start (`compute-sanitizer` not on the driver's `PATH`); rerun
  with the full path (section 4).
- **`cuda_resident_dispatch_identity` precondition** (section 7): the default 1,200-token budget is too small for
  the restored control repeat at production settings (199 steps); 2,400 passes. The test's message already names the
  knob (`raise WW_TEST_PDL_TOKENS`); `tools/test_gpu.sh`'s command line could carry it.
- **Graceful-down flush line:** expected by the brief, not printed by design on a clean stop (section 1).
- **Dropped:** the miss-heavy arm of the resident-dispatch bracket (plan step 3: a coding phase, then planning half A
  `C` / `DH`), for time; the restart-and-restore half of the forced-refusal gate; the taken-port and injected-fault
  liveness gates (not in this session's brief).

## 9. What is next

- **Roll:** `white-whale:4c1fe9e` (or a later main with only harness changes: since `4c1fe9e6` the engine source
  differs only in an `env_registry` list entry) is ready for the user's roll decision. The first production boot
  misses the prefix tier once (prompt-path epoch); the CHANGELOG draft lists the client-visible changes.
- **Not run on a GPU:** the taken-port and injected-sticky-fault liveness gates, the forced-refusal
  restart-and-restore check, the disk-touch check, the next-boot `tmp_files_removed` after a clean stop.
- **Resident dispatch:** rejected as built (section 7); reopen only with a miss path that keeps experts off the PCIe
  read inside the pass.
- **Test knob:** `cuda_resident_dispatch_identity` needs `WW_TEST_PDL_TOKENS=2400` at production settings.

## Files

| File | What |
|---|---|
| `A/` | boot A: `timeline.txt`, `boot.log`, `checks.txt`, `flags.json`, `metrics-boot.json`, `down.*`, `neg-*.log` (G-1) |
| `T/` | GPU test logs (`hop_timeout`, `spec_*`, `slow_builder*`, `hop_late_timeout`, `decode_fuse_identity`, `rd_*`) |
| `C/`, `X/` | boots C and X: harness arm, `runs/` (T = 1 halves, `/metrics` before / after, greedy `g0-*` / `gz-*`, API `api-*.json`, `conformance.txt`) |
| `R/` | restore fixture: `runs/essays/`, `restores*.log`, `metrics-*.json`, `stop-tail.log`, `server.log.gz` |
| `RS/`, `RB/` | resident-dispatch stress and bracket (`runs/`, harness arms `C1`, `A`, `C2`) |
| `t_cmp.txt`, `t_table_RB.txt`, `rd_cost.txt`, `R.analyze.json` | analysis outputs |
| `old/` | the aborted first boot A (no key in the helper) and boot X's OOM attempt |
| `run.log`, `queue`, `guard.log` | stage log, queue, collision guard |
