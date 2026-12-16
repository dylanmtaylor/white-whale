# White Whale vs vLLM on the 1214 pack, session cmp-1214 (2026-12-15)

One GPU session on the benchmark workstation, 2026-12-15 18:09 – 01:18 PST (host clock). Part 1 measured the pinned
drafter experts (audit lever C) on the 1214 pack. Part 2 compared White Whale with the author's vLLM stack on the same
checkpoint, two fresh-boot runs per engine, plus a quality suite on both. For readers of [BENCHMARKS.md](../../BENCHMARKS.md),
which carries the current numbers, and of the [ledger](../experiment-ledger.md).

Code: branch `session/cmp-1214-20261215` from `origin/main` `6e82f9a4` (worktree `/tmp/ww-cmp`). Plan:
[cmp-1214](../harness/plans/cmp-1214.md). Raw data: [results/agents/session-cmp-1214-20261215/](../results/agents/session-cmp-1214-20261215/).
CPU socket power cap 225 W (user-reported; not readable without root). Noise band for C6 decode: ±8 %.

**Verdict:**

- **Part 1: pinned drafter experts measured flat, not promoted.** The drafter misses 0.04–0.10 times per planning
  step, 0.25 per C1 404k step and 1.49 per C6 404k step on 1214. The draft plan removed ~95 % of the pageable drafter
  uploads in planning (63–69 % in the C1 / C6 arms) with identical outputs, but every step time stayed within 0.04 ms
  of the two control boots ([Part 1](#part-1-pinned-drafter-experts)). No new image, no template line.
- **Part 2: White Whale against vLLM on the 1214 pack**, two fresh-boot runs per engine (N1 V1 N2 V2), the same
  client scripts and fixtures as session V:
  - **White Whale wins decode everywhere:** C1 404k +12.5 %, C6 404k +35.8 %, 25.6k edits +58 / +51 %, short decode
    +34 to +61 %, 400k essays +55 % (second pass); also warm repeats (−50 to −73 %), restoring six cached ~401k
    contexts (0.82 against 1.42 s), the last first token of the six-client prime (180.2 against 186.3 s), user turns
    and boot time.
  - **vLLM now wins cold prefill:** single cold prompts 60k / 196k / 505k 3.88 / 12.89 / 36.06 s against 4.57 / 14.71
    / 39.59 s (White Whale +18 / +14 / +10 %), the second cold 6 x 404k (+2.0 %), the essays' cold prime (+8.7 %),
    the six cold 25.6k edits sharing a prefix (2.28 against 2.68 s). In session V (1017 pack, 180 W CPU cap) White
    Whale had led these rows 2.1–2.2x.
  - **vLLM still wins** planning decode (T = 0 −4.6 %, T = 1 −1.5 / −10.3 %, C3 aggregate −20.2 %), tool-turn TTFT
    (0.174 against 0.191 s) and the first client of the six-prompt burst (37.7 against 180.0 s; prompt order, not
    prefill speed: the last first token comes 6 s sooner on White Whale).
- **Quality equal within one or two items** (greedy, thinking off): GSM8K-200 White Whale 99.0 %, vLLM 98.5 %;
  HumanEval-164 98.2 % against 97.6 %; needles 400k 5/5 both, 100k 4/5 both (the same depth misses on both engines).
- **Page cache:** the Engram tables were 89–100 % resident during the White Whale runs and 64–78 % during the vLLM
  runs after their primes. The pre-run read of both shards did not stay in the cache beside vLLM (1.5 / 3.7 %
  resident after it), so the vLLM runs were not warmed identically ([page cache](#vllm-and-the-engram-page-cache)).
- **No faults:** Xid 0 before and after every boot, no fatal log line, hang or request error.
- **Production at the end:** `white-whale:latest` (`0f6b1b3`, unchanged), restored by the rotation tool at 01:16 PST;
  health 200, chat direct and through LiteLLM; every flag at its pre-session value; the vLLM container is down and its
  cache kept.

## Setup

| Item | Value |
|---|---|
| Session driver | [`session.sh`](../results/agents/session-cmp-1214-20261215/session.sh): one process held the GPU job lock (fd 9) from 18:09 to the end and ran every stage from a queue; production stopped with the workstation's rotation tool after an idle check, restored with it at the end |
| Image | `white-whale:6e82f9a` (`sha256:86df6216261e`, revision `6e82f9a4`, built with `deploy/build-image.sh host` through `tools/ww_build.sh`, `LATEST=0`): every White Whale boot of both parts. Production ran `white-whale:latest` = `0f6b1b3` before and after |
| Part 1 boots | `warm_bracket.sh` held boots, production settings + harness pins, `WW_PREFIX_TURN_STEPS=1` at boot (production's schedule), private scratch tiers deleted after each boot |
| Part 2 runs | session V's [`final.sh`](../results/agents/session-cmp-1214-20261215/cmp/final.sh), fixtures unchanged, through [`arm.sh`](../results/agents/session-cmp-1214-20261215/arm.sh) |
| `/home` | 1,000 GiB free at the start, 1,000 GiB at the end |

| Time (PST) | Stage |
|---|---|
| 18:05 – 18:08 | image `white-whale:6e82f9a` built (production serving), production's flags recorded |
| 18:09 | session start; production idle, stopped (`model-cli stop`) |
| 18:09 – 18:18 | stats boot, first try: discarded (the worktree had no `deploy/.env`, so the harness found no key and the bench engine ran open; [`ST-aborted-nokey`](../results/agents/session-cmp-1214-20261215/ST-aborted-nokey/)) |
| 18:18 – 18:43 | stats boot ST |
| 18:43 – 18:46 | draft plan; GPU test (first try killed by the build wrapper's memory cap, rerun passed) |
| 18:46 – 20:46 | boots C1, D1, C2 (~40 min each) |
| 20:46 – 21:49 | N1 (White Whale) |
| 21:49 – 22:54 | V1 (vLLM) |
| 22:54 – 00:04 | N2 (White Whale), quality 23:59 – 00:04 |
| 00:04 – 01:16 | V2 (vLLM), quality 01:11 – 01:16 |
| 01:16 – 01:18 | production restored (`model-cli switch white-whale`), health 200 |

## Part 1: pinned drafter experts

Design: [pinned drafter experts note](../../docs/notes/pinned-draft-experts-2026-12-15.md). An optional `draft` list
in the cold plan pins drafter experts in host memory at boot, so a drafter slot miss copies from pinned memory
asynchronously instead of two synchronous pageable copies from the checkpoint. Same bytes either way.

**Verdict: flat, not promoted.** Production keeps `WW_COLD_PLAN=/plans/cold-planning-1214.json`; no model-cli
template line. `plans/cold-planning-1214-draft.json` stays bundled and unused ([bundled plans](../../docs/setup.md#bundled-plans)).

### Stats boot (ST): how often the drafter misses

One held boot, production settings + harness pins, `WW_PREFIX_TURN_STEPS=1`, `WW_EXPERT_STATS`, `PRIME=none`
([`hold_st.sh`](../results/agents/session-cmp-1214-20261215/hold_st.sh)). The stats file was copied after each fixture;
[`stats_diff.py`](../results/agents/session-cmp-1214-20261215/stats_diff.py) separates them.

| Fixture | Batch steps | Drafter uploads per step (`/metrics`, all pageable) | Drafter misses per step (stats file) | Expert misses per step, all layers | tok/s |
|---|---:|---:|---:|---:|---:|
| Planning C1 T = 1, seed 1000, half A / B | 14,324 / 11,459 | 0.099 / 0.048 | 0.078 (both halves) | 4.09 / 3.24 | 203.2 / 177.6 |
| Planning C1 T = 1, seed 20261210, half A / B | 11,256 / 14,641 | 0.063 / 0.043 | 0.052 (both halves) | 3.58 / 2.82 | 192.1 / 175.3 |
| C1 404k, three rounds (the first after agent 0's cold 404k prompt) | 594 | 0.246 | 0.089 | 3.56 | 323.1 |
| C6 404k, four rounds (after five more cold 404k prompts) | 1,043 | 1.49 | 1.38 | 30.05 | 580.8 |

- The two counts differ on C1: `/metrics` counts every drafter slot upload, the stats file only those of decode
  steps (the C1 window contains a cold 404k prompt).
- At the measured 344–443 µs per pageable upload ([audit §7](../../docs/notes/pcie-nvme-bandwidth-audit-2026-12-13.md)),
  the opportunity is ~0.02–0.04 ms per planning step, ~0.1 ms per C1 step and ~0.5 ms per C6 step, if every upload
  were on the critical path (an upper bound).

**Plan** ([`mkplan.sh`](../results/agents/session-cmp-1214-20261215/mkplan.sh)): `tools/make_plan.py --base
plans/cold-planning-1214.json` with C6 x 1, C1 x 0.5 and the two planning runs x 0.5 each, `--draft-budget-mib 1626`:
128 drafter experts (stages 0 / 1 / 2: 43 / 44 / 41; 1.59 GiB pinned host RAM), cold lists equal to the base. Covered
share of the recorded drafter misses: C6 78.7 %, C1 100 %, planning 84.6 / 92.9 %.

**GPU test** ([`gpu_test.sh`](../results/agents/session-cmp-1214-20261215/gpu_test.sh), `tools/test_gpu.sh` filtered to
`moe::draft_pinned::tests::cuda_pinned_draft_experts_match_pageable`, production env): **pass** (94 drafter uploads
pageable, then the same 94 pinned; outputs bit for bit equal).

- The first try exported production's `WW_COLD_PLAN`: the test process pins the 4,900 cold experts (61 GiB), above
  `tools/ww_build.sh`'s 32 GiB memory cap, and was killed (rc 137) before the first pass
  ([`T/test-1-oom.log`](../results/agents/session-cmp-1214-20261215/T/test-1-oom.log)). The rerun left `WW_COLD_PLAN`
  unset, as the test's header allows; the cold plan is not what the test compares.

### Bracket (boots C1, D1, C2: control / draft plan / control)

Each boot ([`stage.sh`](../results/agents/session-cmp-1214-20261215/stage.sh), [`hold.sh`](../results/agents/session-cmp-1214-20261215/hold.sh)):
cold prime (six 404k, coding prime, 25k prime), arm `C` (C6 404k, C1 404k, 25k), then held: planning greedy (four
tasks), planning C1 T = 1 (a discarded seed-1000 pass, then seed bases 1000 and 20261210, halves A + B), coding guard
(C6 404k, four rounds). Tables: [`tables_p1.py`](../results/agents/session-cmp-1214-20261215/tables_p1.py) →
[`tables_p1.txt`](../results/agents/session-cmp-1214-20261215/tables_p1.txt).

| Boot | Plan | Planning T = 1 s1000 tok/s (step ms) | s20261210 tok/s (step ms) | C1 404k tok/s (step ms) | C6 404k tok/s (step ms) | 25k tok/s | Coding guard tok/s | Planning greedy tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | `cold-planning-1214` | 191.4 (15.57) | 182.1 (15.65) | 314.1 (17.44) | 589.8 (38.63) | 867.7 | 562.6 | 199.6 |
| **D1** | **`cold-planning-1214-draft`** | **191.3 (15.58)** | **181.8 (15.68)** | **314.2 (17.43)** | **590.0 (38.62)** | **888.9** | **567.9** | **199.5** |
| C2 | `cold-planning-1214` | 191.4 (15.57) | 181.8 (15.67) | 314.0 (17.45) | 588.8 (38.69) | 891.2 | 564.1 | 199.4 |

Drafter slot uploads per batch step, pinned / pageable (expert misses per step, all layers, in brackets):

| Boot | Planning T = 1 s1000 | s20261210 | C1 404k | C6 404k | Coding guard | Planning greedy |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 0 / 0.083 (4.30) | 0 / 0.068 (3.46) | 0 / 0.167 (4.05) | 0 / 0.650 (18.97) | 0 / 1.487 (42.94) | 0 / 0.106 (4.92) |
| **D1** | **0.080 / 0.003** (4.30) | **0.064 / 0.004** (3.45) | **0.114 / 0.052** (4.05) | **0.404 / 0.239** (18.94) | **1.463 / 0.015** (42.91) | **0.084 / 0.021** (4.93) |
| C2 | 0 / 0.083 (4.30) | 0 / 0.068 (3.45) | 0 / 0.167 (4.05) | 0 / 0.653 (18.97) | 0 / 1.480 (42.97) | 0 / 0.107 (4.93) |

- **Mechanism works:** pageable drafter uploads fall ~95 % in planning T = 1 and the coding guard, 69 % in the C1
  arm and 63 % in the C6 arm (the C6 arm right after the coding prime misses drafter experts outside the list); over
  the whole boot 11,629 / 11,613 pageable (controls) against 1,517 pageable + 10,045 pinned (D1). Expert misses
  unchanged.
- **Speed is flat:** every step time within 0.04 ms of the controls' mean (planning +0.01 / +0.02 ms, C1 −0.015 ms,
  C6 −0.04 ms); 25k and the coding guard inside the two controls' spread (867.7–891.2 and 562.6–564.1 tok/s; D1's
  guard +0.8 % over the higher control).
- **Identity:** every boot: prime = `PRIME_REF`, C6 18/18 and C1 3/3 = `A1_TURN1`, 25k 2/2 = `REF25`, planning greedy
  `04b240a7b7a0`; T = 1 task hashes and the coding guard equal across the three boots
  ([`identity_p1.txt`](../results/agents/session-cmp-1214-20261215/identity_p1.txt)).
- **VRAM (1 s `memory.free`):** decode phases (C6, C1, 25k, coding guard) ≥ 1,362 MiB on every boot; prompt and planning phases dip as before (lowest
  26 / 150 MiB in D1, 86 / 374 C1, 88 / 600 C2), no failed allocation (`exhausted` 0; 44–52 recovered retries per boot).
- **Decision:** the rule was "promote if tok/s gains or is flat and pageable drafter uploads drop to ~0". Speed is flat,
  but the pageable path does not reach ~0 in the C1 / C6 arms, and the list costs 1.59 GiB of pinned host RAM for no
  measurable gain. Not promoted; the reopen trigger is in the note.
- Not run: the nsys capture of the note's stage B2 (it would show the host-sync `cudaMemcpy` line; with flat step
  times it cannot change the verdict).

## Part 2: White Whale against vLLM on the 1214 pack

### Method

| | White Whale | vLLM |
|---|---|---|
| Stack | `white-whale:6e82f9a` (`sha256:86df6216261e`, revision `6e82f9a4` = `origin/main`: `v0.2.1` plus the unreleased transient floor, off, and the pinned-drafter code, unused). Production runs `0f6b1b3` (`v0.2.1`) | [deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000) at commit `03ce658b` (clean): Diffbot's vLLM recipe plus its own tuning, not stock vLLM. Image `dsv41-flash-1214-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b8a15`), compose `compose/docker-compose.yml` (sha256 `774ae611f18d34e7`) |
| Configuration | Production's own flags: the 182 `WW_*` values of the running production container (key, setup names and build revision excluded; [native-flags.env](../results/agents/session-cmp-1214-20261215/cmp/native-flags.env)) as boot arguments, `WW_COLD_PLAN=/plans/cold-planning-1214.json` (Part 1's outcome) | The compose file unchanged, plus an override that only sets `DSV41_LMCACHE_DIR` to a fresh directory per run (deleted after it), so no run restores another's prompts; the stack's own LMCache tier (`lmcache/`) was not touched |
| Added for the run | `WW_STEP_TIMING=1`, `WW_MOE_STATS=0` (observability), GPU core dumps, the hang watchdog, a fresh prefix tier; `WW_PREFIX_TURN_STEPS=1`, `WW_IDLE_OWN_OUTPUT=1`, `WW_DEFAULT_MAX_TOKENS=65536` (production's values, overriding the harness pins) | Nothing |
| Serving | TP2, 524,288 context, chunk 12,288, released DSpark head, `WW_SPEC_K_SOLO=6`, cold plan 4,900 experts | TP2, 512k context, `--max-num-seqs 6`, chunk 8192, fp8 KV (2.77M-token pool), DSpark k = 5, CPU decode experts, NVMe Engram, LMCache 48 GiB RAM + 128 GiB disk, host-expert plan `plan-1214-agent30-c512.json` |
| Boot check | Bench container env against production ([N1.envdiff](../results/agents/session-cmp-1214-20261215/cmp/N1.envdiff)): no production value differs; the same 16 explicit engine defaults, two observability names and six core-dump names as session V | — |

- **Sequence per run** (session V's [`final.sh`](../results/agents/session-cmp-1214-20261215/cmp/final.sh), fixtures
  unchanged): warm-up, prime (six cold 404k), C6 404k, C1 404k, 25.6k edits C6 / C1, 100k needles, single prompts
  (cold set a, exact repeats, cold set b), short decode C1 / C4 / C6, 400k essays twice, 400k needles, agent turns
  (two closed-loop planning halves, greedy, 2 s think time, exact re-send), planning T = 0, T = 1 (seed bases 1000,
  20261210), default set T = 0 / T = 1, planning C3 T = 1. vLLM gets `chat_template_kwargs` thinking + `high` on the
  app fixture.
- **Added to session V's script:** page-cache snapshots and the shard read ([below](#vllm-and-the-engram-page-cache));
  the quality phase after the timed phases of N2 and V2 (`QUALITY=1`, not timed).
- **Session rules:** the GPU job lock held for the whole session, client runs in timed windows, the key only in a
  header file or the client's environment, stop on an Xid change, a fatal log line, a hang, a dead container or `/home`
  below 80 GiB.
- **Same for both:** GPUs 1 and 2 (600 W limit, no clock lock; peak 475–477 W White Whale, 551–555 W vLLM; 53 / 55 °C;
  median busy SM clock 2,782–2,790 / 2,827 MHz); GPU 0 ran Winnow and the desktop; port 8001 and the same key; CPU
  socket cap 225 W (user-reported).
- **Δ %** = (White Whale mean − vLLM mean) ÷ vLLM mean. For time rows a negative Δ means White Whale is faster; for
  rate rows a positive Δ means White Whale is faster.

### Results

Tables: [`two_run_tbl.py`](../results/agents/session-cmp-1214-20261215/cmp/two_run_tbl.py) →
[`tables-two-run.md`](../results/agents/session-cmp-1214-20261215/cmp/tables-two-run.md) (from `final_tbl.py` /
`app_tbl.py`: [`tables-final.txt`](../results/agents/session-cmp-1214-20261215/cmp/tables-final.txt),
[`tables-app.txt`](../results/agents/session-cmp-1214-20261215/cmp/tables-app.txt)).

| Fixture | White Whale N1 / N2 | WW mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Cold TTFT 60k (s, mean of seed sets a and b) | 4.57 / 4.58 | **4.57** | 3.88 / 3.87 | **3.88** | +18.0 % |
| Cold TTFT 196k (s) | 14.77 / 14.64 | **14.71** | 13.00 / 12.77 | **12.89** | +14.1 % |
| Cold TTFT 505k (s) | 39.83 / 39.35 | **39.59** | 36.47 / 35.65 | **36.06** | +9.8 % |
| Warm exact-repeat TTFT 60k (s) | 0.064 / 0.101 | **0.082** | 0.163 / 0.163 | **0.163** | -49.6 % |
| Warm exact-repeat TTFT 196k (s) | 0.084 / 0.083 | **0.084** | 0.248 / 0.247 | **0.247** | -66.2 % |
| Warm exact-repeat TTFT 505k (s) | 0.109 / 0.111 | **0.110** | 0.408 / 0.416 | **0.412** | -73.3 % |
| Six-client 404k cold prime: last first token (s) | 180.2 / 180.2 | **180.2** | 188.4 / 184.1 | **186.3** | -3.2 % |
| Six-client 404k cold prime: mean TTFT (s) | 180.1 / 180.1 | **180.1** | 113.2 / 111.8 | **112.5** | +60.1 % |
| Six-client 404k cold prime: first client's TTFT (s) | 180.1 / 180.0 | **180.0** | 37.5 / 37.9 | **37.7** | +378.0 % |
| Prime aggregate prefill rate (tok/s) | 13,449 / 13,452 | **13,451** | 12,865 / 13,164 | **13,015** | +3.3 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 180.4 / 181.1 | **180.7** | 177.7 / 176.7 | **177.2** | +2.0 % |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 317.3 / 317.4 | **317.4** | 279.1 / 285.1 | **282.1** | +12.5 % |
| C1 404k step (ms) | 17.26 / 17.26 | **17.26** | 18.10 / 17.82 | **17.96** | -3.9 % |
| C1 404k tokens per step | 5.49 / 5.49 | **5.49** | 5.06 / 5.09 | **5.08** | +8.2 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 593.8 / 592.5 | **593.2** | 432.7 / 440.9 | **436.8** | +35.8 % |
| C6 404k step from client spans (ms) | 43.3 / 43.4 | **43.3** | 66.7 / 66.0 | **66.3** | -34.6 % |
| C6 404k tokens per step per sequence | 4.29 / 4.29 | **4.29** | 4.82 / 4.86 | **4.84** | -11.4 % |
| C6 404k first token after the prime, slowest client (s) | 0.69 / 0.69 | **0.69** | 1.84 / 1.54 | **1.69** | -59.3 % |
| C1 404k first token (s) | 0.13 / 0.13 | **0.13** | 0.40 / 0.40 | **0.40** | -66.9 % |
| 25.6k edits C1, measured wave (tok/s) | 453.4 / 451.4 | **452.4** | 302.6 / 270.7 | **286.7** | +57.8 % |
| 25.6k edits C6, measured wave (tok/s) | 889.3 / 859.8 | **874.6** | 585.6 / 574.8 | **580.2** | +50.7 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.67 / 2.70 | **2.68** | 2.29 / 2.28 | **2.28** | +17.4 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.28 / 0.23 | **0.26** | 0.59 / 0.56 | **0.58** | -55.9 % |
| Short coding decode C1, median of 6 waves (tok/s) | 462.0 / 459.1 | **460.5** | 288.4 / 282.7 | **285.5** | +61.3 % |
| Short coding decode C4 (tok/s) | 832.1 / 823.2 | **827.7** | 566.0 / 570.1 | **568.1** | +45.7 % |
| Short coding decode C6 (tok/s) | 875.3 / 867.6 | **871.5** | 651.8 / 648.3 | **650.1** | +34.1 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 181.4 / 181.8 | **181.6** | 169.5 / 164.7 | **167.1** | +8.7 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 311.0 / 314.6 | **312.8** | 149.8 / 149.2 | **149.5** | +109.2 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.82 / 0.83 | **0.82** | 1.47 / 1.37 | **1.42** | -42.2 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 339.9 / 338.5 | **339.2** | 219.9 / 217.0 | **218.4** | +55.3 % |
| 400k needles: hits of 5 | 5 / 5 | **5** | 5 / 5 | **5** | +0.0 % |
| 400k needles: mean s per request | 30.7 / 30.6 | **30.6** | 28.7 / 28.1 | **28.4** | +8.0 % |
| Planning C1, T = 0 (tok/s) | 197.8 / 197.4 | **197.6** | 216.9 / 197.2 | **207.1** | -4.6 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 188.8 / 186.5 | **187.6** | 193.1 / 187.8 | **190.5** | -1.5 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 183.3 / 182.1 | **182.7** | 210.9 / 196.6 | **203.8** | -10.3 % |
| Planning C3, T = 1, aggregate (tok/s) | 254.7 / 254.4 | **254.6** | 321.4 / 316.7 | **319.0** | -20.2 % |
| Default (code) set C1, T = 0 (tok/s) | 657.0 / 657.0 | **657.0** | 323.7 / 307.7 | **315.7** | +108.1 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 238.6 / 237.3 | **237.9** | 224.4 / 245.7 | **235.0** | +1.2 % |
| Agent turns: tool turns, median TTFT (s) | 0.195 / 0.186 | **0.191** | 0.174 / 0.173 | **0.174** | +10.0 % |
| Agent turns: user turns, median TTFT (s) | 0.225 / 0.224 | **0.224** | 0.232 / 0.240 | **0.236** | -4.8 % |
| Agent turns: all requests, median TTFT (s) | 0.178 / 0.167 | **0.173** | 0.199 / 0.209 | **0.204** | -15.3 % |
| Boot to serving (s) | 79 / 89 | **84** | 323 / 319 | **321** | -73.8 % |

- Cold single prompts: the mean of seed sets a and b per run.
- **Default (code) set at T = 0 (+108 %) is a text effect, not an engine one:** both engines hit the output limit on
  every task. On three of White Whale's five tasks the greedy text repeats, and its lookup drafter accepts 24–42
  tokens per step there (17.3 accepted of 20.9 proposed per step over the set); vLLM's DSpark accepts 4.2 of 5. The
  row compares two different texts.
- Planning and default-set rows decode different texts on the two engines (sampler, rng, thinking enablement), so they
  compare speed, not same-text cost. Thinking tokens per task, planning T = 1 seed 20261210: White Whale 17.2k, vLLM
  10.3k / 9.4k.
- Drafts per step on the app fixture (White Whale accepted / proposed; vLLM accepted of 5):

  | Arm | White Whale | vLLM V1 / V2 |
  |---|---|---|
  | Planning T = 0 | 2.19 / 3.34 | 2.55 / 2.32 |
  | Planning T = 1, seed 1000 | 2.04 / 3.20 | 2.10 / 2.02 |
  | Planning T = 1, seed 20261210 | 1.89 / 3.00 | 2.44 / 2.18 |
  | Planning C3, T = 1 | 1.70 / 2.59, 1.69 / 2.56 | 2.15 / 2.14 |

- Agent turns: 6 tool, 8 user and 15 `repeat` requests per White Whale run (the repeats, 0.072 s median, are not in
  the rows); vLLM 20 / 15 tool and 8 user turns.
- C6 404k: vLLM lands more tokens per step per sequence (4.84 against 4.29); White Whale's step is 35 % shorter (43.3
  against 66.3 ms).

**Six-client prime: first client against last first token.** White Whale's first client gets its first token at 180.0 s,
vLLM's at 37.7 s, but the last first token comes at 180.2 against 186.3 s. This is a scheduling choice, not prefill speed:

- White Whale's default prompt order (round robin, `WW_PROMPT_ORDER=rr`) advances all six prompts in every step, so
  all six first tokens arrive together (180.0 / 180.1 / 180.2 s first / mean / last).
- vLLM serves the prompts roughly one at a time: 37.7 / 112.5 / 186.3 s. The total work and the finish time are about
  equal (White Whale 6 s sooner).
- White Whale's arrival-order mode (`WW_PROMPT_ORDER=arrival:short=32768`, runtime-switchable) was measured on this
  fixture on the 1017 pack: first / mean / last 30.9 / 107.0 / 183.0 s against round robin's 180.0 / 180.7 / 180.9 s,
  identical outputs ([session W](session-w-20261213.md), with `WW_PREFIX_EVICT=burst`); 31.9 / 108.7 / 186.4 s with
  `chain` ([session X](session-x-20261213.md)). Not promoted: the first warm C6 wave after the prime ran 3.9 % (W) and
  1.9 % (X) slower, and the closed-loop agent user-turn median rose 0.6 / 0.7 s (X).
- Prefix-tier eviction has changed since (`chain` in session X, queue pins in session AC), so the trade-off may differ
  now: a re-measurement is listed as an open item in the ledger.
- Six agents starting cold at the same instant is rare in use; one cold prompt while others decode is the common case.

**Against session V (1017 pack, 2026-12-14):**

| Row | White Whale V → now | vLLM V → now |
|---|---|---|
| Cold TTFT 60k / 196k / 505k (s) | 4.75 / 14.95 / 39.47 → 4.57 / 14.71 / 39.59 | 10.11 / 32.86 / 86.13 → 3.88 / 12.89 / 36.06 |
| Six-client 404k prime, last first token (s) | 183.9 → 180.2 | 413.1 → 186.3 |
| C1 / C6 404k decode (tok/s) | 332.4 / 591.2 → 317.4 / 593.2 | 282.3 / 396.4 → 282.1 / 436.8 |
| Planning T = 1, s1000 / s20261210 (tok/s) | 179.5 / 175.3 → 187.6 / 182.7 | 190.1 / 191.8 → 190.5 / 203.8 |

- What changed: the pack (1017 → 1214: weights, and White Whale's released drafter head instead of the code-tuned one,
  `WW_SPEC_K_SOLO` 9 → 6); White Whale's image (`4c1fe9e` → `6e82f9a`); vLLM's stack (the 1214 recipe files, the
  repository's own 1214 state); the CPU socket cap (session V ran at 180 W, user-reported; now 225 W).
- vLLM's prefill is now 2.2–2.6x faster than in session V, at a 64–75 % resident page cache. Its own repository
  measured 38.3–39.0 s at 505k with the page cache dropped before boot at 225 W ([its BENCHMARKS](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/blob/03ce658b2ff77575f25a36c8bc518739d034141c/docs/BENCHMARKS.md)),
  so the change is most likely the CPU cap (the NVMe Engram gather runs on host threads), not the cache. Not isolated
  here.
- White Whale's prefill rows did not move (its Engram gather is a smaller share of its prompt time); C1 404k lost 4.5 %
  (the released head lands 5.49 tokens per step on code against the code head's 6.10), planning gained 4–5 %.

### vLLM and the Engram page cache

Both engines read the two int4 Engram tables (shards 47 and 48, 55.5 GB each) through the page cache. Snapshots
(`fincore`, `/proc/pressure`, `free`; [host-state files](../results/agents/session-cmp-1214-20261215/cmp/)), share of
both shards resident:

| Run | At serving | After the shard read | After the prime | After the cold prompts | At the end | Read time (s) | IO stall, full avg300, after the prime |
|---|---:|---:|---:|---:|---:|---:|---:|
| N1 | 99.4 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 5.0 | 1.81 % |
| V1 | 0.0 % | 1.5 % | 64.9 % | 63.7 % | 73.7 % | 13.3 | 4.74 % |
| N2 | 89.4 % | 100.0 % | 100.0 % | 99.9 % | 100.0 % | 16.3 | 2.37 % |
| V2 | 0.0 % | 3.7 % | 72.8 % | 74.9 % | 78.0 % | 17.2 | 3.37 % |

- **What was done:** after each engine reported serving and before its warm-up request, both shards were read once
  (`cat` to `/dev/null`), the same for all four runs.
- **It did not warm vLLM.** vLLM's boot left the tables out of the cache (0.0 %), and the read pages did not stay
  (1.5 / 3.7 % resident right after the read). With vLLM running, the host had ~136 GiB in use and ~110 GiB available;
  the kernel most likely dropped the read-once pages first. vLLM's own prime brought the tables to 65–73 %, where they
  stayed for its cold single prompts (64–75 %).
- **White Whale** found them 89–99 % resident from the previous run and the read completed them.
- So the vLLM prefill rows ran at a two-thirds to three-quarters resident cache, the White Whale rows at a full one.
  Earlier vLLM measurements on this host put the effect at 225 W small (above), and vLLM won these rows anyway.

### Quality

Once per engine, after the timed phases of N2 and V2, not timed. The vLLM repository's `bench/run_quality.sh` at
`03ce658b`, unchanged, run against each engine's OpenAI endpoint (port 8001, model `DeepSeek V4.1 Flash`, the key from
the client environment, `OUT` pointed into the results); then the harness needles (`tools/needles.py`). Greedy, thinking
off for the probe (as the suite sends it); the needles run with the server's default thinking.

| Check | White Whale (N2) | vLLM (V2) |
|---|---|---|
| GSM8K first 200 (sandboxed probe) | **198 / 200 = 99.0 %** | 197 / 200 = 98.5 % |
| HumanEval 164 (sandboxed) | **161 / 164 = 98.2 %** | 160 / 164 = 97.6 % |
| Short-context sweep | 11 / 11 | 11 / 11 |
| Tool calls | OK | OK |
| Image input | fails (White Whale serves text only; images arrive as a placeholder) | 4 / 4 |
| Recipe needles ~100k / ~249k / ~448k | found / found / found | found / found / found |
| Harness needles 400k (`--seed 4102 --words 127000`) | 5 / 5 | 5 / 5 |
| Harness needles 100k, 400 tokens | 4 / 5 | 4 / 5 |
| Harness needles 100k, 2,000 tokens | 4 / 5 | 4 / 5 |

- The probes differ on two items of 364: GSM8K item 100 and HumanEval/32 (vLLM fails both, White Whale passes); the
  other GSM8K predictions are equal on 199 of 200 items, and both fail HumanEval/132, /140, /145.
- Both engines miss the same 100k needle (depth 0.05) with an empty answer, at both budgets: a 1214 model behaviour on
  this prompt, not an engine one (on 1017 White Whale's empty answer was at depth 0.3).
- Raw: `N2-quality.txt`, `V2-quality.txt`, the per-item `*-quality-probe.jsonl`, `*-qneedles-*.jsonl`.

### Stability

- **White Whale bit-exactness**, N1 = N2 on every hashed fixture: prime 6/6 = `PRIME_REF`; C6 404k 18/18 and C1 3/3
  = `A1_TURN1`; 25k C6 2/2 = `REF25`; single prompts, warm repeats, short decode, essays, 400k needles; planning T = 0
  `402902b977b2` and default set T = 0 `8c53e58559d9` (production's turn steps and own-output reuse on). N2's 100k
  needle equals `NEEDLE_REF`.
- **vLLM:** prime, 100k and 400k needles and the essays' prime identical across V1 / V2; most decode fixtures, two of
  the cold prompts and the T = 0 app sets differ between runs (as in session V).
- **Run-to-run spread** (|run 1 − run 2| ÷ mean): White Whale ≤ 1.2 % on every decode and cold-prefill row except 25.6k
  C6 (3.4 %); among the short times, the tool-turn median 4.7 % and the 60k warm repeat 0.064 against 0.101 s; vLLM ≤ 2.9 % on prefill
  and decode except 25.6k C1 (11.1 %), and 2.8–9.5 % on the planning and default sets.

### Faults, disk, Xid

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after every boot (Part 1 and Part 2) |
| Fatal log lines, hangs, GPU cores, request errors | none |
| White Whale MoE allocation OOM retries | 109 / 121 lines (N1 / N2), all recovered (`exhausted=0`); Part 1 boots 44–52 |
| vLLM preemptions | 0 |
| Client failures | N1: the 100k needle client (a path error in the copied script, fixed before N2; N1 has no 100k needle row); V1 / V2: the prime client's exact-length check (vLLM renders the six prompts 26 tokens shorter each), as in every vLLM run; timing unaffected |
| `/home` free | 1,000 GiB at the start, lowest 980 GiB (V2's LMCache dir, deleted after it) |
| Production | down 18:09 – 01:16 PST (7 h 7 min); restored by the session driver with the rotation tool |

### What was dropped

- Part 1: the nsys capture of the draft boot (time; with flat step times it could not change the verdict); a second
  draft-plan boot (one draft boot between two controls was enough to call it flat).
- Part 2: nothing from session V's sequence. N1 has no 100k needle row (above). Warming vLLM's page cache identically
  did not work as done (above); a read from inside a memory-unconstrained cgroup, or a double read per chunk, would be
  the next try.
- The LiteLLM-route agent-turn arms (`lite`), as in session V.

### Production at the end

| Item | Value |
|---|---|
| Container / image | `white-whale` on `white-whale:latest` (`sha256:6b46d93e7946`, `0f6b1b3`), unchanged; started by `model-cli switch white-whale` (`MODEL_CLI_NO_UPDATE=1`) |
| Health | `/health` 200; chat direct (`/v1/chat/completions`) and through LiteLLM (`DeepSeek V4.1 Flash (Rust TP2)`): 200, `finish: stop` ([production-after-chat.json](../results/agents/session-cmp-1214-20261215/production-after-chat.json)) |
| Flags | the container's `WW_*` / `CUDA_*` environment equals the pre-session record ([before](../results/agents/session-cmp-1214-20261215/cmp/production-before.env), [after](../results/agents/session-cmp-1214-20261215/cmp/production-after.env)) |
| vLLM | container `dsv41-flash-exl3` down; `~/.cache/dsv41-flash-1214-exl3` kept (its own `lmcache/` tier untouched; the per-run tiers deleted) |
| Image built this session | `white-whale:6e82f9a` (`LATEST=0`), not rolled |

## Raw data

[`results/agents/session-cmp-1214-20261215/`](../results/agents/session-cmp-1214-20261215/): `run.log` (the session
driver), Part 1 boots `ST/`, `C1/`, `D1/`, `C2/` (harness output, `runs/` with the held runs, metrics snapshots, server
log, `vram.csv`), `T/` (GPU test), `tables_p1.txt`, `identity_p1.txt`; Part 2 in `cmp/`: per run `<run>.meta`, `.env` /
`.envdiff`, `.ambient`, `.smi.csv`, `.server.log.gz`, client JSONL per fixture, `/metrics` or vLLM Prometheus
snapshots, `host-state-<run>-<phase>.txt`; `runs.jsonl`, `app_runs.jsonl`, the three table files and the quality
outputs.
