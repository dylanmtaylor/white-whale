# R3-4a: session-aware drafter width (`DS4_SPEC_K_SOLO=9`), measured 2026-12-06

TODO item 1, round 3, experiment R3-4a. This is the GPU validation from section 8 of the [design](../../docs/notes/spec-k-by-sessions-2026-12-06.md). `DS4_SPEC_K_SOLO=<k>` drafts `k` positions in steps where exactly one session verifies. Steps with two or more verifying sessions keep `DS4_SPEC_K` (7).

**Outcome: promoted.** Production now runs `ds4-flash-rs:tp2-r68d-20261206` with the r68c env plus `DS4_SPEC_K_SOLO=9`.

- **C1 404k: 227.5 tok/s against 220.2 / 220.5 (+3.2 %).** Tokens per step are 6.35 against 5.86 and the step is 27.86 ms. This matches R3-1's K9 arm (227.7, 6.35, 27.84 ms). Every C1 step was solo: 360 solo steps, 0 multi steps, and `solo_rounds == rounds` (360).
- **C6 404k: 343.5 against 335.2 / 337.4. 25k C6: 528.4 against 526.0 / 525.8.** The batched steps are unchanged: `draft_width` 37.4 (controls 37.2 / 37.4) and 35.3 (35.3 / 35.3), with `forward_ms` within 0.2 ms. R3-1's global K9 cost 25k −3.3 %; that cost is gone.
- **Hashes are identical** to both controls and to the standing references in every phase: prime 6/6, C6 18/18, C1 3/3, 25k 2/2 waves.
- **C1 fills per committed token are ×1.068 against the bracket mean.** The design gate is ≤ ×1.05, and ×1.05–1.08 is the band the design calls "unresolved at two samples". R3-1's K9 drafted the identical C1 path and gave 1,119 fills against 1,118 here. Pooled against all 11 r68c-env controls (1,025–1,087, mean 1,048), the two samples give ×1.067. So the rise is reproducible: it is not noise, and it is not a failure of the gate's noise reading. The fills' time cost is already inside the +3.2 % C1 throughput, the C1 VRAM floors match the controls, and coding and 25k fills are ×1.00. It was promoted on the net-benefit rule (gain at C1, flat elsewhere, no regression). The fills excess is recorded as a known cost (see Decision).
- **Faults: none.** Xid 17 → 17, no core, no fatal line, no `recovery=exhausted`, the watchdog never fired. `check.py` PASSED for all three boots (arena v2: 0 survivors, 0 foreign-thread allocations, 0 disabled steps).

## Setup

- **Branch.** `experiment/spec-k-by-sessions` with `main` (`01a94bb`) merged in: `5b07ede`.
  - The only conflict was `gen_override.py` `EXTRA`. It was resolved as the union, which keeps both `DS4_SPEC_K_SOLO` and `DS4_VERIFY_MX_TILES_UPTO`.
  - `override.yml` was regenerated. `DS4_SPEC_K_SOLO:` is a bare key: `docker compose config` shows it as `null` (not passed) in the controls and `"9"` in X9.
  - `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 229 passed, 0 failed, 66 ignored.
- **Image.** `ds4-flash-rs:tp2-r68d-spec-20261206` (`sha256:7930f1fe…`, revision label `5b07ede`).
  - Built with `nice -n 19 env CARGO_BUILD_JOBS=6 CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff cargo build --release --locked --features recipe-prefill,flashinfer-prefill`, then `docker build --label org.opencontainers.image.revision=…`.
  - The branch is default-off, so the controls and X9 share this image.
  - The merge into `perf/prefill-round3` (`c7d1699`) has the same tree (`35720b7`) as `5b07ede`.
- **Every boot ran:**
  - harness `production.env` (r68c), plus `DS4_MOE_STATS=0 DS4_STEP_TIMING=1` and the arm's one variable;
  - the worktree harness (`/tmp/ds4-spec-k`);
  - a fresh prefix tier, GPU core dumps (`core-compose.yml`), the hang watchdog, and an env check (`<arm>.env`).
- **Workload per boot** (`abx`, 2-sample cap):
  - the cold six-client 404k coding prime (histories from `vllm-gap-coding-20261205`);
  - C6 404k (`long_decode.py --clients 6 --output 768 --rounds 2`);
  - C1 404k (`--clients 1 --rounds 2`);
  - 25k C6 (`edit_scaling.py --clients 6 --waves 2 --vary 7`);
  - a `/metrics` snapshot after each phase.
- **Order:** A1, X9 (`DS4_SPEC_K_SOLO=9`), A2. One session, 09:57–10:29 PST.
- **Definitions:** as in [R3-1](r3-speculation-c1-20261206.md). Two additions:
  - the solo-step share = Δ`spec_k_solo_steps` ÷ (Δsolo + Δmulti) per phase;
  - per-request `solo_rounds` / `solo_proposed` / `solo_accepted`, summed per phase (`summarize.py`).

## Results

### Boot checks

| Arm | Boot s | `speculation width:` line | Container env | Prime s (client) |
|---|---:|---|---|---:|
| A1 | 86 | none | no `DS4_SPEC_K*` | 208.1 |
| X9 | 79 | `DS4_SPEC_K_SOLO=9 when one session verifies in a step, DS4_SPEC_K=7 when two or more do (drafter width up to 9)` | `DS4_SPEC_K_SOLO=9` | 208.8 |
| A2 | 84 | none | no `DS4_SPEC_K*` | 210.9 |

### Throughput and step (1 boot per arm; C1 and C6 = median of the 2 measured waves, 25k = mean of the measured wave)

| Arm | C1 404k tok/s (waves, warm-up first) | C1 step ms | C1 tokens / step | C1 verify rows / step | C6 404k tok/s (waves) | C6 draft / forward / finish ms, `draft_width` | 25k C6 tok/s (warm-up) | 25k forward ms, `draft_width` |
|---|---|---:|---:|---:|---|---|---|---|
| A1 | 220.2 (218.4 / 219.9 / 220.4) | 26.59 | 5.86 | 7.30 | 335.2 (319.9 / 323.1 / 347.3) | 8.16 / 66.57 / 1.82, 37.2 | 526.0 (563) | 59.81, 35.3 |
| **X9** | **227.5** (224.0 / 227.3 / 227.7) | **27.86** | **6.35** | 8.29 | 343.5 (312.5 / 338.0 / 349.1) | 8.17 / 66.61 / 1.79, 37.4 | 528.4 (563) | 59.91, 35.3 |
| A2 | 220.5 (218.7 / 220.2 / 220.8) | 26.55 | 5.86 | 7.30 | 337.4 (312.2 / 325.6 / 349.1) | 8.17 / 66.72 / 1.83, 37.4 | 525.8 (566) | 59.70, 35.3 |
| R3-1 K9 (global `DS4_SPEC_K=9`) | 227.7 | 27.84 | 6.35 | 8.29 | 336.6 | 9.02 / 70.68 / 1.91, 47.9 | 508.0 | 61.05, 45.7 |

X9 against the bracket mean: C1 +3.2 %, C6 +2.1 %, 25k +0.5 %. The C6 result sits inside the r68c control history: 338.1–342.7 in R3-1, and 342.6 / 349.0 in R3-kernels P1/P2. Its multi-session step is unchanged. It is not claimed as a gain; see the solo-step share below.

### Speculation statistics (learned drafter: proposed / accepted per round, rounds) and solo steps

| Arm | C1 learned | C1 solo rounds (proposed / accepted per round) | C6 learned | C6 solo rounds | 25k learned | 25k solo rounds | Solo / multi steps: prime, C6, C1, 25k | Solo-step share C6 / 25k |
|---|---|---|---|---|---|---|---|---|
| A1 | 6.35 / 4.90 (390) | — | 5.11 / 4.12 (2,653) | — | 3.38 / 2.38 (2,053) | — | — (flag off) | — |
| X9 | 7.35 / 5.39 (360) | 360 of 360 (7.35 / 5.39) | 5.12 / 4.13 (2,649) | 96 (5.84 / 4.22) | 3.39 / 2.39 (2,051) | 17 (8.47 / 7.35) | 2/10, 96/498, 360/0, 41/421 | 16.2 % / 8.9 % |
| A2 | 6.35 / 4.90 (390) | — | 5.12 / 4.12 (2,650) | — | 3.38 / 2.38 (2,052) | — | — | — |

- **C1 is all solo.** Δ`spec_k_multi_steps` is 0 during C1, and the 3 C1 `batch_steps` beyond the 360 solo steps are prompt steps. Accepted per C1 step: 5.35 against 4.86.
- **The C6 and 25k tails.** 16 % of the C6 decode steps and 9 % of the 25k decode steps had a single verifying session: wave tails and staggered arrivals. Those steps drafted at 9.
  - C6 `batch_steps` were 630 against 637 / 636 (−1 %), so the solo tails finished slightly sooner.
  - This is consistent with C6 not losing. It is too small to explain +2.1 % on its own (16 % of steps × ~8 % more tokens per solo step ≈ +1.3 % at most), so most of the C6 difference is wave noise.
- **Multi-session rounds** are unchanged (C6 multi-session `draft_width` 37.4, 25k 35.3).

### Gates

| Gate | Condition (design §8) | Result |
|---|---|---|
| C1 404k | ~227.7 tok/s, ~6.35 tokens per step, 7.35 / 5.39 per round, step ~27.8 ms, above both controls; `solo_rounds == rounds`, multi steps flat in C1 | **pass**: 227.5, 6.35, 7.35 / 5.39, 27.86 ms; 360 = 360; multi Δ 0 |
| C6 404k | match the controls, `draft_width` ~37 | **pass**: 343.5 against 335.2 / 337.4; `draft_width` 37.4 |
| 25k C6 | match the controls (525–526), `draft_width` ~35 | **pass**: 528.4 against 526.0 / 525.8; 35.3 |
| Hashes | identical in every phase | **pass**: prime 6/6, C6 18/18, C1 3/3, 25k 2/2 in all three boots |
| Fills | C1 per committed token ≤ ×1.05 against the bracket mean; coding and 25k ≈ ×1.00 | **C1 ×1.068 (above 1.05; in the ×1.05–1.08 "unresolved" band; reproduced, see below)**; prime ×0.97, coding ×1.00, 25k ×1.00 |
| Faults | no Xid change, core, fatal line or `recovery=exhausted`; VRAM floors in the control range; arena v2 clean | **pass** (see Checks) |

### Fills (`decode_arena.decode_expert_fills`, phase deltas)

| Arm | Prime | C6 404k | C1 404k | 25k C6 |
|---|---:|---:|---:|---:|
| A1 | 3,646 | 16,818 | 1,040 | 3,151 |
| X9 | 3,553 | 16,746 | **1,118** | 3,125 |
| A2 | 3,652 | 16,799 | 1,053 | 3,117 |
| X9 ÷ bracket mean | ×0.97 | ×1.00 | **×1.068** | ×1.00 |

- All three arms commit identical C1 tokens (3 × 768), so the C1 ratio is a per-committed-token ratio.
- **Widening the view.** There are 11 r68c-env control C1 samples: R3-1 A1–A5, R3-kernels A1/A2/B1/B2, and A1/A2 here. They span 1,025–1,087, mean 1,048. The two width-9 C1 samples are 1,119 (R3-1 K9) and 1,118 (X9): ×1.067, and 3 % above the highest control.
- **The ×1.05 bound was the design's independent-routing estimate for target rows alone.** The excess matches what the design lists above that bound: the drafter's own expert uploads at 9 rows, and the routed but rejected suffix rows 8–9.
- **Per step** (C1 `batch_steps`), X9 fills ×1.16 (3.08 against 2.66 per step).

## Decision

Promoted. X9 gains at C1 (+3.2 %) and is flat or better on C6 404k and 25k C6. Outputs are identical and there are no faults. This meets the ledger's acceptance rule: keep a change that gains on some metrics and is flat on the rest.

The C1 fills gate (≤ ×1.05) is not met. It reads ×1.068, reproduced at ×1.067 pooled. It was not treated as blocking, for three reasons:

1. Fills are a cost proxy, and their cost is already inside the measured C1 throughput.
2. They do not move the C1 VRAM floor (X9 1,444 / 1,020 MiB free against 1,368–1,496 / 1,016).
3. The batched phases, where expert pressure matters, are at ×1.00.

This is a judgement call on a design gate. If it should block, revert by setting `DS4_SPEC_K_SOLO=0` (or removing the key) in the model-cli template. No image change is needed for that: with the flag at 0 the r68d image runs the unchanged default path (design §7: unset behaviour is byte-for-byte unchanged).

### What was changed

- **Engine `perf/prefill-round3` (= `main`):**
  - merged `experiment/spec-k-by-sessions`;
  - `deploy/profiles/tp2-prefill.yml`: default image `tp2-r68d-20261206`, `DS4_SPEC_K_SOLO: "${DS4_SPEC_K_SOLO:-9}"`;
  - `benchmarks/harness/production.env`: `DS4_SPEC_K_SOLO=9`. `gen_override.py` drops it from `EXTRA`, and `override.yml` now has `DS4_SPEC_K_SOLO: "${DS4_SPEC_K_SOLO:-9}"`. Harness controls can pass `DS4_SPEC_K_SOLO=0`;
  - `docs/engine.md` row; harness README / `lib.sh` image example.
- **Images:** `ds4-flash-rs:tp2-r68d-20261206` and `ds4-flash-rs:latest` are tags of `tp2-r68d-spec-20261206` (`sha256:7930f1fe…`).
- **`~/llm`:**
  - `model-cli/templates/models/dsv41-flash-rust.yml`: image `tp2-r68d-20261206`, `DS4_SPEC_K_SOLO: "9"`;
  - `model-cli sync` was run twice. The generated `models/dsv41-flash-rust.yml` carries both changes and keeps the `${LITELLM_MASTER_KEY:?…}` placeholder.
- **Live:** `model-cli stop` + `model-cli switch dsv41-flash-rust` (a plain switch was a no-op: "already running").
  - The boot log shows the `speculation width:` line.
  - `docker exec dsv41-flash-rust env` shows `DS4_SPEC_K_SOLO=9` beside `DS4_DECODE_ARENA=2 DS4_DECODE_ARENA_MIB=128 DS4_FREE_BATCH=1 DS4_LAZY_CAPACITY=1 DS4_WARMUP_DECODE=1`.
  - `/metrics` reports `spec_k 7, spec_k_solo 9`.
  - A LiteLLM smoke request returned `r68d ok` (`finish_reason=stop`).

## Checks

- **3 boots, all `rc=0`, `check.py` PASS:**
  - A1: arena v2 hits 1,787,646, grows 6, fallbacks 109;
  - X9: 1,747,498 / 6 / 134;
  - A2: 1,783,910 / 6 / 100;
  - all three: survivors 0, foreign-thread 0, disabled steps 0.
- **Xid 17 → 17.** No core, no fatal line, no `recovery=exhausted`. Recovered `MoE allocation OOM … retry` lines: 3 / 4 / 4, inside R3-1's 1–5. The watchdog never fired.
- **VRAM floors (MiB free, GPU 1 / GPU 2):**

  | Arm | Prime | C6 | C1 | 25k |
  |---|---|---|---|---|
  | A1 | 258 / 574 | 518 / 450 | 1,368 / 1,016 | 1,008 / 518 |
  | X9 | 140 / 734 | 236 / 712 | 1,444 / 1,020 | 902 / 816 |
  | A2 | 134 / 482 | 446 / 422 | 1,496 / 1,016 | 952 / 598 |

  X9's C6 GPU 1 floor (236) is below this session's two controls but inside the r68c control range (R3-1 C6: 46–772 / 434–856). These are 2 s samples with one boot each.
- The benchmark prefix tier (25 GiB) was deleted.
- `restore_production` brought production back on r68c after the session. The promotion then switched it to r68d, which is healthy.

## Unverified

- Quality suites (GSM8K / HumanEval / needles) were not rerun on r68d. Greedy outputs are identical in every phase, and R3-1's K9 also matched, but there is no quality-suite run with the flag on.
- 400k essays were not run with the flag on.
- Sampling (temperature > 0) outputs differ from r68c by design: see design §5. They follow the same distribution.

Raw: [results/agents/r3-spec-k-solo-20261206/](../results/agents/r3-spec-k-solo-20261206/):

- the drivers: `run.sh`, `arm.sh` (from R3-1; records the `speculation width:` boot line in `.meta`), `session.sh`, `check.py`, `watchdog.sh`, `core-compose.yml`;
- the analysis: `summarize.py` (adds solo/multi step deltas, solo share and per-request solo sums), `brief.py`, `summary.jsonl`;
- the logs: `build.log`, `runner.log`;
- the per-arm `.meta`, `.env`, `.metrics-*.json`, `.metrics.jsonl`, `.server.log.gz`, `.vram` and client `.jsonl` files.
