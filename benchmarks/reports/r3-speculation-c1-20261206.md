# R3-1: speculation settings at C1 404k, measured 2026-12-06

TODO item 1, round 3, experiment R3-1. Env-only speculation settings aimed at the C1 404k gap:

- native 220 tok/s at 26.6 ms per step, against vLLM 272 tok/s at 18.6 ms;
- native already commits 5.86–5.96 tokens per step against vLLM's 4.95, so the per-step latency is the gap.

The hypothesis: at C1 the step is latency-bound, so extra verification rows should be nearly free. That is the opposite of the 25k regime, where K=5 and K=10 were no better than 7 in November (ledger, round 20d).

**Outcome: nothing promoted. Production is unchanged** on `ds4-flash-rs:tp2-r68c-20261205` with the same env.

- **`DS4_SPEC_K=9` is the only C1 winner.** C1 227.7 tok/s against 220.4 / 220.7 (+3.2 %), above the 220.1–223.9 flag-off band.
  - It commits 6.35 tokens per step (+0.49), but the step is +1.27 ms longer (27.84 ms).
  - It fails two gates: 25k C6 is −3.3 % (508.0 against 525.3 / 525.0), and C1 fills are ×1.08.
  - C6 is −1.2 %. Not promoted.
- **K=11 is flat at C1** (220.3; step +2.0 ms, 6.30 tokens per step) and costs C6 −4.1 % and 25k −5.1 %. Rejected.
- **`DS4_CONFIDENCE_THRESHOLD=0.3` is flat at C1** (219.4, −0.6 %).
  - C6 404k was +3.0 % (352.5 against 341.9 / 342.7, outside the five controls' 338.1–342.7) and 25k −1.3 %.
  - It fails the R3-1 C1 gate, so it is not promoted. The C6 result is one sample; it is recorded as a lead (R3-4).
- **`DS4_ADAPTIVE_DRAFT_BUDGET=1` is inert at C1 by design**: the selector needs a grouped draft batch (`draft_batch_size > 1`), and the C1 proposals are identical to the controls. It costs C6 −3.2 % and 25k −2.2 %, with coding fills ×1.13. Rejected.
- **K9 + CT3 (KC)** gives C1 222.3 (+1.0 %, inside the band), C6 −0.6 % and 25k −3.3 %, with C1 fills ×1.14. Rejected.
- **Exactness holds in every arm.** Prime 6/6, C6 18/18, C1 3/3 and 25k 2/2 waves are identical to the references in all 10 boots. Greedy speculation is exact here, as it must be.

## Setup

- Image: production `ds4-flash-rs:tp2-r68c-20261205` (`sha256:416cc1bb…`). Harness: the main checkout at `0d2430e`; its `override.yml` forwards `DS4_SPEC_K`, and `compose.yml` forwards `DS4_ADAPTIVE_DRAFT_BUDGET`.
- Every boot ran:
  - harness `production.env` (r68c: `DS4_DECODE_ARENA=2 DS4_DECODE_ARENA_MIB=128 DS4_FREE_BATCH=1 DS4_LAZY_CAPACITY=1 DS4_WARMUP_DECODE=1`), plus `DS4_MOE_STATS=0 DS4_STEP_TIMING=1` and the arm's one variable;
  - a fresh prefix tier, GPU core dumps on (`core-compose.yml`), the hang watchdog, and an env check (`<arm>.env`; every arm's flag reached the container).
- Workload per boot (2-sample cap, the F8/F2b `abx` kind):
  - cold six-client 404k coding prime (histories from `vllm-gap-coding-20261205`);
  - C6 404k (`long_decode.py --clients 6 --output 768 --rounds 2`);
  - C1 404k (`--clients 1 --rounds 2`);
  - 25k C6 (`edit_scaling.py --clients 6 --waves 2 --vary 7`).
- Order (controls bracket each arm): A1, K9, A2, K11, CT3, A3, AD, A4; then, because K9 won at C1, KC (`DS4_SPEC_K=9 DS4_CONFIDENCE_THRESHOLD=0.3`) and A5. Two sessions, 04:52–06:16 and 06:17–06:38 PST.
- Definitions:
  - **C1 step** = mean measured-wave decode span ÷ `batch_steps` per wave; **tokens per step** = 768 ÷ steps per wave.
  - **Verification rows per step** (C1) = (proposed learned + proposed lookup + steps) ÷ steps.
  - Speculation statistics come from the per-request `speculative source=… rounds proposed accepted` lines, attributed to the phase in which the request ended. `summarize.py` was extended for this.
  - C6 and 25k step timing (`draft_ms`, `forward_ms`, `finish_ms`, `draft_width` = requested draft tokens per step) are `DS4_STEP_TIMING` window means. `DS4_STEP_TIMING` covers multi-session steps only, in 256-step windows: 1 window in coding, 2 at 25k.

## Results

### Throughput and step

| Arm | Setting | C1 404k tok/s (waves, warm-up first) | C1 step ms | C1 tokens / step | C1 verify rows / step | C6 404k tok/s (waves) | C6 draft / forward / finish ms | 25k C6 tok/s (warm-up) | 25k forward ms |
|---|---|---|---:|---:|---:|---|---|---|---:|
| A1 | control | 220.4 (218.6 / 220.1 / 220.7) | 26.57 | 5.86 | 7.30 | 339.7 (309.3 / 334.6 / 344.9) | 8.28 / 66.50 / 1.79 | 525.3 (565) | 59.95 |
| **K9** | `DS4_SPEC_K=9` | **227.7** (221.0 / 227.5 / 227.9) | **27.84** | **6.35** | 8.29 | 336.6 (309.7 / 324.2 / 348.9) | 9.02 / 70.68 / 1.91 | **508.0** (545) | 61.05 |
| A2 | control | 220.7 (218.6 / 220.5 / 220.9) | 26.53 | 5.86 | 7.30 | 341.9 (309.9 / 335.8 / 347.9) | 8.13 / 66.57 / 1.86 | 525.0 (563) | 59.84 |
| K11 | `DS4_SPEC_K=11` | 220.3 (214.6 / 220.0 / 220.6) | 28.54 | 6.30 | 8.90 | 328.3 (293.4 / 323.2 / 333.3) | 9.61 / 70.29 / 1.84 | 498.7 (544) | 61.38 |
| CT3 | `DS4_CONFIDENCE_THRESHOLD=0.3` | 219.4 (215.4 / 219.1 / 219.7) | 26.89 | 5.91 | 7.62 | **352.5** (307.8 / 349.0 / 356.0) | 8.47 / 73.03 / 1.89 | 518.6 (553) | 63.71 |
| A3 | control | 220.6 (219.1 / 220.3 / 220.8) | 26.54 | 5.86 | 7.30 | 342.7 (313.3 / 336.7 / 348.8) | 8.11 / 65.90 / 1.87 | 526.1 (563) | 59.83 |
| AD | `DS4_ADAPTIVE_DRAFT_BUDGET=1` | 220.5 (218.4 / 220.3 / 220.6) | 26.55 | 5.86 | 7.30 | 331.4 (302.3 / 331.3 / 331.6) | 8.47 / 77.14 / 1.97 | 514.5 (566) | 60.98 |
| A4 | control | 220.2 (218.4 / 220.2 / 220.2) | 26.59 | 5.86 | 7.30 | 341.9 (311.8 / 335.8 / 348.1) | 8.15 / 66.58 / 1.84 | 525.9 (564) | 59.63 |
| KC | K9 + CT3 | 222.3 (217.8 / 222.3 / 222.3) | 28.75 | 6.40 | 9.06 | 337.9 (303.2 / 330.7 / 345.1) | 9.17 / 76.90 / 2.04 | 508.4 (538) | 65.06 |
| A5 | control | 220.2 (218.3 / 219.9 / 220.5) | 26.59 | 5.86 | 7.30 | 338.1 (312.6 / 326.4 / 349.8) | 8.40 / 67.06 / 1.83 | 525.7 (565) | 59.84 |

The five controls are very tight: C1 220.2–220.7, step 26.53–26.59 ms, C6 338.1–342.7, 25k 525.0–526.1.

### Speculation statistics (learned drafter: proposed / accepted per round, rounds, acceptance per proposal)

| Arm | C1 404k | C6 404k (coding) | 25k C6 | Lookup C6 / 25k (accepted per round) | C6 `draft_width` / 25k |
|---|---|---|---|---|---:|
| A (all five) | 6.35 / 4.90 (390), 0.772 | 5.11–5.12 / 4.12–4.13 (~2,650), 0.805–0.807 | 3.38 / 2.38 (~2,050), 0.705 | 7.3–7.6 (26–27 rounds) / 38.9 (277) | 37.2–37.4 / 35.3–35.5 |
| K9 | 7.35 / **5.39** (360), 0.734 | 5.67 / 4.40 (2,527), 0.775 | 3.47 / 2.41 (2,058) | 8.3 (18) / 39.5 (271) | 47.9 / 45.7 |
| K11 | 7.97 / 5.34 (363), 0.670 | 5.84 / 4.30 (2,576), 0.735 | 3.47 / 2.32 (2,085) | 7.7 (18) / 39.1 (276) | 57.7 / 55.0 |
| CT3 | 6.67 / 4.95 (387), 0.741 | 5.77 / 4.41 (2,513), 0.764 | 4.24 / 2.62 (1,916) | 7.0 (27) / 39.1 (276) | 38.2 / 35.9 |
| AD | 6.35 / 4.90 (390), 0.772 (unchanged: inert at one session) | 6.49 / 4.46 (2,489), 0.686 | 2.98 / 2.25 (2,139) | 6.8 (28) / 39.3 (274) | 37.8 / 35.8 |
| KC | 8.13 / 5.45 (357), 0.670 | 6.62 / 4.72 (2,377), 0.713 | 4.45 / 2.65 (1,919) | 7.8 (24) / 39.7 (270) | 48.2 / 45.4 |

C1 used no lookup rounds in any arm (the C1 replies are fresh text). Accepted per C1 step: controls 4.86, K9 5.35, K11 5.30, CT3 4.91, KC 5.40.

### Gates (against the neighbouring controls)

| Arm | C1 vs neighbours | C6 404k | 25k C6 | Fills coding / C1 / 25k | Hashes | Faults | Result |
|---|---|---|---|---|---|---|---|
| K9 | **+3.2 %** (227.7 against 220.4 / 220.7; above the band) | −1.2 % (pass) | **−3.3 % (fail)** | ×1.01 / **×1.08 (fail)** / ×1.00 | identical | none | not promoted |
| K11 | −0.2 % (fail) | −4.1 % (fail) | −5.1 % (fail) | ×1.03 / ×1.19 / ×1.06 | identical | none | rejected |
| CT3 | −0.6 % (fail) | +3.0 % | −1.3 % (pass) | ×1.04 / ×1.01 / ×1.02 | identical | none | not promoted (C6 lead) |
| AD | +0.0 % (inert) | −3.2 % (fail) | −2.2 % (pass) | **×1.13** / ×0.96 / ×0.98 | identical | none | rejected |
| KC | +1.0 % (inside the band) | −0.6 % (pass) | −3.3 % (fail) | ×1.05 / ×1.14 / ×1.04 | identical | none | rejected |

### Reading

- **Extra rows are not nearly free at C1.** K9 adds ~1 verification row and 2 drafter positions per step for +1.27 ms (~0.64 ms per extra drafted position, drafter plus verify).
  - It wins because the drafter's 8th and 9th positions still land 0.49 accepted tokens per step (marginal acceptance ~0.49 per extra proposal), giving +8.4 % tokens per step against +4.8 % step time.
  - K11 pays +2.0 ms, yet lands fewer tokens than K9 (5.34 against 5.39 per round; acceptance per proposal 0.67). Past 9 positions the code drafter (default width 7) adds cost and no tokens.
- **Batched decode pays for wider drafts.**
  - At C6, K9 raises `draft_width` from 37 to 48 tokens per step, `draft_ms` by 0.7–0.9 ms and `forward_ms` by ~4 ms. It gains only +0.28 accepted per round.
  - At 25k the drafter barely gains (2.41 against 2.38 per round), so the cost shows directly (−3.3 %).
  - This is the November result again: the batched regime does not want K above 7.
- **A lower confidence threshold does not help C1.**
  - At one session the 0.4 gate already lets 6.35 of 7 positions through. At 0.3, +0.32 proposals per round add +0.05 accepted.
  - At C6 (effective threshold 0.4 instead of 0.5 through `DS4_CONFIDENCE_BATCH_DELTA`), CT3 raised accepted per round from 4.12 to 4.41 and C6 throughput by 3.0 %, despite a longer measured `forward_ms` (one 256-step window).
  - At 25k it raised accepted per round from 2.38 to 2.62, but the larger proposals cost more than they landed (−1.3 %).
- **The C1 lever is session-count-specific width.** K9 alone is +3.2 % at C1, and all of its losses come from batched steps. A drafter width that depends on the number of decoding sessions (9 when one session decodes, 7 otherwise) would keep C6 and 25k at the controls. That needs a code change: `spec_k` is global today (`src/model.rs`, `learned_width = self.spec_k.min(remaining)`). It is listed as an R3-4 candidate.
  - The C1 fills ×1.08 still need a look there: K9's wider verification touches more experts per step.
  - Even then, +3 % closes only ~1/7 of the C1 gap (220 → ~227 against vLLM 272). The per-step latency stays the gap, and its remaining blocks are the owner-only attention/indexer phase (R3-2) and the peer wait.

## Promotion

None. `deploy/profiles/tp2-prefill.yml`, the model-cli template, `production.env`, `override.yml` and `docs/engine.md` defaults are unchanged. No image was built.

## Checks

- 10 boots (A1, K9, A2, K11, CT3, A3, AD, A4, KC, A5), all `rc=0`, `check.py` PASS (identity + arena v2 counters: 0 survivors, 0 foreign-thread, 0 disabled steps).
- Xid 17 → 17. No core, no fatal line, no `recovery=exhausted`, 1–5 recovered `MoE allocation OOM … retry` lines per boot (controls 2–5). The watchdog never fired.
- Boot 79–90 s, cold prime 208–214 s in every arm.
- VRAM floors are within the control range in every arm (coding 46–772 MiB on GPU 1 and 434–856 on GPU 2 across all boots; C1 ≥ 1,372 / 998 MiB and 25k ≥ 560 / 612 MiB apart from A1's boundary sample; `summary.jsonl`). A1's C1 and 25k floors of 142 / 400 MiB are a single sample at 05:01:55, the C1/25k phase boundary, which both windows include: the 25k wave's start. Without it, A1's C1 floor is 1,412 / 1,020 MiB and its 25k floor 476 / 858 MiB.
- The benchmark prefix tier (25 GiB) was deleted.
- Production `dsv41-flash-rust` was restored by `restore_production` (`model-cli switch dsv41-flash-rust`) after each session. It runs `tp2-r68c-20261205` with the r68c env.

Raw: [results/agents/r3-spec-20261206/](../results/agents/r3-spec-20261206/):

- the drivers `run.sh` and `chain2.sh` (KC + A5);
- `arm.sh`, `session.sh` and `check.py` (now reports the first differing row);
- `summarize.py` (→ `summary.jsonl`, adds per-phase speculation statistics and C1 verification rows) and `brief.py`;
- `runner.log`, the per-arm `.meta`, `.env`, `.metrics-*.json`, `.metrics.jsonl`, `.server.log.gz`, `.vram` and client `.jsonl` files.
