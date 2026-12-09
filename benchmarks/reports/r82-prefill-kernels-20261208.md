# r82: prompt indexer v2 and owner rebalance promoted; chunk 16384 and arrival v3 rejected (2026-12-08, 13:58–20:45 PST)

Candidate `candidate/r82` at 19c0529 = `main` 98de9d0 (r81) + `experiment/prompt-indexer-kernels` +
`experiment/prompt-owner-rebalance` (both reviewed, default off). Image `ds4-flash-rs:tp2-r82-cand-20261208` (revision
19c0529, `/tmp/ds4-r82-target`), retagged `tp2-r82-20261208` = `latest` for production (no code change after the bracket;
the promotion is env only). GPUs 1 and 2 only, one GPU job at a time, production stopped during the GPU work. 24 boots
(13 bracket + 6 probe + 5 nsys). Xid 519 → 519, no core, no hang, no fatal line, no `FAULT-*` file.

**Verdicts**

| Item | Result | Verdict |
|---|---|---|
| Prompt indexer v2, `DS4_PROMPT_INDEX_V2=2` (mode 9) | identity bit-exact; prime 187.5 s vs controls 205.6 / 205.0 / 204.7 (−17.2 to −18.1 s); indexer 147 / 157 → 48 / 55 ms per chunk per GPU; 505k −4 s | qualified |
| Same, `=1` (mode 8, follow-up) | identity bit-exact; prime 185.9 s; attention host ms per chunk at or below mode 9 in every position bucket | **Promoted (mode 8)** |
| `DS4_PROMPT_PEER_WORK=1` | identity ok; prime 203.7 s (−1.0 to −2.0); nsys: −10 ms wall, −8.6 ms neither-GPU-busy per chunk | **Promoted** |
| `DS4_PREFIX_STORE_ASYNC=1` | identity ok (RAM tier byte-equal); prime 203.4 s (−1.3 to −2.2); store gaps 2.74 → 1.03 s; the first C6 wave after the prime +6 % | **Promoted** |
| `DS4_ENGRAM_RETURN_SLICED=1` | identity ok; prime 203.5 s (−1.2 to −2.1); nsys: −9 ms copy-only, −8 ms neither per chunk | **Promoted** |
| All four (X6, mode 8) | prime **182.6 s** (−22.1 to −23.0, −11 %), essays 189.3 s, single prompts 4.56–4.66 / 14.89–15.14 / 39.51–41.61 s, every hash = reference, decode flat, probes in rr's range | live: `tp2-r82-20261208` |
| `DS4_PREFILL_CHUNK=16384` | prime 208.6 s (+3.0 to +3.9), C6 / C1 / 100k needle outputs change, two kernel-scratch OOMs (HTTP 500) in the 25k phase | **Rejected** |
| Arrival v3a `arrival:short=32768`, pins off | prime +1.2 %, mean TTFT −41 %, starvation and the agents tail fixed; but the first C6 wave after the prime −5 % (3 disk restores vs rr's 1) and the essays' last client +9 s | **Not promoted** (decode-phase gate) |
| Arrival v3b, pins on | as v3a, C6 wave 1 −16 % (6 disk restores) | **Not promoted** |

## 1. Candidate checks (CPU, step 1)

- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (`CUDA_VISIBLE_DEVICES=`): **419 + 10
  passed**, 0 failed (102 + 1 ignored).
- `tests/run_moe_pressure.sh <libds4.a>`: exit 0, incl. the new `prefix store` and `engram return slices` cases (stream
  tracking on and off).
- `python3 -m unittest discover -s tests`: 99 OK. `gen_override.py` reproduced `override.yml` byte for byte (161
  production, 121 experimental). No merge fallout.

## 2. Identity (GPUs, step 2; production stopped)

`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2` (`raw/identity.txt`):

- `cuda_prompt_index_v2_matches` (`DS4_TEST_DEVICES=0,1 DS4_BATCH_TOPK=1`), `DS4_PREFILL_SAMPLED_TOPK=0` and `=1`: both
  pass, each **156,270,592 picks and 270,385,828 scores identical to mode 3** for modes 8 and 9, incl. the two plateau
  cases (the rescan path) and the peer tiles. Mode 8's column assumption holds bit for bit for E4M3 m16n8k32 on these
  GPUs.
- `cuda_peer_index_matches_local_tiles_and_handles_changed_history` with `DS4_PROMPT_INDEX_V2=2` and `=1` (pack
  `/mnt/models/dsv41-flash-exl3`): both pass; the boot line shows the v2 mode active (whether the test's 384-row tiles
  route through v2 is not shown by the test).
- `cuda_prompt_rebalance_matches` (production env, `DS4_PREFIX_DIR` unset): arms C / X1 / X2 / X3 / all / C identical
  (greedy tokens, KV + DSpark snapshots at the 4 checkpoints, RAM tier keys / LRU order / bytes, 8 entries); each on arm
  took its path (`prompt_hc_side_tails` 380, async stores 4 landed / 0 failed / 0 fallback, `engram_return_sliced` 6),
  off arms count nothing. First run failed only because production.env's `DS4_COLD_PLAN=/plans/cold-local.json` is a
  container path; rerun with the repo path passed.
- Xid 519 before and after.

## 3. Production equivalence (CC, step 4)

Candidate image, flags unset, `DS4_STEP_TIMING=1` only (as the r81 A arms), kind `full` + essays, then the probe boot
(`CCM`): prime **205.1 s** (r81 204.8–205.7), TTFT 204.1 / 203.0 / 204.3, C1 18.69 ms (r81 18.66–18.68), C6 forward
39.81 (r81 39.79–39.86), 25k 743.6 (r81 742.8–746.1), single prompts 4.81 / 16.09 / 47.64; 5.02 / 16.68 / 47.41 s,
essays 205.5 s, starvation probe 2.50 / 3.21 s, agents probe max short turn 9.3 / 10.2 s; prime 6/6, C6 18/18, C1 3/3,
25k 2/2, 100k needle = r68c. **Reproduces r81**, so `candidate/r82` was merged into `perf/prefill-round3`.

## 4. Cold bracket (step 5)

All bracket arms: candidate image, production.env + `DS4_STEP_TIMING=1 DS4_PREFILL_TIMING=1` (host clock only; r80
measured no wall effect) + `DS4_PROMPT_ORDER=rr` unless the arm sets an order, fresh boot, empty prefix tier, cores and
the hang watchdog on, kind `full` = prime + C6 404k × 2 + C1 404k × 2 + 25k C6 × 2 + 100k needle (seed 3901) + single
cold prompts (60k / 196k / 505k, two seeds) [+ essays]. Order: CC, C1, X1, X2, X3, X4, C2, X1b, X5, V3a, V3b, X6, C3
(probe boots after CC, C2, V3a, V3b, X6, C3). Prime = `six_streams.py` seconds (the meta `prime_wall_s` adds ~6 s of
client start-up).

| Arm | Flags | prime s | TTFT mean / min / max | needle | 60k / 196k / 505k s (a; b) | C1 ms | C6 fwd ms, waves 0/1/2 tok/s | 25k | essays last / first |
|---|---|---:|---|---|---|---:|---|---:|---|
| CC | none (no PREFILL_TIMING, no order) | 205.1 | 204.1 / 203.0 / 204.3 | r68c 2/2 | 4.81 / 16.09 / 47.64; 5.02 / 16.68 / 47.41 | 18.69 | 39.81, 466 / 507 / 539 | 744 | 205.5 / 204.2 |
| C1 | none | 205.6 | 204.6 / 203.6 / 204.8 | r68c 2/2 | 4.82 / 15.72 / 45.33; 4.79 / 16.19 / 48.09 | 18.68 | 39.85, 471 / 511 / 549 | 742 | - |
| X1 | INDEX_V2=2 | **187.5** | 186.5 / 185.5 / 186.7 | r68c 2/2 | 4.69 / 15.29 / 41.04; 4.71 / 16.04 / 43.02 | 18.67 | 39.75, 466 / 512 / 540 | 746 | - |
| X2 | PEER_WORK | 203.7 | 202.7 / 201.6 / 202.9 | r68c 2/2 | 4.71 / 15.68 / 47.99; 5.07 / 16.84 / 47.46 | 18.68 | 39.75, 470 / 516 / 539 | 748 | - |
| X3 | STORE_ASYNC | 203.4 | 202.4 / 201.7 / 202.5 | r68c 2/2 | 4.84 / 15.64 / 47.78; 4.98 / 15.93 / 47.91 | 18.70 | 39.86, 498 / 542 / 541 | 746 | - |
| X4 | ENGRAM_SLICED | 203.5 | 202.5 / 201.5 / 202.7 | r68c 2/2 | 4.81 / 16.19 / 45.96; 4.89 / 16.64 / 47.48 | 18.69 | 39.62, 473 / 511 / 537 | 747 | - |
| C2 | none | 205.0 | 204.0 / 202.9 / 204.2 | r68c 2/2 | 4.86 / 15.90 / 46.27; 4.87 / 16.83 / 46.10 | 18.65 | 39.79, 469 / 508 / 537 | 745 | 212.2 / 210.9 |
| X1b | INDEX_V2=1 | **185.9** | 184.9 / 184.0 / 185.1 | r68c 2/2 | 5.12 / 15.17 / 40.86; 4.74 / 15.17 / 42.52 | 18.71 | 39.80, 470 / 539 / 540 | 743 | - |
| X5 | chunk 16384 | 208.6 | 207.6 / 206.6 / 207.8 | **changed** | 6.30 / 15.67 / 45.56; 5.20 / 16.13 / 45.36 | 18.75 | 38.01, 446 / 491 / 521 | **failed** | - |
| V3a | arrival:short=32768, pins 0 | 207.5 | **120.6 / 34.4** / 207.2 | r68c 2/2 | 4.90 / 16.15 / 48.58; 5.09 / 16.81 / 48.42 | 18.62 | 39.94, 25 / **484** / 532 | 739 | 221.4 / 37.0 |
| V3b | arrival:short=32768, pins on | 208.8 | 121.7 / 34.5 / 208.5 | r68c 2/2 | 4.91 / 15.76 / 46.31; 5.14 / 16.78 / 48.53 | 18.67 | 37.52, 25 / **426** / 533 | 741 | 209.6 / 35.4 |
| X6 | X1b + X2 + X3 + X4 | **182.6** | 181.6 / 180.9 / 181.8 | r68c 2/2 | 4.66 / 15.14 / 39.51; 4.56 / 14.89 / 41.61 | 18.68 | 40.08, 492 / 511 / 544 | 752 | **189.3 / 188.5** |
| C3 | none | 204.7 | 203.7 / 202.7 / 203.9 | r68c 2/2 | 5.24 / 15.73 / 47.70; 5.11 / 16.81 / 47.61 | 18.67 | 39.79, 467 / 511 / 539 | 746 | 212.7 / 211.4 |

Prime, C6 (18/18), C1 (3/3) and 25k (2/2) hashes are identical to the references in every arm except X5 (§6). Essay
outputs identical across arms. Controls: prime 205.6 / 205.0 / 204.7 s (spread 0.9 s; CC 205.1). Noise band for C6
aggregate tok/s ±8 % (two waves per arm); the stable decode measures (C1 step, C6 forward) are flat everywhere:
C1 18.62–18.71 ms, C6 forward 39.62–39.94 ms for the prompt flags (X6 40.08, +0.6 %, one sample, aggregate waves
inside the controls; X5 and V3b differ because their wave content differs).

## 5. Per-flag verdicts and mechanism evidence

Mechanism sources: per-chunk host split by position (`prime_buckets.py`, DS4_PREFILL_TIMING lines of the prime) and
nsys light captures (`primens`, 8 s windows at +100 s for C / X2 / X3 / X4 and +91 s for X1, positions 197–233k;
`nsys_prefill.py` from the r82 worktree, which counts `select_tile`, `materialize_rescue_ranks`, `index_ids`,
`prepare_index_fp8` and the v2 kernels as indexer, **rerun on the control capture too**; captures in `/tmp/r82/nsys`, not
committed; summary `raw/nsys-summary.txt`).

### 5.1 Prompt indexer v2 (X1 mode 9, X1b mode 8)

- Prime 187.5 / 185.9 s against 205.6 / 205.0 / 204.7: **−17.2 to −19.7 s** (gate −5 s, expected −8 to −14).
- Per-chunk `attention` host ms (holds the index layers' select) by position, C1 → X1 → X1b: 0–64k 131 → 120 → 119,
  128–192k 203 → 133 → 131, 192–256k 244 → 144 → 140, 320–384k 351 → 182 → 175 (design expectation −10 / −50…−80 /
  −90…−150; measured larger). MoE ms unchanged.
- nsys, full chunks at 197–233k: indexer family **147.4 / 157.4 → 47.8 / 54.9 ms per chunk** (owner / peer; gate
  ≤ 100). `score_fp8_rows` 145 / 148 µs per launch, ~278 tiles per chunk per GPU (control: 1,158 `score_mma_keys`
  launches of 82 / 85 µs); `ib_rcollect` 18.7 µs, `ib_hist` 6.0 µs, `ib_rfinish` **6.7 / 8.1 µs mean, 14.9 µs max**: the
  boundary-list rescan was not hit at prime shapes. The peer's `stage_index_inputs` 6.6 vs 8.8 ms per chunk. Chunk wall
  1025.6 → 921.6 ms, both-busy 490 → 394 ms (the indexer blocks ran with both GPUs busy, so the wall gain ≈ the GPU gain).
- Single prompt: 505k 41.0 / 43.0 (mode 9) and 40.9 / 42.5 s (mode 8) against 45.3–48.1 (−4 to −5 s, expected −3 to
  −4); 196k 15.2–16.0 against 15.7–16.8; 60k flat.
- Hashes: prime 6/6, C6, C1, 25k, 100k needle = references in both modes. Decode flat. Free VRAM minimum during the
  prime is dominated by the elastic expert cache (flag arms 430–870 MiB, controls 516–894; no scratch recovery failure).
- Mode 8 vs 9: −1.6 s prime and lower attention ms in every bucket (one sample each); both bit-exact. **Promoted with
  mode 8** (`DS4_PROMPT_INDEX_V2=1`); `=2` stays as the fallback if a future GPU breaks the column assumption (rerun
  `cuda_prompt_index_v2_matches`).

### 5.2 `DS4_PROMPT_PEER_WORK=1` (X2)

Prime 203.7 s (−2.0 / −1.3 / −1.0 against C1 / C2 / C3; expected −1.2 to −2). `prompt_hc_side_tails` 10,026 per prime
(≥ 37 × 204 = 7,548). nsys per chunk: wall 1025.6 → 1015.6 ms, neither GPU busy 161.4 → 152.8, moe phase wall 723.5 →
713.5, owner `residual_hc` kernel time 68.1 → 75.3 ms (the side tails run beside the router / q-path and slow a little,
but leave the critical path). Host moe ms per chunk −5 to −19 ms in every bucket. Hashes identical, decode flat.
Promoted.

### 5.3 `DS4_PREFIX_STORE_ASYNC=1` (X3)

Prime 203.4 s (−2.2 / −1.6 / −1.3; expected −2.0 to −2.4). 42 async stores per prime (12.9 GB), all landed,
`failed` 0, `sync_fallback` 0, `land_waits` 52 (prime) / 96 (boot). Inter-chunk gaps ≥ 5 ms (without the pre-prime gap):
43 gaps / 2.74 s → 15 gaps / 1.03 s; the chunk after a store point is not slower (811 vs 841 ms mean total), so the
store's D2H pieces do not push the router read-backs out. In-chunk nsys flat (wall −3 ms; the windows hold no store
point). Side effect: the first C6 wave after the prime 498 / 542 tok/s vs 467–471 / 507–511 (stores of the coding
warm-up no longer stall the engine thread). Pinned host memory of the two store slots was not sampled (design bound
2 × ~1.1 GB at 404k; host had ~170 GB available). Hashes identical. Promoted.

### 5.4 `DS4_ENGRAM_RETURN_SLICED=1` (X4)

Prime 203.5 s (−2.1 / −1.5 / −1.2; expected −0.8 to −1.2). 410 sliced returns (1,640 slices) per prime. nsys per
chunk: wall −8.4 ms, copy-only 136.0 → 127.0 ms, neither busy 161.4 → 153.3 ms (the return copy overlaps the
interleave + apply of earlier slices). Hashes identical. Promoted.

### 5.5 Combined (X6)

Prime 182.6 s: −22.4 s against the control mean 205.1 (the single-flag gains add up: −19.2 + 3 × ~−1.6). Every
chunk-position bucket is faster (192–256k 1031 → 908 ms, 320–384k 1147 → 955 ms per chunk); store gaps as X3. Essays
189.3 s (last) vs 205.5–212.7, single prompts 4.56–4.66 / 14.89–15.14 / 39.51–41.61 s, C1 18.68 ms, C6 waves 492 /
511 / 544, 25k 751.5, probes inside rr's range (starvation 3.16 / 3.12 s vs 2.42–3.31; agents max 8.2 / 9.6 s vs
8.5–10.2; cold 401k in the agents probe 56.4 / 55.8 s vs 57.6–60.8). All hashes = references.

## 6. `DS4_PREFILL_CHUNK=16384` (X5): rejected

Compose `--chunk-size 16384` took effect (251 chunks of 16,384 rows). Prime 208.6 s (+3.0 to +3.9 s, not the
extrapolated −2.5: per-chunk attention / moe phases grow superlinearly, e.g. 256–320k attention 790 ms per 16k chunk vs
303 per 12k). Prime hashes matched, but **C6 (0/18), C1 (0/3) and the 100k needle (0/2) outputs changed** (an output
class change: the checkpoint layout and chunk arithmetic differ), and the 25k phase failed: two prompts got HTTP 500
`allocating kernel-scratch on device 0 (778,882,560 bytes): out of memory` after `scratch recovery failed:
kernel-scratch device=0 needed 743 MiB, evicted 0 slots` (VRAM is budgeted for 12,288-row chunks). **No Xid**, no core,
no hang: the round-12 Xid 31 at this size does not reappear after the LSE fix; the failure is an allocation budget,
not a fault. Not worth a VRAM re-budget: it is slower and changes outputs.

## 7. Arrival v3 (V3a pins off, V3b pins on): not promoted

| | rr (CC / C2 / C3, C1) | V3a (short=32768, pins 0) | V3b (short=32768, pins on) | gate |
|---|---|---|---|---|
| prime s | 205.1 / 205.0 / 204.7, 205.6 | 207.5 (+1.2 %) | 208.8 (+1.8 %) | ≤ +2 % ✓ ✓ |
| mean TTFT s | 204.1 / 204.0 / 203.7 | **120.6 (−41 %)**, first 34.4 | 121.7 (−40 %) | −35 % ✓ ✓ |
| starvation probe short / long s (720001; 720011) | 2.50 / 18.75, 3.21 / 19.53; 2.45 / 18.77, 2.42 / 19.67; 3.31 / 19.18, 2.46 / 20.61 | **0.69 / 16.66, 0.83 / 17.73** | 0.72 / 16.40, 1.33 / 16.19 | ≤ 1.3 × rr ✓ ✓ |
| agents probe seed 730011: during n, p50 / max short TTFT, cold 401k | 8, 8.55 / 10.22, 58.7; 9, 8.29 / 9.91, 57.6; 7, 8.35 / 9.90, 59.4 | 10, **2.49 / 9.93**, 48.7 | 11, 2.84 / 7.49, 47.9 | max ≤ 1.3 × rr ✓ ✓ (r81 v2: 29–37 s) |
| agents probe seed 730001 | p50 6.0 / 6.3 / 6.2, max 9.3 / 9.3 / 8.5, cold 60.5 / 60.8 / 60.3 | 2.61 / 9.81, 46.2 | 2.79 / 10.01, 46.3 | |
| **first C6 wave after the prime** tok/s, restores RAM / disk | 507.3 / 507.5 / 511.4, 511.2; 11 / 1 | **483.8 (−5 %); 9 / 3** | **425.6 (−16 %); 6 / 6** (pins 57, consumed 0, capped 14) | within rr's noise ✗ ✗ |
| decode hashes | references | identical | identical | ✓ ✓ |
| essays first / last client s, waves tok/s | 204.2 / 205.5, 210.9 / 212.2, 211.4 / 212.7; 295–308 | **37.0** / 221.4; 271 / 287 | 35.4 / 209.6; 284 / 292 | first better ✓ ✓ |

`short=32768` fixes r81's tail (a restored agent turn with 18.8k tokens left now counts as short: worst short turn
9.9 s against rr's 9.9–10.2 and r81's 29–37 s) and keeps the starvation fix. What remains is the decode phase after a
cold arrival burst: the six prompts finish staggered, the coding warm-up wave then writes its checkpoints into a RAM
tier that holds the staggered sessions' state, and the identical re-sends of wave 1 restore 3 (pins off) or 6 (pins
on) of 12 from disk; wave 1's first tokens take 1.8–2.4 s (pins off) / 2.8–3.5 s (pins on) instead of 1.24 s. rr's
wave 1 is tight across four boots (507–511 tok/s), so V3a's 484 is outside it, and the essays' last client is 9 s
later than rr's worst. By the gates set for v3, neither arm is promoted; `arrival:short=32768` with
`DS4_PREFIX_PENDING_PIN=0` is the best opt-in setting for TTFT-sensitive interactive use (record in engine.md). Not
measured: v3a on top of the r82 env (`DS4_PREFIX_STORE_ASYNC=1` lifted rr's own first C6 wave by 6 % in X3) or with a
larger `DS4_PREFIX_RAM_MIB`.

## 8. Promotion and production (step 6)

- Engine (`candidate/r82` 645dacf, merged into `perf/prefill-round3`): `production.env` + the four flags (and removed
  from `gen_override.py` EXTRA; `override.yml` regenerated: 165 production, 117 experimental),
  `deploy/profiles/tp2-prefill.yml` defaults `DS4_PROMPT_INDEX_V2=1`, `DS4_PROMPT_PEER_WORK=1`,
  `DS4_PREFIX_STORE_ASYNC=1`, `DS4_ENGRAM_RETURN_SLICED=1` with the r82 note, `docs/engine.md` rows (incl. the
  chunk-size and v3 results). Python tests 99 OK after the change.
- Docker: `ds4-flash-rs:tp2-r82-20261208` = `latest` = the candidate image (sha256:715d3ba3…, revision 19c0529).
- `~/llm`: model-cli template image `tp2-r82-20261208` + the four env lines; `go run . sync` twice; `model-cli stop`,
  `model-cli switch dsv41-flash-rust`: healthy; boot line `prompt index v2: score mode 8, 48 MiB per tile`. Container env
  = production.env + the template-only `DS4_IDLE_TOOL_PREFILL_MAX_TOKENS` (as before). Smoke: direct `17*23` → `391`,
  LiteLLM `/v1/messages` → `Paris`; live 100k needle (seed 3901) = r68c (`e3b0c4…/061524…`, `4a6fdf…/c7a81e…`). Xid 519.

## 9. Harness (raw dir `benchmarks/results/agents/r82-20261208/`)

- Copied from r81: `arm.sh` (paths → r82, cores → `/tmp/r82/cores`), `session.sh` (new `SOFT=1` token: a check failure
  is logged without stopping the session; used for X5), `check.py`, `nsys-light.yml` (from r80, captures →
  `/tmp/r82/nsys`), probes, summarizers. New: `prime_buckets.py` (per-position host split of the prime chunks),
  `prime_vram.py`, `r82_tbl.py`, `nsys_sum.py`, `run_a.sh` / `run_b1.sh` / `run_b2.sh` / `run_n.sh`, `identity.txt`,
  `tables.txt`, `nsys-summary.txt`, `PROD-nhash.jsonl` (live needle).
- Trap: production.env sets `CUDA_VISIBLE_DEVICES=0,1`; a GPU test that sources it must re-mask `1,2` afterwards (the
  identity script does). Editing the worktree's `production.env` while a session is queued changes the next boots'
  env (the promotion edit was reverted within minutes, before the next boot; C3's env verified clean).

## 10. Prefill list status

Closed. Landed: prompt indexer v2 (mode 8), owner-only HC work on the side stream, async prefix stores, sliced Engram
return: the cold six-client prime is 182.6 s (r81: 204–205 s), now level with vLLM's steady prompt rate (~13.3k tok/s)
and far ahead of vLLM's cold prime (238–452 s). Rejected with records: copy hiding (r80; the x push collides with the
cold-expert ring), two prompt lanes (r80; no overlap without a host thread per lane), chunk 16384 (r82; slower, output
class change, scratch OOM), arrival v1 / v2 / v3 (r80–r82; the mean-TTFT gain is real but each version costs the decode
wave after a cold burst). Open only as optional follow-ups, none needed before the final vLLM comparison: arrival v3a
re-measured on the r82 env, the Engram early issue (§4.4 of the rebalance note, ~−1 s), EP expert balance (~1–2 s).
