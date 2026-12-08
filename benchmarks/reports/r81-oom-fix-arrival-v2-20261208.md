# r81: prefill scratch evict-and-retry (promoted) and prompt order v2 (not promoted) (2026-12-08, 10:30–13:55 PST)

Candidate `candidate/r81` at d62b439 = `main` 79580a7 (r80) + `fix/prefill-scratch-evict-retry` + `experiment/prompt-order-v2`
(both reviewed). Image `ds4-flash-rs:tp2-r81-cand-20261208` (revision d62b439; `/tmp/ds4-r81-target`). GPUs 1 and 2
only, one GPU job at a time, production stopped during the GPU work. 20 boots. Xid 519 → 519, no core, no fatal line,
no hang, no `recovery=exhausted`, no fault file in any boot.

**Verdicts**

| Item | Result | Verdict |
|---|---|---|
| (A) dense prefill scratch evict-and-retry + request error logging (default on) | r80's HTTP 500 did **not reproduce** in 7 production-side boots (52 cold 100k needle prompts, incl. headroom 256 / 0, r80's flags, the r80 image itself and an external VRAM hog leaving 202 MiB). Candidate: every needle 200, all hashes identical to production's, `scratch_recovery_failures` 0, request error lines and counters correct for a 400 and a 401. Cold bracket C / X / C flat on every gate. No `scratch recovery: dense-scratch` line (the path was never needed) | **Promoted**: `ds4-flash-rs:tp2-r81-20261208` = `latest` is production, env unchanged. The dense-scratch retry itself is verified only by the CPU mock |
| (B) `DS4_PROMPT_ORDER=arrival:short=16384` (+ pending pins) | prime +0.7 %, mean first token −41 %, starvation probe fixed (short TTFT 0.66–1.37 s vs rr 2.43–3.24), agents probe median short TTFT −55 to −65 % and cold 404k TTFT −22 %; but the first C6 wave after a cold arrival burst −19 % (6 of 12 restores from disk vs 1, pins make it worse than no pins: −9 %), and an agent turn whose remaining tokens after its restore exceed 16,384 waits behind the cold prompt (max 29.2 / 36.8 s vs rr ≤ 10.1 s) | **Not promoted** (decode-phase and tail regressions fail the net-benefit rule); stays default-off |

## 1. Candidate checks (CPU)

- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (`CUDA_VISIBLE_DEVICES=`): **405 + 10
  passed**, 0 failed (100 + 1 ignored).
- `tests/run_moe_pressure.sh <libds4.a>`: exit 0 (incl. the new `dense-scratch-recovery` case).
- `python3 -m unittest discover -s tests`: 99 OK.
- Image built from the up-to-date target (`cargo build` no-op at d62b439).

## 2. (A) Reproduction attempts (step 1)

Driver `r81-20261208/arm.sh` kind `oom` = r79's `abxn` flow (fresh boot, six-stream 404k prime, C6 404k × 2, C1 × 2,
25k × 2, then the 100k needle pair seed 3901, depths 0.3 / 0.95, 400 tokens) plus three more cold needle pairs (seeds
3902–3904) and one 400 + one 401 request. The r81 `needle_hash.py` records an HTTP error and continues, and samples the
free VRAM of GPUs 1 / 2 right before every request. Kind `hog`: warm-up, then per seed a needle at depth 0.3, then
`hog.cu` (host process on GPUs 1 and 2 by UUID) allocates all but 200 MiB, then the depth-0.95 needle under the hog.

| Arm | Image | Settings beyond production.env | Needle prompts answered | Min free VRAM before a prompt (MiB) | HTTP 500 |
|---|---|---|---:|---:|---:|
| AC1 | r79 (production) | `DS4_STEP_TIMING=1` | 8 / 8 | 1066 | 0 |
| AC2 | r79 | same | 8 / 8 | 1034 | 0 |
| AHC | r79 | `DS4_MOE_HEADROOM_MIB=256` | 8 / 8 | 322 | 0 |
| AP1 | r79 | `DS4_PREFILL_TIMING=1` (every r80 arm that failed had it) | 8 / 8 | 1034 | 0 |
| AP0 | r79 | `DS4_PREFILL_TIMING=1 DS4_MOE_HEADROOM_MIB=0` | 8 / 8 | 352 | 0 |
| AR80 | r80 candidate (where it failed 2 of 8) | `DS4_PREFILL_TIMING=1` | 8 / 8 | 998 | 0 |
| AGC | r79 | kind `hog`, 202 MiB free on both GPUs at the second prompt | 4 / 4 | 202 | 0 |

**Not reproduced.** At headroom 0 / 256 the decode phases leave 270–350 MiB at the first needle (r80's failure: 204 MiB),
but the reserve before each dense regrow evicts enough expert slots; the hog arm shows that production also absorbs an
external allocation (the reserve measures physical free memory). r80's two failures (X2b, C2a) remain the only
observations; the trigger is rarer than r80's 2 of 8 suggested, or depended on that session's state. The prime under
reduced headroom is slower (AHC 230.2 s, AP0 264.4 s: more slot evictions), irrelevant for production.

## 3. (A) Candidate on the same flows (step 2)

| Arm | Flow | Needles answered | Hashes vs production (same seed, depth) | `scratch_recoveries` / failures | dense-scratch lines | request errors |
|---|---|---:|---|---|---:|---|
| AX1 | `oom`, production env | 8 / 8 | 8 / 8 identical (seed 3901 = r68c) | 23 / 0 (kernel-scratch 5, peer-staging 6, pooled-scratch 11, tp-staging 1) | 0 | total 2 = bad_request 1 + unauthorized 1, out_of_memory 0 |
| AHX | `oom`, headroom 256 | 8 / 8 | 8 / 8 identical | 194 / 0 | 0 | total 2 (the two probes) |
| AGX | `hog` | 4 / 4 | 4 / 4 identical | 6 / 0 | 0 | 0 |

- The recoveries counted are the pre-existing retry paths (MoE allocation, TP / peer staging, pooled scratch) that now
  log `scratch recovery: <family> … evicted N slots` and feed the counters; all of them were already retried silently
  on r79 (`MoE allocation OOM … recovery=retry` lines). No `scratch recovery failed`, no `request error` line with phase
  prefill / decode / admit / resume in any candidate boot (also BC1 / BX1 / BC2 / BXP / BXNP: failures 0,
  `out_of_memory` 0).
- Error logging: `request error id=- phase=request class=bad_request: This model's maximum context length is 524288
  tokens …` and `request error id=- phase=request class=unauthorized: a valid API key is required`, one line each;
  `/metrics request_errors` `{total 2, bad_request 1, unauthorized 1}`; the response bodies are unchanged
  (`context_length_exceeded` 400, `authentication_error` 401).
- **Gate not met: "at least one `scratch recovery: dense-scratch` line".** Without a reproduction the dense retry never
  ran on a GPU; it is covered by the mock case (`tests/moe_pressure.cu` `dense-scratch-recovery`: refused second
  cudaMalloc, single free, fence-respecting eviction, retry allocates only the missing buffer) and the unit tests.

## 4. (A) Cold bracket C / X / C (step 3)

`oom` kind, production.env + `DS4_STEP_TIMING=1`, fresh prefix tier. C = production image, X = candidate, flags unset.

| | AC1 (C) | AX1 (X) | AC2 (C) |
|---|---:|---:|---:|
| prime `six_streams` s | 204.9 | 204.8 | 205.7 |
| prime hashes | 6/6 | 6/6 | 6/6 |
| C6 404k waves (tok/s) | 468.5 / 538.9 / 551.0 | 466.0 / 508.4 / 537.1 | 465.5 / 508.2 / 540.6 |
| C6 `forward_ms` | 39.86 | 39.79 | 39.81 |
| C1 404k step ms | 18.68 | 18.66 | 18.67 |
| 25k C6 tok/s | 742.8 | 746.1 | 744.6 |
| decode expert fills coding / C1 / 25k (prime) | 10489 / 897 / 2750 (2874) | 10482 / 899 / 2671 (2856) | 10472 / 903 / 2723 (2883) |
| hashes C6 / C1 / 25k | 18/18, 3/3, 2/2 | same | same |
| 100k needles (4 seeds × 2 depths) | 8/8, seed 3901 = r68c | identical | identical |
| VRAM floor coding (MiB, GPU 1 / 2) | 748 / 514 | 536 / 842 | 524 / 518 |

Gates: hashes identical everywhere ✓, prime within ±2 % (−0.2 %) ✓, fills within ×1.05 (max ratio 0.97–1.01) ✓,
decode phases within the control spread ✓ (C6 wave 1 538.9 in AC1 is the outlier; AX1 = AC2), no Xid ✓. The changed
default-path placement (slice-sized halves reservation, group-range preflight, peer-index retry) shows no measurable
effect. The B controls (BC1, BC2, `DS4_PROMPT_ORDER=rr` on the candidate image) repeat it: prime 204.5 / 205.2 s,
C1 18.65 / 18.69 ms, 25k 745.9 / 745.5, single prompts 60k / 196k / 505k 4.81–5.11 / 15.90–16.84 / 47.83–48.62 s
(r80 CC 5.18 / 16.14 / 48.68), essays prime 213.0 / 206.0 s, waves 307.9 / 304.5 and 309.2 / 304.4.

**Promoted** (net benefit: request error logging, counted and logged recoveries on every growth path, a retry where
there was none; no regression in 8 candidate boots). Production `ds4-flash-rs:tp2-r81-20261208` (= `latest`,
image id `4bfc86143b20`), model-cli template updated, `sync` × 2, `model-cli stop` + `switch dsv41-flash-rust`: healthy,
direct and LiteLLM (`deepseek/` route) smoke OK, `/metrics request_errors` all 0. Container env = r79's production env
(`prod-final.env`, `diff` empty); against `production.env` the only extra key is
`DS4_IDLE_TOOL_PREFILL_MAX_TOKENS=32768`, as in r79.

## 5. (B) Prompt order v2

Candidate image, production.env + `DS4_STEP_TIMING=1 DS4_PREFILL_TIMING=1`, cold boots. C = `DS4_PROMPT_ORDER=rr`
(so the counters report), X = `DS4_PROMPT_ORDER=arrival:short=16384` (`burst=2`, `DS4_PREFIX_PENDING_PIN` default on).
Order: BC1 full, BC1M probe, BX1 full, BX1M probe, BC2 full, BC2M probe, BXP poison; second session BXNP (X with
`DS4_PREFIX_PENDING_PIN=0`, `abxn`), BX2M, BC3M probes. Full = prime, C6 404k × 2, C1 × 2, 25k × 2, 100k needle,
single cold prompts, essays (`long_ctx.sh` WAVES=2). Probe = r80 starvation probe (`mixed_short.py`, 196k at t = 0,
4.8k at t = 4 s, two seeds) + the new agents probe (`agents_probe.py`, two seeds).

### 5.1 Full arms

| | BC1 (rr) | BX1 (v2) | BC2 (rr) | BXNP (v2, pins off) |
|---|---:|---:|---:|---:|
| prime s | 204.5 | **206.4** (+0.7 %) | 205.2 | 209.7 |
| prime TTFT mean / min / max s | 203.5 / 202.4 / 203.7 | **120.1 / 34.2 / 206.2** (−41 %) | 204.2 / 203.2 / 204.5 | 122.5 / 35.0 / 209.5 |
| prompt_order chunks / mixed / deferred | 204 / 5 / 0 | 204 / 52 / 505 | 204 / 5 / 0 | 204 / 52 / 505 |
| C6 waves 0 / 1 / 2 tok/s | 465.0 / 512.6 / 540.0 | 24.4 (cold, staggered) / **417.4** / 534.2 | 466.7 / 510.7 / 540.6 | 24.6 / 462.8 / 537.0 |
| C6 wave 1 first tokens s | 0.16–1.24 | 0.51–3.59 | 0.16–1.24 | 0.65–2.80 |
| C6 phase restores RAM / disk | 11 / 1 | **6 / 6** | 11 / 1 | 8 / 4 |
| pins: made / consumed / released / capped, pinned at phase end | – | 57 / 0 / 46 / 12, 0 | – | – |
| C1 step ms | 18.65 | 18.68 | 18.69 | 18.67 |
| 25k tok/s (measured wave) | 745.9 | 740.5 | 745.5 | 738.1 |
| decode fills coding | 10481 | 30309 | 10472 | 30146 |
| hashes prime / C6 / C1 / 25k / needle | 6/6, 18/18, 3/3, 2/2, r68c | same | same | same |
| essays prime s, TTFT mean / min / max | 213.0, 212.7 / 211.6 / 213.0 | 210.4, **123.7 / 36.0** / 210.4 | 206.0, 205.7 / 204.6 / 205.9 | – |
| essay waves tok/s | 307.9 / 304.5 | 275.3 / 302.1 | 309.2 / 304.4 | – |
| single prompts 60k / 196k / 505k (a; b) | 4.81 / 15.98 / 48.19; 4.99 / 16.84 / 48.62 | 4.89 / 15.89 / 46.68; 5.10 / 16.87 / 48.52 | 4.82 / 15.90 / 47.83; 5.11 / 16.71 / 48.13 | – |

- Prime: v2 does not change the prime (no prompt is short); the +0.7 % here is inside r80's arrival spread (+1.7 to
  +2.3 %; BXNP +2.4 %, BXP 207.8). Mean first token −41 % ✓ (gate −35 %).
- **C6 wave 1 (identical re-sends after the cold, arrival-ordered warm-up wave): −19 %** (417.4 vs 511.7). Six of the
  twelve phase restores come from disk (rr: 1), so the wave's first tokens wait 2.9–3.6 s. The pins hurt here: the
  six `last_compute` pins (an agent's growing next turn would restore them) hold RAM that the final checkpoints
  (what an identical re-send restores) then lack; 12 final pins were dropped at the 3/4 cap, 0 pins were consumed.
  Without pins (BXNP) 4 disk restores and 462.8 tok/s (−9 %, r80's arrival value). Wave 2 is flat (534.2 / 537.0 vs
  540.0 / 540.6). This is the review caveat measured: the C6 fixture re-sends identical prompts, which the pin policy
  deliberately does not favour.
- Decode fills ×2.9 in the coding phase (arrival's staggered warm-up decode, as r80's X2: 31391); C1 and 25k flat.
- Essays: first client 36.0 s vs 211.6 / 204.6 s; last client 210.4 s (≤ the rr controls' 213.0 / 205.9 s range);
  waves finish in the same wall, aggregate lower from the staggered start (as r80).

### 5.2 Probes

Starvation probe (short / long TTFT s, seeds 720001; 720011):

| BC1M (rr) | BX1M (v2) | BC2M (rr) | BX2M (v2) | BC3M (rr) |
|---|---|---|---|---|
| 2.43 / 18.73; 3.24 / 19.74 | **0.66 / 16.37; 0.82 / 17.71** | 2.46 / 20.19; 2.77 / 20.91 | **0.68 / 16.40; 1.37 / 16.17** | 2.47 / 18.94; 2.47 / 20.61 |

v2 `short_first` 4, `burst_yields` 0, `deferred` 4. Gate (short ≤ 1.3 × rr ≈ 3.2 s) ✓; the long prompt is faster too.

Agents probe (`agents_probe.py`, new): five agents run turns on growing single-message histories (base ~6.4k tokens,
each turn appends 1.6k–9k new tokens and restores the previous turn's checkpoints; 64 output tokens; 2 s tool time);
after 20 s one cold ~401k prompt arrives. "During" = turns whose wait for the first token overlaps the cold prompt's.
(BC1M ran a first version with 300 output tokens and start-time classification, which caught no turn inside the
window; `agents_probe_v1.py`. The v2 controls are BC2M / BC3M, bracketing BX2M.)

| Arm | seed | cold 401k TTFT s | during: n, short TTFT mean / p50 / max s | during turn latency mean s | before: mean s |
|---|---|---:|---|---:|---:|
| BX1M (v2) | 730001 | 46.08 | 11, 3.30 / 2.74 / 9.97 | 19.7 | 3.01 |
| BX1M (v2) | 730011 | 43.54 | 8, 6.75 / 4.37 / **29.20** | 22.0 | 3.38 |
| BC2M (rr) | 730001 | 58.87 | 10, 6.01 / 6.30 / 8.40 | 27.6 | 5.11 |
| BC2M (rr) | 730011 | 56.67 | 9, 7.33 / 8.36 / 9.94 | 29.9 | 6.01 |
| BX2M (v2) | 730001 | 46.36 | 11, 3.34 / 2.73 / 9.72 | 19.9 | 2.84 |
| BX2M (v2) | 730011 | 45.38 | 10, 6.24 / 2.89 / **36.82** | 19.8 | 3.58 |
| BC3M (rr) | 730001 | 60.55 | 10, 6.11 / 6.22 / 9.28 | 28.5 | 5.09 |
| BC3M (rr) | 730011 | 56.45 | 9, 7.36 / 8.42 / 10.08 | 29.5 | 5.92 |

- v2: median short TTFT 2.7–4.4 s vs 6.2–8.4 s, turn latency −31 %, the cold prompt −22 %.
- **Tail regression (reproduced in both v2 boots, seed 730011):** agent 3's turn 3 (31,080 tokens) restores only the
  12,288-token checkpoint of its previous 22,753-token turn (the final checkpoint is not in the new prompt's restore
  list), so 18.8k tokens remain: above `T = 16384`, it is "long" and waits behind the earlier cold prompt under the
  arrival rule, 29.2 / 36.8 s (rr ≤ 10.1 s). In the real workload (120k–380k histories) a turn restores at its
  previous turn's `last_compute`, so remaining = up to 12,287 + the new tokens (1.8k–10k): many agent turns land
  above 16,384 and would see this wait whenever a cold prompt is ahead of them.

### 5.3 Poison boot

BXP (prime under X1's order, `DS4_DECODE_ARENA_POISON=1`): `mixed_chunks` 52, `poison_checked` 75,176, unchecked 0,
survivors 0, no `POISON CHECK FAILED`, hashes 6/6, prime 207.8 s ✓.

### 5.4 Verdict

Gates: prime +0.7 % ✓, mean TTFT −41 % ✓, starvation ✓, hashes ✓, poison ✓, essays first client ✓; **decode phases
✗** (C6 wave 1 −19 % with `six_target_passes` 117 > 0) and the agents-probe tail (3–3.7 × rr's max). Not promoted.
Next (not built): classify by remaining tokens with a threshold that covers a restored agent turn (≥ chunk + typical
suffix, e.g. `short=32768`), or classify against the session's previous turn rather than the raw remaining count; and
keep the final-checkpoint pins in preference to `last_compute` only when the RAM tier can hold both (or turn pins off:
BXNP is r80's −9 %). Each needs the same bracket (agents probe seed 730011 as the tail gate).

## 6. Harness (raw dir `benchmarks/results/agents/r81-20261208/`)

- `arm.sh` (from r80 `arm8.sh`): kinds `oom` (abxn + needles 3902–3904 + `errreq`), `hog` (forced pressure, `hog.cu`),
  `mixed` + `AGENTS=1` (starvation + agents probes); `nhash_run` counts OOM 500s without stopping the boot;
  meta adds `dense_scratch_recovery_lines`, `request_error_lines`.
- `check.py`: `--allow-oom` (production reproduction arms), `--scratch` (failures 0, `out_of_memory` 0, no request
  error line outside phase request); needle rows with HTTP errors handled; extra-seed needle files reported.
- `needle_hash.py` (r81): continues after an HTTP error, records start time and free VRAM per request.
- New: `agents_probe.py` (+ `agents_probe_v1.py`, the version BC1M ran), `nhash_cmp.py`, `b_tbl.py`, `hog.cu`,
  `run_a.sh`, `run_a2.sh`, `run_a3.sh`, `run_a4.sh`, `run_b.sh`, `run_b2.sh`.

## 7. Prefill list status (before the final vLLM comparison)

- Done / closed: the request-level OOM (fixed, promoted; not reproducible on demand), copy hiding (r80, rejected),
  two lanes (r80, go-on failed), arrival v1 (r80) and v2 (r81) not promoted.
- Worth one more short round: **arrival v3** — the gains are large and user-visible (mean first token −41 %, short
  turns −55 % median, cold prompt −22 %), and both blockers have a concrete, cheap fix to measure (short threshold
  that covers restored agent turns; pin policy). Cold bracket + probes ≈ 2.5 h.
- Not worth a round before the vLLM comparison: owner-work rebalance (−5 to −10 s on a 205 s prime), prompt indexer
  kernels (−5 to −8 s), async prefix stores (2.5 s), Engram `wkv` TP return (2.4 s), a cold-ring-aware copy-hide
  schedule (~30 ms per chunk exposed). Native already wins the cold prime wall against vLLM (204 s vs 238–452 s).
