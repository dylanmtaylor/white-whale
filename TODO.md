# Inference experiments

These investigations are ordered by priority. The [experiment ledger](benchmarks/experiment-ledger.md) records past runs and checkpoint decisions.

## Status 2026-12-09 (index; the detailed sections below are unchanged)

R = `benchmarks/reports/`, D = `docs/`. Full per-run detail: the [experiment ledger](benchmarks/experiment-ledger.md).

### a. Live in production: `ds4-flash-rs:tp2-r82-20261208`

**Since r68c (2026-12-05):** C1 404k **220 → 331 tok/s** (26.6 → 18.6–18.7 ms per step; vLLM 272), C6 404k
`forward_ms` **66.4 → ~39.8**, 25k C6 **526 → ~744**, cold six-client prime **214 → 182.6 s**. Every promoted change
was hash-identical to r68c, with one documented exception: r76's 8 MiB cuBLAS workspace changed the 100k needle, and
r79's 32 MiB workspace **restored** r68c's outputs (the 100k needle hash is now an identity gate). Quality on r77:
GSM8K 197/200, HumanEval 159/164, all 364 probe rows identical to r68c ([r78](benchmarks/reports/r78-quality-prefill-20261208.md)).

Promoted, in order (numbers are the round's own bracket):

| Round | Change (env unless noted) | Measured gain | Report |
|---|---|---|---|
| r68d | `WW_SPEC_K_SOLO=9` (drafter width 9 in solo steps) | C1 220.2 → 227.5 (+3.2 %), C6 / 25k at controls | [R](benchmarks/reports/r3-spec-k-solo-20261206.md) |
| r69 | `WW_EARLY_STAGING=1`, `WW_FETCH_SPLIT=1` | C6 forward −6.1 ms (66.4 → ~60.3), C1 241.6 (+6.1 %), 25k 548 | [R](benchmarks/reports/r69-early-staging-fetch-split-20261206.md) |
| r70 | `WW_HOP_FUSION=staging,tp` (+ `_MODE=flag`, `_TP_RETURN=direct`), `WW_HC_SIDE_STREAM=1`, `WW_PROMPT_BUFFER_RELEASE=1` | C1 267.1 (23.74 ms), C6 forward 54.96, 25k 571.5, coding fills ×0.59 | [R](benchmarks/reports/r70-c1-levers-20261206.md) |
| r71 | `WW_HOP_FUSION=staging,tp,collect` | C1 275.2 (23.03 ms, first time ahead of vLLM), C6 forward 53.76, 25k 581.9 | [R](benchmarks/reports/r71-collect-rows-20261206.md) |
| r73 | `WW_MEMINFO_CACHE=2 WW_RES_ACQUIRE_LITE=1`, `WW_UPLOAD_STREAM=attn,route` | C1 282.0 (22.48 ms), C6 forward 52.16 | [R](benchmarks/reports/r73-host-upload-argmax-20261207.md) |
| r74 | `WW_DECODE_INDEX_MMA=3` (multi-row indexer scorer; hang gate cleared) | C1 22.23 ms (285.1), C6 forward 51.68 | [R](benchmarks/reports/r74-trace-scorer-alloc-20261207.md) |
| r75 | seven kernel levers: `WW_EXPAND_PREPARE_V2`, `WW_STABLE_DOT_WS` + `WW_ROUTE_TOPK_V2`, `WW_FAST_ATTN_V2`, `WW_INDEX_SELECT_BATCH` + `_RADIX`, `WW_EXPERT_GRID_FIT`, `WW_QKV_PREP_FUSE`, `WW_SPLIT_ARGMAX` (batched); plus `WW_VERIFY_MX_TILES_UPTO=48` | C1 324.6 (19.52 ms), C6 forward 41.29, 25k 727 | [R](benchmarks/reports/r75-kernel-levers-20261207.md) |
| r76 | `WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2`; eager HC side contexts (image); tracked cuBLAS workspace | C1 328.0 (18.86 ms), C6 forward 40.7, 25k 732; untracked cuBLAS 130 → 2 MiB per GPU | [R](benchmarks/reports/r76-gate-policy-contexts-20261207.md) |
| r77 | `WW_INDEX_SCORE_EPILOGUE=2`, `WW_HEAD_TOKEN_TILES=8`, `WW_STABLE_DOT_WS_R=8 _TB=4` | C1 331.4 (18.66 ms), C6 forward 40.2–40.4, 25k 734 | [R](benchmarks/reports/r77-warm-kernels-20261207.md) |
| r79 | `WW_CUBLAS_WORKSPACE_MIB=32` (restores exactness), `WW_FAST_ATTN_V3=1 WW_FAST_ATTN_V3_MIN_ROWS=16`; `/admin/flags` default on | C6 forward −0.41 warm / −0.49 cold, 25k +1.2 %, C1 unchanged | [R](benchmarks/reports/r79-exactness-v3-20261208.md) |
| r81 | dense prefill scratch evict-and-retry + `request error` logging (image, fix) | speed-neutral; closes the r80 HTTP 500 OOM | [R](benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md) |
| r82 | `WW_PROMPT_INDEX_V2=1` (mode 8), `WW_PROMPT_PEER_WORK=1`, `WW_PREFIX_STORE_ASYNC=1`, `WW_ENGRAM_RETURN_SLICED=1` | prime 204–205 → 182.6 s, 505k single prompt 46–48 → 39.5–41.6 s; decode flat (C1 18.62–18.71, C6 39.62–40.08) | [R](benchmarks/reports/r82-prefill-kernels-20261208.md) |

- **Decode plateau:** the plateau rule (next exact item < 0.3 ms C1 and < 1 ms C6) is met for exact kernel levers
  ([r77 §8](benchmarks/reports/r77-warm-kernels-20261207.md)); what is left at C1 is launch / host cost, sized at
  −0.35 to −0.75 ms in total ([C1 launch removal](docs/c1-launch-removal-2026-12-08.md)).
- **Prefill list closed** in r82 ([r82 report](benchmarks/reports/r82-prefill-kernels-20261208.md), §1a below).
- **`WW_*` env rename + portability GPU-validated 2026-12-09** ([report](benchmarks/reports/ww-env-validation-20261209.md)): WW and legacy `DS4_` env boots,
  `WW_GPUS` UUID form and both refusals, the clean-checkout source image; hashes = r82 everywhere, Xid 519 → 519.
  Production is `ds4-flash-rs:ww-env-6c3a5e2` (`ww-env-latest`) via the merged ~/llm template.
- **Final vLLM comparison done 2026-12-08** on r82 (three fresh boots per engine, interleaved): White Whale leads on cold
  prefill (1.29–1.32x), the six-client prime (1.49x), C1 / C6 404k decode (1.19x / 1.34x) and 25k / short decode
  (1.6–1.9x); vLLM still leads on burst mean TTFT, six concurrent cold prompts sharing a 25k prefix (2.7 s against
  12.4 s) and the cached 400k restore ([BENCHMARKS.md](BENCHMARKS.md), §1 below).

### b. Rejected (records kept; do not re-run without a stated change)

| Experiment | Reason | Record |
|---|---|---|
| Lifetime / slot fences (stream-wide, minimal, batched, fenced async retire) | did not fix the prompt-path Xid (the cause was the LSE stride) and cost throughput (fenced build ~116 tok/s); stream-wide fence dropped from `main` | [R](benchmarks/reports/minimal-slot-fence-vs-latest-20261204.md), [R](benchmarks/reports/release-trace-core-20261205.md), §2 |
| Decode arena v1 (`WW_DECODE_ARENA=1`) | always at cap, churns ~45 buffers per step; 25k −12 to −14 %, fills ×3.2 (v2 promoted instead) | [R](benchmarks/reports/arena-ab-20261205.md) |
| `WW_RESIDENT_NOWAIT=1` (F2 and F2b with LFU touch) | F2 −7.5 % (hot experts evicted); F2b fills fixed but C1 −7 %, C6 −4.2 %; merged default-off | [R](benchmarks/reports/f2-nowait-arena-20261205.md), [R](benchmarks/reports/f8-f2b-20261206.md) |
| Decode graph stages B/C (`WW_DECODE_GRAPH=2`) | exact; C1 −0.33 ms inside cross-boot range, fills ×1.16; C1 not host-bound there | [R](benchmarks/reports/f9-graph-stage-bc-20261206.md) |
| Two-home threads (`WW_HOMES=2 WW_HOMES_THREADS=1`) | coding −37 %, fills ×5; serial two-home not reproducible | [R](benchmarks/reports/e3-e4-20261205.md) |
| Head-split TP attention, as built (`WW_DECODE_TP=1`) | C1 −0.15 / −0.20 ms (gate 0.7), host on path 1.9 → 9.9 ms, C6 +8.4 ms | [R](benchmarks/reports/r70-c1-levers-20261206.md) |
| Head split, host-light design (R4-6b) | paper GO on host, but −0.45 to −0.70 ms for ~8.5 days; not started | [D](docs/r4-6b-host-light-headsplit-2026-12-07.md) |
| Context-parallel decode attention / index (`WW_CP_INDEX=1`, F8 1a) | exact, flat (C6 forward unchanged); merged default-off | [R](benchmarks/reports/f8-f2b-20261206.md) |
| Hot-set plans (coding 404k / merged) | coding +4–5 % but 25k −3.4 to −5 %, fills ×2.4 at 25k | [R](benchmarks/reports/e0-e2-20261205.md) |
| `WW_SPEC_K=9` globally (and K=11, adaptive budget) | C1 +3.2 % but 25k −3.3 %, fills ×1.08 (solo-only K=9 promoted) | [R](benchmarks/reports/r3-speculation-c1-20261206.md) |
| `WW_CONFIDENCE_THRESHOLD=0.3` (CT3) | one-sample C6 lead did not repeat: C6 flat, forward +6.1 ms, 25k −1.1 % | [R](benchmarks/reports/r3-kernels-20261206.md) |
| Two session groups per layer (R4-10, stage 0) | CPU NO-GO; re-opens only if a TP-off decode form promotes | [D](docs/r4-10-stage0-2026-12-06.md) |
| Shared expert on the peer | off the critical path after early staging; always-on-peer modelled +1.2 / +1.6 ms worse | [D](docs/c1-levers-2026-12-06.md) |
| Direct collect (`WW_HOP_FUSION_COLLECT=direct`) | stalls expert passes on remote stores: C1 +8.7 ms, C6 forward +36.6 ms | [R](benchmarks/reports/r71-collect-rows-20261206.md) |
| Direct staging / TP input stores (R4-9 1b / 3c) | exact, C1 flat, C6 forward +0.35 to +0.9 ms | [R](benchmarks/reports/r72-direct-staging-20261206.md) |
| Split argmax, unbatched (r73) | exact but flat; step-tail host +0.30 ms (batched form promoted in r75) | [R](benchmarks/reports/r73-host-upload-argmax-20261207.md) |
| Expert epilogue fusion (`WW_EXPERT_EPILOGUE_FUSE=1`) | C6 forward +1.4 ms, C1 +0.3 ms, 25k −3 % | [R](benchmarks/reports/r77-warm-kernels-20261207.md) |
| Dense grouped launches (`WW_DENSE_GROUPED=1`) | flat | [R](benchmarks/reports/r77-warm-kernels-20261207.md) |
| Drafter expert grouping (`WW_DRAFT_EXPERT_GROUP=1`) | draft +0.18 ms, rest flat | [R](benchmarks/reports/r77-warm-kernels-20261207.md) |
| Attention v3 below 16 rows (all rows / 32-row threshold) | C1 +0.1 ms with v3 everywhere; 32 rows only −0.21 ms vs 16 rows' −0.41 | [R](benchmarks/reports/r77-warm-kernels-20261207.md), [R](benchmarks/reports/r79-exactness-v3-20261208.md) |
| Combined gate policy XP (`…/fixed:0.55+survival:0.2`) and X1 / X3 | XP 25k −0.7 % (gate −0.5); X1 C1 −2.3 %, X3 C1 −3.1 % | [R](benchmarks/reports/r77-warm-kernels-20261207.md), [R](benchmarks/reports/r76-gate-policy-contexts-20261207.md) |
| Prefill copy hiding (`WW_PREFILL_COPY_HIDE=1`) | prime −0.8 s (gate −10); x push collides with cold-expert H2D uploads | [R](benchmarks/reports/r80-prefill-round-20261208.md) |
| Two prompt lanes (`WW_PROMPT_LANES=2`) | pair / serial 0.89–0.98 (gate 0.85); one host thread blocks per lane; default-off code | [R](benchmarks/reports/r80-prefill-round-20261208.md) |
| Arrival order v1 / v2 / v3 (`WW_PROMPT_ORDER=arrival…`) | TTFT −40 % but: v1 short request behind cold prompt 12.6 s; v2 first C6 wave −19 %, agent turns >16k wait; v3 first C6 wave −5 % / −16 %, essays +9 s. Opt-in for TTFT-sensitive use | [R](benchmarks/reports/r80-prefill-round-20261208.md), [R](benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md), [R](benchmarks/reports/r82-prefill-kernels-20261208.md) |
| `WW_PREFILL_CHUNK=16384` | prime +3 to +4 s, outputs change, kernel-scratch OOM at 25k | [R](benchmarks/reports/r82-prefill-kernels-20261208.md) |
| Draft blend (lookup + learned, CPU replay) | best variant Pi +0.86 %, 25k −1.1 % (bar Pi ≥ +2 %); `WW_DRAFT_BLEND` not built | [D](docs/draft-blend-2026-12-08.md) |
| C1 launch removal via CUDA graphs (study) | −0.14 to −0.40 ms for 2–5 weeks; PDL kept as the open item | [D](docs/c1-launch-removal-2026-12-08.md) |
| Tree speculation (study) | modelled −3 % C1, −6 % C6 at depth 1; do not build | [D](docs/speculation-acceptance-study-2026-12-07.md), [D](docs/tree-speculation-design.md) |
| GPU clock locking (R3-3 / R4-2) | **untested**: needs the user's sudo step | [D](docs/vllm-gap-round4-2026-12-06.md) |

Branches kept for the record (on origin; do not merge): `experiment/prompt-lanes` (4cf3f98, the r80 prototype;
its default-off code already reached `main` through `candidate/r80`, nothing more to merge), `experiment/two-home-threads`
(E4, rejected), `experiment/decode-step-graphs` (superseded by the merged `decode-graph-stage-bc`),
`experiment/indexer-workspace-diet` (E5, parked) and 24 pre-r68 experiment branches (2026-11-25 to 2026-12-05, each
recorded in the ledger).

### c. Open, optional (the final vLLM comparison is done; none of these is required)

- In-flight shared-prefix dedup: six concurrent cold prompts sharing a 25k prefix take 12.4 s against vLLM's 2.7 s, the largest remaining vLLM lead ([BENCHMARKS.md](BENCHMARKS.md)).
- Arrival v3a (`arrival:short=32768`, pins off) re-tested on the r82 env (async stores lifted rr's first C6 wave 6 %) or with a larger `WW_PREFIX_RAM_MIB` ([r82](benchmarks/reports/r82-prefill-kernels-20261208.md)).
- Engram `wkv` return issued a layer early, ~−1 s on the prime ([rebalance note §4.4](docs/prompt-owner-rebalance-2026-12-08.md)).
- EP expert balance across GPUs, ~−1 to −2 s on the prime ([r82](benchmarks/reports/r82-prefill-kernels-20261208.md), [prefill profile](docs/prefill-profile-2026-12-08.md)).
- Drafter retrain: 7–12 days plus training GPU time, high risk ([speculation study](docs/speculation-acceptance-study-2026-12-07.md)).
- PDL on the hot same-stream C1 kernel chains: −0.16 to −0.52 ms modelled, 5–9 days, bit-exact, dispatch-only flag ([C1 launch removal](docs/c1-launch-removal-2026-12-08.md)).
- Prompt indexer mode 8 vs 9: a second sample (one run each: 185.9 vs 187.5 s) ([r82](benchmarks/reports/r82-prefill-kernels-20261208.md)).
- Sample the pinned host memory of the async prefix-store slots (not sampled in r82).
- Racecheck on a real workload: not feasible on the full model here (> 20 min per arm, 180–200 GB RSS); needs a model-free harness ([r80](benchmarks/reports/r80-prefill-round-20261208.md)).

### d. Standing rules (from the user)

- Production is the most performant qualified config: every successful experiment becomes the default at once (env, profile, template, live image).
- Net-benefit rule: keep a change that gains somewhere and is flat (inside the control spread) elsewhere; reject only on a clear regression.
- Samples: at most 2 per arm for experiments (keep the A/B/A brackets, quote the ±8 % band); 3 runs for the final comparison.
- Bracket mode: warm (`benchmarks/harness/warm_bracket.sh`, neighbouring warm controls only) for dispatch-only flags; cold (`abxn` with the 100k needle) for boot-only settings and prompt-path / prefill changes.
- CUDA errors are fixed, never parked (root-cause every Xid / fault before promoting).
- `/admin/flags` is on by default; `WW_ADMIN_FLAGS=0` removes the endpoint.

## 1. Close the remaining vLLM gap: six-client ~400k decode

**Plateau reached; final comparison run 2026-12-08** (three fresh boots per engine, interleaved).

White Whale r82 leads vLLM on:
- cold prefill (1.29–1.32x);
- the six-client prime (1.49x);
- C1 and C6 404k decode (1.19x and 1.34x);
- 25k and short decode (1.6–1.9x).

vLLM still leads on:
- burst mean TTFT;
- six concurrent cold prompts sharing a 25k prefix (2.7 s against 12.4 s): the next lever, if any, is in-flight shared-prefix dedup;
- the cached 400k restore.

See [BENCHMARKS.md](BENCHMARKS.md).

**Promoted 2026-12-05 (round 68a):** `WW_LAZY_CAPACITY=1` is now the production default on the unchanged image (+7 % six-stream 404k coding, +5 % 25k C6, outputs identical, all memory gates passed; see [gates](benchmarks/reports/lazy-capacity-gates-20261205.md)). The decode arena was rejected ([A/B](benchmarks/reports/arena-ab-20261205.md)). **Qualified 2026-12-05 (14:33 PST), steps 2–6:** `candidate/r68` is merged into `main`, and production runs `ds4-flash-rs:tp2-r68b-20261205`. The image is now a default with `WW_FREE_BATCH=1` (batched reclaim fence) and `WW_WARMUP_DECODE=1` (decode warm-up).
- **`WW_FREE_BATCH=1`:** six-stream 404k coding +4.1 to +5.0 % in 3/3 brackets (~313 against 300–302 tok/s), host forward −3 ms per step, 25k C6 +1 to +2 %, 400k essays +6 %, 400k needles 5/5.
- **`WW_WARMUP_DECODE=1`:** boot +4.9 s, gain within noise.
- **Rejected or flat:**
  - drafter batch select: flat, `draft_ms` −0.15 ms;
  - owner-pinned drafter: −3.5 %, target uploads +52 %;
  - slot-table batching: flat;
  - decode arena: rejected earlier.
- **Checks:** all outputs identical, no fault in 18 boots. [Report](benchmarks/reports/candidate-r68-flags-20261205.md)
- **E0–E2 done (2026-12-05, 14:41–17:27 PST); nothing promoted.** [Report](benchmarks/reports/e0-e2-20261205.md)
  - **E0, re-profile.** The light-trace 404k step is 90.8 ms (was 116.9), ~80 ms untraced. `res_acquire` is 15.8 ms (was 43.3): the event bookkeeping and host code are gone, and 604 `cudaFree` (10.7 ms) remain. Both-idle time is 28.8 ms (was 56.3), of which `cudaFree` is 11.7. The route read-back (24.5 ms) is GPU wait for the router behind owner-only attention; its API overhead is 0.16 ms, so E6 is dropped.
  - **E1.** `WW_RESIDENT_NOWAIT=1` (−0.8 / −0.9 %) and `WW_POOL_CLASSES=2` (−0.4 / −0.8 %) were both rejected.
  - **E2.** `cold-local` leaves 19.5 % of 404k coding decode routings on cold experts. A coding-404k hot set gives +5.2 / +5.3 % on coding (fills ×0.58) but −4.3 / −5.0 % at 25k (fills ×2.44). A merged plan gives +3.7 / +4.4 % against −3.4 %. Both fail the 25k and fills gates. The fixed pin budget trades 404k coding against 25k edits; a larger effective budget (E3/E5 freeing VRAM) is the lossless route.
  - Next: E4 (owner-only attention, 27.3 ms wall per step, now the critical path) and E3 (`cudaFree`/`cudaMalloc` churn, ~13 ms in both-idle windows plus 12 ms of `cudaMalloc` in attention and `res_launch`).
- **E3 promoted, E4 rejected (2026-12-05, 17:40–22:40 PST).** [Report](benchmarks/reports/e3-e4-20261205.md)
  - **E3, decode arena v2 (`WW_DECODE_ARENA=2 WW_DECODE_ARENA_MIB=128`): production default.** Image `tp2-r68c-20261205` (`main` `9163b2b`). Coding +11.2 to +11.8 % (~348 tok/s), forward −8.6 ms per step (70.7 → 62.1), 25k C6 +6 %, 400k essays +12 to +13 %, needles 5/5, fills ×0.99–1.01, outputs identical, poison-mode lifetime run clean. The 256 MiB cap was as fast but cost coding fills ×1.08.
  - **E4, two-home threads: rejected.** The threads are clean and save 6.1 ms against serial two-home, but threaded two-home runs coding at 198 against 313 tok/s single home (−37 %), with fills ×5 and an 8 MiB VRAM floor. Serial two-home is not reproducible across boots on the coding fixture, changes single-session outputs, and fails the 25k content check. Branch pushed, not merged.
  - Next: E0 re-profile of `tp2-r68c` (the remaining step is ~62 ms forward + 7 ms drafter + 1.8 ms finish); E5 (indexer workspace) now matters less for the arena cap; E2's hot-set trade could be revisited with the VRAM the arena did not take.
- **E0 on r68c and C1 404k native vs vLLM (2026-12-05, 22:43–23:33 PST).** [Report](benchmarks/reports/e0-r68c-c1-20261205.md). The user capped samples at 2 waves from 23:00, so V1 and N2 have 2 measured waves (noise ±8 %).
  - **Profile.**
    - Light-trace 404k coding step 80.0 ms (was 90.8), ~71 ms untraced. Both-idle 17.5 ms (was 28.8).
    - Arena v2 removed the per-layer churn: `res_acquire` `cudaFree` 604 → 56, attention `cudaMalloc` 363 → 26. In coding the arena had 0 fallbacks and 0 grows, high water 101 / 112 MiB.
    - The host now waits 33.9 ms per step in the route read-back. The owner GPU spends 15.7 ms of it on attention and indexer and **9.8 ms idle waiting for the peer**: expert tail and P2P fetches 3.4, the peer's TP-dense half plus wires 3.5, both idle 2.9.
    - Top remaining allocator site: the **peer-collect destination in `forward_resident`** (pooled, written by the peer's copy engine). It costs 34.8 `cudaMalloc` (4.5 ms) + 5.5 × 720 µs `cudaFree` (3.8 ms) in `res_launch`, then a `capacity()` reclaim every layer.
    - Fetches are unchanged (31.9 per step, 5.6 ms of copy-busy both-idle time), as is the owner-only attention phase (26.8 ms). Drafter window 7.65 ms.
  - **C1 404k.**
    - Native 223.9 / 220.1 against **vLLM 271.8: vLLM +21 to +23 %**.
    - Native commits more per step (5.9–6.0 against 5.0 tokens; code drafter 4.9 per round against DSpark 4.0), but its step is 26.6–26.7 ms against 18.2–18.6.
    - Native first token 0.15 s against 0.42.
  - **25k C1:** native +40 % (333–340 against 238).
  - **C6 404k in-session:** vLLM 375.7 (two waves just after its cold prime) against native 336.5–350.8, i.e. +8 to +12 % (+23 % against the earlier 6-wave 430).
  - **Re-ranked levers** (replace the E list; E5 parked, E6 dropped), by (ms × likelihood) / cost:
    1. **F1** persistent per-device peer-collect buffers: 3–6 ms, ~1 day, low risk, lossless.
       - **Measured 2026-12-06: not promoted** ([report](benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md)).
         - Safe: the two-GPU ordering test passes 4/4 after test-harness fixes (lazy module loading; side peer copies serialize behind a held legacy peer copy), and the negative control detects the race. Outputs are identical; fallbacks, `slot_waits` and stale marks are 0.
         - A/B/A coding 343.4 / **346.8** / 343.3 (+1 %, inside the noise). `forward_ms` −1.3 / −1.7, but the whole step only −0.8 to −1.2 ms. 25k +1.1 %.
         - Fails three gates: coding fills ×1.13, 25k VRAM floor 130 against ~960 MiB, and 18–25 slot grows at 25k after warm-up.
         - The ring holds 72–90 MiB (17–24 MiB slots), not the designed ~16 MiB.
         - Merged into `main` default-off (`a4633f4`). Untested follow-up: `WW_PEER_OUTPUT_RING=1` with `WW_PEER_OUTPUT_RING_MAX_MIB=8`.
    2. **F2** re-test `WW_RESIDENT_NOWAIT=1` on r68c: 0–5 ms, env-only. The host now waits on the GPU, so the regime changed since E1.
       - **Status 2026-12-05: blocked, not measured** ([report](benchmarks/reports/f2-resident-nowait-20261205.md)). Arena v2 refuses itself under `WW_RESIDENT_NOWAIT=1` (confirmed at boot). The NOWAIT branch is also skipped whenever `WW_MOE_STATS=1`, so E1's NOWAIT arm never ran it, and that rejection is void. Unblocking F2 needs a NOWAIT arena audit, then an allow-list change, then an A/B/A with `WW_MOE_STATS` unset.
       - **Unblocked in code 2026-12-05** (branch `experiment/nowait-arena`, [audit](docs/nowait-arena-audit-2026-12-05.md)): the no-wait layer does join the peer (the allow-list reason was wrong) and adds no arena allocation; the allow-list now accepts `WW_RESIDENT_NOWAIT=1` (and refuses `WW_SYNC_FREE`). Boot log `decode MoE path: …` and `/metrics` `decode_moe` show the path that ran. Next on the GPUs: one poison boot, then C, X, C with `WW_MOE_STATS=0` (plan in the audit, section 5).
       - **Measured 2026-12-06 (00:00–00:40 PST): rejected** ([report](benchmarks/reports/f2-nowait-arena-20261205.md)).
         - The poison lifetime boot was clean, and `decode_moe` confirmed the no-wait path (0 waiting layers).
         - A/B/A coding: 341.5 / **315.4** / 340.4 tok/s (−7.3 to −7.6 %). Forward time rose 5 ms, coding fills ×1.6, 25k −2.6 %.
         - Cause: the no-wait layer never LFU-touches resident hits, so hot experts are evicted, and 55 % of coding layers then pay the serial fix-up.
         - The branch is merged as diagnostics (`decode_moe`, boot path line). Production is unchanged.
       - **F2b measured 2026-12-06 (04:12–04:44 PST): rejected** ([report](benchmarks/reports/f8-f2b-20261206.md)). The LFU-touch fix works: fills are ×0.98–1.04 (F2: ×1.6), the poison boot is clean, route reads equal the no-wait layers and there are 0 plan mismatches. But the path is slower: C1 404k 220.4 / **204.7** / 220.2 tok/s, step +2.0 ms, at a 5.9 % fix-up share. C6 −4.2 %, 25k −2.6 %. Merged into `main` default-off.
       - **F2b in code 2026-12-06** (branch `experiment/nowait-lfu-touch`, [note](docs/nowait-lfu-touch-2026-12-06.md)): the no-wait layer now reads the routes every layer after its kernels are queued (no new wait) and runs the waiting path's acquire loop, so resident hits are LFU-touched; a CPU test shows identical bookkeeping. Next on the GPUs: C / X / C at C1 404k and C6 (plan in the note, section 4).
    3. **F3** replace the per-miss `cudaMemGetInfo` (36.5 per step) with own-allocation accounting: 0.5–1 ms.
       - **Measured 2026-12-06: rejected as built** (same report). The verify boot found a 442 MiB in-step overestimate on device 0 (534 MiB across a step; gate 64 MiB), all at a coding-wave tail. An untracked ~450 MiB transient was allocated and released within 0.5 s; its source is not identified, and engine-kernel local memory is ≲ 20 MiB. Only 46 % of coding checks would have been served from the estimate (44 % are prompt-scope).
       - Retry only after `WW_ALLOC_TRACE` + `WW_MEMINFO_CACHE_VERIFY=1` locate the class. The code is in `main`, default-off.
    4. **F4** fetch placement and pin budget with any freed room (E2 trade against 25k): 2–4 ms.
    5. **F5** measure `WW_TP_DENSE=0` at decode (owner idle 3.5 ms behind the peer's half; new output class): −2 to +2 ms.
    6. **F6** GPU-routed drafter MoE: 1–1.5 ms.
    7. **F7** indexer top-k and scoring kernels: 1–2 ms.
    8. **F8** context-parallel decode attention: 2–5 ms, 2–3 weeks.
       - **Stage 1 exists** on `experiment/context-parallel-attention` (`86719f7`), with a corrected analysis:
         - KV is ~0.73 GB per 404k session;
         - decode attention does not scale with context; only the indexer scan on 4 layers does;
         - estimate −0.5 to +2.8 ms.
       - **Stage 1a measured 2026-12-06 (03:18–04:01 PST): exact, not promoted** ([report](benchmarks/reports/f8-f2b-20261206.md)).
         - The model-free two-GPU test passes with and without the production selector flags. The poison boot is clean. Hashes are identical.
         - Coverage: 4 exchanges per step, 0 fallbacks. Each 404k request rebuilds its shards once (~66.5 MB).
         - A/B/A: C1 220.0 / 219.2 / 219.7 tok/s (step +0.09 ms). C6 340.2 / 340.8 / 347.3, `forward_ms` 67.64 / 67.04 / 66.57 (the estimated −1.5 to −2.7 ms did not appear). 25k flat.
         - Fills ×1.02–1.03. GPU 1 coding VRAM floor −0.3 GiB.
         - Merged into `main` default-off. If revisited: an nsys capture with the flag on first, then stages 1b and 1c.
    9. **F9** full-step graphs.
       - **Stage B/C measured 2026-12-06 (01:51–02:57 PST): correct, not promoted** ([report](benchmarks/reports/f9-graph-stage-bc-20261206.md)). `WW_DECODE_GRAPH=2` replays the attention + dense + router segment per layer as multi-device graphs.
         - Gating capture (flag off): both GPUs are idle only 1.14 ms per C1 404k step inside the replaced segments (C6: 0.76 of 79 ms); the host waits 9.2 ms per C1 step in `res_wait`. C1 is not host-bound.
         - Identity holds everywhere (`VERIFY=1` 45,440 read-backs, 0 mismatches; maximum padding `BUCKETS=31,36`; injected capture failure; arena poison). No fault.
         - A/B/A C1 220.2 / **223.3** / 220.6 tok/s, step 26.59 / **26.23** / 26.54 ms (−0.33 ms, inside the 220–224 cross-boot range), C6 341.6 / 345.4 / 341.6, 25k flat. Fills ×1.16 at C1 and ×1.05 on coding; C1 VRAM floor −0.2 to −0.27 GiB.
         - Merged into `main` default-off (`2be4da5`). B2, fence trimming and the indexer/compressor capture options are dropped on this evidence: launch overhead is hidden behind GPU work at C1. Stage D (post-routing) stays unscheduled.

    Two levers are not possible: drafting step N+1 during step N (it needs step N's verified hidden state), and starting the router before attention ends (it reads the post-attention residual).
  - Next on the GPUs: F4 (F1, F2, F2b, F3, F8 stage 1a and F9 stage B/C measured 2026-12-06: none promoted). The F9 gating profile shows the C1 step's remaining idle is the owner waiting on the peer (2.85 ms per step inside `res_wait`), which raises F5 (`WW_TP_DENSE=0` at decode) and F8 for C1. F1's capped one-slot variant is optional. On the CPU: locate F3's untracked ~450 MiB class before any F3 retry.
- **Round 3 (C1 404k step latency; native commits more per step than vLLM, so the step time is the gap):**
  1. **R3-1, speculation settings: measured 2026-12-06 (04:52–06:38 PST), nothing promoted** ([report](benchmarks/reports/r3-speculation-c1-20261206.md)). Env-only arms on production r68c; five tight controls (C1 220.2–220.7 tok/s, C6 338.1–342.7, 25k 525.0–526.1); hashes identical in all 10 boots.
     - `WW_SPEC_K=9`: C1 **227.7 (+3.2 %)**, 6.35 tokens per step at +1.27 ms, but 25k −3.3 % and C1 fills ×1.08 (C6 −1.2 %). Not promoted.
     - `WW_SPEC_K=11`: C1 flat, C6 −4.1 %, 25k −5.1 %. `WW_ADAPTIVE_DRAFT_BUDGET=1`: inert at C1 (grouped batches only), C6 −3.2 %. K9 + threshold 0.3: C1 +1.0 %, 25k −3.3 %. All rejected.
     - `WW_CONFIDENCE_THRESHOLD=0.3`: C1 −0.6 %, but C6 +3.0 % (352.5; accepted per round 4.12 → 4.41) and 25k −1.3 % (one sample; see R3-4).
  2. **R3-2, kernel work on the owner-only attention/indexer phase.** Indexer scoring 3.4 + top-k 2.8 ms and attention core 7.9 GPU-ms per C6 step, all on the critical path (absorbs F7: one-pass radix select, fused score + threshold).
     - **Re-screened and promoted 2026-12-07 (r75): `WW_VERIFY_MX_TILES_UPTO=48` live** (C6 `forward_ms` −0.85 to −1.0 against four controls, C1 flat; owner attn `mx_project` 4.90 → 3.58 ms on the C6 path; [r75 report](benchmarks/reports/r75-kernel-levers-20261207.md)). History:
     - **One-tile dense policy (`WW_VERIFY_MX_TILES_UPTO`) measured 2026-12-06: not promoted, merged default-off** ([report](benchmarks/reports/r3-kernels-20261206.md)). Exact (identity tests bit for bit, hashes identical). One tile halves `wq_b` / `wo_b` at 33–40 rows (owner `mx_project` 5.19 → 3.72 ms per C6 step), but C6 `forward_ms` is flat (66.89 / 66.06 against 66.64 / 66.15): each GPU is idle ~40 of ~79 ms per step, so the saved GPU time turns into idle time. 25k runs 15–34 rows, not ~63; C1 runs 2–8. The owner-phase kernels are not the step's bottleneck at C6.
  3. **R3-3, GPU clock locking** (needs sudo). Production launches of `mx_project` ran ~2× slower than standalone, attributed to bursty load at stock clocks; measure C1/C6 with locked graphics/memory clocks.
  4. **R3-4, from the C1 profile and R3-1:**
     - a session-count-specific drafter width (9 when one session decodes, 7 when batched). Done, R3-4a below;
       - **R3-4a measured 2026-12-06: promoted** ([report](benchmarks/reports/r3-spec-k-solo-20261206.md), [design](docs/spec-k-by-sessions-2026-12-06.md)). `WW_SPEC_K_SOLO=9` (drafter width 9 only in steps with one verifying session) is live on `tp2-r68d-20261206`. C1 404k 227.5 against 220.2 / 220.5 (+3.2 %, 6.35 tokens per step), C6 404k 343.5 and 25k 528.4 at the controls (`draft_width` unchanged), hashes identical, no faults. C1 fills ×1.07 per committed token (gate ×1.05; reproduced across R3-1 K9 and X9, accepted as a cost inside the C1 gain). Not rerun on the flag: quality suites, 400k essays.
     - a C6-targeted repeat of the confidence gate: `WW_CONFIDENCE_BATCH_DELTA=0` (batched threshold 0.4) against controls, with essays and 25k;
     - the owner's 2.85 ms idle behind the peer per C1 step (F9 gating profile) still points at F5 (`WW_TP_DENSE=0` at decode).
     - ~~held back by one hang~~ **RESOLVED 2026-12-07 (r74): cleared and promoted, `WW_DECODE_INDEX_MMA=3` live on `tp2-r73-20261207`** ([report](benchmarks/reports/r74-trace-scorer-alloc-20261207.md)). Production image: 5 light-nsys gates (mode 3 ×3, mode 1 ×2, capture stops 5–7 s) and 2 core-dump `abx` boots with the symbolising watchdog all clean; GX3's stall did not reproduce (no fault to troubleshoot). Bracket: C1 step 22.51 / 22.51 → 22.23 ms (285.1 tok/s), C6 `forward_ms` 53.40 / 53.04 → 51.68, 25k inside the controls, hashes identical.
     - **Multi-row indexer scorer (`WW_DECODE_INDEX_MMA=3`, candidate B of R3-2) measured 2026-12-06: exact, held back by one hang, merged default-off** ([report](benchmarks/reports/r3-kernels-20261206.md)). Per launch 202k × 7 rows 114.6 → 70.1 µs, 404k × 5 rows 166.7 → 91.6 µs. C6 `forward_ms` −0.95 ms (65.29, below all controls), C1 step −0.21 ms (222.2 tok/s, +0.8 %), C6 tok/s +1.6 % inside the control band, 25k flat, essays +3.2 % (one pair), needles 5/5. The first mode-3 nsys gate stalled right after its C1 capture stop (watchdog; no Xid, no core, unsymbolised stacks). Not reproduced in the identical repeat or in four other mode-3 boots. **Next:** fix symbolisation in the gdb sidecar, repeat the gate schedule (mode 3 ×3–4, mode 1 ×2) and 2–3 core-dump abx boots; promote if they are clean.
       - **Hang tooling for that schedule is in place:** [`benchmarks/harness/hang/`](benchmarks/harness/hang/). `hang_watchdog.sh` writes symbolised gdb-sidecar stacks (with `sysroot` through `/proc/<pid>/root`), triggers a user GPU core and runs cuda-gdb on it. `hang_stacks.sh` and `sidecar_dump.sh` are the helpers. [`benchmarks/harness/clear_mode3_hang.sh`](benchmarks/harness/clear_mode3_hang.sh) runs the clearing plan (5 light-nsys gates, mode 3 ×3 / mode 1 ×2, then 2 abx mode-3 boots with cores). See the harness README, "Hang and fault capture". R4-1 used the watchdog on all 7 boots; it stayed silent.
     - **CT3 repeat measured 2026-12-06: rejected.** C6 342.5 against 349.0 / 342.6, `forward_ms` +6.1 ms, 25k −1.1 %. R3-1's +3.0 % was one sample.
- **Round 4 (removing idle time, not kernel time):** design, ranking and per-item gates in [docs/vllm-gap-round4-2026-12-06.md](docs/vllm-gap-round4-2026-12-06.md). Ranked items:
  1. **R4-0, `WW_SPEC_K_SOLO=9`: promoted** (= R3-4a above; live on `tp2-r68d-20261206`).
  2. R4-2, GPU clock lock (needs the user's sudo step). Add `--gpu-metrics-devices` to the next nsys gate first.
  3. **R4-1, `WW_TP_DENSE=0`: measured 2026-12-06, not promoted; hop hypothesis confirmed** ([report](benchmarks/reports/r4-1-tp-dense-20261206.md)).
     - **The flag cannot be deployed.** The binary refuses `--chunk-size` > 512 without TP dense, and at chunk 512 the six-client 404k prime takes 485 s against 214–217 (+125 %).
     - **The decode effect at equal chunk and memory (X against a chunk-512 TP-on control) is large:** C1 step −1.78 ms (−6.5 %), C6 `forward_ms` −4.95 ms (−7.6 %).
     - **Decode with TP off is bit-exact.** `WW_DECODE_FULL_DENSE=1` kept every hash. But its 4.34 GiB of owner copies raise fills (C1 ×1.98, coding ×1.59) and C6 404k loses (338.7 against 342.0–349.8). C1 +2.9 %, 25k +4.6 %.
     - **Chunk 512 alone frees prompt-sized resident memory:** coding fills ×0.71, C6 forward −1.3 ms.
     - **New items:**
       - **R4-1c, prompt buffer release (`WW_PROMPT_BUFFER_RELEASE=1`): promoted 2026-12-06 (r70, live on `tp2-r70-20261206`)** ([report](benchmarks/reports/r70-c1-levers-20261206.md)). Alone: coding fills ×0.59, C6 404k `forward_ms` −2.7 ms, C1 step −0.25 to −0.43 ms, 25k flat, 0 failures; ~7.7 GiB released per 404k turn (TP staging 3.0, dense 1.6, kernel scratch 1.6, peer link 1.3, cold 0.4 GiB; rank I/O 0). nsys: host on the C6 path 9.7 → 4.6 ms. **Open:** the 400k essay arm (regrowth cost per long prompt), and the floor-512 / idle-32 arms.
       - **R4-1b:** decode-only TP-off that fits, i.e. `wq_b` / `wo_b` owner copies only (keep the head split: finish +0.4–0.65 ms without it), paid for by R4-1c. Exact by construction.
  4. **R4-6, C1 screen of head-split TP attention: screen failed 2026-12-06 (r70), closed as built** ([report](benchmarks/reports/r70-c1-levers-20261206.md)). Arena off in all arms: XS (`WW_DECODE_TP=1`) C1 step 27.27 against 27.42 / 27.47 ms (−0.15 / −0.20; gate ≥ 0.7). Hashes identical everywhere (the exactness fix holds). C6 forward +8.4 ms, coding fills ×1.54 (gating is required). nsys: kernels on the C1 path 18.9 → 13.7 ms (the kernel half works), but host on the path 1.9 → 9.9 ms (attention host issue 3.8, allocator 2.0 ms) and arena v2 is worth ~1.1 ms at C1 by itself. **The gated build does not proceed.** It would first need a host-only re-screen of its stage-2 host design (persistent link buffers, one upload per step, persistent events, arena allow-list).
  5. ~~R4-3, clear the multi-row scorer through the fault rule~~ **done 2026-12-07 (r74): cleared and promoted** (above).
  6. R4-5, F1 capped one-slot ring (`WW_PEER_OUTPUT_RING=1 WW_PEER_OUTPUT_RING_MAX_MIB=8`).
  7. **R4-7, fetch hiding (`WW_FETCH_SPLIT=1`): promoted 2026-12-06 (r69, live on `tp2-r69-20261206`)** ([report](benchmarks/reports/r69-early-staging-fetch-split-20261206.md)). Alone: C6 404k `forward_ms` 66.4 → 61.3 (−5.1 ms, more than the −3 estimate), C1 +0.9 %, 25k +1.0 %, outputs identical, `joins == late_launches`. nsys: copy-engine-only idle on GPU 2 6.0 → 0.9 ms per C6 step, fetches on the critical path 6.4 → 1.5 ms. Follow-up: start fetches earlier with per-slot last-reader events (design §6).
     - **N1, early route/x staging (`WW_EARLY_STAGING=1`): promoted with it.** Alone: C1 +4.7 % (step −1.25 ms), C6 forward −1.4 ms, 25k +3.1 %. nsys: the copies end before the shared expert, the owner build no longer binds on them, the shared expert is not delayed (no owner-side-stream follow-up needed). Both together: C6 forward −6.1 ms, C1 241.6 tok/s (+6.1 %), 25k +3.8 %. Watch: GPU 1 coding-phase VRAM floor lower in early-staging boots (no OOM).
  8. R4-8, F6 GPU-routed drafter MoE.
  9. **R4-9, hop fusion stages 1 + 3 (`WW_HOP_FUSION=staging,tp`, mode flag, `WW_HOP_FUSION_TP_RETURN=direct`): promoted 2026-12-06 (r70, live)** ([report](benchmarks/reports/r70-c1-levers-20261206.md)). Stage 0 GO: `store-flag-poller` −7 to −13 µs per hop against copy + event at 40–512 KiB, stress clean, `store-signal-kernel` clean (direct return), `CAN_FLUSH_REMOTE_WRITES` 0. Alone: C1 step −1.5 to −1.7 ms (255.9 tok/s), C6 forward −0.9 ms, 25k flat, 0 timeouts / violations. nsys: hop latency on the critical path C1 2.39 → 0.44 ms, C6 3.13 → 0.54 ms. **Next:** producer-epilogue stores (stage 1b / 3c) to drop the push launches (now 166 / 190 pushes per C1 / C6 step, 1.2 / 4.4 ms of push time; the collect push alone ≈ 54 µs at C6).
     - **N2 / C1 lever 2, HC tail on a side stream (`WW_HC_SIDE_STREAM=1`): promoted with it.** Alone: C1 step −0.9 to −1.1 ms (249.8 tok/s), C6 forward −1.45 ms (C6 per step flat including the drafter window), 25k flat. nsys: the owner-expand tail leaves the critical path (0.66 / 1.40 → 0.09 ms), but the router GEMM is +1.0–1.7 µs and attention `mx_project` +2.4–3.8 µs at C6 (contention).
     - **All three r70 flags together:** C1 404k **23.74 ms per step, 267.1 tok/s** (vLLM 23.3 ms / 272), C6 forward 54.96 ms (404.9 tok/s), 25k 571.5.
     - **Stage 2, collect (`WW_HOP_FUSION=staging,tp,collect`, push): promoted 2026-12-06 (r71, live on `tp2-r71-20261206`)** ([report](benchmarks/reports/r71-collect-rows-20261206.md)). C1 404k step 23.75 / 23.74 → **23.03 ms (275.2 tok/s): below vLLM's 23.3 ms / 272**; C6 `forward_ms` 54.97 / 54.89 → 53.76; 25k +3 %; outputs identical, poison clean (also all r70 flags together), 0 timeouts / violations. nsys: hop latency on the C1 path 0.45 → 0.08 ms, collect wire off the C6 path (1.70 ms), allocator calls per C6 step 13.4 → 3.1. `WW_HOP_FUSION_COLLECT=direct` is exact but stalls the expert passes on remote stores (C1 +8.7 ms, C6 forward +36.6 ms): closed.
     - **`WW_HOP_FUSION_ROWS=128`: flat, not deployed** (r71). 25k row fallbacks 19–26 % → 6–8 %, C6 coding 1.5 % → 0, but C1, C6 forward and 25k unchanged, with or without collect. Closed unless the 25k fixture changes.
     - **Stage 1b / 3c, producer stores (`WW_HOP_FUSION_STAGING=direct`, `WW_HOP_FUSION_TP_INPUT=direct`, cap `_STAGING_X_ROWS`): exact, not promoted (r72, 2026-12-06)** ([report](benchmarks/reports/r72-direct-staging-20261206.md)). Identity, poison and hashes are clean, `x_push` 0. Pushes per C1 step fall 167 → 88, but the C1 step is flat (23.02–23.06 against 23.19 / 23.02 ms; traced 24.51 → 24.54): the removed pushes were off the critical path once collect was live. C6 `forward_ms` rises +0.9 (staging) / +0.35 (both), because `expand_prepare` grows 15 → 22 µs from the remote `x` store. The 16-row cap is flat. Merged default-off; closed.
  10. **R4-10, two session groups per layer: stage 0 NO-GO** ([stage 0](docs/r4-10-stage0-2026-12-06.md)). It re-opens only if a TP-off decode form promotes (`WW_TP_DENSE=0` did not; R4-1b would re-trigger it).
  11. R4-11, host-free resident MoE for C1 (after R4-1, R4-7 and R4-9).
  12. **Next candidates from the r71 critical-path profile** ([report](benchmarks/reports/r71-collect-rows-20261206.md), "After r71"; production traced C1 24.7 ms, C6 66.1 ms):
     - ~~**C6 host:** 17 `cudaMemGetInfo` calls per step on the path (0.58 ms) and `res_acquire` 1.25 ms~~: **promoted in r73** (`WW_MEMINFO_CACHE=2 WW_RES_ACQUIRE_LITE=1`, below).
     - **C1 back-to-back gaps 1.43 ms** (~20 µs × 20 per step inside owner attention, ~10 µs × 20 at the MoE entry): the upload / route-read share is **removed in r73** (`WW_UPLOAD_STREAM=attn,route`, ~21 → ~13 µs per layer); the rest needs kernel fusion or launch reordering in attention.
     - **Drafter / head tail:** head/sampling/drafter kernels 1.9 ms (C1) / 5.5 ms (C6) plus 0.64 / 0.69 ms of step-tail host.
     - **Round 4 r73 results (2026-12-07)** ([report](benchmarks/reports/r73-host-upload-argmax-20261207.md)):
       - **C6 host path (`WW_MEMINFO_CACHE=2`, `WW_RES_ACQUIRE_LITE=1`): promoted (r73, live).** Verify boot passed (in-step overestimate 62 MiB, gate 64; served share 0.97). C6 `forward_ms` 53.86 / 53.83 → 52.65, C1 −0.1 ms; nsys host on the C6 path −1.57 ms (`cudaMemGetInfo` 0.58 → 0.03, `res_acquire` 1.24 → 0.08). ~~**Next:** find the 62 MiB warm-up allocation~~ **Identified 2026-12-07 (r74):** the default cuBLAS 13.1 workspace (64 MiB per handle) that `cublasCreate` allocates when `ensure_hc_context` lazily creates the `WW_HC_SIDE_STREAM` side dense context in the first decode step of the boot warm-up (`CUBLAS_WORKSPACE_CONFIG=:4096:2` → 6 MiB overestimate). One-time, boot only. **Next CPU round:** create the side contexts at runtime init (before the meminfo cache arms) and/or give the dense contexts a small tracked workspace via `cublasSetWorkspace` (the side context runs no cuBLAS GEMM; saves ~56–64 MiB VRAM per GPU); or `meminfo::invalidate()` after `ds_dense_create`.
       - **Upload stream (`WW_UPLOAD_STREAM=attn,route`): promoted (r73, live).** C1 step −0.39 / −0.46 ms (22.63), C6 forward −0.65, 25k +1 to +2 %; small-upload and route read-back pairs off the owner stream. `attn` alone: −0.17 / −0.56. **Next:** teach the idle ledger the copy-stream event chain.
       - **Split argmax with batched selection: promoted in r75 (live).** C6 `finish_ms` 1.89–1.92 → 1.46, forward and C1 flat; head wire gone; step-tail host on the C6 path still +0.10 ms (2/2 captures; kept under keep-gains). **Next:** find where that 0.1 ms of tail host goes. [r75 report](benchmarks/reports/r75-kernel-levers-20261207.md)
       - **Split argmax (`WW_SPLIT_ARGMAX=1`): exact, not promoted (r73).** Head wire and `interleave` gone, C1 flat, C6 step-tail host +0.30 ms from the per-session selection round trips. **Next:** batch the per-session peer reductions into one launch after the head, then re-measure.
       - **XA + XB2 together (production): C1 404k 22.48 ms (282.0 tok/s), C6 `forward_ms` 52.16.**
     - **Speculation acceptance study, stage 0 (r74, 2026-12-07): GO, conditional** ([report](benchmarks/reports/r74-trace-scorer-alloc-20261207.md), [study](docs/speculation-acceptance-study-2026-12-07.md)). Threshold-0 trace boot, hashes = production. First miss C1 7.6 % / C6 9.7 % / 25k 19.0 % (3b2 head re-tune not supported); P(miss | miss) 22–28 %. Replay with the row cost calibrated against r73: `survival:0.25/fixed:0.5` C1 +2.65 %, C6 +0.27 %, 25k +0.01 % (+1.47 % at the study's 1.0 ms per row). Stages 1–2 done: stage 1 `WW_CONFIDENCE_SURVIVAL_SOLO` (or a solo threshold), default-off + CPU tests; stage 2 A/B survival 0.25 and 0.2 in solo steps, plus one arm of `fixed+survival` on both sides (C6 +1.4 %, 25k +1.2 % predicted).
       - **Stage 2 (r76, 2026-12-07): `WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2` promoted (live)** ([report](benchmarks/reports/r76-gate-policy-contexts-20261207.md)). C1 324.2 / 324.8 → 328.0 tok/s (6.19 tokens, 7.43 rows per step), C6 / 25k at or above the controls, hashes identical, 0 policy-check mismatches. `survival:0.25/fixed:0.5` (C1 −2.3 %) and `fixed:0.55` (C1 −3.1 %, 25k −1.2 %, but C6 −3.1 % ms per token) rejected. The replay over-predicts tokens per step for arms that cut below the accepted length (−0.13 / −0.18), and the r75 step removes only 0.7–0.85 ms per row (calibrated 1.24). **Next:** recalibrate the replay at the r76 step and model the cut penalty, then A/B `fixed:0.4+survival:0.2/fixed:0.55+survival:0.2` (X3's C6 gain on the multi side; watch 25k).
     - **Multi-row scorer (`WW_DECODE_INDEX_MMA=3`): promoted in r74** (C1 step −0.28 ms, C6 forward −1.4 to −1.7 ms; R3-4 above).
     - **Owner router/shared/staging on the C1 path 1.74 → 2.30 ms with collect:** find what it now waits on (the staging push?).
     - ~~Producer-epilogue stores (R4-9 stage 1b / 3c)~~: measured in r72, flat at C1 and slower at C6 (above).
     - **Kernels:** expert pass 5.9 / 20.6 ms and owner attention + indexer 7.1 / 19.6 ms per C1 / C6 step remain the bulk.
- **Quality gate on r68c passed 2026-12-06** ([report](benchmarks/reports/quality-r68c-20261206.md)). GSM8K 197/200 and HumanEval 159/164, with item-level results identical to the 2026-12-04 run. Needles: 400k 5/5; 100k 4/5 with the known depth-0.3 budget miss, which passes at 2,000 tokens. Xid 17 → 17. No regression entry is needed.
- **After r79 (2026-12-08, image `tp2-r79-20261208` = `latest`, `WW_CUBLAS_WORKSPACE_MIB=32`, `WW_FAST_ATTN_V3=1`, `WW_FAST_ATTN_V3_MIN_ROWS=16` live):** bit-exact with r68c again (100k needle included). Attention v3 above 16 rows: warm C6 `forward_ms` −0.41 ms, 25k +1.2 %, C1 unchanged (0 v3 launches at C1); cold C6 `forward_ms` −0.49 ms, attention family on the C6 path 1.75 → 1.46 ms. The 32-row threshold gave only −0.21 ms. The runtime-flags admin endpoint is default-on code (`WW_ADMIN_FLAGS=0` removes it: verified 404 on all routes, serving normally). [r79 report](benchmarks/reports/r79-exactness-v3-20261208.md)
  - **Next (ranked, from r77's list):** launch removal at C1 (graphs / device-side hops; `docs/c1-launch-removal-*`); the multi-side gate policy between `fixed:0.5` and `0.55`; a C6 d+f+f verdict metric in `warm_bracket.py`; the prefill levers of r78 §6 (hide exposed P2P copies, cross-session chunk interleave).
  - Use cold `abxn` (with the needle) for any bracket touching the prompt path or a boot-only setting; warm brackets can add `needle` as a last phase.
- **After r77 (2026-12-07, image `tp2-r77-20261207` + `WW_INDEX_SCORE_EPILOGUE=2 WW_HEAD_TOKEN_TILES=8 WW_STABLE_DOT_WS_R=8 WW_STABLE_DOT_WS_TB=4` live):** C1 404k **331.4 tok/s (18.66 ms per step)**, 22 % ahead of vLLM's 272. C6 404k `forward_ms` 40.2–40.4 (526–536 tok/s, ±8 %), 25k 734. [r77 report](benchmarks/reports/r77-warm-kernels-20261207.md)
  - **Warm bracket mode validated** (`benchmarks/harness/warm_bracket.sh`, `PHASES=pre,c6,c1,25k`): ~95 s per arm against a 9.8 min cold arm. Interleaved deltas match cold (X0 reproduces r75). The C6 level is 0.5 ms below a cold arm's, so use neighbouring warm controls only, and confirm winners cold (gate boots or a cold bracket). The tier for `tp2-r77-20261207` is `~/.cache/ds4-warm-bracket/f66221cff75204ef`.
  - **Plateau rule met for exact kernel levers** (next item < 0.3 ms C1 and < 1 ms C6): C6 ~1.9 ms traced left, C1 ~0.3 ms in ≤ 0.1 ms items. C1 is host-bound (2.2–2.6 ms host on the path).
  - **Next (ranked):**
    1. ~~`WW_FAST_ATTN_V3` above a row threshold (v2 below)~~: **done in r79** (16 rows: C6 −0.41 ms warm / −0.49 cold, 25k +1.2 %, C1 unchanged; promoted);
    2. launch removal at C1 (graphs / device-side hops);
    3. a multi-side gate policy between `fixed:0.5` and `fixed:0.55` (XP `0.55` gave C6 −3.7 % per committed token but 25k −0.7 %), replayed at the r77 step first;
    4. a C6 d+f+f metric in `warm_bracket.py`'s verdict (`forward_ms` alone hid `HEAD_TOKEN_TILES=8`'s drafter gain).
  - Measured and not adopted: dense grouped launches (flat), expert / drafter epilogue fusion as built (C6 +1.4 ms, draft +0.18 ms: the last-arrival reduction costs more than the launches it saves), `WW_INDEX_SCORE_EPILOGUE=3` (not run).
- **After r76 (2026-12-07, image `tp2-r76-20261207` + gate policy X2 + `WW_CUBLAS_WORKSPACE_MIB=8` live):** C1 404k **328.0 tok/s (18.86 ms per step, 6.19 tokens per step)**, 21 % ahead of vLLM's 272. C6 404k `forward_ms` 40.7 (514 tok/s, ±8 %). 25k C6 732. The HC side dense contexts are created at boot: no in-step meminfo overestimate left (was 62 MiB), and cuBLAS's untracked pools dropped 130 → 2 MiB per GPU. [r76 report](benchmarks/reports/r76-gate-policy-contexts-20261207.md)
- **After r75 (2026-12-07, seven kernel levers + one-tile verification live on `tp2-r75-20261207`):** C1 404k **324.6 tok/s (19.52 ms per step)**, 19 % ahead of vLLM's 272. C6 404k `forward_ms` **41.3** (510 tok/s, ±8 %), above vLLM's 375–430. 25k C6 727. [r75 report](benchmarks/reports/r75-kernel-levers-20261207.md)
  - **Kernel roofline plan ([docs/kernel-roofline-r73-2026-12-07.md](docs/kernel-roofline-r73-2026-12-07.md)) items resolved in r75:** 1 (R3-2 re-screen: `UPTO=48`), 2 (`expand_prepare` load hoisting), 3 (attention core stage A), 4 (weight-stationary `stable_dot` + `route_topk` registers), 5 (indexer top-k batch + radix), 6 (expert grid fit), plus q/kv prep fusion and batched split argmax. All bit-exact; identity tests now pass on the GPU (two test defects fixed: a 1-byte-misaligned cache case that faulted v1 itself, and a non-injective ring slot map).
  - **Plateau:** C1 has ~1.6 ms (untraced) of exact kernel headroom left, about equal to host on the path (1.5–1.9 ms traced), so it is close to the roofline's ~18 ms floor; below it only launch removal (graphs / device-side hops, L7) helps. C6 has ~4.5 ms left (~37 ms floor).
  - **Next kernel candidates (ranked, C6 traced ms left):**
    1. attention head-group sharing: one CTA per (key tile, row) for all 4 groups; ncu shows qk/pv at 8–9 % issue with 100+ MB of L2 per launch; ~0.8 / C1 0.3;
    2. owner dense grouped launch: `wq_a` + `wkv` (+ index `wq_b`), `prepare` folded; ~1.0 / 0.3;
    3. C6 head `TokenTiles = 8` (ncu: the head re-reads its 341 MB weight 3.6×); 0.75;
    4. indexer scorer quad-relay epilogue; ~0.6;
    5. select: ~~one group per layer~~ (r76: `WW_INDEX_SELECT_BATCH_MIB=256` flat even when served from the arena; the C6 select family is 0.54 → 0.50 ms, the family itself is ~0.5 ms), scorer-fused threshold; ≤ 0.5;
    6. drafter experts grouped + expert epilogue fusion; ~1.0;
    7. the WS `stable_dot` R/TB sweep (router 15.4 µs against the design's ≤ 12; the C1 HC launch moved onto the path, +0.14 ms); 0.4.
  - **Tooling:** ncu on this engine works only with a one-pass metric set (multi-pass replay cannot back up ~95 GiB per GPU + pinned host pools); `results/agents/r75-20261207/ncu.yml` + `ncushim.c` window profiling with `cuProfilerStart/Stop`. The C1 light captures often leave much of the path unresolved (GCC 6.9 ms, GX1C 17.4 ms): the idle ledger needs a look.
- **After r73 (2026-12-07, meminfo cache mode 2 + lite acquisition + upload stream live):** C1 404k **282.0 tok/s (22.48 ms per step)**, 0.8 ms ahead of vLLM's 272 (23.3 ms). C6 404k `forward_ms` 52.2 (421 tok/s, ±8 %), inside vLLM's 375–430. 25k C6 579. Next on the C6 path: owner router/shared/staging (4.5 ms, now exposed), expert pass 20.2 ms, attention + indexer 13.0 ms. [r73 report](benchmarks/reports/r73-host-upload-argmax-20261207.md)
- **After r71 (2026-12-06, hop fusion collect live):** C1 404k **275.2 tok/s (23.03 ms per step), ahead of vLLM's 272 (23.3 ms)** by 0.27 ms. C6 404k `forward_ms` 53.8 (413 tok/s, ±8 %), inside vLLM's 375–430. 25k C6 581.9. [r71 report](benchmarks/reports/r71-collect-rows-20261206.md)
- **After r70 (2026-12-06, hop fusion + HC side stream + prompt buffer release live):** C1 404k 267.1 tok/s (23.74 ms per step) against vLLM's 272 (23.3 ms): the gap is 0.44 ms. C6 404k 404.9 tok/s (`forward_ms` ~55.0), inside vLLM's 375–430. 25k C6 571.5. [r70 report](benchmarks/reports/r70-c1-levers-20261206.md)
- **After r69 (2026-12-06, early staging + fetch split live):** C6 404k coding 360 tok/s (`forward_ms` ~60.3) against vLLM's 375–430 (+4 to +19 %); C1 404k 241.6 against vLLM 272 (+13 %); 25k C6 548. [r69 report](benchmarks/reports/r69-early-staging-fetch-split-20261206.md)
- **What remains of the gap (after E3, re-measured 2026-12-05 night):** coding ~348 tok/s against vLLM's 375–430 (+8 to +23 %; vLLM climbs within a session); the step is ~62 ms host forward + ~7 ms drafter + 1.8 ms finish. C1 404k: native ~222 against vLLM 272 (+22 %). 25k C1: native leads by 40 %. **Before E3:** coding ~313 tok/s against vLLM's 430 (+37 %). The step is ~70.5 ms host forward + 7.7 ms drafter at 404k, against 64–71 ms per vLLM step. The next lever is step 4: two-home decode, overlapping the owner-only attention phase, estimated 10–14 ms. Step 5 (graphs) comes after it.

Status: open. Research note: [closing the remaining gaps to vLLM](docs/research-vllm-gap-2026-12-05.md). **Update 2026-12-05: step 1 found a larger gap on the production 404k coding fixture (vLLM +55%); the essay-only picture below predates it.** Native now leads vLLM on cold prefill (7–81%), warm code-edit decode (9–22%), cache-hit TTFT, 100k essay decode and the 400k prime. The one regime where vLLM still leads is six-client decode at ~400k tokens per session on the prose essay fixture (native 166–200 vs vLLM 188–207 tok/s, both ±8% wave to wave), plus a 2.31 s versus 0.28 s first-token delay on the first single-client wave after other work. Profiles (rounds 32–42) show that regime is latency-bound: the code-tuned drafter lands 0.77 tokens per round on prose, the step carries a third of the rows, each GPU is busy 35–42%, one GPU works alone 42–59% of the window (owner/peer alternation), prose routing misses the code-tuned hot set (~14%), and launch latency plus host code take ~2.6 s of 12 GPU-seconds. Already ruled out there: allocator-call reduction (five forms), CPU experts, lookahead prefetch, tensor-parallel decode attention, two-home decode as built, async transients (unsafe), the stream-wide slot fence.

In order:

1. **Measured 2026-12-05: vLLM leads the production workload by 55%.** Native vs the vLLM recipe on the 404k *coding* fixture (`tools/long_decode.py --histories ... --clients 6 --output 768 --rounds 6`, identical token sequences, alternating native A1 / vLLM / native A2 in one session, 600 W, fresh prefix tiers): median upstream tok/s **native 275.6 / 278.9 against vLLM 430.4** (+55%; whole-wave +48%). Both engines commit about the same tokens per step (native ~4.6 per sequence per pass, vLLM ~4.8), and native accepts more per step on code (4.12 against DSpark 3.78). The gap is **step time at six rows × 404k context: 99–102 ms per native target pass against 64–71 ms per vLLM step**. Native still primes 2.2× faster (213–215 s against 472.5 s; vLLM prefills the six prompts one after another). Essay fixture (WAVES=3): native 176.9 / 171.4 against vLLM 171.0, so parity this session. The released drafter (`WW_DRAFTER=released`) measured 182.9 but changed acceptance by only 0.01–0.02 tokens per round, because the 0.4 confidence gate limits prose proposals to ~1.15 per round for either drafter. **Implications:** the step-time work (steps 3–5 below, re-ranked after the profile) is no longer optional; it targets the native step at 404k × 6 on the production workload. The drafter policy (step 6) drops in priority: acceptance is not the coding gap, and on prose the gate, not the weights, limits drafting. [Report](benchmarks/reports/vllm-gap-coding-20261205.md)
   **Profiled 2026-12-05 (nsys, CUDA + NVTX, `latest`): the step is host-bound, not kernel-bound.** Light-trace 404k coding step 116.9 ms (98–107 untraced): both GPUs idle 56.3 ms, one GPU alone 42.7, both busy 17.9; kernels 78.4 GPU-ms (25k: 71.4), so context adds only ~7 GPU-ms (indexer scoring 0.6 → 3.4 ms, top-k +0.9). The biggest block is per-layer expert acquisition on the host while both GPUs wait (`res_acquire` 1.08 ms per layer, 43.3 ms per step; 25k 25.1): **852 `cudaFree` per step** (14.2 ms, 25k: 485) as `capacity()` reclaims pooled transients that the next layer's attention re-allocates (490 `cudaMalloc`), plus ~12.7 ms of per-free event bookkeeping and 12.0 ms host code. Attention runs owner-only (27.4 ms wall per step). Expert fetches are 29.9 per 404k step (0.75 per layer; 25k 4.5), mostly overlapped. The drafter takes 7–9 ms per step on the host clock against 0.7 ms of kernels. The 25k step is ~85 ms with ~63 rows, not ~40 ms. Host CPU sampling was not permitted (`perf_event_paranoid=4`). Ranked levers: arena/no decode reclaim 15–22 ms, overlap owner-only attention 10–14, `res_acquire` host code 5–8, drafter host time 3–6, full-step graphs after those 5–10, fetch balance 2–4, indexer ≤3. **Probed 2026-12-05** (sizing plus flag A/B/A): see step 3. [Profile](benchmarks/reports/profile-coding-404k-20261205.md)
2. **Done 2026-12-05: decode warm-up at boot** (`WW_WARMUP_DECODE=1`, default in Compose; boot +4.9 s, outputs identical, first-wave gain within noise). Original plan: (~0.5 day, lossless). `WW_WARMUP` runs one prefill-shaped prompt only; add a short decode (1, 4 and 6 rows, drafter on) so the first request after a boot does not pay first-shape costs. Gate: first-wave TTFT, bit-identical outputs.
3. **Stop the decode reclaim/re-allocate churn** (1–3 days, lossless). New from the profile: at 404k each layer's `capacity()` frees ~21 pooled transients (852 `cudaFree` per step, all inside both-GPUs-idle windows) and attention re-allocates ~12 of them. A decode transient arena that the expert cache cannot reclaim (the graph design's stage A), or decode-time `capacity()` that evicts LFU slots instead, removes that churn. Expected 15–22 ms per 404k step (+18–28%), 8–12 ms at 25k. Five allocator-only cuts were flat on essays in rounds 34–36 under a different bottleneck mix; size the arena first and check that misses (now 29.9 per step) do not rise enough to cancel it.
   **First experiments 2026-12-05 (`latest`, production settings, 18 boots, two A/B/A sessions):** `WW_ALLOC_TRACE=1` counts **704 fresh transient allocations per 404k coding step** (17.6 per layer; 181 at 25k), ≤ 6.0 GiB per step by count × site maximum. About 85% are ≤ 10.5 MiB; the bytes are in the indexer selection (46 MiB), step-level scheduler (41 MiB, 148 MiB at 25k), drafter (21 MiB) and attention projection (10.5 MiB, 38 MiB at 25k) buffers. Estimated arena ~0.5–1.5 GiB per GPU; peak live bytes still to be measured on the branch with a pool high-water counter. Flags (coding median upstream against neighbouring controls 275.2–282.1, 25k C6 against 532.1–537.4): `WW_RECLAIM_MIN_MIB=64` −12 to −14% and `=256` −45% (rejected: the kept transients evict experts); `WW_POOL_CLASSES=1` / `=2` flat on coding, −2 to −4% at 25k (rejected). **`WW_LAZY_CAPACITY=1` +5.5 to +8.5% in 3/3 brackets (299.8 / 299.4 / 297.7) and +4.1 to +5.9% at 25k**, with hash-identical outputs, host forward time 80.5 → 74.2 ms per step and allocations 704 → 456 per step. However, free VRAM in the 25k phase fell to 18–94 MiB in all four lazy boots (controls 162–1,008). Lazy plus `POOL_CLASSES=2` gave the same coding gain, +2.4 to +3.9% at 25k and 134–446 MiB. **Promotion material on throughput, pending memory gates (400k needle, `mixed.sh`, Pi replay and cold burst, 400k essay A/B/A); orchestrator to decide.** The arena remains the main lever: lazy takes ~6 of the estimated 15–22 ms, and the remaining 456 allocations per step come from the 0.75 misses per layer that still run `capacity()`. [Report](benchmarks/reports/alloc-flags-coding-20261205.md)
   **Arena A/B and lazy gates 2026-12-05.**
   - **Decode arena (`WW_DECODE_ARENA`, branch `experiment/decode-arena` at `d5617b1`, image `decode-arena-20261205`): not promoted.** The two-GPU peer-side-stream regression passed. The A/B/A ran against controls on the same image (C, arena 512 MiB, C, 1024 MiB, arena + lazy, C, then `latest`).
     - Outputs were hash-identical in every arm, with 0 fallbacks and no errors.
     - 512 MiB: coding +8.8 / +12.7% (controls 214.0 / 206.7 / 224.6, a noisy band), but 25k C6 −12 to −14% and 25k expert fills per token 3.2×.
     - 1024 MiB: coding −2 / −10%, 25k −8%, coding fills 1.5–1.75×.
     - Arena + lazy: 25k +10%, coding inside the noise; not separable from lazy alone.
     - The arena sits at its cap in every boot and grows and evicts ~45 buffers per 404k step (9 at 1 GiB), so it never settles.
     - The branch base (`main` with the batched slot fence) costs −23% against `latest` on this fixture (278.2 in the same session; host draft time 17–19 ms against 7.9 per step).
     - Next for the arena: rebuild on a fence-free line, bucket classes by row count or session, and measure live bytes per layer before choosing a cap.
     - [Report](benchmarks/reports/arena-ab-20261205.md)
   - **`WW_LAZY_CAPACITY=1` on `latest` passed every promotion gate.** Cold 400k needles 5/5. `mixed.sh` had no errors, its outputs equal a repeat control, and the 400k wave was +4 to +7%. The 400k essay A/B/A was +7.0 / +10.3% with all waves equal to a control. The essay → 6 × 100k check was clean. No OOM failure, core or Xid in eight boots; minimum free 144–156 MiB in both essay arms.
     - **Recommended for promotion on the current production image** (`tp2-peer-cache-fence-20261204` = `latest`): add `WW_LAZY_CAPACITY` (default 1) to `deploy/profiles/tp2-prefill.yml`, `"1"` to the model-cli template and `production.env`. Not applied; orchestrator to decide. [Gates report](benchmarks/reports/lazy-capacity-gates-20261205.md)
   - The session's one fault (arena image, flag off, cold coding prime) produced the first GPU core of the prompt-path Xid. It is a 64-head LSE stride on a 32-head workspace in `native/flash_mla.cu`; see item 2.
   - **Candidate r68 (2026-12-05):**
     - `WW_FREE_BATCH=1` (one all-stream fence per reclaim, the `res_acquire` lever) promoted, +4 to +5 % on coding.
     - `WW_SLOT_TABLE_BATCH=1` flat, not promoted.
     - Step 3 status: lazy capacity and the batched fence are in production; the arena needs a rebuild (row-bucketed classes, live bytes per layer) before another test.
     - [Report](benchmarks/reports/candidate-r68-flags-20261205.md)
4. **Two-home decode** (multi-day). `WW_HOMES=2` is exact but lost 11–13% because one host thread issues ~100 kernels per layer per GPU; with per-home graph replay (or a host thread per home) the owner-only phases of the two homes overlap. The profile puts the owner-only attention phase at 27.4 ms per 404k step; expected 10–14 ms. **The routing-free attention + dense segment (stages B–C of the graph design) is the part worth building regardless, because two-home decode needs it.** Needs step 3 first: the single host thread is the bottleneck today.
5. **Full-step CUDA graphs for the resident decode path, bucketed by row count** (high risk). Capture-stream plumbing exists (`ds_stream()`, round 38); MoE-group graphs were flat at 25k. Each layer still has a route read-back and 0.75 expert misses at 404k. A step-level miss fallback replays ≈0 % of prose steps; the prototype's segment saves 0–2 % (≤3–4 % at best); 10–20 % needs in-graph or per-layer miss handling; realistic effort for a full-step graph 4–8 weeks; gate on misses per step measured on the coding fixture (29.9 per 404k step, 4.5 at 25k, 2026-12-05). After steps 3–4 the remaining launch latency, host code and event calls are worth ~5–10 ms per 404k step. Capturing the routing-free drafter loop (7–9 ms host time per step against 0.7 ms of kernels) is a smaller, separate win.
6. **Drafter host time (2026-12-05):** `WW_DRAFT_BATCH_SELECT=1` flat (−0.15 ms `draft_ms`); `WW_PIN_DRAFTS=owner` rejected (the 4.8 GiB pinned on device 1 raised target uploads +52 %, coding −3.5 %). **Session-aware drafter policy** (1–2 days) only if item 1 shows acceptance is the bulk of the essay gap: the drafter's 384 experts (~4.8 GiB) are not pinned in production (`WW_HOT_PIN` pins backbone experts only); the LFU holds them on the drafting GPU and they miss ~1.3 times per 404k step ([drafter host time](docs/drafter-host-time-2026-12-05.md)), and expert-cache room is worth 7–10% in this regime, so two resident drafters need a shared layout. Lowest: acceptance is not the coding gap.

Measurement rules: ≥3 waves per arm, alternate arms within one session, 600 W per GPU and a fixed CPU cap, fresh isolated prefix tier per arm, prime seconds reported separately from decode; a candidate must hold the 25k C6 result, pass the 400k needle gate and not reduce expert-cache room.

## 1a. Prefill round: the six-client cold prime (profiled 2026-12-08, r78)

Production r77 primes six 404k prompts in ~204 s (`six_streams.py` seconds; the harness `prime_wall_s` adds ~6 s of
client start-up). Profile: [r78 report](benchmarks/reports/r78-quality-prefill-20261208.md) §5–6 and
[docs/prefill-profile-2026-12-08.md](docs/prefill-profile-2026-12-08.md). The prompts advance in strict round robin
(one 12,288-row chunk per session per step); over the prime both GPUs compute ~95 s, the owner alone ~50 s, the peer
alone ~26 s, neither ~34 s (28 s of it exposed copies). Measured vLLM on the same six cold prompts (fresh boot): serial prefill, last first token 452.5 s (first run) / 238.1 s (second), mean TTFT 264.7 / 161.2 s, against native 204.4 / 204.2 s. Native already wins the cold prime wall; vLLM's steady-state prompt rate (~13.3k tok/s) is ~12 % above native's 11.8k, and its FCFS order wins the mean TTFT.

Ranked levers (expected seconds on the prime; measure each with `six_cold.py` / the prime + `nsys_prefill.py`):

1. **Hide the exposed P2P copies (−12 to −17 s, lossless).** Slice the per-layer x broadcast to the peer (one
   125.8 MB copy, 39 ms per chunk with no kernel running) so the peer's expert groups start on the first slice;
   overlap the layer-20 hand-off / hand-back (21 ms per chunk); move the 25 MB copies off GPU 0's legacy stream
   (8 ms); start the owner tail on the first collect slices.
2. **Cross-session chunk interleave (−20 to −35 s, bound −58 s).** Run two prompts' chunks per step on two lanes so
   each GPU fills its idle windows with the other session's work. Different sessions share no compressor state (the
   same-prompt `WW_PIPELINE_PREFILL` diverged at layer 3 in 2026-11-30 and gained nothing then). Needs a second
   chunk working set (~5 GiB) and scheduler work; check VRAM at six 400k prompts.
3. **Rebalance owner-only work (−5 to −10 s).** GPU 0 has 24 s more work than GPU 1 (residual / HC 14 vs 1 s, dense
   halves 17 vs 10, TP reduce 12 vs 7, shared expert 2 vs 0): split the residual / HC rows, move the shared expert to
   the peer. Overlaps with 2.
4. **Prompt indexer kernels (−5 to −8 s).** 25–27 s per GPU on the path, 36 → 243 ms per chunk from 52k to 381k.
5. Smaller items (≤ 3 s each): EP expert balance (peer experts 216 vs 192 ms per chunk), chunk 16384 (8192 → 12288
   measured −4.5 s; needs VRAM / fault qualification), asynchronous prefix-checkpoint stores (2.5 s), launch / host
   gaps (~6 s with neither GPU or a copy busy).
6. **FCFS prompt order** (vLLM's): 0 s wall, mean TTFT 204 → ~120 s, first stream at ~34 s; head-parallel attention
   turns off while a finished session decodes, so measure with long decodes too.

**r80 (2026-12-08): levers 1, 2 and 6 measured on the GPUs, none promoted** ([r80 report](benchmarks/reports/r80-prefill-round-20261208.md)):

- ~~1. Copy hiding~~ (`WW_PREFILL_COPY_HIDE=1`, lossless): prime −0.8 s (gate −10), `SLICES=16` +3 s. The exposed P2P
  time drops 32 ms per chunk, but the moved x push collides with the cold-expert H2D ring uploads (+41 ms exposed).
  Retry only with a schedule that keeps the push off the cold ring's PCIe window.
- ~~2. Two prompt lanes~~ (`WW_PROMPT_LANES=2`, stage 1): identical outputs and traces, memcheck clean, no lane kernel
  on stream 0, but pair / serial 0.89–0.98 wall (gate 0.85): one engine thread blocks per lane, lane kernels barely
  overlap, checkpoint chunks do not pair. A stage 2 needs a host thread per lane (or device-side prompt routing) and
  pairable checkpoint chunks; not planned.
- 6. Arrival order (`WW_PROMPT_ORDER=arrival`): mean first token −40 % (121.5 vs 203.5 s), prime +2.0 %, all hashes
  identical, poison clean, but a short request behind a cold 196k prompt waits 12.6 s instead of 2.5 s. **Next:**
  `arrival:N` or a short-prompt bypass, gated on `r80-20261208/mixed_short.py` + the six-client prime together; keep
  early finishers' prefix checkpoints in the RAM tier (wave 1 after an arrival prime restored 3–4 of 6 from disk).
- ~~**New, from r80:** a prompt's first chunk after decode-phase VRAM pressure can fail with HTTP 500 `split project
  layers.0.attn.wq_b.weight: allocated: out of memory`~~ **Closed in r81 (2026-12-08):** dense prefill scratch regrows
  get one evict-and-retry and every error response logs a `request error` line (`/metrics request_errors`,
  `scratch_recoveries`); production `tp2-r81-20261208`. The failure did not reproduce in 7 boots (52 cold 100k needles,
  headroom 256 / 0, the r80 image, a 202 MiB VRAM hog), so the dense retry is verified on the CPU mock only; cold
  C / X / C flat, hashes identical. [r81 report](benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md)
- Racecheck on the full model is not feasible on this host (> 20 min per arm, then 180–200 GB host RSS); a lane or
  kernel race check needs a model-free harness.

**r81 (2026-12-08): arrival order v2 measured, not promoted** ([r81 report](benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md) §5):
`WW_PROMPT_ORDER=arrival:short=16384` (+ pending pins) gives prime +0.7 %, mean first token −41 %, the starvation
probe fixed (short TTFT 0.66–1.37 s vs rr 2.43–3.24), agents-probe median short TTFT −55 to −65 % and the cold 404k
prompt −22 %; but (a) the first C6 wave after an arrival-ordered cold wave is −19 % (6 of 12 restores from disk; the
`last_compute` pins displace the final checkpoints identical re-sends need; pins off: −9 %), and (b) an agent turn
with more than 16,384 tokens left after its restore (a restored turn leaves up to 12,287 + its new tokens) is "long"
and waits behind a cold prompt: 29 / 37 s vs rr ≤ 10 s. **Next (worth one short round before the vLLM comparison):**
arrival v3 = a threshold that covers restored agent turns (`short=32768` or remaining against the previous turn) and
a pin policy that keeps final checkpoints (or pins off); same bracket, agents probe seed 730011 as the tail gate.

~~Prefill list status after r81~~ (superseded by r82 below).

**r82 (2026-12-08): prefill list closed** ([r82 report](benchmarks/reports/r82-prefill-kernels-20261208.md)). Cold
six-client prime **182.6 s** (r81: 204–205 s), single prompt 505k 39.5–41.6 s (46–48), every hash identical, decode
flat; production `tp2-r82-20261208`.

- Landed (default on): ~~4. prompt indexer kernels~~ `WW_PROMPT_INDEX_V2=1` (mode 8; alone −17 to −20 s, indexer
  147 / 157 → 48 / 55 ms per chunk per GPU at ~210k); ~~3. owner-only work~~ `WW_PROMPT_PEER_WORK=1` (−1.0 to −2.0 s;
  the shared expert / residual / HC projection stay on the owner, see the rebalance note §2); ~~5. async prefix
  stores~~ `WW_PREFIX_STORE_ASYNC=1` (−1.3 to −2.2 s, store gaps 2.7 → 1.0 s); ~~Engram `wkv` TP return~~
  `WW_ENGRAM_RETURN_SLICED=1` (−1.2 to −2.1 s).
- Rejected with records: ~~1. copy hiding~~ (r80), ~~2. two prompt lanes~~ (r80), ~~5. chunk 16384~~ (r82: prime
  +3 to +4 s, C6 / C1 / needle outputs change, kernel-scratch OOM in the 25k phase; no Xid), ~~6. arrival order~~ v1
  (r80), v2 (r81), v3 `short=32768` (r82: TTFT −41 %, starvation and the agents tail fixed, but the first C6 wave
  after a cold burst −5 % pins off / −16 % pins on, essays' last client +9 s). `arrival:short=32768` +
  `WW_PREFIX_PENDING_PIN=0` is the opt-in for TTFT-sensitive interactive use.
- Optional follow-ups (not needed before the final vLLM comparison): arrival v3a re-measured on the r82 env
  (`WW_PREFIX_STORE_ASYNC=1` lifted rr's first C6 wave by 6 %) or with a larger `WW_PREFIX_RAM_MIB`; the Engram
  early issue (rebalance note §4.4, ~−1 s); EP expert balance (~1–2 s).

~~Also from r78: `WW_CUBLAS_WORKSPACE_MIB=8` (r76) is not bit-exact.~~ **Closed in r79 (2026-12-08): 32 MiB is
production**, so the outputs are r68c's again. Cold bracket 8 / 32 / 8 (`abxn`): all hashes identical, 100k needle =
r68c under 32, prime / C1 / C6 / 25k flat or better, +48 MiB tracked per GPU. The 100k needle hash is now an identity
gate (`tools/needle_hash.py`, warm phase `needle`, cold kind `abxn` + `check.py`).
[r79 report](benchmarks/reports/r79-exactness-v3-20261208.md)

## 2. Done 2026-12-05: prompt-path fault root-caused and fixed (FlashInfer LSE stride); stream-wide slot fence dropped from `main`

**Fixed and promoted 2026-12-05 11:04 PST.** The cause was the 32-head (head-parallel) FlashInfer prompt launch, which wrote its LSE with a row stride of 64 into a `rows × 32` slice. The LSE values of rows 128–255 overwrote the window indices that the same launch reads. A positive value read as an index faulted (Xid 31/13); a negative one silently masked a window key.

The fix (`191959e`, branch `fix/flash-mla-lse-stride`) passes the head count as `stride_out_lse` and adds a launch guard. Validation:

- the model-free canary fails on the old code and passes on the fix;
- 17 of 17 cold coding primes on the fixed image were clean and hash-identical;
- 25k C6, cold 196k and coding decode are bit-identical to `latest` at equal speed;
- needles: 400k 5/5, 100k 5/5 with 2,000 tokens.

Production ran `ds4-flash-rs:tp2-r68-lse-fix-20261205` from 11:04 PST; since 14:33 PST it runs `ds4-flash-rs:tp2-r68b-20261205` (= `latest`, the same fix plus the qualified candidate r68 flags, item 1). `main` merged `prod/drop-slot-fence` and the fix, so the stream-wide slot fence is gone from `main`.

Fault-rate note: all 42 cold coding primes recorded on 2026-12-05 on images with the bug had 3 faults (about 1 in 14), not "3 in 15". The prime loop alone is therefore weak evidence; the core, the source arithmetic and the canary are the proof.

[Validation report](benchmarks/reports/lse-stride-fix-validation-20261205.md) · [Fix doc](docs/flash-mla-lse-stride-fix-2026-12-05.md)

Remaining, low priority: the lifetime hazards listed in (3) of the old "Next" below. They could not produce this fault but are still real. The investigation record follows unchanged.

The 2026-12-04 matched-benchmark attempt faulted on the first six-client R67 warm-up wave: the worker reported `Could not retire peer work (700)` and GPU 2 logged Xid 31 `FAULT_PDE ACCESS_TYPE_VIRT_READ`, with at least 10,697 MiB free per GPU. Round 47 recorded a similar peer-retirement error near the memory floor; neither fault's allocation has been identified. [Archived attempt and telemetry](benchmarks/results/agents/round67-vllm-attempt-20261204/) · [Round 47 fault record](benchmarks/reports/prefix-wait-round47.md)

The source audit closed two scratch-lifetime gaps (physical plain frees join registered streams across both GPUs; the Rust scratch cache records the retirement generation), and a stream-fenced async expert-slot retirement was built and benchmarked. The fence passed the cold 400k needle gate and completed six-client 400k runs, but **the evening run of the same fenced source (`main` at `0615863`, image `ds4-flash-rs:slot-pool-nodeps-20261204` with its flag at the default) reproduced the fault**: `stream-fence failure, error 700` and Xid 31 on GPU 2 about 170 s into a cold six-client 400k prime, with at least 894 MiB free. The slot fence therefore does not fix the fault, and the earlier passes were not evidence that it did. All three faults recorded on 2026-12-04 occurred during prompt processing (six-client 25k edit wave, single 400k needle prefill, six-client 400k prime), none during pure decode. [Fence fault reproduction and pool-dependency results](benchmarks/reports/slot-pool-internal-deps-20261204.md) · [Xid lifetime fix and validation](benchmarks/reports/xid-scratch-cache-20261204.md) · [Peer lifetime follow-up](benchmarks/reports/peer-lifetime-round67-followup-20261204.md)

The fence's decode collapse is explained: it frees evicted slots on a retire stream that waits on both GPUs' streams, and the pool's internal-dependency reuse makes the next slot allocation on the compute stream wait for that free, so the GPUs run in lock-step whenever rank shards are replaced by full slots after a long prime. Disabling that pool policy (`WW_SLOT_POOL_INTERNAL_DEPS=0`, default unchanged) restored decode rounds 1 to 3 to `latest` level (273 / 262 vs 273 / 284 tok/s) but the pool then grew to the 1 GiB headroom floor and the ~118 tok/s plateau returned from round 4 (median 203.4 vs 279.0 on `latest`); cold prime and warm repeat matched `latest` within 1%. A stream-wide fence is slow under either pool policy. Not promoted; `latest` (`dc75087`, `sha256:e5e1c374…`) and the production template are unchanged. Note that `main` has carried the unpromoted batched fence since `71ea4bd`, so a build from `main` is not the production image. Earlier scratch-gate and preflight candidates (v5 to v8) were also rejected for performance; see the [exact-`latest` allocation report](benchmarks/reports/minimal-slot-fence-vs-latest-20261204.md) and the [full Rust-vLLM report](benchmarks/reports/full-native-vs-vllm-20261204.md).

The release trace (`native/release_trace.cuh`, `WW_RELEASE_TRACE=1`, dumped on any fatal CUDA error; `tools/match_release_trace.py`) caught the fault once on 2026-12-04 at 21:15:09 PST: **the faulting address was never device memory the engine allocated** (every native allocation since process start was in the ring), it lies far above all device pointers where the process map holds pinned host memory and the checkpoint `mmap`s, and pool trims had released nothing. So the Xid is not an evicted expert slot or scratch buffer read after free; the leading candidate is a kernel on the peer GPU reading a host address that is not GPU-mapped (released pinned memory, a pageable checkpoint page, or a stale pointer from a descriptor). Sixteen further primes on the image with pinned-host, Rust-allocation and process-map coverage did not fault (2 faults in 18 primes today on this protocol). [Release trace report](benchmarks/reports/release-trace-20261204.md)

**Loop paused 2026-12-05:** the v2 trace image (`release-trace-v2-20261204`) completed 25 cold six-client 400k primes without a fault (9 more on 2026-12-04/05), against 2 faults in 3 primes for non-v2 runs on the same protocol (about 5% probability by chance at a 1-in-9 rate). The leading explanation is that the v2 image's Rust-side traced wrappers change allocation timing and hide the race. This is unproven. [v4 follow-up](benchmarks/reports/release-trace-20261204.md#v4-follow-up-25-fault-free-primes-on-the-v2-image-2026-12-0405)

**Second catch 2026-12-05, with the faulting process map:** the cold six-client 404k **coding** prime (`six_streams.py --seed 26611502719397 --input 404000 --output 128`) faults faster than the essay prime (2 in 4 primes: `latest` at ~40 s on device 0, and attempt 3 on the native-only trace image `release-trace-native-20261205` at 115.5 s on device 1). The dump shows that **the address (`0x786f_95913000`) was outside every mapping of the faulting process**: 109.6 GiB above `ld.so`, 547 GiB above the device region, never allocated or released through any traced path. The process had freed no pinned host memory at all (49 `host_alloc`, 0 `host_free`). So the fault is a bad pointer value (an out-of-range index or descriptor entry, or a stale loaded pointer), not a use-after-free of a slot, scratch, pinned slab or checkpoint page. That is why no lifetime fence has helped. It hits both the owner and the peer. [Coding-prime catch](benchmarks/reports/release-trace-coding-20261205.md)

**Core-dump loop 2026-12-05: eight clean primes, no core.** The same image and coding prime with GPU core dumps enabled (`CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1` plus `CUDA_COREDUMP_GENERATION_FLAGS`, since this driver has no lightweight variable) completed 8 of 8 primes without a fault, with identical outputs. The coding rate is now 2 in 12, not ~50%. A deliberate out-of-range read confirmed that the setup writes a usable core (`cuda-gdb` `target cudacore` names kernel, line and PC), and that without coredump mode such a read gives exactly the production Xid 31 `FAULT_PDE ACCESS_TYPE_VIRT_READ` signature. `skip_abort` hides the error from the application, so leave it out. [Core-dump follow-up](benchmarks/reports/release-trace-core-20261205.md)

**Core caught 2026-12-05 06:44 PST: the kernel is `sparse_mla_prefill_mg_kernel<DSV4, BF16, 32, 64, 2>`, which reads LSE floats as window indices.** The first control boot of the arena A/B (arena image `d5617b1`, arena off, core dumps without `skip_abort`) faulted 130 s into the cold coding prime (`Xid 13` MMU fault on host GPU 1, count 11 → 17). `cuda-gdb` on the 25 MB core shows:

- The faulting instruction is `LDG.E [R110+0x1c0]`, the rope prefetch of a gathered window entry, in the 32-head (head-parallel) window launch from `native/flash_mla.cu`.
- The index row that the warps were reading (block 16, `ti = 1`) held FP32 values (5.74, 6.79, 0.98, …).
- **Cause:** `launch_heads<NUM_HEADS>` passes `stride_out_lse = 64` to both `launch_prefill_mg` and `launch_prefill_mg_dual`, while `FlashWorkspace` sizes `lse` for `heads = 32`. The LSE writes of rows 128–255 therefore land in `swa_ids` rows 0–63 (and, for the dual launch, the same slice) while those rows are still being read in the same launch. A positive float read as an index lands ~550–600 GiB past the page buffer, the same distance as the never-mapped catches. A negative one silently masks a window entry.
- **Fix (applied 2026-12-05, `191959e`, see the top of this item):** pass `NUM_HEADS` as the LSE stride in both launches (or size `lse` for 64 heads). Then add a model-free canary test on the 32-head launch and repeat cold coding primes to confirm.

This explains why no lifetime fence helped, why the fault is prompt-only, why it hits both GPUs, and why the timing-changing trace wrappers hid it. [Analysis](benchmarks/reports/release-trace-core-20261205.md#catch-on-2026-12-05-0644-pst-sparse_mla_prefill_mg_kernel-read-window-indices-that-held-lse-floats)

Next (as written before the fix; (1), (2) and (4) are done or superseded): (1) rerun `benchmarks/results/agents/release-trace-core-20261205/run-attempts.sh` (core-dump compose without `skip_abort`) for about 17 primes, or add a per-stream ring of recent kernel launches (name and pointer arguments) to the release trace dump, then open any core with `cuda-gdb -batch -ex 'target cudacore <core>'` to name the faulting kernel and PC. (2) Then bounds-check that kernel's index and descriptor inputs behind a flag (candidates on both GPUs: `recipe_rows` `route.token`, `Job`/`RoutedRow` `expert` pointers and counts from `pd_scatter`/`pd_pad`, index top-k picks feeding KV gathers, `gather_embed` token ids). (3) The pressure path in `src/moe/scratch_preflight.rs` (raw `cudaFree` of an evicted slot) and the equal-size direct slot reuse (`reuse = Some(old)` in `src/moe.rs`) remain lifetime hazards, but they cannot produce this fault. (4) The stream-wide slot fence on `main` does not address the fault and costs decode, so drop it or replace it with per-slot reader events. Stop on any new CUDA error or Xid.

## 3. Completed: matched Round 67 versus vLLM coding benchmark

Completed 2026-12-04. Five-leg same-session medians (upstream / whole-wave tok/s): native A1 591.0 / 580.2, vLLM CPU experts on-A 497.0 / 482.4, off 473.7 / 459.0, on-B 512.0 / 500.1, native A2 590.6 / 578.1. Native was 17.1% / 17.9% faster than the mean of vLLM-on controls. All 36 responses per leg included the requested function and 1,500 output tokens. Native hashes were stable; vLLM hashes varied across identical prompts at temperature zero. Power caps were 600 W/GPU and 180 W CPU. No post-fix Xid or restart occurred. Full raw data, settings, comparison method and limits: [peer lifetime follow-up report](benchmarks/reports/peer-lifetime-round67-followup-20261204.md).

## 4. Measure stalls while the user can read the answer

Status: partially complete. With five simultaneous cold prompts, Round 58 cut the warm edit’s median longest reasoning pause from 6.44 s to 1.31 s. Its first visible answer text arrived at 17.080 / 17.066 / 17.084 s with the scheduler off / on / off. In all 27 loaded runs, the cold requests finished before the warm edit emitted any visible text. [Round 58 phase measurements](benchmarks/reports/mixed-prefill-round58.md#reasoning-and-visible-answer-timing) · [DGX Pi metrics](https://github.com/tobi/dgx-station-autoresearch/blob/fe3c0b7d625ab0025fafd5605436370d9e29d5f4/benchmarks/pi-coding-bench/src/metrics.ts)

Round 60 released cold peers at the warm edit’s 32nd visible delta. Median longest pauses on native SSE fell from about 3.88 s to 1.31 s with three peers and from 6.45 s to 1.32 s with five. All three three-peer triplicates passed. At five peers, last cold completion took 5.09–5.67% longer across all three triplicates, exceeding the 3% allowance. The operator chose the Round 60 profile with that measured cost. [Round 60 native results and Pi fixture audit](benchmarks/reports/visible-answer-round60.md) · [Production decision](benchmarks/reports/round60-production-profile.md)

Round 65 found an earlier memory-floor crossing during Pi request five. Three successful GPU 2 attention allocations consumed 895 MiB, and GPU 1 briefly had 37.25 MiB free. At 16 GiB of expert-cache headroom, request six completed with zero prefix reuse and up to 6,289.75 MiB of newly allocated large plain scratch live on GPU 1. Round 66 tested this check at the deployed 1 GiB setting. All six replay outputs matched. The candidate also completed the cold six-client burst where the production control crossed the memory floor. Release qualification later stopped at 255.25 MiB free after quality scoring. A separate replay identified unprotected 828.24 MiB MoE kernel-scratch growth. Round 67 applied the reserve to MoE kernel scratch at the same 1 GiB headroom. The 828.24 MiB allocation left 1,031.25 MiB free on GPU 2, and a fresh boot completed all 379 quality and retrieval requests. [Round 67 results](benchmarks/reports/kernel-scratch-round67.md) · [Pi allocation trace](benchmarks/reports/pi-memory-round65.md) · [Round 66 results](benchmarks/reports/plain-scratch-round66.md)

Round 64 grouped the five 64-token prefill tails in one mixed turn. On the five-peer development fixture it preserved the 1.32 s visible pause and brought the last cold completion 0.36–0.38 s closer than the deployed scheduler. Still open: measure the interval from cold clients’ first outputs to final tokens and validate on held-out fixtures. [Scheduler comparison](benchmarks/reports/short-tails-round64.md)

## 5. Check scratch-buffer lifetime across CUDA streams

Status: partially complete. Round 61 checked normal retirement, partial submission and stream teardown; the later source audit and blocked-reader GPU tests validated/fixed plain frees, cache reuse and async expert-slot retirement on relevant streams. Remaining: compare lifetime-model predictions with traces of actual scratch use on main, prompt-staging, peer-transfer and expert-upload streams, including Rust cache query and batch-release paths. The detached slot-fence candidate is not production-qualified because of its long-context decode slowdown. [Round 61 host model and results](benchmarks/reports/scratch-lifetime-round61.md) · [2026-12-04 lifetime report](benchmarks/reports/minimal-slot-fence-vs-latest-20261204.md)

Retest async scratch under memory pressure only after trace comparison. The allocation behind the later virtual-read fault remains unidentified. [Allocator history](benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials) · [Round 48 peer-lifetime investigation](benchmarks/reports/peer-lifetime-round48.md) · [DGX trace-conformance tests](https://github.com/tobi/dgx-station-autoresearch/blob/fe3c0b7d625ab0025fafd5605436370d9e29d5f4/specs/README.md)

## 6. Trace the first numerical difference in cold-prefix reuse

Status: open.

Round 55 identified two shape-sensitive layer-2 BF16 compressor projections. Matching their physical dimensions recovered the greedy file read on one exchange, while all 104 target score vectors still differed. Our path calls `cublasGemmEx` with the default algorithm. The DGX team observed algorithm-selection variation in its own cuBLASLt tuning. [Round 55 numerical experiments](benchmarks/reports/prefill-parity-round55.md) · [DGX GEMM tuning history](https://github.com/tobi/dgx-station-autoresearch/blob/fe3c0b7d625ab0025fafd5605436370d9e29d5f4/docs/knowledge/autoresearch-history.md)

Round 62 found the first remaining difference in padded layer 2 packed values and indices at pair 112 (input rows 224–225). The restored layer 1 window also differed from cold at input 1,670. Trace the inputs and outputs around those rows at several continuation lengths, recording the physical GEMM shapes and selected kernels. Compare the common rows, packed checkpoint bytes and downstream scores against full cold runs. If a difference follows kernel selection, test a producer rule that works before the continuation length is known. Replay both frozen cohorts and measure tool-choice parity and cold latency before considering a checkpoint. [Full-prefix comparison](benchmarks/reports/cold-prefix-rows-round62.md)
