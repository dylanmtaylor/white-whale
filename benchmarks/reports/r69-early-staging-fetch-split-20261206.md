# r69: early route/x staging (N1) and fetch hiding (R4-7), validated and promoted (2026-12-06)

Round 4 items N1 ([design](../../docs/notes/early-staging-2026-12-06.md), `DS4_EARLY_STAGING=1`) and R4-7 ([design](../../docs/notes/fetch-hiding-2026-12-06.md), `DS4_FETCH_SPLIT=1`), plus the GPU identity tests of the head-parallel exactness fix ([R4-6 §8](../../docs/notes/r4-6-c1-headsplit-2026-12-06.md)). Integration branch `candidate/r69` at `9cc88cf` (main + `experiment/early-staging` + `experiment/fetch-hiding` + `experiment/decode-tp-exact`, all default-off). Session 13:45–15:50 PST, GPUs 1 and 2 only, 11 boots.

## Verdict

- **Both flags are promoted.** Production runs `ds4-flash-rs:tp2-r69-20261206` (= `tp2-r69-cand-20261206`, `sha256:d0172624…`, revision `9cc88cf`) with r68d's env plus `DS4_EARLY_STAGING=1 DS4_FETCH_SPLIT=1`.
- **Both flags together (X3) against the two controls (CA / CB):**

  | Fixture | CA | CB | X3 | Change |
  |---|---:|---:|---:|---|
  | C6 404k `forward_ms` | 66.55 | 66.24 | **60.30** | −6.1 ms (−9.2 %) |
  | C6 404k tok/s | 338.4 | 340.2 | **360.2** | +6.2 % |
  | C1 404k tok/s | 227.6 | 227.8 | **241.6** | +6.1 % |
  | C1 step | 27.85 ms | 27.82 ms | **26.24 ms** | −1.6 ms |
  | 25k C6 tok/s | 527.8 | 528.4 | **548.1** | +3.8 % |

  Outputs are identical in every arm and phase. There were no faults and the Xid count stayed at 17.
- **The effects mostly add up.** Early staging is the C1 lever (+4.7 %, C6 forward −1.4 ms). Fetch split is the C6 lever (C6 forward −5.1 ms, C1 +0.9 %).
- **Both are larger than their designs estimated.** Expected for early staging: C6 −1.2 / C1 −0.9 ms per step. Expected for fetch split: C6 −3 / C1 −0.3 ms.
- **The nsys gates confirm the mechanisms** (details below):
  - Early staging: the staging copies now end before the shared expert. The owner's descriptor build no longer binds on them (26 → 0 per C6 step). The shared expert is **not** delayed (author's doubt 1: not confirmed).
  - Fetch split: copy-engine-only idle on GPU 2 fell from 6.0 to 0.9 ms per C6 step. Expert fetches on the critical path fell from 6.4 to 1.5 ms.
- **The head-parallel exactness fix passes its three GPU identity tests** (a/b/c). It also passes the variants with `DS4_FUSED_GEMV=1` and `DS4_PREFILL_LT=1`.

## Identity tests (GPUs 1, 2; production stopped; worktree `/tmp/ds4-r69`, `CARGO_TARGET_DIR=/tmp/ds4-r69-target`)

**CPU (step 1):**

- `CUDA_VISIBLE_DEVICES= cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: `test result: ok. 237 passed; 0 failed; 71 ignored`.
- `tests/run_moe_pressure.sh <libds4.a>`: exit 0, every case passed, including `early-staging`. The "terminating worker" lines come from injected-failure cases.
- `python3 benchmarks/harness/gen_override.py` reproduces `override.yml` byte for byte, so the merge's union of `EXTRA` is consistent. The arena allow-list union compiles, and its test is in the suite.
- No merge fallout.

**GPU (step 2), verbatim results:**

| Test | Env | Result |
|---|---|---|
| `moe::tests::cuda_fetch_split_matches_single_pass` | `DS4_FAST_BUILD=1`, GPU 1 | `ok`. none / [40] / [3,100,383] / all-ten fetched × staged false/true: 8/8 `bit-identical` |
| same | `DS4_FAST_BUILD=0` | `ok`, 8/8 `bit-identical` |
| same, negative control | `FETCH_SPLIT_NO_JOIN=1 DS4_FAST_BUILD=1` | `ok`. The none-fetched cases are `bit-identical`; **all 6 fetched cases are `DIFFERENT`**, not only the all-fetched case |
| `moe::tests::cuda_early_staging_copies_match_legacy` | GPUs 1,2 | `ok` |
| (a) `runtime::tests::cuda_tp_wo_a_halves_match_full_matrix` | `DS4_TEST_DEVICE=0 DS4_TEST_PEER=1` | `tp wo_a halves: 7602176 outputs bit-identical (devices 0/1)`, `ok` |
| (b) `attention::tests::cuda_tp_head_split_attention_matches_single_gpu` | same | `tp head-split attention: 1671168 outputs bit-identical (devices 0/1)`, `ok` |
| (c) `runtime::parallel_dense::tests::cuda_tp_wo_b_halves_match_gathered_projection` | same + `DS4_TEST_PACK=/mnt/models/dsv41-flash-exl3` | `tp wo_b halves: 29573120 outputs bit-identical`, `ok` |
| (a), (b), (c) | + `DS4_FUSED_GEMV=1` | all `ok`, same counts bit-identical |
| (c) | + `DS4_PREFILL_LT=1` | `ok`, 29573120 bit-identical |

Logs are in `../results/agents/r69-20261206/id-*.log` and `idtests.out`.

## Setup

- **Image:** built from the worktree at `9cc88cf` (`cargo build --release --locked --features recipe-prefill,flashinfer-prefill`, then `docker build --label org.opencontainers.image.revision=…`). With both flags unset it is the control image. The `perf/prefill-round3` merge commit has the same tree as `9cc88cf`.
- **Every boot:**
  - `production.env` (r68d: r68c + `DS4_SPEC_K_SOLO=9`) plus `DS4_MOE_STATS=0 DS4_STEP_TIMING=1` and the arm's flags;
  - 600 W, a fresh prefix tier, and GPU core dumps on (`core-compose.yml`), except on the nsys boots;
  - the hang watchdog (`benchmarks/harness/hang/hang_watchdog.sh`);
  - the env check (`<arm>.env`).
- **Drivers:** `../results/agents/r69-20261206/`, copied from R4-1. `arm.sh` adds kind `poison2` (prime + one C6 wave). `check.py` adds `--es/--noes` (early-staging boot line) and `--fs/--nofs` (`fetch_split_*` counters). `session.sh` also stops on a check failure in a poison arm. `gate.sh` runs the nsys boots and the export.
- **Workload (`abx`, 2-sample cap):**
  - cold six-client 404k coding prime (`six_streams.py --input 404000 --output 128`);
  - C6 404k (`long_decode.py --clients 6 --output 768 --rounds 2`): one warm-up wave plus 2 measured, median;
  - C1 404k (`--clients 1 --rounds 2`): warm-up plus 2 measured, median;
  - 25k C6 (`edit_scaling.py --clients 6 --waves 2 --vary 7`): the first wave is the warm-up, 1 measured;
  - `/metrics` after each phase.
- **Order:** PE / PF (poison), then CA / X1 / X2 / X3 / CB, then the gates GC / GE / GF / GX. Production was restored by the harness after each session.

## Poison boots (step 4)

| Arm | Flags | Poison checks | Failures | Prime / C6 hashes | Counters |
|---|---|---:|---:|---|---|
| PE | `DS4_EARLY_STAGING=1 DS4_DECODE_ARENA_POISON=1` | 547,019 | 0 | 6/6, 12/12 | boot line present, fetch split all 0 |
| PF | `DS4_FETCH_SPLIT=1 DS4_DECODE_ARENA_POISON=1` | 547,129 | 0 | 6/6, 12/12 | layers 8,316, late launches 10,389 = joins 10,389, `skipped_no_fork` 0 |

## Bracket (1 boot per arm; samples: C6 2 measured waves, C1 2, 25k 1, prime 1)

| Arm | Prime s (wall) | C6 404k tok/s (waves, warm-up first) | C6 draft / forward / finish ms | C1 404k tok/s (waves) | C1 step ms | 25k C6 tok/s (waves) | 25k forward ms | Hashes (prime / C6 / C1 / 25k) |
|---|---:|---|---|---|---:|---|---:|---|
| CA | 213.9 | 338.4 (312.9 / 330.0 / 346.8) | 8.30 / 66.55 / 1.83 | 227.6 (224.0 / 227.4 / 227.7) | 27.85 | 527.8 (563 / 528) | 59.80 | 6/6, 18/18, 3/3, 2/2 |
| X1 early staging | 216.0 | 348.8 (313.9 / 341.4 / 356.1) | 8.14 / **64.98** / 1.84 | **238.3** (234.5 / 238.0 / 238.6) | **26.60** | **544.3** (577 / 544) | 58.25 | 6/6, 18/18, 3/3, 2/2 |
| X2 fetch split | 215.6 | **360.5** (337.5 / 355.9 / 365.1) | 8.20 / **61.34** / 1.75 | 229.7 (227.2 / 229.1 / 230.3) | 27.59 | 533.7 (575 / 534) | 57.53 | 6/6, 18/18, 3/3, 2/2 |
| X3 both | 217.1 | **360.2** (342.8 / 348.4 / 371.9) | 8.21 / **60.30** / 1.79 | **241.6** (238.2 / 241.3 / 241.9) | **26.24** | **548.1** (589 / 548) | 56.19 | 6/6, 18/18, 3/3, 2/2 |
| CB | 214.9 | 340.2 (312.0 / 332.1 / 348.4) | 8.17 / 66.24 / 1.82 | 227.8 (223.8 / 227.5 / 228.2) | 27.82 | 528.4 (560 / 528) | 59.77 | 6/6, 18/18, 3/3, 2/2 |

- **Noise.** CA and CB agree within 0.3 ms on C6 forward, 0.2 tok/s on C1 and 0.6 tok/s on 25k. They also match R4-1's three r68d controls (C6 forward 66.15–67.07, C1 227.6–227.7, 25k 527–529). The C6 tok/s band across the five r68d controls is 338–350, so quote the ±8 % wave noise for C6 tok/s. `forward_ms` is the stable C6 metric.
- **Tokens per step.** C1 commits 6.35 tokens per step in every arm, and the drafter widths are unchanged, so the gains are step time.

**`/metrics` `decode_moe.fetch_split_*` per phase (X2 / X3):**

| Phase | Split layers | Late experts | First launches | Late launches = joins | `skipped_no_fork` |
|---|---|---|---|---|---|
| coding | 10,145 / 10,512 | 15,945 / 16,831 | 12,105 / 12,590 | 12,105 / 12,590 | 0 |
| C1 | 1,017 / 1,005 | 1,070 / 1,062 | 1,038 / 1,026 | 1,038 / 1,026 | 0 |
| 25k | 2,471 / 2,432 | 2,854 / 2,831 | 2,646 / 2,617 | 2,646 / 2,617 | 0 |

The counters are all zero in CA, X1 and CB. Over the whole boot, late launches exceed first launches by 8 (X2: 17,037 against 17,029). These are devices whose routed experts were all fetched, as designed.

**Expert fills against the control mean (CA, CB):**

| Arm | prime | coding | C1 | 25k |
|---|---:|---:|---:|---:|
| X1 | 0.99 | 0.97 | 1.00 | 0.98 |
| X2 | 1.02 | 0.99 | 0.99 | 0.97 |
| X3 | 1.01 | **1.044** | 0.98 | 0.98 |

All are within the 1.05× gate.

**Free-VRAM floors (MiB, 2 s sampling, GPU 1 / GPU 2, minimum over all phases):**

| Arm | GPU 1 | GPU 2 |
|---|---:|---:|
| CA | 156 | 514 |
| X1 | 6 | 524 |
| X2 | 474 | 626 |
| X3 | 156 | 562 |
| CB | 6 | 314 |

The two controls themselves span 6–156 MiB, and CB touched 20 MiB in its C1 and 25k phases.

**Watch item:** the GPU 1 coding-phase floor is lower in every early-staging boot:

| Boots | GPU 1 coding-phase floor (MiB) |
|---|---|
| Early-staging boots: X1, X3, PE, GE, GX | 180, 156, 58, 78, 104 |
| Controls: CA, CB, GC, and R4-1's A1–A3 | 520, 970, 576, and 190–718 |
| Fetch split only: X2, PF, GF | 880, 692, 78 |

There was no OOM line, no `recovery=exhausted`, and no scratch recovery. MoE allocation-retry lines were 2 / 3 / 2 in the flag arms against 4 / 4 in the controls. Early staging allocates nothing new by design, but its allocation-recovery order changes (design doubt 3), which may be the cause. This did not fail a gate, and the floor is noisy, but the next memory-pressure work should check it.

## Gates (step 7 rule: C6 and/or C1 better than both controls, nothing worse beyond noise, prime within 3 %, identical hashes, fills ≤ 1.05×, no faults)

| Gate | X1 early staging | X2 fetch split | X3 both |
|---|---|---|---|
| C6 404k forward (controls 66.55 / 66.24) | 64.98, −1.4 ms | 61.34, −5.1 ms | 60.30, −6.1 ms |
| C1 404k (controls 227.6 / 227.8, waves ±0.3) | 238.3, +4.7 % | 229.7, +0.9 % (all waves above both controls) | 241.6, +6.1 % |
| 25k C6 (controls 527.8 / 528.4) | +3.1 % | +1.0 % | +3.8 % |
| Prime wall (controls 213.9 / 214.9) | +0.8 % | +0.6 % | +1.3 % |
| Hashes | identical in every phase | identical | identical |
| Fills | ≤ 1.00× | ≤ 1.02× | ≤ 1.044× |
| Faults: Xid, core, fatal, exhausted, hang | none (17 → 17) | none | none |
| Counters / boot line | boot line present; arena v2 on, 0 survivors | joins = late launches, `skipped_no_fork` 0 | both |
| Poison boot | clean | clean | (each flag poisoned separately) |
| **Result** | **pass** | **pass** | **pass, best** |

## nsys gate (light trace, `DS4_NVTX=1`, one boot per arm, one captured wave at C6 404k and at C1 404k)

GC is a control gate boot on the same image (the GB captures of the idle attribution were on an older image). Captures, SQLite exports and per-step CSVs stay in `/tmp/r69-nsys` (not committed). The ledgers are `../results/agents/r69-20261206/G*-c{6,1}.idle-ledger.{txt,json}`.

**C6 404k** (ms per traced step; cols: step = step interval; idle = per GPU, dev0 / dev1; both = both GPUs idle; peer res_acq = peer `res_acquire` idle, dev0 / dev1; copy-eng = copy-engine-only idle, dev0 / dev1; on path = critical path kernels / copies / host / hops; fetch = expert fetches on the critical path):

| Capture | Step | Idle | Both | Peer res_acq | Copy-eng | On path | Fetch |
|---|---:|---|---:|---|---|---|---:|
| GC | 80.19 | 42.9 / 38.4 | 18.4 | 7.37 / 8.17 | 2.57 / 6.04 | 50.5 / 12.4 / 10.8 / 3.8 | 6.44 |
| GE | 78.56 | 41.8 / 36.9 | 17.2 | 7.23 / 7.67 | 2.88 / 5.91 | 51.1 / 13.1 / 8.3 / 3.3 | 7.47 |
| GF | 74.71 | 37.0 / 32.4 | 16.7 | 6.13 / 5.95 | 0.29 / 0.89 | 50.4 / 7.5 / 10.5 / 3.6 | 1.54 |
| GX | 74.19 | 36.3 / 31.7 | 16.0 | 6.06 / 5.38 | 0.28 / 0.87 | 51.6 / 7.5 / 9.3 / 3.2 | 1.81 |

**C1 404k** (same columns):

| Capture | Step | Idle | Both | Peer res_acq | Copy-eng | On path | Fetch |
|---|---:|---|---:|---|---|---|---:|
| GC | 28.34 | 14.8 / 13.4 | 6.02 | 2.81 / 2.96 | 0.27 / 0.76 | 20.0 / 2.4 / 1.2 / 3.1 | 0.77 |
| GE | 27.40 | 13.8 / 12.5 | 5.36 | 2.12 / 2.29 | 0.27 / 0.73 | 19.1 / 2.2 / 2.0 / 2.4 | 0.74 |
| GF | 28.10 | 14.5 / 13.1 | 6.10 | 2.79 / 2.83 | 0.14 / 0.20 | 19.5 / 2.1 / 1.8 / 3.0 | 0.52 |
| GX | 26.91 | 13.3 / 11.9 | 5.18 | 2.00 / 2.05 | 0.13 / 0.19 | 19.0 / 2.1 / 1.9 / 2.4 | 0.58 |

**MoE entry per layer, p50 µs after the owner's `route_topk` ends:**

| Capture | Staging copies end | Shared expert end | Owner build start | Peer build start |
|---|---:|---:|---:|---:|
| GC-c6 | 96.7 | 70.9 | 104.6 | 140.0 |
| GE-c6 | **33.2** | 71.4 | **75.0** | 252.5 (mean 282 → 265) |
| GC-c1 | 63.3 | 46.8 | 66.4 | 66.9 |
| GE-c1 | **21.8** | 47.5 | **47.9** | **27.6** |

**Early staging (N1):**

- **The copies moved below the shared expert** (C6 97 → 33 µs, C1 63 → 22). "Owner/peer start gain if staged early" is now 0 at p50.
- **The implicit legacy-stream binding on the copies is gone.** `build_decode_descriptors_fast` bound on them 26.2 times per C6 step (lag p50 +2.8 µs) and 38.0 times per C1 step (+2.5 µs); with the flag, 0. The tool still counts 10.6 / 11.1 "binding" kernels per step: shared-expert `mx_sum` / `mx_project` / `prepare` with start lag p50 −0.2 to −0.4 µs (`prepare` at C1: 0.0). They start before or at the copy end, so they are modelled dependencies that do not bind.
- **Doubt 1 (does the shared expert now wait for the copies?) is not confirmed.** The shared expert's end moved only +0.5 µs (C6) / +0.7 µs (C1) per layer, which is the host issue cost of the staging calls. If it had bound on the copies it would have ended ~30 µs later. **No owner-side-stream follow-up is needed.**
- **The peer's "waiting for routes and inputs before its experts" block shrank** at C1 from 2.81 / 2.96 to 2.12 / 2.29 ms per GPU per step. At C6 it moved only from 7.37 / 8.17 to 7.23 / 7.67. C6 is host-bound at MoE entry: peer build launch (API end) p50 is ~115 µs, so the peer build start p50 moved later while its mean improved.
- **Step:** C1 traced step −0.94 ms, C6 −1.6 ms.

**Fetch split (R4-7):**

- **Copy-engine-only idle** fell from 2.57 / 6.04 to 0.29 / 0.89 ms per C6 step. The "own-stream P2P expert fetch" cause on GPU 2 (5.14 ms, the fetches blocking the compute stream) is gone: the copies now run on the fetch stream.
- **Expert fetches on the critical path** fell from 6.44 to 1.54 ms. Copies on the path fell from 12.35 to 7.46 ms. Both-idle time fell 18.4 → 16.7 ms.
- **Step:** traced C6 −5.5 ms, C1 −0.24 ms. This matches the bracket (forward −5.1 / step −0.25).
- **The fork is conservative.** The fetch still starts at the same point as before; the gain is the overlap with the first pass, as designed. Starting the fetch earlier (per-slot last-reader events) remains the design's follow-up.

**Both (GX):** C6 −6.0 ms and C1 −1.43 ms traced. The C1 critical path is now 18.95 ms of kernels in a 26.91 ms step.

## Production change (step 7)

- **Engine repo, `perf/prefill-round3`:** merged `candidate/r69`. Then:
  - `deploy/profiles/tp2-prefill.yml`: image default `tp2-r69-20261206`, plus `DS4_EARLY_STAGING` and `DS4_FETCH_SPLIT` set to `1`;
  - `benchmarks/harness/production.env`: added both;
  - `gen_override.py`: removed both from `EXTRA`, and `override.yml` regenerated (135 production settings, 95 experimental);
  - `docs/engine.md`: both rows.
- **~/llm:** `model-cli/templates/models/dsv41-flash-rust.yml` (image `tp2-r69-20261206`, both flags) and the generated `models/dsv41-flash-rust.yml` (`go run . sync` ×2).
- **Images:** `docker tag … tp2-r69-20261206` and `latest`. Then `model-cli stop` and `model-cli switch dsv41-flash-rust`.
- **Live:** `dsv41-flash-rust ds4-flash-rs:tp2-r69-20261206`, healthy.
  - `docker exec … env` shows `DS4_EARLY_STAGING=1 DS4_FETCH_SPLIT=1 DS4_SPEC_K_SOLO=9 DS4_DECODE_ARENA=2 DS4_LAZY_CAPACITY=1 DS4_FREE_BATCH=1 DS4_WARMUP_DECODE=1`.
  - The early-staging boot line is present.
  - LiteLLM smoke (`DeepSeek V4.1 Flash (Rust TP2)`): "Paris", `end_turn`.
  - Live `/metrics`: `fetch_split_joins` 1,186 = `late_launches`. Xid 17.
- **Rollback:** set `DS4_EARLY_STAGING=0` / `DS4_FETCH_SPLIT=0` in the template (or `tp2-r68d-20261206`), then sync and switch.

## Not verified

- **Long-context quality gates were not re-run:** 400k essays, needles, `mixed.sh`, Pi replay, cold burst. Outputs are bit-identical on the prime, C6, C1 and 25k fixtures, and both mechanisms are exact by construction and by the identity tests, so quality cannot move. Paths outside those fixtures (essay prose routing, burst prompts) ran only through the 6-client prime.
- **One boot per arm, 2 measured waves (25k: 1).** C6 tok/s carries ±8 % wave noise; `forward_ms` and C1 are the robust metrics.
- **The GPU 1 coding-phase VRAM floor is lower with early staging** (see the bracket section). No gate failed, but the cause is unexplained.
- **The early-staging GPU test checks the copies only.** The combined decode path is covered by the fixture hashes.
