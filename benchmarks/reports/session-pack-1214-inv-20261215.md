# Session pack-1214-inv: the three 1214 GPU-test failures and the VRAM floor (2026-12-15 07:05 – 10:58 PST host clock)

GPU session for the two items that block `v0.2.0` on the 1214 pack ([session pack-1214](session-pack-1214-20261214.md),
open items): three GPU tests that fail on 1214, and the VRAM floor below the 1.4 GiB target. For whoever merges the
1214 branch or tags `v0.2.0`.

Code: branch `session/pack-1214-inv-20261215` from `origin/main` `bacedfdb` (worktree `/tmp/ww-inv`); the `1017-pack`
tag (`c4c6b70c`) in `/tmp/ww-1017` for the comparison binary. Plan: [pack-1214-inv](../harness/plans/pack-1214-inv.md).
Raw data: [results/agents/session-pack-1214-inv-20261215/](../results/agents/session-pack-1214-inv-20261215/).

**Verdict:**

- **No failure is a 1214 regression.** The `1017-pack` tag's test binary fails the three tests on the 1214 pack exactly
  as `origin/main` does (section 1).
  - `deferred_decoder_rebuilds_every_target_and_draft_checkpoint` and `peer_staging_boundary_preserves_expert_outputs`:
    **(a)**, stale tests (store points since 2026-11-27; `WW_WIDE_STAGE` / `WW_PEER_REDUCE` defaults since 2026-11-29).
    Fixed in the tests.
  - `cuda_mixed_requests_finish_around_an_invalid_kv_session`: **(a)** for its solo reference, and it exposed **(b)**,
    a pre-existing engine defect: the first forward after `Model::open` read the side-stream tail's projection weight
    before its first-use upload landed, so it varied from process to process. Fixed failing-test-first (`3e745e5a`);
    no production effect (the boot warm-up absorbs the first forward).
- **Batch invariance holds end to end on 1214 at production settings:** fresh planning C3 = solo per client 12/12 task
  hashes; three short concurrent prompts = solo 3/3 on two boots.
- **Identity unchanged** on the fixed image `white-whale:3e745e5` (five boots): prime, planning greedy `04b240a7b7a0`
  (turn steps on) / C3 client 0 = the `61da3309f2d4` task hashes (turn steps off), C1 / C6 rows. `A1_TURN1` matched
  boot F of session pack-1214 on every turn-step boot here and is now frozen.
- **VRAM: no setting of `WW_MOE_HEADROOM_MIB` / `WW_MOE_CACHE_GIB` reaches 1.4 GiB in every phase; production
  unchanged** (section 2). 1536 MiB lifts the decode floor to 1.50–1.55 GiB at flat speed, but the prompt-phase dips
  (4–978 MiB per phase and GPU) do not move: they come from transient prompt buffers recovered with a fixed 64 MiB margin, not from the
  cache's headroom.
- **Xid 0 → 0.** **Production at the end:** `white-whale:latest` (`9a40c5e`), restored by the rotation tool (section 3).

| Gate | Result |
|---|---|
| Both binaries on the 1214 pack (`main` `bacedfdb`, `1017` `c4c6b70c`) | the three tests fail identically: not (c) |
| Fixed tests, test env and production env | pass (mixed ×4, peer ×2, deferred ×2, new first-forward test ×6) |
| `cuda_decode_fuse_identity`, `cuda_pdl_decode_identity` on the fixed binary, production env | pass |
| End-to-end batch = solo (boots E1, E2) | pass: planning C3 12/12, short prompts 3/3 ×2 |
| Identity on `white-whale:3e745e5` (E1, E2, A1, B1, A2, C1) | pass |
| CPU: `cargo test --release --features recipe-prefill,flashinfer-prefill` | 906 passed after one stale-test fix |
| CPU: Python suite, docs checks | pass (two `warm_bracket` tests fail only inside the session driver, which holds the GPU lock; they pass outside it) |
| VRAM ≥ 1.4 GiB in every phase | fail for every arm; decode phases pass at `WW_MOE_HEADROOM_MIB=1536` |
| Xid | 0 → 0 |

## Setup

| Item | Value |
|---|---|
| Session driver | [`session.sh`](../results/agents/session-pack-1214-inv-20261215/session.sh): holds the GPU job lock (fd 9) from 07:05 to the end; every GPU test, build and harness boot ran from its queue |
| Production during the session | stopped at 07:05 (the rotation tool's `stop`), restored at the end |
| GPU tests | the copied test binaries run directly (`--exact`, one process per test, GPUs 1 and 2 by UUID) |
| Image | `white-whale:3e745e5` (`LATEST=0`, `sha256:2054e1623d7a`): commit `3e745e5a` = `origin/main` + the fix and the test fixes; every harness boot |
| Harness boots | `warm_bracket.sh` held boots, production settings + harness pins, private scratch tiers deleted after each boot; production restore by the driver |
| `/home` | 1,003 GiB free at the start and the end |

| Time (PST) | Stage |
|---|---|
| 06:57 – 07:04 | test binaries built (production serving) |
| 07:05 – 07:41 | GPU tests, diagnostics, bisects, failing test, fix, image build |
| 07:41 – 08:09 | boots E1, E2 (end-to-end batch vs solo) |
| 08:09 – 08:14 | CPU checks |
| 08:14 – 10:56 | VRAM boots A1, B1, A2, C1 (CPU checks again between B1 and A2) |
| 10:56 – 10:58 | production restore and checks |

## 1. The three GPU tests that failed on 1214

### Method

- Two test binaries, built through `tools/ww_build.sh cargo test --release --locked --features
  recipe-prefill,flashinfer-prefill --no-run` with `WW_RECIPE_DIR` and `WW_PACK` on the 1214 pack
  ([`build_tests.sh`](../results/agents/session-pack-1214-inv-20261215/build_tests.sh)):
  - `main`: `origin/main` `bacedfdb` (the 1214 branch merged);
  - `1017`: the `1017-pack` tag `c4c6b70c` (no pack check, so it opens the 1214 pack).
- The engine code between the two differs only in the pack check, the grounding-marker encoding, the prefix key and
  path defaults (`git diff 1017-pack origin/main -- src/ native/`): nothing on the compute path the three tests touch.
- Each test ran alone (`--exact`, one process per run, GPUs 1 and 2 only), with a clean environment
  ([`testlib.sh`](../results/agents/session-pack-1214-inv-20261215/testlib.sh)):
  - **T:** `tools/test_gpu.sh`'s exports (the GPU suite's environment, `WW_DRAFTER=released`);
  - **P:** `benchmarks/harness/production.env`'s `WW_*` without container paths, then T's exports (as the
    session-pack-1214 reruns).
- Diagnostics: a temporary patch ([`diag.patch`](../results/agents/session-pack-1214-inv-20261215/diag.patch), not
  committed) and automated flag bisects ([`bisect.py`](../results/agents/session-pack-1214-inv-20261215/bisect.py)).
  Every run: [`T/runs.log`](../results/agents/session-pack-1214-inv-20261215/T/runs.log), one log per run in `T/`.

### Both binaries, unchanged tests

| Test | Env | `main` (`bacedfdb`) | `1017` (`c4c6b70c`) |
|---|---|---|---|
| `cuda_mixed_requests_finish_around_an_invalid_kv_session` | T | fail: batch `[223, 23]`, solo `[223, 18]` | fail: the same |
| | P | fail: batch `[223, 18]`, solo `[223, 204]` (a rerun passed) | pass |
| `deferred_decoder_rebuilds_every_target_and_draft_checkpoint` | T | fail: restore 9,600, expected 9,525 (chunk 127) | fail: the same |
| `peer_staging_boundary_preserves_expert_outputs` | T | fail: 17 of 655,360 elements differ (layer 0, 128 prompt rows) | fail: the same 17 elements |

No failure is (c): the 1214 branch changes nothing they compute, and the tag that predates it fails identically.

### Verdicts

| Test | Verdict | Cause | Fix |
|---|---|---|---|
| Deferred decoder | **(a)** stale test | Since 2026-11-27 (`9bac0a88`, a day after the test) `checkpoints()` also stores the prompt's last 64-token block: 9,600 for the 9,607-token prompt, past the last full chunk 9,525 at chunk 127. The test still expected the chunk multiple | Expect `checkpoints(ids.len(), chunk).last()`. Passes (111–114 s), the restored continuation equal to the uncached one |
| Peer staging | **(a)** stale test | Two defaults of 2026-11-29 postdate it: `WW_WIDE_STAGE=1` stages 129-row prompt batches too (the "not staged" expectation fails), and `WW_PEER_REDUCE=1` sums the peer's experts per token on staged prompt batches of ≥ 128 rows, documented as not bit-identical | Staging expected from `wide_stage()`; reduced passes within one bf16 step (of the element, or of the row's largest output / 32), the rest bit for bit. Passes; `WW_PEER_REDUCE=0 WW_WIDE_STAGE=0` passes all-bitwise |
| Mixed requests | **(a)** for the test, and it ran into **(b)**, a pre-existing engine defect | [Bisected below](#the-mixed-requests-test-bisected) | Test: reference = the same batch with every session valid. Engine: [fixed](#the-engine-defect-the-first-forward-after-boot-b) |

**Peer staging per case** (diagnostic, T with `WW_WIDE_STAGE=0`, so every case runs):

| Layer | Rows | Pass | Staged | Elements that differ | Max difference |
|---|---:|---|---|---:|---:|
| 0 | 128 | prompt | yes (peer reduce) | 17 of 655,360 (12 rows) | 7.8e-3 (outputs up to 19.75) |
| 0 | 129 | prompt / decode | no / yes | 0 / 0 | 0 |
| 20 | 128 | prompt | yes (peer reduce) | 16 of 655,360 | 3.9e-3 (outputs up to 2.73) |
| 20 | 129 | prompt / decode | no / yes | 0 / 0 | 0 |

The differences are single bf16 rounding steps of an fp32 sum taken in another order, which is what `WW_PEER_REDUCE`
documents.

### The mixed-requests test, bisected

The test decodes three 2-token requests (`[123, 221, 222]`, `[17, 1234]`, `[44, 55, 66, 77]`), clears the second's
KV, and requires the first and third to equal their solo `generate` output, computed first on the fresh model. A
3-token prompt of arbitrary ids has nearly flat logits, so any change of arithmetic flips its second token.

The diagnostic ran solo, solo again, several batch compositions and the invalid-session batch on one model, and
compared KV snapshots (hashes over `encode_snapshot`):

| Finding | Env | Evidence |
|---|---|---|
| The first step's KV of the 3-token prompt is the same solo and in every batch | T | all compositions equal solo |
| Decode rows depend on the batch size | T | KV after the decode step: `625041f0…` (1 session), `572d3a4b…` (2), `fed96f29…` (3); second token `18` alone or in two, `23` in three; the invalid-session batch = the valid three-session batch |
| Decode is batch-invariant | P | KV after the decode step `90f8672b…` with 1, 2 and 3 sessions; tokens equal |
| Warm requests are deterministic and independent of the previous request | T, P | the same KV hash in three processes, after the same, another or a batch request |
| **The first request after `Model::open` differs from later ones, and from process to process** | P | first-step KV `db7dd732…`, `5a8ed446…`, `d89425b9…` in three processes (warm `d46bc780…` in all three); first outputs `[15, 19]`, `[2808, 31]`, `[223, 23]`, `[223, 204]`, `[2808, 200]`, `[223, 18]` |

- The T-env batch dependence belongs to the non-production decode path. No production flag alone removes it:
  `WW_FAST_RMS=1` only moved the numbers so this prompt did not flip; `WW_HEAD_ROW_TILES=0` and `WW_BATCH_TOPK=0` did
  not change it. Production's path is batch-invariant here, as the C6 = C1 references say.
- The first-request difference is why the P runs failed once and passed the next time: the solo reference was the
  first request.

### The engine defect: the first forward after boot (b)

**Bisect** (automated, T plus production flags; [`T/bisect-cold.txt`](../results/agents/session-pack-1214-inv-20261215/T/bisect-cold.txt),
[`T/bisect-cold2.txt`](../results/agents/session-pack-1214-inv-20261215/T/bisect-cold2.txt)):

- removing `WW_FUSE_RESIDUAL=1` from P makes the first request equal the warm ones (3 of 3);
- `WW_HC_SIDE_STREAM=0` or `WW_DEBUG_SYNC=1` alone do not (P has a second route: prompt-chunk side tails);
- the minimal set on T is `WW_FUSE_RESIDUAL=1 WW_HC_SIDE_STREAM=1 WW_H_BF16=1`.

**Cause** (`src/residual.rs`, `expand_prepare_to` → `hc_tail_on_side`):

- At a fused residual boundary the hyper-connection projection runs on a per-device side stream (non-blocking,
  `native/residual.cu` `ds_hc_side_begin`), opened before the projection's weight is fetched.
- That weight (`hc_*_fn`) is uploaded on first use: `vector_ptr` (BF16 prompt streams) or `linear_dev` (FP32 decode
  streams) upload synchronously on the legacy stream. Inside the side region, the kernel on the non-blocking side
  stream is not ordered after that upload.
- The function already hoisted its other first-use vectors (`scale`, `base`, "a first use uploads synchronously");
  the projection weight was missed.
- `WW_H_BF16` matters because with BF16 prompt streams the prompt never uploads the FP32 matrix, so its first upload
  falls inside the first decode step's side region.

**Fix** (`3e745e5a`, failing test first):

- `expand_prepare_to` makes the BF16 projection vector resident before the side region; an FP32 projection matrix not
  yet uploaded takes the legacy tail once (`Runtime::has_matrix`; same kernels, same values).
- New GPU test `model::tests::cuda_first_forward_matches_the_warm_forward`: the 3-token request twice on a fresh
  model; tokens and KV snapshot equal.

| Binary | T + `WW_FUSE_RESIDUAL=1 WW_HC_SIDE_STREAM=1 WW_H_BF16=1` | P |
|---|---|---|
| Test only (`tf`) | fail 3 / 3 (KV differs; first output `[223, 204]` and `[2808, 204]` once each) | fail 2 / 2 |
| Test + fix (`fx`) | pass 3 / 3 | pass 3 / 3 |

**Production impact: none observed.** The server runs a boot warm-up (`WW_WARMUP=1` in every production profile)
before the first request, so the first forward is the warm-up's, and its output is discarded. Every boot of session
pack-1214 matched the prime references. The defect reaches code that opens a model without the warm-up: GPU tests,
`WW_WARMUP=0` deployments.

**Checks on the fixed binary** (`fx`):

| Test | Env | Result |
|---|---|---|
| `cuda_mixed_requests_finish_around_an_invalid_kv_session` (fixed) | T ×2, P ×2 | pass |
| `peer_staging_boundary_preserves_expert_outputs` (fixed) | T; T + `WW_PEER_REDUCE=0 WW_WIDE_STAGE=0` | pass; pass |
| `deferred_decoder_rebuilds_every_target_and_draft_checkpoint` (fixed) | T | pass (111 s) |
| `cuda_decode_fuse_identity` | P | pass (122 s) |
| `cuda_pdl_decode_identity` | P | pass (88 s) |

### End to end: concurrent fresh greedy requests against solo (boots E1, E2)

Image `white-whale:3e745e5` (the fix), production settings + harness pins (`WW_PREFIX_TURN_STEPS=0`), `PRIME=none`
(fresh private tier), `WW_HEAD_PARALLEL_MIXED=1` as in production
([`hold_e.sh`](../results/agents/session-pack-1214-inv-20261215/hold_e.sh)).

| Check | Boot | Result |
|---|---|---|
| Three short prompts (14–18 tokens, no store point, so every send is fresh), greedy 160 tokens, released together, then each solo, then together again ([`batch_solo.py`](../results/agents/session-pack-1214-inv-20261215/batch_solo.py)) | E1 and E2 | batch = solo 3/3 on both boots; the same three texts on both boots; a repeat of the first request is identical |
| Planning set C3 fresh (`app_build.py --tasks planning --clients 3`), 12 task hashes | E1 | client 0 = the solo references `621a01bf3ed2` / `78ef2a22c41f` / `b175f0f4a3e7` / `9ca4463c51f7` (4/4) |
| Solo clients 1 and 2 (`--solo-client 1`, `--solo-client 2`), fresh on their boot | E2 | client 1 `1f24ac267786` / `66e9f63f6a50` / `eb801d7638d5` / `35d05013aa74` and client 2 `59bc5c549c86` / `a0301f38ddfe` / `b10e97f01b28` / `7df1551e0a15`: = C3 4/4 each |

**The documented invariant holds on 1214 at production settings:** fresh C3 = solo, 12/12 task hashes, and the short
concurrent prompts equal their solo texts.

## 2. VRAM headroom bracket

### Arms

`WW_MOE_HEADROOM_MIB` and `WW_MOE_CACHE_GIB` are boot-only (`expert_headroom()` is read once; the budget once per
device cache), so the arms are boots. Each boot, image `white-whale:3e745e5`
([`stage_v.sh`](../results/agents/session-pack-1214-inv-20261215/stage_v.sh),
[`hold_v.sh`](../results/agents/session-pack-1214-inv-20261215/hold_v.sh)):

- production settings + harness pins, `WW_PREFIX_TURN_STEPS=1` at boot (production's schedule, as boot F of session
  pack-1214), `PRIME=cold` (six cold ~404k prompts, then the coding prime), arm `C` phases `c6`, `c1`;
- held: planning greedy (four tasks), planning C1 T = 1 halves A + B (a discarded seed-1000 pass, then seed bases 1000
  and 20261210), coding guard C6 404k (`--rounds 4`);
- `nvidia-smi --query-gpu=memory.free` every 1 s from boot to release on GPUs 1 and 2; the minimum per phase
  ([`vram_phases.py`](../results/agents/session-pack-1214-inv-20261215/vram_phases.py)).

Order A1 (control 1024 / 80) → B1 (`WW_MOE_HEADROOM_MIB=1536`) → A2 (control) → C1 (`WW_MOE_CACHE_GIB=79`, run because
B1 missed the target). One sample per candidate: neither reached the target, so no second sample was due.

### Results

Min `memory.free` per phase, MiB, GPU 1 / GPU 2 ([`tables.txt`](../results/agents/session-pack-1214-inv-20261215/tables.txt)):

| Boot | Setting | Six cold 404k prime | Coding prime | C6 decode | C1 | Planning greedy | Planning T = 1 | Coding guard |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | control | 552 / 638 | 978 / 516 | 1038 / 1040 | 3140 / 2328 | 104 / 344 | 36 / 358 | 1030 / 1038 |
| B1 | headroom 1536 | 518 / 852 | 526 / 654 | **1548 / 1506** | 3578 / 2792 | 310 / 598 | 16 / 414 | **1544 / 1550** |
| A2 | control | 388 / 826 | 314 / 716 | 1038 / 1038 | 3122 / 2360 | 4 / 206 | 58 / 322 | 1038 / 1038 |
| C1 | cache 79 GiB | 690 / 520 | 514 / 498 | 1028 / 1038 | 3006 / 2370 | 528 / 376 | 60 / 324 | 1030 / 1038 |

Speed and misses (identical texts in all four boots: every T = 1 half has the same task hashes):

| Boot | Planning T = 1 s1000 / s20261210, tok/s | Misses per step | C1 404k, tok/s | C6 404k, tok/s | Coding guard, tok/s (misses per step) | Planning greedy tok/s (misses per step) | Recovered OOM retries |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | 190.5 / 178.8 | 3.930 / 3.232 | 317.9 | 595.7 | 562.1 (44.57) | 195.8 (4.45) | 74 |
| B1 | 191.9 / 181.6 | 3.937 / 3.257 | 317.3 | 591.3 | 558.7 (44.56) | 199.1 (4.37) | 45 |
| A2 | 191.9 / 182.4 | 3.937 / 3.233 | 317.3 | 594.4 | 561.7 (44.63) | 200.6 (4.44) | 71 |
| C1 | 190.7 / 181.2 | **4.609 / 3.799** | 316.2 | 591.5 | 552.9 (**51.19**) | 199.3 (**5.17**) | 57 |

Against the controls' average:

| Setting | Planning T = 1 | Misses per step | C1 404k | C6 404k | Coding guard | Floor ≥ 1.4 GiB |
|---|---:|---:|---:|---:|---:|---|
| `WW_MOE_HEADROOM_MIB=1536` | +0.4 / +0.6 % | +0.1 / +0.8 % | −0.1 % | −0.6 % | −0.6 % | decode phases only |
| `WW_MOE_CACHE_GIB=79` | −0.3 / +0.3 % | **+17.2 / +17.5 %** | −0.4 % | −0.6 % | −1.6 % (misses +14.8 %) | no phase |

- No request error, no `recovery=exhausted`, no fault line, Xid 0 → 0 on all four boots. The recovered retries are
  kernel scratch, peer staging, pooled scratch and TP staging, as on session pack-1214's boots.
- Identity on every boot: prime = `PRIME_REF`, coding prime and C6 / C1 = `A1_TURN1` (A1, B1 recorded and equal; A2,
  C1 checked), planning greedy `04b240a7b7a0`.

### Why the prompt phases do not move

- **Decode** is cache-bound: the expert cache fills free VRAM down to `WW_MOE_HEADROOM_MIB`, so the C6 / coding-guard
  floor sits at the headroom (1,038 MiB at 1024, 1,506–1,550 at 1536).
- **Prompt phases** dip because of transient prompt buffers (TP staging up to 1.33 GB, peer staging up to 1.39 GB,
  kernel and pooled scratch 0.2–0.8 GB). An allocation that does not fit evicts expert slots until free memory covers
  the request plus `TRANSIENT_MARGIN` (64 MiB, fixed: `src/moe.rs` `recover_transient_allocation`). After it the GPU
  has ~64 MiB plus whatever the next buffer leaves. Example (A1, 08:48:16): TP staging 1,325 MB requested with
  1,350 MB free, 284 slots evicted; the sampler read 36 MiB on GPU 1.
- The headroom and the budget only change how much is free before such a burst. At 1536 MiB fewer kernel-scratch
  allocations needed a retry (28 → 6), but the staging buffers still landed on the edge. At 79 GiB the planning-phase
  cache (full at its 80 GiB budget, `resident = capacity` = 12,902 slots after planning greedy) leaves ~1 GiB more,
  and the planning greedy floor rose to 528 / 376 MiB, at +15–18 % expert misses.
- The floor in these phases is therefore set by the transient-recovery margin, not by the cache settings. A setting
  that reaches 1.4 GiB there would need a recovery margin of about 1.4 GiB (a code change: make the 64 MiB margin a
  setting, or follow `WW_SCRATCH_RECOVERY_MARGIN_MIB`) and its own bracket against misses. Not built.

### 1017 for comparison (ledger)

The prompt-phase floor was this low on the 1017 pack too:

| Record | Floor |
|---|---|
| [`WW_LAZY_CAPACITY` gates](../experiment-ledger.md) (2026-12-05, eight boots, 400k essays) | 144–156 MiB |
| r69 early staging (2026-12-06), coding phase GPU 1 | 58–180 MiB (controls 190–970 MiB) |
| F8 / F2b (2026-12-06), coding phase GPU 1 | 220 MiB (controls 514 / 556 MiB) |
| Sessions AC / AD (2026-12-13), C6 / C1 / `plan1` decode | 1,038 MiB (the 1024 MiB headroom) |

### Decision

- **No promotion; production settings unchanged.** No arm reaches ≥ 1.4 GiB in every phase, so the rule's candidate
  does not exist.
- `WW_MOE_HEADROOM_MIB=1536` is the only cost-free improvement: decode phases at 1.50–1.55 GiB, speed inside noise
  (−0.6 to +0.6 %). It does not meet the target as written, so it was not promoted. It is a one-line change if the
  target is redefined as "decode phases".
- `WW_MOE_CACHE_GIB=79` is rejected: +15–18 % expert misses for a partial gain in one phase.
- The 1.4 GiB target does not fit this cache design in prompt phases: they have run at tens to hundreds of MiB since
  the 1017 pack, with recovered retries and no failure.

## 3. Production

| Item | Value |
|---|---|
| Stopped | 07:05:17 PST (the rotation tool's `stop`, [workstation](../../docs/workstation.md)); no request in flight (`/metrics` `requests[]`) |
| Restored | 10:55:58 by the session driver's exit trap (the same tool's `switch`, `WW_*` stripped from its environment) |
| State at 10:58 | container `white-whale`, image `white-whale:latest` = `white-whale:9a40c5e` (`sha256:8acd44271e6b`), healthy; `/health` 200; chat direct (`finish: stop`) and through LiteLLM (`DeepSeek V4.1 Flash (Rust TP2)`, `finish: stop`); `model_pack` fingerprint `92ac54cdc13994af` |
| Not changed | `white-whale:latest` not moved; `white-whale:3e745e5` built with `LATEST=0` and used only by this session's boots |
| Xid | 0 at the start, 0 after every stage and at the end |
| Leftover samplers | `stage_v.sh`'s `kill` stopped the sampler's subshell, not its `nvidia-smi`: the four samplers were stopped by PID after the session (11:05). Session pack-1214's `stage_f.sh` has the same flaw: its boot-F sampler still runs (writes `/tmp/ww-1214/.../F/vram.csv`), not stopped here |

## 4. Changes in this branch

| Commit | Change |
|---|---|
| `3e745e5a` | `src/residual.rs`: side-stream tail weights resident before the side region (BF16 vector) or the legacy tail once (FP32 matrix not yet uploaded); `src/runtime.rs` `has_matrix`; new GPU test `cuda_first_forward_matches_the_warm_forward`; the three test fixes (`src/batch.rs`, `src/model.rs`, `src/moe.rs`); plan `benchmarks/harness/plans/pack-1214-inv.md` |
| `55e6eef4` | `src/env_registry/tests.rs`: `CHANGED_AFTER_RENAME` follows session pack-1214's production values (`WW_COLD_PLAN`, `WW_SPEC_K_SOLO`; the test failed on `origin/main`); `docs/testing.md`, `tools/test_gpu.sh` header (the new test); `CONFIGURATION.md` regenerated (line numbers) |
| records | `A1_TURN1` frozen (`warm_bracket.py`, its test, harness README); this report, raw data, ledger entry and open items, pack note addition, CHANGELOG `v0.2.0` draft |

## 5. Open items

- **First forward fix in `v0.2.0`:** `white-whale:9a40c5e` (production, the `v0.2.0` draft's image) predates
  `3e745e5a`. Build the release image from a commit that has it; outputs after the boot warm-up are unchanged (six
  boots here), so no reference moves.
- **VRAM target:** decide whether 1.4 GiB applies to prompt phases. If it does, the follow-up is a configurable
  transient-recovery margin (`src/moe.rs` `TRANSIENT_MARGIN`) bracketed against expert misses; if only decode phases
  matter, `WW_MOE_HEADROOM_MIB=1536` meets it at flat speed (one value in the TP2 profile, the published compose, the
  README block and the workstation's template).
- **Non-production decode path:** with `tools/test_gpu.sh`'s environment the decode rows depend on the batch size
  (KV after one decode step differs for 1, 2 and 3 sessions). Production's path is invariant. Not investigated
  further; the test suite should not rely on batch invariance without the production decode flags.
- **Fixture rewrite** by the unfiltered `tools/test_gpu.sh` (session pack-1214) and the other session pack-1214 items
  are unchanged.
