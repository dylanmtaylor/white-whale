# Session transient-headroom: a transient VRAM floor for prompt phases (2026-12-15 12:00 – 17:05 PST host clock)

GPU session for the open item of [session pack-1214-inv](session-pack-1214-inv-20261215.md): prompt phases dip far
below the 1.4 GiB free-VRAM target. For whoever decides the VRAM target or touches the expert cache's memory paths.
Design and mechanism: [transient headroom note](../../docs/notes/transient-headroom-2026-12-15.md).

Code: branch `feature/transient-margin` from `origin/main` `0f6b1b3b` (worktree `/tmp/ww-hr`). Plan:
[transient-floor](../harness/plans/transient-floor.md). Raw data:
[results/agents/session-transient-headroom-20261215/](../results/agents/session-transient-headroom-20261215/).

**Verdict:**

- **Mechanism.** Transient prompt buffers are allocated into the expert cache's headroom, and in prompt phases the
  cache has almost nothing evictable: ~5,250 of ~6,450 slots per GPU are the pinned hot set, and during the cold
  404k prime the cache is not even full (11.5–12.2k of 12.9k slots). The short memory sits in live and idle
  transients and in-flight deferred frees; only a drain returns it.
- **`WW_TRANSIENT_FLOOR_MIB`** (new, runtime flag, default 0 = today's behaviour) raises every transient reservation,
  OOM recovery and scratch preflight target to request + max(its margin, floor), and checks before kernel scratch,
  after peer buffers and at each prompt chunk ([section 1](#1-the-change)).
- **Results** ([section 2](#2-results)):

  | Floor | Lowest free | Cold 404k prime | Coding prime |
  |---|---|---:|---:|
  | 768 | 342 MiB | +2.4 % | +1.7 % |
  | 1536 | 1,018 MiB in every phase | +20.7 % | +9.1 % |
  | 2048 | 714 MiB (one 1 s sample in planning greedy), every other phase ≥ 1,530 MiB | +21.5 % | +13.8 % |

  - Decode tok/s within ±0.6 % of the controls on every arm.
  - Every greedy hash and T = 1 task hash equals the references.
  - Kernel-scratch OOM retries 47–48 → 0 from 1536 up.
- **A non-blocking variant (v2: evict to the floor after growth, never drain) does not work:** prompt-phase minima
  42–830 MiB, 47,215 slots evicted for nothing, 25k −2.7 %. Reverted on the branch (`ed93fca4`).
- **Not promoted; production unchanged.**
  - No arm keeps ≥ 1.4 GiB in every phase.
  - The two that come close cost a fifth of cold-prime throughput, far outside the 0.6 % control spread.
  - No model-cli template line.
- **Also fixed:** the harness `production.env` still had `WW_MOE_HEADROOM_MIB=1024` (production 1536 since `v0.2.1`);
  harness controls ran the old headroom ([section 3](#3-the-harness-headroom-drift)).
- **Xid 0 → 0.** **Production at the end:** `white-whale:latest` (`0f6b1b3`), restored by the rotation tool, health
  200, chat direct and through LiteLLM ([section 4](#4-production)).

| Gate | Result |
|---|---|
| CPU: `cargo test --release --features recipe-prefill,flashinfer-prefill` (failing-test-first) | v1: stubs 6 failed / 6 passed, then 910 passed; v2: stubs 3 failed / 2 passed, then 906 passed; after the revert (branch head): 910 passed |
| Identity (all seven completed boots) | prime 6/6 = `PRIME_REF`, coding / C6 18/18 and C1 3/3 = `A1_TURN1`, 25k 2/2 = `REF25`, planning greedy `04b240a7b7a0`, T = 1 task hashes equal across boots (6 halves) |
| ≥ 1.4 GiB free in every phase | fail on every arm (best: 2048, one 714 MiB sample) |
| Decode inside ±8 % | pass on every arm |
| Xid | 0 → 0 |

## Setup

| Item | Value |
|---|---|
| Session driver | [`session.sh`](../results/agents/session-transient-headroom-20261215/session.sh): holds the GPU job lock (fd 9) 12:00–17:04; every build, test and harness boot ran from its queue |
| Images | `white-whale:753e73e` (v1 + log label, `LATEST=0`, `sha256:ca4c520cee08`): A1, P1, F1, P2, H1, M1; `white-whale:989e5c0` (v2, `LATEST=0`): G1 |
| Boots | [`stage.sh`](../results/agents/session-transient-headroom-20261215/stage.sh): `warm_bracket.sh` held boot, production settings + harness pins, `WW_PREFIX_TURN_STEPS=1` and `WW_MOE_HEADROOM_MIB=1536` at boot (production; the harness file still had 1024), `PRIME=cold` (six cold ~404k, coding prime, 25k prime), arm `C` phases `c6,c1,25k`; then [`hold.sh`](../results/agents/session-transient-headroom-20261215/hold.sh): planning greedy (four tasks), planning C1 T = 1 halves A + B (seed 1000 discarded pass, then seed bases 1000 and 20261210), coding guard C6 404k `--rounds 4` |
| VRAM | `nvidia-smi --query-gpu=timestamp,index,memory.free -i 1,2 -lms 1000` from boot to release; the `nvidia-smi` process itself killed by PID at the end ([`vram_phases.py`](../results/agents/session-transient-headroom-20261215/vram_phases.py)) |
| Tables | [`tables.py`](../results/agents/session-transient-headroom-20261215/tables.py) → [`tables.txt`](../results/agents/session-transient-headroom-20261215/tables.txt); identity: [`identity.py`](../results/agents/session-transient-headroom-20261215/identity.py) → [`identity.txt`](../results/agents/session-transient-headroom-20261215/identity.txt) |
| `/home` | 1,002 GiB free at the start, 1,001 GiB at the end; scratch tiers deleted after each boot |

| Time (PST) | Stage |
|---|---|
| 12:01–12:41 | A1: control at headroom 1024 (the harness default; kept as a data point) |
| 12:41–12:46 | B1 aborted (stopped the bench container) once the headroom drift was found |
| 12:47–14:07 | P1 (control), F1 (v1, 1536) |
| 14:07–14:20 | P2 refused at boot: a transient process from the shared build target directory held GPUs 1 and 2; re-queued |
| 14:20–14:22 | v2 failing-test-first run, full suite, image `989e5c0` (no harness engine running) |
| 14:22–15:42 | G1 (v2, 1536), P2 (control) |
| 15:42–17:03 | H1 (v1, 2048), M1 (v1, 768) |
| 17:03–17:05 | production restore and checks |

## 1. The change

`WW_TRANSIENT_FLOOR_MIB` (`src/moe/transient_floor.rs`; whole MiB 0–65536; runtime-switchable through
`/admin/flags` with sessions resident; not a prompt-numerics flag). With floor F > 0 (v1, the branch's state):

| Path | Today (F = 0) | With F |
|---|---|---|
| `reserve_storage` (TP staging, dense, attention, rank I/O, index growth) | request + 64 MiB | request + max(64 MiB, F) |
| `recover_transient_allocation` | request + 64 MiB | request + max(64 MiB, F) |
| `recover_allocation` (kernel scratch, peer buffers) | request | request + F |
| Scratch recovery and the ≥ 256 MiB preflight | request + `WW_SCRATCH_RECOVERY_MARGIN_MIB` (512) | request + max(512 MiB, F) |
| Optimistic pooled scratch (`WW_RESERVE_ON_FAIL=1`) | no reservation | `reserve_transient` first |
| Kernel scratch, peer buffers, each prompt chunk | nothing | pressure pass when free < request + F (logged `MoE allocation floor`) |

v2 (`989e5c01`, reverted by `ed93fca4`): every target as today; after a transient buffer grew and at each chunk,
evict LFU slots outside the current group with fenced frees until free + not-yet-landed evictions reach F, no drain.

## 2. Results

Arms against the mean of the controls P1 and P2 (spread between them: prime 0.6 %, decode ≤ 0.1 %).

### Lowest free VRAM per phase

MiB, GPU 1 / GPU 2:

| Boot | Floor | Six cold 404k | Coding prime | 25k prime | C6 decode | C1 404k | 25k | Planning greedy | Planning T = 1 | Coding guard |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 | 0 | 554 / 1128 | 618 / 890 | 1434 / 1396 | 1550 / 1552 | 3218 / 2662 | 1364 / 1426 | 516 / 440 | **20** / 376 | 1552 / 1550 |
| P2 | 0 | 540 / 1274 | 426 / 1074 | 280 / 328 | 1644 / 1550 | 4258 / 2852 | 2360 / 1550 | **44** / 400 | 540 / 194 | 1542 / 1550 |
| M1 | 768 | 598 / 692 | 864 / 1370 | 776 / 574 | 1444 / 1550 | 3558 / 2920 | 1618 / 1742 | 654 / 564 | **342** / 544 | 1682 / 1764 |
| F1 | 1536 | 1296 / 1318 | 1314 / 1322 | 1528 / 1324 | 1552 / 1554 | 3620 / 3056 | 1594 / 1580 | 1278 / **1018** | 1244 / 1332 | 1556 / 1586 |
| H1 | 2048 | 1530 / 1750 | 1602 / 1836 | 2004 / 2032 | 2122 / 2038 | 4874 / 3584 | 2486 / 2088 | **714** / 1584 | 1604 / 1846 | 1936 / 2066 |
| G1 | 1536 (v2) | 266 / 830 | 544 / 814 | 128 / 328 | 1606 / 1554 | 4202 / 2896 | 2092 / 1552 | 522 / 492 | **42** / 724 | 1556 / 1550 |
| A1 | 0, headroom 1024 | 680 / 384 | 554 / 254 | 846 / 696 | 1038 / 1040 | 3096 / 2382 | 1182 / 1100 | 306 / 298 | 396 / **280** | 1030 / 1038 |

H1's 714 MiB is one sample (23:52:41.775 UTC). At 23:52:41.742 a floor pass had topped CUDA device 0 up to 2.71 GB;
a burst of kernel-scratch and peer-staging growth then took it down within ~30 ms. The next sample read ≥ 1.5 GiB.

### Speed and misses

| Boot | Floor | Planning T = 1 s1000 / s20261210 tok/s | Misses per step | C1 404k tok/s | C6 404k tok/s | 25k tok/s | Coding guard tok/s | Planning greedy tok/s (misses per step) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| P1 | 0 | 191.3 / 181.8 | 4.303 / 3.460 | 313.4 | 588.8 | 890.4 | 564.0 | 199.5 (4.92) |
| P2 | 0 | 191.3 / 182.0 | 4.302 / 3.460 | 313.6 | 589.1 | 891.0 | 563.9 | 199.8 (4.92) |
| M1 | 768 | 191.1 / 181.6 | 4.303 / 3.461 | 313.6 | 587.6 | 891.7 | 563.1 | 199.0 (5.18) |
| F1 | 1536 | 191.0 / 181.5 | 4.295 / 3.604 | 313.8 | 589.7 | 891.6 | 563.3 | 198.4 (5.41) |
| H1 | 2048 | 191.2 / 181.8 | 4.303 / 3.520 | 313.3 | 588.1 | 890.5 | 562.5 | 199.0 (5.23) |
| G1 | 1536 (v2) | 191.1 / 181.6 | 4.302 / 3.481 | 313.8 | 589.2 | 867.0 | 562.0 | 199.8 (4.76) |

- Every decode rate is within −0.6 / +0.1 % of the control mean, except G1's 25k (−2.7 %).
- Misses per step move only in planning:
  - greedy: +5 % (768), +10 % (1536), +6 % (2048);
  - T = 1, seed 20261210: +4.2 % (1536), +1.7 % (2048).

### Prime wall time, TTFT, recoveries

| Boot | Floor | Six cold 404k | Coding prime | 25k prime | 25k prime TTFT, waves 1 / 2 | Arm 25k TTFT | OOM retries (kernel scratch) | Floor passes / v2 top-ups (slots) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| P1 | 0 | 181.5 s | 204.2 s | 23.9 s | 2.74 / 0.29 s | 0.29 / 0.28 s | 47 (6) | – |
| P2 | 0 | 180.5 s | 204.1 s | 23.6 s | 2.65 / 0.30 s | 0.29 / 0.28 s | 48 (5) | – |
| M1 | 768 | 185.3 s (+2.4 %) | 207.7 s (+1.7 %) | 23.7 s | 2.84 / 0.29 s | 0.29 / 0.28 s | 18 (0) | 112 |
| F1 | 1536 | 218.5 s (+20.7 %) | 222.7 s (+9.1 %) | 23.7 s | 2.75 / 0.30 s | 0.29 / 0.28 s | 0 (0) | 344 |
| H1 | 2048 | 220.0 s (+21.5 %) | 232.3 s (+13.8 %) | 23.6 s | 2.78 / 0.29 s | 0.29 / 0.28 s | 0 (0) | 391 |
| G1 | 1536 (v2) | 181.3 s | 205.0 s | 23.8 s | 2.70 / 0.30 s | 0.31 / 0.30 s | 34 (1) | 6,839 (47,215) |

No `recovery=exhausted`, no fault line, no request error on any boot.

### Why v1 costs prime time, and why v2 does nothing

- **v1 waits.**
  - After F1's cold prime, `/metrics` `meminfo_cache.invalidations` was 10,895 against P1's 1,047. With the
    preflight target raised from request + 512 MiB to request + 1,536 MiB, most large-scratch preflights find less
    and drain both GPUs: 9,848 extra drains, which at ~3.7 ms each would be the +37 s (estimate, not timed).
  - Its floor passes mostly report `evicted_slots=0`: the drain alone returned the memory (deferred frees, pool
    slack). Host expert loads fell (122,686 against 144,798), so the cost is not misses.
- **The threshold.** At 768 the targets stay near the free VRAM prompts already run at (+2 %, floor 342 MiB); from 1536
  on they sit above it.
- **v2 has nothing to evict.**
  - In the cold primes 4,712 of 5,146 top-ups (92 %) found no evictable slot (`transient floor: …
    evicted_slots=0`, G1 log, 22:23–22:30 UTC).
  - Boot logs: `hot set: 10460 experts loaded and pinned`, 5,250 / 5,210 per GPU of ~6,450 slots.
  - The memory that would lift the floor is in flight, not in the cache.

## 3. The harness headroom drift

`benchmarks/harness/production.env` had `WW_MOE_HEADROOM_MIB=1024`; production runs 1536 (`deploy/profiles/tp2-prefill.yml`,
CHANGELOG `v0.2.1`). Boot A1 ran it and showed the old 1.04 GiB decode floor; every later boot set 1536 in `BOOT_ENV`.
Fixed in this branch (`5aa7af03`: `production.env`, the generated `override.yml`, `tests/test_ww_env.py`
`CHANGED_AFTER_RENAME`). No other value of `production.env` differs from the profile.

## 4. Production

| Item | Value |
|---|---|
| Stopped | 12:00:57 PST (rotation tool `stop`, [workstation](../../docs/workstation.md)); no request in flight (`/metrics` `requests[]` all `done`) |
| Restored | 17:03:28 by the session driver's exit path (the same tool's `switch`, `WW_*` stripped) |
| State at 17:05 | container `white-whale`, image `white-whale:latest` = `white-whale:0f6b1b3` (`sha256:6b46d93e7946`), healthy; `/health` 200; chat direct and through LiteLLM (`DeepSeek V4.1 Flash (Rust TP2)`), `finish: stop` |
| Not changed | `white-whale:latest` not moved; `753e73e` and `989e5c0` built with `LATEST=0` for the boots only |
| Samplers | each stage killed its `nvidia-smi` by PID and logged it; none running at the end |
| Xid | 0 at the start, after every boot and at the end |

## 5. Changes in this branch

| Commit | Change |
|---|---|
| `db6d86ed` | `WW_TRANSIENT_FLOOR_MIB` v1: `src/moe/transient_floor.rs`, the paths in [section 1](#1-the-change), the prompt-chunk check (`src/model.rs`), flag registration (`src/runtime_flags.rs`, `src/env_registry.rs`), `tools/configuration.toml` + `CONFIGURATION.md`, harness `override.yml`; tests first (stubs: 6 failed) |
| `753e73ef` | floor passes log `MoE allocation floor resource=transient-floor` (OOM-retry counts stay comparable) |
| `989e5c01`, `ed93fca4` | v2 (non-blocking top-up) and its revert with the measured reason |
| `5aa7af03` | harness `production.env` headroom 1536 ([section 3](#3-the-harness-headroom-drift)) |
| records | the note, the plan, this report, raw data, ledger entry, CHANGELOG `Unreleased` |

## 6. Open items

- **Decide the target.** Either 1.4 GiB applies to decode phases only (met since `v0.2.1`), or a prompt-phase floor
  is worth ~+21 % cold-prime wall time (`WW_TRANSIENT_FLOOR_MIB=2048`: one 714 MiB sample short).
  - **Closed 2026-12-15 (the operator's decision; [review A1](../../docs/notes/review-transient-floor-and-draft-pinned-2026-12-15.md#a1-medium-the-records-do-not-state-the-decision-and-keep-it-open)):**
    the target applies to decode phases only, met by `WW_MOE_HEADROOM_MIB=1536`. Prompt phases recover by design (no
    failed allocation on 1017 or 1214). `WW_TRANSIENT_FLOOR_MIB` is not promoted and ships default 0; 768 (+2.4 %
    cold prime) is the cheap setting if other work ever shares the inference GPUs
    ([note, section 5](../../docs/notes/transient-headroom-2026-12-15.md#5-conclusion)).
- **A cheaper wait** (not built): wait only for the short device's pending deferred frees
  (`ds_free_collect(device, 1)`) instead of draining both GPUs in the preflight.
- **Something to evict in prompt phases** (not built): a smaller pinned hot set while a prompt runs, or smaller
  prompt transients; either would let the non-blocking top-up work.
- **Build-script GPU probe:** a process from the shared build target directory held GPUs 1 and 2 at 14:07 and made the
  harness refuse a boot, although this session held the GPU job lock. Builds that touch the GPU should take the lock
  or stay off GPUs 1 and 2.
