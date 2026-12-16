<!-- status: record
conclusion: Decision (2026-12-15, operator; section 5 correction): WW_TRANSIENT_FLOOR_MIB is not promoted and ships default 0; the 1.4 GiB free-VRAM target applies to decode phases only, met by WW_MOE_HEADROOM_MIB=1536 (1.50-1.55 GiB); prompt phases recover by design (no failed allocation on 1017 or 1214); floor 768 (+2.4 % cold prime) is the cheap setting if other work ever shares the inference GPUs. Original conclusion: Prompt phases dip below WW_MOE_HEADROOM_MIB because transient prompt buffers are allocated into it, and the expert cache has almost nothing evictable there (about 5,250 of ~6,450 slots per GPU are the pinned hot set; during the six cold 404k prime the cache is not even full): the short memory sits in live and idle transients and in-flight deferred frees, which only a drain returns. Built WW_TRANSIENT_FLOOR_MIB (runtime flag, default 0 = off). v1 (every transient reservation, recovery and preflight targets request + max(margin, floor)) lifts the floor at the cost of drains: 1536 -> 1.0-1.6 GiB in every phase, 2048 -> >= 1.5 GiB except one 714 MiB sample, both +21 % cold 404k prime and +9-14 % coding prime, decode and identity unchanged; 768 costs +2 % and barely moves the floor (342 MiB). v2 (non-blocking LFU top-up) measured ineffective and reverted. Not promoted: no setting reaches 1.4 GiB in every phase, and those that come close cost a fifth of cold-prime throughput.
link: ../../benchmarks/reports/session-transient-headroom-20261215.md
-->
# Transient VRAM headroom in prompt phases (2026-12-15)

Why prompt phases leave less free VRAM than `WW_MOE_HEADROOM_MIB`, the fix built for it and what it measured. For
whoever changes the expert cache's memory accounting or brackets the floor. Line numbers in sections 1–2 are
`origin/main` `0f6b1b3b`; section 3 names the branch's functions. Sections 1–3 are the proposal as written before the
GPU session; sections 4–6 were added after it ([session transient-headroom](../../benchmarks/reports/session-transient-headroom-20261215.md)).

Background: [session pack-1214-inv](../../benchmarks/reports/session-pack-1214-inv-20261215.md#2-vram-headroom-bracket)
measured 4–978 MiB free per GPU in prompt phases at every headroom and cache size, and 1.50–1.55 GiB in decode at
`WW_MOE_HEADROOM_MIB=1536`. The target is ≥ 1.4 GiB free in every phase: CUDA allocations outside the engine's
accounting (driver, cuBLAS workspace growth, `nvidia-smi`) must not fail, since a sticky CUDA error ends the process.
Corrected 2026-12-15: the target applies to decode phases only ([section 5](#5-conclusion)).

## 1. What decides free VRAM

| Mechanism | Code | What it keeps free |
|---|---|---|
| Expert cache headroom (`WW_MOE_HEADROOM_MIB`, production 1536) | `src/moe.rs:689` `expert_headroom`; `:2257` `available_slots`; `:2362` `capacity` | The cache grows only while free ≥ headroom, and a capacity check evicts back to it. A check runs when an expert must be uploaded (`WW_LAZY_CAPACITY=1`), not when a transient is allocated |
| Reservation before an allocation (`reserve`, `reserve_transient`) | `src/moe.rs:1264` `reserve_storage` | request + `TRANSIENT_MARGIN` (64 MiB, `:726`): reclaims idle pooled buffers, then evicts LFU slots |
| OOM recovery of transient f32 buffers (TP staging, pooled scratch with `WW_ASYNC_TRANSIENTS=1`) | `src/moe.rs:1200` `recover_transient_allocation`; `src/runtime.rs:777` | request + 64 MiB |
| OOM recovery of kernel scratch and peer buffers (`allocation`, `prepare_storage`) | `src/moe.rs:1897` `recover_allocation` → `:742` `Pressure::Plain` target | exactly the request (no margin) |
| Plain scratch recovery and large-scratch preflight (`WW_SCRATCH_RECOVERY_MARGIN_MIB`, production 512; `WW_SCRATCH_PREFLIGHT=1` for buffers ≥ 256 MiB) | `src/scratch_recovery.rs:35`; `src/runtime.rs:1174`, `:2358`; `src/moe/scratch_preflight.rs:102` | request + 512 MiB |
| Pooled pressure (`WW_ASYNC_TRANSIENTS=1` only, off in production) | `src/moe.rs:742` `Pressure::Pool` | request + 64 MiB (hard-coded) |
| Transient pool (`WW_TRANSIENT_POOL_MIB`, production 12288) | `src/runtime.rs:1161` | Not a reservation: the most idle bytes the pool keeps for reuse. Idle buffers count as used VRAM until a reclaim frees them |
| Prompt buffer release (`WW_PROMPT_BUFFER_RELEASE=1`) | `src/model.rs:1811` | Frees the grow-only prompt buffers (3–7 GiB per prompt in the inv session) after a prompt; the cache then grows back to its headroom |

`WW_MOE_HEADROOM_MIB` therefore covers the steady state only. A transient allocation can take that headroom:

- **Optimistic allocations reserve nothing.** With `WW_RESERVE_ON_FAIL=1` (production) pooled scratch under 256 MiB
  allocates first (`src/runtime.rs:2588`, `:2718`). Kernel scratch (`src/moe.rs:2024`) and the peer link's
  buffers (`src/moe.rs:8098`, `native/moe.cu:3221` `grow_peer_buffer`, sized in native code) also allocate first.
  An allocation that fits succeeds and leaves free − request, down to a few MiB.
- **Reservations keep 64 MiB.** TP staging (`src/parallel_dense.rs:270`) reserves request + 64 MiB. Inv session
  boot A1, 08:48:16: 1,325 MB requested with 1,350 MB free, 284 slots evicted; the sampler read 36 MiB on GPU 1.
- **Recoveries keep 0–64 MiB.** An OOM of kernel scratch or peer staging evicts until the request fits. The inv
  session's boots had 45–74 recovered retries each, all of this kind.
- **The cache does not restore the headroom at once.** The next capacity check that needs an upload evicts back to
  the headroom. In the six cold 404k prime the cache sits at its 80 GiB budget, so free is set by the transients alone
  and swings between ~0.5 and ~3.9 GiB from second to second (inv session boot B1, `vram.csv`).

## 2. Options

| Option | Effect on the dip | Cost | Verdict |
|---|---|---|---|
| Larger `WW_MOE_HEADROOM_MIB` | None in prompt phases (inv session: 1536 lifts decode only) | — | Already measured |
| Smaller `WW_MOE_CACHE_GIB` | Partial (planning greedy 104 → 528 MiB at 79 GiB) | +15–18 % expert misses | Rejected (inv session) |
| Pre-reserve the staging buffers at boot | Removes the staging part | 3–7 GiB of VRAM held in decode: the cache loses the same, as at 79 GiB or worse; decode ran ~10 % slower with idle prompt buffers held (`src/runtime.rs:2333`) | Rejected without a run |
| Configurable `TRANSIENT_MARGIN` only | Reservations of TP staging and dense / attention / index growth | Leaves the optimistic sites and the no-margin recoveries as they are | Incomplete |
| **Transient floor `WW_TRANSIENT_FLOOR_MIB`** | Every Rust-side transient allocation leaves the floor free; native-only growth caught at the next prompt chunk | Evicts LFU experts in prompt phases when free is short; the cache grows back after the prompt | **Proposed** |

## 3. Proposal: `WW_TRANSIENT_FLOOR_MIB`

Whole MiB, 0–65536, default 0 (off: every path keeps today's margin, so flags-off is today's behaviour exactly).
Runtime-switchable: read at each allocation and chunk boundary, no memory is sized from it. With floor `F > 0`:

| Path | Today | With floor F |
|---|---|---|
| `reserve_storage` default target | request + 64 MiB | request + max(64 MiB, F) |
| `recover_transient_allocation` | request + 64 MiB | request + max(64 MiB, F) |
| `recover_allocation` (kernel scratch, peer buffers) | request | request + F |
| `Pressure::Pool` margin | 64 MiB | max(64 MiB, F) |
| Scratch recovery and preflight margin | `WW_SCRATCH_RECOVERY_MARGIN_MIB` | max(that, F) |
| Optimistic pooled scratch (`WW_RESERVE_ON_FAIL=1`, < 256 MiB) | no reservation | `reserve_transient` first |
| Kernel scratch growth | allocate, recover on OOM | free ≥ request + F first, else the pressure pass |
| Peer buffer growth (size known only in native code) | allocate, recover on OOM | after a growth: free ≥ F, else the pressure pass |
| Start of each prompt chunk (`prefill_apply`) | nothing | per device: free ≥ F, else the pressure pass (catches native growth the Rust paths do not see) |

- The pressure pass is the existing one (`release_pressure`): idle pooled scratch and the idle peer index first, then
  LFU expert slots behind their lifetime fences; pinned and in-flight slots stay.
- Eviction changes which experts sit in VRAM, not how any expert is computed. Greedy outputs stay bit-identical by
  construction (the inv session's 79 GiB arm evicted more and kept every hash); the bracket's identity gate checks it.
- Not in `PROMPT_NUMERICS_FLAGS`: it moves memory only (CONTRIBUTING, prefix-tier epoch).
- Expected cost: more expert misses right after prompt phases, refilled once the prompt buffers are released. The
  bracket measures misses per step, decode tok/s, prime wall time and the 25k TTFT.

## 4. What the session measured

Plan: [transient-floor](../../benchmarks/harness/plans/transient-floor.md). Boots with the flag set at boot (the prime
phases need a cold tier), production settings incl. `WW_MOE_HEADROOM_MIB=1536`, 1 s `memory.free` per GPU. Full
tables: [report](../../benchmarks/reports/session-transient-headroom-20261215.md#2-results).

| Arm | Lowest free per phase (MiB, worst GPU) | Cold 404k prime | Coding prime | Decode, 25k, identity |
|---|---|---:|---:|---|
| Controls P1, P2 | 20–44 in planning, 280–618 in primes; decode 1,542–1,644 | 181.5 / 180.5 s | 204.2 / 204.1 s | reference |
| v1, floor 768 (M1) | 342 (planning T = 1), 574–864 in primes | +2.4 % | +1.7 % | flat, identical; planning greedy misses +5 % |
| v1, floor 1536 (F1) | 1,018 (planning greedy); every phase ≥ 1,018 | +20.7 % | +9.1 % | flat, identical; planning greedy misses +10 % |
| v1, floor 2048 (H1) | 714 (one sample in planning greedy); every other phase ≥ 1,530 | +21.5 % | +13.8 % | flat, identical; planning greedy misses +6 % |
| v2, floor 1536 (G1) | 42 (planning T = 1), 128 (25k prime) | flat | flat | 25k −2.7 %, identical |

- **v1 pays in drains.** Raising the large-scratch preflight target (request + 512 MiB in production) to the floor
  makes most preflights find less than the target and drain both GPUs: meminfo invalidations after the cold prime
  1,047 → 10,895. Its 344 (1536) and 391 (2048) logged floor passes mostly evicted nothing: the drain itself returned
  the memory (deferred frees, pool slack). OOM retries 47–48 → 0.
- **The cost has a threshold.** At 768 the targets stay near the free VRAM prompts already run at (+2 %, and the
  floor barely moves: 342 MiB); from 1536 on they sit above it and nearly every large preflight drains (+21 %).
- **v2 finds nothing to evict.** In the cold primes 92 % of its top-ups found no evictable slot: the pinned hot set
  fills ~5,250 of ~6,450 slots per GPU and the cache holds 11.5–12.2k of 12.9k slots, so the shortfall is not in the
  cache. Over the boot it evicted 47,215 slots for nothing. Reverted on the branch.

## 5. Conclusion

- The prompt-phase floor is not an expert-cache setting: the memory sits in transients and in-flight frees. Waiting
  for them (v1) works but costs a fifth of cold-prime throughput above ~1 GiB.
- Not promoted: no arm keeps ≥ 1.4 GiB in every phase (2048 misses by one 714 MiB sample), and the arms that come
  close cost +21 % cold-prime and +9–14 % coding-prime wall time.
- The flag stays on the branch, default off, runtime-switchable: an operator who needs the margin (a desktop on the
  inference GPUs) can set 2048 and accept the prime cost.

**Correction (2026-12-15, the operator's decision; [review A1](review-transient-floor-and-draft-pinned-2026-12-15.md#a1-medium-the-records-do-not-state-the-decision-and-keep-it-open)):**

- `WW_TRANSIENT_FLOOR_MIB` is not promoted and ships default 0.
- The 1.4 GiB free-VRAM target applies to **decode phases only**. `WW_MOE_HEADROOM_MIB=1536` meets it (1.50–1.55 GiB,
  `v0.2.1`).
- Prompt phases recover by design: the pressure pass and OOM recovery return the memory; no allocation failed on the
  1017 or the 1214 pack. "No arm keeps ≥ 1.4 GiB in every phase" is therefore not the reason for the verdict, and
  the target question is closed.
- The floor is an operator option, not a fix for a missed target. If other work ever shares the inference GPUs, 768
  is the cheap setting (+2.4 % cold 404k prime, +1.7 % coding prime; lowest free 342 MiB); 2048 keeps ≥ 1.5 GiB but
  for one sample, at +21.5 % / +13.8 %.

## 6. Follow-ups (not built)

| Idea | Why it might work | Reopen trigger |
|---|---|---|
| Wait only for the pending frees of the short device (`ds_free_collect(device, 1)`) instead of draining both GPUs | v1's passes mostly needed the deferred frees, not the drain of both devices | a floor ≥ 1.4 GiB is required in prompt phases |
| A smaller pinned hot set during prompts (or unpin a share while a prompt runs) | gives the cache something to evict, so a non-blocking top-up (v2) has slots | same |
| Smaller prompt transients (staging, scratch) or `WW_TRANSIENT_POOL_MIB` below 12288 | less memory in live and idle transients | a prefill-throughput budget is available |
