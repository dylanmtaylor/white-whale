<!-- status: open
conclusion: Proposal. Prompt phases dip to 4–978 MiB free because transient prompt buffers (TP staging, peer staging, kernel and pooled scratch) are allocated into the expert cache's headroom: most allocations reserve nothing (optimistic) or only 64 MiB (`TRANSIENT_MARGIN`), and the OOM recovery of kernel scratch and peer buffers evicts to exactly the request. `WW_MOE_HEADROOM_MIB` only bounds the cache's own growth. Proposed: `WW_TRANSIENT_FLOOR_MIB` (runtime flag, default 0 = today's behaviour): every transient reservation, recovery and preflight targets request + max(its margin, floor), the optimistic sites reserve first, peer buffers and each prompt chunk top up afterwards. Residency only; outputs unchanged by construction.
link: ../../benchmarks/reports/session-pack-1214-inv-20261215.md#why-the-prompt-phases-do-not-move
-->
# Transient VRAM headroom in prompt phases (2026-12-15)

Why prompt phases leave less free VRAM than `WW_MOE_HEADROOM_MIB`, and the proposed fix. For whoever changes the
expert cache's memory accounting or brackets the floor. Line numbers are `origin/main` `0f6b1b3b`.

Background: [session pack-1214-inv](../../benchmarks/reports/session-pack-1214-inv-20261215.md#2-vram-headroom-bracket)
measured 4–978 MiB free per GPU in prompt phases at every headroom and cache size, and 1.50–1.55 GiB in decode at
`WW_MOE_HEADROOM_MIB=1536`. The target is ≥ 1.4 GiB free in every phase: CUDA allocations outside the engine's
accounting (driver, cuBLAS workspace growth, `nvidia-smi`) must not fail, since a sticky CUDA error ends the process.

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

## 4. Bracket

Plan: [transient-floor](../../benchmarks/harness/plans/transient-floor.md). Arms are boots (the prime phases need a
cold tier), with the flag set at boot: control (0), 1536 (the decode headroom), and 768 if 1536 costs.
