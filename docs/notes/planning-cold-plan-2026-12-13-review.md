<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/planning-cold-plan (5a1d2648, b4455484 on main a97e1dda). g1 tooling is correct and reproducible: cold-local.json and sim.txt re-run byte-identical. The simulation is an optimistic in-sample screen; a coding hold-out proxy shows how much in-sample scoring flatters a plan. g2 is safe to merge default-off. Its retreat rests on the existing reserve, preflight and pressure-pass paths, and adds no allocation class that today's long-context state does not already meet. Two design claims are wrong for the production profile: the TP2 rank-shard retreat never runs (WW_FULL_TAIL_ROWS=524288), and capacity_free_mib holds no pooled slot slack. So g2 will very likely be inert at planning-after-prime (1.0-1.4 GiB free against a 3 GiB floor). Fixes on review/planning-cold-plan-fixes. CPU tests: engine 775 passed, Python 366 passed (5 skipped) before fixes.
link: planning-gap-round2-2026-12-13.md
-->
# Review: planning-weighted cold plan (g1) and adaptive expert-cache cap (g2), 2026-12-13

Independent review of `origin/feature/planning-cold-plan` (`5a1d2648`, `b4455484`, on main `a97e1dda`).

- Design under review: [round-2 note, "g1 and g2 built"](planning-gap-round2-2026-12-13.md#g1-and-g2-built-2026-12-13).
- GPU plan: [planning-cold-plan.md](../../benchmarks/harness/plans/planning-cold-plan.md).
- Fixes: branch `review/planning-cold-plan-fixes`.

**Verdict: MERGE-with-fixes.**

- Every new flag defaults off, the plan file is not referenced by the profile, and the tools are host-side.
- The fixes below are documentation truthfulness plus one input-validation hole. No design change is needed before
  merging.
- Two findings change what the GPU session should expect from g2 (findings 1 and 2).

## Checks run

| Check | Result |
|---|---|
| `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (branch head) | 755 + 6 + 14 = **775 passed**, 0 failed (123 ignored) |
| Same, on the fixes branch | not re-run: a GPU session (`white-whale-bench`) held the host; the Rust changes are comments only |
| `python3 -m unittest discover -s tests` | **366 passed** (5 skipped); 367 on the fixes branch (one new test, one extended) |
| `check_links`, `check_names`, `gen_configuration --check`, `gen_notes_index --check` | clean |
| `run_sim.sh` re-run | `sim.txt` and `plans/cold-planning.json` byte-identical; the `cold-local.json` reproduction prints "identical" |
| `DS4_` literals, the rotation tool's name, `sk-` in the diff | none |

## Findings, by severity

| # | Severity | Where | Finding | Failing scenario | Status |
|---|---|---|---|---|---|
| 1 | Medium (design claim) | `adaptive_cap.rs` header, `configuration.toml`, note "Hook points" | "TP2 prompt rank-shard checks use the plain budget, so a long prompt's first MoE layer returns the cache to 80 GiB" does not hold in production | The profile sets `WW_FULL_TAIL_ROWS=524288`, so `prompt_full_path` is true for every prompt shorter than 524,288 new tokens. No rank-shard capacity check runs, and prompts run the full-slot check, where the adaptive rule *grows* the cache. Six 404k prompts arriving while the cache is above budget get room only from the KV reserve + retry, the scratch preflight (>= 256 MiB, drains and trims) and the pressure passes. That is enough (finding 3), but the documented retreat is dormant. The note's "remaining risk" about mixed steps regrowing per TP2 chunk is dormant for the same reason | Docs fixed (code comment, flag text) |
| 2 | Medium (expected value) | note "The room is the open number"; API.md `capacity_free_mib` | Production's capacity check counts no pooled slot slack. `count_slot_slack(async_transients=false, slot_async=true, cache_budget, Default)` is false unless `WW_POOL_SLACK_FREE=1` (`native/pool_pressure.h`). `capacity_free_mib` is the driver's free bytes (or the `WW_MEMINFO_CACHE` estimate), not "slack included" | Session U's 1.0–1.4 GiB free per GPU at planning-after-prime is the whole room. That is below headroom + reserve (1 + 2 GiB), so `slots_above_budget` returns `None` and g2 does nothing in the target regime. The plan's room probe will very likely kill g2. Lowering the reserve to make room removes the margin the safety argument rests on | API.md wording fixed; expectation recorded here |
| 3 | Low–Medium (safety, pre-existing) | `MoeCache::reserve_storage` (non-async-transients branch); `runtime.rs` dense upload (`linear`, ~3777) and grouped projection growth (~4051) | In production an evicted slot is a `cudaFreeAsync` into the default mempool (`WW_SLOT_ASYNC_ALLOC=1`, release threshold 256 MiB). `reserve` evicts but neither syncs nor trims, so a following plain `cudaMalloc` does not see those bytes until a synchronize. Dense weight uploads and grouped projection growth rely on `reserve` alone and have **no OOM retry** | A lazily first-used dense matrix (or a batch widening) after the cache has grown meets ~3 GiB free instead of today's short-context free. Sizes are MiB-scale and the warm-up uploads what it exercises, so a failure needs a first use after growth with less than its size physically free. The same path already runs at long context today with only the 1 GiB headroom free. g2 adds no new class, only moves short-context states to the 3 GiB floor | Not fixed (pre-existing; a retry through `recover_transient_allocation` would close it for both levers) |
| 4 | Low (simulation honesty) | note "Verdict (predicted, in-sample)", ledger item 3 | The 24–41 % range is in-sample, and its calibration is a fit. `--rows` and `--draft-slots` are two free parameters tuned to the two measured numbers (distinct per pass, misses per step), so "15.85 vs 15.7–16.3" and "6.34 vs 6.3–6.6" match by construction. The plan is built from and scored on the same seed-1000 counts | Coding hold-out proxy (this review, same settings, drafter 288): `cold-local` (built on Nov 29) scores 0.38 misses per step on Nov 29 but **2.23** on the S1 404k-coding counts. A plan built on S1 scores 1.99 on S1 but 0.68 on Nov 29. A plan scored on its own counts looks several times better than on another recording of the same workload class, so the 35 % will shrink on seed 20261210. The note says this ("can only be lower"), and the plan's hold-out screen (skip g1 below 30 %) is the right gate | Recorded; plan already gates |
| 5 | Low (reporting) | note table "Coding fixture after planning" | "Coding misses 0.54 → 1.15" compares second halves. Over the whole coding phase after a planning warm-up the planning-weighted plan has **1.84** misses per step (the LFU refilling); local stays 0.54 | A coding session right after planning pays the transient, not 1.15 | Recorded |
| 6 | Low (input validation) | `tools/make_plan.py` `parse_input` | `x.json:inf` was accepted; `inf * 0` gives NaN scores, and NaN breaks the sort, so the plan is arbitrary. All-zero weights gave a plan ordered by (layer, expert) only | `make_plan.py a.json:inf b.json:1 4900` | Fixed + tests |
| 7 | Low (code hygiene) | `src/moe.rs` ~4338 | The new wrappers were inserted between `/// WW_EXPERT_BALANCE_BIAS ... for the runtime registry.` and `valid_balance_bias`, so the adaptive wrapper carried the balance doc line | — | Fixed |
| 8 | Low (perf, one-time) | `DeviceCache::capacity` | A flip of `WW_MOE_CACHE_ADAPTIVE` to 0, or a large drop in free VRAM, evicts every slot above the budget in one check (up to ~1,290 slots at +16 GiB). Each eviction is `mirror_slot` + `cudaFreeAsync` inside a step. With the flag off and no miss, the extra slots stay until the next miss (harmless; `above_budget` shows them) | One slow step after the flip | Recorded |
| 9 | Low (tests) | `adaptive_cap.rs` tests | The unit tests cover the pure rule and the runtime-flag plumbing well (grid invariant, parsers, flips, reset). Nothing on CPU exercises the hook inside `DeviceCache::capacity` (it needs CUDA). The GPU session is the only test of the integration | — | GPU gate below |

## g2 safety, item by item

- **Growth bound.** `slots_above_budget` keeps `resident + free − c·slot >= headroom + reserve` (unit-tested over a
  grid). `free` is measured before reclaim. Under `WW_MEMINFO_CACHE=2` it can be the in-step estimate, whose error
  bound is headroom / 2 (512 MiB), so the worst case is ~2.5 GiB free after growth, not 3.
- **Retreat is synchronous on the host, stream-ordered on the device.** Evictions in `capacity` and `reserve` call
  `ds_slot_free` → `cudaFreeAsync` on `ds_stream()`. The bytes return to the slot pool, which the next slot
  allocation reuses at once. Plain `cudaMalloc` sees them only after a synchronize (pool above 256 MiB is released) or
  the pressure pass (`ds_slot_pool_release`: drain both GPUs, trim to 0).
- **Allocation sites** (enumerated over `native/` and the Rust callers):
  - **With an OOM retry through the pressure pass, which makes physical room:** expert slots; the transient pool;
    the decode arena; attention / KV `Buffer::grow` (reserve + `recover_scratch`); dense scratch; TP staging; MoE kernel
    scratch; peer link buffers; prompt and decode descriptors; the cold ring (3.17 GiB, lazy, once); cold scratch; the
    slot table; split-select state; the TP2 peer index (falls back to owner-only).
  - **`reserve` only, no retry:** dense weight uploads (lazy, first use); grouped projection growth (finding 3).
  - **Unprotected, boot or lazy once:** cuBLAS / cuBLASLt handles, hop landings, upload ring. Created at boot or by the
    warm-up, before any growth.
  - **Not in production:** MoE CUDA graphs, decode graphs, lanes, CP index, cpuexp.
- **Six prompts arriving while grown.** Each prompt's KV is sized at its first chunk and grows with reserve + retry.
  Large scratch goes through the preflight (drain + trim + evict until bytes + 512 MiB are free). The worst state
  g2 creates (free = headroom + reserve) is above today's long-context floor (free = headroom), so every path that
  survives the C6 404k prime today has more slack here. Remaining exposure: finding 3 only.
- **TP2.** Each GPU grows on its own free VRAM. Peer buffers grow on the buffer's device with a retry after that
  device's pressure pass, and evicted-slot reads by the peer are already fenced (`protect_full_layer`, slot-lifetime
  fences). Nothing new.
- **Flag off while above the budget.** The next full-slot check (the next miss) evicts down to the budget (finding 8).
- **`WW_MOE_CACHE_MAX_GIB` above the card.** Harmless: the room term bounds growth; the validator caps at 1,024.
- **Off-path cost.** One `settings()` read (three relaxed cell loads + `OnceLock`) and one relaxed store per full-slot
  check; the arithmetic of the rule is skipped. Negligible, but the off path is not byte-identical code.

## g2 identity

- Decode: residency only. Misses already vary between runs (LFU history) while the greedy identity hashes hold. A miss
  takes the fetch-split path, which the production hashes already exercise.
- Prompts (production: every prompt on full slots, finding 1):
  - Growth changes which cold-plan experts are resident. Under `WW_COLD_RESIDENT_FIRST=1`, wide groups then take
    those from a slot instead of the ring. Bit-exact by construction and measured
    ([review](cold-resident-first-2026-12-11-review.md), session L), so identity holds through that gate.
  - Narrow groups use slots either way (an upload on a miss: the same bytes).
  - The full versus rank-shard choice depends on token count only (`prompt_full_path`), never on residency.

## g1 correctness

- **`make_plan.py`.** One file gives the old ranking (score, layer, expert) and the old tie order. Several files are
  each normalised by their own total of `W·decode + prompt`, so weights are workload shares. That total is dominated
  by decode at W = 50, so "equal say" is in decode-weighted terms. The output adds `inputs` / `summary` fields the
  engine ignores. `--out` still defaults to the production plan path (pre-existing; pass `--out` explicitly).
- **Reproduction.** Re-run: the `cold` mapping equals `plans/cold-local.json` (the `source` string differs: `50` vs
  `50.0` and the stats path).
- **Boot-only `WW_COLD_PLAN`.** Correct: the plan decides what is copied into pinned host memory and which experts
  are loaded and pinned in VRAM at startup (`WW_HOT_PIN=1`).

## What the GPU session must gate on

1. **Room first** (plan step 2.1): read `capacity_free_mib` per GPU. Expect about 1.0–1.4 GiB at planning-after-prime
   (finding 2); kill g2 below 1 GiB of room beyond headroom + reserve, as planned. Do not lower the reserve to
   manufacture room without re-running guard 3.
2. **g1 hold-out screen** (plan step 1) and the 40 % kill line on **measured** `expert_cache.misses` per step at both
   seeds, never on the simulation.
3. **g2 guard while grown:** run `c6` (six 404k) **immediately after** a G planning half, with
   `expert_cache.above_budget > 0` recorded at the start of the phase (no reset, flag still on). Gate:
   - no `upload`, `grouped projection`, `MoE allocation OOM` or `recovery=exhausted` lines;
   - `errors.oom_retries` reported;
   - the `.vram` floor >= control − 100 MiB;
   - Xid count unchanged.
4. **Flip-off drain:** set `WW_MOE_CACHE_ADAPTIVE=0` while `above_budget > 0`; at the next half `above_budget = 0` and
   no recovery lines.
5. **Prompt identity while grown:** `plan1` greedy = `2bb91304ddcd` on a G arm with `above_budget > 0` and
   `cold_from_cache` higher than in the control (growth exercised the slot path). T = 1 per-task texts identical to the
   adjacent control at the same seed.
6. **g1 boot B:** cold prime identity as planned (new plan, so new ring/slot membership); coding guards against
   finding 5's transient (`c1` right after a planning phase).

## Fixes (branch `review/planning-cold-plan-fixes`)

| Fix | Files |
|---|---|
| Rank-shard retreat documented as dormant under the production `WW_FULL_TAIL_ROWS`; slot-pool semantics of `reserve` stated | `src/moe/adaptive_cap.rs` (comments), `tools/configuration.toml`, `CONFIGURATION.md` |
| `capacity_free_mib`: driver free, slack only with `WW_POOL_SLACK_FREE=1` / `WW_ASYNC_TRANSIENTS=1`, may be the meminfo estimate | `API.md` |
| "six-404k floor is untouched" replaced by what the argument covers and what the GPU guard must show | `tools/configuration.toml`, `CONFIGURATION.md` |
| Weights must be finite; all-zero weights refused (+ 2 tests) | `tools/make_plan.py`, `tests/test_make_plan.py` |
| Doc comment of `valid_balance_bias` restored to its function | `src/moe.rs` |

Open, design-level (not done here): give dense weight uploads and grouped projection growth the same OOM retry as
`Runtime::buffer` (`recover_transient_allocation` → pressure pass). That would close finding 3 for g2 and for
today's long-context state.
