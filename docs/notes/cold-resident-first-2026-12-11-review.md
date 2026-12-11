<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/cold-resident-first (16fc3b28, base f08f3a38), merged with main d976e898 as review/cold-resident-first-rebased. Bit-exactness holds by construction: the slot and the ring hold the same full-slot bytes, both paths run recipe_group<intermediate> with per-row work, and the GEMM's work items are (projection, job, 128-column tile) with the full K, so CTA cap, job order and stream do not change a bit. The eviction guard, the stream ordering of in-place slot reuse and the decode path are correct. One fix pushed (aa1c90fb): borrowed slots are now released when a group fails. One harness gap must be closed before the bracket: gate 1 (plan step 6) replays step 2's prompts on the same boot, so prefix reuse serves most of the prefill and the gate barely runs the flag. CPU tests: 628 + 14 passed; Python 294 run, 3 fail (on main too).
link: turn-ttft-floor-and-own-output-2026-12-11.md
-->
# Review: resident-first cold experts (`WW_COLD_RESIDENT_FIRST`, 2026-12-11)

Independent review of `origin/feature/cold-resident-first` (`16fc3b28`, base `f08f3a38`), diffed against its base.

- Design under review: [turn-ttft-floor-and-own-output-2026-12-11.md](turn-ttft-floor-and-own-output-2026-12-11.md) §1 and §1.4 "Built".
- Bracket plan: [turn-ttft-round2.md](../../benchmarks/harness/plans/turn-ttft-round2.md) phase 1.

**Verdict: MERGE-with-fixes.**

- Merge `review/cold-resident-first-rebased`, which contains:
  - the branch;
  - `origin/main` `d976e898` (merge `97619c83`; the only conflict was `CONFIGURATION.md`, regenerated);
  - fix `aa1c90fb` (finding 2).
- Before phase 1 runs, close the gate 1 gap in finding 1 and run the GPU identity test in "First GPU test".

## Findings, by severity

| # | Severity | Where | Finding | Status |
|---:|---|---|---|---|
| 1 | Medium (harness) | `benchmarks/harness/plans/turn-ttft-round2.md` steps 2 and 6 | Gate 1 (bit-exact) replays the step 2 `P` H1 prompts on the same boot after the flip. The private prefix tier still holds step 2–4's snapshots, which were computed under `0`/`probe`. Under `1`, step 6 restores them and prefills only the uncached tails, so most of the KV the hashes depend on never ran under `1`. `cold_from_cache > 0` shows the flag took effect, not that it covered the prompt. The hashes can match even if the slot path differs. | Open: make step 6 prefill cold (see below) |
| 2 | Low | `src/moe.rs` `run_group` (branch lines 7478–7596) | `device.borrowed` was cleared only on the success path. A group that failed after borrowing kept those keys unevictable until the next wide group on that device. Failure points: `ensure_cold_stream`, `ds_cold_stage`, `prepare_cold_scratch`, `ds_recipe_group_cold` and `ensure_scratch`, all OOM-type. Failing scenario: an OOM in `ensure_scratch` on a long prompt, then the request fails and the engine decodes the other sessions. Decode eviction and `evict_reservation_slot` (OOM recovery) skip up to one layer's resident cold experts, which are the LFU-coldest slots and so the best victims, just when recovery needs them. Outputs do not change (residency is not numerics); performance and recovery do. | **Fixed** `aa1c90fb`: `DeviceCache::with_borrowed` releases on every exit. The test `borrowed_slots_are_not_evictable_and_peek_changes_no_lfu_state` now covers the success and the error exit |
| 3 | Low (counters) | `src/moe.rs` `run_group`, `phase::COLD_HITS` | `cold_hits_x1000` on the `prefill-timing` line used to count every cold-plan expert of a wide group. It now counts only ring reads (`cold_from_host`). Under `0`/`probe` the count is unchanged; under `1` it drops by `cold_from_cache`. A report that compares `cold_hits` between Lp and LA sees the drop as a mechanism, not as fewer cold experts. Use `cold_from_cache + cold_from_host` as the total. | Doc note for the bracket report |
| 4 | Low (doc precision) | `tools/configuration.toml` note | The note says "slots of cold experts are filled from the pinned copy". That holds under the default `WW_COLD_UPLOAD_PINNED` (on unless `0`). With `=0`, the slot is filled from the checkpoint by `ds_moe_upload_parts` or `ds_moe_stage_full_fill`. Both use the same index and size tables (`{0,2,1,3,4,7,8,5,6}`) as the fill that built the pinned copy, so the bytes are still identical. The claim stays true; only the stated reason is narrower than the code. | Optional wording |
| 5 | Info | `parse_cold_resident_first` vs `valid_cold_resident_first` | The boot parse trims (`" 1 "` → on), but `/admin/flags` rejects `" 1"`. The tests pin this on purpose, and it is harmless. | — |
| 6 | Info | commit message | "The value is read once per prompt step": the code reads it once per `run_group`, i.e. per device, per layer and per slice (`WW_PROMPT_GROUPS=4` in production). This is equivalent because the cell changes only between engine calls (`RuntimeFlags::service` runs at step boundaries). The configuration note states it correctly ("once per wide prompt group"). | — |

**Closing finding 1** (any one of these):

- Step 6 runs on a fresh boot under `1`, like step 24's guards, against step 2's hashes.
- Step 6 uses prompts with a new prefix.
- The tier is cleared between steps 4 and 6, and the step 6 report shows prefill rows equal to step 2's. Better, `cold_from_cache + cold_from_host` within a few percent of step 2's `cold_from_host`.

Gates 2 and 3 boot fresh and are not affected. The same caveat applies to any runtime flip of this flag in production before identity is shown. `idle_only` keeps two values out of one live session, but stored snapshots made under one value are restored under the other. This is harmless if the path is bit-exact, which is exactly what gate 1 must show.

## 1. Bit-exactness: holds by construction (GPU gate still pending)

| Question | Answer | Evidence |
|---|---|---|
| Same bytes, same layout | Yes | `SLOT_BYTES` (`src/moe.rs:50`) = `FULL_SLOT_BYTES` (`native/recipe_prefill.cu`) = 3 × (trellis + (H + I) × 2). The pinned copy is filled by `ds_moe_stage_full_fill` (`load_cold_plan`). A slot is filled by a DMA of that copy (`ds_moe_copy_h2d_async`, default), by `ds_moe_stage_full_fill` from the checkpoint, or by `ds_moe_upload_parts` with the identical part order and sizes. There is no header, padding or per-slot metadata: the kernel reads the three trellises at `expert + p × trellis_bytes` and the six fp16 scale vectors at `suh`/`svh` offsets. No path rewrites a full slot in place (rank shards are separate keys, `SlotFormat::Rank`). |
| Same kernel instantiation | Yes | Hot: `ds_moe_run_dev(fused = 3)` → `ds_recipe_group` → `recipe_group<intermediate>(…, ds_lane_or_legacy(), max_ctas = 0)`. Ring: `ds_recipe_group_cold` → `recipe_group<intermediate>(…, c->stream, cold_ctas())`. Same template, same `dof_gemm_kernel<DOF_S8B,3,2,2,1>`. |
| Grid / CTA cap | No effect on values | `recipe_gemm` is persistent: one atomic work queue, and an item is (GEMM g, job, 128-column N tile) with the **full K inside one CTA** (recipe `dof_gemm.cu` header). The CTA count only decides which CTA takes an item, not how it is summed. Production runs `WW_COLD_CTAS=0` anyway. |
| Job order inside the group | No effect | Moving an expert from the ring list to the hot list changes the row indices of the group's scratch only. Every stage is per row or per (row, 128-column slab): `recipe_rows`, `k_gather_blk` (per-row, per-slab scale), the GEMM items, `k_guad_blk`, `k_d_out` (one warp per (row, slab), into the row's own zeroed `compact` row, so the "atomic" adds one value to 0), `recipe_scatter` (a plain store to `weighted[output]`). Each route has a unique `output` (`token × top_k + rank`, or the compact index in route order, both unchanged: tests `wide_groups_…`, `compact_outputs_…`). The per-token reduce afterwards reads fixed slots in rank order. |
| fp32 accumulation | Unchanged | It happens only inside a GEMM item (K loop, S8B per-slab dequant) and is independent of grouping. |
| Inputs | Same | Both paths use `self.input(staged, recipe)` and the same output buffer. The cold side stream is ordered after the legacy stream (`ready`) and the legacy stream after it (`done`), so the two write disjoint rows of one buffer. |

## 2. Races and lifetimes: correct

- **Within the group:**
  - Pass 1 does every `acquire` (LFU touch or upload, with its evictions); pass 2 peeks afterwards. A slot that pass 1 evicted is no longer in `slots`, so the peek sends that expert to the ring. Pass 2 cannot see a slot that pass 1 is about to reuse.
  - Between the peek and the issue, the only evictions are allocation recoveries: `ensure_cold_stream`, `prepare_cold_scratch`, `ensure_scratch`, all with `group_start`. Borrowed slots have stamps ≤ `group_start` and would be candidates; `can_evict_key` excludes them, and so does `evict_reservation_slot` (it goes through the same predicate).
  - `recipe_group`'s own scratch growth is a `cudaMalloc` plus a deferred free, not a cache eviction.
- **After the issue (a later slice or layer evicts the slot):**
  - The released slot is ordinary again. An in-place reuse fills it on `ds_stream()`, the legacy stream: `ds_moe_copy_h2d_async`, `ds_moe_stage_full_commit`, or `cudaMemcpy` in `ds_moe_upload_parts`. The hot group runs on that same stream, so the refill is ordered after the kernel *completes*, exactly as for any stamped slot of an earlier layer.
  - `WW_FETCH_SPLIT` copies wait on a fork event recorded on the legacy stream at the call.
  - With `WW_PROMPT_LANES=2` or async transients, in-place reuse is disabled and `ds_slot_free` fences against every stream.
  - Lanes share `DeviceCache`, but `run_group` holds it `&mut` from acquire to issue, so `borrowed.clear()` at a group's start cannot cut into another lane's window.
- **Promotion prefetch** (`promote_after`, `before` = an event recorded before the layer's attention): it does not run on prompt steps (`prefetch_start`/`prefetch_issue` return early on `target_prefill`), so it never meets a borrowed slot. A future change that enables it on prompt steps would need the `borrowed`/stamp review again.
- **`probe`:** one `HashMap` lookup per cold expert and relaxed atomics. No CUDA call and no sync.

## 3. Decode unaffected: confirmed

- `recipe_eligible = rt.target_prefill && batch >= 128 && Backbone` (`src/moe.rs` `Dispatch` construction). `split_cold` requires it, and `mode` is forced to `Off` without it.
- Decode and verify steps (`target_prefill` false) and prompt steps under 128 rows:
  - run `group_lists(split_cold = false)`, which is the old loop: every expert acquired in route order, same jobs, same rows;
  - never read the cell;
  - never peek.
- What remains on those paths is `borrowed.clear()` on an empty set and `borrowed.is_empty()` in `can_evict_key`. Both are no-ops.
- Wide groups under `0`/`probe`: the acquire order changed (non-cold experts first, then the deferred cold ones). The old in-order acquire of a cold key returned the pinned pointer before touching any state (the `clock`, LFU and upload come after the early return), so the sequence of cache-state changes is identical.
- Under `1`, LFU state is unchanged too (peek only). Residency can differ only through the guard, if an allocation recovery inside the group window picks another victim. Residency does not enter numerics, so decode identity hashes are unaffected.

## 4. Runtime flip: complete

- `idle_only: true` goes through the shared `RuntimeFlags::adopt` refusal. `busy` = `active != 0 || !waiting.is_empty()` (`src/api/scheduler.rs`, `flags.service`), serviced only at a step boundary. All-or-nothing: the refusal happens before any cell changes.
- The test `cold_resident_first_switches_at_runtime_on_an_idle_engine` is real. It drives `adopt_global` busy (Busy, the cell untouched) and idle (each value reaches `moe::cold_resident_first()` as the boot parse), checks the 400 text for invalid values, and resets to boot.
- The prefix-tier caveat is in finding 1.

## 5. Interactions

| Setting | Effect |
|---|---|
| `WW_HOT_PIN=1` (production) | Hot-pinned experts are acquired in pass 1 as before. A cold-plan expert that is also pinned is peeked like any resident slot; pinned slots are never evicted anyway. |
| `WW_COLD_PLAN` + `WW_COLD_PROMPT=1` | Required (`split_cold`), else inert. `cold_experts()` holds backbone keys only; draft layers never match. |
| `WW_COLD_RING` | Unchanged; under `1` fewer experts reach the ring (fewer batches). |
| `WW_CPU_EXPERTS` (off) / `WW_CPU_PROMOTE` | Decode-only paths (`promote`, `promote_after`, prefetch off on `target_prefill`). Promoted slots are filled from the pinned copy, so they hold the same bytes. |
| Device descriptors (`WW_GPU_PROMPT_DESC=1`, `launch_cold_rows`) | Not touched: it already classifies by slot presence, and its `ColdRow`s (non-resident) still go to the ring. The relaxed `debug_assert` in `acquire_for_group` cannot fire there (pinned keys are never acquired). |
| Head-parallel split prompt steps | `run_group` runs per device with that device's `DeviceCache`. Peek, guard and counters (`expert_cache::cold(device.device, …)`) are all per device. |
| `WW_PROMPT_GROUPS=4` (production) | Slices are cut at expert boundaries, so each cold expert falls in one slice. A later slice may evict an earlier slice's released slot; the refill is ordered after it (§2). |
| Staged peer buffers (expert parallel) | `compact_outputs` follow route order across both lists (test `compact_outputs_follow_route_order_in_both_lists`). |

## 6. Tests

- **The 5 decision tests are not tautological:**
  - They exercise `group_lists` with fakes that log the call order, and pin that peeks come after every acquire.
  - Under `On`, the resident cold expert's jobs and rows (relative begins, counts, token, output, weight bits) equal its ring entry under `Off`, every route lands exactly once, and nothing is uploaded.
  - The narrow path is identical under all three modes.
  - The guard test uses a real `DeviceCache` with LFU state.
- **Gaps** (CPU-testable only by refactoring `run_group`):
  - nothing runs `run_group` itself;
  - nothing pins that `Off` keeps today's `COLD_HITS` count.
- **Counts on `review/cold-resident-first-rebased` (`aa1c90fb`):**
  - `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 628 passed + 14 passed, 0 failed, 111 + 1 ignored.
  - Python `unittest`: 294 run, 2 failures + 1 error, 5 skipped. All three come from `origin/main` (`d976e898`), not the branch:
    - `docs/notes/drafter-pipeline-diff-2026-12-11.md` carries status `closed`, which is not a valid status (2 tests);
    - `AGENTS.md:76` names the pre-rename prefix (`test_ww_env`).
  - The review branch sets that note to `measured` (its conclusion opens "Measured 2026-12-11"), so the notes index can be regenerated.

## First GPU test (before the bracket)

There is no `#[ignore]` GPU test for this path yet. Add one next to `peer_experts_match_single_device_in_both_directions` in `src/moe.rs` `mod tests`:

```rust
#[test]
#[ignore = "requires WW_TEST_PACK, WW_COLD_PLAN, WW_COLD_PROMPT=1 and both inference GPUs"]
fn cold_resident_first_matches_ring() -> Result<()> {
    // Runtime::open loads the cold plan and the hot set from WW_COLD_PLAN.
    // rt.target_prefill = true; rt.layer(L) for L in [3, 20] (layers whose plan has cold experts);
    // x = 512 deterministic rows ((i * 0.037).sin()), and a 128-row copy.
    // For each (batch, head-parallel off/on, WW_PROMPT_GROUPS 1/4 where reachable):
    //   1. cell COLD_RESIDENT_FIRST = Some(0); fresh MoeCache; y_ring = bits(forward_dev(rt, L, x, batch)).
    //   2. Make the layer's cold-plan experts resident on their home device:
    //      acquire_for_group(weights, key, cap, clock, false) for each cold key of L (narrow acquire = slot upload).
    //   3. Cell Some(0) again: assert bits == y_ring (residency alone changes nothing).
    //   4. Cell Some(2) (probe): assert bits == y_ring and expert_cache::stats().cold_host_resident grew.
    //   5. Cell Some(1): s0 = stats(); y_on = bits(forward_dev(...)); assert y_on == y_ring (to_bits, every element)
    //      and stats().cold_from_cache - s0.cold_from_cache > 0 (else the slot path did not run).
    // Reset the cell to None at the end (runtime_flags::COLD_RESIDENT_FIRST.set(None)).
}
```

Run it on a stopped serving profile (the script refuses while a compute process holds the cards):

```sh
WW_COLD_PLAN=/home/theo/llm/white-whale/plans/cold-local.json WW_COLD_PROMPT=1 WW_HOT_PIN=1 \
WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff \
  env -u SHELLOPTS bash tools/test_gpu.sh cold_resident_first_matches_ring -- --nocapture
```

- What it gives: one layer, flag `0` vs `1` on the same inputs and the same residency, compared bitwise, a few minutes.
- If it is bit-exact, run the phase 1 bracket, with finding 1 closed.
- If it differs, compare `ds_recipe_group` vs `ds_recipe_group_cold` on one expert:
  - same random 128-row input;
  - one slot DMA'd from the pinned copy vs the ring;
  - `WW_COLD_CTAS` 0 and 64.
  - This splits bytes from kernel.

## 7. Counters and docs: consistent

- **Naming:** `/metrics` `expert_cache.cold_from_cache` / `cold_from_host` / `cold_host_resident` follow the existing snake_case u64 counters (`hits`, `misses`, `evictions`).
- **Where they are listed:** API.md's table, the dashboard type test (70 → 73 fields) and the ww-top fixture.
- **What `cold_from_cache` counts:** a peek is counted as neither a hit nor a miss (API.md says so), so `hits`/`misses` keep their meaning.
- **`prefill-timing` suffix:** plain integers; `analysis/prefill_timing.py` defaults to 0 for older images.
- **Identity status:** the configuration note says "outputs are expected bit-exact; the GPU bracket gates it". That is honest, apart from finding 4's narrower reason.
