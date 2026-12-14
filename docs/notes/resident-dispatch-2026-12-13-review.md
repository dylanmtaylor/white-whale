<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/resident-dispatch (143d7575, on main bccab1e8). The slot-table stream-order argument holds for every writer: every dispatched reader runs on the slot's device legacy stream, and every refill, free and table write is stream-ordered behind it. One high finding: promotions were landed only by dispatched layers, so a waiting acquire of a key in flight (the flag flipped off, a declined layer, the host path) uploaded a second slot. The landing then leaked it and left an eviction-order entry that fails every later eviction. Fixed on review/resident-dispatch-fixes, with three low fixes (ring-full by sequence distance, no fetch-early mark on dispatched layers, decline with per-home threads or the pipelined decode). SASS reproduced (438 identical, 3 new, 46/46/16 registers, no spills); engine cargo test 790 + 6 + 14 on the head, 791 + 6 + 14 with the fixes. Does not merge cleanly with origin/main 85b5baa3 (6 files). GPU gates: premise, padding cost, identity with forced misses incl. the hop arm, 10-minute C6 stress, bracket.
link: resident-dispatch-2026-12-13.md
-->
# Review: resident dispatch, `WW_RESIDENT_DISPATCH` (2026-12-13)

Independent CPU-only review of `origin/feature/resident-dispatch` (`143d7575`, base `main` `bccab1e8`) for whoever
merges it or runs its GPU plan. Design: [note](resident-dispatch-2026-12-13.md); plan:
[resident-dispatch.md](../../benchmarks/harness/plans/resident-dispatch.md).

**Verdict: MERGE-with-fixes** (branch `review/resident-dispatch-fixes`). The flag stays default off and idle-only
until the GPU gates below pass. Rebase on `main` first: the branch does not merge cleanly with `85b5baa3`
(conflicts in `CONFIGURATION.md`, the ledger, `nsys_host_replay.py`, `deploy/profiles/tp2-prefill.yml`, the notes
index and `planning-gap-round2-2026-12-13.md`).

## 1. Findings

| # | Severity | Finding | Failing scenario | Status |
|---|---|---|---|---|
| H1 | High (residency integrity, VRAM) | Promotions started by the dispatch bookkeeping are landed only at the start of a dispatched layer. `acquire_for_group` neither lands nor checks `promoting` (only the prefetch and CPU-expert paths do, both off in production). A key acquired elsewhere while its copy runs gets a second slot. | Flag on, then off at idle with up to 4 copies per device unlanded (the identity test's arm 3 → 4 and every bracket flip do this). The off arm misses that key and uploads slot S1. Back on, `land_promoted` publishes S2 over it: S1 leaks (12.7 MiB), `record_access(.., None, ..)` keeps S1's eviction-order entry. When that entry is evicted, S2 is freed and a second entry stays for a key without a slot. Every later eviction that picks it fails ("missing LRU slot"); `capacity()` and `upload_slot` stop evicting and the cache grows past its budget (OOM at long context). Also reachable while on: a `Rows` or `Graph` decline, a runtime veto (expert stats, dispatch verify), the host path ("plain decode batch > 1"). | Fixed: `acquire_for_group` lands an in-flight promotion of the key first (`land_wait`: stream wait on its copy, then the table write; with `WW_FETCH_SPLIT` the key counts as fetched but no fork is taken, so the single pass reads the landed slot after the wait). The identity test checks the host map after every arm (`residency_consistent_for_test`). |
| L1 | Low | Ring-full was `QUEUED >= 63`. A layer that takes a sequence number and fails before `enqueue` (peer build or launch error) leaves a gap. With gaps, a new report can land in the slot of an unread one. That `Pending` never becomes ready, every later drain stalls, and each dispatched layer fails after the 60 s bound. | Needs at least two failed dispatched layers inside one 64-number window, then a survived step error. | Fixed: full when the oldest unread report is ≥ 63 numbers back (`ring_full`, test `ring_full_counts_the_distance_to_the_oldest_unread_report`). |
| L2 | Low | A dispatched layer still records the `WW_FETCH_EARLY` layer-start mark (an event per device) and counts in `fetch_early_layers`. Harmless for exactness: the Rust side refills after the mark only inside a waiting layer's acquires, which re-mark. | Skewed `/metrics`, ~2 event records per layer. | Fixed: no mark on dispatched layers. |
| L3 | Low | Not declined with `WW_HOMES_THREADS=1` or `WW_DECODE_PIPELINE=1`. The global report queue is drained in issue order, and the stream-order argument assumes one issuing thread per device (`fetch_early_allowed` makes the same assumption). | Not a production setting. | Fixed: declined as `path`. |
| D1 | Doc | Note §4.1 says `ds_slot_free` "fences the free against every stream". It does so only with pooled transients or prompt lanes. Production frees with `cudaFreeAsync` on the legacy stream, which is enough here (§2). | — | Dated correction appended (note §9). |
| N1 | Nit | `drop(peer_work)` after the explicit `ds_moe_peer_end` records and waits the `done` pair a second time (one more event record + wait per layer). | Host cost only. | Not changed (the no-wait path does the same). |
| N2 | Nit | `WW_CPU_PROMOTE=0` (0 = never promote) leaves every host-served expert cold forever; each step then re-reads it over PCIe. | Not production (default 4). | Worth a line in `CONFIGURATION.md` after the GPU numbers. |

## 2. Slot table and slot memory: stream order per writer

Readers on a dispatched layer: the builder (table, cold table), both expert passes (slot or pinned copy, through
`job.expert` / `row.expert`), the gather (peer output, `dest`, `counts`). The builder and pass of a device run on
that device's legacy stream (`ds_stream()`). The builder calls `ww_pdl_wait` before it reads the table or the cold
table.

| Writer | Stream / ordering | vs a queued (not yet run) dispatched reader |
|---|---|---|
| Eviction table clear (`remove_victim` → `mirror_slot(key, 0)` → `slot_table_set` kernel) | the slot's device legacy stream, at host time | Builders queued earlier read the old entry; their passes precede every refill or free below |
| Refill in place, waiting-path miss | `ds_moe_copy_h2d_async` (legacy) or `ds_fetch_copy_h2d` (fetch stream waits an event recorded on legacy at the call) | after every queued pass |
| Refill in place, `WW_FETCH_EARLY` | fetch stream waits the mark recorded at the waiting layer's own start, after every earlier layer's pass | after every queued pass (a dispatched layer acquires nothing) |
| Promotion copy (reused or new slot) | promote stream waits an event recorded on legacy at the call (`promote_copy`) | after every queued pass |
| Landed promotion published | `land_promoted` checks the copy's event (`cudaEventQuery`), then a table write on legacy | the builder that follows sees the bytes |
| Free (`ds_slot_free`): eviction, `capacity()`, allocation recovery, `reserve`, adaptive cap | `cudaFree` (device sync), or `cudaFreeAsync` on legacy (pool reuse by other streams only after the free executes or with an inserted dependency), or the all-stream pooled/lane fence | after every queued pass |
| TP2 peer slots | the bookkeeping selects the peer (`cudaSetDevice`) before `capacity` / `promote` / `land`, so all of the above run on the peer's legacy stream | same |
| Prompt path (ring, cold path, rank shards) | between steps; a step ends with a host read-back. The device of layer 39 is synced, and through `ds_moe_peer_end` so is the other device's last peer pass, so nothing dispatched is still queued | n/a |
| Host-side waits removed by this change | the route read-back ordered "pass L−1 done before acquire L"; no writer above relied on it (each waits on the legacy stream explicitly or frees in its order) | — |

- **Eviction choice.** Yes, the host may evict a slot a queued pass will read: it no longer knows the routes. That
  is safe because no writer can overtake the queued pass (rows above). It does not depend on the victim choice.
- **Peer gather.** `ds_moe_peer_end`: the primary waits the peer's `done` (after the peer pass). The peer's next
  writers of `dest` / `counts` / output (layer L+1 builder and pass) follow the L+1 staging. That staging is a
  poller behind the primary's push (side stream after legacy), the direct signal on legacy, or the `ready` event,
  all after the gather of L on the primary's legacy stream.
- **Hop fusion.** The fused collect is not issued on either side (counted `fallback_other`, as on the no-wait path).
  The per-channel sequence numbers of staging / TP / collect stay in step. `WW_DECODE_FUSE=hop` only folds pollers
  into consumers that still run.

## 3. Host-memory reads, report, bookkeeping

| Item | Verified |
|---|---|
| Unified-addressing premise | `cudaHostAlloc` memory is device-accessible at its host address on every UVA device, whatever the flags (Runtime API, Unified Addressing). Boot checks every cold pointer (`cudaPointerGetAttributes`: type host, `devicePointer == p`) on both devices; any failure leaves the path unprepared (every layer declines). An unmapped read would be an MMU fault (Xid 31, sticky); no kernel runs before the check. |
| Same bytes | The cold copy is filled by `ds_moe_stage_full_fill` in `ds_moe_upload_parts`' order; a slot of a cold expert is a straight copy of it (`cold_upload_pinned`, default 1); kernels read only through `job.expert` / `row.expert` with plain loads (no TMA). The cold plan is a `OnceLock`, written once at boot, never rewritten. Pinned (`cudaHostAlloc`), not pageable. |
| Report | Each writer thread does `__threadfence_system()` before the barrier; thread 0 stores `seq` last. The host reads `seq` volatile, then an acquire fence, then the payload; ring of 64 per device. Sound on x86. The canonical form (barrier, then one fence by thread 0) would be cheaper; not changed (a new kernel would need new identity runs). |
| LFU | `dispatch_touch` = `acquire_for_group`'s hit path (one clock tick per unique routed expert, ascending per side). Order is equal only when drained in order: a waiting layer drains published reports only, so its acquires may precede an earlier dispatched layer's touches (residency only, as the note says). |
| Promotions | At most `WW_CPU_PROMOTE` (4) in flight per device; the victim guard is the report's group start. Pinned keys are never evictable. `capacity()` may still evict a served-layer key when over budget, as on the waiting path (stream-ordered, residency only). |
| Upper-bound grid | Padded jobs return in `project_tile_at` before any tile load and before the fused epilogues' arrival counters; gather blocks past `*count` exit after reading the count; the finish is unchanged. |
| Coverage cache | Keyed by placement; pins are boot-only (`hot set` + balance plan + drafts), so the cache stays valid. |

## 4. Reproduced

| Check | Result |
|---|---|
| `tools/sass_diff.py --base origin/main` (85b5baa3) | 438 existing functions identical; 3 new: `gather_peer_dev_n` 30 instructions, `build_decode_descriptors_dispatch<384,6,false/true>` 1,373 / 1,374 |
| `cuobjdump -res-usage` | dispatch builders 46 registers (= the fast builder), 0 stack, 0 local, 33,960 B shared; gather 16 registers, 0 spill |
| Engine `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (host lock), head `143d7575` | 790 passed, 127 ignored; integration 6 + 14 passed |
| The same on `review/resident-dispatch-fixes` | 791 passed (the new ring test), 127 ignored; integration 6 + 14 passed |
| `check_links`, `check_names`, `gen_configuration --check`, `gen_notes_index --check` | clean |
| `DS4_` literals, model-cli mentions in the diff | none |

## 5. GPU gates, in order

| # | Gate | Pass | Stop if |
|---:|---|---|---|
| 1 | Premise: `cuda_resident_dispatch_kernels` (both GPUs) | the mapping check on both devices before any kernel; cold-served pass bit-identical to all-VRAM; the left-out branch counted; gather = copy + scatter | the mapping check fails (needs `cudaHostAllocMapped` in `ds_cold_alloc`) |
| 2 | Padding cost: `cuda_resident_dispatch_padding_cost` | µs per pass at 3 tokens parity 0 | > 4 µs per pass (plan step 1) |
| 3 | Identity: `cuda_resident_dispatch_identity` | every arm's tokens and target snapshot equal the control. Arms: off / on / on + forced misses / off + forced misses / **on + forced misses + `WW_DECODE_FUSE=hop`** / on + all groups / off. The host map is consistent after every arm (exercises H1's on → off flip) | any difference or inconsistency |
| 4 | 10-minute C6 stress, evictions forced (plan step 1, review gate) | `unserved_routes` 0, promotions and miss routes > 0, no "missing LRU slot" / Xid, resident bytes flat; the flag flipped at two idle points | any of those |
| 5 | Held bracket (plan steps 2–4) | the plan's promotion bar | the plan's kill rules |

## 6. GPU gates run (appended 2026-12-13, [session AD](../../benchmarks/reports/session-ad-20261213.md))

On `white-whale:4c1fe9e` (the merge with these fixes); Xid 519 throughout.

| # | Result |
|---:|---|
| 1 | `cuda_resident_dispatch_kernels` pass: the unified-addressing premise holds on both devices |
| 2 | padding cost at 3 tokens, parity 0: **−0.0 µs** per pass (stop line 4 µs) |
| 3 | `cuda_resident_dispatch_identity` pass with `WW_TEST_PDL_TOKENS=2400` (the default 1,200 tripped the test's ≥ 200-step precondition: the restored control repeat took 199 steps); every arm equal incl. forced misses + `WW_DECODE_FUSE=hop`; residency map consistent after every arm |
| 4 | 10-minute C6 stress (`WW_MOE_CACHE_GIB=70`, 12.3 min dispatched, flips off / on at idle): unserved 0, 70,813 promotions, 887,637 miss routes, no `missing LRU slot`, `above_budget` 0, `resident_experts` = capacity, every C6 wave = the r82 digests |
| 5 | held bracket: **rejected**: `WW_RESIDENT_DISPATCH=1` (with production hop) +3.88 / +4.07 ms per planning C1 T = 1 step at seeds 1000 / 20261210 (bar −0.15), C6 404k +34 ms, C1 404k +7.5 ms per step, identity intact. Cause: ~1.0–1.2 ms per host-served route (the in-pass PCIe read); see the [design note §10](resident-dispatch-2026-12-13.md#10-measured-rejected-2026-12-13-session-ad) |
