<!-- status: rejected
conclusion: LFU touches on the no-wait path (F2b); rejected.
link: ../../benchmarks/reports/f8-f2b-20261206.md
-->
# F2b: LFU touches on the resident no-wait decode path (2026-12-06)

TODO item 1, lever F2b. Follows the [F2 measurement](../../benchmarks/reports/f2-nowait-arena-20261205.md) (the no-wait
path ran and lost 7 % at C6 with coding expert fills x1.55-1.60) and the [no-wait arena audit](nowait-arena-audit-2026-12-05.md).
Branch `experiment/nowait-lfu-touch`, cut from `main` `3265dcd`. **GPU-measured 2026-12-06: rejected** (fills fixed at ×0.98–1.04, but C1 404k −7.1 % with step +2.0 ms, C6 −4.2 %; [report](../../benchmarks/reports/f8-f2b-20261206.md)); merged into `main` default-off.

**Summary.** The F2 diagnosis holds in the code: the waiting path acquires (LFU-touches) every distinct routed expert
of every resident layer, while the no-wait layer reads the routes only on layers with a slot-less route and then
acquires only the missing experts. Resident hits on the no-wait path were never counted or re-stamped. The fix makes the
no-wait layer read the routes every layer, after its kernels are queued, and run the waiting path's acquire loop
(now one shared function) over every routed expert. A CPU test shows that both paths now keep identical residency
bookkeeping on a canned route sequence; the pre-fix bookkeeping fills x1.18 more on the same sequence. Everything stays
behind `WW_RESIDENT_NOWAIT=1`; the default (waiting) path does the same operations in the same order as before.

## 1. Diagnosis (line numbers of `main` `3265dcd`, `src/moe.rs`)

**LFU state.** `touch` (`:2076`) moves a resident key to `(count + 1, stamp)` in `eviction_order` through
`record_access` (`:2083`), which increments the expert's frequency counter. `acquire_for_group` (`:2143`-`:2156`)
bumps `clock`, sets `decoding`, touches on a hit, and on a miss uploads (evicting the smallest `(count, stamp, key)`
whose stamp is `<= group_start`, `eviction_candidate_matching` `:1623`/`:1627`, skipping pinned keys via
`can_evict_key`), publishes and calls `note_expert_fill` (`:2155`, the `decode_expert_fills` counter).

**Waiting path** (`forward_resident`, `:3824`). Every resident layer reads the compact routes back (`router.scores`,
`:4056`), partitions them per device, and for each device with routes runs the acquire loop over its distinct experts,
ascending, in one group: `group_start = cache.clock` (`:4248`), `cache.acquire(...)` for every expert (`:4250`). So
**every routed expert gets one touch per layer** (or one upload on a miss), all stamped after `group_start`, which
protects the experts acquired so far in this layer from later evictions in the layer (not the ones later in the
ascending loop, nor against `capacity()`'s shrink; see section 2).

**No-wait path** (`resident_nowait_layer`, `:4618`, entered at `forward_resident`'s NOWAIT branch). It builds
descriptors on the GPUs, launches the expert kernels (`:4714`, `:4736`), waits only for the counts mirrors
(`ds_desc_counts_wait`, `:4801`) and then:

- if no route lacks a slot (`pcnt[2] == 0 && rcnt[2] == 0`, `:4809`), it never reads the routes: **no touch at all**;
- otherwise it reads the routes (`:4816`), keeps only the routes whose expert has no slot (`:4833`) and acquires
  only those experts (`:4843`-`:4848`). Resident hits are **not touched** on fix-up layers either.

Consequences:

- Resident experts that keep getting routed never gain count or stamp, so LFU ranks them as cold and evicts them;
  coding fills rose x1.6 in F2 and 54.6 % of coding layers needed the serial fix-up.
- Because current-layer hits are not stamped, `eviction_candidate(group_start)` in the fix-up's `capacity()` shrink
  and upload eviction can pick a slot whose kernel is in flight in this very layer (audit 3.3: ordered, so safe, but it
  is then refetched next step).

**Does the fix-up mark its uploaded experts as used this layer?** Yes: `acquire` stamps the uploaded key with a clock
value after `group_start` and counts it once (`publish_slot` -> `record_access`), the same as a waiting-path miss.

**Other residency differences (pre-fix):**

| Item | Waiting path | No-wait path (pre-fix) | After F2b |
|---|---|---|---|
| LFU touch of resident hits | every layer | never | every layer (same function) |
| Capacity query (`WW_LAZY_CAPACITY=1`) | only when an expert is missing | only on fix-up layers, always queried there | same function: only when an expert is missing |
| `decode_expert_fills` | in `acquire` on a miss | in `acquire` on a miss | unchanged (same `acquire`) |
| Pinned hot set | never evicted, kept out of the order | same | same |
| `decoding` flag (shard-first eviction) | set by every acquire | set only on fix-up layers | set by every acquire |
| Slot-table batch (`WW_SLOT_TABLE_BATCH`) | around the acquires | not used (immediate updates) | unchanged: not used; the builders already ran and the fix-up passes slot pointers directly |
| `WW_PREFETCH` landing, `WW_CPU_EXPERTS` routes and promotion, `WW_LOOKAHEAD_PROBE`, `retired_collect` drop at entry | yes | no | unchanged (none is in production; CPU experts are refused by arena v2 and sync-free returns before step 4) |
| `WW_SYNC_FREE` sub-path | n/a | no route read, no LFU update | unchanged (it returns before the touch step) |

With `WW_PREFETCH=1`, the no-wait path still does not land promoted copies before acquiring; that combination was
never measured and is not part of the plan below.

## 2. The change

- `DeviceCache::acquire_routed` (new, `src/moe.rs:2138`): one device's acquire loop for a resident decode layer, with the
  lazy-capacity rule, the capacity check and `group_start` exactly as the waiting path had them inline. The upload
  and capacity calls are passed in (production passes `acquire` and `capacity(SLOT_BYTES)`; the CPU test passes fakes).
- Waiting path (`forward_resident`, `:4259`): calls `acquire_routed` with the same experts in the same order
  (`unique_experts`, `:4530`). Same operations, same order, same error text.
- No-wait path (`resident_nowait_layer`, step 4 from `:4859`):
  - after the counts wait it **always** reads the compact routes (`router.scores`). That read follows
    `ds_desc_counts_wait`, and the counts mirror is recorded on the same stream after the builders, which follow the
    router's D2H, so the event is already complete: no new wait. The expert kernels are already queued, so the
    bookkeeping runs while the GPUs compute;
  - per device, `nowait_side_plan` (`:4543`) splits the routes by owner and returns the distinct experts and the
    routes without a slot, **planned before anything is acquired** (they are exactly what the builder, which read the
    slot table, left out);
  - `acquire_routed` then runs over every routed expert of that device (touches for hits, uploads for misses);
  - the fix-up (`ds_moe_run_dev` on the missing rows, peer `dests` H2D) is unchanged and runs only when rows are
    missing;
  - new counter `resident_nowait_route_reads` in `/metrics` `decode_moe` (one relaxed add per no-wait layer). After the
    fix it must equal `resident_nowait_layers` minus the sync-free layers (0 in every planned arm).
  - `resident_nowait_fixup_layers` keeps its meaning (layers whose device counts show a slot-less route);
  - new counter `resident_nowait_plan_mismatches` (see the cross-check below).

**In-flight protection (what the touches do and do not protect).** Touching before the fix-up does **not** protect
every current-layer hit from this layer's evictions:

- the loop runs in ascending expert order, so a miss upload early in the loop can evict a resident hit that is routed
  later in the same layer and has not been touched yet (its stamp still predates `group_start`);
- `capacity()`'s shrink loop (`evict_slot(u64::MAX)`), which runs when an expert is missing, evicts before any touch.

The waiting path has both behaviours too. On the no-wait path the evicted hit's rows were already computed by the
in-flight kernel from the old slot; its free or reuse is stream-ordered after that kernel (audit 3.3), so it is safe
and needs no fix-up row. The loop then re-acquires it (an upload), exactly as the waiting path would, so fill counts
stay equal between the two paths. What *is* fully protected is the fix-up's `ensure_scratch(bytes, group_start)`:
every expert acquired in this layer, hit or miss, is stamped after `group_start`, so the scratch growth cannot evict it.

**Plan cross-check.** The fix-up is driven by the host plan (`nowait_side_plan` over the host slot map), while the
builder counted the routes it left out from the device slot table (`counts[2]`, which is a route count with
`skip_missing=1`, the same unit as `missing.len()`). Each side compares the two; a disagreement increments
`decode_moe.resident_nowait_plan_mismatches` and logs `resident no-wait: plan mismatch on device …` (first 20). It
must stay 0: a mismatch means the host map and the slot table disagree, and rows would be lost or computed twice.

**Host cost.** Every no-wait layer now pays, on the host and after the kernels are queued: one already-complete event
synchronize, a copy of `batch * K * 2` floats out of pinned memory (≤ 72 floats at C1 with ~6 verification rows),
`routes_from_gpu`, the per-side plan, and one `touch` per distinct routed expert (a `BTreeSet` remove/insert and a
`KeyMap` update each; ~20-36 per layer at C1). That is a few microseconds per layer, ~0.1-0.2 ms of host time per C1
step, off the GPU's critical path as long as it finishes before the expert kernels do. Without
`WW_LAZY_CAPACITY=1` the shared loop would also call `capacity()` (a free-VRAM query and pooled reclaim) per side per
layer, as the waiting path does; before F2b the no-wait path called it only on fix-up layers. Production sets
`WW_LAZY_CAPACITY=1`, so the no-wait path queries only when an expert is missing; do not run X without it.

**Arena v2.** No new allocation: the route read uses the existing pinned router buffer, `nowait_side_plan` and the
acquire loop use host vectors, and the uploads are the same persistent slot allocations as before. The audit's
conclusions hold.

## 3. Evidence (CPU)

- Release build (`--features recipe-prefill,flashinfer-prefill`): no new warnings (the `moe.rs` "does not need to be
  mutable" warning is pre-existing, the same line on `main`).
- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill --no-run`: clean.
- CPU suite (`CUDA_VISIBLE_DEVICES=` empty, `-- --skip cuda`): 198 passed, 0 failed, 22 ignored.
- New test `moe::tests::nowait_residency_bookkeeping_matches_waiting_path`: 2,400 canned layers (1-3 tokens x 6 of 96
  experts, 70 % from a hot set of 16, 4 layers, two devices split by parity, pinned keys, capacity 40). The waiting
  driver and the no-wait driver (`nowait_side_plan` + `acquire_routed`) end with identical slots and stamps, LFU
  counts, `eviction_order`, clocks, victims and fills (8,991 each), and every fix-up row finds its slot. The pre-fix
  no-wait bookkeeping, replayed on the same routes, has a different order and 10,601 fills (x1.18).
- `git diff --check`: clean.

## 4. GPU validation plan (2-sample cap)

For the agent that owns GPUs 1 and 2. Image from this branch with the production Dockerfile, e.g.
`ds4-flash-rs:nowait-lfu-20261206`, `--features recipe-prefill,flashinfer-prefill`. The default path is unchanged, so
the C arms run on the same image.

**Harness.** As F2/F9: production.env (`WW_DECODE_ARENA=2 WW_DECODE_ARENA_MIB=128 WW_FREE_BATCH=1
WW_LAZY_CAPACITY=1 WW_WARMUP_DECODE=1`) plus the arm flags, 600 W, a fresh prefix tier, core dumps on, flags checked
with `docker exec ... env`, production restored afterwards. **Every arm sets `WW_MOE_STATS=0`** (`=1` silently
disables the no-wait path) and none sets `WW_EXPERT_STATS` or `WW_GPU_DISPATCH_VERIFY`. `summarize.py` from
`f2-nowait-20261205` should add `resident_nowait_route_reads` to its `decode_moe` fields.

**Arms (A/B/A): C / X / C.**

- C: `WW_MOE_STATS=0 WW_STEP_TIMING=1`. Boot log `decode MoE path: resident waiting (WW_RESIDENT_NOWAIT unset)`.
- X: C plus `WW_RESIDENT_NOWAIT=1`. Boot log `decode MoE path: resident no-wait (WW_RESIDENT_NOWAIT=1)`.

**Workload per boot** (the F9 order, so the coding prompts prefill cold together):

1. cold six-client 404k coding prime (`six_streams.py --seed 26611502719397 --input 404000 --output 128`);
2. C6 404k: `long_decode.py --histories vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2`;
3. C1 404k: the same with `--clients 1`;
4. 25k C6 (`decode.sh` -> `edit_scaling.py --clients 6 --waves 2 --vary 7`).

Snapshot `/metrics` before and after each phase, so fills and `decode_moe` are per phase.

**Gates (net-benefit rule).**

| Gate | Pass if |
|---|---|
| C1 404k | X step ms (`step-timing`) below both Cs and tok/s above both Cs, beyond the C spread and beyond the earlier flag-off band (C1 220.1-223.9 tok/s, 26.2-26.6 ms) |
| C6 404k | X not more than 3 % below the mean of the Cs |
| 25k C6 | within 3 % of the Cs |
| Fills | `decode_expert_fills` per phase <= 1.05x the C mean, at C1 and at C6 (F2 failed this at x1.55-1.60) |
| Outputs | prime, C6, C1 and 25k hashes identical to the references (C6 18/18 = A1, C1 3/3 = `330a1176`) |
| Path ran | X: `decode_moe.path` = `resident-nowait`, `resident_wait_layers` 0, `resident_nowait_layers` > 0, `resident_nowait_route_reads` = `resident_nowait_layers`, `resident_nowait_plan_mismatches` = 0; report the fix-up share `resident_nowait_fixup_layers / resident_nowait_layers` per phase (expected roughly 10 % at C1; F2 had 54.6 % at C6 with the touch gap, so it should fall toward the waiting path's miss-layer share) |
| VRAM | free-VRAM minimum >= C minimum - 100 MiB |
| Faults | no fatal line, no core, Xid count unchanged, no `POISON CHECK FAILED` |

Optional, only if X passes: one poison boot (`WW_DECODE_ARENA_POISON=1`) for the changed step 4, then essays and
400k needles once before promoting. If X fails only at C6 but wins at C1, the follow-up is a batch-gated variant
(no-wait only for small decode batches), a new flag, not a change of this one.

## 5. Expected C1 gain

The 9.2 ms per C1 step in `res_wait` is not the ceiling. The F9 wait split shows that most of it is GPU work the host
is waiting for: the owner runs attention and the indexer (4.50 ms), the residual (0.86) and the router/shared/staging
(0.85), and idles 2.85 ms waiting for the peer, of which both GPUs are idle 1.63 ms. The no-wait layer does not remove
the host's wait (it waits on the counts mirror, which sits behind the same work plus the builders), and it cannot
remove the owner's wait for the peer. What it removes is the host latency between "routes ready" and "expert kernels
start": route decode, acquire, two builds and two kernel launches per layer, during which both GPUs idle. In the F9 C1
capture, the both-idle time outside the graph-addressable segments and outside `res_wait` is about 1.4 ms per step
(4.21 - 1.14 - 1.63), and part of the 1.63 ms is the event wake-up after the read-back.

- Ceiling: about 1.5-2.5 ms per 26.5 ms step (6-9 %).
- Costs: ~10 % of C1 layers (~4 per step) take the fix-up, i.e. a second kernel, a synchronous upload that blocks the
  host behind the in-flight kernel, and the collect after it. On the waiting path those uploads happen too, but before
  the kernels, so the extra cost is the serial second kernel and launch latency: about 0.1-0.25 ms per fix-up layer,
  0.4-1 ms per step.
- **Estimate: -0.5 to -1.5 ms per C1 step, +2 to +5 % tok/s (220 -> ~225-231), with flat a real outcome** if the fix-up
  serialisation eats the gain. At C6 the batch is larger and the fix-up share higher (F2's 25k showed 14.7 % even with
  the gap); expect flat to -2 %, which the 3 % gate allows.
