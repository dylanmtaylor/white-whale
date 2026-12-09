# F2: `DS4_RESIDENT_NOWAIT=1` on r68c (2026-12-05)

TODO item 1, lever F2 from [E0 on r68c §C](e0-r68c-c1-20261205.md). The plan was to re-test `DS4_RESIDENT_NOWAIT=1` on production `ds4-flash-rs:tp2-r68c-20261205` (`sha256:416cc1bb…`, revision `9163b2b`; env `DS4_DECODE_ARENA=2 DS4_DECODE_ARENA_MIB=128 DS4_FREE_BATCH=1 DS4_LAZY_CAPACITY=1 DS4_WARMUP_DECODE=1`). The host now waits ~34 ms per step on the router read-back. Arm X had to keep decode arena v2 active, so the protocol was an A/B/A (C, X, C) with 2 coding waves and 2 waves of 25k C6 per boot.

**Outcome: not measurable without a code change. No A/B/A was run, and nothing was changed.**

## 1. Arena v2 is refused under NOWAIT

The v2 allow-list (`src/decode_arena_v2.rs` `ALLOW_LIST`, [design note](../../docs/notes/decode-arena-v2-2026-12-05.md) "Eligibility") lists `DS4_RESIDENT_NOWAIT` as `Audited::Off`. The image's revision `9163b2b` contains the same entry, plus the unit test that asserts the refusal.

One boot-only check (X0, 23:42–23:43 PST) used production.env + `DS4_STEP_TIMING=1 DS4_MOE_STATS=1 DS4_RESIDENT_NOWAIT=1`, a fresh prefix tier and core dumps on. It logged:

```
decode arena v2: DS4_DECODE_ARENA=2 refused, running without the arena: DS4_RESIDENT_NOWAIT="1" is outside the audited decode path: the resident MoE skips its peer join
```

At boot, `/metrics` showed `decode_arena_v2.enabled: false` (and v1 off). As a pure flag flip, arm X would therefore compare "NOWAIT without the arena" against "arena without NOWAIT", which is a different experiment. Xid stayed at 17 → 17. Production was restored on r68c (healthy, smoke answer "OK.", arena v2 `enabled: true`, `DS4_RESIDENT_NOWAIT` unset).

## 2. The protocol's `DS4_MOE_STATS=1` also turns NOWAIT off

`forward_resident` (`src/moe.rs`, around line 3801) takes the NOWAIT branch only when:

```rust
if (resident_nowait() || sync_free_layer(layer, batch))
    && !gpu_dispatch_verify()
    && expert_stats::path().is_none()
    && !rt.moe_cache.device(primary_id)?.metrics
```

`metrics` is `DS4_MOE_STATS`. Any run with `DS4_MOE_STATS=1` falls back to the waiting path, whatever `DS4_RESIDENT_NOWAIT` says.

**E1 (r68b, [report](e0-e2-20261205.md)) ran its N1 arm with `DS4_MOE_STATS=1`** (see `results/agents/e0-e2-20261205/N1.env`), and revision `4ce7554` has the same condition. So E1's NOWAIT arm never ran the NOWAIT path. Its −0.8 % and unchanged forward time (71.1 against 70.6–71.0 ms) are control-against-control noise, and the earlier rejection says nothing about the flag.

`DS4_MOE_STATS=0` also disables NOWAIT's own effect on the uploads-per-pass census. Any future F2 run must drop `DS4_MOE_STATS` and compare on `DS4_STEP_TIMING` and throughput only.

## 3. What an audit for `DS4_RESIDENT_NOWAIT` under arena v2 would have to show

Arena v2 hands decode allocations out of a per-step bump arena and treats the step reset, and every drop, as a safe reuse point. That is safe only if no device work queued on another stream, or left un-joined, still reads or writes a slice after its owner drops it. `resident_nowait_layer` changes the ordering in four places, and an audit would need to cover each one:

1. **No peer join before return.** The allow-list reason is "the resident MoE skips its peer join". For every arena slice the peer touches in a NOWAIT layer, the audit must show that the peer's last access is ordered before the owner's next reuse of that memory, by an event or stream wait on the owner stream, not by host timing. The slices are `x` / `buffers.x` (staged input), `buffers.output`, `weighted`, `shared_out` and the descriptor buffers (`jobs`, `rows`, `counts`, `dest`, and the peer's `pj` / `pr` / `pc` / `pd`). This covers the step-end reset and drops inside the step.
2. **Kernels launched before the route read-back.** `ds_moe_run_resident` runs on both devices at the upper bounds (`max_jobs`, `max_rows`) before `ds_desc_counts_wait`. Every buffer those kernels index must be allocated at upper-bound size, and must not be dropped or reused between the launch and kernel completion. In particular, no `capacity()` / reclaim or arena consolidation may run in the fix-up and recycle them.
3. **Miss fix-up after the kernels.** The fix-up calls `cache.capacity()` / `cache.acquire()` (which may evict), uploads with `ds_moe_copy_h2d_async` and runs the missing rows into `weighted`. The audit must show that:
   - eviction cannot free a slot that an already-launched kernel of this layer still reads (the builder left out only missing routes; resident slots still in use must be ordered before any reuse);
   - the fix-up's own transients (upload staging, the router `scores` read-back) are either outside the arena or dropped in stream order.
4. **Peer collect.** The fix-up's peer collect `rt.pooled_buffer(peer_rows * HIDDEN)` is written by the peer's copy engine and parked in `retired_collect`. Under v2 the audit must show that this buffer stays on the pooled path, never comes from the arena (the same exclusion as `forward_resident`'s collect, and F1's target), and is retired only after the owner-stream event.
5. **The sync-free sub-path** (`DS4_SYNC_FREE=1`, CPU publish/combine) shares this function. `DS4_SYNC_FREE` is not on the allow-list. It is inert without CPU experts (`sync_free_layer` needs `batch <= cpu_experts_max_t()`, which is 0 when `DS4_CPU_EXPERTS` is off), and v2 refuses `DS4_CPU_EXPERTS`. The new allow-list entry must therefore cover only the GPU-only branch.

**Evidence required.** Beyond the written per-site proof (the same format as the v2 note's "Why the reset point is a safe reuse point"):

- a `DS4_DECODE_ARENA_POISON=1` coding run with NOWAIT and no POISON CHECK FAILED;
- `arena_v2_foreign_thread` 0;
- identical `rows[*].sha256` against the arena-on control;
- no Xid over a 6-wave coding run and the 25k C6.

After that, the allow-list entry for `DS4_RESIDENT_NOWAIT` could move to "audited either way". F2 is then an A/B/A with `DS4_MOE_STATS` unset in all arms.

## Decision

**F2 is blocked: not measured, not rejected.** It needs:

- the NOWAIT arena audit above, followed by an allow-list change in code;
- `DS4_MOE_STATS` removed from the protocol.

E1's earlier NOWAIT rejection is void: that arm ran the waiting path. Production is unchanged.

## Checks

- 1 boot (X0), Xid 17 → 17, no core dump, no client load.
- Production restored on `tp2-r68c-20261205`.

Raw: [results/agents/f2-20261205/](../results/agents/f2-20261205/) (`bootcheck.sh`, `X0.meta`, `X0.env`, `X0.metrics-boot.json`, `X0.server.log.gz`).
