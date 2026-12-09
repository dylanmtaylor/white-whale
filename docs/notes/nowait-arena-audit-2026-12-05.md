<!-- status: rejected
conclusion: Audit of `WW_RESIDENT_NOWAIT=1` under arena v2 (F2); not live.
link: ../../benchmarks/reports/f2-nowait-arena-20261205.md
-->
# `WW_RESIDENT_NOWAIT=1` under decode arena v2: audit (2026-12-05)

Unblocks F2 ([report](../../benchmarks/reports/f2-resident-nowait-20261205.md), TODO item 1). Branch
`experiment/nowait-arena`, cut from `main` `6b7324b` (production code = r68c, `9163b2b`, plus docs). CPU-only: nothing
was run on a GPU.

**Verdict: safe as is.** The no-wait layer does not skip the peer join. It joins the peer exactly like the waiting
path does: an explicit `ds_moe_peer_end` before the collect, again when its `PeerWork` drops, and once more in
`forward`. It allocates nothing from the arena that the waiting path does not also allocate, and it drops nothing
inside the call. The only arena slice that another stream reads is the MoE input `x`, and that read is joined
back into the owner's legacy stream before the call returns. The allow-list reason "the resident MoE skips its
peer join" was wrong. No ordering change was needed. The allow-list now accepts `WW_RESIDENT_NOWAIT` unset, `0`
or `1`. `WW_SYNC_FREE`, which shares the function, is refused explicitly. A boot log line and a `/metrics`
block now show which decode MoE path ran.

Line numbers refer to this branch (`src/moe.rs` after the change; `native/moe.cu` is unchanged).

## 1. When the no-wait layer runs

`forward` (`moe.rs:5899`) → `forward_resident` (`:3615`, called at `:6006`) when `WW_GPU_DISPATCH=1`,
`WW_GPU_SLOT_TABLE=1`, the layer is a backbone decode layer, and not tp2/prefill. `forward_resident` returns
early (host dispatch) when the slot table is null, the cache is not fused, MoE CUDA graphs are on, the peer is
unstaged, or on plain decode with batch > 1. The no-wait branch is then taken at `:3801` if:

```rust
if (resident_nowait() || sync_free_layer(layer, batch))
    && !gpu_dispatch_verify()                       // WW_GPU_DISPATCH_VERIFY=1 vetoes
    && expert_stats::path().is_none()               // WW_EXPERT_STATS=<path> vetoes
    && !rt.moe_cache.device(primary_id)?.metrics    // WW_MOE_STATS=1 vetoes
```

**The three silent vetoes.** Each of these flags sends every layer down the waiting path with no log line:

1. `WW_GPU_DISPATCH_VERIFY=1`, which compares host-built descriptors with device-built ones and so needs the
   host routes first;
2. `WW_EXPERT_STATS=<path>`, which records host routes per layer;
3. `WW_MOE_STATS=1`, the per-pass upload census (`report_pass`).

The E1 NOWAIT arm and the F2 X0 boot both had `WW_MOE_STATS=1`. E1 therefore measured the waiting path twice.

**New boot log line** (`log_decode_moe_path`, printed by `Runtime::open` right after the arena lines). It is one of:

```
decode MoE path: resident no-wait (WW_RESIDENT_NOWAIT=1)
decode MoE path: resident waiting; WW_RESIDENT_NOWAIT=1 is disabled by WW_MOE_STATS=1          (lists every veto that is set)
decode MoE path: resident waiting (WW_RESIDENT_NOWAIT unset)
decode MoE path: host dispatch (needs WW_GPU_DISPATCH=1 and WW_GPU_SLOT_TABLE=1 for the resident path)[; WW_RESIDENT_NOWAIT=1 has no effect]
```

**New `/metrics` block** `decode_moe`, always present:

- `path`: `resident-nowait`, `resident-wait` or `host`;
- `resident_nowait_layers`: layers that took the branch;
- `resident_nowait_fixup_layers`: no-wait layers with at least one slot-less route;
- `resident_wait_layers`: resident layers that took the waiting path.

The no-wait count also includes `WW_SYNC_FREE` layers, which arena v2 refuses anyway. With NOWAIT active,
`resident_wait_layers` must stay 0.

## 2. Buffers the no-wait layer touches

Kinds:

- **arena**: a v2 slice when v2 is on;
- **pooled**: `pooled_buffer`, never arena;
- **persistent**: per-device cache storage, never a pool buffer;
- **host**: pinned or pageable host memory.

"Legacy P" and "legacy Q" are the primary's and the peer's legacy streams.

| Buffer | Allocated | Kind | Uses in the no-wait layer (stream) | Last use vs drop | Verdict |
|---|---|---|---|---|---|
| `x` (MoE input, `residual.rs` `prepare`) | caller | arena | Router `linear_dev` and shared expert (legacy P). Peer staging copy `ds_moe_peer_stage` (`moe.rs:3732` → `moe.cu:2033`, `cudaMemcpyPeerAsync` on **legacy Q**, after Q waited on P's `ready`). Primary resident kernel `:4484` and fix-up `ds_moe_run_dev` `:4659` (legacy P) | Q's copy is joined into P by `ds_moe_peer_end` at `:4700` (record `done` on Q, P waits). Also at the `PeerWork` drop `:4716` and the outer drop `:6017`. Error paths: the `PeerWork` `Drop` (`:1113`) joins before the function returns. The caller drops `x` after `forward` returns | safe as is |
| `logits` (router) | `forward` `:5994` (`linear_dev`) | arena | `ds_moe_route_topk` (legacy P) | Dropped in `forward` after the return; only P read it | safe as is |
| `weighted` | `forward` `:5912` | arena | Resident kernel writes (P, `:4484`), fix-up `ds_moe_run_dev` writes missing rows (P), `scatter_peer_dev` writes the peer rows (P, `moe.cu:2104`), `ds_moe_finish` reads (P) | All on legacy P; dropped by `forward` after the return | safe as is |
| `shared_out` (and the shared expert's `gate`/`up`) | `shared()` `:4995`, called at `:3698` | arena | Legacy P (`linear_dev`, swiglu, finish) | `gate`/`up` drop inside `shared()`; `shared_out` is returned as `y`. Peer never touches them | safe as is |
| Primary descriptors `packed`/`jobs`/`rows`/`counts`/`dest` | `desc_storage` `:3680` | persistent | Top-k writes `packed` (P). Router read-back D2H (P). Peer route copy reads `packed` (Q, joined). Builder (P). Counts mirror D2H (P). Resident kernel (P) | Growth (`:1727`) synchronizes both devices before `ds_free`. Not arena | safe as is |
| Peer `p->routes`, `p->staging` (`buffers.x`/`.output`), peer descriptors `pj`/`pr`/`pc`/`pd` | `prepare_peer`, `desc_storage` (peer) | persistent (peer) | Peer builder, peer resident kernel, peer fix-up (Q). Fix-up H2D of `dests` into `pd` (Q, `:4682`). Collect copy reads `staging` and `scatter_peer_dev` reads `pd` over P2P (P, after the join) | Growth drains both devices (`grow_peer_buffer`). Not arena | safe as is |
| Counts mirror | `ds_desc_counts_begin` (`moe.cu:2073`) | pinned host, per device | D2H on legacy P/Q right after each builder, event; host waits at `:4566`/`:4569` | Next layer's mirror overwrites only after this layer's host wait (program order). Not arena | safe as is |
| Router read-back host buffer | `router.start_ptr` `:3695` | pinned host | D2H of `packed` on P; the host reads it only in the fix-up (`:4577`, waits on its event) | A layer without misses never reads it; the next layer's D2H is ordered behind it on P. Not arena | safe as is |
| MoE kernel scratch (P and Q) | `ensure_resident_scratch` `:3676`/`:3744` | persistent | Resident kernel partials (P/Q). Fix-up `ds_moe_run_dev` stages its descriptors and partials into the same scratch (same stream, after the kernel) | Fix-up growth (`ensure_scratch` `:1502`) frees through fenced `ds_free` (deferred behind `join_readers` / the retirement events). Not arena | safe as is |
| Expert slots and slot table | expert cache | persistent | Read by the builders and kernels (P/Q). The fix-up may evict and upload, see section 3.3 | Stream-ordered free/upload, see section 3.3 | safe as is (not an arena concern) |
| Fix-up host vectors `fjobs`/`frows`/`dests`, `packed_host` | fix-up | host (pageable) | Kernel parameters / synchronous `cudaMemcpy` (`ds_moe_run_dev`), pageable `cudaMemcpyAsync` (staged before return) | Consumed before the calls return | safe as is |
| Peer-collect `compact` | `rt.pooled_buffer(peer_rows * HIDDEN)` `:4702` | **pooled** | Collect copy (legacy P, or the `xfer` stream joined back via `copied`, `moe.cu:1559`). `scatter_peer_dev` reads it (P). Parked in `retired_collect` | Replaced (and the old one dropped) at the next no-wait layer with peer rows, or taken by the waiting/host path. Pooled lifetime, as in the waiting path | safe as is; must stay pooled (F1 must keep it off the arena) |

**Allocation sequence.** The no-wait layer's arena requests are exactly the waiting path's:

- `weighted` and `logits` in `forward`;
- the shared expert's three in `shared()`.

The no-wait layer itself (`resident_nowait_layer`, `:4388`) calls `rt.buffer` nowhere on the GPU-only branch.
Its only allocation is the pooled `compact`. No arena slice is dropped between the early launch and the return.

## 3. The four ordering changes

### 3.1 Peer join: present, not skipped

The allow-list reason came from the arena v2 review (`e788ef0`), which added the flag to the allow-list without a
per-site audit. What the code does:

- **Begin.** `PeerWork::begin` (`:3704`) records `ready` on P, and Q waits on it. The route copy `ds_moe_peer_routes`
  re-records `ready` after top-k. Every peer operation of this layer is therefore enqueued on legacy Q after the
  primary's writes of `packed` and `x`.
- **Peer work** (all on legacy Q, all before the join):
  - route copy;
  - staging copy of `x`;
  - peer builder;
  - counts mirror D2H;
  - peer resident kernel;
  - peer fix-up (`ds_moe_run_dev` on `staging`, H2D of `dests` into `pd`, slot uploads).
- **Join.** Step 5 (`:4700`) calls `ds_moe_peer_end(link)` unconditionally whenever there is a peer, even when
  `peer_rows == 0`. It records `done` on Q after all of the above, and P's legacy stream waits on it
  (`moe.cu:1957`).
- **Repeated joins.** `drop(peer_work)` (`:4716`) joins again, because `PeerWork` was not `finish`ed, so its
  `Drop` runs `ds_moe_peer_end`. `forward` drops its own outer `PeerWork` (`:6017`), a third join. The waiting
  path has the same redundant joins (`:4125`, `:4143`, `:6017`).
- **Error paths.** Any `?` between the early launch and step 5 returns through the `PeerWork` drop, which joins.
  The joins run before the caller can drop `x` or `weighted`.

Unlike the waiting path, the no-wait layer does not skip the peer launch when the peer has no routes. It launches
at the upper bounds over device-built counts. The work is still on Q and still joined.

**What the peer may have in flight at the drop:** nothing. Every arena slice used in the layer (`x`, `weighted`,
`logits`, `shared_out`) is dropped by the caller after the call returns. By then P's legacy stream already waits
on Q's `done`, which covers the staging copy of `x`. The peer never writes an arena slice: its outputs go to its
own staging and reach `weighted` only through `compact` and `scatter_peer_dev` on P. The next owner of any of those
bytes writes on legacy P, after the wait. This is the same proof as the site-table row for `residual.rs:366`
(the MoE input) in the [v2 note](decode-arena-v2-2026-12-05.md).

### 3.2 Kernels launched before the route read-back

- **Primary kernel** (`:4484`). It reads `jobs`/`rows` (persistent descriptors, sized for `max_rows`), `x`
  (arena, live in the caller), the slots named by the descriptors and scratch (persistent). It writes `weighted`
  (arena, live in the caller) and scratch.
- **Peer kernel** (`:4506`). It reads and writes only peer-persistent memory.
- **Upper bounds.** Every buffer is sized at its upper bound: `desc_storage(layout.total)`, where
  `DescLayout::new(batch, K)` sizes jobs/rows/dest for `max_rows = batch * K`; `ensure_resident_scratch(max_rows)`;
  `weighted` = `batch * K * HIDDEN`; staging for `max_rows`. Padded jobs and rows do no work.
- **Host-written descriptors after launch.** The host never writes the descriptors that the early kernels read.
  The builder writes them on the device, and the fix-up passes its own descriptors through new kernel arguments
  (or into scratch) on the same stream. The counts mirror is device → pinned host, so the host only reads.
- **Arena reuse while the kernels run.** None is possible before they finish: arena bytes are reissued only on an
  `rt.buffer` from the owner thread, and the next one after the launch happens after the call returns, on legacy P.
  `capacity()`, `reclaim` and trims cannot free arena chunks: they are never in `Pool::idle` (v2 note,
  "Accounting"). Consolidation happens only at the step reset.
- **Last-resort release.** The fix-up's slot allocation can reach `release_pressure` → `release_arena_idle` under
  OOM:
  - chunks with live slices (the one holding `x`/`weighted`) are only retired;
  - idle chunks go through fenced `ds_free`.

  The waiting path has the same exposure.

### 3.3 Miss fix-up (`:4574`–`:4696`)

The fix-up runs after both devices' kernels are enqueued. It differs from the waiting path's acquire loop in one
way: the slots that this layer's in-flight kernels read were **not** stamped this layer. `eviction_candidate`
(`age <= group_start`, `:1592`) can therefore pick them, both in `capacity()`'s shrink loop (`evict_slot(u64::MAX)`,
`:1700`) and in `upload_slot`'s eviction (`:2066`). Freeing or re-uploading such a slot is still ordered after the
kernel that reads it:

- **Free.** `ds_slot_free` (`moe.cu:753`): with `WW_SLOT_ASYNC_ALLOC=1` (production), `cudaFreeAsync` on the
  device's legacy stream, or on a side stream that waits on both legacy streams under `WW_SLOT_FREE_ALL`. Without
  async slots, it is a fenced `ds_free`. The kernel reading the slot is on the same device's legacy stream and was
  enqueued earlier.
- **Reuse of the evicted pointer** (`reuse = Some(old)`, `:2085`). The upload into it is the synchronous
  `cudaMemcpy` of `ds_moe_upload_parts` (`moe.cu:795`), or `ds_moe_copy_h2d_async` on `ds_stream()` for pinned cold
  experts. Both run on the device's legacy stream after the in-flight kernel. The synchronous copy also blocks the
  host until that kernel has finished. That is the "moves the wait" cost on miss layers (ledger rounds 21/34), not
  a hazard.
- **Slot-table mirror.** `slot_table_set` kernels on `ds_stream()` run after the builder that read the table. The
  fix-up does not open a table batch, so its updates are immediate.
- **Peer side.** The fix-up switches to the peer device. Its evictions, uploads and table updates are on legacy Q,
  after the peer kernel.

The waiting path relies on the same stream-ordered free for slots read by *previous* layers' kernels that are still
in flight.

**Transients.** The fix-up allocates no arena slice and drops none:

- `packed_host`, `fjobs`, `frows` and `dests` are host vectors.
- Scratch growth is persistent storage behind a fenced free.
- `capacity()`'s reclaim frees only pooled idle buffers.
- The router read-back (`router.scores`) is a host event wait on pinned memory.

Nothing the fix-up creates outlives the layer except slots (persistent) and `retired_collect` (pooled).

**Verdict:** safe as is for the arena. The early-evicted-slot ordering is a property of the slot allocator, not of
v2, and the waiting path already depends on it.

### 3.4 Peer collect

- **Pooled.** `compact` comes from `rt.pooled_buffer` (`:4702`), which bypasses v2 (same as the waiting path `:4116`
  and the host path). The collect copy runs on legacy P after the join. The `xfer` variant is joined back by
  `copied` before `peer_collect_copy` returns, and `ds_moe_peer_mark_compact` is not called on this path.
- **Parked buffer.** The buffer is parked in `retired_collect`. The no-wait layer does not `take()` the previous
  one at entry the way the waiting path does (`:3845`). The old buffer drops when the new one is stored (after the
  new collect is enqueued), or at the next waiting/host layer. Either way it is a pooled buffer whose last use (its
  scatter) was on legacy P.
- **F1.** Must keep it off the arena if it changes this site: a persistent per-device buffer is fine; an arena
  slice is not, because it outlives the step.

**Verdict:** safe as is; stays pooled.

### 3.5 Sync-free sub-path

`WW_SYNC_FREE=1` reaches the same function. It only takes effect when `batch <= cpu_experts_max_t()`, which is 0
unless `WW_CPU_EXPERTS=1` started the CPU runtime. v2 already refuses `WW_CPU_EXPERTS`. The audit above covers
only the GPU-only branch, so `WW_SYNC_FREE` is now refused explicitly as well (`Audited::Off`). The sync-free branch
also allocates its pooled `compact` before the kernels and publishes `x` to CPU threads.

## 4. Changes

- `src/decode_arena_v2.rs`:
  - new `Audited::Either` (unset, empty, `0` or `1`);
  - `WW_RESIDENT_NOWAIT` moved to `Either` (other values such as `yes` are still refused);
  - new entry `WW_SYNC_FREE` = `Off`;
  - test `resident_nowait_runs_with_the_arena`: production flags plus `WW_DECODE_ARENA_POISON=1` with NOWAIT `1`,
    `0` and empty all enable v2; `yes` refuses; NOWAIT together with `WW_SYNC_FREE=1` refuses on `WW_SYNC_FREE`;
  - the existing allow-list test covers `Either` and `WW_SYNC_FREE`.
- `src/moe.rs`:
  - per-branch counters (`RESIDENT_NOWAIT_LAYERS`, `RESIDENT_NOWAIT_FIXUPS`, `RESIDENT_WAIT_LAYERS`), each one
    relaxed atomic add per layer;
  - `decode_moe_path_text` / `decode_moe_path` / `log_decode_moe_path` / `decode_moe_stats`;
  - test `decode_moe_path_names_the_branch_and_its_vetoes`.
  - No kernel, launch order, stream or allocation changes.
- `src/runtime.rs`: the boot log line after the arena lines.
- `src/api.rs`: the `/metrics` `decode_moe` block.
- Docs: this note; the allow-list row in the [v2 note](decode-arena-v2-2026-12-05.md); `docs/engine.md`; the TODO
  F2 entry.

**Evidence so far (CPU only):**

- release build with no new warnings;
- `cargo test --no-run` clean;
- CPU tests 170 passed, 0 failed (`CUDA_VISIBLE_DEVICES=` empty, `--skip cuda`);
- `git diff --check` clean.

**GPU evidence still owed:** the poison run below (P1). Until it passes, treat the audit as unconfirmed. The
pre-existing two-GPU canary `cuda_decode_arena_v2_peer_read_needs_a_join_before_drop` already shows that the
`ds_moe_peer_end`-style join (record on the peer, wait on the owner) protects a peer read of a dropped slice. No
new canary is needed.

## 5. GPU validation plan (2-sample cap)

For the agent that owns GPUs 1 and 2.

**Image.** Build from `experiment/nowait-arena` with the production Dockerfile (for example
`ds4-flash-rs:nowait-arena-20261205`). The code differs from r68c only in the counters, log line and allow-list, so
the C arms can use the same image.

**Harness.**

- Reuse `benchmarks/results/agents/e3-e4-20261205/arm.sh`/`check.py` with a fresh `WW_BENCH_OUT`, a fresh prefix
  tier, 600 W, core dumps on, and production restored afterwards.
- `arm.sh` hard-codes `WW_MOE_STATS=1`, which vetoes NOWAIT, so **every arm passes `WW_MOE_STATS=0`** (or the
  script drops it).
- Do not set `WW_EXPERT_STATS` or `WW_GPU_DISPATCH_VERIFY`.
- `gen_override.py` already forwards `WW_RESIDENT_NOWAIT` and `WW_DECODE_ARENA_POISON`.

**P1, lifetime boot (one boot).**

- **Settings.** `production.env` (`WW_DECODE_ARENA=2 WW_DECODE_ARENA_MIB=128` already) plus
  `WW_RESIDENT_NOWAIT=1 WW_DECODE_ARENA_POISON=1 WW_MOE_STATS=0`.
- **Boot log must show:**
  - `decode arena v2: on`;
  - `decode arena v2: poison on` for both devices;
  - `decode MoE path: resident no-wait (WW_RESIDENT_NOWAIT=1)`;
  - no `refused`.
- **Workload.**
  1. Cold coding prime (`six_streams.py --seed 26611502719397 --input 404000 --output 128`).
  2. 2 rounds of `long_decode.py --histories …/vllm-gap-coding-20261205/histories.json --clients 6 --output 768`.
  3. 2 waves of 25k C6 edits (`edit_scaling.py --clients 6 --waves 2 --vary 2`).
- **Pass** if all of these hold:
  - prime 6/6, coding and 25k hashes identical to the r68c references (`check.py`);
  - no `POISON CHECK FAILED`;
  - `arena_v2_poison_checked` > 0, `arena_v2_poison_unchecked` ≈ 0, `arena_v2_survivors` = 0,
    `arena_v2_foreign_thread` = 0, `arena_v2_disabled_steps` = 0;
  - `/metrics` `decode_moe.path` = `resident-nowait`, `resident_nowait_layers` > 0, `resident_wait_layers` = 0;
  - record `resident_nowait_fixup_layers` ÷ `resident_nowait_layers` (the miss-layer share);
  - no CUDA error, no `Could not retire`, Xid count unchanged.
- **Stop** on any difference. If one occurs, rerun with `WW_BUFFER_FILL=nan` and use the arena class counters.

**A/B/A on the coding fixture: C, X, C** (only after P1 passes).

- **Arms:**
  - C: `WW_MOE_STATS=0 WW_STEP_TIMING=1`;
  - X: C plus `WW_RESIDENT_NOWAIT=1`.
- **Per boot:** cold prime, `long_decode.py … --rounds 2` (2 measured waves, the sample cap), 25k C6 2 waves.
- **Check each boot's log line:** C must log "resident waiting (WW_RESIDENT_NOWAIT unset)" and X must log
  "resident no-wait".
- **Gates** (net-benefit rule: coding, 25k, VRAM and fills, boot, stability):
  - coding: median upstream tok/s and `step-timing` forward ms; X beats both neighbouring Cs (report the C
    spread; at 2 waves the noise is about ±8 %, so the result is only decisive if X clears the spread);
  - host `ROUTER_WAIT` and `res_acquire` per step should fall;
  - 25k C6 within 3 % of the Cs;
  - identical outputs;
  - `decode_arena.decode_expert_fills` per token ≤ 1.05× (on the `/metrics` block with `WW_DECODE_ARENA`);
  - VRAM minimum ≥ the C minimum − 100 MiB;
  - no Xid, no OOM recovery failure.
- **If X wins:** essays (`long_ctx.sh`, 3 waves) and 400k needles once before promoting.
- **If X is flat or loses:** reject it on the measured NOWAIT path (this time with `resident_nowait_layers` as
  evidence). That settles E1's void result.

## 6. Residual risks

- The audit relies on the `Dev` invariant (no work enqueued on a buffer after its drop), as all of v2 does.
- If a later change gives the no-wait layer an arena allocation that crosses the early launch (for example a
  device-side descriptor buffer from `rt.buffer` instead of `desc_storage`), it must be enqueued only on legacy P,
  or this audit must be redone. The same applies if F1 moves the peer-collect buffer.
- The no-wait fix-up may evict a slot of the current layer while its kernel is in flight. That is ordered (3.3),
  but it can lead to an immediate refetch in the next step. If it shows up, it would appear as higher fills per
  token in X.
