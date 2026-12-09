<!-- status: promoted
conclusion: Lossless fetch hiding (`WW_FETCH_SPLIT`, R4-7); promoted in r69.
link: ../../benchmarks/reports/r69-early-staging-fetch-split-20261206.md
-->
# R4-7: lossless fetch hiding (`WW_FETCH_SPLIT=1`, design and implementation, 2026-12-06)

> **Result 2026-12-06 (r69): passed every gate and promoted** (`WW_FETCH_SPLIT=1` live on `tp2-r69-20261206`, with `WW_EARLY_STAGING=1`). GPU identity test bit-identical with `WW_FAST_BUILD=1` and `0`; the no-join control differs on every fetched case. Alone: C6 404k `forward_ms` 66.4 → 61.3 ms, C1 +0.9 %, 25k +1.0 %, outputs identical, `joins == late_launches`, poison boot clean. nsys: copy-engine-only idle on GPU 2 6.0 → 0.9 ms per C6 step, fetches on the critical path 6.4 → 1.5 ms. [Report](../../benchmarks/reports/r69-early-staging-fetch-split-20261206.md)

This is item R4-7 of the [round-4 design](vllm-gap-round4-2026-12-06.md). The round-4 doc called the flag `WW_LATE_MISS_LAUNCH`; the implemented flag is `WW_FETCH_SPLIT`.

The work was done on the CPU only. The code builds and the CPU suite passes (224 passed, 0 failed, 67 ignored). Nothing has run on a GPU yet. Branch: `experiment/fetch-hiding`, based on `main` plus `docs/round4-design`.

## 1. Problem

On the waiting resident decode path, `forward_resident` (`src/moe.rs`) processes each device in turn: primary first, then peer.

1. The host reads the routes and acquires every routed expert of the device. A miss evicts a slot (LFU), takes a slot (either the evicted one or a `cudaMallocAsync` on the legacy stream) and copies the expert into it. In production every miss is a cold-plan expert, so the copy is `ds_moe_copy_h2d_async`, a `cudaMemcpyAsync` from pinned host memory on the device's legacy stream.
2. The host builds the descriptors from the device slot table and launches one fused expert pass on the legacy stream.

Because the copies sit on the same stream, the pass cannot start until every fetch of the layer has landed. The measured cost (round-4 §2, E0 report):

- **C6:** 5.59 ms of both-GPUs-idle time per step with the copy engine busy, plus 1.15 ms of owner idle behind peer fetches. That is 31.9 fetches per step at ~232 µs each.
- **C1:** 1.30 ms per step.

## 2. Mechanism

The flag only acts on the waiting resident path. It is off when `WW_PREFETCH` is on, and off on any layer that has CPU-expert routes.

For each device, the acquire loop runs exactly as before, with two additions:

- **Hit/miss recording.** The acquire closure records each routed expert that has no slot when its turn comes (`fetched`). These are exactly the experts the loop uploads.
- **Copies on a fetch stream.** While the loop runs, `DeviceCache::fetch_split` is set, so a cold miss copies through `ds_fetch_copy_h2d` instead of `ds_moe_copy_h2d_async`. The new function works as follows:
  - Each device has a lazily created, **non-blocking** fetch stream, registered through `ds_create_stream`.
  - At each copy, the host records a `fork` event on the legacy stream (`ds_stream()`).
  - The fetch stream waits on `fork`, and then the copy is issued on the fetch stream.

If a device fetched nothing, nothing changes: it uses the same `build` closure and the same single pass, with no extra launch. The same holds if the device fetched but none of its copies took the fetch stream (`ds_fetch_pending(device) == 0` after its acquires: synchronous non-cold uploads, or the fetch-stream fallback below). There is nothing to overlap then, so the device keeps the single pass and counts `fetch_split_skipped_no_fork` (`fetch_split_mode`).

If the fetch stream or its events cannot be created on a device, `ds_fetch_copy_h2d` logs once and issues that copy, and every later one on that device, with `ds_moe_copy_h2d_async` on the legacy stream, exactly as without the flag. It never returns an error for that reason.

If a device fetched at least one expert and at least one copy forked onto the fetch stream, the host makes a `FetchPlan` with a 384-bit mask of the fetched experts and the route counts of each half. Then:

| When | On the device's legacy stream |
|---|---|
| Right after that device's acquires | If any resident route exists: `ds_fetch_split_view(keep = 0)` copies the layer's slot-table slice into a persistent 384-entry view with the fetched entries zeroed. Then `ds_moe_build_decode(view, skip_missing = 1)`. |
| Launch phase, first passes | Primary first pass, then peer first pass. Same `ds_moe_run_resident` call as the single pass. A device whose routed experts were all fetched launches nothing here. |
| Late passes, primary | `ds_fetch_join(primary)`: the fetch stream records `join` and the legacy stream waits on it, with no host wait. Then `view(keep = 1)`, which keeps only the fetched entries, the build, and the pass into the same `weighted`. |
| Late passes, peer | `ds_fetch_join(peer)`, `view(keep = 1)`, the build, and the pass into `buffers.output + resident_routes * HIDDEN`. Then `ds_moe_peer_end`, and the collect with destinations in `split_collect_order` (resident experts first, then fetched; each group sorted by `(expert, token)`). |
| Unchanged | `finish`. |

### Stream and event ordering (one device)

```
host:    acquire loop ......................... | view1 build1 | (peer acquire) | pass1 | join view2 build2 pass2 | (collect) finish
         per miss: record fork(L) ; F waits fork ; memcpy on F

legacy L: [prior work W] [tbl] [tbl]... [view1][build1]           [pass1: resident experts]  |wait join| [view2][build2][pass2: fetched] ... finish
                       \fork1   \fork2                                                       ^
fetch F:                [copy e1 ----------------][copy e2 -----------------]  record join --+
```

The copies overlap `build1` and `pass1` and, on the peer, the primary's own work. Without the flag, `pass` sat behind every copy on L.

The fetches start during the acquire loop. That is earlier than the round-4 sketch (launch, then fetch). The fetches cannot share the pass's stream: on a single stream a copy issued after `pass1` would wait for `pass1` to finish, so nothing would overlap.

## 3. Why the outputs are bit-identical

The flag must give bit-identical outputs. That holds when every value the default path writes is written with the same bits, and nothing else is written. The argument, from the code:

1. **Every route is computed exactly once, with the same weights.**
   - Each routed expert of a device is either a hit (resident at its turn) or fetched, never both (`fetched.push` happens only when `!c.slots.contains_key`).
   - View 1 zeroes exactly the fetched entries, and view 2 keeps exactly them (`fetch_split_view`, `native/moe.cu:990`).
   - With `skip_missing = 1`, the builder drops the routes whose view entry is zero and counts them (`native/moe.cu:1215`, fast builder). Every other route gets the same slot pointer the full table holds.
   - A hit's table entry is its unchanged slot: test `fetch_split_hits_keep_their_slots_through_the_group`. A fetched expert's entry is its new slot, the same one the default path's table holds.
2. **Per-expert work is identical.**
   - The builder emits one expert's rows contiguously, token-ascending, and chunks them into jobs of 16 from that expert's first row.
   - An expert is wholly in one half, so it gets the same rows in the same order and the same job boundaries.
   - `project` (`native/moe.cu:93–162`) runs one MMA tile per job. Row `ar0`/`ar1` reads only its own activation. Rows past `job.count` are zero and do not mix into other rows (MMA rows are independent). The split-K boundaries depend only on `splits` and the K dimension.
   - The first pass launches over `max_jobs`/`max_rows` (`batch * K`), like the single pass. The late pass launches over `late_rows` (`src/moe.rs`): the layer's routes whose expert is fetched, an upper bound on the rows and jobs its view can emit. The bound only sets the grid and the scratch stride (`partial`, the paired gate/up offsets); no row's result depends on it. Padded jobs (`count == 0`) return early (`:102`). Padded rows have output −1 and do not write (`:215`).
   - Why the late bound (review 2026-12-06): `project` launches one block column per job, and the row kernels launch one block row per row, padded or not. With `batch * K` the late pass paid the whole padded grid on the critical path after the copies, on every split layer. At C6 with drafts that is 288 rows, ~350k mostly empty `project` blocks per pass.
3. **No order-dependent accumulation.**
   - `rotate_output<Down>` reduces the `splits` partials of one row in a fixed loop order (`:219`) and **stores** (no `+=`, no atomic) to `out[routes[row].output * H]` (`:233`).
   - The only atomics in the decode builders are the `missing` counters (`native/moe.cu:1118`, `:1136`, `:1216`, `:1245`). They write `counts[2]`, which the waiting path never reads.
   - No kernel in the pass adds into `weighted`.
4. **Each output lands in its own slot.**
   - **Primary.** The output is `t*K + rank` (`:1256`). The halves write disjoint rank slots, and their union is the single pass's set: test `fetch_split_halves_cover_the_single_pass`.
   - **Peer.** The output is the compact row `r` within a pass. The late pass writes from row `resident_routes` onward. `split_collect_order` maps compact row `i` to the route the builder put there. `scatter_peer` copies row `i` to `weighted[dest[i]]` as a plain store (`:2211`). The same test checks that the compact rows map to the same rank slots.
5. **The combine is unchanged.**
   - `ds_moe_finish` sums the K rank slots per token in rank order `r = 0..K-1` with `__fadd_rn` (`native/moe.cu:303–313`).
   - It reads `weighted` after both passes and the collect on the primary's legacy stream: the late pass is enqueued before it, and the peer collect waits on `ds_moe_peer_end`, which is recorded after the peer's late pass.
   - The values it reads are bit-identical, so its result is too.
6. **Residency is unchanged.** The acquire loop runs the same acquires in the same order. The extra closure check only reads `slots`. LFU stamps, counts, evictions and fills are identical: test `fetch_split_hits_keep_their_slots_through_the_group`, assertion (3). Fills should therefore match the control within noise.

## 4. Lifetime and ordering rules

### The fetch-stream copy has the same predecessors as before

Each copy's fork is recorded on the device's legacy stream at the call, after its slot was allocated or reused. That covers:

- the reused slot's previous readers (earlier layers' passes, all on this legacy stream);
- a `cudaMallocAsync` block's stream-ordered allocation, and any `cudaFreeAsync` it recycles, on the same stream.

The copy on L had the same predecessors, so the copy now waits on nothing new and is ordered after everything it was ordered after before.

### Nothing on L reads or writes a fetched slot between fork and join

Between the fork and the join, L carries only:

- slot-table updates (which write the table, not the slots);
- view 1 and build 1, which read the table (the fetched entries are masked);
- pass 1, which reads only hit slots.

Pass 1 never reads a slot that a copy of this layer writes. A hit is touched with a stamp greater than `group_start`, and `eviction_candidate` requires `age <= group_start` (`src/moe.rs:1660`), so no later miss in the group can evict or reuse it. A routed expert evicted before its turn becomes a miss itself. The CPU test replays 1,500 groups with evictions inside groups, including that case.

### Everything after the join is ordered after the copies

The join is enqueued before the late pass, and before every later operation on L that could free, reuse or overwrite a fetched slot:

- later layers' acquires, `ds_slot_free` with `cudaFreeAsync(slot, ds_stream())` (`native/moe.cu:805`), and slot reuse;
- the side-stream free of `WW_SLOT_FREE_ALL`, which waits on both legacy streams.

On error paths, `FetchJoinGuard` (`src/moe.rs:4777`) joins both devices on drop. If `ds_fetch_join` cannot enqueue the wait, it drains the fetch stream on the host, and a failed drain is fatal, like `ds_moe_peer_end`.

Memory-pressure paths need no special handling. `ds_slot_pool_release` runs `cudaDeviceSynchronize` on both devices, which includes the fetch stream. `desc_storage` growth does the same.

### Descriptor storage is reused, not duplicated

The round-4 doc asked for separate descriptor regions for the two passes. That is not needed here:

- Both builds and both passes of a device are on the same legacy stream, so build 2 cannot start before pass 1 has finished reading `jobs`/`rows`.
- The engine uses no programmatic dependent launch (grep `Programmatic`: none).
- The same holds for the kernel scratch and for the view buffer.

### Allocations

- The only new allocation is the persistent 384 × u64 view per device (`ensure_fetch_view`, `src/moe.rs:1614`).
- It is allocated before the layer's acquires, with `group_start = clock`, like `ensure_resident_scratch`. Its allocation recovery therefore cannot evict a slot this layer touched.
- It is plain `cudaMalloc` (`ds_slot_table_alloc`), not arena or pool memory, and is freed in `Drop`.

### Arena v2

`WW_FETCH_SPLIT` is on the allow-list as `Either`: 0 and 1 are audited, and any other value refuses the arena.

- The split layer allocates no arena slice.
- Every reader of an arena buffer (`x`, `weighted`, `packed`, the graph entry's buffers) is still the owner's legacy stream; the peer reads only link-owned staging.
- The fetch stream reads pinned cold copies and writes expert slots, neither of which is arena memory.

This still needs the poison boot (`WW_DECODE_ARENA_POISON=1`).

### Other constraints

- **No host syncs.** The new path adds none. `ds_fetch_join` enqueues a stream wait; the only host wait is on its failure path.
- **`WW_MOE_STATS`.** The flag is independent of `WW_MOE_STATS`. The new counters are relaxed atomics, like `resident_wait_layers`. Host timers run only with `WW_STEP_TIMING=1`.
- **Thread safety.** The fetch state is one static entry per device. Only the engine thread's resident decode path uses it. The prompt threads (`WW_PROMPT_THREADS`) never set `fetch_split`.

## 5. Counters (`/metrics` → `decode_moe`)

| Field | Meaning |
|---|---|
| `fetch_split` | The flag |
| `fetch_split_layers` | Waiting layers in which at least one device split |
| `fetch_split_late_experts` | Distinct experts run in late passes (fetched) |
| `fetch_split_first_launches` / `fetch_split_late_launches` | Passes launched on split devices |
| `fetch_split_joins` | Late passes whose device had fetch-stream copies to join. Invariant: equals `fetch_split_late_launches` (a device splits only when it forked) |
| `fetch_split_skipped_no_fork` | Devices that fetched but issued no fetch-stream copy (synchronous uploads or the stream fallback), run as the single pass |
| `fetch_split_first_launch_ms` | `WW_STEP_TIMING=1` only: host ms on split layers from the start of the acquires to the last first-pass enqueue |
| `fetch_split_late_launch_ms` | `WW_STEP_TIMING=1` only: host ms from there to the end of the launch phase (late passes plus the peer collect enqueue) |

## 6. Failure modes and limits

- **The fork is conservative.** A copy still waits for everything already queued on its device's legacy stream, as before. On the peer that includes its queued TP-dense halves and staging copies (the F1/F3 concern in round 4). The gain is the overlap with the first pass and with the primary's work. The fetch itself does not start earlier than today. Starting it earlier would need per-slot last-reader events, which is a follow-up.
- **Launch overhead.** Each split device adds two view kernels, one build and one five-kernel pass, about 20–40 µs of host issue. With few misses at C1 this can eat most of the gain. Layers without fetches pay nothing. The late pass's grid is bounded by its rows (`late_rows`), so its GPU cost scales with the fetched routes, not with `batch * K`.
- **Synchronous uploads are not hidden.** Non-cold misses (`ds_moe_upload_parts`, pageable `cudaMemcpy`) still block the host. Only cold-plan misses take the fetch stream. A device whose misses were all synchronous keeps the single pass (`fetch_split_skipped_no_fork`), so it does not pay the two-pass cost without overlap.
- **Fetch-stream creation failure.** That device falls back to legacy-stream copies with a one-time log line, and its layers then count as `skipped_no_fork`.
- **Copy-engine contention.** The H2D copies now run concurrently with kernels and may share copy engines with P2P staging and collect copies. Check the gate capture.
- **nsys labels.** E0 labels ~21 fetches per step as "P2P GPU 1→2". The code has no device-to-device expert copy; every decode miss is an H2D from `cudaHostAllocPortable` memory. The gate capture should confirm that these copies now appear on the fetch stream.
- **A wrong partition would not fail quietly.** If a route were dropped from both halves, the output would differ and the hash gate would catch it. If the join were missing, the late pass would read a half-copied slot; the GPU identity test has a negative control for this (`FETCH_SPLIT_NO_JOIN=1`).
- **Not combined with** `WW_RESIDENT_NOWAIT` (a different branch), CPU experts, or `WW_PREFETCH`.

## 7. Tests

**CPU tests** (`CUDA_VISIBLE_DEVICES= cargo test --release --locked --features recipe-prefill,flashinfer-prefill`): 224 passed, 0 failed, 67 ignored. The new tests are:

- `moe::tests::fetch_split_plan_partitions_routes`: the resident/fetched route sets, the mask words, empty, all resident, all fetched, a device with no routes, out-of-range experts.
- `moe::tests::fetch_split_halves_cover_the_single_pass`: a host model of the builder (rows, outputs, staged rows) for none / one / three / all fetched. Each expert is in exactly one half with identical rows, the rank slots equal the single pass's, and the peer's compact rows in `split_collect_order` reach the same rank slots. Without a plan the order is the old `(expert, token)` order.
- `moe::tests::fetch_split_hits_keep_their_slots_through_the_group`: 1,504 acquire groups with in-group evictions, including a routed expert evicted before its turn. Hits keep their slots and no upload lands in a hit's slot. The fetched experts are the uploads. Slots, stamps, LFU order, clock and fills equal the plain waiting path's.
- `decode_arena_v2::tests::fetch_split_runs_with_the_arena`: 0, 1 and unset keep the arena on; other values refuse it.

**GPU test (ignored, for the validator):** `moe::tests::cuda_fetch_split_matches_single_pass`. It is model-free, uses one GPU and ~0.5 GB, and runs with synthetic expert slots:

- **Reference:** the single pass over the full table.
- **Split:** the fetched experts are uploaded with `ds_fetch_copy_h2d` from pinned copies into fresh 0xFF-poisoned slots. Then view 1, build 1, pass 1, join, view 2, build 2, pass 2.
- **Assertion:** bit-identical outputs in both the primary layout (rank slots) and the staged layout (after the collect order), for none / one / three / all fetched.

`tests/moe_pressure.cu` mocks CUDA with a fake runtime (`CUDA_VISIBLE_DEVICES=""`). Modelling stream and event ordering there would test the mock, not the mechanism, so the device test lives in `src/moe.rs` with the other `cuda_*` tests.

```bash
cd /tmp/ds4-fetch-hiding
WW_FAST_BUILD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  nice -n 19 env CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
  cuda_fetch_split_matches_single_pass -- --ignored --nocapture
# Negative control (expect "DIFFERENT" lines for the fetched cases, not a failure):
FETCH_SPLIT_NO_JOIN=1 WW_FAST_BUILD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  ... cuda_fetch_split_matches_single_pass -- --ignored --nocapture
```

Run it again with `WW_FAST_BUILD=0` to cover the serial builder.

## 8. A/B plan (round-4 common protocol, 2-sample cap)

**Image.** Build from this worktree (as in `docs/notes/candidate-r68-2026-12-05.md`):

```bash
cd /tmp/ds4-fetch-hiding
nice -n 19 env CARGO_BUILD_JOBS=6 CUDA_HOME=/usr/local/cuda \
  WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
  cargo build --release --locked --features recipe-prefill,flashinfer-prefill
docker build --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" -t ds4-flash-rs:fetch-split-20261206 .
```

With the flag unset, the image runs the same code paths as r68c: control arms on this image are flag-off controls.

**Order:**

1. The GPU identity test (§7).
2. One poison boot: `WW_FETCH_SPLIT=1 WW_DECODE_ARENA_POISON=1`, C6 `--rounds 1` and C1 `--rounds 1`. Pass condition: no `POISON CHECK FAILED`, no Xid.
3. The C / X / C bracket, 2 samples per workload, every boot on `production.env` (r68c) plus `WW_MOE_STATS=0 WW_STEP_TIMING=1`, 600 W, a fresh prefix tier, GPU core dumps on, the hang watchdog, and the env check.

   Per boot: cold six-client 404k coding prime, then the following workloads in order (HIST = `benchmarks/results/agents/vllm-gap-coding-20261205/histories.json`):

   | Workload | Command |
   |---|---|
   | C6 | `tools/long_decode.py --histories $HIST --clients 6 --output 768 --rounds 2` |
   | C1 | `tools/long_decode.py --histories $HIST --clients 1 --output 768 --rounds 2` |
   | 25k C6 | `tools/edit_scaling.py --clients 6 --waves 2 --vary 7` |

   With the R3 drivers (copy `arm.sh`, `session.sh`, `check.py`, `summarize.py`, `watchdog.sh` and `core-compose.yml` from `benchmarks/results/agents/r3-kernels-20261206/` into a new `benchmarks/results/agents/r4-7-fetch-split-<date>/` and point `WW_BENCH_OUT` there):

   ```bash
   CF="WT=/tmp/ds4-fetch-hiding,WW_IMAGE=ds4-flash-rs:fetch-split-20261206,WW_STEP_TIMING=1"
   K="CHECK=--off,CHECK=--arena2"
   env -u SHELLOPTS bash $O/session.sh \
     "PF:poison,$CF,WW_FETCH_SPLIT=1,WW_DECODE_ARENA_POISON=1,$K" \
     "C1:abx,$CF,$K" "X1:abx,$CF,WW_FETCH_SPLIT=1,$K" "C2:abx,$CF,$K"
   ```

4. An nsys gate in X (`gate` kind, `WW_NVTX=1`). Expected:
   - both-idle "copy engine busy" falls from 5.59 to ≤ 2 ms per C6 step;
   - the expert H2D copies appear on a non-default stream;
   - owner idle behind peer fetches falls from 1.15 ms.

**Gates:**

- identical `rows[*].sha256`: prime 6/6, C6 18/18, C1 3/3, 25k 2/2;
- fills ≤ 1.05× the control mean (coding, C1 and 25k). Residency is unchanged by construction, so this is a regression check;
- 25k C6 within 3 %;
- VRAM floor ≥ control − 100 MiB (the new memory is 2 × 3 KiB);
- no Xid (17 → 17), no core, no fatal line, watchdog silent;
- C1 and C6 above both neighbouring controls and outside the known flag-off bands (C1 220.0–223.9 tok/s; C6 `forward_ms` 65.9–67.6);
- `/metrics` `decode_moe.fetch_split_layers > 0` and `fetch_split_joins == fetch_split_late_launches` in X; all zeros in C.

**Expected:** C6 −2 to −4 ms forward (−3 expected), C1 −0.5 to −0.9 ms per step (round-4 estimate). A C1 result inside the noise band is plausible because of the launch overhead (§6).

## 9. REVIEW-CHECKLIST

A reviewer must check each item below. Items 14 and 15 were added after the first review. Each one has the author's self-audit.

| # | Check | Self-audit (file:line in `experiment/fetch-hiding`) |
|---|---|---|
| 1 | **Default path unchanged.** With the flag unset, only dead branches are added: `split == false`, so `cache.fetch_split` stays false; the closure's `split && …` short-circuits; `fetched` stays empty, so the original `build` call runs; `plans` are `None`, so `first_pass` reduces to `!routes.is_empty()`; the collect order is the old sort; `FetchJoinGuard` is not created; no view is allocated. The upload branch keeps `ds_moe_copy_h2d_async`. | `src/moe.rs:4122`, `:4287–4290`, `:4321–4336`, `:4348`, `:4400–4412`, `:4540`, `:2297–2303`. The peer block was split in two `if let`s with the same filter. Order on the default path is still run → collect. |
| 2 | **Partition is exact.** Fetched = experts with no slot at their acquire turn. Hits keep their slot for the whole group. View 1 and view 2 masks are complements over the routed experts. | `src/moe.rs:4330`; eviction guard `age <= group_start` `:1660`; kernel `native/moe.cu:990–1004`; tests `fetch_split_hits_keep_their_slots_through_the_group`, `fetch_split_halves_cover_the_single_pass`. |
| 3 | **Builder semantics.** `skip_missing = 1` drops only routes whose view entry is 0, in both builders. Without CPU routes, no other route has a zero entry. | `native/moe.cu:1117` (serial builder) and `:1215` (fast builder). CPU-route layers are excluded: `src/moe.rs:4287`. |
| 4 | **No order-dependent accumulation.** Expert outputs are plain stores. The split-K reduce runs in fixed order. Finish sums in rank order. No atomics on outputs. | `native/moe.cu:219–233`, `:303–313`, scatter `:2211`; atomics only in the builders' `missing` counter (`:1118`, `:1136`, `:1216`, `:1245`). |
| 5 | **Peer compact rows.** The late pass's output offset (`resident_routes * HIDDEN`) is in bounds and matches `split_collect_order`. | `src/moe.rs:4527` (offset), `:4768` (order). `resident + fetched = remote.len() ≤ max_rows`. Test covers the row mapping. |
| 6 | **Fork covers every predecessor the old copy had.** The event is recorded on `ds_stream()` of the destination device after the slot allocation or reuse, and the fetch stream waits on it before the copy. The stream is non-blocking, so the legacy stream does not implicitly wait for it. | `native/moe.cu:939–958`; current device is the destination (`cudaSetDevice(device)` around the acquire loop, `src/moe.rs:4310`, `:4338`). |
| 7 | **Join before any reader or freer.** The late pass waits on the join. No legacy work between fork and join touches a fetched slot. Later frees and reuse are on the legacy stream after the join. Error paths are covered by `FetchJoinGuard`. | `src/moe.rs:4470–4471`, `:4503–4504`, guard `:4290`/`:4777–4786`; `ds_slot_free` `native/moe.cu:805`. |
| 8 | **Descriptor and scratch reuse between the two passes is stream-ordered.** No PDL; same legacy stream per device. | `ds_moe_run_resident` launches on `nullptr` (legacy), `native/moe.cu:1353`; builders and view on `ds_stream()`. |
| 9 | **The peer collect waits for the peer late pass.** `ds_moe_peer_end` records `done` on the peer stream after the late pass is enqueued. | `src/moe.rs:4503–4530`, before `ds_moe_peer_end` at `:4551`; `native/moe.cu:2107`. |
| 10 | **View allocation cannot evict a touched slot.** It is allocated before the acquires, once per device, and freed in `Drop`. | `src/moe.rs:1614–1626`, call `:4122–4133`, `Drop` `:2359`. |
| 11 | **Arena v2 audit.** No arena slices; readers stay single-stream; allow-list entry `Either`; test. Poison boot pending. | `src/decode_arena_v2.rs:134`; test `fetch_split_runs_with_the_arena`. |
| 12 | **No host sync in the step.** Only enqueues, except the join's failure path (drain, else fatal). | `native/moe.cu:960–984`. |
| 13 | **`WW_MOE_STATS=0` semantics.** The flag is not tied to `metrics`; `report_pass` is unchanged; counters are relaxed atomics; timers run only with `WW_STEP_TIMING=1`. | `src/moe.rs:4933–4953`, `decode_moe_stats` `:4975`. |
| 14 | **Split only with a fork.** A device splits only when `ds_fetch_pending(device)` is set after its acquires. Pending is per-device host state, set by a forked copy and cleared by every join (late pass or guard), so it reflects this layer's copies on this device only. Otherwise the original `build` and single pass run, and `fetch_split_skipped_no_fork` is counted. Every split device therefore joins: `joins == late_launches`. | `src/moe.rs:4352` and `fn fetch_split_mode` `:4798`; `native/moe.cu:968`; test `fetch_split_hits_keep_their_slots_through_the_group` (fork model, truth table, invariant). |
| 15 | **Stream-creation fallback.** On a creation failure: one log line, the error is cleared (not sticky), and the copy goes through `ds_moe_copy_h2d_async` on the legacy stream, now and later on that device. No pending flag is set, so the layer keeps the single pass. | `native/moe.cu:950–958`. |
| 16 | **GPU identity test passes, and its negative control shows a difference.** | Not run (CPU-only task). Command in §7. |

Doubts the reviewer should weigh:

- Whether the conservative fork leaves enough overlap on the peer (§6).
- Whether the extra launches cancel the C1 gain.
- The nsys "P2P" label for the expert fetches (§6).
