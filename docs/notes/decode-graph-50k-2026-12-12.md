<!-- status: rejected
conclusion: Decode graphs at planning contexts (~50k): the per-step host decision points, what each needs to leave the graphed region, four coverage levels with modelled ms per step (L2 = F9 stage B/C made production-compatible, -0.31 to -0.38 ms at ~50k, 2.7x its 404k value; L3 full step -1.1 to -1.4 with PDL), and a same-boot measurement kit (WW_DECODE_GRAPH runtime-switchable 0 <-> boot mode, flag-change recapture, host-sync guard and inventory test, per-step counters, LRU shape cache). Build L2 only if the kit's bracket and a PDL-era replay both clear -0.25 ms. Measured in session Q (2026-12-12, §9): bit-identical (identity test passes once its first pass is discarded; every bracket hash equal) but slower: on a WW_DECODE_GRAPH=2 boot the graph arm costs +1.49 / +1.54 ms per planning T = 1 step and +1.55 ms on plan1 greedy against the runtime-eager arm (kill rule > -0.15 ms): graphs at planning contexts killed, L2 not built.
link: ../../benchmarks/harness/plans/decode-graph-50k.md
-->
# Decode graphs at planning contexts: host decision points, coverage levels and a measurement kit (2026-12-12)

Design and first implementation step for closing the host-bound part of the planning-decode gap with CUDA graphs. For
whoever runs the [decode-graph plan](../../benchmarks/harness/plans/decode-graph-50k.md) or builds the next level.

CPU-only: no GPU, no container. Branch `feature/decode-graphs-50k` from `main` `c47ad99d`.

**Inputs**

- [Planning-gap ledger](planning-gap-ledger-2026-12-12.md) §3.3–3.5 (N2 / N7 replays at ~50k, the levers table).
- [C1 launch removal](c1-launch-removal-2026-12-08.md) (404k replay model, PDL design, the feature-by-feature
  refusal table of §2a).
- [Stage B/C design](decode-graph-stage-bc-2026-12-06.md) and its [F9 report](../../benchmarks/reports/f9-graph-stage-bc-20261206.md)
  (`WW_DECODE_GRAPH=2`: what is captured, multi-device capture, fingerprints, measured memory).
- [Decode-step graphs, stage A](decode-step-graphs-2026-12-05.md) (`=1`, the FFN-entry prototype).
- The code: `src/decode_graph.rs`, `src/attention.rs` (`graph_head` / `graph_body` / `graph_tail`), `src/moe.rs`
  (route read-back, `graph_ffn_segment`), `native/decode_graph.cu`, `src/hop.rs`, `src/upload_stream.rs`.

## 0. Answer first

- **What is captured today: nothing in production.** `WW_DECODE_GRAPH=2` (F9 stage B/C) exists, default off. A boot with
  it turns hop fusion, the upload stream and prompt buffer release off (their refusal lists), so it can not run beside
  the production wires. Until this branch it also refused every `/admin/flags` change.
- **Per decode step the host waits for the GPU at ~52 points (greedy; ~54 at T = 1)** (§1): 40 route read-backs, 2 Engram uploads, the
  layer-20 hand-off, the head and sampling read-backs, and the drafter's 3 router waits and 4 select read-backs. Each
  one ends any captured region.
- **Only one of them blocks a full-step graph: the route read-back.** The host turns the routes into expert residency,
  misses and launch grids. Everything else can move to the device, into a pinned fixed buffer, or out of the graphed
  region (§2).
- **Levels and modelled value at planning C1, ~50k, 3 rows** (untraced replay; §3):

  | Level | What is graphed | ~50k ms / step | 404k ms / step | Status |
  |---|---|---:|---:|---|
  | L0 | nothing | 0 | 0 | production |
  | L1 | per-device segments between the TP / hop wires and the eager body | −0.2 to −0.25 (estimate) | ~−0.1 (estimate) | not built |
  | L2 | whole layer except the expert pass (F9 `=2` with the hop wires inside) | **−0.31 to −0.38** | −0.09 to −0.20 | `=2` built; production-compatible part not built |
  | L3 | full step: + expert pass, tail, drafter | −0.32 to −0.60 (`AB`); −1.14 to −1.43 with PDL (`ABTP`) | −0.33 (`AB`) | blocked by the route decision |

- **PDL is the complementary lever** (§4): −0.24 to −0.47 ms at ~50k on the dense, hop and MoE chains, bit-exact, no
  capture. Graphs and PDL stack (`AP` −1.03 against `P` −0.58 at N2).
- **Implemented here (part B, §6): a same-boot measurement kit, not a speed level.** `WW_DECODE_GRAPH` is now
  runtime-switchable between 0 and the boot's mode, a runtime flag change drops and recaptures every graph, a
  host-sync guard refuses (and counts) any host wait inside a recording, every blocking call site is checked by a test,
  `/metrics` reports per-step replays, captures, misses and host syncs, and the shape cache evicts least recently used.
- **Recommendation (§5):** run the kit's bracket (`=2` against runtime `=0` on one `=2` boot, ~1.5 h) beside step 1 of
  the [planning-gap round](../../benchmarks/harness/plans/planning-gap-round.md). Build L2 (10–12 days) only if the
  bracket shows ≥ 0.25 ms and a replay of the PDL-era capture still prices `A` ≥ 0.25 ms. Kill graphs at planning if
  the bracket is < 0.15 ms.

## 1. What breaks capture: the host decision points of one decode step

A CUDA graph replays fixed kernels with fixed arguments. A region can only be captured if the host needs no GPU result
inside it. The points below are where the engine thread blocks on the GPU today. Counts are per solo planning step at
~50k (N2 capture, [ledger §3.3, §3.5](planning-gap-ledger-2026-12-12.md#33-host-and-launches-the-step-is-host-bound-at-50k)).

| # | Decision point | Where | Per step | What the host decides | Guard site (§6.2) |
|---:|---|---|---:|---|---|
| H1 | Route read-back | `moe.rs` `RouterRead::scores` → `ds_moe_router_wait` | 40 (+3 drafter) | Expert residency and LFU, misses to upload, per-expert jobs, launch grids of the expert pass | `RouteReadBack` |
| H2 | Expert-miss upload | `moe.rs` `acquire` (after H1) | ~2.4 fills / step at 404k C1 ([C1 note §2b](c1-launch-removal-2026-12-08.md#b-expert-pass-graph-on-resident-layers)); planning not measured | Slot choice, eviction, H2D of the expert | follows H1 (already refused while recording) |
| H3 | Engram rows | `engram.rs` `apply` → `ds_engram_unpack` (synchronous pageable copy) | 2 (layers 1, 14) | Nothing: the rows were gathered on the host from known token ids | `EngramUnpack` |
| H4 | Layer-20 hand-off | `runtime.rs` `move_activation` (D2H, then H2D) | 1 | Nothing: a copy through the host | `DeviceRead` |
| H5 | Head and greedy commit | `runtime.rs` `sample*`, split argmax rows, `to_host` | ~2 | Accepted length, next tokens, stop | `DeviceRead` |
| H6 | Drafter gate and select | `draft.rs`, `confidence.rs`: 9 sequential `markov_parts`, confidence read-back | 4 blocking copies (0.96 ms traced) | Proposed chain length, the next step's row count | `DeviceRead` |
| H7 | T = 1 sampling path | `runtime.rs` `markov_sample_batch` ids, `spec_verify` read-back | +1–2 at T = 1 | The sampled chain to verify, accepted length | `DeviceRead` |
| H8 | Lookup | `prompt_lookup.rs` (host search) | 0 syncs | Lookup proposals (rows) from committed tokens | – |
| H9 | No-wait builder counts | `moe.rs` `ds_desc_counts_wait` (`WW_RESIDENT_NOWAIT`, off) | 0 in production | Miss fix-up after device-built jobs | `BuilderCounts` |
| H10 | Lookahead routes | `moe.rs` `ds_event_wait_host` (lookahead route, off) | 0 in production | Prefetch | `LookaheadRoutes` |
| H11 | Scratch fence, arena poison check, slot-table verify | `runtime.rs` `ScratchFence::wait`, `ds_arena_sync`; `moe.rs` `slot_table_mismatches` | 0 in steady decode | Lifetime and debug checks | `ScratchFence`, `ArenaSync`, `SlotTableRead` |
| H12 | `cudaMemGetInfo` | meminfo cache | ~3 at 404k C1 (r77) | Expert-cache headroom | not a stream sync; must stay outside a recording (allocation path already refused) |

- H1 is the only point **inside** every layer where the next launches depend on data the GPU just produced. The rest
  sit between layers (H3, H4) or in the step tail (H5–H7).
- The step tail (H5–H7) decides the next step's **row count**. That is the graph key (the row bucket), so it is
  naturally outside any per-step graph: vLLM also picks its graph by batch size on the host.

## 2. Moving each point out of the graphed region

**Identity argument (applies to every option).** A replay launches the captured kernels in the captured order with
the captured arguments. If every input sits at the captured address and every per-step value is data in device
memory, the replay computes bit for bit what the eager launches computed. The risk is a stale argument or pointer,
not arithmetic. F9 proved this on the GPU for `=2` (85,280 replays, 45,440 route read-backs verified, every hash
equal; [F9 report](../../benchmarks/reports/f9-graph-stage-bc-20261206.md)). The fingerprints (scratch epoch, TP
staging epoch, arena base, read-back buffer, attention workspace) catch a moved address and recapture.

| # | Option | Mechanism | Exactness | Cost / blocker |
|---:|---|---|---|---|
| H1 | **Device-side expert decision** | `WW_GPU_DISPATCH` + `WW_FAST_BUILD` already route, group and build descriptors on the GPU; only the compact routes come back. A graph needs fixed-geometry expert kernels that read counts and slots from memory (the `WW_RESIDENT_NOWAIT` family) | Same kernels per expert job; job order must match the host's | Measured **+2.0 ms per step** at 404k C1 for the sync-free resident path (F2b, [C1 note §2b](c1-launch-removal-2026-12-08.md#b-expert-pass-graph-on-resident-layers)). Misses still need the host. Blocks L3 |
| H1 | Host-function node | A host node runs on a driver thread in stream order but may not call CUDA; acquire uploads and allocates, and the expert grids are kernel parameters | – | **Not viable** for the route decision (unlike vLLM's NVMe Engram gather, which only fills a pinned buffer) |
| H1 | **Hoist: split at the read-back** | Graph up to the read-back (router, top-k, D2H as an external event node), expert pass eager, graph again from the collect | Already F9's design | None: this is L2 |
| H2 | Hoist | Misses happen only after H1; with H1 eager they stay eager | – | – |
| H3 | Fixed pinned buffer + memcpy node, or the async copy (`S` lever) | The rows are gathered from token ids the host knows before the step; copy them into a fixed pinned buffer before the replay | Same bytes | The `S` lever ([ledger rank 2](planning-gap-ledger-2026-12-12.md#4-levers-ranked-deliverable-c)) does the async half, −0.15 ms on its own |
| H4 | Peer copy node | `cudaMemcpyPeerAsync` from the fixed arena; needs a stream-ordered drop of the source (the old `WW_DECODE_PEER_MOVE` was refused by arena v2) | Same bytes | +1 day ([C1 note §2f](c1-launch-removal-2026-12-08.md#f-not-in-the-brief-remove-the-syncs-that-reset-the-lead)) |
| H5–H7 | Hoist (step tail) | They decide the next step's rows, i.e. the graph key | – | A tail graph per row bucket would only help if the tail were host-bound: `T` is −0.14 ms, `D` −0.03 ms (drafter GPU-bound) |
| H7 | Device-resident sampled ids | The sampling-path diet keeps sampled ids on the device for the verify forward | Same draws if arithmetic unchanged | Ledger rank 1, its own item |
| H8 | Host, before the step | Pure host work on committed tokens | – | – |

## 3. Coverage levels

### 3.1 Definitions and modelled value

ms per step, untraced replay model (`nsys_host_replay.py`), Δ against today. ~50k = N2 (3.04 rows) and N7 (8.01 rows)
of the [ledger §3.4](planning-gap-ledger-2026-12-12.md#34-what-host-and-launch-removal-is-worth-replay-model-untraced);
404k = r77 C1 of the [C1 note §1.7](c1-launch-removal-2026-12-08.md#17-host-time-model-what-launch-removal-can-buy-cpu-gono-go).
Replay cost per graph 12 / 25 µs; deltas do not add.

| Level | Graphed per layer | Eager per layer | N2 | N7 | C3 | 404k C1 |
|---|---|---|---:|---:|---:|---:|
| L0 | – | everything | 0 | 0 | 0 | 0 |
| L1 | per-device segments: `wq_a` + q norm; window prep; attention core + window writes + output rotation + `wo_a`; FFN prepare + router + top-k + shared expert | TP projections with their hop pollers, the body (compressor, index), staging push, expert pass | −0.2 to −0.25 (estimate) | – | – | ~−0.1 (estimate) |
| L2 | head + tail, multi-device, hop wires inside (`A`) | the body, the expert pass | **−0.38 / −0.31** | −0.41 | −0.59 | −0.14 (−0.09 to −0.20) |
| L2+ | `A` with the body captured (`A_all`) | the expert pass | not modelled | – | – | −0.19 |
| L3 | + expert pass (`AB`) | the read-back, misses | −0.60 / −0.32 | −0.70 | −0.87 | −0.33 |
| L3 + tail + PDL | `ABTP` | – | −1.43 / −1.14 | −1.55 | −1.89 | – |

- **L1 estimate** (not modelled): the replay model prices `A` from ~50 captured launches per layer at ~1.5 µs each,
  less 2 × 12 µs of multi-device replay cost. L1 captures ~30 of them (the TP projections and hop kernels stay out) in
  4 single-device graphs at ~3 µs each. Net host time per layer: ~33 µs against `A`'s ~51 µs, i.e. ~0.65 × `A`.
- **L2 is worth 2.7 times its 404k value at ~50k** (−0.38 against −0.14): the reopen condition of the C1 note
  ("graphs only if a later capture shows the host back on the path") is met.
- **L3 needs the device-side expert decision** (§2 H1). With the only measured design at +2.0 ms per step, L3 is not
  buildable as a next step.

### 3.2 What blocks L2 in production today, and the fixes

From the [C1 note §2a](c1-launch-removal-2026-12-08.md#a-f9-stage-bc-revived-head--tail-graphs-per-layer-attention-dense-router-shared-expert), checked against this `main`:

| Production feature | What breaks | Fix | Days |
|---|---|---|---:|
| Hop fusion `staging,tp,collect` | A poller's expected sequence number is a kernel argument (`native/hop.cu` `g->seq`): a replay would wait for a stale value | Device-side sequence counters per channel, used by the eager and the graph path alike | 3 |
| Hop TP input direct (`q_norm` stores into the peer landing) | `graph_head` calls `normalize_q` without the remote store | Same remote pointer (the landings are never freed) | in the above |
| Early staging, HC side stream | Registered stage stream / side stream inside a capture | Unregistered stand-in streams forked and joined by events (F9 §3 pattern) | 2.5 |
| Upload stream `attn,route` | `=2` keeps its own table upload on the legacy stream | Keep the table upload eager on the upload stream, ordered by an event before the replay | 1.5 |
| Current attention path | `graph_head` predates `WW_DENSE_GROUPED` (one grouped `wq_a`+`wkv` launch), grouped index projections and batched index selection | Re-merge the segments onto `forward_group`; identity on the GPU | 2–3 |
| Runtime flags | Every change was refused on a graph boot | **Done on this branch** (§6.1) | – |

### 3.3 Memory and graph variants

- **Keys are row buckets, not session layouts.** `=2` keys a graph by (device, layer, row bucket, verification,
  segment, attention column count). Per-session positions, windows and pick pointers are data in the descriptor table,
  so 1–9 verify rows × 1–6 sessions collapse into the bucket set (default `1,2,4,6,8,12,16,24,32,36`, vLLM's capture
  sizes; [stage B/C §1.3](decode-graph-stage-bc-2026-12-06.md#13-what-varies-per-step-and-where-it-goes)).
- **Planning C1** (1–10 rows): buckets 1, 2, 4, 6, 8, 12 → ~6 × 40 layers × 2 segments ≈ 480 graphs, plus the
  non-verification single-row keys (estimate).
- **Planning C3** (up to ~30 rows): + 16, 24 and the exact 25–31 rows below the 32-row tile switch.
- **Measured envelope (F9):** 1,360 graphs at peak cost 0.20–0.27 GiB of free VRAM per device, including the 20 MiB
  arena; not isolated ([F9 report](../../benchmarks/reports/f9-graph-stage-bc-20261206.md)). That is ~0.3 MiB per
  graph (estimate). It cost 5–16 % more expert fills.
- **L1** would hold about twice as many graphs (4 per layer), each smaller; memory unmeasured.
- **Bounded cache:** `WW_DECODE_GRAPH_MAX` (default 2048) now evicts the least recently launched graph (§6.4).

### 3.4 Interactions

| Interaction | Effect on graphs | Handling |
|---|---|---|
| Runtime flag change | Kernel variants, tile switches and fusions are baked into captured graphs | A change bumps the flag generation; the next step drops every graph and every per-key verdict (§6.1) |
| `WW_HEAD_PARALLEL_MIXED` | Prompt chunks run in their own `forward_layers` call (`target_prefill`: ineligible) before the decode group | Unaffected; a larger chunk regrows dense scratch or TP staging, which moves fingerprints and recaptures once |
| Prefix restores mid-step | Restores happen at admission, between engine calls, and write session caches | Session caches are reached through descriptor-table pointers (data); nothing captured moves |
| Expert-miss path | The expert pass is eager at L1–L2 | Unaffected. At L3 a layer with a miss must leave the graph (the read-back stays) |
| Two homes, `WW_DECODE_TP` | Their own forward paths | Never planned (`Ineligible`) |
| Padding across a kernel switch | A padded launch could run another kernel than the real rows | Buckets never cross the 32-row MXFP8 switch, `WW_VERIFY_MX_TILES_UPTO`, nor (new) the grouped attention's v2/v3 row threshold (§6.3) |

## 4. PDL where graphs cannot reach

Programmatic dependent launch lets a kernel's CTAs start while its same-stream predecessor drains; the dependent waits
in `griddepcontrol.wait` before its first dependent read ([C1 note §2c](c1-launch-removal-2026-12-08.md#c-programmatic-dependent-launch-or-fewer-and-bigger-kernels-without-graphs)).

| Scope | ~50k (N2) | 404k C1 | Exact | Days |
|---|---:|---:|---|---:|
| Dense family only | −0.32 (ideal) | −0.31 / −0.16 (ideal / half) | by construction | 5 |
| Dense + hop + MoE chains | −0.47 / −0.24 | −0.52 / −0.26 | by construction | +4 |
| Everywhere | −0.58 / −0.30 | −0.63 / −0.32 | by construction | – |

- **Where it reaches that graphs do not:** the expert pass (13 launches per layer after H1), the step tail and the
  drafter, i.e. every region H1 and H5–H7 keep eager.
- **Stacking:** graphs keep PDL edges as programmatic edges, so the two add (`AP` −1.03 against `P` −0.58 at N2).
- **Open question:** whether the attribute is honoured on the legacy NULL stream the engine issues on (`ds_stream()` =
  0). The PDL plan's GPU probe (½ day) settles it.

## 5. Recommendation, kill rule and GPU plan

1. **Measure before building** ([plan](../../benchmarks/harness/plans/decode-graph-50k.md), ~2 h of GPU):
   - step 1 of the [planning-gap round](../../benchmarks/harness/plans/planning-gap-round.md) (the T = 1 nsys capture)
     confirms the host-bound picture (D1: `res_wait` < 10 µs in ≥ 60 % of layer-steps);
   - the kit's held bracket on one `WW_DECODE_GRAPH=2` boot: arms runtime `=0` against `=2`, `plan1` greedy and
     planning T = 1 halves at both seeds, guards.
2. **Read the bracket as an upper bound.** A `=2` boot runs without hop fusion and the upload stream, so its eager
   arm issues more host calls per layer than production, and graphs remove more of them.
3. **Go / kill for L2 (10–12 days):**

   | Bracket (`=2` − runtime `=0`, planning C1, both seeds) | PDL-era replay of `A` | Verdict |
   |---|---|---|
   | ≤ −0.25 ms | ≤ −0.25 ms | Build L2 (§3.2), then the full gate set |
   | ≤ −0.25 ms | > −0.25 ms | Park until PDL lands and re-trace |
   | −0.15 to −0.25 ms | any | Park; reopen if a later capture prices `A` ≤ −0.3 ms |
   | > −0.15 ms | any | **Kill graphs at planning**; record in the ledger |

4. **L1 is not recommended on its own:** ~0.65 × `A` for most of L2's engineering (the attention re-merge and the
   stand-in streams), without lifting the hop-fusion refusal it avoids.
5. **L3 stays parked** until a device-side expert decision costs < 0.3 ms per step (F2b measured +2.0).

## 6. Implemented on this branch (part B): the measurement kit

Nothing changes on a boot without `WW_DECODE_GRAPH`: no step is planned, the guards only count.

### 6.1 `WW_DECODE_GRAPH` at runtime, and recapture on flag changes

| Item | Behaviour |
|---|---|
| Runtime values | `POST /admin/flags` accepts `0`, `1`, `2` and `""`; the merged view is refused unless the value is off (`0` / unset) or the boot's own mode (`decode_graph::runtime_refusal`). Not idle-only: no graph state crosses a step |
| Dispatch | `decode_graph::active_mode()`: the boot mode, or 0 while a runtime `0` is in effect. A graph boot switched off runs its steps eagerly, HC side stream included (its side contexts are now created at boot on graph boots too) |
| Structural | `decode_graph::mode()` (boot) still sets the arena layout and the hop-fusion / upload-stream / prompt-release refusals |
| Flag changes | `graph_guard` no longer refuses changes on a graph boot. Each change bumps the generation; the next `forward_layers` (`step_boundary` → `observe_flags`) destroys every graph, clears every per-key verdict and the node-count references. Keys warm up and record again |
| `/metrics` | `decode_graph.active_mode`, `flag_invalidations` |

### 6.2 Host decision-point guard and inventory test

- `decode_graph::HostSync` lists the sync sites of §1 (H1, H3–H7, H9–H11). Every blocking call site calls
  `host_sync(site)` before the native call: it counts per site, and inside a recording it fails the recording (the
  segment then runs eagerly) and counts `capture_host_syncs`. Paths that cannot fail (`RouterDrain::drop`) count with
  `note_host_sync`.
- The test `every_blocking_call_is_behind_its_host_sync_guard` scans `src/` (outside test modules) for every blocking
  native call (`ds_moe_router_wait`, `ds_desc_counts_wait`, `ds_event_wait_host`, `ds_engram_unpack`,
  `ds_scratch_wait`, `ds_arena_sync`, `ds_slot_table_read`, and `ds_copy_f32` with the device-to-host flag) and fails
  on any call without its site's guard within the 12 lines before it.
- `/metrics` `decode_graph.host_syncs` (by site) and `capture_host_syncs` (must stay 0).

### 6.3 Per-step counters and bucket switches

- `decode_graph.steps` and `last_step` (`graph_replays`, `graph_captures`, `graph_misses` = eager segments of every
  reason, `host_syncs`), measured from one `forward_layers` start to the next (the forward plus its tail and drafter).
- The bucket switches are read per step: `WW_VERIFY_MX_TILES_UPTO` from its runtime cell, and the grouped attention's
  v2/v3 threshold (`WW_FAST_ATTN_V3_MIN_ROWS`, through the host probe `ds4_attn_fast_version_for_rows`). A 13-row step
  no longer pads to a 16-row launch that would run v3. Production calls v2 and v3 bit-identical (profile comment
  r79), so this is a safety margin, not a fix.

### 6.4 Bounded shape cache

At `WW_DECODE_GRAPH_MAX` held graphs a new shape evicts the least recently launched graph (its key returns to warm)
instead of staying eager for the process. `/metrics` `graph_evictions`.

### 6.5 Files

| File | Change |
|---|---|
| `src/decode_graph.rs` | `active_mode`, runtime parse and refusal, `HostSync` guard, `step_boundary` / `observe_flags`, per-step counters, per-step switches, LRU eviction, unit tests |
| `src/runtime_flags.rs` (+ tests) | `WW_DECODE_GRAPH` registered (67 switchable flags), condition refusal, guard lifted for decode graphs |
| `src/batch.rs` | step boundary and the dispatch mode in `forward_layers` |
| `src/residual.rs`, `src/runtime.rs` | HC side stream by dispatch mode; side contexts at boot on graph boots; guards in `to_host_range`, `read_dev`, `ScratchFence::wait`, the arena poison sync |
| `src/moe.rs`, `src/engram.rs` | guards at the route read-back (and its drain), builder counts, lookahead routes, slot-table read, Engram unpack |
| `src/model.rs` | ignored GPU identity test `cuda_e2e_decode_graph_identity` |
| `tools/configuration.toml`, `CONFIGURATION.md` | `WW_DECODE_GRAPH`, `WW_DECODE_GRAPH_MAX` notes |
| `deploy/profiles/tp2-prefill.yml` | `WW_DECODE_GRAPH` pass-through (unset) |
| `tools/test_gpu.sh` | the GPU test command |

`WW_DECODE_GRAPH` was already in `src/env_registry.rs` and in the harness `EXTRA` list (`override.yml`); no new
environment name was added.

## 7. Tests

| Test | Kind | What it proves |
|---|---|---|
| `decode_graph::tests::runtime_mode_is_off_or_the_boot_mode` | CPU | dispatch mode, value parse, refusal |
| `decode_graph::tests::host_syncs_are_refused_inside_a_recording` | CPU | the guard counts everywhere, refuses and counts inside a recording |
| `decode_graph::tests::every_blocking_call_is_behind_its_host_sync_guard` | CPU (source scan) | the inventory: no unguarded blocking call |
| `decode_graph::tests::lru_picks_the_least_recently_launched_graph` | CPU | eviction order |
| `decode_graph::tests::attention_version_threshold_is_a_switch` | CPU | no padding across the v2/v3 threshold |
| `decode_graph::tests::steps_roll_and_flag_changes_invalidate` | CPU | per-step deltas, generation check |
| `runtime_flags::tests::conditions_refuse_unreachable_combinations` (extended) | CPU | only off or the boot mode |
| `runtime_flags::tests::decode_graph_switches_off_and_back_at_runtime` | CPU | cell → dispatch mode, guard lifted |
| `model::tests::cuda_e2e_decode_graph_identity` | GPU, ignored | §8 |

## 8. GPU identity test

`cuda_e2e_decode_graph_identity` (both inference GPUs, the checkpoint, boot environment `WW_DECODE_GRAPH=2` plus the
production decode path): greedy ~2k and ~34k prompts, up to 2,048 tokens, arms runtime `=0` / `=2` / `=2` after a runtime
flag change / `=0` on one model. Each arm must commit the first arm's tokens over ≥ 200 decode steps and leave the same
attention snapshot; graph arms must replay with `capture_host_syncs` and failed recordings at 0; the flag change must
drop the graphs. Command: [`tools/test_gpu.sh`](../../tools/test_gpu.sh), decode-graph section.

## 9. Measured: session Q (2026-12-12)

[Session Q report §3](../../benchmarks/reports/session-q-20261212.md#3-decode-graphs-at-planning-contexts-upper-bound),
image `white-whale:cc596d8`.

- **Identity test (§8):** as written it could not run (the 2,048-token chunk needs `WW_TP2_PREFILL=1`; with only that,
  no segment was captured). Under `production.env` it compared every arm with the first request after `Model::open`,
  which runs cold (no boot warm-up, prompt not restored) and differs by itself (the expert-balance test failed the same
  way). With one discarded eager pass per prompt (`src/model.rs`, session Q) it **passes**: 633 / 668 steps in every arm,
  49,280 / 52,400 replays, no host sync inside a recording, the flag change dropped the graphs.
- **Same-boot bracket** (`production.env` + `WW_DECODE_GRAPH=2`, arms `E C E C`, `E` = runtime 0): every hash equal;
  graphs slower in every phase (C1 404k +1.2 to +1.8 ms, C6 forward +1.6 to +2.7 ms, 25k −2 to −5 %), captures a small
  share of each phase.

| Measure (identical text) | E (eager) | C (graphs) | C − E |
|---|---:|---:|---:|
| `plan1` greedy step ms | 20.0 | 21.55 | **+1.55** |
| Planning T = 1 seed 1000, halves A + B, step ms | 19.97 / 19.93 | 21.46 | **+1.49 / +1.54** |

- Visible costs: bucket padding (padded rows 14.7 % above real), descriptor table uploads every replayed step.
- **Verdict:** kill (> −0.15 ms). The bracket is an upper bound for L2 on production wires (§5), so L2 is not built.
  The `=2` boot's eager arm is itself 17 % below production on `plan1` (153.8 against 185.6 tok/s: no hop fusion, no
  upload stream). Reopen only with a design whose replay is cheaper than the eager launches it replaces (a trace of a
  replayed step first).
