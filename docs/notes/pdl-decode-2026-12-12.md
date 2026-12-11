<!-- status: open
conclusion: WW_PDL built (feature/pdl-decode, CPU only, default off, runtime-switchable): 20 kernel families on the decode step's dense, residual/norm, attention entry/tail, hop and MoE-entry chains launch with programmatic stream serialization through one helper; each waits (griddepcontrol.wait) as its first statement, checked statically over the sources; WW_PDL=check is a race amplifier for the identity test; a probe settles whether the legacy decode stream honours the attribute. Modelled -0.24 to -0.47 ms per planning step (replay model, not measured). GPU plan pdl-decode.md.
link: ../../benchmarks/harness/plans/pdl-decode.md
-->
# Programmatic dependent launch on the decode chains (2026-12-12)

Design and implementation record of `WW_PDL`, the launch-side lever of the planning-decode gap. For whoever runs the
[GPU plan](../../benchmarks/harness/plans/pdl-decode.md) or extends the converted set.

CPU-only: no GPU, no container. Branch `feature/pdl-decode` from `main` `0dbca445`.

**Inputs**

- [Planning-gap ledger](planning-gap-ledger-2026-12-12.md) §3.3–3.4: the ~50k solo step is host- and launch-bound;
  replay model `P` (PDL) −0.58 / −0.30 ms everywhere, −0.47 / −0.24 on the dense + hop + MoE chains (ideal / half).
- [C1 launch removal](c1-launch-removal-2026-12-08.md) §1.4 (the on-path kernel pairs), §2c (the PDL design) and its
  review checklist.
- The decode-graph design on `feature/decode-graphs-50k` (§4 there: PDL reaches where graphs cannot; the two stack).

## 0. Answer first

- **Built:** `WW_PDL=0|1|check` (default off, runtime-switchable, read once per decode step). 20 kernel families (26
  `__global__` definitions) are launched through one helper, `ww_launch` ([`native/pdl.cuh`](../../native/pdl.cuh)),
  which sets `cudaLaunchAttributeProgrammaticStreamSerialization` while the inference thread is armed.
- **Exact by construction:** every converted kernel calls `ww_pdl_wait()` (`griddepcontrol.wait`) as the first
  statement of its body, before any global read or write and before any early return. Same kernels, same arithmetic,
  same order. Without the attribute the wait returns at once, so one binary serves both arms.
- **Checked statically:** a CPU test parses every `.cu` / `.cuh` file, finds every `ww_launch` site and its kernels,
  and fails unless every definition of those kernels begins with the wait (§5.1).
- **Modelled:** −0.24 to −0.47 ms per planning step (the replay model's dense + hop + MoE subset, half to ideal);
  up to −0.30 to −0.58 if the residual and attention kernels converted here are priced like the model's "everywhere".
  Not measured.
- **Open question first:** whether the driver honours the attribute on the legacy NULL stream the engine decodes on.
  The plan's step 0 (`cuda_pdl_probe`, 5 min) decides it; if not honoured, the flag is inert in production (§7).

## 1. Mechanism

| Piece | What |
|---|---|
| Launch | `ww_launch(kernel, grid, block, smem, stream, args...)`: `cudaLaunchKernelEx` with the attribute when armed, else `kernel<<<grid, block, smem, stream>>>(args...)` |
| Armed | thread-local mode set by `ds_pdl_arm` at the start of `Model::decode_group`'s target forward, cleared after it (`pdl::arm()` guard); only on `stream == ds_stream()` and outside a prompt lane |
| Consumer side | `ww_pdl_wait()` first: waits until every prerequisite grid has completed and its memory is visible |
| Producer side | `ww_pdl_trigger()` (`griddepcontrol.launch_dependents`) as the last statement, after the kernel's last global write; it only lets the successor be scheduled |
| Refused launch | a launch the driver rejects with the attribute is counted (`pdl_refused`) and re-issued plainly |

- **Transitive safety:** a converted kernel completes only after its own wait returned, so a chain of PDL launches
  completes in stream order. A kernel launched with the attribute but without the wait could complete before its
  predecessor; hence the rule that the attribute is only set through `ww_launch`, and only on kernels whose every
  definition begins with the wait.
- **What stays a full dependency:** event waits, copies, memsets, the legacy stream's implicit synchronization with
  blocking streams, and launches on any other stream. The attribute relaxes only a same-stream kernel → kernel edge.
- **Triggers:** placed after the last write only (no early trigger in production), so a successor's CTAs are never
  resident while the producer still has CTAs to schedule. Kernels without a trigger trigger implicitly at exit.

## 2. Converted chains and wait placement

The wait is the first statement of every kernel below; the column says which upstream data it guards.

| Chain (C1 note pair) | Kernel | File | First upstream access after the wait | Trigger |
|---|---|---|---|---|
| Dense: `prepare → mx_project → mx_sum` | `prepare` | `native/dense.cu` | `x` (the layer activation) | after the store |
| | `mx_project` (plain, fused, grouped) | `native/mxfp8.cuh`, `native/dense_grouped.cu` | BF16 input, partials, fused counters | after the tile body |
| | `mx_sum` (plain, grouped) | `native/mxfp8.cuh`, `native/dense_grouped.cu` | split partials | after the store |
| Router / HC / compressor dots: `expand_prepare_v2 → stable_dot` | `stable_dot` (plain, fused, weight-stationary, grouped) | `native/mxfp8.cuh`, `native/dense_grouped.cu` | `x`, partials, counters (weights too: prefetch before the wait is stage 4, §6) | at the end |
| Residual: `hop_interleave_split → expand_prepare_v2`, `mx_sum → mix_update` | `expand_prepare`, `expand_prepare_v2` | `native/residual.cu` | branch output `x`, streams `h` | after the stores |
| | `prepare`, `prepare_v2` (branch prepare, final norm) | `native/residual.cu` | `h`, `mix`, projection | after the stores |
| | `mix_update` | `native/residual.cu` | HC projection, `h_inv` | after the update |
| | `hc_proj_parts`, `hc_proj_sum` (BF16 HC projection, HC side stream) | `native/residual.cu` | streams `h` / split parts | after the stores |
| Attention entry: `mx_sum → qkv_prep` | `normalize_rows_v2` (q norm) | `native/attention.cu` | `x` (q projection) | after the stores |
| | `qkv_prep` | `native/attention.cu` | `q`, `kv` | after the window store (head blocks exit earlier) |
| Attention tail | `window_out_rot` | `native/attention.cu` | attention output `o`, window rows | after the rotation |
| Hop wires: `mx_sum → hop_poll → hop_interleave_split`, `hop_push → prepare` | `hop_push_kernel` (legacy-stream pushes only) | `native/hop.cu` | the pushed sources | after the publish |
| | `hop_signal_kernel` | `native/hop.cu` | (the producer's landing stores must be visible before the release) | after the release |
| | `hop_poll_kernel` | `native/hop.cu` | wait first, then spin on the peer flag | after the status writes |
| | `hop_interleave_split` | `native/hop.cu` | home half and landed peer half | after the stores |
| MoE entry: router → descriptors | `route_topk_kernel` (both overloads) | `native/moe.cu` | router logits | none |
| | `build_decode_descriptors`, `_fast` | `native/moe.cu` | packed routes, slot table | none |

- **Pollers wait first, then spin, and never trigger early** (`ww_pdl_wait<false>()`): a poller waits for the other
  device, whose producer can need an SM of this device (the hop side-stream push); successors made resident before
  the poll is satisfied could hold those SMs. Pollers trigger after their spin, so their successors are scheduled only
  once the flag was seen.
- **Spinning before the wait** (so the flag latency overlaps the predecessor's tail) is
  a possible refinement; it needs the argument that no same-stream predecessor writes the flag, and is left out.
- **The hop signal** relies on `griddepcontrol.wait` making the producer's landing stores (P2P stores into the peer's
  landing) visible to it before its `__threadfence_system()` and release; that is the same guarantee the kernel
  boundary gave before. The identity test's check arm exercises it.
- **Launch sites converted:** every decode-path launch of these kernels in `ds_project`, `ds_project_grouped`, the
  residual entries (`ds_hc_*`, including the BF16 `_b` variants and the final norms), `ds4_attn_normalize_to_v2`,
  `ds4_attn_qkv_prep`, `ds4_attn_window_out_rot`, `ds_hop_push` / `_signal` / `_wait` / `_interleave_split`,
  `ds_moe_route_topk_to` and `ds_moe_build_decode`. Prompt-only launches of the same kernels stay `<<<>>>` (and are
  never armed anyway).

## 3. Modelled saving per chain

Replay model ([planning-gap ledger §3.4](planning-gap-ledger-2026-12-12.md#34-what-host-and-launch-removal-is-worth-replay-model-untraced),
[C1 note §1.7](c1-launch-removal-2026-12-08.md#17-host-time-model-what-launch-removal-can-buy-cpu-gono-go)): PDL priced
as the removal of the same-stream end → start gap (0.3 µs → 0 ideal, → 0.15 µs half). Untraced-calibrated, ms per
step:

| Scope | ~50k planning (N2, 3 rows) | 404k C1 (r77) | Converted here |
|---|---:|---:|---|
| Dense family | −0.32 (ideal) | −0.31 / −0.16 | yes |
| Dense + hop + MoE chains | −0.47 / −0.24 | −0.52 / −0.26 | yes (MoE: the entry chain, not the expert pass) |
| Everywhere | −0.58 / −0.30 | −0.63 / −0.32 | residual, norms, attention entry/tail added; attention core, expert pass, tail and drafter not |

- **Expected range: −0.24 to −0.47 ms per planning step**, the dense + hop + MoE row. The residual and attention
  kernels converted here sit in the model's "everywhere" row, so the ideal ceiling of this set is between −0.47 and
  −0.58.
- **What the model does not price:** drain/fill overlap beyond the measured gap (could add), CTA residency of early
  successors (could cost), and the legacy-stream question (could make all of it zero).
- **Per-step launches:** not estimated here; `/metrics` `pdl_launches_last_step` reports the count of the last armed
  step.

## 4. Interactions

| Feature | Interaction | Handling |
|---|---|---|
| Decode graphs (`WW_DECODE_GRAPH` 1/2), MoE graphs (`WW_MOE_CUDA_GRAPH=1`) | Stream capture would record the attribute as programmatic graph edges (CUDA 12.3+); no test covers that, and a graph boot refuses every `/admin/flags` change | **Refused:** boot error in `pdl::configured`, and `condition_refusal` for a runtime view with `WW_DECODE_GRAPH` on (future-proofs the runtime-switchable graph flag on `feature/decode-graphs-50k`) |
| Decode arena v2 | Same streams, same completion order; every slice is read and written in the same order | Allow-list entry `WW_PDL` (`0`, `1`, `check` audited) |
| Hop fusion (`staging,tp,collect`, flag mode) | Pushes on the hop side stream are not armed (another stream); legacy-stream pushes, signals, pollers and interleaves are | Waits as in §2; no refusal |
| HC side stream | `ds_hc_side_begin` redirects `ds_stream()` to the side stream, so `hc_proj_*` and `mix_update` are armed there; the join back is an event (full) | No refusal |
| Upload stream, early staging, fetch split | Copies and event joins stay full dependencies | No refusal |
| Prompt chunks, prompt lanes, drafter, sampling tail | Issued outside the armed window (or in a lane) | Plain launches |
| Runtime flags | `WW_PDL` is read once per decode step (`pdl::arm`); cells change only between steps | Registered dispatch-only, not idle-only |

## 5. Tests and debug mode

### 5.1 CPU

| Test | What |
|---|---|
| `pdl::tests::pdl_wait_placement_static_check` | Every kernel named by a `ww_launch` site (selectors such as `expand_prepare_kernel` mapped) has `ww_pdl_wait();` as the first statement of every definition; a trigger is only ever the last statement; no file but `native/pdl.cuh` / `pdl.cu` sets the attribute or uses `griddepcontrol`; the launched set equals the inventory of §2 |
| `pdl::tests::pdl_static_check_rejects_misplaced_waits` | The checker catches a read before the wait, a missing wait, an early return before the wait, a trigger before a write, a raw attribute, an unknown launch expression and a second definition without the wait |
| `pdl::tests::parse_is_strict_…`, `graph_boots_refuse_pdl`, `arming_is_per_thread_and_per_step` | Parse and encoding, the graph refusals, the native arming plumbing (per thread, reset per step) |
| `runtime_flags::tests::pdl_switches_at_runtime_and_is_read_per_step` | Runtime value = boot parse, invalid values refused with the store's 400 text, reset to boot, the graph condition |
| `decode_arena_v2` allow-list test | `WW_PDL` audited values |

### 5.2 `WW_PDL=check`: the race amplifier

A device-side assert cannot see whether a consumer read upstream data before its wait: the hardware wait is correct
by definition, and the failure mode is a read placed before it. So the check mode makes such a read fail visibly:

- every converted kernel of a translation unit reads that TU's `__constant__` delay (synced per device by `ww_launch`);
- when non-zero (2 µs), the kernel triggers its dependents **at entry** (pollers excepted, §2), so they are scheduled
  as early as the hardware allows, and spins 2 µs **after** its own wait, before its body;
- every producer's writes therefore land late while its consumers are already resident. A consumer that read
  upstream data before its wait would read stale values and the identity test would see different tokens.

The default-path cost, even at `WW_PDL=0` (plan step 2 measures it):

- device: one `__constant__` load and a no-op wait at entry, one `launch_dependents` at exit, in every converted kernel;
- host: per `ww_launch`, two relaxed atomic loads (the check-mode sync's fast exit) and one thread-local load (armed?),
  then the same `<<<>>>` launch as before.

### 5.3 GPU (ignored; commands in `tools/test_gpu.sh`, PDL section)

| Test | Gate |
|---|---|
| `cuda_pdl_probe` | Honoured on a non-blocking stream (asserted); legacy stream printed |
| `cuda_pdl_decode_identity` | ~2k and ~34k prompts, arms `0` / `1` / `check` / `0`, ≥ 200 decode steps each: tokens and target attention snapshot equal; PDL launches > 0 exactly in the PDL arms |
| racecheck recipe (`WW_TEST_PDL_RACECHECK=1`) | 0 shared-memory hazards in a few check-mode steps; racecheck does not see inter-grid global-memory races (the check arm does) |

## 6. Left out, and why

| Item | Why not now | Reopen |
|---|---|---|
| Expert pass job kernels (`rotate_input`, `project*`, `prepare_down`, `rotate_output`, scatter, finish; 13 launches per layer) | GPU-bound phase (host ÷ GPU 0.13 at C1); the model's MoE share is the entry chain; fused epilogues and fetch-split side streams need their own audit | Stage 2 if the bracket passes |
| Attention core (`fast_keys/qk/pv` v2/v3, indexer score/select, compressor) | Many template families and side paths (CP index, batched select); "everywhere" adds only −0.11 ms ideal over the converted set | Stage 2 |
| Drafter and sampling tail | Drafter host/launch worth −0.015 ms (C1 note §1.6); tail is GPU-bound | No |
| Weight prefetch before the wait (`stable_dot` WS, `mx_project`) | Needs a "weights only" proof per kernel | C1 note stage 4 |
| Pollers spinning before the wait | Needs the flag-writer argument per channel | With stage 2 |
| TP2 `parallel_dense` wires, Engram unpack, prompt paths | Not on the production decode path, or not kernel → kernel | No |

## 7. The legacy-stream question

- Production decodes on the legacy default stream (`ds_stream()` returns 0). Whether
  `cudaLaunchAttributeProgrammaticStreamSerialization` is honoured there is not documented; the C1 note made it the
  first GPU probe.
- **If honoured:** the plan proceeds as written.
- **If not:** `WW_PDL=1` changes nothing in production except the HC side stream's three kernels (a created stream).
  The fallback is a per-thread or created decode stream, which changes the legacy stream's implicit synchronization
  with every blocking stream and needs its own audit (C1 note stage 1a: +3 days).
- A launch the driver refuses (an error, not silent ignoring) is re-issued plainly and counted in `pdl_refused`.

## Files

- New: `native/pdl.cuh` (helper, device wait/trigger, check-mode constant), `native/pdl.cu` (arming, counters,
  probe), `src/pdl.rs` (flag, arming guard, `/metrics`), `src/pdl_tests.rs` (static check, plumbing, probe test).
- Changed: the converted kernels and their launch sites (§2), `src/model.rs` (arming in `decode_group`, identity
  test), `src/runtime.rs` (boot validation), `src/runtime_flags.rs` (+ tests), `src/decode_arena_v2.rs`
  (allow-list), `src/api.rs` (`/metrics` `pdl_*`), `src/env_registry.rs`, `tools/configuration.toml` (+
  `CONFIGURATION.md`), `benchmarks/harness/gen_override.py` (+ `override.yml`), `deploy/profiles/tp2-prefill.yml`
  (pass-through), `tools/test_gpu.sh`.
