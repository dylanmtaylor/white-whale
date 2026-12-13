<!-- status: promoted
conclusion: Promoted in session U (2026-12-12, section 11, image white-whale:e2b992d from origin/main e2b992d1): WW_PDL=1 in production; planning C1 T = 1 step -0.30 ms, +1.87 / +1.91 % (seed 1000) and +1.83 / +1.87 % (seed 20261210) against the average of the neighbouring controls on identical text, plan1 +1.6 to +2.0 %, C1 404k flat or better, flags-off identity on the image. Merged into main default-off after session T (2026-12-13; WW_PDL unset in production), with review F2 option 2: mix_update triggers right after its wait, its PDL instantiation +355 -> +2 instructions, plain instantiations still 106 / 106 SASS-identical; session U decides promotion with a second seed on that build. Session T (2026-12-12, section 10, image white-whale:pdl-a9ff8c8 from review/pdl-lean-rebased a9ff8c8f): the lean flag-off path costs nothing measurable (L1 within the production range +-0.3 %), identity passes on a pdl-check build, racecheck not completed (memory guard), planning C1 T = 1 seed 1000 -0.356 / -0.201 ms (+2.24 / +1.27 %): the >= +1.5 % gate against both controls fails on the closing side; not merged. Lean build (section 9, feature/pdl-lean, CPU only): every converted kernel is a template on bool Pdl and the launch picks the instantiation (WW_PDL_KERNEL); the 106 plain instantiations of all 26 definitions are SASS byte-identical to main (tools/sass_diff.py; mix_update back to 586 instructions), WW_PDL=check exists only in pdl-check builds; plan step 2 re-runs next. Measured in session R (2026-12-12, section 8, image white-whale:pdl-e89de80): the attribute is honoured on the legacy decode stream, also while a blocking prompt-lane stream is busy (not across a lane kernel enqueued between two decode kernels); WW_PDL=1 is exact (identity test with a discarded first pass, every bracket hash) and saves 0.36-0.51 ms per planning C1 T = 1 step (+2.1 to +3.0 % at both seeds, identical text), greedy guards flat or better (C1 404k -0.4 ms, plan1 +2 %), mixed flat; ~2,485 attributed launches per step. But the build costs ~1.2-1.5 % with the flag off (C1 404k +0.24 ms, plan1 -1.5 % against main), about 10x review M1's estimate: the merge gate (plan step 2) fails. Next: the compile-time check-mode gate (review M1), then step 2 again and an on-vs-main comparison. WW_PDL built (feature/pdl-decode, CPU only, default off, runtime-switchable): 20 kernel families on the decode step's dense, residual/norm, attention entry/tail, hop and MoE-entry chains launch with programmatic stream serialization through one helper; each waits (griddepcontrol.wait) as its first statement, checked statically over the sources; WW_PDL=check is a race amplifier for the identity test; a probe settles whether the legacy decode stream honours the attribute. Modelled -0.24 to -0.47 ms per planning step (replay model, not measured). GPU plan pdl-decode.md.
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

## 8. Measured (session R, 2026-12-12)

Full record: [session R report](../../benchmarks/reports/session-r-20261213.md) (on `main`). Image `white-whale:pdl-e89de80`
built from `review/pdl-decode-rebased` `e89de801` (base `70dfce51`, so without `WW_SPEC_VERIFY_SPLIT`); test fixes on
`review/pdl-decode-probe`.

| Step | Result |
|---|---|
| 0. Probe (four arms; warm-up pass added: lazy module loading serialized the first launch pair) | non-blocking, legacy idle and legacy with a busy blocking stream: honoured (secondary entry ~198 µs before the primary's end, post-wait +0.42 µs); a blocking-stream kernel enqueued between primary and secondary: not honoured (implicit synchronization, by design) |
| 2. Flag off against `white-whale:32cd104` (A/B/A, production settings) | C1 404k +0.24 ms (+1.2 %), C6 forward +0.45 ms (+1.1 %), 25k −1.2 %, `plan1` −1.5 %; control spread 0.07 ms: **fails** (§2.3 estimated 10–30 µs) |
| 1. `cuda_pdl_decode_identity` (discarded first pass added: the cold first request after `Model::open` differed by itself) | **pass**: 408 / 401 steps per arm, tokens and target snapshot equal in Off / On / Check / Off, 998,356 / 981,241 attributed launches in On and Check |
| 1. Racecheck | not run: the recipe's `--kernel-name regex:` is `regex=` in compute-sanitizer 2026.4 and the binary path differs (recipe fixed) |
| 3. Warm bracket `C P1 C P2` | every hash equal; C1 404k −0.41 / −0.57 and −0.37 ms; C6 forward −0.33 / −0.38 and −0.58 ms; 25k +0.2 to +0.9 %; `plan1` +1.8 to +2.4 % |
| 3. Planning C1 T = 1 (identical text per seed) | seed 1000: −0.513 / −0.361 ms per step, +3.01 / +2.12 %; seed 20261210: −0.424 / −0.390 ms, +2.49 / +2.29 % |
| 3. Mixed prefill + decode (one run per arm, separate held boot) | decoders 644 / 652 (C) and 682 / 660 (P) tok/s, cold TTFT 2.26 / 2.03 and 1.97 / 2.21 s (waves 1–2): flat |
| Counters | `pdl_launches_last_step` ~2,485, `pdl_refused` 0; Xid unchanged; no fatal line |

- The lever lands inside the modelled −0.24 to −0.47 ms (measured −0.36 to −0.51 ms at T = 1).
- The flag-off cost (~+0.25 ms per step) eats about half of it if merged as built. Per §2.3 of the review, compile the
  check mode only into test builds (`-DWW_PDL_CHECK`: production waits and triggers become two instructions) and
  re-measure step 2; then compare the gated image with `WW_PDL=1` against `main` directly.

## 9. Lean flag-off path (2026-12-12)

CPU only, branch `feature/pdl-lean`: `review/pdl-decode-probe` `3fb85353` with `origin/main` `75bf8657` merged. It
answers §8's merge-gate failure (review M1).

**What changed**

| Before (§1–§8) | Now |
|---|---|
| One kernel per converted definition. It read the TU's check-mode `__constant__`, maybe triggered early, waited, maybe spun, and triggered at exit, also at `WW_PDL=0` | Two instantiations per definition: a template whose last parameter is `bool Pdl`. `ww_pdl_wait<Pdl>()` / `ww_pdl_trigger<Pdl>()` are empty in the `false` one |
| `ww_launch(kernel, ...)` set the attribute when armed | `ww_launch(WW_PDL_KERNEL(kernel<..., Pdl>), ...)`: armed, it launches `<..., true>` with the attribute (`ww_pdl_select`); otherwise it launches `<..., false>` plainly |
| `WW_PDL=check` in every build | Only with the cargo feature `pdl-check` (build.rs passes `-DWW_PDL_CHECK` to nvcc). Other builds have no constant, no early trigger, no spin and no host sync, and refuse `check` at boot and through `/admin/flags`. `configured()` refuses a boot whose native objects and crate disagree on the feature |
| Lazy loading: the one function was loaded by the plain path at boot | The PDL instantiation is a separate function. Each call site loads it (`cudaFuncGetAttributes`) on a device the first time the site runs there, next to its plain kernel's own first load. After that, one relaxed load per launch. The hop canary also loads the four hop PDL instantiations, so none is loaded first inside an armed step while a poller spins |

**SASS identity** (`python3 tools/sass_diff.py --base origin/main --table`). It compiles the six TUs that include
`pdl.cuh` from `origin/main` `75bf8657` and from this branch with the production nvcc flags, then compares every
function's instructions, encodings and resource usage (`cuobjdump -sass`, `-res-usage`):

- **All 26 converted definitions:** every plain instantiation (106 of 106) is byte-identical to main's kernel,
  registers included.
- **`mix_update`:** 586 instructions, as on main (the review's 952 is gone from the flag-off path).
- **The other 190 functions** of those TUs are identical too.
- **Negative control** (`--base origin/review/pdl-decode-probe`): all 104 instantiations of the old build that have a
  plain counterpart differ (+4 to +366 instructions, median +14, NOPs excluded), and `mix_update` goes from 952 to
  586.

| TU | Kernel | Plain identical | PDL instantiation: extra instructions (NOPs excluded) |
|---|---|---|---|
| attention.cu | `normalize_rows_v2` | 1 / 1 | +2 |
| attention.cu | `qkv_prep` | 1 / 1 | +4 |
| attention.cu | `window_out_rot` | 1 / 1 | +4 |
| dense.cu | `mx_project` | 14 / 14 | +1 to +7 |
| dense.cu | `mx_sum` | 1 / 1 | +4 |
| dense.cu | `prepare` | 1 / 1 | +1 |
| dense.cu | `stable_dot` | 12 / 12 | +1 to +8 |
| dense.cu | `stable_dot(WeightStationary)` | 18 / 18 | +7 to +8 |
| dense_grouped.cu | `mx_project(DenseGrouped)` | 3 / 3 | +3 |
| dense_grouped.cu | `mx_sum(DenseGrouped)` | 1 / 1 | +4 |
| dense_grouped.cu | `stable_dot(WeightStationary, DenseGrouped)` | 18 / 18 | +8 to +10 |
| hop.cu | `hop_interleave_split` | 1 / 1 | +2 |
| hop.cu | `hop_poll_kernel` | 1 / 1 | +2 |
| hop.cu | `hop_push_kernel` | 1 / 1 | +4 |
| hop.cu | `hop_signal_kernel` | 1 / 1 | +2 |
| moe.cu | `build_decode_descriptors` | 1 / 1 | +1 |
| moe.cu | `build_decode_descriptors_fast` | 1 / 1 | +1 |
| moe.cu | `route_topk_kernel(RegisterState)` | 1 / 1 | +1 |
| moe.cu | `route_topk_kernel` | 1 / 1 | +1 |
| residual.cu | `expand_prepare` | 6 / 6 | +2 |
| residual.cu | `expand_prepare_v2` | 6 / 6 | +2 |
| residual.cu | `hc_proj_parts` | 1 / 1 | +4 |
| residual.cu | `hc_proj_sum` | 1 / 1 | +2 |
| residual.cu | `mix_update` | 1 / 1 | +2 (was +355; early trigger, below) |
| residual.cu | `prepare` | 8 / 8 | +2 |
| residual.cu | `prepare_v2` | 4 / 4 | +2 |

- **PDL instantiations:** `ACQBULK` first, `PREEXIT` last, plus scheduling around them. The check-mode code is absent
  (no `c[0x3]` load, no `CS2UR SR_GLOBALTIMERLO` loop).
- **`mix_update`'s PDL instantiation** triggers right after its wait (review pdl-lean F2 option 2, 2026-12-13). With
  the trailing trigger every thread had to reach the end, so nvcc lost the early exit of the threads outside the
  shuffle warp and added `BRA.DIV` + `WARPSYNC.COLLECTIVE` fallbacks per shuffle site (+355). Now +2, like the
  other residual kernels; its plain instantiation is unchanged. Exact: a dependent's `griddepcontrol.wait` waits for
  the whole grid to complete and flush, wherever the trigger sits (check mode triggers every kernel at entry). No
  other PDL instantiation exceeds +10, so none else moved.

**Tests**

| Test | Checks |
|---|---|
| `pdl::tests::pdl_wait_placement_static_check` (adapted) | Every `ww_launch`ed definition is a template ending in `bool Pdl`, begins with `ww_pdl_wait<Pdl>();` and ends (if it triggers) with `ww_pdl_trigger<Pdl>();`, or, if listed in `EARLY_TRIGGER` with a reason (`mix_update`), triggers right after the wait. Every call site passes `WW_PDL_KERNEL(...)` whose kernels and selectors take `Pdl` last. Everywhere else they take `false`, or `true` in a `cudaFuncGetAttributes` preload |
| `pdl_static_check_early_trigger_annotation` (new) | The leading pair passes only for an annotated kernel; an annotated kernel with a trailing trigger, a statement between the pair, two triggers, none, or the trigger before the wait fails |
| `pdl_static_check_rejects_misplaced_waits` | 17 negative cases, among them: not a template, `Pdl` not last, a site without `WW_PDL_KERNEL` or with a fixed instantiation, a plain launch of the PDL instantiation, the old untemplated wait |
| `launch_selects_the_instantiation` (new, no launch) | Plain unless armed, outside a prompt lane and on `ds_stream()`; then the PDL instantiation with the attribute; the two are different functions |
| `check_mode_only_in_pdl_check_builds` (new) | Native and Rust agree on the feature; `check` is refused and code 2 reads as off without it |
| `arming_is_per_thread_and_per_step`, `runtime_flags` PDL test | Check arm only in a `pdl-check` build |
| GPU `cuda_pdl_decode_identity` | Arms 0 / 1 / check / 0 with `tools/test_gpu.sh --pdl-check`; 0 / 1 / 0 without. The racecheck recipe needs `pdl-check` |

**Next:** plan [pdl-decode](../../benchmarks/harness/plans/pdl-decode.md), section "Lean build (session S)": step 2
again (flag off against the production image, ±0.3 %), identity and racecheck on a `pdl-check` build, a short
one-seed bracket, then merge and promote `WW_PDL=1` if it still gains ≥ +1.5 %.

## 10. Measured: lean build (session T, 2026-12-12)

Full record: the session T report, `benchmarks/reports/session-t-20261213.md` on `main`. Image
`white-whale:pdl-a9ff8c8` built from `review/pdl-lean-rebased` `a9ff8c8f` (lean build, `34713c6c` merged, review fix
F1), no `pdl-check`; the identity check arm used a `pdl-check` test build.

| Step | Result |
|---|---|
| CPU tests | 704 + 6 + 14 passed with the production features and with `pdl-check`; Python 343 OK |
| L1, flag off against `34713c6` (A/B/A cold boots, production settings) | B means against the production mean: C1 404k +0.43 %, C6 forward −0.16 %, 25k +0.60 %, `plan1` −0.04 %; all inside the production arms' range ±0.3 % (one C1 sample, 19.59 ms, 0.04 ms above it); every hash equal: **pass** (session R's build: +1.2 to +1.5 %) |
| L2 identity (`--pdl-check`, 0 / 1 / check / 0) | **pass**: 211 / 343 steps per arm, tokens and snapshot equal, launches On = Check (513,660 / 839,310), 0 in Off |
| L2 racecheck (fixed recipe) | started; killed after 20 min of model load when `MemAvailable` fell to 9 GiB (guard 40 GiB): **not completed** |
| L3 greedy (held, `C P1 C PV P2 C`) | `plan1` +1.7 / +1.4 % and +1.6 / +1.5 %; C1 404k −0.08 / −0.32 and −0.14 / −0.27 ms; every hash equal |
| L3 `WW_EXPAND_PREPARE_V2=0` while armed (F1 / F4) | no hang, `hop_fusion_timeouts` 0, hashes equal (slower by the v1 kernels' own cost) |
| L3 planning C1 T = 1, seed 1000 | C 163.83, P 167.51, C 165.41 tok/s on identical text: −0.356 / −0.201 ms per step, **+2.24 / +1.27 %** (+1.76 % against the control mean); `pdl_launches_last_step` 2,477, `pdl_refused` 0 |

- The lean build removes the flag-off cost: the flag-off path is now free, as the SASS identity predicted.
- The armed gain at planning T = 1 is smaller than in session R (−0.36 to −0.51 ms on a base without split
  verification) and lands on the +1.5 % line. **Not merged** (the session's rule: a failed gate leaves `main` and
  production unchanged).
- **Follow-up (2026-12-13): merged into `main` default-off** (plan L4; `WW_PDL` unset in production), with review
  F2 option 2 applied first (`review/pdl-lean-rebased` `a8e0821d`): `mix_update` triggers right after its wait, its
  PDL instantiation +355 → +2 instructions, the plain ones still 106 / 106 SASS-identical (§9).
- Open: session U decides promotion with a second T = 1 seed (20261210) on the `mix_update`-fixed build; a
  reduced-size racecheck.

## 11. Measured: promotion bracket (session U, 2026-12-12)

Full record: [session U report](../../benchmarks/reports/session-u-20261213.md). Image `white-whale:e2b992d` from
origin/main `e2b992d1` (the lean build merged default-off, the `mix_update` early trigger of §9, the harness
restore-always fix). One held boot at production settings (the harness pins `WW_IDLE_OWN_OUTPUT=0`); `P` = `WW_PDL=1`
by runtime flip.

| Check | Result |
|---|---|
| G-0, flag off on the image | prime = `PRIME_REF`, coding prime = `A1_TURN1`, C1 3/3, planning `c72046787758`: pass |
| Harness arms `C P C`: C1 404k step | 19.72 / **19.69** / 20.14 ms |
| Harness arms `C P C`: `plan1` greedy | 187.32 / **190.99** / 187.95 tok/s (+1.96 / +1.62 %), hashes equal |
| Planning C1 T = 1, seed 1000 (C P C P C) | C 164.98 / 165.84 / 166.14, P **168.51 / 169.16** tok/s: **+1.87 / +1.91 %** against the control average, −0.296 / −0.301 ms per step |
| Planning C1 T = 1, seed 20261210 (C P C P C) | C 163.71 / 163.63 / 163.79, P **166.66 / 166.77** tok/s: **+1.83 / +1.87 %**, −0.299 / −0.305 ms per step |
| Texts | identical in every arm of a seed (seed 1000 = session T's four hashes) |
| Launches | 2,452 attributed launches per decode step in P, 0 in C; `pdl_refused` 0 |
| Faults | Xid 519 → 519, no fatal lines |

- The decision rule of this session (≥ +1.5 % against the average of the surrounding controls at both seeds) passes
  with margin; each P arm is also ≥ +1.6 % against each single neighbour. The controls drifted ≤ 0.7 % over the hold
  at seed 1000 and ≤ 0.1 % at seed 20261210.
- Against session T's seed 1000 (+1.76 % against the control mean on the pre-F2 image) the gain is slightly larger,
  consistent with the `mix_update` PDL instantiation losing its +355 instructions.
- **Promoted:** `WW_PDL=1` in `deploy/profiles/tp2-prefill.yml`, `production.env` and the workstation's rotation
  template; production on `white-whale:e2b992d`.
- Open: the stage-2 scope (§6: attention core, expert pass); a reduced-size racecheck (the full-model one does not
  fit beside this host's services).

## 12. Addition: the `WW_DECODE_FUSE` kernels (2026-12-13)

The exact launch-fusion groups ([round-2 note §8](planning-gap-round2-2026-12-13.md#8-built-the-exact-launch-fusion-groups-2026-12-13),
built, not measured) launch their fused kernels through `ww_launch`:

- new overloads of converted kernels (`mx_project`, `mx_sum`, `prepare`, `hop_interleave_split`, `normalize_rows_v2`,
  `route_topk_kernel`, `mix_update`), and one new name, `scatter_peer_spin` (the collect poller folded into the first
  scatter), now in `CONVERTED`;
- a kernel with a hop poller folded in waits like the poller, `ww_pdl_wait<Pdl, false>` (`<Pdl, !Spin>` where the fold
  is a template parameter, a new accepted first statement); every trigger stays the last statement, `mix_update`'s
  overload keeps the early trigger;
- the static check accepts a preload of an overload through `static_cast<...>(`.

## Files

- New: `native/pdl.cuh` (helper, device wait/trigger, check-mode constant), `native/pdl.cu` (arming, counters,
  probe), `src/pdl.rs` (flag, arming guard, `/metrics`), `src/pdl_tests.rs` (static check, plumbing, probe test).
- Changed: the converted kernels and their launch sites (§2), `src/model.rs` (arming in `decode_group`, identity
  test), `src/runtime.rs` (boot validation), `src/runtime_flags.rs` (+ tests), `src/decode_arena_v2.rs`
  (allow-list), `src/api.rs` (`/metrics` `pdl_*`), `src/env_registry.rs`, `tools/configuration.toml` (+
  `CONFIGURATION.md`), `benchmarks/harness/gen_override.py` (+ `override.yml`), `deploy/profiles/tp2-prefill.yml`
  (pass-through), `tools/test_gpu.sh`.
- Lean build (§9): `native/pdl.cuh` / `pdl.cu` (two-instantiation launch, `WW_PDL_CHECK` gate, preload, select test
  hook), the converted kernels and call sites, `Cargo.toml` + `build.rs` (`pdl-check`), `src/pdl.rs` (+ tests),
  `src/runtime_flags.rs` (+ tests), `src/model.rs` (identity arms), `tools/sass_diff.py` (new), `tools/test_gpu.sh`
  (`--pdl-check`), `CONTRIBUTING.md`.