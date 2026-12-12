<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/decode-graphs-50k (12eeadf6 on c47ad99d), merged with main 0dbca445 as review/decode-graphs-rebased (no conflicts; fixes at 88c0c7f9, c2942065). Graph-off boots (production): no behaviour change found; the padding fix only reaches the graph key (plan_step runs only with an active graph mode), so eager row counts, kernel versions and greedy hashes are unchanged; the only added cost is one relaxed atomic increment plus a thread-local read per blocking call (~55 per step, under 1 us per ~13 ms step), not compiled out. On graph boots: the flag-change drop is the only protection that replaced the old refusal and no flag was found that needs more; every flip (E or C) drops every held graph, so C arms of the planned bracket start by recapturing (plan fixed: captures per phase, one discarded plan1 per flip). The inventory test is a list of 8 native names, not every blocking call; it stopped scanning at the first test module (fixed). Cargo (main merge, 2026-12-11): 683 passed, 0 failed + 6 + 14; Python 330 OK at review, 339 OK (8 skipped) after the merge. No GPU check is needed before merging; step 0 of the plan (cuda_e2e_decode_graph_identity) before the bracket.
link: decode-graph-50k-2026-12-12.md
-->
# Review: decode graphs at planning contexts, measurement kit (2026-12-12)

Independent CPU-only review of `feature/decode-graphs-50k` for whoever merges it or runs the
[decode-graph plan](../../benchmarks/harness/plans/decode-graph-50k.md). Design: [note](decode-graph-50k-2026-12-12.md).

## 1. Verdict and branches

| Item | Value |
|---|---|
| Verdict | **MERGE-with-fixes** (fixes below applied; default off; no speed claim made or needed) |
| Graph-off impact | None found in behaviour; cost one relaxed atomic increment + one thread-local read per blocking call (§2) |
| Reviewed | `12eeadf6` (one commit on `c47ad99d`) |
| `review/decode-graphs-rebased` | merge of `origin/main` `0dbca445` (`b47b9338`, no conflicts; `gen_configuration.py --check` and `gen_notes_index.py --check` clean) + fixes `88c0c7f9` (inventory scan), `c2942065` (plan) |
| `review/decode-graphs` | this note, on top of `review/decode-graphs-rebased` |
| Tests (rebased + fixes) | `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: pending at review; on the main merge (2026-12-11, with expert balance): 683 passed, 0 failed (119 ignored) + 6 + 14, ww-top 21 + 39 + 10; `python3 -m unittest discover -s tests`: 330 OK (5 skipped); `check_links.py`, `check_names.py` OK |
| GPU checks before merge | None (graph-off path unchanged). Before the bracket: plan step 0 (`cuda_e2e_decode_graph_identity`) |

## 2. Does a graph-off boot change? (question 1, 2)

| Path | On a boot without `WW_DECODE_GRAPH` | Where |
|---|---|---|
| Dispatch | `active_mode()` = `dispatch_mode(0, cell)` = 0 for every cell value; `step_boundary` returns on `!enabled()` (one `OnceLock` load) | `src/decode_graph.rs` `dispatch_mode`, `step_boundary`; `src/batch.rs:751-752` |
| HC side contexts | `create_hc_contexts(.., 0, ..)` instead of `mode()`: identical when `mode()` = 0 | `src/runtime.rs` `create_hc_contexts` call |
| Residual dispatch | `active_mode()` instead of `mode()`: both 0 | `src/residual.rs:709` |
| Bucket padding (v2/v3 switch) | `tile_switches()` is only called from `plan_step`, which runs only when `graph_mode != 0`; eager launches pick the attention version from the real row count (`fast_version_for(total)`, `native/attention.cu:1034,1042`). Eager padding, kernel choice and greedy hashes (`2bb91304ddcd` with turn steps pinned, `A1_TURN1`, r82 digests) cannot move | `src/decode_graph.rs` `plan_step`, `tile_switches` |
| `/admin/flags` | `WW_DECODE_GRAPH` is registered (67 flags): `0` / `""` accepted (a no-op that bumps the generation like any change), `1` / `2` refused (`needs a boot with ...`). `graph_guard` was `None` on these boots before and after | `src/runtime_flags.rs` `condition_refusal`, `FLAGS` |
| `/metrics` | `decode_graph` block still omitted (`stats()` is `None` unless enabled), so the new counters are never shown | `src/decode_graph.rs` `stats` |
| Host-sync guard | Counts unconditionally: `HOST_SYNCS[site].fetch_add(1, Relaxed)` + `CAPTURING` thread-local read + a predictable branch; the refusal arm needs `CAPTURING`, which only a decode-graph recording sets, so it is unreachable without one | `host_sync`, `note_host_sync` |
| Profile | `WW_DECODE_GRAPH:` bare pass-through in `deploy/profiles/tp2-prefill.yml` (like 14 others): only an exported shell value reaches the container; the workstation's production template does not set it | `deploy/profiles/tp2-prefill.yml` |

**Cost of the guard.** Not compiled out; runtime-cheap. Per greedy step ~55 calls (40 route read-backs + 3 drafter,
2 Engram, ~6–8 device reads; note §1), each a relaxed `lock xadd` on a static (~5–10 ns uncontended) plus a TLS load:
< 1 µs per ~13 ms step at ~50k (< 0.01 %), far inside the ±8 % noise band. The route read-back guard sits before
`ds_moe_router_wait` (`src/moe.rs:1493`); at ~50k the host is on the critical path, so its ~10 ns per layer is real
but ≤ 0.4 µs per step. No new branch on the read-back beyond the guard's `?`. The counters are invisible on graph-off
boots; gating them on `enabled()` would make that path cost-free but was not worth a change.

## 3. Findings, ranked

| # | Sev. | Finding | Where | Status |
|---|---|---|---|---|
| M1 | Medium (measurement) | Every runtime flip drops every held graph, including the flip to `E` and the flip back to `C`, so each `C` arm starts with no graphs and its first steps per row bucket warm up and record (capture + instantiate, unmeasured) inside the measured phases. With one prime per boot (`warm_bracket.sh`) this biases the bracket against graphs, worst in the first phase of each `C` arm and in the 404k C1 guard (small buckets the C6 phase did not see) | `observe_flags`, plan step 1 | **plan fixed** (`c2942065`): record captures per phase, read step ms only where captures are a small share, one discarded `plan1` after each flip to `C` |
| M2 | Medium (claim) | The inventory is a list of 8 Rust-visible natives, not "every blocking call". Not covered: natives that synchronize internally (`ds_dg_destroy`'s `cudaStreamSynchronize`, used by eviction, `Stale` and the flag drop; `ds4_attn_read` snapshot reads; `ds4_store_wait`; `cudaStreamSynchronize` in `src/moe/tp2.rs:229` preload; `cudaMemGetInfo`, note H12), and `ds_copy_f32` calls whose `to_host` argument is not the literal `1`. None is inside a recording today, and strict capture would fail such a recording (`capture_failed`), so this is precision of the claim, not a hole | `every_blocking_call_is_behind_its_host_sync_guard`; note §6.2 | open (wording) |
| M3 | Medium (test) | The scan stopped at each file's first test module, so production code after it was never checked (`attention.rs`, `attention_index_batch.rs`, `moe.rs`, `chat.rs`: ~770 lines; no listed call there today) | same test | **fixed** (`88c0c7f9`): only `#[cfg(test)]` / `*tests*` top-level modules are skipped; same 11 sites; new test `test_module_lines_resume_after_a_test_module` |
| L1 | Low (false positives) | The scan can fail a future build without a real defect: guard more than 12 lines before the call; a code line with a trailing `// ds_scratch_wait(` comment or a string mentioning a listed name; a `ds_copy_f32` call spread over > 10 lines (`expect("unclosed ds_copy_f32 call")` panics). Each fails with the file:line in the message | same test | open (acceptable) |
| L2 | Low | LRU thrash: when one step needs more keys than `WW_DECODE_GRAPH_MAX`, every over-limit sighting evicts and records (and `ds_dg_destroy` syncs the device mid-step) where it used to run eagerly. Unreachable with the default 2048 (a step uses ~80–160 keys: 40 layers × head/tail × owner device); only a small `MAX` triggers it | `cached` (`Action::Limit` → `evict_lru`) | open (document) |
| L3 | Low | The bound is a graph count, not bytes: F9's 0.20–0.27 GiB for 1,360 graphs (arena included) is ~0.2 MiB per graph (the note's §3.3 rounds it to ~0.3), so
2048 graphs ≈ 0.4 GiB per device (estimate); G4 compares `C` with `E` on the same boot only, so the `=2` boot's extra memory against production (arena 20 MiB, HC side contexts now created on graph boots, held graphs) is not gated | plan G4 | open (add the step 2 floor to G4) |
| L4 | Low | `last_step` is the previous `forward_layers` call, prompt chunks included (`WW_HEAD_PARALLEL_MIXED`); a read after an arm shows one forward, not an average. Use differences of the totals per phase | `step_boundary`, `roll_step` | open (document) |
| L5 | Info | Tree speculation stays keyed by the boot mode (`!decode_graph::enabled()`, `src/attention.rs:2901`): on a `=2` boot at runtime `0`, `WW_TREE_LOWCONF` stays inert. Not in production, so the `E` arm is unaffected today | `tree_decode_eligible` | none |

## 4. Flag changes on a graph boot (question 3)

Before: `graph_guard` refused every `/admin/flags` change on a graph boot. Now the guard for decode graphs is gone and
three mechanisms remain. No runtime flag was found whose change needs more.

| Class | Flags | Protection now |
|---|---|---|
| Buffer sizes, arena, graph geometry | `WW_SPEC_K`, `WW_SPEC_K_SOLO`, `WW_DECODE_ARENA*`, `WW_DECODE_GRAPH_BUCKETS`, `WW_DECODE_GRAPH_MAX`, `WW_HOP_FUSION*`, `WW_UPLOAD_STREAM`, `WW_HC_SIDE_STREAM`, `WW_MAX_SEQS`, `WW_DRAFTER` | Boot-only (not in `FLAGS`; `BOOT_ONLY` test list) |
| Row count per step | `WW_PROMPT_LOOKUP`, `WW_LOOKUP_K`, `WW_ADAPTIVE_LOOKUP`, confidence and tree knobs | Rows pick the bucket key per step; over 36 rows → `rows_over_max` (eager); existing `condition_refusal` rules still apply |
| Row-count kernel switches | `WW_VERIFY_MX_TILES_UPTO`, `WW_FAST_ATTN_V3_MIN_ROWS` (+ `_V2`/`_V3`) | Read per step by `tile_switches()` (new) |
| Kernel variants, fusions | `WW_FAST_ATTN_*`, `WW_QKV_PREP_FUSE`, `WW_DENSE_GROUPED`, `WW_EXPAND_PREPARE_V2`, `WW_STABLE_DOT_WS*`, index flags, ... | Generation bump → next `forward_layers` drops every graph and every per-key verdict (`observe_flags` → `invalidate`) |
| Session-state flags | `idle_only: true` entries | Unchanged: adopted only with no resident sessions |

- Changes are adopted only between engine calls (`flags.service` in `src/api/scheduler.rs:664`), and the drop runs at
  the start of the next `forward_layers` before `plan_step`, so no step mixes old graphs with new flags.
- Residual gap: a runtime flag that makes a captured segment do a host sync or an allocation now fails that recording
  (guard, `capture_host_syncs`, or strict capture, `capture_failed`) and the segment runs eagerly. Safe, and gate G5
  reads it; before, such a flip was refused up front.

## 5. Runtime `WW_DECODE_GRAPH` and the LRU cache (questions 4, 5)

- **Resident sessions across a flip:** safe. No graph state crosses a step: `h` / `mix` are adopted into the arena per
  step, the FFN entry is taken per layer, and the `=2` step state is only read by `decode_graph::layer`, which runs only
  when this step planned a bucket. A flip is a flag change, so it is adopted between engine calls.
- **Memory after a flip to 0:** freed at the next step (the flip bumps the generation; `invalidate` → `release`
  destroys every executable graph). The arena (20 MiB per device) stays: boot layout.
- **Key:** `(device, layer, bucket, verification, Kind)` with `Kind` = `Ffn` (`=1`), `Head`, `Tail { cols }`.
- **Eviction while a replay is queued:** `ds_dg_destroy` synchronizes the victim device's legacy stream before
  `cudaGraphExecDestroy`; multi-device replays are launched into the owner's legacy stream and their peer nodes finish
  before its last node there, so the destroy cannot race a queued replay. The current key is removed from the map
  before `evict_lru`, so it never evicts itself. Cost: one device sync per eviction, mid-step (not in `host_syncs`;
  counted by `graph_evictions`).
- **Default and bound:** `WW_DECODE_GRAPH_MAX` 2048 (boot-only); `0` keeps every key eager (nothing to evict).

## 6. Design note spot checks (question 6)

| Claim | Check | Result |
|---|---|---|
| Hop pollers take the sequence number as a kernel argument (§3.2) | `native/hop.cu` `ds_hop_wait`: `want = g->pending[c][kind]` passed to `hop_poll_kernel<<<..>>>(flag, want, ..)`; producers pass `seq = g->seq[c][kind] + 1` to `hop_push_kernel` / `hop_signal_kernel` | Confirmed: a replay would wait for the captured value |
| Drafter: 3 route read-backs per step (§0, §1 H1) | `src/draft.rs` `forward_logits`: `for stage in 0..3` → `moe::draft_forward` → `forward::<DRAFT_EXPERTS, DRAFT_TOP_K>` → `RouterRead::scores` | Confirmed (one per MTP stage per drafter forward) |
| Device-side expert decision "+2.0 ms" (§2 H1) | [C1 launch removal](c1-launch-removal-2026-12-08.md) l. 302: "F2b measured that path at +2.03 ms per C1 step" | Confirmed; a 404k C1 measurement, labelled as such in §2 |
| Kill rule testable; bracket as upper bound | Note §5.2 and the plan's last paragraph state that the `=2` boot's eager arm has no hop fusion / upload stream, so the bracket is an upper bound for L2 on production wires | Stated. The kill side (> −0.15 ms) is valid on an upper bound; the go side also needs the PDL-era replay, as written |

## 7. Documentation (question 7)

- `tools/configuration.toml` / `CONFIGURATION.md`: `WW_DECODE_GRAPH` and `WW_DECODE_GRAPH_MAX` entries describe the kit
  (runtime values, drop on change, `/metrics` fields, eviction) with no speed claim; regenerated output is current.
- Plan gates: identity (G1: `plan1` against the prime, r82 digests, `2bb91304ddcd` with the harness pins), planning
  T = 1 at both seed bases, memory (G4, see L3), mixed prefill + decode guard, graph health (G5), faults (G6). Step 2
  (production control) keeps the `E` arm honest.
- Ledger: one open-item line with the note, plan and branch; the planning-gap round's row 7 now points at the kit.
- Notes index regenerated with this note.
