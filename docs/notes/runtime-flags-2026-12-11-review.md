<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/runtime-flags (7539d1e4, on main 5b4c91e0). All 15 new runtime flags are read once per step, prompt chunk, draft call or admission, and the cells change only between engine calls, so a flip cannot straddle a step; the runtime parsers are the boot parsers. Two refusal bugs fixed on feature/runtime-flags-fixes (6dbd479c). (1) An inert boot with WW_PREFIX_SHARE=1 refused every POST. (2) Unset WW_LOOKUP_K could widen past a boot below 32. One harness gap is open: head-parallel arms change values and the prefix snapshots carry them into later arms. CPU tests: 610 + 14 passed, Python 268 OK.
link: runtime-flags-2026-12-11.md
-->
# Review: runtime flags, round 2 (2026-12-11)

Independent review of `origin/feature/runtime-flags` (`7539d1e4`, rebased on main `5b4c91e0`), diffed against
`origin/main`. The note under review: [runtime-flags-2026-12-11.md](runtime-flags-2026-12-11.md).

**Verdict: MERGE-with-fixes.** Merge `feature/runtime-flags-fixes` (`6dbd479c`, two fixes plus tests, based on the
branch). Then add the harness caveat in finding 3 to the README before the first head-parallel warm bracket.

## Findings, by severity

| # | Severity | Where | Finding | Status |
|---|---|---|---|---|
| 1 | Medium | `src/runtime_flags.rs` `condition_refusal`, share check (branch line 511) | A boot whose own `WW_PREFIX_SHARE=1` is inert refuses **every** `POST /admin/flags`. Inert means no active grid, no RAM tier, or a chunk that is not a multiple of 64. `parse` audits the merged view, which carries the boot's `1`. Scenario: a harness boot with `BOOT_ENV="WW_PREFIX_GRID=0"` or `WW_PREFIX_RAM_MIB=0` over `production.env` (which sets `WW_PREFIX_SHARE=1`). The first non-control arm then fails 400 with "WW_PREFIX_SHARE=1 would be inert", whatever flag it sets. | **fixed**: refused only when the value differs from the boot's. A `1` on an inert boot stays inert (`prefix_share::effective_with` returns `None`), which matches the boot. |
| 2 | Low | same function, `WW_LOOKUP_K` check (line 503) | `WW_LOOKUP_K=""` encodes to 32 (`encode`), but the check skips a `None` view. On a lookup boot with `WW_LOOKUP_K=16`, unsetting the flag widens requests to 32 with no refusal, which breaks the "never wider than the boot" rule. No crash: wider lookup verifications run unwarmed. | **fixed**: unset counts as 32. |
| 3 | Medium (harness validity) | audit note §2 `WW_HEAD_PARALLEL_*` row; harness README "Runtime arm vs boot arm" | "Both paths write the same KV layout" is true, but the values differ: the split and gathered paths are not bit-identical (configuration.toml `WW_HEAD_PARALLEL_MIXED` note). A flip therefore (a) changes greedy hashes in phases where prompt chunks run beside decoders (c6, 25k, a mixed-step `plan1`). The arm is then invalidated against the prime, correctly but expectedly. It also (b) leaves prefix snapshots written on the arm's path in the tier, so the controls and arms that follow restore them. A later control can then differ from the prime. This is not an engine defect (production already mixes paths by step), but bracket hashes for these two flags do not mean what they mean for the other flags. | open: document it in the README. Put head-parallel arms last, or compare them by TTFT with the identity gate on solo or no-decode phases only. The note's own GPU check (the needle phase and fresh-prompt TTFT) is the right measurement. |
| 4 | Low | `src/round_trace.rs` / trace naming; `confidence_policy::resolve` | The legacy multi side in the policy **name** comes from the boot `WW_CONFIDENCE_THRESHOLD`, not from its runtime override. With only `_SOLO` set and a threshold override, the `policy=` trace field names the old threshold. This only affects the trace label, which matches the boot behaviour (the note says so). | accepted, documented |
| 5 | Low | `src/prompt_order.rs` `head_parallel_mixed`, `Some(2)` | An explicit `""` override makes every prompt layer re-run `prompt_order::configured()`: environment reads and a parse, 40 per chunk. The cost is in microseconds and only while that override is set. A cached value would be cleaner. | accepted (nit) |
| 6 | Low | note §6 | The GPU list names flips for only 5 of the 15 flags. It gives no explicit flip for `WW_PROMPT_LOOKUP` (0 → 1 on a lookup boot), `WW_C1_OUTPUT_CONSENSUS`, `WW_EXTEND_REPETITION`, `WW_CONFIDENCE_TRACE` (trace lines present and complete for the next session) or `WW_PREFIX_SHARE_WINDOW_MS` / `_MIN_TOKENS`. The generic "for each new flag" procedure covers them. Name them, or state that the trace and window flags need no identity check (they cannot change text). | open |

## 1. Mid-step safety and identity (per flag)

The cells are written only by `Store::service` at the top of the scheduler loop, between engine calls
(`api/scheduler.rs` `flags.service(active != 0 || !waiting.is_empty())`). The table lists every read site of each old
static, found by grep over `src/`:

| Flag | Read site(s) | Read when | Straddle possible? |
|---|---|---|---|
| `WW_CONFIDENCE_POLICY` / `_SOLO` | `policy::configured()`, called from `Gate::configured` (draft.rs `propose_many`) and `trace_name()` (model.rs trace lines) | per draft call. Drafting, verification and trace all run in one `step_batch` call | no. Drafting happens in the same engine call as the verify (`learned_proposals` inside `step_batch`). |
| `WW_CONFIDENCE_TRACE` | `round_trace::enabled()` (per step), `Gate::configured_with` (per draft call) | idle only | no. Idle replays do not decode, and their sessions are discarded after storing. |
| `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` | `Model::finished_tool` only (`idle_tool_limit()`) | per finished turn | no |
| lookup knobs (6) | `prompt_lookup::current` in `start_request`. `self.lookup` (boot) is otherwise read only by the warm-up widths. The other readers of `prior_output` and the consensus fields read the per-request `PromptLookup` config | per admission | no. The request keeps its config, and there is no shared planner state. |
| `WW_HEAD_PARALLEL_PREFILL` / `_MIXED` | attention.rs gate (per prompt layer); `prompt_order::stats` (reports the live value) | per prompt layer inside one engine call | no, but see finding 3 for values. No boot-time sizing depends on either flag: `forward_head_parallel` allocates per call, and `head_parallel_ready` checks staged weights. |
| `WW_PREFIX_SHARE` | `prefix_share::effective` in `start_request` (keys) and `share_pass` (per step) | idle only | no. When off, `share_pass` releases pins (a no-op when none are held). |
| `_WINDOW_MS` / `_MIN_TOKENS` | `share_pass` → `prefix_share::plan` | per step | no. A follower re-evaluated with a new window or floor falls back by the existing path. |

`intern` / `text` (text cells) and the leaked `&'static Configured` per publication are sound. Readers on the
inference thread see either the boot `OnceLock` or the published pointer, and nothing frees either.

## 2. Equivalence with a boot

- Policy: `resolve` is the function the boot `load` now calls. Whitespace-only values are unset on both paths, and
  `valid_side` refuses `/` as `from_env_values` does. The budget-allocator exclusivity is checked against the boot
  environment, and both allocators are boot-only, so the check is complete.
- Lookup: `current` re-runs `knobs` + `assemble`. The tables are built once on a lookup boot. Refusals: on without a
  lookup boot, and wider than the boot's K (finding 2 closed the unset case). The test
  `runtime_lookup_overrides_equal_a_boot_with_the_same_values` compares seven arms, including the flip back.
- Share: `effective_with` re-runs the boot `parse` and is never on where the boot is inert. Stores of a boot that never
  shared are unconditional (`share_pins` is always initialised), so turning sharing on at runtime on a non-inert boot
  needs no extra state.
- Refusal completeness: a `_MIXED` flip during a prompt chunk cannot happen (one chunk = one engine call). A share flip
  while a leader/follower pair exists gets 409, because both sessions are resident. An idle-cap flip during an idle
  replay is allowed by design ("next finished turn"). Concurrent POSTs: every new condition compares a single flag with
  the boot, so the parse-then-adopt window cannot be used to slip past a check.

## 3. Admin surface

No change to `api.rs`. `WW_ADMIN_FLAGS` gating and the 400/409 shapes are unchanged. The new refusals reuse the
"refused, the change would leave an audited path: ..." prefix. The wording is slightly off for the lookup and share
checks, but the shape is the same. `/admin/flags` reports the merged strings. `/metrics` follows the live values:
`prompt_order.head_parallel_mixed` reads the live gate, `prefix_share` appears when the cell is set, and `active` is
updated by `republish`.

## 4. Tests

The tests exercise real behaviour. They set values through the process store (`parse` + `adopt`), observe them through
the real readers (`policy::configured`, `round_trace::enabled`, `head_parallel_*`, `idle_tool_limit_now`), and cover
reset, 400 text and 409. All of them hold the same lock as the existing store tests. Gaps:
- No test drives a `start_request` or `share_pass` (GPU-bound).
- The inert-boot case through the store was missing; it is now covered at `condition_refusal` level on the fixes branch.

GPU items: finding 6.

## 5. Harness

- `plan1`: one planning task (`--tasks PLANNING_IDS[0]`). `app_build` defaults to greedy (temperature 0), and identity
  is checked against `prime-plan1`, which is primed only when `plan1` is in `PHASES`. `STRICT_APP_PHASES` makes a
  `plan1` hash difference invalidate the arm, and `plan1_tok_s` leaves the verdict when that happens. Correct.
- Per-arm phase syntax (`NAME@P1+P2:...`, `C@P1`): parsing, the subset-of-`PHASES` check and the warning when a
  control lacks an arm's phases are correct and tested.
- `flip`: drain → reset → set → verify. It resets twice (once in `flip`, once in `apply_arm`), which is harmless
  (generation +2). GATE arms are refused.
- README "Runtime arm vs boot arm" matches the rule: a slope-only or solo-only arm runs on the shortest fixture
  (`plan1`), and guards the lever cannot touch are skipped. Finding 3 should be added there.

## 6. Docs

- `configuration.toml` runtime notes and validation text match the validators (`digits_upto` ranges, `lookup_k`
  1..=128, `output_lookup`, `share_window` 1..=60000, `share_min_tokens` 1..=524288, idle cap 0..=524288).
- `gen_configuration.py --check` is clean, so CONFIGURATION.md is current.
- CONTRIBUTING.md is accurate.
- `ADDED_AFTER_RENAME` now lists `WW_PREFIX_SHARE` in both the Rust and Python tests.

Boot-only reasons, spot-checked against the source:

| Flag | Confirmed at |
|---|---|
| `WW_PREFIX_GRID` | the namespace is fixed at store open: `src/prefix.rs` `identity: namespace_with(root, prefill_chunk, grid)?`; files are named `g1-` |
| `WW_SPEC_K` | the landing bound `row_bound(max_seqs, multi, solo)` is fixed at boot (`src/hop.rs`) |
| `WW_O_BF16` | a `OnceLock` (`attention.rs` `o_bf16`) sets the element type of buffers that live across launches |
| `WW_PROMPT_ORDER` | `prompt_order::Scheduler::new(order.order)` at `Model::open`, and `WW_PREFIX_PENDING_PIN`'s default derives from it |
| `WW_MOE_STATS` | stored in the MoE config at open (`moe.rs` `metrics: switch("WW_MOE_STATS", false)?`) |

## 7. Build and tests (CPU, this review)

| Branch | `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` | Python `unittest discover -s tests` |
|---|---|---|
| `feature/runtime-flags` | 610 + 14 passed, 0 failed (111 + 1 ignored); 3 warnings, all in files outside the diff | 268 OK (5 skipped) |
| `feature/runtime-flags-fixes` | 610 + 14 passed, 0 failed | (Rust-only change) |
