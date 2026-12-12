<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/own-output-r4 (fb289c9b on f1568577), merged with main cc596d86 as review/own-output-r4-rebased (merge 86f6f0df, CONFIGURATION.md regenerated; fix 0c0dac9c). Flag off: the prompt-proof scan never runs (queue_own_replay returns before record_prediction). The rule reads control-token ids only (message text is encoded with the plain tokenizer), so quoted text cannot match, and a false positive cannot cause a wrong restore. Main finding (F1, fix before promotion): the "one wasted replay per conversation" bound holds only for clients whose re-sends link to the conversation. A client that re-sends reasoning but changes anything before the previous prompt's end opens a new, unknown conversation on every request, so the hint credits every request: one wasted replay each, long steps when alone, and dead snapshots in the watermark budget. Proposed fix: at most one unresolved hinted conversation at a time. Keep the long-step exception for hinted conversations once F1 is fixed. Python fix pushed: matched_compare's gate now includes the plan's 0.30 s user-median floor. No Rust change, nothing compiled. Python 343 OK (5 skipped). First GPU check: E boot, ud1 and udx1, /metrics prompt_proofs (2 and 0), replays_capped 0, the turn-0 replay line.
link: turn-ttft-floor-and-own-output-2026-12-11.md
-->
# Review: own-output reuse round 4 (prompt proof, `MAX_ROWS` 24,576, planning-tools), 2026-12-12

An independent CPU-only review of `feature/own-output-r4`. It is for whoever runs the round 4 GPU bracket or merges the branch.

- Design: [note §12](turn-ttft-floor-and-own-output-2026-12-11.md#12-round-4-built-branch-featureown-output-r4-2026-12-11-cpu-only).
- Plan: [turn-ttft-round2 §7](../../benchmarks/harness/plans/turn-ttft-round2.md#7-round-4-separate-session-after-its-build).
- Previous review: [round 3](own-output-r3-2026-12-12-review.md).

## 1. Verdict and branches

**MERGE-with-fixes.**
- F1 is a design gap in the prompt proof's bound. It does not affect any plan §7 fixture client, because they all link. Fix it before promotion, not before the GPU bracket.
- Nothing in the flag-off path changes.

| Branch | Commit | Content |
|---|---|---|
| `feature/own-output-r4` | `fb289c9b` | reviewed (base `f1568577`) |
| `review/own-output-r4-rebased` | merge `86f6f0df` | `origin/main` `cc596d86` merged. Conflict only in the generated `CONFIGURATION.md` (read-site lines): regenerated with `tools/gen_configuration.py`; `gen_notes_index.py --check` clean |
| | `0c0dac9c` | F4 (Python, tested) |
| `review/own-output-r4` | this note | on top of the rebased branch |

No Rust code was changed and nothing was compiled: GPU session Q was running, so no cargo build was allowed. The Rust counts (671 + 6 + 14) are the implementer's. Python on the rebased branch: 343 tests OK, 5 skipped. After the merge into main with `/metrics` v3 and the ww-top wiring (2026-12-12, CPU only): `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` 691 + 6 + 14 passed, 0 failed; `cargo test -p ww-top --release` 80 passed; Python 343 tests OK, 8 skipped; `tools/test_all.sh --quick` all steps passed.

## 2. Findings, ranked

| # | Sev | Where | Finding |
|---|---|---|---|
| F1 | **Medium-High** (fix before promotion) | `src/own_output.rs` `Conversations::finish` (~l.805-830), `admit` (~l.759) | The bound "at most one wasted replay per conversation" assumes the next request **links** to the conversation, i.e. it contains the anchor key: the chain key of everything up to the previous prompt's last block. It fails for a client that re-sends reasoning but changes anything **before** that point, for example: older tool results cleared or pruned (opencode prune, context editing), a moving system or reminder block, or reasoning stripped from earlier user turns while the last tool turn keeps its own. For such a client, `admit` returns `Check::default()` (id `None`), so every finish creates a **new** `Unknown` conversation, `hint()` runs again and returns true, and **every request** gets a replay that cannot be used. Consequences: (a) when alone, a long cold step (≤ ~1.24 s at 12,288 rows) that its own next request waits behind; (b) the replay's full snapshots count against the watermark until the RAM tier evicts them, because the conversation is never admitted again (`OwnBudget::prune` only drops evicted keys), which can skip other conversations' legitimate replays (`skipped_by_reason.watermark`). Before round 4, with `FIRST=0`, such a client never replayed (`unproven`). |
| F2 | Low | plan §7, step 2 | The `planning-tools` steps run with the default 40k frozen history (`turn_ttft.sh`: `HISTORY` defaults to 40000). So turn 0 is credited by the prompt proof **and** by the tool round trip, and the step does not isolate the mechanism that a fresh real session uses (§4). |
| F3 | Low | plan §7, mixed gate (`udm1`) | The exact client's turn-0 hinted finish can now run a long step while client 1 (Codex-like) is in its 2 s think time. `alone` only checks "no other session resident or waiting" at finish and no admission before the start. Client 1 then waits up to one step, which can fail "no `own_output_wait_ms` > 0". Round 3 had the same exposure after a proof. Round 4 adds one at turn 0 of every task. If the gate fails, attribute the waits by the replay's conversation before blaming the rule. |
| F4 | Low (**fixed**, `0c0dac9c`) | `benchmarks/harness/turn_ttft.py` `matched_compare` | The plan's speed gate requires "matched user median on E ≤ 0.30 s", but the code's `gate.passed` only checked delta < 0 and the session noise band. Added `USER_FLOOR_S = 0.30`, `gate.user_floor` / `floor_s`, and `passed` now requires it. Test extended; the CLI test fixture was moved to 0.25 s. |
| F5 | Nit | `own_output.rs` `finish` doc, note §12.1 | "The scan runs once per conversation". In fact it runs at every finish while the conversation is unknown and not hinted, which with F1 means every finish of an unlinked client. The cost is O(prompt) id compares (< 0.5 ms at 400k tokens), so only the wording is wrong. |

**Proposed F1 fix** (~10 lines + a test in `own_output_tests.rs`; not built here):
- In `finish`, call `hint()` only when no **other** entry is `hinted && proof == Unknown && end.is_some()`, that is, no earlier hinted conversation is still waiting for its first check.
- An exact client's hinted conversation is resolved at its next admission (`end.take()`), so legitimate hints are unaffected except when several resumed sessions start at once.
- An unlinked client leaves its first hinted entry unresolved, so it gets no further hints until that entry leaves the 64-entry table.
- Test: a client whose every re-send changes its first block gets exactly one hinted replay.

## 3. Flag-off invariance (`WW_IDLE_OWN_OUTPUT=0`)

Nothing changes:
- `queue_own_replay` returns at `mode == Replay::Off` **before** `record_prediction`, the only caller of the scan (`model.rs` ~l.2210-2230). So the scan never runs when off, and `prompt_proofs` stays 0.
- The only unconditional addition is one `token_to_id("｜DSML｜")` at boot (`Tokens::of`).
- `MAX_ROWS_DEFAULT` is read only on the replay path.
- The compute paths are untouched: the hint changes only whether and when a replay is queued, never what it computes. The `turn1` and planning references are unaffected.
- The planning set's frozen hash is unchanged (test). Only the `drop-reasoning` history and the new `-tools` tasks change prompts.

## 4. The prompt proof: exactness and safety

**Tokens, not text.**
- `resent_reasoning_in_tool_turn` runs on the finished prompt's ids.
- `Prompt::encode` emits control ids only for template-made control pieces (`control()` / `template()` on constant fragments). Every message string goes through `plain.encode(s, false)`.
- So a user message that pastes `<｜Assistant｜><think>…｜DSML｜…<｜end▁of▁sentence｜>` encodes as ordinary text ids and cannot match.
- Real ids checked in the pack's `tokenizer.json`: Assistant 128804, User 128803, `<think>` 128821, `</think>` 128822, `｜DSML｜` 128825, EOS 1.

**Per wire.** `chat.rs` `the_own_output_prompt_proof_reads_the_rendered_template` renders through the real template (`render_blank`, with the blank flag on and off) and maps control pieces to ids:
- True: OpenAI `reasoning_content`, the DeepSeek route's `reasoning`, Anthropic `thinking`, a Responses summary.
- False: Codex, encrypted-only Responses, whitespace reasoning with the flag on, thinking off, no tools.

This is the same structure that `a_resent_response_renders_as_own_output_reuse_assumes` relies on. The state machine (assistant → `<think>` → ≥1 id → `</think>` → DSML → EOS, with a reset on User/Assistant) matches it, including the generation prompt at the end, which never closes.

**No wrong restore is possible.** The hint only decides whether a replay is queued and whether it may take a long step. A restore still needs a token-exact chain-key hit at a published step end of the next prompt's cold schedule. A false positive therefore costs only GPU time, waits and RAM (F1), never output.

**Does it fire on a real session?**
- In a fresh Claude Code session, no. Its first request has no history. By the time a prompt contains a re-sent tool turn, that request already linked and was checked (`Matches` / `Mismatches`), so the hint never applies.
- The hint therefore reaches only conversations the engine first sees mid-way: a resumed session, a restart, a table eviction, and the planning fixture's frozen 40k history.
- The `ud1` / `ud2` turn-0 gain is a fixture effect, representative of resumed sessions only. The representative fresh-session mechanism is the tool round trip of `planning-tools`. Measure it hint-free (F2): one `planning-tools` run with `HISTORY=0`, or report `prompt_proofs` per step and subtract.

## 5. Long steps for a hinted, unproven conversation (review r3 M2)

- **Does it reopen M2's hole?** Only for clients that pass the rule. Codex and every dropping client never pass (test, plus the plan gate `prompt_proofs = 0`), so the M2 case (a Codex-like first turn starting a ~1.24 s step) stays closed.
- **What a false positive costs:**
  - Linked client: at most one long step per conversation. Its own next request (or a newcomer) waits ≤ one cold step: ~0.9 s for the turn-0 ~8.3k-row step, ≤ ~1.24 s at 12,288 rows; about half of that on average for an arrival uniform over the step.
  - Unlinked client: one such step per request while alone (F1).
- **Should the exception stay proven-only?** No, provided F1 is fixed:
  - The turn-0 replay is a single turn-clip-free step of ~8.3k rows (37,888 → ~46.2k; the reasoning has no assistant starts to clip at).
  - With the exception proven-only, that replay would never start (`StepRows`), and round 4's headline gain on the planning fixture would disappear.
  - With F1's cap the worst case is one long step per unresolved hint, the same bound the note claims.
  - If F1 is not fixed, make the long-step exception proven-only: that limits an unlinked client to ≤ 1,024-row steps (~0.2 s worst wait per request).

## 6. `MAX_ROWS` 24,576

The task's premise ("≥ 18 steps of ~200 ms") does not apply.
- A replay runs the next prompt's **cold steps, never split** (`replay_step_rows`; `step_allowed` checks the largest one). The length-stop replay is therefore **two** steps: 12,288 + 5,248 = 17,536 rows (unit test `the_restore_after_a_length_stop_is_the_chunk_grid`). That is ~1.8-2.0 s of GPU per crossing length stop.
- Both steps exceed `STEP_ROWS` 1,024, so the replay runs only for a credited conversation that is alone.
- **Six sessions:** never alone, so these replays are skipped (`skipped_by_reason.step_rows`). The cap change has no six-session effect, and there are no busy waits from it.
- **RAM:** full snapshots at the replay's points: 49,152 (~88 MB) and E = 54,400 (~97 MB), so ~185 MB per replay against a 50 % watermark of the 6 GiB tier (3 GiB), i.e. ~16 outstanding. Normally released at the next admission. F1 is the exception.
- Above 24,576 stays capped (`replays_capped`). The plan's gate `replays_capped = 0` is right for the planning sets.

## 7. Length-stop analysis (note §12.3)

**The arithmetic is verified** against `prefix_turn::clips_with` (clips only at assistant starts strictly above `last_compute = (len-1)/chunk*chunk`) and the unit test:
- Turn 2 (54,477 tokens) has `last_compute` 49,152, so [36,864, 49,152) is one full-chunk cold step.
- Turn 1's `last_prefix` = floor64(46,220) = 46,208 is not a step end. The furthest exact restore is 36,864.
- Crossing frequency ≈ (8,192 + ~85) / 12,288 ≈ 0.67.

**Cheap exact fix?** A clip at the length-stopped response's end (or at the last assistant start below `last_compute`) inside full chunks would make 46,208 a cold step end. But it:
- changes the cold schedule of every prompt that crosses a chunk, so every greedy text changes (a new `g` namespace) and all stored prefixes are invalidated once;
- splits a 12,288-row step into two (an estimated ~5-10 % cold-prefill cost on those prompts).

Its benefit (~9.3k rows ≈ 1 s on ~2/3 of length-stop turns) only matters where the own-output replay does not run: the W arm, flag off, and **six sessions**, where the long replay steps are skipped (§6). Not worth building now. If ever, run it as its own turn-steps variant measured on `udc6`.

## 8. Fixture and plan

- **`planning-tools`:** realistic. Claude Code-style sessions usually open with workspace tool calls. On GPU, check that every task's request 0 really ends in a tool call (`finish_reason`); the model may answer without calling.
- **`closed-pair --matched`:** pairing is by key **and** equal prompt length (`pair`), so a request is matched only if the conversation is identical up to it. Correct. The gate's floor was missing (F4, fixed).
- **Codex-like history change:** documented in note §12.1 and plan §7 step 3 ("new prompts: W is the in-session control"). Session P's `udx` numbers must not be compared with round 4's. `space-reasoning` keeps the history unchanged, which is correct: that client re-sends non-empty reasoning.
- **Gates:** complete:
  - identity (KE, guard digests, GSM8K ± 2);
  - speed (matched delta < 0 and ≤ 0.30 s, both halves and seeds, session noise);
  - prompt proof;
  - Codex cost (`replays_started` = `waits` = `prompt_proofs` = 0);
  - mixed (watch F3);
  - six sessions;
  - C1 / C6.
- **Add to the plan:** `prompt_proofs` ≤ the number of tasks on exact steps, i.e. one per conversation. A higher count shows F1 on a fixture.

## 9. First GPU check

1. Boot E (round 4 image).
2. Run `ud1` and read `/metrics` `own_output`: `prompt_proofs` = 2 (one per task), `replays_capped` = 0. The engine log should show the turn-0 `own-output replay … rows≈8.3k` line, and turn 1 should restore at E.
3. Run `udx1` (`RESEND=drop-reasoning`): `prompt_proofs` stays 2, `replays_started` and `waits` unchanged.
4. Then continue the plan §7 order.
