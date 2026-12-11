<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/own-output-r3 (7b003bad on 0dbca445), merged with main 544ceb5c as review/own-output-r3-rebased (merge 53a919f3, fixes 225daf7b and 47285403). Flag off (WW_IDLE_OWN_OUTPUT=0): no behaviour change; the prediction store, the admission hash check and the whitespace normalisation are all gated, and the only per-admission cost left is a counter increment and an Instant comparison. Three fixes pushed. (1) Two conversations with identical prompts (equal up to the anchor block) were checked against the most recent finish's prediction, so one's exact re-send counted as the other's miss; the check now prefers the entry whose prediction the prompt re-sends. (2) The long-step exception (steps above WW_IDLE_OWN_OUTPUT_STEP_ROWS while alone) did not require proof: with FIRST=1 an unproven Codex-like first turn could run a 1.2 s step; it now requires a proven conversation. (3) closed-pair counted a failed request as 0 s and ignored a session missing from one arm; such sessions now fail the gate. Plan: the mismatching-client cost gate (+0.05 s per session) is below the cross-boot noise of a per-session TTFT sum; gate on replays_started = 0 and waits = 0 instead, with ΔS within noise. Cargo 658 + 6 + 14, Python 333 OK (5 skipped). First GPU check: boot E, ud1 on W and E, closed-pair, then the KE identity pick.
link: turn-ttft-floor-and-own-output-2026-12-11.md
-->
# Review: own-output reuse round 3 (`WW_IDLE_OWN_OUTPUT` proof, step bound, RAM watermark), 2026-12-12

Independent CPU-only review of `feature/own-output-r3`, for whoever runs the phase 3 GPU bracket or merges the branch.

- Design: [note §10](turn-ttft-floor-and-own-output-2026-12-11.md#10-round-3-built-branch-featureown-output-r3-2026-12-11-cpu-only).
- Plan: [turn-ttft-round2 §6](../../benchmarks/harness/plans/turn-ttft-round2.md#6-phase-3-round-3-separate-session-after-its-build).
- Why round 3 exists: [session N report](../../benchmarks/reports/session-n-20261212.md).

## 1. Verdict and branches

**MERGE-with-fixes.** The fixes are pushed. No finding blocks the GPU bracket.

| Branch | Commit | Content |
|---|---|---|
| `feature/own-output-r3` | `7b003bad` | reviewed (base `0dbca445`) |
| `review/own-output-r3-rebased` | merge `53a919f3` | `origin/main` `544ceb5c` merged; no conflicts; `CONFIGURATION.md` regenerated (stale after the merge) |
| | `225daf7b` | fixes M1 and L4 |
| | `47285403` | fix M2 |
| `review/own-output-r3` | this note | on top of the rebased branch |

## 2. Flag-off invariance (`WW_IDLE_OWN_OUTPUT=0`)

No behaviour change found. Every new path is gated:

| Path | Gate | Cost when off |
|---|---|---|
| Prediction store (`record_prediction`) | inside `queue_own_replay`, after the existing `!turn_ends \|\| mode == Off` early return | none |
| Admission check (`own_admission_check`) | returns at once on `!turn_ends \|\| mode == Off` (`turn_ends` itself needs the flag) | none (no hash pass) |
| Whitespace reasoning → empty (`chat.rs` `render_with`) | `replay_mode() != Replay::Off` | one atomic read per render |
| Step bound, RAM budget | inside `admit_idle`'s own-output branch, reached only by queued own replays | none |
| `interrupt_tool_prefill(&ids)` | the `extends` closure runs only for a running own replay; `ids` is borrowed, not cloned | none |
| Scheduler wait accounting | `own_step` is set only after an own-output step (`last_idle_own` is set on that path only, not for tool replays) | one `Instant::now()` per idle step, one comparison per admission |
| `foreground_admissions` | always counted | one increment |
| Counters | `dropped_busy(0)` / `admitted(Admitted::default())` add 0 | none |

- The `turn1` and planning references cannot move with the flag off: compute, keys, store points and rendering are
  untouched. With the flag on and an exact client they are still unaffected: `app_build.py --resend exact` omits an
  empty reasoning, so the normalisation never applies to the reference chains.
- The plan checks this on the round 3 image: step 1 (`own_output` absent or zero) and steps 2–3 (planning digests =
  session N's W).

## 3. Findings (ranked)

| # | Severity | Where | Finding | Status |
|---|---|---|---|---|
| M1 | Medium | `src/own_output.rs:651` `Conversations::admit` | Two conversations whose last prompts are equal up to the anchor block (identical prompts, or prompts differing only in the final ≤ 64 tokens: the same task from two clients, identical sub-agents) share an anchor. `admit` picked the most recent finish, so A's exact re-send was compared with B's prediction: a spurious miss for A, B's prediction consumed, and B's later re-send then compared with A's stale entry (a second spurious miss). Cost: lost replays (a never-proven conversation stays at `Mismatch` one turn longer), not exactness: restores still need the stored key over every token below E | **Fixed** (`225daf7b`): among entries holding the longest anchor, the one whose pending prediction the prompt re-sends wins. Test `conversations_sharing_an_anchor_keep_their_own_predictions` |
| M2 | Medium | `src/model.rs:2224` `Meta::alone`, `own_output::step_allowed` | The long-step exception (a step above `STEP_ROWS` while the conversation is alone) required only eligibility, not proof. With `WW_IDLE_OWN_OUTPUT_FIRST=1` an unproven conversation, such as a Codex-like client's first turn, could start a 12,288-row (~1.24 s) step. Any client arriving during it waits for all of it, and the replay is of no use if the re-send does not match. With `FIRST=0` (the default) eligibility already implies proof, so the default was safe | **Fixed** (`47285403`): `alone_at_finish(others, proven)`; docs (`configuration.toml`, note §10.2) say so |
| M3 | Medium | plan §6 steps 18–19, gate "Cost" | `closed-pair --max-session-delta 0.05` compares per-session TTFT sums of two boots. A session sums ~20 requests, so the ±8 % cross-boot noise is several tenths of a second: the gate fails or passes on noise. Codex-like runs on E start no replay (`FIRST=0`), so the cost is mechanistically zero | **Open (plan)**: gate on `replays_started = 0`, `waits = 0`, `skipped_by_reason.unproven + mismatch` = finished responses, and ΔS within noise; keep 0.05 s as a reported number |
| M4 | Medium | plan §6 | No arm mixes clients. Under load, the alone exception's cost falls on another client that arrives during a long step (≤ ~1.24 s at 12,288 rows), and no gate sees it: G-b3 runs one client class, and steps 18–19 start no replay | **Open (plan)**: add one `--clients 2` arm, one exact client and one `RESEND=drop-reasoning` client, and report the mismatching client's `own_output_wait_ms` (max, sum) |
| L1 | Low | `src/model.rs:2413` `idle_tool_step` | A replay stores only at its store points. A step that ends at a start clip (a turn clip that is not an end clip) stores nothing. A handoff or preemption right after such a step makes the next prompt restore at the previous store point and recompute those rows. Exact (the plan from a store point is the cold plan), but note §10.2's "equal work" holds only when the last step ended at a store point | Open: doc, or count recomputed rows on handoff |
| L2 | Low | `src/model.rs:2379` | The bound covers step rows only. An arrival during a replay's first step also waits for its restore (`admit_idle`: a RAM or disk snapshot restore), which `STEP_ROWS` does not bound. It is included in `own_output_wait_ms`, so it is visible | Open: read it in step 23 |
| L3 | Low | `src/chat.rs:661` | The normalisation keys on `replay_mode()` alone, not on `turn_ends`. With `WW_IDLE_OWN_OUTPUT=1` but turn steps or the grid off, replays cannot run, yet whitespace reasoning is still rewritten. Harmless (it can only change prompts that carry `" "` reasoning, and the result is what the engine generated) | Open: note only |
| L4 | Low | `benchmarks/harness/turn_ttft.py` `closed_compare` | A request without a TTFT (an error) counted 0 s in the session sum, and sessions present in one arm only were dropped, so a failing B arm could pass the gate | **Fixed** (`225daf7b`): `incomplete` sessions fail the gate. Test extended |
| L5 | Low | plan §6 step 23 | "No `own_output_wait_ms` above 250 ms for a step under the bound": the per-request wait does not record the step's rows, so the gate cannot separate long-step (alone) waits from bounded ones | Open: join with the `own-output replay tokens=… rows=…` log lines, or add the step rows to the request row |

## 4. Answers to the review questions

### 4.1 State machine

- **Spec conformance.** `eligible` gives `Matches` → replay; `Mismatches(1)` after proof → replay; `Mismatches(n ≥ 2)`
  or never proven → `Mismatch` skip; a later match → `Matches`. This is the specified two-miss stop and resume. The
  prediction is recorded on every clean finish that keeps its output, whether or not a replay runs, so a stopped
  conversation is still checked and resumes on its next match. A retry (prompt not longer) changes nothing.
- **Concurrent conversations sharing a long prefix** (session G dedup leaders and followers). The anchor is the
  previous prompt's last 64-token block below its final token, keyed over every token before it. So a shared system
  prompt or a shared 25.6k prefix does not merge two conversations unless they agree up to that block. M1 covers the
  case where they do agree. One residual case stays ambiguous by construction: B admitted after A finished, with an
  identical prompt, resolves to A's entry as a retry. B's finish then overwrites A's prediction, and A pays one
  spurious miss.
- **Restart / disk tier.** The table is in memory. After a restart `admit` finds no entry, `own_conv` is `None`, and
  `finish` creates an `Unknown` entry. No `unwrap` on this path: `record_prediction` returns `None` on a short prompt
  or a key error, and `keys.last()?` is checked. Key positions are multiples of 64 and below the prompt length, so
  `keys_at` cannot fail on them.

### 4.2 Preemption and the one-step wait

- **Bounded step.** `replay_step_rows` runs `plan_step` with the replay's own rule
  (`step_rule(&w, false)` = `prefill_step_with(.., false, true)`). The pending decoder restore that it passes as
  `false` changes only `skip_decoder`, not `n`, so the checked rows are the rows that run. Every step is
  ≤ `STEP_ROWS` unless the conversation is alone at the replay's start, and now proven (M2). The scheduler admits
  only between idle steps (one step per `idle_tool_step`, then `continue`), so an arrival waits for at most one step
  (plus the first step's restore, L2).
- **Codex-like gate.** With `FIRST=0` Codex never replays (every re-send mismatches, never proven), so it never meets
  the exception. With `FIRST=1` it could before M2; it cannot now.
- **Handoff.** `superseded(&replay.ids, ids)` requires the arriving prompt to hold the whole rendering except the
  final `<｜User｜>`. The replay is dropped and the request restores through the normal lookup. The replay's stores
  are at the next prompt's cold store points (`own_replay_points`: checkpoints plus end clips), written
  synchronously (`store_prefill` + `finish_store_copies`) before the step returns. The request therefore restores at
  the last stored point and continues with the identical cold plan
  (`own_output_replay_runs_the_next_prompts_cold_steps`). There are no extra step boundaries; the only extra compute
  is L1.

### 4.3 Exactness of stores

- **Stores.** Stores happen only at `w.points` (the cold store points of the next prompt), after the step that
  reaches them. Clips are horizons, never stores.
- **Skips.** The watermark and step-row skips return from `admit_idle` before `replay_started` and before any step,
  so a skip never leaves a partial replay. A preempted replay leaves only complete cold-boundary stores.
- **Budget keys.** Budget keys use the store span (`prompt_len.min(128)`), the same as `store_prefill`, so `prune`
  sees the real tier entries.
- **Length stop.** `virtual_next` appends `</think>` when the prompt opened thinking and the output has no `</think>`.
  The DeepSeek V4 template (the only template) re-renders an assistant turn as `reasoning</think>content<eos>` when
  the history keeps the output (tools offered, or thinking off). This is the same token, and
  `history_keeps_output` skips the case where the template drops the reasoning. Any detokenise/retokenise drift
  (a cut multi-byte token) is a key mismatch: a lost replay, never a wrong restore.

### 4.4 Normalisation

- **Wires.** OpenAI `reasoning_content`, the DeepSeek route's `reasoning`, Anthropic `thinking` blocks and Responses
  reasoning items all become `Message::Assistant.reason` before `blank_reasoning_as_empty`. The test covers four
  whitespace forms on each wire and the flag-off difference.
- **Empty vs missing.** The fixture of `a_resent_response_renders_as_own_output_reuse_assumes` shows the generation
  prompt ends in `<｜Assistant｜><think>` and an empty reasoning is generated as `</think>…`. The normalised render
  is `<｜Assistant｜><think></think>Looking.`, which is the same as `""` and as an absent field (both render an empty
  reason).
- **`" "` for a turn that had reasoning.** The re-send differs from the prediction anyway (a miss, as before).
- **`" "` for a turn with no reasoning.** Now a match (the fix case).
- **Whitespace-only generated reasoning.** A model whose own reasoning was whitespace only, re-sent faithfully, now
  misses. This is documented and costs a replay only.

### 4.5 Harness and plan

- **User delay.** `--user-delay` sleeps before a user turn whenever the history already holds an assistant message,
  that is after the previous turn's whole tool loop has ended. This is the response-end-to-next-request gap.
- **`--resend exact`.** It reproduces the pre-round-3 messages byte for byte: reasoning when non-empty, else no
  field. `drop-reasoning` and `space-reasoning` model Codex and omp's deepseek route.
- **Gates.** Complete apart from M3, M4 and L5: identity (KE pick restored = cold, guard digests, GSM8K ±2), speed
  (user TTFT median ≤ 0.30 s on both halves and seeds), cost, load (G-b3 with skips by reason), guards (C1 / C6 ±8 %).
- **Duration.** Every command is under 10 minutes. The longest are `udc6` (9 min) and the QMT pair (10 min, at the
  limit: split it into two commands).

## 5. Tests (rebased tree, after the fixes)

- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (`WW_FLASHINFER_DIR` =
  `~/.cache/flashinfer-946200de-handoff`): 658 unit tests (657 + 1 review test; M2 adds assertions to an existing test), 114 ignored; integration 6 + 14
  (1 ignored).
- `python3 -m unittest discover -s tests -p 'test_*.py'`: 333 OK, 5 skipped (the `closed-pair` test extended).
- Not run: GPU, docker.

## 6. First GPU check

Run these before the full phase 3:

1. `STEP=boot ARM=E` on the round 3 image built from `review/own-output-r3-rebased`. Check the boot line and that
   `own_output.first` is false.
2. `STEP=ud1 ARM=W`, then `STEP=ud1 ARM=E`. Run `closed-pair` and read `resends_matched` / `resends_mismatched`,
   `skipped_by_reason`, `handoffs`, `preempted` and `wait_max_ms`.
3. `STEP=select KIND=own-exact SRC=E` and one `STEP=cold ARM=KE PICK=1 KIND=own-exact`: restored = cold.
4. `STEP=ud1 ARM=E RESEND=drop-reasoning`: `replays_started` = 0 and `waits` = 0. This is the mechanistic form of the
   cost gate (M3).
