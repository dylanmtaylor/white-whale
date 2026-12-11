<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/turn-steps (da39e44a) merged with main 174bf29c on review/turn-steps-rebased (2f4ebf3d). Flag off: plan_step is the only step planner (prefill_prepare, solo and lane paths) and equals the pre-flag code for all 64 inputs (the test now also covers a pending decoder restore); keys unchanged. Flag on: the producer's steps up to its last_prefix are the consumer's cold steps (no store point lies inside the last chunk, so every clip step has >= gap >= 128 rows); keys_at is the only key path; the idle replay runs the next prompt's cold steps; a runtime flip cannot mix schedules. No code defect found. Open before promotion: a quality co-gate (identity gates cannot see a wrong-but-deterministic new path), a runtime-flip GPU identity step, a many-clip K pick; flips re-key the whole tier (all chunk-multiple snapshots go cold). CPU tests (rebased tree, recipe-prefill + flashinfer-prefill): 622 + 14 passed, Python 268 OK.
link: turn-ttft-sub-grid-2026-12-11.md
-->
# Review: turn-boundary tail steps (`WW_PREFIX_TURN_STEPS`) (2026-12-11)

Independent review of `origin/feature/turn-steps` (`da39e44a`), diffed against `origin/main` (`174bf29c`, which holds
the runtime-flags round 2 merge; the branch had not been rebased onto it). Design under review:
[turn-ttft-sub-grid-2026-12-11.md](turn-ttft-sub-grid-2026-12-11.md) section 7, with its earlier review
[turn-ttft-sub-grid-2026-12-11-review.md](turn-ttft-sub-grid-2026-12-11-review.md). GPU plan:
[turn-ttft-bracket.md](../../benchmarks/harness/plans/turn-ttft-bracket.md).

**Verdict: MERGE-with-fixes.**
- Merge `review/turn-steps-rebased` (`2f4ebf3d`), not the original branch. It is the branch merged with main
  (`7d729fd4`; conflicts resolved below) plus one fix commit (`2f4ebf3d`): a wider flag-off test, plan gate 6
  tightened, two CONFIGURATION notes.
- No engine defect was found. The flag stays default off.
- Before the GPU bracket: build the tooling in section 7, and add the three plan items in findings 1, 2 and 4.

## Merge with main

`review/turn-steps-rebased` = `origin/feature/turn-steps` + `merge origin/main`:

| File | Conflict | Resolution |
|---|---|---|
| `src/runtime_flags.rs` | override cells; `FLAGS` length | union of the cells; `[Flag; 59]` (57 on main + 2) |
| `src/runtime_flags/tests.rs` | accepted-values table; all-cells-unset list | union |
| `src/model.rs` | `sync_turn_steps` beside main's `idle_tool_limit()` | both kept; the branch's `finished_tool` uses main's runtime `idle_tool_limit()` |
| `docs/notes/README.md` | index rows | regenerated (`tools/gen_notes_index.py`) |
| `CONFIGURATION.md` | generated | regenerated (`tools/gen_configuration.py`, `--check` clean: 350 flags, 59 switchable) |
| `tools/configuration.toml`, `src/env_registry.rs`, `deploy/override.yml`, `benchmarks/harness/override.yml` | none (auto-merged); `gen_override.py` output unchanged | - |

## Findings, by severity

| # | Severity | Where | Finding | Status |
|---|---|---|---|---|
| 1 | Medium (gate validity) | plan §3; `src/model.rs:395` `plan_step` | **The identity gates cannot see a wrong-but-deterministic result on the new path.** Gate 2 (restored = cold) compares two runs of the *same* schedule. Gate 3 accepts changed hashes against `2bb91304ddcd` by design. Until now every prompt step that started at a 64-token boundary off the chunk grid had < 64 rows: the final `[last_prefix, len)` step, cold or after an identical re-send. With clips, a step of up to ~chunk rows starts at a 64-aligned position, both in cold prefill and after a clip restore, carrying the 128-row sliding windows and the decoder tail across that boundary. The compressor is safe (ratios 2 and 1, `SOURCE_RATIOS`, `src/attention.rs:2155`: no pending pair at an even boundary). The window and tail carry is new coverage for wide steps. If it were wrong, cold and restored would agree and every gate would pass. | **open**: add a quality co-gate to the plan. Run arm B's quality suite (needles, GSM8K subset, `quality.sh`) at ±noise of L, **or** compare L and B on K's picks by first-token top-1 and logprob delta (bf16 split noise, not a different answer). |
| 2 | Medium (plan) | plan §2/§3; `src/runtime_flags.rs` flag rows; `src/model.rs:1875` `sync_turn_steps` | **No GPU step checks the runtime flip.** Every arm is a cold boot, but the flags ship as runtime-switchable. Main's open list already names "runtime flip to the production value vs a cold boot at that value" for the round-2 flags. The flip has engine-side work the CPU tests do not run: re-keying, dropping a running idle replay, and a lazy adoption at the next admission. | **open**: add one step on an L boot. First, POST `WW_PREFIX_TURN_STEPS=1` while a request streams: expect 409. Then POST it idle and run g1: per-task hashes must equal B's g1. `/metrics` `prefix_grid.turn_min_gap` updates only at the next admission (finding 6), so read it after the first request. |
| 3 | Medium (rollout) | `src/prefix.rs:809` (`keys_at` namespace) | **A boot or flip to another value re-keys the whole tier**, chunk-multiple snapshots included. Those do not depend on the schedule: a snapshot at a chunk multiple `c` was stored by a prompt with `c <= last_compute`, and clips lie above `last_compute`. So turning the flag on in production (or changing the gap) starts every cached conversation cold once (six 400k agents: minutes of prefill). Correct, but costly. | **documented** in the `WW_PREFIX_TURN_STEPS` note (CONFIGURATION). Possible refinement (not applied, it changes the flag-on keys): mix the namespace only into keys at positions that are not multiples of the prefill chunk. The rule depends only on the position, so writer and reader agree, and grid snapshots would survive a flip. Otherwise promote at a quiet moment. |
| 4 | Low-Medium (cost) | `src/prefix_turn.rs:50,134`; plan §2 `cold` | **Clip count per cold prompt** is bounded only by the gap: at most `(chunk - 64) / gap` steps, i.e. 11 at 1,024, 23 at 512 and 95 at 128 (chunk 12,288), at ~0.096 s each: 1.06 / 2.2 / ~9 s. The worst case is the *common* case on a cold resume of a chatty agent session (an assistant start every few hundred rows). Warm turns run ~0 clip steps: they restore at `B_k`, and the new message has no assistant start. K's picks (+tool, +user, crossing, fallback) do not include a many-clip prompt, so the "≤ ~1.2 s" bound is never measured. | **open**: add one K/KL pick with the largest `prefix turn clips=N` among B's requests. Consider raising `MIN_GAP_MIN` to 512 (the 128 floor only serves the window argument). The CONFIGURATION gap note now states the bound per gap. On a per-prompt cap, see section 5. |
| 5 | Low | `src/model.rs:342` `pin_targets` | Under the flag the ranking swap is **unconditional**. When `last_prefix` cannot be a clip of the next prompt (it is closer than the gap to the previous clip or to `last_compute`), the next turn restores at `last_compute`, and that pin is now dropped first. `WW_PREFIX_PENDING_PIN` is not in production. Clips correctly do not enter the pin list (`pin_targets(&session.points[..next_point], …)`, `:2649`). | open (optional): swap only when `last_prefix >= clips.last().unwrap_or(last_compute) + gap`. This makes clips affect the ranking on purpose. |
| 6 | Low | `src/model.rs:1875`, `src/prefix_turn.rs:165` | `/metrics` `turn_min_gap` (and the model's schedule) change at the next admission or idle step, not at the POST. A harness that reads the gauge right after the 200 sees the old value. | open (harness note) |
| 7 | Low (tests) | `src/prefix_turn_tests.rs:181,297` | `restore_at_a_clip_runs_the_cold_plans` is close to tautological. Both sides use the same `schedule` with `decoder_restore_pending = false` (the engine passes `true` on the first restored step, harmless because `can_defer_decoder` needs ≥ 20 chunks of headroom). `idle_replay_runs_the_next_prompts_cold_steps` checks `(pos, n)` and the decoder tail, not the DSpark window the replay stores at `last`. The meaningful tests are the cross-request one (two different prompts through the real `clips` / `checkpoints` / `observe_window`) and the flag-off one. | **fixed** (flag-off test): it now enumerates `decoder_restore_pending` too (64 inputs) and calls `plan_step` directly. The replay window check is left open. |
| 8 | Low (pre-existing, now hit at every turn) | `src/model.rs:1780` | A clip restore with no sidecar starts an empty DSpark window: the producer ran with `limit <= 2` (no drafter), or its sidecar was evicted apart from its target. Greedy text is unaffected. Seeded T = 1 text diverges (the plan's gate 2 seeded check would show it as a failure). The same holds for legacy `last_prefix` restores. | accepted; when the seeded gate fails, check `prefix DSpark tokens=` first |
| 9 | Low (pre-existing) | `turn_candidates` `:227`, `grid_candidates` | The `full_path` filter compares only the consumer's cold and resumed paths, not the path the *producer* ran. Inert in production (`WW_FULL_TAIL_ROWS` = max context). Main's runtime head-parallel flips between producer and consumer also break restore = cold (runtime-flags review finding 3). Turn steps make that a per-turn effect. | accepted; harness caveat applies |

## 1. Identity

**Flag off, byte-identical:**
- `prefill_prepare` (`:2832`) is the only caller of `plan_step`, and every prompt step goes through it: solo `prefill_step`, and the lanes path `step_lanes` (`:2686`). `prefix_share_tests` has its own simulator over `prefill_rows` (test only).
- Without clips, `next_stop` returns the next store point. `plan_step` then reproduces the removed code line by line: horizon, `n2` pipeline pairing, `observe`, `skip_decoder` including `decoder_restore_pending`.
- The test's `legacy_plan` is a verbatim copy of the old code. It enumerates five rule bits (32) and, after the fix, the sixth input (64), cold and from every grid restore point, over 37 prompt lengths × 5 chunks.
- Keys: `namespace` is mixed in only when `turn` is `Some`. `prefix::tests::turn_steps_key_snapshots_in_their_own_namespace` checks the flag-off key against a hand-built pre-flag hash.

**Flag on, restored at a clip vs cold:**

| Property | Holds because |
|---|---|
| Rows | `checkpoints` are `chunk·2^i < last`, `last_compute`, `last_prefix`. No store point lies strictly inside `(last_compute, last_prefix)`, so the only step ends there are clips. Each clip step has ≥ gap ≥ 128 rows (asserted in the test). |
| Producer = consumer below `B_k` | A clip `c < B_k` is a multiple of 64, so its assistant token is at `j <= c + 62 < B_k`. The clips below `B_k` depend only on tokens the snapshot key covers, plus the same `last_compute` (same chunk is forced: `B_k` is a clip of P_k+1 only if it lies above P_k+1's `last_compute`). The greedy state at `B_k` is the same, so P_k's step `[c_last, B_k)` has ≥ gap rows exactly when `B_k` is a consumer clip. |
| Decoder skip | `can_defer_decoder` needs ≥ 20 chunks to the horizon (`src/attention.rs:993`); never true in the last chunk. |
| Drafter observe / sidecar | Steps that end at a horizon always observe. The sidecar is read at clip restores (`:1780`). The window at `B_k` is fully rewritten by the ≥ 128-row clip step. |
| Bounded replay | `skip_replay_chunk(pos, n, horizon)` takes the same tuple on both sides. |
| Head-parallel vs gathered (`src/attention.rs:3580`) | Chosen per step from `batch > 128`, one span, no replay window, `head_parallel_ready` (boot weights), and `decoders_active()` unless `WW_HEAD_PARALLEL_MIXED` (production 1). The tuples are identical, so the choice is identical. The ≤ 128-row step after the last clip (`[B_k, last_prefix)`) is gathered in both runs. With `MIXED=0` the choice depends on concurrency, as before the branch. |
| 64-token block | `store` / `restore_at` require `pos % 64 == 0` (`B = floor64(j + 1)`). The compressor (ratios 2 and 1) keeps no pending pair at an even boundary. The window and decoder-tail carry is new coverage (finding 1). |

## 2. Snapshot correctness and the key component

- **What is restored:** `last_prefix` snapshots are the existing store format: target KV, windows, decoder tail and compressor state, plus the DSpark sidecar. The restored state equals the consumer's cold state when the step tuples below `B_k` are equal (section 1) and the expert path matches (finding 9; inert in production).
- **One key path:** `PrefixCache::keys_at` (`src/prefix.rs:797`) derives every key, and every reader and writer goes through it:
  - restore candidates: `restore_at`, `best_present`;
  - stores, synchronous and async (`Inflight.key` is fixed at queue time);
  - share keys (`chunk_keys`) and share restores;
  - pins (`pin_pending`);
  - DSpark sidecar keys (`draft_key` from the target key).
- **Key-agnostic parts:** disk trim, LRU and the class gauges work on `g1-*` files and need no change. Old-namespace files age out through the same LRU.
- **Prefix wait:** donor matching compares tokens and `points`. It cannot happen across a flip (the donor is resident).

## 3. Idle replay

- **The replay is the next prompt's cold prefix.** The replay W = P_k + output keeps the clips of its admission, which equal the clips of any next prompt ending in `last`'s 64-token block. Those clips are all `< last`, depend on tokens `< last` (section 1), and the two prompts share `last_compute`. A start at a clip yields `[last]` only: `start + chunk > last_compute + chunk > last`, so no chunk multiple lies in between. With `interruptible` the replay observes every step and never defers the decoder. Cold does the same on steps that end at a horizon, and above `last_compute` every step does.
- **Next prompt in a later block (the common case, tool result > 64 tokens):** the `last` store is never a candidate. Its key covers tokens `< last`, and `last` is not an assistant start. It restores `B_k` instead. This is harmless: one RAM entry, the same waste as before the branch.
- **Divergence before `last`:** the stale `last` store differs in tokens, so its key never matches. Harmless.
- **Sessions ≤ 32,768 tokens still replay:** `idle_grid_checkpoints` accepts a clip start (review H1). Plan gate 6 now requires `idle_restores_turn > 0`, so arm I has to exercise that path.

## 4. Runtime flip

- **What counts as busy:** `flags.service(active != 0 || !waiting.is_empty())` (`src/api/scheduler.rs:654`). `waiting` holds new jobs, `Held` prefix-wait jobs and suspended sessions; share followers are resident.
- **Idle replay:** not "busy". A **running** replay is dropped by `sync_turn_steps` before it runs another step. The scheduler services pending flags before `idle_tool_step`. A pending replay holds only ids and is admitted under the new schedule.
- **Jobs still in the channel:** admitted after `sync_turn_steps`.
- **No mixed window was found:** every admission re-keys before its first lookup, and nothing that is resident across a flip can exist.
- **Share:** extents are chunk multiples `<= last_compute`, and clips lie above it. Leaders store at chunk multiples, and followers resume and then follow their own clips.
- **Grid:** candidates are unchanged.

## 5. Cost and a per-prompt cap (design point)

- **A cap by count breaks prefix-stability.** Take "only the last N clips": P_k+1's clips below `B_k` are the last N - 1 before `B_k`, while P_k ran its last N. P_k ran one more clip, so the step ends differ and the restore at `B_k` is no longer identical to cold.
- **"First N" is prefix-stable but useless.** It puts every clip early in the chunk, where the conversation was turns ago.
- **The gap is the cap.** Any prefix-stable rule is a function of tokens and `last_compute`. The end of the conversation is uniformly likely anywhere in the chunk, so uniform density (one gap) is the right shape. A count cap is either unsafe or equivalent to a larger gap.
- **Recommendation:** keep 1,024 and measure the many-clip cold case (finding 4). Raise the gap (or `MIN_GAP_MIN`) only if that case costs more than the cold re-sends' bar. Warm turns pay ~0 clip steps.

## 6. Tests and plan

- **The "13 tests" are 12 new `#[test]` functions plus the extended `runtime_flags` tables:**
  - 5 in `prefix_turn::tests`;
  - 6 in `planner_tests`;
  - 1 in `prefix::tests`.
- **Which tests are meaningful:**
  - the flag-off test (against a verbatim copy of the old code);
  - the cross-request producer/consumer test (two different prompts);
  - the prefix-stability test;
  - the namespace key test;
  - the runtime switch test (409 when busy).
  - `restore_at_a_clip_runs_the_cold_plans` is near-tautological; see finding 7.
- **Plan vs the review's asks:** all present.
  - seeded T = 1 re-send and tokens/step plus batch steps per pick (gate 2);
  - paired chain re-send with the < 0.3 s kill rule;
  - co-criteria: `tool` median rows ≤ 1,000, `restores_turn` ≥ 80 %, and the < 1,000-row fit branch;
  - idle arm I;
  - `WW_PREFILL_TIMING` on L and B (no arm D);
  - flag-off gate `2bb91304ddcd`;
  - budget 4.6-5 h.
- **Plan additions:**
  - gate 6 tightened (applied);
  - quality co-gate (finding 1);
  - runtime flip step (finding 2);
  - many-clip K pick (finding 4).

## 7. Harness tooling still missing (none of it exists on the branch)

1. `tools/app_build.py`:
   - `GRID_RE` (`:524`) lacks `turn`;
   - no per-request `class` (`first` / `tool` / `user`), and no previous request's finish reason or `last_prefix` in the rows;
   - no parse of `prefix turn clips=N prompt=P from=X [idle]`.
2. `benchmarks/harness/prefix_grid.py`:
   - `select` has no `--kind turn` / `--fallback` (only `--n`);
   - `cold` sends no `--temperature` / `--seed` (no seeded T = 1 re-send);
   - its record has no `tokens_per_step` / `batch_steps` (gate 2c needs them).
3. A chain re-sender (`prefix_grid.py chain`) that re-sends a transcript's requests in order, open loop, with the recorded tool delays. It is the basis of the paired kill rule. It must re-send the *rendered prompts* (ids or exact messages), or L and B see different prompts.
4. `benchmarks/harness/turn_ttft.sh STEP=… ARM=…`, modelled on `prefix_grid.sh`:
   - fresh private tier per boot, `--dry-run`, Xid and fatal stop, production restored at exit;
   - the runtime-flip step of finding 2.
5. `benchmarks/harness/analysis/prefill_timing.py` has no per-request mode. It filters to ≥ 100k cold primes and ignores `prompt=` / `reused=` / `clip=`. Needed:
   - the per-class and per-request split of 128-1,000-row steps;
   - the per-clip cost (K vs KL).

## 8. Tests run (rebased tree `2f4ebf3d`, CPU only, after 10 min with no `white-whale-bench` container)

`CUDA_VISIBLE_DEVICES= WW_FLASHINFER_DIR=/tmp/flashinfer-946200de cargo test --release --locked --features recipe-prefill,flashinfer-prefill`
(run 2026-12-10 20:01, after 10 clear minutes):

```
test result: ok. 622 passed; 0 failed; 111 ignored; 0 measured; 0 filtered out; finished in 0.56s
test result: ok. 14 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.15s
```

All 12 turn-step tests pass, including the widened `without_clips_the_plans_are_the_pre_flag_plans`. Python
(`python3 -m unittest discover -s tests`): `Ran 268 tests`, `OK (skipped=5)`.
