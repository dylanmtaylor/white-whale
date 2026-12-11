<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/own-output-prefix (304a2e46 on 88e507d3), merged with main 2bac6a53 as review/own-output-rebased (fixes at 96978f16). Both flags off: no behaviour change found (clips, keys, store points, the idle tool replay and the scheduler hand-off are equivalent; only a counter could move, fixed). (b) cannot restore at a wrong point: a restore needs the real prompt's own step end (grid and turn candidates) and the stored key over every token below E; it was exact only with WW_FULL_TAIL_ROWS >= chunk (fixed: replays skipped otherwise). The rendering was never tested against the chat template; a new test shows OpenAI and Anthropic re-sends match at the text level when the client returns the reasoning, and that thinking requests without tools never match (fixed: skipped). (a) has one design gap before promotion: after a decode-KV restore the exact domain stops advancing, so any later miss recomputes every turn since the chain began. Cargo 649 + 6 + 14, Python 330 OK. First GPU check: E boot, g1, select own-exact, one KE pick (restored = cold), then a live Claude Code / omp tool session for the hit rate.
link: turn-ttft-floor-and-own-output-2026-12-11.md
-->
# Review: own-output reuse (`WW_IDLE_OWN_OUTPUT`, `WW_PREFIX_OWN_OUTPUT_KV`), 2026-12-12

Independent CPU-only review of `feature/own-output-prefix` for whoever runs the phase 2 GPU bracket or merges the
branch. Design: [note §2 and §2.5](turn-ttft-floor-and-own-output-2026-12-11.md); plan:
[turn-ttft-round2 phase 2](../../benchmarks/harness/plans/turn-ttft-round2.md#4-phase-2-separate-session-after-the-02-build).

## 1. Verdict and branches

| Item | Value |
|---|---|
| Verdict | **MERGE-with-fixes** (both flags default off; fixes below applied). (a) is not promotable until finding H1 is fixed or gated |
| Reviewed | `304a2e46` (one commit on `88e507d3`) |
| `review/own-output-rebased` | merge of `origin/main` `2bac6a53` (`ba62931b`; conflicts: ledger entry combined, CONFIGURATION.md regenerated) + fixes `b7d47c70`, `96978f16` |
| `review/own-output` | this note, on top of `review/own-output-rebased` |
| Tests (rebased + fixes) | `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 649 + 6 + 14 passed (645 + 6 + 14 before the 4 new tests); `python3 -m unittest discover -s tests`: 330 OK (5 skipped); `gen_configuration.py --check` OK |

## 2. Findings, ranked

| # | Sev. | Option | Finding | Where | Status |
|---|---|---|---|---|---|
| H1 | High (for promotion) | (a) | Derived chains never re-enter the exact domain | `src/model.rs` `start_request` (`if own_hit.is_some()`, ~l. 1886), `store_prefill` | open |
| H2 | High (claim) | (b), (a) | The rendering was never tested against the chat template | `src/own_output.rs` `virtual_next`, `src/own_output_tests.rs` `conversation` | test added; client check open |
| M1 | Medium | (b) | RAM-only full-size replay stores in a 6 GiB tier | `admit_idle` / `idle_tool_step`, `PrefixCache::save` | open (gate) |
| M2 | Medium | (b) | A replay step is a full cold step, not preemptible | `src/api/scheduler.rs` idle branch (~l. 692), `idle_tool_step` | documented; gate exists |
| M3 | Medium | (b) | Not exact when `WW_FULL_TAIL_ROWS` < chunk | `prefill_apply` `set_prompt_full_path(prompt_len - reused)` | **fixed** |
| M4 | Medium | (b), (a) | Thinking requests without tools can never hit | `src/chat.rs` `keep_all` | **fixed** |
| M5 | Medium | (a) | Own images share the RAM LRU with 0.7 GB snapshots | `PrefixCache::store_own` | open |
| L1 | Low | both | `end_clip_stores` counted power-of-two stores on start clips, also with flags off (`/metrics` gains `own_output`) | `store_prefill_in_domain` | **fixed** |
| L2 | Low | (a) | A derived donor can hold a `WW_PREFIX_WAIT_MS` entrant for a store it cannot use | `Model::pending_shared_rows` | open (1 line) |
| L3 | Low | (a) | Derived-domain keys can collide across different decode states of the same tokens | `with_domain` stores | open (quality class only) |

### H1. (a) derived chains never re-enter the exact domain

- A request restored from a decode-KV snapshot keeps only `last_prefix` as a store point, in `DERIVED_NAMESPACE`, which
  no exact lookup reads. Its own finish snapshot uses that point as parent. So once turn k+1 restores `own-output-kv`,
  no later turn of the conversation stores an exact point again.
- Failing scenario: an agent session with (a) on, turns k+1 … k+10 all restore `own-output-kv`. Turn k+11 misses
  (a stop string or an error ends turn k+10 unclean; or its 20 MB own image or its derived parent left the RAM LRU, see
  M5; or the engine restarted: own entries are RAM-only). Turn k+11 then restores at turn k's newest exact point and
  recomputes ten outputs and ten messages: at ~3k rows per turn, ~30k rows ≈ 2.4 s at ~12.5k tok/s, against ~0.3 s
  with the flag off (turn steps restore the previous `last_prefix`). The cost grows with the chain; after a restart
  the whole derived history is cold.
- The idle tool replay heals tool turns only below `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` (32,768), i.e. not at agent
  context lengths.
- Options: (1) a derived session also queues an exact idle replay of `[last exact point, last_prefix)` (the (b)
  machinery, exact domain, idle time only); (2) cap the chain (after K derived turns the next turn restores exact);
  (3) let a request that may take the new output class fall back to derived-domain points. Option 1 keeps the class
  boundary. Gate: see section 5, G-a1.

### H2. (b) wire exactness: what guarantees safety, and what the tests cover

**Why a wrong restore point is impossible (verified in the code):**

- The real next prompt restores only at its own candidates: `grid_candidates(prompt_len, …)` plus
  `turn_candidates(prompt_len, &clips, …)`, where `clips = clips_with(real ids, …)` (`start_request`, ~l. 1815). E is
  tried only if it is a step end of the real prompt's cold plan.
- The stored key covers the schedule domain (identity, turn-step gap, `ENDS_NAMESPACE`), the span and every token
  below E. A rendering that differs from the real prompt anywhere below E never matches: no restore, idle time only.
- When both hold, the steps below E are the same (clips are prefix-stable given the same last full chunk, which E
  being a clip implies), so the replayed state is the cold state. `own_output_replay_runs_the_next_prompts_cold_steps`
  checks the plan tuples with the real `plan_step` / `next_stop`.
- One gap: the expert path. `prefill_apply` sets `set_prompt_full_path(prompt_len - reused)`, the new rows of the
  whole request. With `WW_FULL_TAIL_ROWS` below the chunk, a 2,000-row replay ran on full-format slots while a next
  prompt carrying a 9,000-token tool result runs cold on the TP2 path and still accepts E (`full_path(len - E) ==
  full_path(len)` = false). Not bit-exact. Production (524,288) and `compose.yml` alone (24,576 ≥ 8,192) are safe.
  **Fixed (M3):** `own_output::replay_path_exact` skips such replays (`replays_skipped`); test
  `a_replay_runs_only_on_the_expert_path_of_its_next_prompts`.

**What the tests covered:** the planner claim only. `conversation()` builds every next prompt *with* `virtual_next`, so
the rendering was assumed, not tested; no test rendered a re-sent request through `src/chat.rs`.

**Added:** `chat::tests::a_resent_response_renders_as_own_output_reuse_assumes` parses a generated response (reasoning,
`</think>`, text, a DSML call with a string and a JSON parameter) as the API returns it, re-sends it, and checks the
rendering at the text level:

| Wire / client behaviour | Next prompt starts with prompt + generated + EOS + `<｜User｜>`? |
|---|---|
| OpenAI chat (`reasoning_content`, `tool_calls`, `role: tool`), tools offered | yes |
| Anthropic messages (`thinking`, `text`, `tool_use`, `tool_result`), tools offered | yes |
| DeepSeek route | same parser as OpenAI chat: yes when `reasoning_content` is returned |
| Client drops the reasoning (renders `<think></think>`) | no: miss at the first reasoning token |
| Model wrote compact JSON (`[3,true]`); the template re-serialises `[3, true]` | no: miss |
| No tools, thinking on: the template drops the reasoning and re-renders `<｜Assistant｜><think>` as `</think>` | no: miss at the prompt's last token (**fixed M4**: neither option stores or replays such responses) |

**Not covered by any CPU test** (the GPU gate decides): token-level equality (the re-sent text is re-tokenised; a
non-canonical sampled tokenisation misses), and what real clients send back. Whether Claude Code (Anthropic route
through LiteLLM) and omp / pi (anthropic and deepseek routes) return the reasoning of earlier turns is not known from
this repository; if they drop it, (b) and (a) never hit for them and cost only idle time and RAM-tier churn (M1). The
harness fixture (`tools/app_build.py`) returns `reasoning_content`, so it is the best case. Gate G-b1 measures it.

Length stops: the final token is kept and `</think>` appended; this matches `render_with` (`reason` + `</think>` + empty
text). A length stop inside a DSML call leaves a partial call the client cannot re-send as is: a miss, no harm.

### M1. (b) RAM-tier pressure

- A snapshot is ~1.75 KiB per token (owners 2/8/14 at ratio 2 and 20 at ratio 1, 584 + 132 bytes per row) plus 5.2 MB
  of windows: ~0.7 GB at 400k. The RAM tier is 6 GiB (`WW_PREFIX_RAM_MIB` 6144): ~8 snapshots at 400k.
- Replay stores are RAM-only. With `1` and six long sessions, the queue of 8 alone exceeds the tier, so early
  replays' stores are evicted before their next turns arrive, and each store evicts another session's RAM copies
  (share leaders, grid stores; those have disk copies, the replay's E has none).
- Foreground end-clip stores are new full-size stores (RAM and disk) on every multi-turn prompt with end clips on: up to
  one extra ~0.7 GB write per long turn.
- Plan gap: C1 / C6 guards are single-turn (no end clip, no replay), so nothing in phase 2 measures this.
  Gate G-b3.

### M2. (b) one replay step delays any arrival

- The idle branch runs `idle_tool_step` synchronously; the replay's first call also does its admission restore. A
  request arriving after `try_recv` waits for the restore plus one step.
- The step is the next prompt's cold step (foreground rule, needed for exactness): up to a chunk, 12,288 rows ≈ 1.0 s
  at the measured 12–13k tok/s cold rate. `WW_IDLE_OWN_OUTPUT_MAX_ROWS` caps the replay's total rows, not a step.
- The note's "waits at most for the rest of a step it would run itself" holds for the same conversation only. Another
  client pays the whole step; `solo` filters which finishes are queued but not who arrives. Step 18 of the plan (C2
  p95 ≤ 0.34 s) is the right gate; the CONFIGURATION note now states the wait.

### M5. (a) own images in the shared LRU

- `store_own` puts a ~20 MB image into the same RAM LRU as 0.7 GB prefill snapshots. Under six 400k sessions an own
  image survives roughly eight large stores, i.e. often less than one turn of the other sessions. A miss then triggers
  H1. Suggest a separate budget (64 × ~20 MB ≈ 1.3 GB) or pinning until the next admission of the same conversation.
- Parent handling fails closed (verified): a missing parent is skipped (`kv_parent_missing`); disk parents are read
  with key and SHA-256 checks; the splice checks every length against both layouts.

### (a) delta completeness

| State | In the delta? |
|---|---|
| Compressed KV and index rows above the parent, all four sources | yes (`append_snapshot_from`) |
| Sliding windows of all 40 layers at N | yes |
| Pending compressor pair at N (N odd) | yes; the parent must have none (64-aligned, checked) |
| DSpark window at N | yes (empty when not ready) |
| Residual streams (`WW_H_BF16`), expert placement | no state across positions: the prompt path recomputes them from the restored KV |
| Engram, prompt lookup / consensus | derived from token ids, not from state |
| RoPE / position | the restore sets `pos = N`; `encode_snapshot_from` checks every window's `next_pos == N` |
| Speculative verification in flight | refused (`self.verify.is_none()`) |

### L2, L3

- L2: `pending_shared_rows` does not check `donor.own_derived`. A derived donor's only point is its `last_prefix`, in
  the derived domain; an entrant with the same prompt (a retry) is held for it and then finds nothing. Fix:
  `if donor.own_derived { return 0; }`.
- L3: two derived chains with the same tokens (a greedy retry) store the same derived key with different decode-written
  states; a delta from one can be spliced onto the other's parent. Rows are approximations of the same tokens' KV;
  acceptable inside the new output class, worth a line in the note.

## 3. Both flags off: identity

No behaviour change found, so the session L / M references (`A1_TURN1`) stay valid with the flags off:

- `clips_with(…, None)` is `clips`; `ENDS_NAMESPACE` and `DERIVED_NAMESPACE` enter keys only when set; store points
  gain end clips only with `turn_ends`.
- `start_request`: no own lookup (`own_kv` false), `drop_superseded_own` finds an empty slot, share keys unchanged.
- Scheduler: `finished_tool` now runs after the slot pass instead of inside it, in the same slot order, so the last
  finished tool turn still owns the replay slot. Only clean requests reach it, as before (`tool` required no stop).
- Idle tool replay: the same admission, points, store-at-end and step rule; `IdleSlot::queue_tool` only refuses when
  an own-output replay waits.
- The one difference was the `end_clip_stores` counter (L1): a power-of-two checkpoint that lands on a start clip
  counted, which made `/metrics` show an `own_output` object with both flags off. Fixed (`end_clip_store_at`).

## 4. Runtime flips, counters, documentation

- `WW_IDLE_OWN_OUTPUT` is idle-only and adopted with the turn-step value (`sync_turn_steps`, at the next admission or
  idle step); a change drops a running replay and, without end clips, every waiting one. Correct.
- `WW_PREFIX_OWN_OUTPUT_KV` is read at admission and keys apart from every prefill snapshot: switching it any time is
  safe. `WW_IDLE_OWN_OUTPUT_MAX_ROWS` any time: correct.
- Honesty: "(b) exact" holds with the M3 fix; "(a) a new output class, quality-gated" is stated in the note, the
  CONFIGURATION entry and the boot line. CONFIGURATION now also names the two skips and the replay-step wait.

## 5. Plan phase 2 gates

The listed gates are sound. Missing:

| Gate | Why | How |
|---|---|---|
| **G-b1 live re-send** | The fixture returns `reasoning_content`; real clients may not (H2) | 3 tool turns each from Claude Code (anthropic route via LiteLLM) and omp (anthropic and deepseek routes) on an E boot: count `restore=own-output-exact` per eligible turn; when 0, log the first token where the next prompt diverges from the queued rendering (a small debug line in `drop_superseded`) |
| **G-0 flags off** | Section 3 is a reading, not a run | W boot: planning greedy = `A1_TURN1` on the new image (step 1 checks only `/metrics`) |
| **G-b3 long multi-turn** | M1: no phase 2 step stresses the RAM tier | six agent sessions at ≥ 100k (better 400k) on E: `restores_exact / replays_completed`, RAM evictions, disk MB written, decode ±8 % during replays |
| **G-a1 chain miss tail** | H1 | on O: three derived turns, then force a miss (stop string, or a restart) and record the rows recomputed; must not exceed the flag-off restore plus one output |
| **G-a2 own image survival** | M5 | `kv_parent_missing` and own-image misses at six sessions |

Optional to save time: steps 15–16 (`MIN_GAP=2`) and 22–23 (KE − KW cold cost) are informative, not gates.

## 6. First GPU check

1. `STEP=boot ARM=E`, `STEP=g1 ARM=E`, `STEP=select KIND=own-exact SRC=E`, `STEP=cold ARM=KE PICK=1 KIND=own-exact`
   (~10 min): `restores_exact > 0` and restored = cold. A mismatch stops the session.
2. On the same boot, G-b1 with one Claude Code tool session (~5 min): if `own-output-exact` never appears, (b) is
   worthless for that client and the bracket should be re-scoped before more GPU time.

## 7. GPU results (session N, 2026-12-11)

Record: [session N report](../../benchmarks/reports/session-n-20261212.md).

| Gate / finding | Result |
|---|---|
| G-0 flags off | Pass: planning `c72046787758`, coding prime = `A1_TURN1`, C1 3/3 on `c47ad99` |
| First GPU check (KE pick) | Pass: restored = cold (sha, 599 = 599 decode steps) |
| G-b1 live re-send | Claude Code 9/10 and omp (anthropic) 11/12 token-exact, every eligible turn hit (user 3/3, tool 8/8). Misses: Claude Code drops a Bash call's leading `cd <cwd> &&`; a new `omp -p` process reorders its MCP tools; omp's deepseek route re-sends an empty reasoning as `" "` (3×); Codex never returns the reasoning (0 hits) |
| H2, compact JSON | The expected miss did not occur: 2/2 tool calls re-sent exact (the model's array text matched the template's serialisation) |
| M4 fix (thinking, no tools) | Confirmed: nothing queued |
| M1 / G-b3 | Six sessions at 100k: 3 of 23 replays started, 20 dropped; end-clip stores +46 % disk writes |
| M2 | Replay steps up to 1,243 ms (12,288 rows). An arrival whose prompt does not extend the rendering waits for the step and runs it again: the recorded chains lose +0.28 to +2.41 s per session |
| Phase 2 speed | Closed loop with a 2 s user think time: every session −0.52 to −4.71 s; not promoted because of the M2 loss on non-matching re-sends |
| (a), H1 | Not run |
