<!-- status: promoted
conclusion: WW_PREFIX_SHARE=1 (boot-only, needs an active WW_PREFIX_GRID) makes concurrent prompts with a common prefix of at least one chunk compute it once: a follower waits while a further-ahead leader computes the shared chunks, the leader stores the follower's extent (RAM-only, pinned while followers wait), and the follower restores it and prefills only its tail; a stalled leader (no progress for WW_PREFIX_SHARE_WINDOW_MS) releases its followers. GPU session G (2026-12-11, white-whale:79e7cbe): six concurrent cold 25.6k edits reach their slowest first token in 3.47 / 3.42 s instead of 12.33 / 12.40 s, 31,020 instead of 153,900 rows computed, counters exactly as designed (1 leader, 5 followers, 10 chunks, 0 fallbacks); every output hash equal to share-off (fixture 14/14, app 145/145, r82 digests); wave 1, C1, app and guards flat; Xid unchanged. Promoted to production. Not yet exercised on the GPU: dropping a superseded extent (forget_share_point).
link: ../../benchmarks/reports/session-g-20261211.md
-->
# Shared-prefix dedup for concurrent prompts (2026-12-10)

Branch `perf/shared-prefix-dedup` from `main` `bffeb47b`, merged into main as `c3a6c8e5`. CPU design, implementation and tests; GPU bracket ([plan](../../benchmarks/harness/plans/shared-prefix-bracket.md)) run as session G and promoted (section 8).

## 1. The gap

[BENCHMARKS.md, "Where vLLM still wins"](../../BENCHMARKS.md#where-vllm-still-wins), final comparison 2026-12-09:

| Six concurrent cold 25.6k edits (`tools/edit_scaling.py`, wave 0) | White Whale | vLLM |
|---|---:|---:|
| Slowest first token | 12.36 s | 2.67 s |
| Prompt tokens computed | ~153,750 (all six) | ~26,000 (332,800 of 358,750 phase tokens were prefix-cache hits) |

The fixture: each prompt is the same 700-function module (~25.5k tokens) followed by a short instruction that names a different function range (`prompt()` in `tools/edit_scaling.py`). The prompts are 25,625 tokens; the common prefix covers both full chunks at chunk 12,288 (`last_compute` = 24,576). This is the shape of a Codex/omp sub-agent fan-out (several sub-agents with the same system prompt and context) and of parallel tool-use fan-out.

## 2. Why White Whale prefills six copies today

| Mechanism | What it does | Why it does not help here |
|---|---|---|
| Admission restore (`start_request`, `restore_at`) | Restores the furthest snapshot present in the tier **at admission** | All six are admitted in one scheduler pass, before any of them has computed a chunk. The tier is never consulted again for a resident session. |
| Round-robin prompt order (`WW_PROMPT_ORDER` unset = `rr`, production) | Every prefilling session runs one chunk per step | Step 1 runs `[0, 12288)` six times, step 2 `[12288, 24576)` six times. All six finish together (~12.4 s). |
| `WW_PREFIX_WAIT_MS` (round 47; off in production) | Holds a new **job** out of the slots until an earlier "donor" request **completes** | Waits for the donor's whole response, not its prefill (round 47: 8.26 s vs 16.19 s, but the first-output release variant changed outputs). The donor must be a tool/short-budget request (`prefix_donor`), exactly one donor must match, nothing may be decoding, and the probe (`pending_shared_rows`) checks legacy points only. The 25.6k edits ask for 1,500 tokens and arrive together: no donor qualifies. |
| `WW_PREFIX_PENDING_PIN` | Pins a finished prompt's checkpoints | Only protects completed prompts' snapshots from eviction. |
| Round 46 observer (`WW_PREFIX_OVERLAP`) | Counts shareable pending rows at admission | Measurement only. Ordinary concurrent edits had 0 shareable rows; shared-reference launches had 98,304. |

So the answer to "wait window too short, match granularity, pinning, or completed snapshots only?": **all admission-time mechanisms see only completed snapshots, and nothing re-checks the tier between chunks.** Granularity is not the blocker (the tier keys every 64-token block; the six prompts match on both full chunks), and the wait is not too short (it is a whole-response wait at the scheduler, behind a donor filter the fixture does not pass).

## 3. The lever

`WW_PREFIX_SHARE=0|1` (default off, **boot-only**), `WW_PREFIX_SHARE_WINDOW_MS` (default 2000, 1..=60000), `WW_PREFIX_SHARE_MIN_TOKENS` (default: the prefill chunk; at least one chunk). Engine-side, in `Model::step_batch` (`src/model.rs`) with the pure planner in `src/prefix_share.rs`.

1. **Keys.** At admission a session on a share boot computes the tier keys of its prompt at every chunk multiple up to its `last_compute` (`PrefixCache::chunk_keys`: the same SHA-256 chain over identity, span and tokens that `restore_at` and `store` use). Two sessions share `S` rows when their first `S / chunk` keys are equal; `S` is capped at both prompts' `last_compute`, so every share point is a chunk multiple strictly below each prompt's end.
2. **Leader and follower (per step, `prefix_share::plan`).** Sessions are decided in (position, then earlier arrival) order, furthest first. For each prefilling session F at a chunk multiple, the leader is the matching session L with the largest shared extent `S ≥ max(MIN_TOKENS, F.pos + chunk)` that is ahead of F in that order and **not itself waiting** (a waiting session's position does not move). The order is strict, so the furthest session never waits and there is no cycle; a chain F → L → M resolves to M, which F matches at least as far as L matches M (review fix 5, test `a_chain_resolves_to_the_running_root_and_never_times_out`).
3. **Leader publication.** For every leader with waiting followers, the planner names their extents `S` (`Plan::publish`). Each extent above the leader's position is inserted into its store points (`insert_extents`, at most `POINTS_MAX = 4` pending per leader, largest first; an extent that is already one of its checkpoints costs nothing), so the chunk that ends at `S` is prepared exactly like a chunk ending at a checkpoint (decoder tail kept, DSpark observed). Only the extents are extra snapshots: followers restore once, at `S`, so intermediate chunk multiples are not stored (review fix 3; an earlier version stored every chunk multiple, ~18 GB through a 6 GiB tier for a 404k fan-out). Right after the chunk that reaches a store point the leader stores it (`share_store` → `store_prefill`, RAM-only for an inserted extent) instead of at the start of its next chunk. The asynchronous copy overlaps the step's remaining chunks and decode and is finished before the step returns (no copy crosses a step boundary, where a rotation could suspend the leader), so the snapshot is published at the start of the next step. **Churn bound**: a stored extent is dropped from the RAM tier (`superseded`, `PrefixCache::forget_share_point`, counter `dropped`) once a higher store point of the leader is stored and no waiting follower is pinned to it; the leader's own checkpoints are never dropped.
4. **Follower decision.** Let `P` = the highest chunk multiple in `(F.pos, S]` whose key is published (RAM or in flight) and that is a valid restore for F (section 4.3).
   - The leader still has points to publish in `(P, S]` and has made progress within the window: **wait** (an empty step, like the arrival-order deferral). No intermediate restore: F restores once, at the end.
   - The leader finished the shared extent (`P = S`), or stopped being a leader (cancelled, suspended, not ready, decoding): **restore** at `P` (if above `F.pos`) and prefill from there in the same step.
   - No leader progress for `WINDOW_MS` (the timer restarts whenever the leader's position advances): **fallback**: restore at `P` if any, then prefill; F never follows again in this prompt (no ping-pong).
5. **Pinning.** Each step the planner names, per waiting follower, the highest published point within its extent; the tier pins exactly those keys and their DSpark sidecars (`PrefixCache::set_share_pins`, a separate pin list that `remember` may not evict, capped at half the RAM tier) and unpins the rest. They are released when nobody waits.
6. **Counters.** `/metrics` `prefix_share` whenever `WW_PREFIX_SHARE` is set: `active`, `leaders`, `followers` (sessions, once each), `restores`, `chunks_shared`, `rows_saved` (restored position minus the follower's position before it), `waits_ms` (follower time spent in waiting steps), `fallbacks` (window expiries), `pinned`, `dropped` (superseded share entries dropped from RAM). Per restore: `prefix share restore tokens=X prompt=P rows_saved=R waited_ms=W[ fallback]`, next to the existing `prefix tier=ram tokens=` line.
7. **Accounting** (review fix 2). Rows a follower restores are restored rows, as at admission: the scheduler (`share_restores`, from `Session::share_restored`) moves the reported prefill baseline past them, so `/metrics` `prompt_tokens` and prefill tok/s count only computed rows, and adds them to `prefix_reused_tokens`, the row's `restored_prefix_tokens` and the response's cached tokens (`cache_read_input_tokens` / `cached_tokens` in the final usage; the Anthropic `message_start` event, sent at admission, still shows the admission restore only). The row's `prompt_tokens_done` is progress (processed positions), as for an admission restore; done minus restored is the computed part.
8. **The window** (`WW_PREFIX_SHARE_WINDOW_MS`) is the time **since the leader's position last moved**, not a cap on the total wait: a follower waits as long as its leader advances (one chunk per step in round robin; a 404k shared prefix is ~32 steps). It bounds a stalled leader (masked, backpressured but still in the step), not a slow one.

### Why boot-only

It requires an active prefix grid (boot-only: the `g1-` namespace) and adds per-session admission state (the chunk keys). A runtime flip would leave followers mid-wait and sessions without keys; the bracket uses cold boots anyway. The boot line prints `prefix share: on (...)` or `requested but inert: <reason>`.

### Inert configurations

Inert (boot line, `/metrics` `active=false`) when the grid is not active (`WW_PREFIX_GRID` off or inert: pipeline prefill, chunk ≤ 128, `WW_PROMPT_LANES=2`, decoder prune without bounded replay, `WW_FULL_TAIL_ROWS` below the max context with TP2 prefill), when the RAM tier is off (`WW_PREFIX_RAM_MIB=0`: the leader's share points are RAM-only), or when the chunk is not a multiple of 64.

## 4. The identity argument

Claim: on a share boot, every request's committed tokens equal those of the same request prefilled cold, given the grid argument ([prefix-grid note](prefix-grid-2026-12-09.md), section 4, GPU-validated in session D).

### 4.1 The follower

F restores at a chunk multiple `X ≤ F.last_compute`:

- `X < F.last_compute`: a grid point. Cold F ends a step at `X` (4.1 of the grid note); its next step is a full chunk (> 128 rows) and runs its own fresh decoder tail (4.2). Shape-dependent kernels see the same row counts (4.3). The DSpark sidecar is not read; F's window is rewritten by its step ending at `last_compute` (4.5). The same filter as `grid_candidates` drops a non-legacy `X` that would change the expert path (`full_path(len − X) ≠ full_path(len)`).
- `X = F.last_compute` (or another legacy checkpoint of F): a legacy restore, sidecar read as at admission. Cold F's step ending there keeps its decoder tail and observes 128 rows; so does the leader's, because `X` is one of the leader's store points (section 3, item 3).

### 4.2 The snapshot was produced with cold shapes

The leader's steps below `S` are `[k·c, (k+1)·c)`: it started at 0 or at a chunk-multiple restore, and adding a chunk multiple to its points does not change `prefill_rows` (all points up to `last_compute` are chunk multiples). Its prefix below `S` is token-identical to F's (equal keys). Any other snapshot F could restore at `X` is a grid-namespace snapshot (same argument as the grid note, 4.4).

### 4.3 The leader's own output

Adding `X < L.last_compute` to the leader's points changes two per-chunk decisions on the chunk ending at `X`: it keeps its decoder tail (`skip_replay_chunk` false) and it is DSpark-observed. Neither reaches the leader's output: its next step is a full chunk with a fresh decoder window (grid note 4.2), and the step ending at its `last_compute` rewrites the whole drafter window (4.5). Storing a snapshot reads the cache and changes nothing. Storing right after the chunk instead of before the next one stores the same state. An `X` equal to `L.last_compute` is already a checkpoint.

### 4.4 What is not covered

- Batch effects inside a step: unchanged in kind. A follower's tail runs in the same steps as other prompts' chunks and decoders, as cold prompts already do; round 47's first-output divergence was a wait that released the follower into a step with an active decoder and a different attention dispatch at later boundaries. Head-parallel attention is bit-exact with the gathered path (`WW_HEAD_PARALLEL_MIXED`, prompt-order note), and the GPU hash gate is still required.
- `usage`: share-restored rows are reported as cached in the final usage (section 3, item 7), but not in the Anthropic `message_start` event.

### 4.5 CPU model

`prefix_share::tests` simulate the engine with the real `checkpoints`, `prefill_rows` and `skip_replay_chunk`, a step-split-sensitive target state (every step's start and row count enter the hash), a decoder window that a step of ≤ 128 rows reads and a step that keeps its tail rewrites, and a 128-row drafter window. Every simulated request's final state and first token equal its cold run.

## 5. Expected effect

| Six 25.6k edits, chunk 12,288 | Today | Share |
|---|---:|---:|
| Step 1 | six × `[0, 12288)` | leader `[0, 12288)`, five wait |
| Step 2 | six × `[12288, 24576)` | leader `[12288, 24576)`, five wait |
| Step 3 | six tails of 1,049 rows | leader tail; five restores at 24,576 (RAM, ~50 MiB each) + five tails |
| Rows prefilled | 153,750 | 30,870 (−80 %) |
| Slowest first token (estimate) | 12.4 s (measured) | ~2.6–3.5 s: ~2.0 s for two chunks at ~12k tok/s, then six ~1k-row tails (~0.1–0.15 s each) and five RAM restores (~0.05–0.1 s each) in one round-robin step |

All six first tokens arrive at the end of step 3 (round robin finishes all tails in one step). vLLM's 2.7 s is in that range.

App fixture (`tools/app_build.py --clients 3`): every client is a distinct project (`variant()`: "the sessions share no prompt"), so share should not trigger (`followers` = 0) and the arm is a regression guard. Sub-agent fan-outs in real omp/Codex sessions share the system prompt, the tool definitions and often a long context; a fan-out of N whose common prefix spans `k` chunks saves `(N − 1) · k · chunk` rows.

## 6. Interactions

| Setting | Interaction |
|---|---|
| `WW_MAX_SEQS=6` (resident) | A waiting follower holds its slot, as it would while prefilling. Requests beyond six queue; when admitted they restore at admission from the published (and pinned) share points or the leader's checkpoints (grid candidates). |
| `WW_PROMPT_ORDER=arrival` | A waiting follower is not a prompt-order candidate (`prompt_candidates`), so the step's one chunk goes to its leader or another prompt, never to a follower that runs nothing (review fix 4; test `prefix_share_waiting_followers_are_not_prompt_order_candidates`). |
| `WW_PROMPT_LANES=2`, `WW_PIPELINE_PREFILL=1` | Inert (grid inert). |
| `WW_PREFIX_WAIT_MS` | Independent (scheduler-level, job held out of the slots until the donor completes). Leave it off with share on. |
| Prefill scratch / OOM recovery | Unchanged: the follower runs fewer and smaller chunks. A restore replaces the follower's (empty) cache; decoded rows upload lazily, so no second KV copy is held. |
| Rotation (`WW_SWAP_QUANTUM_STEPS`) | A waiting follower can be suspended like any slot; on resume it re-plans. |
| Not-ready leader (stream backpressure) | Not in the step's session list: followers stop waiting and restore what is published. |

### 6.1 If `perf/prefill-interleave` is ever merged

That branch (parked) slices a prompt chunk across decode steps (`InterleaveRun`). Two hazards for share:

- `share_restore` must refuse (treat as `Run`) a session with a paused `InterleaveRun`: replacing its cache mid-chunk would discard rows the next slice continues from.
- `share_store` (and the eager-store decision) may run only after a chunk's **final** slice: before it, the position and the cache are mid-chunk and the store point is not reached.
- The planner's leader position must be the committed position (chunk ends), not a slice position.

### 6.2 What the CPU tests cover and what only the GPU gate covers

- CPU, planner and fake engine (`src/prefix_share_tests.rs`): leader choice and order, chains, waits, windows, fallbacks, extents, the cap and superseded drops, pins, accounting of restored rows, and identity of every request's state, decoder window and drafter window against a cold run under the real `checkpoints` / `prefill_rows` / `skip_replay_chunk` / `grid_candidates` / `share_valid` rules.
- CPU, real `Session` paths (`src/model.rs` tests): `share_insert`, `share_store_due` (stores once, never for a finished session), `share_resumed` (position, reused rows, next point), and the arrival-order candidates.
- CPU, real tier (`src/prefix.rs` test): share pins and their cap; `forget_share_point` is exercised by the GPU run only.
- **GPU gate only**: `share_restore` itself (the tier decode, the lazy upload, the DSpark sidecar read), `share_store`'s asynchronous copy and its publication at the next step, `step_batch`'s ordering (pass, empty steps, the copy finish), the scheduler's accounting on a real stream, and the arithmetic identity of the restored state (the output hashes).

## 7. GPU plan

[`benchmarks/harness/plans/shared-prefix-bracket.md`](../../benchmarks/harness/plans/shared-prefix-bracket.md): seven cold boots (L S S L for the fixture, one S and one L for the app fixture, one S for the guards; ~65–75 min), each with a short unrelated warm-up request first, L1 against L2 as the determinism check, the six-prompt fixture (`tools/edit_scaling.py --clients 6 --waves 2 --vary 7`, the final comparison's `final25k` C6 phase), first token per request, wave totals and output hashes against the L boots; guards C1 404k, 25k C6/C1, the cold prime; the app fixture `--clients 3` for regression. Promotion per the net-benefit rule.

## 8. Measured (session G, 2026-12-11)

[Report](../../benchmarks/reports/session-g-20261211.md). Image `white-whale:79e7cbe`, seven cold boots, production
settings plus `WW_PREFIX_SHARE=0|1`.

| Six cold 25.6k edits, wave 0 | Share off (L1 / L2) | Share on (S1 / S2) | Section 5 estimate |
|---|---:|---:|---:|
| Slowest first token | 12.33 / 12.40 s | **3.47 / 3.42 s** | ~2.6–3.5 s |
| Rows computed (`prompt_tokens` delta) | 153,900 | **31,020** | 30,870 |
| Wave total | 23.2 s | 14.2 s | |
| Output hashes vs L1 (C6 and C1, both waves) | 14/14 | 14/14 | identical |

- **Counters** per S wave 0: `leaders` 1, `followers` 5, `restores` 5, `chunks_shared` 10, `rows_saved` 122,880,
  `fallbacks` 0, `pinned` 0 at the end. There are five `prefix share restore tokens=24576 ... waited_ms=979` lines,
  and none in wave 1 or C1. Each follower's final usage reports `cached_tokens` 24,576.
- **Section 6.2's GPU-only items held:**
  - `share_restore` (tier decode, lazy upload, sidecar);
  - `share_store`'s copy and publication;
  - `step_batch` ordering and the scheduler accounting;
  - output identity.

  They also held on the warm bracket's cold 25k prime: share fired there, and the r82 hashes were unchanged.
- **The churn bound was not exercised:**
  - In both fan-outs the follower extent was the leader's own `last_compute` checkpoint: 24,576 for the 25.6k edits,
    393,216 for a `six_streams.py --shared` 404k run.
  - So `insert_extents` added no snapshot, and `dropped` / `forget_share_point` stayed at 0.
  - The 404k shared run still shows the RAM bound: tier 6.33 of 6.44 GB, TTFT 36.6 s for all six against 180.9 s
    for the cold six-stream prime, 1,966,080 rows saved.
  - A fan-out whose common prefix ends below the prompts' last chunk is still to be run.
- **No regressions:** wave 1, C1, the app fixture (share inactive, 145/145 identical), planning at T = 1 and the
  r82 guards are flat. Xid unchanged.

