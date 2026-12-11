<!-- status: open
conclusion: Agent-turn TTFT on the ~40k planning set (WW T = 1: 0.90-1.19 s mean per run, 1.03 s over 125 requests; vLLM 0.21-0.22 s) is 70 % recomputed tail (mean 7,518 rows at 10.35k rows/s = 0.73 s) and ~0.2 s of a per-request "wide step" floor; restore itself is <= 25 ms. The tail exists because a restore is identical to cold only at a cold step end, and cold prefill runs [last_compute, last_prefix) as one step, so the previous request's last_prefix snapshot (already stored every request, ~87 MB) is never usable by the next, longer prompt. Recommended: turn-boundary tail steps (cold prefill also ends a step at earlier assistant starts in the last chunk, greedy minimum gap m = 1024; prefix-stable, no new stores, single-turn prompts unchanged): modelled 1.03 -> 0.57 s mean, tool continuations 1.07 -> 0.46 s; then a turn-end replay of the generated output (modelled 0.14 s). Finer fixed grid ranks third; end-of-request stores without a schedule change and partial-block restore are not identity-safe. Bracket plan: benchmarks/harness/plans/turn-ttft-bracket.md.
link: ../../benchmarks/harness/plans/turn-ttft-bracket.md
-->
# Agent-turn TTFT below the grid: where the 0.9-1.35 s go and how to restore past the last chunk (2026-12-11)

CPU-only design note (no build, no GPU), branch `design/turn-ttft` from `main` `1987e916`. Data: the White Whale
planning T = 1 runs of the think-style verification (`benchmarks/results/agents/think-style-verify-20261210/`
P1 P2 T1 T2, production settings, 125 requests) and the vLLM reference
(`benchmarks/results/agents/vllm-planning-20261211/`). Scripts used for the numbers are reproduced in section 6.

## 1. The gap

| Planning set, C1, T = 1, ~40k history | Mean TTFT | Computed prompt rows per request |
|---|---:|---:|
| vLLM (seed 20261210 / 1000, server-side TTFT sum / count) | 0.219 / 0.205 s | 441 / 287 (prefix-cache hit 99.1 % / 99.0 % of queried tokens) |
| White Whale P1 / P2 / T1 / T2 | 1.193 / 0.901 / 0.963 / 1.169 s | 9,252 / 6,210 / 6,566 / 9,094 |
| White Whale exact repeats (first request of a task, history restored to its last 64-token block) | 0.115 s (0.027-0.038 s at <= 10 rows) | 32 |

Exact repeats are 2-7x faster than vLLM's floor. The loss is entirely in requests that extend the previous one.

## 2. Measured decomposition (White Whale, 125 requests)

### 2.1 What the client sends between requests (`tools/app_build.py`, v2 defaults)

The next prompt is the previous prompt + the previous output (reasoning, text and tool calls are all sent back,
`reasoning_content`) + the new message.

| Request class | n | Mean / median / p90 TTFT s | Tail rows recomputed, mean / median / p90 | New tokens since the previous prompt, median (mean) | Previous output, median (mean) | New message + template, median |
|---|---:|---|---|---|---|---:|
| First of a task (history restore, `restore=last_prefix`) | 16 | 0.115 / 0.109 / 0.159 | 32 / 32 / 63 | — | — | — |
| +tool result (request > 0 in a turn) | 77 | **1.068** / 1.230 / 1.419 | 7,730 / 9,568 / 11,666 | 180 (682) | 150 (658) | 17 |
| +user turn (turn > 0, request 0) | 32 | **1.407** / 1.328 / 2.108 | 10,751 / 10,292 / 17,674 | 8,250 (5,592) | 8,192 (5,597) | 85 |
| All | 125 | 1.033 / 1.249 / 1.553 | 7,518 / 9,346 / 12,241 | 262 (2,124) | 224 (2,108) | 27 |

- Restore kinds: `last_compute` 97, `last_prefix` 16, grid 11, pow2 1. A +tool-result request adds a median **180**
  tokens, yet recomputes a median **9,568** rows: everything since the chunk multiple below it.
- The tail **accumulates** inside a chunk: P2 `plan-rust-async` requests 0.1 → 1.3 restore 36,864 every time and
  recompute 1,370 → 2,147 rows; P2 `plan-dashboard-spec` 1.0 → 2.2 recompute 9,274 → 11,678.
- Idle tool prefill never ran: 0 of 125 requests eligible (every session is above the 32,768 cap; most tool requests
  also generate < 512 tokens).
- 12 of 109 follow-on requests cross a chunk multiple (5 of 77 tool, 7 of 32 user).
- 3 of 32 user turns render **shorter** than the previous output (−291 to −1,786 tokens: length-stopped reasoning
  re-tokenised by the client), so generated ids are not always a prefix of the next prompt.

### 2.2 Where the seconds go

Engine `prefill tokens=N reused=R seconds=S` (from `Session::started`, after the restore) against the tail:

| Tail rows | n | Engine prefill s | Reading |
|---|---:|---|---|
| 3-10 | 6 | 0.027-0.038 | restore + one tiny step + first token |
| 28-63 | 10 | 0.061-0.131 | one small step (≤ 128 rows) |
| 264-538 | 5 | 0.275-0.339 | **a step > 128 rows costs ~0.2 s more** |
| ≥ 1,000 | 104 | fit: **0.316 s + 0.0966 ms/row** (10.35k rows/s at 37-65k context) | |

| Component of the 1.033 s mean | s | Source |
|---|---:|---|
| Tail rows, 7,518 × 0.0966 ms | **0.726** (70 %) | fit above |
| Wide-step floor (first step > 128 rows of a request), ~0.20 s × 87 % of requests | ~0.18 | 63 → 264 rows: +0.18 s |
| Small final step `[last_prefix, len)` + first-token sample | ~0.03-0.06 | 28-63-row rows |
| Outside engine prefill: HTTP, render, tokenise, admission, **restore** (`restore_at`: `land(true)`, tier lookup, `decode_target`), DSpark sidecar | median 9-15 ms, mean 17-40 ms (max 443 ms, likely `land(true)` on the previous request's in-flight async store) | client TTFT − engine seconds, all 125 rows |
| Extra full-chunk step on crossing requests | ~0.05 per crossing (~0.005 mean) | residual of the 3-step rows; matches the prefill profile's ~50 ms per chunk |

- **Restore cost is negligible.** A snapshot at 36,864-49,152 is 71-93 MB (section 2.3); a 3-row exact repeat
  completes in 27 ms end to end, so restore + sidecar ≤ ~25 ms.
- **Wide-step floor (~0.2 s), not attributed from this data.** Candidates, all per request: prompt buffers regrown
  after decode (`WW_PROMPT_BUFFER_RELEASE=1`: P2 released **4.9 GB per request** across tp_staging 1.86, dense 1.15,
  peer link 0.71, kernel scratch 0.69, cold scratch 0.45 GB; the next prompt re-allocates and evicts expert slots,
  `scratch recovery` lines), expert residency on the full-slot prompt path, the head-parallel split's setup (≤ 128-row
  chunks take the gathered path). The bracket isolates it (arm D).
- **Drafter warm-up and the first decode step are not in TTFT** (the first token is sampled from the prefill logits;
  the DSpark sidecar restore is inside the ≤ 25 ms).

### 2.3 Store and RAM facts (already paid today)

- Snapshot size (`attention_snapshot::payload_size`): owners 2/8/14 at ratio 2 and owner 20 at ratio 1, 584 B KV +
  132 B index per compressed row = **1,790 B per token** + 5.2 MB of 40 × 127 window rows (+ the 128-row DSpark
  sidecar). 1.79 MB per 1k tokens: 40k = 77 MB, 404k = 721 MB.
- Every request already stores its `last_prefix`: P2 made **36 async stores in 38 requests, 3.115 GB = 86.5 MB per
  store** (`prefix_store_async_bytes`); `last_compute` was usually present. These `last_prefix` snapshots serve only
  exact re-sends today.
- RAM tier 6,144 MiB (full: 6.40 GB), disk tier 65,536 MiB (68.5 GB). RAM is pageable `Bytes`, the async store
  stager holds two grow-only pinned slots.

### 2.4 vLLM's 0.21 s

- 287-441 computed rows per request (99 % hit): vLLM caches every full 64-token block **including the blocks its
  decode wrote**, so the next prompt reuses the previous output and recomputes only the new message plus < 64 tokens.
  Its TTFT is ~0.16-0.20 s of fixed per-request cost (scheduler, LMCache lookup, one chunked-prefill step) + ~0.02-0.05 s
  of rows; user turns after an 8,192-token output stay at 0.18-0.27 s, two outliers 0.56-0.61 s (re-rendered output not
  matching its blocks).
- vLLM does not promise restored = cold. White Whale does (section 3), so the decode-written KV of the output can
  never be reused as is: at best it is re-prefilled in cold shapes (option 2).

## 3. Why the tail is recomputed: the identity constraint

From the [prefix-grid note](prefix-grid-2026-12-09.md) §2/§4: a restore at X is output-identical only if X is a step
end of the new prompt's **cold** schedule and the snapshot was produced by those same steps (round 55: row-count
sensitive kernels). Cold prefill of a prompt P ends steps at the chunk multiples up to `last_compute`, then
`[last_compute, last_prefix)` as **one** step, then `[last_prefix, len)`.

For consecutive requests P_k → P_k+1 = P_k + O_k + M_k in the same chunk, P_k's stored `last_prefix` (= the position
of its generation prompt) lies strictly inside P_k+1's single step `[last_compute, last_prefix_k+1)`, so it is not
restorable; P_k+1 restores `last_compute`. Nothing about bytes, RAM or the paged layout forces this (snapshots exist
at any 64-token block): only the cold step schedule does.

The "same-block idle point" (grid idle replay storing at `last`) covers only a next prompt that ends in the **same
64-token block** (a tool result < 64 tokens with no new output), and only when idle prefill runs at all (session
≤ 32,768 tokens, ≥ 512 generated, ≥ 200 ms gap, not interrupted). None of the planning-set requests qualify.

## 4. Options, ranked

TTFT figures are modelled on the 125 measured requests with the section 2.2 fit (small tails 0.03 s + 1.5 ms/row,
128-1,000 rows ≥ 0.27 s). Measured today: 1.033 s mean (model 1.011).

### Rank 1: turn-boundary tail steps (`WW_PREFIX_TURN_STEPS`, proposed, boot-only)

**Lever.** In the region `(last_compute, last_prefix)`, cold prefill also ends a step at every **assistant start**
B = floor64(index of the token after `<｜Assistant｜>`), chosen greedily from `last_compute` with a minimum gap
`m` (`WW_PREFIX_TURN_MIN_ROWS`, default 1,024, range 128-12,288): clip at B if B − previous clip ≥ m. The clips join
`prefill_rows`' horizons (decoder tail kept, drafter observed) but are **not** store points beyond what already exists.

- **Why it reuses existing stores.** P_k's generation prompt is its last assistant start, so P_k's `last_prefix`
  = B_k, stored today at the end of P_k's step ending there. In P_k+1, B_k is a clip (when ≥ m after the previous
  clip), and the steps before it are the same greedy clips over the same tokens: P_k+1 restores B_k and recomputes
  only `O_k + M_k` (+ < 64).
- **Prefix-stable.** Whether B is a clip depends only on tokens ≤ B (and the fixed chunk multiple below), so every
  prompt sharing a prefix runs the same steps up to its last clip. A rule like "only the last boundary" is not
  prefix-stable (P_k would run `[lc, B_k-1)`, `[B_k-1, B_k)`, P_k+1 `[lc, B_k)`) and is excluded.
- **Single-turn prompts are unchanged:** their only assistant start is their own generation prompt at `last_prefix`
  (excluded: clips lie strictly below it). The C1 404k / 25k / prime prompts keep their r82 digests if they have no
  assistant start in their last chunk (the boot logs clips per prompt, so a changed digest is attributable).
- **Multi-turn prompts get new cold numerics** (more, smaller steps in the last chunk). The planning greedy
  reference `2bb91304ddcd` is therefore expected to change on a turn-step boot; flag off must reproduce it.

| m | Tool continuation mean / median TTFT | +user turn mean | All mean | Clips per prompt (mean / max) |
|---:|---|---:|---:|---|
| (today) | 1.068 / 1.230 measured | 1.407 | 1.033 | 0 |
| 0 | 0.420 / 0.338 | 1.056 | 0.539 | 2.58 / 8 |
| 512 | 0.449 / ~0.36 | 1.061 | 0.558 | 1.54 / 4 |
| **1,024** | **0.463 / ~0.37** | 1.073 | **0.570** | 1.27 / 3 |
| 2,048 | 0.506 / ~0.43 | 1.110 | 0.606 | 0.73 / 2 |

- **Cost:** cold prefill of a multi-turn last chunk runs up to `12,288 / m` extra steps (≤ 12 at m = 1,024; 1.3 on
  this fixture) at ~50 ms each: +0.07 s typical, ≤ +0.55 s worst case, paid on crossing requests, the first request
  after a restart and cold multi-turn re-sends. Restored requests run the same two steps as today.
- **RAM at six 400k sessions:** **+0** stores (the `last_prefix` stores exist). What changes is which snapshot
  matters: the newest `last_prefix` per session (721 MB) instead of `last_compute`. Six sessions × (newest
  `last_prefix` + `last_compute` fallback) = 8.7 GB > the 6 GiB RAM tier, as today; the overflow restores from the disk
  tier (721 MB at NVMe speed, ~0.1-0.2 s, still ≥ 5x cheaper than 12k recomputed rows at 404k). No RAM increase
  proposed; the OS reserve (32 GB) is untouched. Optional later: delta snapshots (below).
- **Identity:** as the grid argument (§4.1-4.5 of the grid note) with clips as extra cold step ends. (a) The cold
  schedule is a function of the token prefix (greedy clips). (b) Every clip is a horizon, so the step ending there
  keeps its decoder tail in producer and consumer (`skip_replay_chunk`); m ≥ 128 keeps every clip step > 128 rows or
  at its horizon. (c) The step ending at B_k observes ≥ min(n, 128) rows in both, so the DSpark sidecar at B_k is the
  cold window (read it, like a legacy point). (d) Expert path: production's `WW_FULL_TAIL_ROWS` = max context makes it
  restore-independent; inert in the grid's inert configurations. Not provable on the CPU: GPU arithmetic and
  scheduling, hence the bracket's three-way hash gate.
- **Namespaces:** a new snapshot class `g2-` ("chunk grid + turn-boundary tail steps v1, m"), m in the identity: a
  `g1-` `last_prefix` snapshot was produced by one `[lc, lp)` step and differs from the g2 state wherever clips exist.
  `WW_PREFIX_TURN_STEPS` requires an active grid. `WW_PREFIX_SHARE` is unaffected: share points are chunk multiples
  ≤ `last_compute`, clips lie above it; a follower's tail follows its own cold schedule. Keys stay identity + span +
  tokens (clips derive from tokens), so no new invalidation besides the namespace; `g1-` entries age out of the shared
  LRU (the same one-time cold refill as the grid's promotion).
- **Counters:** `prefix_grid.restores_turn`, `turn_rows_saved`, `turn_clips` (cold clips run); log
  `prefix grid restore=turn tokens=X prompt=P rows_saved=R`.

### Rank 2: turn-end replay of the generated output (with rank 1)

After a request finishes with EOS or tool calls (not a length stop: section 2.1's re-tokenisation), replay
`[B_k, E_k)` in cold shapes, E_k = floor64 of the position after the output, and store at E_k. Rank 1's boundary set
gains "position after EOS" so E_k is a clip of P_k+1. The decode-written KV is never reused: the replay recomputes it
with P_k+1's cold steps.

- **Modelled:** tool continuations **0.121 s**, user turns 0.209 s, all **0.138 s** (tail mean 47 rows), if the replay
  finishes before the next request: ~0.27 s + 0.1 ms/row, so a 0.5 s tool delay covers outputs up to ~2k tokens; user
  turns after 8k thinking need ~1.1 s of idle (real users take longer; the fixture sends them at once).
- **Cost:** one more snapshot per request (721 MB D2H + RAM at 404k, 87 MB at 45k), GPU time while other clients
  decode: the session F effect (the other client's C2 p95 0.31 → 1.16 s at idle cap 65,536). Needs its own caps
  (rows ≤ 4,096, any context length, no other session prefilling, interruptible between steps only) and the p95 guard.
- Build only after rank 1 passes; it replaces today's idle tool prefill for long sessions, not its cap.

### Rank 3: finer fixed grid in the last chunk

Cold prefill ends a step at every multiple of g in `(last_compute, last_prefix)`; restore at the previous prompt's
last g multiple.

| g | Tool mean | User mean | All mean |
|---:|---:|---:|---:|
| 512 | 0.462 | 1.069 | 0.568 |
| 1,024 | 0.486 | 1.086 | 0.587 |
| 2,048 | 0.539 | 1.126 | 0.630 |
| 4,096 | 0.611 | 1.194 | 0.692 |

Same RAM and identity story as rank 1, but every prompt with a tail > g changes numerics (r82 digests change), and
every cold tail pays `tail / g` extra steps, multi-turn or not. Fallback only if assistant-start detection proves
fragile (e.g. a chat template whose history rendering does not reproduce the generation prompt).

### Rejected

- **Store a snapshot at the end of every request, no schedule change** (vLLM-like). P_k+1's cold step spans the
  stored point: round 55's row-count difference. Not identity-safe; also it is what `last_prefix` stores already do.
- **Partial-block restore** (restore the last block, recompute only the rows after the divergence). The layout allows
  it (no paged-block constraint; windows and compressed rows are position-exact), but rows `[lc, X)` would come from a
  step of a different row count than cold's `[lc, lp)` (cuBLASLt/MXFP8 tile choice, MoE grouping and split-K,
  indexer tiles, round 55's compressor projections). Identity would need batch-invariant prefill kernels across MoE,
  indexer and dense paths: far more work than ~0.5 s per request justifies.
- **Raise `WW_IDLE_TOOL_PREFILL_MAX_TOKENS`:** rejected in session F (Σ TTFT +2.3 %, other client's p95 +274 %), and
  the grid idle replay only stores at chunk multiples and the same block.

### Companion levers (independent)

- **Wide-step floor (~0.2 s per request).** After rank 1 it is ~55 % of a tool continuation's TTFT. Diagnose first
  (bracket arm D: `WW_PROMPT_BUFFER_RELEASE=0`, plus `WW_STEP_TIMING=1` / `WW_TIMING_RESTORES=1`). If the buffer
  regrowth is the cause, a release floor sized to the tail chunk (`WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB`) is the lever.
- **Delta snapshots** (a `last_prefix` stored as rows above its `last_compute` parent + the 5.2 MB window: ≤ 27 MB
  instead of 721 MB at 404k). Cuts store D2H and RAM churn for long sessions; needs a parent pin and a new file magic.
  Only worth building if the bracket's 400k guard shows disk restores or store-copy contention.

## 5. Recommendation and kill rule

- **Build rank 1** (`WW_PREFIX_TURN_STEPS=1`, m = 1,024; arms m = 1,024 and 512) and measure the floor diagnostic in
  the same session ([bracket plan](../../benchmarks/harness/plans/turn-ttft-bracket.md)). Expected: planning T = 1 mean
  TTFT 1.03 → ~0.57 s, tool continuations 1.07 → ~0.46 s, user turns after long outputs ~1.07 s (unchanged until
  rank 2), RAM +0, stores +0, cold multi-turn tails +0.07 s typical.
- **Then rank 2** if rank 1 passes (expected all-class ~0.14 s when the replay fits the gap), gated on the other
  client's p95.
- **Kill rank 1** if any of: a restored request differs from its cold re-send on the same turn-step boot; flag off
  does not reproduce `2bb91304ddcd` per task; a fresh C3 client differs from its solo run; a zero-clip guard prompt
  (prime / C1 404k / 25k) changes its r82 digest; planning T = 1 mean TTFT falls by < 0.3 s on either seed base, or the
  tool-continuation median stays > 0.5 s; cold re-sends of multi-turn prompts rise by > 0.3 s; Σ TTFT of the default
  set rises, or the other client's C2 p95 exceeds 0.34 s (session F's 0.31 + 10 %); C1/C6 tok/s outside ±8 %; any Xid.
- **Kill the line of work** if rank 1 passes identity but the measured tool-continuation TTFT stays ≥ 0.45 s because
  the wide-step floor does not move (then the next lever is the floor, not more restore points).

## 6. Reproducing the numbers

Per-request rows: `rows[]` of each task record in the `*.jsonl` (`prompt_tokens`, `restored`, `ttft_s`,
`output_tokens`, `prefix_grid`, `idle_eligible`); engine lines `prefill tokens=N reused=R seconds=S` in
`*.engine.log`; `/metrics` before/after in `*.m0.json` / `*.m1.json` (`prefix_store_async_bytes`,
`prompt_buffer_release.released_bytes`). The what-ifs replay each task's request chain: rank 1 with clips at earlier
requests' `last_prefix` (B_j = floor64(prompt_j − 1)) greedy from `last_compute`, a clip usable once an earlier
request stored it; rank 2 with E_k = floor64(prompt_k + output_k); rank 3 with floor_g(prompt_k − 1) when ≥ the new
`last_compute`. The history's own assistant starts (more clips on first requests) are not modelled; they only affect
cold tails.
