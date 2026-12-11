<!-- status: record
conclusion: GO-with-changes for building option 1 (WW_PREFIX_TURN_STEPS). The core claim holds: B_k = the previous request's last_prefix is a cold step end only if cold prefill clips there, and identical step tuples give identical attention paths. Every measured number in the note's sections 1-2 reproduces, and the rank 1 model reproduces within 0.01 s. Before GPU time, fix the spec in three places. (1) The idle tool replay must run the same clips (today it would break identity, or silently stop, in sessions of 32,768 tokens or fewer). (2) "Horizon but not a store" needs its own list, because every horizon, store, share and pin decision reads session.points today. (3) Greedy hash gates cannot see the drafter window, so add a seeded check. Arm D's premise is contradicted by the existing logs, so replace it with WW_PREFILL_TIMING=1. The rank 2 projections ignore the note's own length-stop exclusion: all-class 0.37 s instead of 0.14 s.
link: turn-ttft-sub-grid-2026-12-11.md
-->
# Review: agent-turn TTFT below the grid (2026-12-11)

Independent CPU-only review of `docs/notes/turn-ttft-sub-grid-2026-12-11.md` and
`benchmarks/harness/plans/turn-ttft-bracket.md` at `b320097e`, checked against:

- the code: `src/model.rs`, `src/prefix.rs`, `src/attention.rs`, `src/chat.rs`, `src/prompt_release.rs`, `src/runtime.rs`;
- the notes the design relies on: the prefix-grid note, the ledger rounds 53-55, the dedup note, the head-parallel-mixed
  report and the prompt-buffer-release note;
- the raw data: `think-style-verify-20261210/` and `vllm-planning-20261211/`.

No build, no GPU. Line numbers refer to `b320097e`.

**Verdict: GO-with-changes.** Build option 1 once the spec covers H1, H2 and M1 below, and run the bracket with arm D
replaced (M2) and the kill rule given a paired or mechanistic co-criterion (M3).

## Findings by severity

### H1 (High): idle tool prefill is not specified under turn steps (identity break or silent loss)

- **Where:** `idle_tool_step` replaces the session's points with `idle_grid_checkpoints(w.pos, last, chunk)`
  (`src/model.rs:1749-1756`). That function returns the chunk multiples in `(start, last]` plus `last`, and returns
  nothing when `start` is not a chunk multiple (`src/model.rs:252-265`).
- **The replay:** it covers P_k + O_k. That range contains B_k (P_k's own generation prompt) and any earlier
  assistant starts above `last_compute`, yet the replay runs `[lc, last)` as one step.
- **Cold P_k+1 under g2:** clips at those starts, so its schedule is `[lc, c1) … [B_k, lp)`. A restore of the idle
  snapshot at `last` (the same-block case, grid note §4.4) is therefore **not identical to cold**. This is exactly
  round 55.
- **If the clips are added to `start_request`'s candidates:**
  - the idle admission (`start_request(ids, 3, 0.)`, `src/model.rs:1743`) restores at B_k instead;
  - `idle_grid_checkpoints` then returns empty, because B_k is not a chunk multiple;
  - so short sessions (≤ 32,768 tokens, ≥ 512 generated) silently lose today's same-block idle restore.
- **Why the bracket misses it:** the note's §3 says idle never runs on the planning fixture (verified: 0 of 125
  eligible), so no arm covers either outcome.
- **Fix (spec):**
  - Idle replay horizons on g2 = the clips of the replayed ids ∪ chunk multiples ∪ `last`.
  - Allow a clip as the replay start.
  - Add a CPU test: an idle replay's step tuples equal cold P_k+1's up to `last`.
- **Fix (bracket):** add a short-session arm on B. Planning with `--history 8000`, outputs ≥ 512 tokens and tool
  delay ≥ 0.5 s, so that `idle_eligible` is true. Re-send one idle-restored request cold (gate 2 style).

### H2 (High): "clips are horizons but not store points" has no carrier in the code

`session.points` is the single list behind every one of these decisions:

| Decision | Code |
|---|---|
| Horizon | `src/model.rs:2623-2627` |
| `prefill_rows` clip | `2628-2629` |
| `skip_replay` / `observe` | `2644-2647` |
| Store | `2616-2620` |
| Share extents (`insert_extents`, `superseded`, `share_store_due`) | `2353`, `2412-2423` |
| Pin targets | `2430`, `289-308` |

Consequences:

- **Clips inserted into `points`:** each becomes a store. That is +86.5 MB at 40k and +721 MB at 404k per clip, which
  contradicts "+0 stores". It also makes `superseded` drop share extents earlier.
- **Clips kept off `points`:** they are not horizons. Then `skip_replay_chunk` skips the decoder tail at B_k and
  P_k+1's state at B_k differs from P_k's stored snapshot.
- **Spec needed:** a separate `horizons` list (points ∪ clips), used for `point`/`horizon` in `prefill_prepare`.
  `store_prefill` keeps firing only on `points`.
- **Sidecar trap in the same place:** `start_request` skips the DSpark sidecar read for any restore point not in
  `points` (`grid_only`, `src/model.rs:1617-1619`).
  - That is right for grid points (the `last_compute` step rewrites the window) and wrong for a clip above
    `last_compute`.
  - After a restore at B_k, a short tool result observes < 128 rows before the first proposal (e.g. 100 tokens:
    `[B_k, B_k+64)` then 36 rows). The window then still holds 28 rows from before B_k, which only the sidecar
    supplies.
  - The note's identity point (c) says "read it, like a legacy point". The implementation must add clips to that
    check explicitly.

### M1 (Medium): the identity gates are blind to the drafter window

- Gates 1-4 compare **greedy** hashes.
- With greedy verification, DSpark proposals do not change the output, so a wrong sidecar (H2) passes every gate. It
  shows only as lower acceptance, or as different text at T = 1 with `WW_SPEC_SAMPLING`, where proposals consume the
  seeded stream.
- **Add to gate 2:**
  - re-send one K prompt at T = 1 with a fixed `seed` on the restored and the cold boot (sha must match);
  - compare per-request `tokens_per_step` / batch steps between B's restored run and K's cold re-send for the greedy
    prompts.

### M2 (Medium): the wide-step floor attribution is contradicted by the existing logs; arm D tests the wrong thing

Recomputed from the four engine logs (releases logged between consecutive `prefill tokens=` lines):

| Tail rows | Engine s | GiB released since the previous prompt | Expert slots evicted |
|---:|---:|---:|---:|
| 264 | 0.275 | 7.4 | 0 |
| 347 | 0.302 | **0.0** | 0 |
| 453 | 0.311 | 7.6 | 0 |
| 470 | 0.333 | 7.4 | 0 |
| 538 | 0.339 | **0.0** | 0 |

- The floor is the same with and without a preceding release.
- Among the ≥ 1,000-row tails, residuals from the note's fit are **lower** after ≥ 3 GiB released (n = 67, mean
  −0.019 s) than after < 3 GiB (n = 37, +0.034 s).
- Requests with `scratch recovery … evicted N>0` slots show +0.055 s (n = 20) against −0.014 s (n = 84). That is real,
  but it is a fraction of the ~0.2 s floor.
- The prompt-buffer-release note itself estimated 5-15 ms of engine time per turn
  (`docs/notes/prompt-buffer-release-2026-12-06.md:263-268`).
- **"4.9 GB per request"** is per *releasing pass*: P2 released 146.1 GB in 30 releasing passes (4.87 GB each) over
  38 requests, so 3.85 GB per request.
- `WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB` **already exists** (`src/prompt_release.rs:21-23`, `57-75`, default 128,
  boot-only). The note's §4 presents it as a lever to open. `WW_PROMPT_BUFFER_RELEASE_IDLE_STEPS` exists too.
- **Cheaper and more informative diagnostic:** add `WW_PREFILL_TIMING=1` (boot-only, `src/runtime.rs:750-842`) to
  arms L and B.
  - It prints a per-chunk host split with exactly the candidates: `upload_malloc`, `upload_evict`, `stage_wait`,
    `acq_miss`, `cold_hits`, `cap_reclaim`, `head_parallel_layers`, `attention`, `moe`, `gap_ms`
    (`src/runtime.rs:755-792`, `921-933`).
  - It needs no extra boot.
  - It attributes the 0.27-0.34 s steps of 128-1,000 rows directly.
- Drop arm D, or keep it only if the phase split points at `upload_malloc`/`cap_*`.
- The stronger a-priori suspect is the > 128-row expert path (staging/uploads for a wide step), since the ≤ 128-row
  steps right after the same releases are cheap (28-63 rows: 0.06-0.13 s).

### M3 (Medium): the TTFT kill rule compares unpaired means whose run-to-run spread is near the bar

- T = 1 runs on L and B produce different text, so request mixes differ.
- Today's means vary by 0.23-0.29 s across runs from text alone: P1 1.193 vs T1 0.963 on the same seed base; P2 0.901
  vs T2 1.169. The bar is 0.30 s and the projected gain 0.46 s.
- **Keep the bar, but add co-criteria that do not depend on the mix:**
  - tool-continuation recomputed rows (prompt − restored): median ≤ 1,000 on both seed bases (today 9,568);
  - `restores_turn` ≥ 80 % of tool continuations whose previous request stored its `last_prefix`;
  - engine prefill seconds of tool continuations against the §2.2 fit (should sit on the < 1,000-row branch).
- **Better still: a paired TTFT.** Re-send B's recorded request chains in order (prompt ids from the transcripts,
  open-loop, the same tool delays) on L and on B. Same prompts, same order, so the TTFT difference is engine-only.
  `prefix_grid.py` already re-sends recorded prompts.

### M4 (Medium): rank 2 projections contradict the note's own length-stop exclusion

- Previous finish per follow-on request:
  - tool continuations: 77 after `tool_calls`;
  - user turns: **21 after `length`**, 10 after `tool_calls`, 1 after `stop`.
- The note's "user turns 0.209 s, all 0.138 s" therefore assumes length-stopped outputs are replayed, which the note
  excludes.
- My re-model with the exclusion (E_k = floor64(prompt_k + output_k), clips at E_k exempt from m, the §2.2 cost
  model): tool **0.165 / 0.129** (mean / median), user **~1.01**, all **~0.37 s**.
- With m = 1,024 applied to E_k as well, E_k (median 150 rows above B_k) is almost never a clip. Rank 2 therefore
  needs EOS ends exempt from m. That is prefix-stable, because EOS positions are token-defined, but it adds one cold
  step per assistant turn in the last chunk. Rank 2 is not being built now; correct the numbers before it is ranked.

### M5 (Medium): the extra-step cost is about 2x the note's ~0.05 s

- The 12 crossing requests (one extra full step each) have fit residuals of mean **+0.096 s** (−0.042 to +0.263).
- Cold multi-turn cost at m = 1,024:
  - **+0.13-0.15 s** typical (1.3-1.5 clips);
  - up to ~1.2 s worst case (12 clips);
  - the history's own assistant starts in the last chunk are not modelled (note §6), so cold first requests may clip
    more.
- The K vs KL bar (+0.3 s) is reachable but not safe. Log `prefix turn clips=N` per K prompt and report the cost per
  clip.

### L1 (Low): the round 55 rule is stated correctly, but name both locks

- **Rule:** "restore at X is identical only if X is a cold step end of the new prompt and the snapshot came from the
  same steps". It matches the grid note §2 and ledger round 55 (`benchmarks/experiment-ledger.md:1120`).
- **Why B_k is never restored today:** the admission path never asks for it. `checkpoints` / `restore_points` /
  `grid_candidates` list only P_k+1's own powers of two, `last_compute`, `last_prefix` and chunk multiples
  ≤ `last_compute` (`src/model.rs:141-163`, `181-197`, `203-210`; used at `1583-1590`).
- **Not the obstacle:**
  - The key: identity + span + tokens[..pos] (`src/prefix.rs:755-786`), so P_k's `last_prefix` key is reachable from
    P_k+1's ids.
  - The namespace: `g1-` is the same on both requests.
- **Why listing B_k would be wrong:** round 55, plus the decoder tail. In P_k+1's single step `[lc, lp)`, rows near B_k
  get no decoder tail (`skip_replay_chunk`, `src/model.rs:135-137`).
- **Missing citation:** rounds 53/54 are the measured upside of the unsafe version of this exact idea: median returning
  TTFT 1.277 → 0.716 s, tool calls changed on 5 of 14 requests. The note should cite them; they corroborate the 0.46 s
  projection.

### L2 (Low): the definition of the assistant start should rest on a stated invariant

- B = floor64(index of the token after `<｜Assistant｜>`) equals P_k's `last_prefix` = floor64(len_k − 1) because the
  generation prompt ends in exactly one control token after `<｜Assistant｜>`: `<think>` or `</think>`
  (`src/chat.rs:819-824`). Unit-test it for both renderings and for every think style.
- **Non-tool chats:** `keep` drops the reasoning of turns before the last user message (`src/chat.rs:727`, `747`).
  - P_k+1 renders `</think>` where P_k had `<think>`. The mismatch sits at len_k − 1 ≥ B_k, so it is harmless.
  - The next user turn, however, re-renders earlier assistant turns without reasoning, so the prefix diverges further
    back. Rank 1 gains nothing there. Agents with tools (`keep_all`) are unaffected; say so in the note.

### L3 (Low): Q2 (head-parallel split vs gathered path) is sound, but argue it explicitly and test the full tuple

What the split-path gate reads (`src/attention.rs:3579-3587`):

- `batch > 128`, `spans.len() == 1` and `replay_window.is_none()`: per step;
- `decoders_active`: neutralised by `WW_HEAD_PARALLEL_MIXED=1`;
- `head_parallel_ready`: static, from the weight layout and `verification` (`src/runtime.rs:4057-4075`).

Placing the boundary in the same spot is not enough. The guarantee needs the same (pos, n, horizon) tuples, which
also fixes `skip_decoder`, `observe` and the replay window:

- The restored and cold runs execute identical tuples after B_k.
- The steps of ≤ 128 rows (the clip step at exactly m = 128, `[B_k, lp)` for short tool results, `[lp, len)`) occur in
  both, so both take the gathered path.

Two corrections:

- The note's "m ≥ 128 keeps every clip step > 128 rows" is off by one: m = 128 gives a 128-row step, which takes the
  gathered path. That is harmless for identity.
- The grid's step test compares step ends only (`src/model.rs:3539-3555`); only the drafter test simulates
  `skip_replay`/`observe` (`src/model.rs:3683-3686`). The turn-step test should compare `(n, skip_decoder, observe, replay_window present)` per step. A wrong horizon (H2) keeps the row counts and
  changes `skip_decoder`.

### L4 (Low): smaller spec gaps

- **Expert path:** clips must pass `grid_candidates`' `full_path(prompt − at) == full_path(prompt)` filter
  (`src/model.rs:203-210`). It only bites at prompt = max context, but it is the same argument as grid note §4.3.
- **`WW_PREFIX_PENDING_PIN`:** not in `production.env`. If enabled, B_k is pinned as `PinKind::Final`, which is
  dropped first at the cap (`src/model.rs:289-308`). Under turn steps the newest `last_prefix` is the valuable one, so
  re-rank it.
- **`WW_PREFIX_SHARE`:** no conflict if clips live in a separate horizon list (H2). Share extents are chunk multiples
  ≤ `last_compute`, clips lie above. The `dropped` path (`superseded`) is unaffected unless clips become store points.
- **Session F guard:** rank 1 adds no idle or background GPU work. The other client's p95 can move only through longer
  cold tails (M5), so keeping the guard is right.

### L5 (Low): bracket plan logistics

- **Time:** the listed step minutes sum to ~243 min before ~15 cold boots (×1.5 min) and the production restore, so
  ~4.6-5 h, not 4 h. B5 and the default-set Lg are the natural cuts.
- **K/KL boots:** six cold boots are needed only if the three picks share a prefix ≥ 12,288 tokens (the first
  checkpoint). Picking one prompt per task, with different histories, allows one K boot and one KL boot. Gate 2
  already requires `restored=0`, which verifies it.
- **What is right:** two seed bases, one waiter, < 10 min per command, the L-first order.
- **Identity gate split, correct as written:**
  - flag off must reproduce `2bb91304ddcd` per task (L, gate 1);
  - flag on gets a new reference (gate 3);
  - restored = cold is checked per selected request (gate 2);
  - zero-clip guards keep the r82 digests (gate 5).
  - Add M1's seeded re-send and H1's short-session re-send.
- **Missing case:** the fallback restore at an earlier clip, when the newest `last_prefix` is evicted or its gap is
  < m. The default set at C2 should produce some; record `restore=turn` positions ≠ the previous `last_prefix` and
  include one such request in the K picks.

### L6 (Low): the rejected options are correctly rejected

- **Partial-block restore:** the obstacle is numerics, not layout.
  - Snapshots decode at any 64-token block (today's `last_prefix`, which can fall mid-compression-group, restores
    exactly).
  - Rows `[lc, X)` in the cold prompt come from a step of a different row count. That is round 55 (BF16 compressor
    projections, 1,600 vs 1,792 rows) plus the tile/split-K choices.
  - Rejected for the right reason.
- **Option 2 (re-prefill the output):** the D2H/RAM cost (721 MB per request at 404k) and the session F p95 risk are
  costed correctly. Only the TTFT projection is wrong (M4).

## Recomputed numbers

Method: per-request rows from `{P1,P2,T1,T2}.jsonl`, matched 1:1 (125/125, asserted on prompt and reused tokens) to
`prefill tokens=N reused=R seconds=S` in `*.engine.log`; least-squares fit on tails ≥ 1,000 rows; cost model as note
§4; client-minus-engine overhead added as its median (9 ms).

| Quantity | Note | Recomputed |
|---|---|---|
| Mean TTFT P1 / P2 / T1 / T2 / all | 1.193 / 0.901 / 0.963 / 1.169 / 1.033 | same |
| Tail rows, mean / median / p90 (all) | 7,518 / 9,346 / 12,241 | same |
| Tool / user / first TTFT (mean) | 1.068 / 1.407 / 0.115 | same |
| Fit (n = 104) | 0.316 s + 0.0966 ms/row | 0.316 s + 0.0966 ms/row (10,351 rows/s), residual sd 0.071 s |
| Tail share of mean | 0.726 s (70 %) | 0.726 s (72 % of the 1.008 s mean engine time, 70 % of the client TTFT) |
| Client − engine | median 9-15, mean 17-40, max 443 ms | median 9.0, mean 24.4, max 443.3 ms |
| Restore kinds | lc 97, lp 16, grid 11, pow2 1 | same; 12 of 125 restores came from disk |
| Crossing requests | 12 (5 tool, 7 user) | same; extra-step residual +0.096 s (M5) |
| Shorter user renders | 3 of 32 | 3 |
| Async store bytes P2 | 3.115 GB, 86.5 MB per store | 3.115 GB (36 async stores) |
| Released per request (P2) | 4.9 GB | 4.87 GB per releasing pass, **3.85 GB per request** |
| Rank 1, m = 1,024: tool mean / median, all | 0.463 / ~0.37, 0.570 | **0.472 / 0.377, 0.579** |
| Rank 1, m = 512 | 0.449, 0.558 | 0.458, 0.567 |
| Rank 1, m = 2,048 | 0.506, 0.606 | 0.515, 0.614 |
| Rank 1, mean tail rows (m = 1,024) | n/a | 2,999 (from 7,518) |
| Rank 2 (length stops excluded) | tool 0.121, user 0.209, all 0.138 | **tool 0.165, user ~1.01, all ~0.37** |
| vLLM computed rows per request | 441 / 287 | 441 (12,781 / 29) / 287 (8,329 / 29) |
| vLLM hit rate | 99.1 / 99.0 % | 99.09 / **99.41 %** |
| vLLM server TTFT | 0.219 / 0.205 s | 0.2185 / 0.2047 s |

Notes on the table:

- Rank 1 differs by +0.009 s from the note's figures. A different small-tail interpolation of 128-1,000 rows, using
  the measured points (0.215 s + 0.225 ms/row), gives tool 0.443 / 0.345 and all 0.559 at m = 1,024. The projection is
  robust to that choice.
- vLLM's means are carried by 2-3 requests that computed > 2k rows: 27 of 29 requests in the s20261210 delta computed
  ≤ 500 rows. Its median is ~100-200 rows.

**Question 4 (where the boundary should sit).** P_k+1 = P_k + render(O_k) + M_k. The token-identical prefix is all of
P_k (through `<｜Assistant｜><think>`) plus the re-rendered output. Measured, `P_k+1 − (P_k + out_k)`:

| Follow-on request | Median | Range |
|---|---:|---|
| Tool continuation | 17 | 10 to 120 |
| User turn | 85 | −1,786 to 116 |

- Of that prefix, only `[0, len_k)` was **prefilled**; O_k's KV was decode-written. B_k = floor64(len_k − 1) is
  therefore the furthest identity-safe point without a replay, and option 1 places the boundary correctly.
- The "end of the previous response / start of the new tool or user message" boundary is E_k. It needs O_k
  re-prefilled in cold shapes: that is rank 2, modelled above at a tail of median ~60 rows (tool) and TTFT
  0.165 / 0.129 s.

## Concrete corrections

**To the note:**

- §2.2 and §4 Companion:
  - "4.9 GB per request" → "4.87 GB per releasing pass (30 in 38 requests; 3.85 GB per request)";
  - add that the 128-1,000-row floor is unchanged without a preceding release (table in M2);
  - `WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB` exists; it is not a new lever.
- §2.2 "~0.05 per crossing" → "+0.096 s mean (n = 12)"; §4 rank 1 cost → "+0.13-0.15 s typical, ≤ ~1.2 s".
- §2.4: s1000 hit rate 99.4 %; add that the medians are ~100-200 rows.
- §3: say the lookup never lists B_k (`restore_points`) and that the key and namespace are not the obstacle; cite
  rounds 53/54.
- §4 rank 1:
  - specify the separate horizon list (H2), the sidecar read at clip restores (H2), the idle replay schedule (H1) and
    the `full_path` filter (L4);
  - change "(b) m ≥ 128 keeps every clip step > 128 rows" to "≥ 128 rows; every clip step ends at a horizon".
- §4 rank 2: restate the projection with length stops excluded (M4) and specify the EOS-end clip exemption from m.

**To the plan:**

- §0: CPU tests compare the full step tuples (L3) and cover the idle replay (H1).
- §1:
  - replace D with `WW_PREFILL_TIMING=1` on L and B (M2);
  - add the short-session idle arm (H1);
  - merge K1-K3 / KL1-KL3 into one boot each when the picks share < 12,288 tokens (L5).
- §3: add the seeded T = 1 re-send and the `tokens_per_step` comparison to gate 2 (M1); include one fallback-restore
  request (L5).
- §6: add the mechanistic co-criteria, plus a paired chain re-send for TTFT (M3).
- Header: budget ~4.6-5 h.
