<!-- status: measured
conclusion: What limits tokens per step; led to the r76 gate policy; tree speculation and a drafter retrain not recommended.
link: ../../benchmarks/experiment-ledger.md#open-items-2026-12-09
-->
# Speculation acceptance study: what limits tokens per step, and what could raise it (2026-12-07)

CPU-only design study. No GPU, container or harness was used. Everything below comes from data already in the repo
(R3-1, R3-4a, r71/r72 raw results, the November ledger rows, the drafter code) and the pack's `config.json`. Branch
`docs/speculation-acceptance-study` from `main` `0e0e82a` (production r71: `ds4-flash-rs:tp2-r71-20261206`).

Production today: C1 404k **23.03 ms/step at 6.35 committed tokens per step = 275 tok/s**; C6 404k forward 53.6 ms with
~5.45 sessions; drafter `WW_DRAFTER=code`, `WW_SPEC_K=7`, `WW_SPEC_K_SOLO=9`, confidence gate 0.4 (+0.1 when batched).
At C1, +0.5 tokens/step is worth +7.9 %.

## 0. Summary

> **Stage 0 result (r74, 2026-12-07): GO, conditional on the row-cost model** ([report](../../benchmarks/reports/r74-trace-scorer-alloc-20261207.md)).
> - Threshold-0 trace boot, hashes = production. First miss: C1 7.6 %, C6 9.7 %, 25k 19.0 %, so 3b2 (head re-tune) is not supported. P(miss | previous miss) is 22–28 %.
> - Replay with the row cost calibrated against r73 (C1 1.24 / C6 1.51 / 25k 1.33 ms per row): `survival:0.25/fixed:0.5` predicts C1 +2.65 %, C6 +0.27 %, 25k +0.01 %. At the default 1.0 ms per row the best is +1.47 %.
> - Stage 1: a solo survival flag.

- **The "MTP drafter" already runs.** The pack declares `num_nextn_predict_layers: 3` with DSpark parameters
  (`dspark_block_size 5`, `dspark_markov_rank 256`, `dspark_n_routed_experts 128`, `dspark_num_experts_per_tok 3`,
  `dspark_target_layer_ids [37, 38, 39]`, `dspark_noise_token_id 128799`; `/mnt/models/dsv41-flash-exl3/config.json`,
  `text_config`). Its 4,705 `mtp.*` tensors (shards 44–46: `mtp.{0,1,2}` layers, `mtp.2.markov_head`,
  `mtp.2.confidence_head`) are the engine's learned drafter. `WW_DRAFTER=code` overlays `drafter-code-k7/`, a fine-tune of
  the same three layers (`src/runtime.rs:1351-1355`, `Weights::overlay_mtp` `src/weights.rs:132`). The production
  "code drafter" is not a lookup/Markov table. It is the checkpoint's neural MTP head: three MTP layers on noise-seeded
  rows (`src/draft.rs:1-2, 120-154`), a rank-256 Markov head that conditions each token on the previous one, and a
  learned confidence head that truncates the chain (`src/confidence.rs:382-393`). The prompt/output lookup
  (`src/prompt_lookup.rs`) is a separate, alternative source per round (`src/model.rs:1298-1313`). Lever 3b ("add an
  MTP drafter") is therefore already deployed. Its acceptance at position 1 (~82 %) is in the range vLLM reports for
  DeepSeek MTP.
- **Acceptance is not the C1 bottleneck the brief assumes.** At C1 the head already proposes 7.35 and lands 5.39 per
  round (acceptance 0.734). Widening to K=11 landed fewer tokens (5.34). Each extra verification row now costs **~1.0 ms
  at C1** (4–5 % of the 23 ms step), so a row pays only if it lands ≥ ~0.29 tokens. At C6 a row costs ~0.8–1.0 ms of a
  62.7 ms step and must land ≥ ~0.45 tokens.
- **Ranked levers** (net C1 / C6 tok/s, exact in every case):
  1. **Gate and width policy fitted to a confidence trace** (3c + 3e): +1 to +3 % C1, 0 to +1 % C6; 2–3 days; low risk.
  2. **Lookup hybrid for agent edits** (3d): 0 on the C1 404k fixture (its prompt is random text); an estimated +1 to +3 % on
     25k edits, unknown but plausibly larger on real Claude Code traffic; 2–3 days; low risk.
  3. **Re-tuning the DSpark head** on this target's own outputs (3b2): +1.5 to +5 % C1 if it cuts first-token misses;
     7–12 days plus training GPU time; high risk.
  4. **Adaptive K per session from history** (3c alone): 0 to +1 %; 1–1.5 days.
  5. **Tree speculation** (3a): **−3 % C1, −6 % C6** at depth 1. Do not build.
- **Recommended first step: one "wide trace" GPU boot** (production image, `WW_CONFIDENCE_THRESHOLD=0`,
  `WW_CONFIDENCE_TRACE=1`, timing ignored). It records each round's full confidence curve and its true accepted length.
  Every gate, threshold and truncation policy at the same K can then be replayed exactly on the CPU, and the cost model in
  §1.4 predicts its tok/s before any A/B. This one boot is the go/no-go for levers 1, 3 and 4.

## 1. Acceptance profile today

### 1.1 Per fixture

Sources: r71 `bracket.summary.jsonl` (`spec`, `solo`, `c1`, `step_timing`; arms C/X1/X4/D agree to the round), r72 control
step-timing lines (`r72-20261206/{C,D}.server.log.gz`), the essay boot of `vllm-gap-coding-20261205/native-A1-essay.server.log`.
"Round" = one session's proposal and verification in one step. Tokens per round = accepted + 1 (the target's bonus token).

| Fixture (phase) | Learned: rounds, proposed / accepted per round, acceptance | Lookup: rounds, proposed / accepted per round | Tokens per session-round | Width in force | Step |
|---|---|---|---:|---|---|
| **C1 404k coding** (Tetris in pygame, 3 × 768 tokens) | 360, **7.35 / 5.39**, 0.734 | none (0 rounds) | **6.39** (6.35 per batch step: 121 steps per 768-token wave) | 9 (solo), gate 0.4 | **23.03 ms** (r71 X1), 8.29 verify rows per step |
| **C6 404k coding** (6 × Tetris/parser/LRU) | 2,648, **5.12 / 4.13**, 0.807 | 27, 22.6 / 7.3 | 5.16 | 7, gate 0.5 | draft 7.2 / forward 53.6 / finish 1.9 = **62.7 ms**, 5.45 sessions, `draft_width` 37.3 (r72 C, D) |
| **25k C6 edits** (rewrite 41 functions with type hints) | 2,050, **3.39 / 2.39**, 0.704 | 275, **48.2 / 39.1**, 0.81 | 7.74 | 7, gate 0.5 | draft 5.6 / forward 51.3–53.1 / finish 1.9; 5.33 sessions |
| **400k C6 essays** (prose reasoning, 2026-12-05) | 7,509, **1.14 / 0.81**, 0.707 | 14, 4.4 / 1.2 | ~1.81 | 7, gate 0.5 | vLLM DSpark k=5 on the same fixture: 1.32 per draft (`vllm-gap-coding-20261205.md:82-87`) |
| Prime (receipt reproduction, structured repeats) | 41, 4.29 / 4.12, 0.96 | 21, 25.3 / 25.3 | — | — | — |

Notes:

- **C1 is purely learned.** The 404k coding prompt is ~400k tokens of random register words plus a fresh "write Tetris"
  ask (`tools/long_decode.py:208-224`, `tools/code_speed.py:12-16`). The reply shares nothing with the prompt, so lookup
  never fires (`R3-1:72`).
- **The C6 width is the multi-session width (7) at threshold 0.5** (`WW_CONFIDENCE_BATCH_DELTA`, `src/confidence.rs:34-99`),
  so C6 proposes 5.12 against 7.35 at C1. In the coding phase 16 % of steps are solo (95 of 593) and draft at 9.
- **vLLM at k=5 lands ~4.0 accepted per draft on coding** (5.0 tokens per step) against our 5.39 learned accepted at C1. On
  coding the native engine already leads on acceptance (`vllm-gap-coding-20261205.md:86`).

### 1.2 Width sweep at C1 (R3-1, same greedy path)

| K (solo) | Proposed / round | Accepted / round | Acceptance | Marginal accepted per extra proposal | Verify rows / step | Step (ms, r68c) |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 6.35 | 4.90 | 0.772 | — | 7.30 | 26.57 |
| 9 (production) | 7.35 | 5.39 | 0.734 | **+0.49** | 8.29 | 27.84 |
| 11 | 7.97 | 5.34 | 0.670 | **−0.08** | 8.90 | 28.54 |
| 7, gate 0.3 (CT3) | 6.67 | 4.95 | 0.741 | +0.16 | 7.62 | 26.89 |
| 9, gate 0.3 (KC) | 8.13 | 5.45 | 0.670 | +0.08 (vs K9) | 9.06 | 28.75 |

K11 lands *fewer* tokens than K9 because the DSpark block is not causal. Noise rows attend to "every fresh KV in the
candidate block, including later noise rows" (`src/draft_attention.rs:1-2`). Changing the width therefore changes the
early positions' drafts, and this head was tuned for k=7 (trained block size 5). **With this head, the C1 width is at its
optimum. More K does not add tokens.**

### 1.3 Accepted-length distribution

The repo has no per-round record. The per-request `speculative source=… rounds proposed accepted` lines
(`src/model.rs` `DraftStats::line`) aggregate whole requests, and no `WW_CONFIDENCE_TRACE` log was kept. What can be
pinned down:

- **P(accepted = 0) ≈ 18 %.** The `WW_TREE_PROBE=1` run (ledger row 858, 2026-11-30, K=7) rejected the first draft in
  17.9 % of 3,500 code-edit rounds and 18.8 % of 1,000 essay rounds.
- **E[accepted | accepted ≥ 1] ≈ 5.39 / 0.82 ≈ 6.6** of 7.35 proposed at C1. Rounds whose first token lands mostly run
  close to the end of the gated proposal.
- **Where the 1.96 rejected rows per C1 round go:** ~1.3 are in the ~18 % of rounds that accept nothing
  (0.18 × 7.35), and ~0.65 are tails of rounds that break mid-run. **About two thirds of the wasted verification is spent
  on rounds whose first token misses.**
- The C1 shape is bimodal: rounds either miss at once or run nearly to the gate. The K7→K9 marginal (+0.49 per proposal)
  shows that positions 8–9 still land about half the time.
- The full histogram (0, 1, …, K) is the first output of the stage-0 trace boot (§4).

### 1.4 The cost side: rows per step and the marginal row

Calibrations, all measured:

- **Expert reads.** In the r71 C1 trace the expert pass is 6.39 ms on the critical path at ~26 distinct experts per layer
  (25.5 at 7.8 rows, 27.1 at 8; `docs/notes/r4-10-stage0-2026-12-06.md:68`). At C6 it is 22.02 ms at ~92 distinct per layer
  (`:71`). Both give **~0.24 ms per distinct expert per layer per step**, 13.32 MB × 40 layers each.
- **Distinct experts added per row.**
  - C6: the pooled curve rises from 87.9 at 36 rows to 93.5 at 40 (`r4-10-stage0:66`), so +1.4 per layer per row and
    **~0.34 ms per row**.
  - C1, inside one session: consecutive draft rows share experts (8 rows touch 27.1 distinct against 37.6 for independent
    tokens). The marginal is ~2 per layer, so **~0.45 ms per row**. R3-4a's C1 fills rose ×1.07 per committed token at
    K9, consistent with this.
- **Owner attention plus indexer at 404k:** 3.33 ms fixed + 0.433 ms per row per step, fitted across C1 and C6
  (`r4-10-stage0:139`). Inside one session the marginal is somewhat lower because rows share the candidate blocks.
- **Direct measurements of a whole verify row at C1.**
  - CT3 added 0.32 verify rows per step for +0.32 ms (26.57 → 26.89).
  - K9 added 0.99 verify rows and 2 pre-gate drafter positions for +1.27 ms. R3-1's "0.64 ms per drafted position"
    counts both drafter positions.
  - So **one verify row costs ~1.0 ms at C1** and a drafter position ~0.1–0.15 ms.
- **At C6** K9 added ~3.0 verify rows per step (5.45 × 0.55) and 10.5 drafter positions for forward +4.1 ms and draft
  +0.8 ms. These come from one 256-step window each, which is noisy (the CT3 repeat moved forward by 6.1 ms). The
  component model gives ~0.8 ms per row. Use **0.8–1.0 ms per verify row at C6**.

**Break-even marginal acceptance** (tokens a verify row must land so tok/s does not fall: row cost ÷ step × tokens per step):

| Regime | Step | Tokens / step | Row cost | Break-even tokens per extra verify row |
|---|---:|---:|---:|---:|
| C1 404k | 23.03 ms | 6.35 | ~1.0 ms | **~0.28** |
| C6 404k | 62.7 ms | ~28.2 (5.45 × 5.16) | 0.8–1.0 ms | **~0.36–0.45** |

The break-even rose when r69–r71 cut ~3.6 ms of fixed step time: a row used to cost 3.8 % of a 26.6 ms step and now costs
4.3 % of 23.0. **Every fixed-cost win raises the acceptance bar for extra rows.**

**The C6 drafter window now.** `draft_ms` (untraced `WW_STEP_TIMING`, one 256-step coding window per boot) is
6.79–7.32 ms in r71 (C 6.82, X1 7.32, X4 6.79, D 7.31) and 7.18 / 7.21 in r72's controls. It was 8.1–8.4 ms in R3-1 (r68c)
and 7.65 ms traced after arena v2 (`e0-r68c-c1-20261205.md:116`). At 25k it is 5.5–5.7 ms. At C1 the drafter is ~1.9 ms of
kernels plus ~0.63 ms of host tail per 23 ms step (`r71-collect-rows-20261206.md:147-149`), about 11 % of the step at both
C1 and C6.

## 2. Where acceptance is lost

- **First-token misses (~18 % of rounds).** These dominate the wasted rows (§1.3). A different drafter source cannot
  recover them cheaply:
  - Lookup only fires on long contiguous matches.
  - The runner-up token would have been right in 50 % of these rounds (8.9 % of all rounds, tree probe), but verifying
    it costs a row. See 3a.
- **Mid-run breaks and tails (~0.65 tokens per round at C1).**
  - Acceptance falls with depth: the marginal at positions 8–9 is ~0.49 and at 10–11 it is negative (§1.2).
  - The confidence head decides where to stop. At gate 0.4 it lets 7.35 of 9 positions through, and the 0.3–0.4 band it
    would add lands only 0.16 per row (CT3), below the break-even.
- **By text type** (only fixture-level data exists; no per-region counters):
  - **Code, fresh:** 0.73–0.81 acceptance at 5–7 proposals per round. This is the head's strength, since it was
    fine-tuned on code and agentic tool use (`drafter-code-k7/README.md`).
  - **Structured repetition** (receipts in the prime): 0.96 acceptance. The output lookup (`WW_OUTPUT_LOOKUP=repeated`,
    numeric extrapolation) also lands 25 per round there.
  - **Code edits against a source in the prompt (25k):** lookup carries them, at 48 proposed / 39 accepted per round
    (`src/prompt_lookup.rs:107-176`, adaptive length `:143-148`). The learned rounds in between are short (3.39 / 2.39):
    those are the type hints and docstrings that are not in the source.
  - **Prose:** ~1.1 proposed / 0.8 accepted. The gate limits it, and it is right to: lowering the essay gate to 0.2/0.1
    lost 8 % and 0.1/0 lost 33 % (ledger row 855). The released head is no better on prose (+0.01–0.02 tokens). This is
    a property of prose, not of the drafter.
  - **Tool-call JSON:** no fixture isolates it. The coding fixtures have no tool calls. In real agent traffic the
    arguments of edit tools echo file text that is in the context, which is exactly the lookup's case.
- **What each drafter does well and poorly.**
  - The **learned (DSpark) drafter** is strong on locally predictable code and on syntax. It is weak on the first token
    after a semantic choice point, and on prose. It does not see the long context directly: it attends to a 128-position
    window of target features from layers 37–39 (`src/draft_attention.rs:13`).
  - The **lookup** is strong whenever the output copies the context: edits, receipts, repeated signatures. It is exact
    and nearly free to draft, but its large proposals cost real verification rows (48 per round at 25k).
  - The two never combine within one round: a round uses lookup if it proposes anything, otherwise learned
    (`src/model.rs:1300-1313`).

## 3. Levers

Each net figure is (T + ΔT) / (S + ΔS) with C1 T = 6.35 tokens and S = 23.03 ms, and C6 T = 28.2 and S = 62.7. Every lever
is exact: greedy verification commits the target's argmax whatever was proposed (`verify_proposals`,
`src/model.rs:273-284`). Only the speed changes, and the gate is identical `rows[*].sha256`.

### 3a. Tree speculation (`docs/notes/tree-speculation-design.md`)

- **What exists.**
  - A decode sparse-attention kernel with node-indexed tentative rows and ancestor bitmasks
    (`ds4_attn_sparse_fast_tree`, tested against the host oracle).
  - A two-chain Markov kernel (`ds4_markov_tree`: chain A plus chain B from the runner-up).
  - The `WW_TREE_PROBE` counter (`src/model.rs:247-271, 1723-1727`; `Runtime::markov_probe` `src/runtime.rs:2399`).
- **What remains** (design §"Found while reading the rest of the path"):
  - CSA2 pair compression must become per path: tentative rows are paired by position, so tree nodes at the same depth
    break the pairing.
  - Engram needs a per-node n-gram gather.
  - The indexer and window need ancestor masks.
  - On commit, the accepted path's ring slots must be compacted.
  - The acceptance walk must follow the tree.
  - The design estimated 3–5 days, with the compressor state as the risky part.
- **Why it was parked.**
  - The ledger (row 858) says "Not built (upside too small)". At K=7 the probe found that only 8.9 % of rounds could be
    rescued, at ~1–1.5 tokens each.
  - The design assumed that extra rows are "close to free" at one or two sessions. R3-1 disproved that: rows cost
    ~1.0 ms each at C1.
  - It also deferred trees to "≤ 3 sessions", and production's dominant load is ~6 sessions.
- **What it would cost now.**
  - **Depth-1 runner-up branch, every round:** +1 verify row per session.
    - C1: +0.09 tokens per round (8.9 % rescued × 1 token) for +1.0 ms gives 6.44 / 24.03 → **−3.0 %**.
    - C6: +0.49 tokens per step for +5.45 rows (+4.4–5.4 ms) → **−6 to −8 %**.
  - **Runner-up chain of 4:** at C1 about +0.3 tokens for +4 ms → **−11 %**.
  - **Selective branching,** only where the confidence head scores position 1 low. Suppose it flags 30 % of rounds that
    hold 70 % of the misses: +0.19 tokens for +1.2 rows → C1 **−2 %**.
  - Rows are now ~4 % of the C1 step each. The ancestor-masked kernels would also add a fixed cost.
- **Verdict.** Net negative in every variant, plus 4–6 days of high-risk KV and compressor bookkeeping. Do not build. It
  becomes worth reconsidering only if a verify row falls below ~0.3 ms at C1, which would need a different attention and
  expert cost structure.

### 3b. A neural draft model or MTP head

- **Present and deployed** (§0). The cost of running it today: ~1.9 ms of kernels plus ~0.6 ms of host time per C1 step,
  and 7.2 ms per C6 step (`draft_ms`). The cost is mainly projections (`mx_project` 1.68 ms), the drafter's own MoE
  (3 stages × top-3 of 128) and attention (`docs/notes/drafter-host-time-2026-12-05.md:23-30`).
- **Variants.**
  - **b1, the released head instead of the code head.** On essays it adds +0.01–0.02 tokens (`vllm-gap-coding:81`). On
    code it is worse: the code head is +1.4 % at k=7 per the pack README, and the ledger row "Learned drafters, released
    vs code-tuned" measured 269.8 against 300.6. Nothing to gain.
  - **b2, re-tune the code head against this target** (the EXL3 3-bit target on agent traffic, KL against its own
    next-token distributions, as `drafter-code-k7/README.md` describes for the existing fine-tune). The value is in
    cutting first-token misses at the *same* width: rows stay the same, so every token is free.
    - First-miss rate 18 % → 15 %, at 6.6 tokens per rescued round: +0.2 tokens → **C1 +3 %**, C6 about +3 %.
    - A head tuned for a wider block (k=11) is worth less. Three more positions at +0.5 tokens cost +3 ms:
      6.85 / 26.0 = **−0.4 %**.
    - The released → code fine-tune moved tokens per step by +0.1–0.3 on code (README: 5.9 → 6.0–6.2), so expect
      +1.5 to +5 %.
    - Effort: 7–12 days. The training pipeline is not in this repo. Data generation needs target features from layers
      37–39 on GPU time owned by the serving agent. The new head needs the full quality gate.
    - Risk: high (training infra, uncertain gain).
  - **b3, a separate autoregressive draft model.** No small model shares the 129,280-token vocabulary, so one would have
    to be trained from scratch. It would also cost a sequential forward per drafted token against DSpark's one parallel
    block. Not competitive.
- **On the brief's MTP reference** (vLLM's ~85–90 % per-token acceptance with DeepSeek MTP): that figure is for a
  1-token MTP. Here position 1 is accepted ~82 % of the time, and the chain lands 0.73 per proposed token over 7.35
  positions. The head is already in that class.

### 3c. Adaptive K per session from recent acceptance

- **Machinery.**
  - `SpecWidth::for_step` (`src/spec_width.rs:55-61`) picks the width per *step*.
  - The per-session hook is the width in `step_batch`: `let width = step_k.min(remaining)` (`src/model.rs:1298`).
    Changing it to `step_k.min(session.k_hint)` is a few lines, plus a per-session history in `DraftStats`.
- **The upward direction has no headroom.** Because of the non-causal block, K11 > K9 lands fewer tokens (§1.2).
  "K up after full accepts" can only go to 9 at C1, which is already the solo width.
- **The downward direction** (shorter drafts after misses) competes with the confidence head, which already sees the
  hidden state. It pays only if history predicts misses better than the head does, for example if P(a = 0 | previous
  a = 0) ≫ 18 %. Only the trace can answer that.
- **Estimate.** C1 0 to +1 %, C6 −1 to +1 %. The cost-aware `WW_ADAPTIVE_DRAFT_BUDGET` was −3.2 % at C6, a warning
  against complex batch allocators. 1–1.5 days. Low risk.

### 3d. Drafter quality: lookup and n-gram

- **C1 404k fixture: 0.** Its output is fresh code with no source in the prompt (§1.1). No n-gram source, suffix
  automaton or bigger Markov table helps it.
  - "Bigger Markov tables" does not apply here: the Markov head is a learned rank-256 bilinear layer, not a count table
    (`Runtime::markov` `src/runtime.rs:2342`).
- **25k and real agent edits.** The current lookup is a 4-gram hash with up to 32 chained candidates. Each candidate is
  extended backwards up to 128 tokens to pick the best source (`src/prompt_lookup.rs:118-139`). For long copies this is
  already close to what a suffix automaton gives. The two gaps are:
  1. **No learned/lookup hybrid.** When the learned chain's last tokens re-enter a source n-gram, the round could carry
     on with the source's continuation (zero drafter cost, but verify rows still cost). On the 25k fixture the 2,050
     learned rounds (3.39 / 2.39) sit between lookup runs. Suppose a hybrid extends 20 % of them by ~4 accepted tokens:
     +0.8 tokens per 1.2 rows at C6 (break-even 0.36–0.45 per row). That is about **+1 to +3 % at 25k**.
  2. **Short-match fallback** (2–3-gram, or output history beyond the last 2,048 tokens, `:156`) for first-token misses.
     A short match is less reliable than the learned head. Only worth it where the replay shows > 0.3 tokens per
     added row.
- **Estimate.** C1 fixture 0. 25k +1 to +3 %. Real Claude Code traffic is unknown: its edit-tool JSON echoes file text,
  so lookup matters more there than on any fixture. 2–3 days. Low risk.
- **Can be screened entirely on the CPU** by replaying the lookup over recorded token streams, because the lookup does
  not depend on the GPU. The repo does not keep the fixtures' generated text (client `.jsonl` files store only
  `sha256`), so the screen needs one boot that saves outputs, or recorded agent transcripts (§4).

### 3e. Confidence threshold per fixture

What has been tested:

- **C1:** CT3 (0.3) was −0.6 %. It added +0.32 proposals per round for +0.05 accepted, a marginal of 0.16, below the
  0.28 break-even. KC (K9 + 0.3) was +1.0 %, inside the noise band.
- **C6 (effective 0.4 instead of 0.5):** +3.0 % in R3-1, but the repeat gave −1.9 % (342.5 against 349.0 / 342.6) with
  forward +6.1 ms. Rejected (TODO.md:98).
- **25k:** −1.3 % and −1.1 %.
- **Essays:** 0.2/0.1 and 0.1/0 lost 8 % and 33 % (ledger 855).

So lower thresholds were tested at C1 and lose. What remains untested:

- **Raising the solo threshold** (0.45–0.5). This trims the tail positions that land below ~0.28 per row.
- **A depth-dependent threshold.** The head's scores are conditional per-position probabilities
  (`allocate_batch_budget` multiplies them as survival, `src/confidence.rs:395`). A rule such as "stop when cumulative
  survival < c", or a threshold that rises with depth, matches the row-cost model better than one flat cutoff.

**Ceiling.** Dropping every one of the 1.96 rejected rows per C1 round while keeping every accepted token would save
~2.0 ms: 6.35 / 21.0 = **+9.8 %**, an oracle bound. A realistic policy captures 15–30 % of it: **+1.5 to +3 % at C1**,
~0 to +1 % at C6, where the gate is already 0.5.

**Exact CPU replay from one trace.** The gate truncates after the Markov chain is drafted (`gate.evaluate`,
`src/confidence.rs:111-139`). So at a fixed K, any threshold policy's proposals are prefixes of the trace's full-width
proposal. With threshold 0 the trace sees the true accepted length `a`, and the policy accepts `min(a, keep(policy))`.

Effort: 0.5 day of code (`WW_CONFIDENCE_THRESHOLD_SOLO`, or a cumulative-survival rule beside the existing threshold),
1 day of replay, then the A/B. Low risk.

## 4. Recommendation and stage plan

**Lever 1, "gate and width policy from a trace" (3e with 3c folded in).** Expected +1.5 to +3 % at C1 and 0 to +1 % at
C6. Exact. About 3 days end to end.

**Lever 2, "learned/lookup hybrid" (3d).** Expected 0 at C1 404k, +1 to +3 % at 25k, unknown upside on real agent edits.
Exact. 2–3 days. It ranks second, not first, because the C1 fixture cannot show it. Choose it first if the priority is
real Claude Code traffic rather than the C1 benchmark.

Neither lever reaches +0.5 tokens per step at C1. The only lever that could is a re-tuned head (3b2). Lever 1's trace
provides its go/no-go at no extra cost: if first-token misses are ≥ 15 % of C1 rounds and their runner-up hit rate stays
around 50 %, the head is leaving that much on the table.

### Stage 0: CPU and trace (one GPU boot, scheduled by whoever owns the GPUs)

1. **Trace boot** (not a timing run; ledger 1201 warns that trace logging distorts throughput):
   - production image and `production.env`, plus `WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1`;
   - prime, C6 404k, C1 404k, 25k: the R3-1 harness phases;
   - optionally a second boot with `WW_SPEC_K_SOLO=11` for the width question.

   Each learned round prints `draft-confidence kept=… accepted=… scores=[…]`. The line used to have no session id; since
   `experiment/confidence-trace-replay` it carries session, step, round, source, width, sessions and the committed ids
   (Appendix A), so C6 can be replayed per session.

   Also set the boot to save generated token ids, either with a `long_decode.py` / `edit_scaling.py` option to dump the
   streamed text, or from the server log. This is the corpus for the lookup replay.
2. **Replay on the CPU** (`benchmarks/harness/analysis/spec_replay.py`, new):
   - the accepted-length histogram per phase (answers §1.3);
   - the first-miss rate and the miss correlation between consecutive rounds (go/no-go for 3c and 3b2);
   - for each candidate policy (flat thresholds 0.3–0.6, cumulative survival 0.2–0.5, depth-ramped thresholds, history
     caps), the predicted proposed / accepted per round and verify rows per step. Turn these into tok/s with §1.4: C1
     1.0 ms and C6 0.9 ms per verify row, about 0.12 ms per pre-gate drafter position.

   **Go** if the best policy predicts ≥ +1.5 % at C1 with C6 and 25k ≥ −0.5 %. **No-go** otherwise; record it and stop.
3. **Lookup replay** on the saved outputs, plus any recorded agent transcripts (e.g. the round-60 Pi fixtures):
   - simulate today's `PromptLookup::propose` and the hybrid rule;
   - count added proposals and the accepted tokens they would land.

   **Go** if the hybrid lands ≥ 0.4 tokens per added verify row on 25k (above C6's break-even) and the C1 fixture is
   unchanged (no rounds touched).

### Stage 1: code (default-off flags)

- **Lever 1:** `WW_CONFIDENCE_THRESHOLD_SOLO=<τ>` and/or `WW_CONFIDENCE_SURVIVAL=<c>`, read in `Gate::configured`.
  When unset, behaviour is byte-for-byte the same. Add CPU unit tests against the `legacy` reference in
  `src/draft.rs:452-485`.
- **Lever 2:** a hybrid branch in `PromptLookup::propose`, or in `step_batch` after the learned proposal, behind
  `WW_LOOKUP_HYBRID=1`. Unit tests cover the proposal content and cases that must produce no proposal.

### Stage 2: A/B (2-sample cap, `abx` R3-4a kind)

- C / X / C on one image with the flag. The production env plus `WW_STEP_TIMING=1 WW_MOE_STATS=0`, a fresh prefix tier,
  core dumps on, the watchdog, and an env check.
- Phases: prime, C6 404k (2 rounds), C1 404k (2 rounds), 25k C6 (2 waves). For lever 1, add essays, because the gate
  touches prose.
- **Gates:**

| Gate | Pass |
|---|---|
| Hashes | identical `rows[*].sha256`: prime 6/6, C6 18/18, C1 3/3, 25k 2/2 |
| C1 tokens per step and step ms | as predicted by the replay (within ±0.1 tokens and ±0.3 ms), tok/s above both controls |
| C6 404k and 25k | not regressed: within the controls' band (C6 ±8 % wave noise; use `forward_ms` + `draft_ms` per step as the steadier metric), 25k ≥ controls −0.5 % |
| Fills | C1 fills per committed token ≤ ×1.05 against the bracket mean |
| Faults | no Xid change, core, fatal line or `recovery=exhausted`; arena v2 counters clean (`check.py`) |

- **Promotion if both pass:** set the env default in `production.env`, `deploy/profiles/tp2-prefill.yml` and the model-cli
  template, and update `docs/engine.md`. No image change is needed beyond the merge.

### Days

| Stage | Lever 1 | Lever 2 |
|---|---:|---:|
| Trace boot (shared) + replay script | 1.0 | 0.5 (reuses the corpus) |
| Code + unit tests | 0.5 | 1.0 |
| A/B + report | 1.0 | 1.0 |
| **Total** | **~2.5** | **~2.5** |

3b2 (head re-tuning) is decided after stage 0. 3a (tree) stays parked. 3c is folded into lever 1's replay and gets no
separate A/B unless the history signal is strong.

## Appendix A: the confidence trace and its replay (2026-12-07, `experiment/confidence-trace-replay`)

Stage-0 tooling for §4, default-off. Code: `src/round_trace.rs`, emission in `Model::finish_decode` (`src/model.rs`),
`DraftState::take_confidence` (`src/draft.rs`). Replay: `benchmarks/harness/analysis/confidence_replay.py` (tests:
`tests/test_confidence_replay.py`, or `--self-test`). Boot: `benchmarks/harness/confidence_trace_boot.sh`.

### A.1 Line format

With `WW_CONFIDENCE_TRACE=1`, every verified decode round (learned, lookup or target-only) prints one line:

```
draft-confidence kept=<K> accepted=<A> scores=[s1, ..., sW] session=<S> step=<N> round=<R> source=learned|lookup|target width=<W> sessions=<V> solo=<0|1> pos=<P> prompt=<L> committed=[t0, ..., tA]
```

| Field | Meaning |
|---|---|
| `kept` | proposal length after the gate (lookup: its proposal length; target-only: 0) |
| `accepted` | proposals that landed (greedy verification, `verify_proposals`) |
| `scores` | the confidence head's per-position probabilities for the whole drafted width (learned rounds; `[]` otherwise). With threshold 0, `len(scores) == kept` |
| `session` | trace id of the request, 1, 2, ... in admission order (boot warm-up sessions included) |
| `step` | decode-step index, shared by every round verified in that step: rows per step = sum of `kept + 1` |
| `round` | the session's round index (0, 1, ...) |
| `width` | learned width in force for the session in that step, `min(K, remaining)`: the drafted width of learned rounds |
| `sessions` | sessions verifying in the step (1 = solo width `WW_SPEC_K_SOLO` and solo threshold) |
| `solo` | 1 when the step drafted at `WW_SPEC_K_SOLO` |
| `pos`, `prompt` | committed position before the round; prompt length (tells 404k from 25k sessions) |
| `committed` | the accepted proposals plus the target's own token (A + 1 ids): the session's output stream, for the lookup replay of §3d |

The first three fields are the previous line unchanged (that line printed learned rounds only, with no attribution; the
replay still reads it: each such line is its own step of an unknown session).

**No added sync.** With the flag off nothing prints and no counter moves (session ids stay 0). With it on, the gate
exists even at threshold 0 (`Gate::configured` returns one when tracing), so the confidence head runs and is read back
exactly as production's 0.4/0.5 gate does (`Gate::evaluate`: one `to_host` of the scores plus the ids read-back that
every learned proposal has). Production pays the same two read-backs; the trace adds none. Everything else on the line
is a host value `finish_decode` already holds. The cost is host-side formatting and a stderr write per round
(~6 per C6 step), which is why the boot is not a timing run. Compared with an untraced *threshold 0* boot (no gate at all)
the trace does add the confidence kernel and its read-back, but that boot is not a configuration anyone runs.

### A.2 Why a replay is exact, and where it is not

- **Per round: exact.** The gate truncates after the Markov chain has drafted the full width (`proposed.truncate(keep)`
  in `Gate::evaluate` / `finish_host`). The threshold enters only through `select`, so at the same K a policy's
  proposal is the length-k prefix of the traced one. Verification walks proposals front to back, and the target's
  token at row i depends only on the committed prefix plus proposals 0..i-1 (causal target, greedy). So the policy
  accepts `min(a, k)` and commits `min(a, k) + 1` tokens on `k + 1` verify rows.
- **Other sessions' rows: no effect on acceptance.** In a multi-session step the gate changes how many rows the other
  sessions verify. That changes expert reads and step time (the cost model), not any session's argmax: greedy outputs
  are batch-invariant on this engine (identical `rows[*].sha256` across K7/K9/gate arms and across C1/C6).
- **The exception: round boundaries.** When a policy cuts below the accepted length (`k < a`), it commits fewer tokens
  in that round, so its next round starts at a position the trace never drafted from (the trace's next round starts at
  `pos + a + 1`). From then on that session's real rounds are not in the trace. The replay keeps the traced round
  sequence and treats each traced round as a sample of a policy round (tokens and rows per step averaged). This is
  exact for policies that never cut below `a` and an approximation otherwise. The approximation is probably
  conservative: the cut tokens were ones the drafter predicted correctly, and a real run would re-draft them in the
  next round. The replay reports `cut` (rounds with `k < a`) per policy so the exposure is visible.
  - In C6 the same shift moves session finish times, so the solo tail (16 % of coding steps, K = 9) can grow or
    shrink. A round drafted at K = 7 is not a prefix of one drafted at K = 9 (the DSpark block is non-causal). Rounds
    are replayed at the width they were drafted at.
  - For the same reason a `cap:L` policy models truncating the K-wide draft, not drafting at K = L. A smaller K cannot
    be replayed from a K = 9 trace.
  - Lookup rounds are held fixed (the gate does not touch them). Their positions also shift with the round boundaries.
- **Traces taken with a threshold above 0.** For rounds the boot itself gated (`kept < len(scores)`), acceptance past
  `kept` is unknown. A policy that keeps more is counted `inexact` when every traced proposal landed, and its tokens are
  then a lower bound.

### A.3 Replay and cost model

`confidence_replay.py LOG --phases META` assigns each line to the phase whose `phase_start_<name>` / `phase_<name>`
markers bracket its `docker logs -t` timestamp. Each phase is a fixture: `prime`, `c6`, `c1`, `25k` and optionally
`essay`. For a policy, per fixture, it reports:
- rounds by source;
- proposed and accepted per learned round;
- tokens and verify rows per step;
- the predicted step time `S_ref + row_ms × (rows − R_ref)` and tok/s.

`R_ref` is the rows per step of the reference policy (production `fixed:0.4/fixed:0.5`) replayed on the same trace.
`S_ref` and `row_ms` default to §1.1 / §1.4, and every value can be overridden:

| Fixture | Default `S_ref` | Default `row_ms` | Override |
|---|---:|---:|---|
| C1 | 23.03 ms | 1.0 | `--row-ms-c1` |
| C6 | 62.7 ms | 0.9 | `--row-ms-c6` |
| 25k | 59.7 ms | 0.9 | `--row-ms-c6` |

Any fixture also takes `--cost NAME=STEP_MS:ROW_MS`. `--calibrate-from-log` takes `S_ref` from the boot's own
`step-timing` lines instead (against the trace's own rows).

Policies are `SOLO[/MULTI]`. Each side joins components with `+`:
- `fixed:T`
- `depth:T1,T2,...` (the last value repeats)
- `ramp:T0,D`
- `survival:C` (stop when the product of the scores falls below C)
- `cap:L`
- `none`

Other modes:
- `--sweep` ranks a built-in grid by predicted C1 tok/s, subject to `c6` and `25k` ≥ −0.5 % (`--guard`, `--floor`).
- `--histogram` gives, per fixture, the accepted-length histogram and the first-miss rate. It also gives P(miss |
  previous round of the same session missed), the 3c question, and the acceptance rate and mean score per position.
- `--per-session` gives per-session totals.
- `--metrics` cross-checks traced steps against the `/metrics` decode-step counters of each phase.

### A.4 Boot

```bash
# image from this branch (the production image prints the legacy line: C1 usable, C6 per phase only)
cd /tmp/ds4-conf-trace && cargo build --release --locked --features recipe-prefill,flashinfer-prefill \
  && docker build --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" -t ds4-flash-rs:tp2-r71-conftrace-$(git rev-parse --short HEAD) .
env -u SHELLOPTS bash benchmarks/harness/confidence_trace_boot.sh WW_IMAGE=ds4-flash-rs:tp2-r71-conftrace-<sha> [ESSAY=1]
```

The script:
- uses `production.env` with `WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1 WW_STEP_TIMING=1 WW_MOE_STATS=0`, a
  fresh prefix tier, core dumps and the hang watchdog;
- runs the prime, C6 404k (`long_decode.py --clients 6 --output 768 --rounds 2`), C1 (`--clients 1 --rounds 2`) and
  25k (`edit_scaling.py --clients 6 --waves 2 --vary 7`) phases, plus the 6 × 400k essays with `ESSAY=1`;
- writes everything to `benchmarks/results/agents/conf-trace-<date>/`;
- restores production;
- runs r71's `check.py` (prime 6/6, C6 = A1, C1 = A1[0], 25k = e0-e2 C2). Threshold 0 must reproduce production's
  hashes, because drafting and the gate change speed only. Any difference is flagged `TRACE-HASH-FAIL`;
- finally runs the replay (`T.replay.txt`, `T.replay.json`).

## Sources

- `benchmarks/reports/r3-speculation-c1-20261206.md` (K sweep, CT3, KC, AD),
  `benchmarks/reports/r3-spec-k-solo-20261206.md`, `docs/notes/spec-k-by-sessions-2026-12-06.md`.
- `benchmarks/results/agents/r71-20261206/bracket.summary.jsonl` (`spec`, `solo`, `c1`, `step_timing`),
  `r72-20261206/{C,D,X1}.server.log.gz` (step-timing lines), `vllm-gap-coding-20261205/native-A1-{essay,coding}.server.log`.
- `docs/notes/r4-10-stage0-2026-12-06.md` (distinct-expert curve, owner per-row fit),
  `benchmarks/reports/r71-collect-rows-20261206.md` (C1 / C6 critical-path profile),
  `docs/notes/drafter-host-time-2026-12-05.md`, `benchmarks/reports/e0-r68c-c1-20261205.md:116`.
- `benchmarks/experiment-ledger.md` rows 118–120 (`WW_DRAFT_BATCH_SELECT` flat; `WW_PIN_DRAFTS=owner` −3.6 %),
  854–858 (essay gate sweep, tree probe), 1289 / 1409–1441 (lookup history); `TODO.md:87-98`.
- `docs/notes/tree-speculation-design.md`; `/mnt/models/dsv41-flash-exl3/{config.json, docs/DRAFTER.md,
  drafter-code-k7/README.md, drafter-code-fp8/README.md}`.
- Code: `src/draft.rs`, `src/draft_attention.rs`, `src/confidence.rs`, `src/prompt_lookup.rs`, `src/spec_width.rs`,
  `src/model.rs:36-54, 247-284, 1194-1313, 1565, 1706-1745`, `src/runtime.rs:1351-1355, 2342, 2399`, `src/moe.rs:3103`.
