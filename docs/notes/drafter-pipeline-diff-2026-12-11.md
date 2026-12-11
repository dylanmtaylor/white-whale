<!-- status: measured
conclusion: Measured 2026-12-11 (session K, K1, teacher-forced replay): on White Whale's own greedy half-A text vLLM's DSpark drafter accepts 2.618 vs White Whale's 2.617 per round on the 4 fully gated requests and 2.547 vs 2.547 on all 11 (per-position curves within 0.01), so there is no engine-side drafting difference; session I's gap was the text. Design-time summary: Stage-by-stage diff of White Whale's DSpark drafting and verification against vLLM's (nightly 5555a2d8, the recipe's image) and DeepSeek's reference: no structural difference and no bug found (same block layout, anchor and positions, features, window, Markov chain, sampling distribution and acceptance rule); the "0.12–0.18 engine-side" gap of session I is not established, because the two engines were compared on different texts (T = 0: the whole half-A gap is one task whose vLLM run never left its thinking; rust-async favours White Whale by 0.02). The one same-prompt request shows −0.11 (2.08 vs 2.19) before the texts diverge. Decisive check: a teacher-forced replay of White Whale's greedy text on vLLM (forcing logits processor, no recipe change, no White Whale build), ~45 min GPU.
link: ../../benchmarks/harness/plans/drafter-diff-probe.md
-->
# DSpark drafter pipeline: White Whale against vLLM (2026-12-11)

CPU-only investigation. Nothing was built, booted or run on a GPU.

- **White Whale:** `main` `25bea784`.
- **vLLM:** the source of the recipe image's base (`vllm/vllm-openai:nightly-5555a2d8f7116b2b4877f66516f4128176cf722a`,
  `recipe/docker/build.sh:44`). It was fetched from GitHub at that commit into a scratch directory. vLLM paths below
  are relative to that checkout.
- **Recipe:** its patch series and `sitecustomize.py` hooks, read in place (read-only).
- **Reference:** DeepSeek's `inference/model.py` in the pack.

Question (from [session I](../../benchmarks/reports/session-i-20261211.md)): with the released head at k = 5, both
engines always propose 5 drafts and verify them with the exact rule. Why does White Whale then accept fewer drafts
per round (T = 0: 2.505 vs 2.655 on half A; T = 1: 1.99 / 2.06 vs 2.18)?

## 0. Summary

- **No structural difference and no bug.** Both engines compute the same things in every stage of drafting and
  verification:
  - the block: anchor plus noise, sampled from the anchor;
  - absolute positions and RoPE;
  - the target features: layer inputs of 37–39, mean of the four HC streams;
  - the 128-row context window;
  - the non-causal block attention;
  - the Markov chain on the previous drawn token;
  - the draft distribution q = softmax((base + Markov) / T);
  - the min(1, p/q) rule, the residual and the bonus token;
  - what counts as accepted.

  Remaining differences are numeric (§2, D1–D7). The larger ones are on vLLM's side, which runs an FP8 vocabulary head
  and Markov head, and an FP8 all-reduce. Nothing on White Whale's side needs a fix flag (§5).
- **Session I's comparison was not made on the same text.** Per task and per request (§3):
  - **T = 0, half A:**
    - `plan-configurator-state`: White Whale 2.267, vLLM 2.626. vLLM's run is three 8,192-token length stops that
      never leave the thinking (thinking share 1.0); White Whale finishes the task in 6 requests.
    - `plan-rust-async`: White Whale **2.710**, vLLM 2.686, so White Whale is ahead.
    - So the whole −0.150 comes from one task with a different trajectory.
  - **T = 1:**
    - The gap is in two tasks: `plan-dashboard-spec` −0.37 / −0.29 and `plan-rust-async` −0.24 / −0.15.
    - `plan-configurator-state` is level: −0.004 / +0.058.
    - Session I itself measured ±0.19 per half from the text alone.
- **The one comparison on the same prompt:** the first `plan-configurator-state` request at T = 0 has an identical
  37,944-token prompt in both engines.
  - White Whale accepts 5,505 / 2,648 = **2.079** per learned round; vLLM 2.192 (10 s log windows).
  - The output hashes differ, so the texts diverge somewhere in the 8,192 tokens.
  - This −0.11 is the only evidence of an engine-side gap, and it is weak.
- **Ranked hypotheses (§4):**
  1. Different text (trajectory): explains the T = 0 gap fully; likely most of T = 1.
  2. Numerics of the drafter's inputs and heads: FP8 head, FP8 all-reduce. Either sign, expected ≤ 0.03.
  3. Lookup rounds removing easy rounds from White Whale's learned average: ≤ +0.04 at T = 0, ≤ +0.01 at T = 1.
  4. A real structural difference not found by reading: the forced replay decides.
- **Decisive check:** [plan](../../benchmarks/harness/plans/drafter-diff-probe.md).
  - Replay White Whale's greedy half-A text on vLLM with the target forced to White Whale's exact output ids. A
    logits processor does it (`benchmarks/harness/drafter_diff/force_tokens.py`), loaded through a scratch compose
    file. White Whale needs no build: its `WW_CONFIDENCE_TRACE=1` lines give the ids.
  - Then both engines' acceptance per round and per position is measured on identical text, at a standard error of
    ~0.02.
  - About 45 min of GPU time.

## 1. The two pipelines, stage by stage

DeepSeek's reference is listed where it settles what "correct" is. `ref` = pack `inference/model.py`.

| Stage | White Whale | vLLM (recipe image) | Same? |
|---|---|---|---|
| Block layout | `[anchor, 128799 × (W − 1)]`, W = width (5 in R5) (`src/draft.rs:227-228`) | `num_query_per_req = N = num_speculative_tokens`, anchor = bonus token, rest `parallel_drafting_token_id` = `dspark_noise_token_id` 128799 (`v1/worker/gpu/spec_decode/dspark/speculator.py:49-55`, `dflash/speculator.py:637-640`, `spec_decode/utils.py:92-105`); ref `forward_embed` block 5 (`ref:1131-1138`, config `dspark_block_size: 5`) | yes |
| Which position predicts what | Block row i predicts the token after it; draft j = argmax/sample of row j (`draft.rs` + `native/sample.cu:327-353`) | `sample_from_anchor` (default True): every query row samples, `sample_pos = query_pos + 1` (`dflash/speculator.py:673-683`) | yes |
| Absolute positions | Anchor at `self.end` = first position after the observed (committed) rows, block at `end..end+W` (`src/draft_attention.rs:292-322`) | `query_pos = last_valid_pos + 1 + query_off` (`dflash/speculator.py:637`), last_valid = last accepted verify row | yes |
| RoPE | Base θ = 10,000, no YaRN, 64 rope dims (`src/attention.rs:1520`, `compressed = false`) | Drafter layers are SWA (compress ratio 0); ref disables YaRN for them (`ref:686-688`) | yes |
| Target features | Input of layers 37, 38, 39 (after Engram, but Engram is only on 1 and 14), BF16 mean of the 4 HC streams, concatenated (`src/batch.rs:828-833`, `native/residual.cu:418-431`) | `aux_hidden_state_layers` = `dspark_target_layer_ids` as-is for deepseek_v41 ("attention inputs", `spec_decode/eagle/eagle3_utils.py:113-122`); captured as `previous_post.mean(dim=1)` inside the next layer's pre (`models/deepseek_v41/nvidia/model.py:541-586`) | yes |
| Context rows | Every committed verify row (`accepted + 1`, row 0 = the previous anchor) (`src/model.rs:3141`); prefill: last 128 rows (`model.rs:2716`) | Every valid verify row (`num_ctx − num_rejected`) (`dflash/speculator.py:586-634`); prefill rows all | yes |
| Context projection | `main_norm(main_proj(features))`, then per stage `kv_norm(wkv(·))`, RoPE at the row's position, FP8 32-group round trip, BF16 ring of 128 rows (`draft_attention.rs:111-116, 222-289`) | `main_norm(main_proj(aux))` (`nvidia/dspark.py:161-166`), per layer `kv_norm(wkv)` and `fused_deepseek_v4_kv_rope_insert` into the FP8 SWA cache (`nvidia/dspark.py:187-199, 254-277`) | yes (storage precision differs, D3) |
| Window | Last 128 committed rows + all W block rows (`draft_attention.rs:13, 323-349`) | Block-anchored window `[prefix_len − 128, seq_len)` for every block row (`v1/attention/backends/mla/sparse_swa.py:1258-1300`); ref the same (`ref:1022-1031`) | yes |
| Block attention | Non-causal: every block query sees every block key; sink in the denominator; scale 1/√512; P rounded to BF16 for PV; inverse RoPE + FP8 32-group round trip before the grouped `wo_a` (`native/draft_attention.cu:34-89`, `draft_attention.rs:351-353`) | Non-causal through sparse top-k indices covering the whole block (`nvidia/dspark.py:9-11`); `DS41_WOA_ACTQ=32` reproduces ref's `act_quant(o)` (`recipe/patches/vllm/sitecustomize.py:1052-1126`) | yes |
| HC | One-hot initial pre-mix, `hc_mixes` per sublayer, readout with the last FFN pre-mix (`draft.rs:449-476`) | `pre_mix=None` into layer 0 (RMSNorm makes the start mix irrelevant: all copies equal), `hc_collapse_triton(…, pre_mix)` at the end (`nvidia/dspark.py:228-248`) | yes |
| Drafter MoE | 128 experts, top-3, `sqrtsoftplus`, bias picks / raw scores weigh, normalised × 1.5, SwiGLU clamp 10, shared expert (`src/moe.rs:48-49, 3070-3110`) | `dspark_n_routed_experts` / `dspark_num_experts_per_tok` (`nvidia/dspark.py:380-393`); same Gate as ref (`ref:794-829`) | yes |
| Base logits | `head.weight` (BF16) on `norm(readout)` (`draft.rs:476-477`) | `lm_head(norm(h))` = target head (`nvidia/dspark.py:343-349`); **FP8 e4m3 + E8M0/32** under `DS41_FP8_LMHEAD=1` (`sitecustomize.py:526-560`; model-cli template sets 1) | D1 |
| Markov chain | Position 0: source = anchor; position i: source = the token drawn at i − 1 (greedy chain: argmax; T > 0: the sampled token) (`sample.cu:327-353, 583-617`); bias = `head_markov · embed_markov[source]`, f32 `fmaf`, added to the base row | `prev` = anchor, then each sampled token (`dspark/speculator.py:177-190`); `markov_w2(markov_w1[prev])` added (`qwen3_dspark.py:83-93`); `markov_w2` is a `ParallelLMHead`, so the FP8 hook converts it too (D2) | yes (precision D2) |
| Drafts at T = 0 | Argmax of base + Markov, ties to the smaller id | `draft_logits is None` → argmax; with `probabilistic` and T = 0 `gumbel_noised_argmax` is a plain argmax (`sample/gumbel.py:182-205`) | yes |
| Drafts at T > 0 | Gumbel-max from q = softmax((base + Markov) / (T × `DRAFT_TEMP`)), `DRAFT_TEMP` = 1; Philox key (id, position, 0, 0) with a fresh per-round seed (`sample.cu:619-660`, `src/spec_sampling.rs:173-180`) | Gumbel-max from softmax((base + Markov) / T), request temperature only; top-k/top-p ignored for drafts (`speculator.py:529-534`); murmur3 key (seed, position + 2^30 salt, id) (`gumbel.py:14-18, 182-205`) | yes (D6) |
| q kept for verification | The f32 rows the draw used (`sample.cu:583-617`) | Pre-temperature logits cached in `head_dtype` (BF16), divided by T on load (`gumbel.py:236-256`, `speculator.py:179-191, 403-409`) | D5 |
| Verification at T = 0 | Draft accepted iff it equals the target's argmax; the target token ends the round (`src/model.rs` `verify_proposals`) | `accepted = target_argmax == draft_sampled` (`rejection_sampler_utils.py:552-590`) | yes |
| Verification at T > 0 | Accept iff u · Q(x) < P(x); on rejection draw from norm(max(0, P − Q)); all accepted → bonus from P (`sample.cu:753-806`, `spec_sampling.rs:216-229`) | `log p(x) > log u + log q(x)` (`rejection_sampler_utils.py:665`); residual `log p + log1p(−q/p)` where q < p, bonus from p (`_resample_kernel`, `:734-830`) | yes |
| Target p at T = 1 | softmax(logits / T), nothing else (app fixture sends only `temperature`) | `apply_sampling_params`: logits processors, penalties, then temperature (none sent) | yes |
| Accepted count | Accepted drafts per learned round, bonus excluded; an accepted EOS ends the round uncounted (`spec_sampling.rs:216-229`) | `num_accepted = len(generated) − 1` per draft (`v1/core/sched/scheduler.py:2116-2118`, `v1/spec_decode/metrics.py:41-49`) | yes (EOS edge: negligible) |
| Draft length | `cap:5` → 5.00 per learned round (session I) | Always 5 (`spec_decode_num_draft_tokens / num_drafts` = 5) | yes |
| Rounds counted | Learned rounds only; lookup rounds excluded (1.1 % of rounds at T = 0, 0.2–0.4 % at T = 1) | Every round is a DSpark round | D7 |

## 2. Concrete differences, with an estimate of each

| # | Difference | White Whale | vLLM | Expected effect on accepted per round |
|---|---|---|---|---|
| D1 | Vocabulary head precision (drafter base logits and target logits) | BF16 `head.weight` (`draft.rs:477`) | FP8 e4m3 + E8M0 per (row, 32), `DS41_FP8_LMHEAD=1` (`sitecustomize.py:526-560`) | Changes p and q by ~1e-2 logit. At T = 0 it flips an argmax only on near-ties. Either sign; ≤ 0.01. Measurable with the replay's V2 arm (§4) |
| D2 | Markov head precision | BF16 tables, f32 `fmaf` (`sample.cu:327-353`) | `markov_w2` FP8 through the same hook (a `ParallelLMHead`, 256 columns % 32 = 0) | Noise on the bias; not in vLLM's favour; ≤ 0.01 |
| D3 | Context and block KV storage | BF16 ring of the FP8-rounded values (exact copies) (`native/draft_attention.cu:9-13`) | FP8 SWA cache (`kv_mxfp8` or per-tensor scale) | Same values with an MX layout; with a per-tensor scale vLLM is coarser. ≤ 0.01 |
| D4 | Target hidden states (the features) and p | White Whale's TP2 kernels | `DS41_FP8AR=1` (FP8 all-reduce, recipe calls it not exact), MXFP8 dense GEMV | Both are approximations of the reference. Greedy texts diverge because of them (D4 is why the T = 0 texts differ); on a fixed text the effect on acceptance should be ≤ 0.02 |
| D5 | q precision in verification | f32 rows | BF16 cached logits / T | vLLM's q in the test differs slightly from the q it drew from: not exact, tiny |
| D6 | Draft RNG | Philox, 23-bit uniforms | murmur3, 32-bit, salted against the target's stream | Distributionally equal; none |
| D7 | Rounds in the denominator | Learned rounds only; lookup takes 132 rounds (accepting 9.4 each) on greedy half A | All rounds are DSpark | If DSpark had drafted those spans (~1,380 tokens of copy-like text at ~4.5 accepted), White Whale's learned average would rise by ~+0.02–0.04 at T = 0 and ≤ +0.01 at T = 1 (31–49 lookup rounds per half) |
| D8 | Window after a prefix restore | Restored sidecar at checkpoints; grid-only points rewrite the window from the last 128 rows (tested: `model.rs` `prefix_grid_resume_leaves_the_cold_drafter_window`) | vLLM recomputes context KV over the replayed rows | Session I's log: every `last_compute` restore read its DSpark sidecar (115 sidecar reads for 144 prefills, the rest cold or grid-only with ≥ 128-row tails). None |

Checked and identical (not differences):

- noise id 128799 (vLLM resolves `dspark_noise_token_id`, the config has no `mask_token_id`);
- `sample_from_anchor` default True (not set in the config);
- the target-layer id semantics for v4.1 (no +1 shift);
- no per-head q norm in either drafter (ref `:1059-1060`);
- base RoPE and no softmax mscale on SWA layers;
- RMSNorm eps 1e-20 (`native/attention.cu:112`, config `rms_norm_eps`);
- the confidence head is unused by vLLM (only with `enable_adaptive_verification`, which the recipe does not set).

## 3. What the existing data says (no new runs)

Sources:

- White Whale: session I R5, `results/agents/session-i-20261211/R5/`, per-request `speculative source=` lines in
  `session.server.log.gz` and `/metrics` `requests`.
- vLLM: `results/agents/vllm-planning-20261211/`, 10 s `SpecDecoding metrics` windows attributed to each request.
- Script: per-request windowing as in that directory's `per_task.py`.

**T = 0, accepted per round.** WW = White Whale.

| Task | White Whale R5 | vLLM | Gap | Trajectories |
|---|---:|---:|---:|---|
| `plan-configurator-state` | 2.267 (6 requests, 18,359 tokens) | 2.626 (3 requests, 24,576 tokens, all length stops inside the thinking) | −0.359 | Different: vLLM never answers |
| `plan-rust-async` | **2.710** (5 requests, 25,068 tokens) | 2.686 (6 requests, 25,319 tokens; its first request stops after 202 tokens, White Whale's thinks for 8,192) | **+0.024** | Different from the first request on |
| Same prompt: configurator request 1 (37,944 prompt tokens, 8,192 out in both) | 2.079 (learned 5,505 / 2,648) | 2.192 (2,098 of its rounds in whole windows) | −0.113 | Same prompt; output hashes differ, so the texts diverge at an unknown point |
| Configurator request 2 (46,221 prompt tokens in both, but containing each engine's own request 1) | 2.566 | 2.722 | −0.156 | Different history |

**T = 1, per task** (seed 1000 / 20261210; White Whale learned rounds, vLLM windows):

| Task | White Whale R5 | vLLM | Gap |
|---|---|---|---|
| `plan-configurator-state` | 2.121 / 2.088 | 2.125 / 2.030 | −0.004 / +0.058 |
| `plan-fastapi-review` | 1.972 / 2.037 | 2.086 / 2.070 | −0.114 / −0.033 |
| `plan-rust-async` | 2.018 / 2.205 | 2.262 / 2.359 | −0.244 / −0.154 |
| `plan-dashboard-spec` | 1.917 / 1.948 | 2.287 / 2.238 | −0.370 / −0.290 |

**Reading.**

- A drafting difference would lower White Whale on every task. The T = 1 gap instead sits on two tasks and is zero
  on a third.
- The per-task values repeat across seeds within each engine. Each engine settles into its own style of solution per
  task (different greedy texts from D4; different samples at T = 1), and acceptance follows that text.
- This does not exclude a ~0.1 engine-side component: the same-prompt request shows −0.11. Only identical text
  decides.

## 4. Ranked hypotheses for the 0.12–0.18

| Rank | Hypothesis | Expected share of the gap | Cheapest decisive check |
|---|---|---|---|
| 1 | **Different text.** Greedy numerics (D4) and different samples give each engine its own trajectory; acceptance is text-dependent (±0.19 per half within White Whale alone) | T = 0: all of it (the half-A gap is one task, the other favours White Whale). T = 1: most | **Forced replay (V1):** vLLM forced to White Whale's greedy half-A output ids; compare accepted per round and per position on identical text (plan step V) |
| 2 | **Numerics of heads and features** (D1, D2, D4): FP8 head and Markov head, FP8 all-reduce on vLLM | ≤ 0.03, either sign | Replay arm V2: the same replay with `DS41_FP8_LMHEAD=0 DS41_FP8AR=0` (one more vLLM boot) |
| 3 | **Lookup selection** (D7) | +0.02–0.04 at T = 0, ≤ 0.01 at T = 1 | White Whale run with `WW_PROMPT_LOOKUP=0 WW_OUTPUT_LOOKUP=0` (runtime flags; the greedy text is unchanged, so the probe's own White Whale run covers it) |
| 4 | **A structural difference missed here** (e.g. a wrong tensor, a sign or a layout in a kernel without a reference test) | Unknown; would show as a gap on identical text | If V1 shows ≥ 0.08 on identical text: per-position profile (position 1 → features / context path; growing with position → in-block / Markov), then the q-row dump (plan step Q) |

**Position profiles to compare** (vLLM full planning set, from its counters):

- T = 0: 0.81 0.62 0.47 0.35 0.27.
- T = 1: 0.79 0.56 0.39 0.26 0.18.

White Whale has no per-position counter. Its `draft-confidence` trace gives the accepted count per round, and the
probe derives the same curve from it.

## 5. Bug verdict and fixes

- **No outright bug or omission was found on White Whale's side.** Specifically:
  - the Markov bias is applied at T = 1 and conditions on the drawn, not the greedy, token;
  - the hidden state is the attention input of layers 37–39, at the right positions;
  - there is no double temperature: q is softmax(row / (T × 1)) and p is softmax(logits / T), each applied once;
  - the anchor is the bonus / residual token at the right position;
  - the window is 128 context rows plus the full block;
  - the rule, the residual and the bonus are the standard ones.
- **No fix flag is proposed.**
- If the forced replay shows a gap on identical text, the plan's step Q (q-row dump on both engines) locates it. A fix
  would then ship as a runtime flag, default current behaviour, as the task requires.
- **One candidate lever, only if V2 shows vLLM's FP8 head helps (unlikely):** `WW_DRAFT_HEAD_FP8=1`, an FP8 copy of
  `head.weight` for the drafter's base logits only. It would not change the target and would be exact for the output,
  since drafts are verified. Not designed further until V2 says so.

## 6. Tooling inventory

| Need | White Whale | vLLM |
|---|---|---|
| Per-round accepted and committed ids | `WW_CONFIDENCE_TRACE=1` (boot): `draft-confidence … accepted=A … session=S … prompt=L committed=[…]` per round | None per round. `/metrics` per-position counters per request at C1 (`spec_decode_num_accepted_tokens_per_pos_total`) |
| First-position candidates | `WW_SPEC_PROBE=1`: top-4 of the first position, only for gate-emptied solo rounds (not useful at `cap:5`) | None |
| Forcing the target to a given text | None (would need a debug field; not needed for the probe) | Model Runner V2 custom logits processor (`--logits-processors module:Class`, per-request `vllm_xargs`); written: `benchmarks/harness/drafter_diff/force_tokens.py` |
| Replay driver | Not needed | `benchmarks/harness/drafter_diff/replay.py`: reads White Whale's run (JSONL, `--transcripts`, trace log), sends app_build's own chat body with `force_ids`, and gates on prompt tokens, output digest and length |
| q rows (step Q, only if needed) | Would need `WW_DRAFT_DUMP` (top-16 base and biased logits per position for chosen rounds; ~60 lines, one build) | A scratch module wrapping `DSparkSpeculator._sample_sequential` that logs `base_logits` / `bias` top-16 for one request (mounted, no recipe change) |

Neither tool has run on a GPU yet. Both files pass `py_compile`, and `replay.py`'s trace parser was checked on the
B2 trace log (`results/agents/app-planning-20261210/app/trace.server.log.gz`). The force processor's first use is the
plan's dry-run step V0.

## 7. Measured: teacher-forced replay (2026-12-11, [session K](../../benchmarks/reports/session-k-20261211.md) K1)

- **Setup:** White Whale `white-whale:a56ac98`, released head, k = 5, `cap:5`, lookup and consensus off at runtime,
  trace on; greedy half A reproduced the production hashes (`bd69ad3e1899` / `2c10e19dcca4`). vLLM: the recipe image
  as served (FP8 head, FP8 all-reduce) with `force_tokens.py`, replaying all 11 requests (43.4k forced tokens).
- **Gates:** prompt tokens equal 11/11, length 11/11, output digest 4/11. The 7 digest failures end in tool calls (6)
  or a length stop (1); prompt and length are equal and indices ≥ 1 are forced, so only the free index 0 or the
  servers' parsing can differ. Their outputs were not saved (`replay.py` now saves them).

| Requests | WW rounds | WW acc / round | vLLM drafts | vLLM acc / draft | Δ |
|---|---:|---:|---:|---:|---:|
| Gated (4) | 9,056 | 2.6166 | 9,058 | 2.6179 | +0.001 |
| All (11) | 12,238 | 2.5467 | 12,243 | 2.5472 | +0.0005 (paired SE over requests 0.007) |

- **Per position (all 11):** White Whale 0.811 0.621 0.478 0.363 0.275; vLLM 0.814 0.622 0.474 0.362 0.275.
- **Hypotheses (§4):** 1 (different text) confirmed; 2 (FP8 heads / all-reduce) not visible at this resolution
  (V2 not run, bar not met); 3 (lookup selection) measured at +0.04 on the learned average (2.505 → 2.547 on the same
  greedy text, lookup on → off); 4 (a missed structural difference) excluded at ±0.01.
- **Consequence:** the C1 planning gap to vLLM is not in the drafting pipeline. `WW_DRAFT_HEAD_FP8` (§5) has no case.

