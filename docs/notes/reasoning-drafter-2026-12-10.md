<!-- status: rejected
conclusion: Plan for a reasoning-tuned DSpark head (KL self-distillation of the 65 non-expert drafter tensors on target-generated planning/agent traces at T = 1). No training script exists in the pack, but DeepSeek's reference `inference/model.py` has the DSpark forward (forward-only, TileLang kernels); a trainable PyTorch port with FP4-dequantized frozen experts is the main build (3-4 days). Estimated 10-13 engineering days and ~26-43 h of production downtime (pilot 2M tokens first, full run 20-30M tokens); GO = held-out planning prose at T = 1 from 1.26 to >= 2.0 accepted per drafted step with code no worse than -0.2. Biggest unknown: whether prose acceptance is data-limited or entropy-limited; the pilot answers it before the full spend.
link: ../../benchmarks/experiment-ledger.md#open-items-2026-12-09
-->
# A reasoning-tuned drafter head: plan (2026-12-10)

CPU-only plan. No GPU, container or server was used. Branch `docs/next-levers` from `main` `31c23779`. Sources are
the repo, the pack at `/mnt/models/dsv41-flash-exl3/` (read only) and the Hugging Face cards of the pack and of
DeepSeek-V4.1-Flash-1017. Numbers marked *(est.)* are estimates; everything else is cited.

## 0. Summary

- **The problem.** In the live planning regime the loss is in drafted rounds, not in gated ones. The T = 1 prose bucket
  of the planning set drafts **1.26 accepted of 2.55 proposed** per drafted step and runs at **136 tok/s**; the gate
  empties only 2.7–2.8 % of solo steps ([planning set](../../benchmarks/reports/app-planning-20261210.md#planning-prose-against-code-in-the-reasoning-per-request-thinking-segment)).
  The code head was tuned on code and agentic tool use, and the released head is no better on prose (+0.01–0.02
  tokens; [speculation study §2](speculation-acceptance-study-2026-12-07.md#2-where-acceptance-is-lost)).
- **The plan.** Re-run the Diffbot recipe (KL fine-tune of the drafter's non-expert tensors against the target's
  next-token distributions) on target-generated reasoning traces shaped like the workload, then splice the result into
  the pack format and overlay it like `drafter-code-k7`.
- **What exists and what does not.**
  - There is no training, data-generation or drafter-eval script in the pack. `drafter-code-k7/README.md` describes the
    recipe in one paragraph and publishes no hyperparameters, data size or hardware.
  - DeepSeek's reference `inference/model.py` (in the pack) has the full DSpark forward. It is forward-only and runs
    on TileLang kernels without backward passes.
  - The engine already captures the drafter's features (layers 37–39) on every committed decode row and holds the
    target's full logits on every verify row. A dump flag gets training data out of generation without an extra forward.
- **Cost *(est.)*.** 10–13 engineering days. About **26–43 h of production downtime** (both cards): generation 13–19 h,
  training 5–15 h, pilot, evaluation and quality gate ~8 h. That is **~50–85 GPU-hours** on the two RTX PRO 6000.
- **Expected gain *(est.)*.** At the GO bar, prose requests at T = 1 go from ~2.26 to ~3.0 tokens per step at nearly
  the same step: about **+25–30 %** on planning prose (136 → ~170–175 tok/s) and about +15–25 % on the planning set
  overall. This is conditional on the bar being reachable, which the evidence does not establish (§6).
- **Staging.** Stage P (pilot: 2M tokens, ~4 h downtime) must show at least **+0.15 accepted per drafted step on
  held-out prose** before the full generation runs. That caps the loss at ~5–6 days and ~4 h of downtime.

## 1. What the drafter is (verified in code and in the pack)

| Item | Value | Source |
|---|---|---|
| Stages | 3 (`num_nextn_predict_layers: 3`), tensors `mtp.{0,1,2}.*`, shards 44–46 | pack `config.json`; `drafter-code-k7/model.safetensors.index.json` |
| Block | `dspark_block_size: 5` in config; the engine drafts width 9 solo / 7 batched with the code head | config; `WW_SPEC_K_SOLO=9`, `src/model.rs:52-72` (code = 7) |
| Input of a block | `[seed token, noise 128799 × (width − 1)]`, embedded and broadcast to the 4 hyper-connection streams | `src/draft.rs:213-220`; reference `DSparkBlock.forward_embed` (`inference/model.py:1131-1138`) |
| Target features | Layer **inputs** (not outputs) of layers **37, 38, 39**, mean over the 4 HC streams, concatenated: 3 × 5,120 per token | `dspark_target_layer_ids [37, 38, 39]`; reference `inference/model.py:1267-1269` ("reads the attention input of its target layers"); engine `src/batch.rs:828-833` (+ `:317-327` prompt lanes), kernel `native/residual.cu:418-431` |
| Feature path | `mtp.0.main_proj` (15,360 → 5,120) + `main_norm`, then each stage's `wkv` into a 128-row ring per stage (sliding window = 128) | `src/draft_attention.rs:13` (`WINDOW=128`), `observe` `:222-289` |
| Stage body | HC prepare → attention over ring + block → expand → prepare → MoE top-3 of 128 (EXL3 3-bit) + shared expert → expand | `draft.rs::forward_logits` `:436-472`; `src/moe.rs:8060` |
| Heads | `mtp.2.norm` → shared vocab head; rank-256 Markov head (bias from the previous token); confidence head on [hidden, Markov embed] | reference `:1080-1158`; `src/confidence.rs` |
| Overlay | `WW_DRAFTER=code` → `Weights::overlay_mtp(drafter-code-k7)`: replaces all 4,705 `mtp.*` tensors, shapes and dtypes must match | `src/runtime.rs:1742-1745`, `src/weights.rs:132-163` |
| Feature capture today | Decode: all 1 + k verify rows (`capture_features: draft.is_some()`), observed only for committed rows. Prefill: only the last 128 positions | `src/model.rs:2441`, `:2671-2677`, `:2236-2238`, `:2284` |

Trainable size, counted from the `drafter-code-fp8` headers: non-expert tensors are **0.64 G parameters** (0.565 G
FP8, 0.068 G BF16, 0.003 G F32). The routed experts are 13.6 G parameters (6.8 G packed FP4 bytes, 384 experts,
~35 M parameters each). In the EXL3 pack the experts are 3-bit trellis (13,315,584 B per target expert,
[roofline](../../benchmarks/reports/roofline.md); the drafter's are in the same format).

**Diffbot's recipe, as published** (`drafter-code-k7/README.md`, `docs/DRAFTER.md`, `drafter-code-fp8/README.md`):

- Fine-tuned from DeepSeek's released head. The loss is KL against the target model's next-token distributions on
  "code and agentic tool-use text". Only the 65 non-expert tensors change (attention incl. sinks, shared experts,
  router, norms, HC parameters, projection, draft heads), plus 25 FP8 block scales. The routed experts are unchanged
  EXL3. The head was "trained with its FP8 weights simulated in the forward pass".
- Result: acceptance 5.9 → 6.0–6.2 tokens per step on the 8x profile at k=7 (+0–4 % tok/s), and 6.43 → 6.50 at k=7
  on 2x (+1.4 %). Quality unchanged (GSM8K-200 98.5 %, HumanEval 96.3 %).
- **Not published:** dataset, token count, temperature of the traces, learning rate, steps, batch, sequence length,
  optimizer, hardware, hours. Every hyperparameter below is therefore a proposal.

**What this says about headroom.** Diffbot's fine-tune moved acceptance by only +0.1–0.3 tokens per step, on a domain
(code) where the released head was already strong. Prose is the opposite case: the head is weak there, so there may be
more to gain, or prose may simply be less predictable. §6 treats this as the main unknown.

## 2. Data

### 2.1 Prompts

- **Held out, never trained on:** the planning set (4 tasks × 3 turns) and the default set (5 tasks) of
  `tools/app_build.py` (`PLANNING_TASKS` `:410`, `TASK_SETS` `:507`, frozen by sha in `tests/test_app_build.py`). They
  are the evaluation fixtures (§5).
- **Training prompts: synthetic variants of the same shapes.** A generator (`tools/drafter_data.py`, new) emits task
  specs on the `app_build` frame: v2 defaults (40k frozen history, thinking on, 4 requests per turn, canned tool
  results, 8,192 max tokens). The axes:
  - Domain × stack: web front-ends (React/Vue/Svelte/Three.js), APIs (FastAPI/Express/Go/Rust axum), CLIs, data
    pipelines, games, infra/IaC, mobile.
  - Turn type, weighted towards the low-acceptance regime: architecture with 2–4 options weighed (as in
    `plan-configurator-state`), concurrency or security review of an embedded module (as in `plan-fastapi-review`),
    migration plans (as in `plan-rust-async`), technical specs (as in `plan-dashboard-spec`), debugging plans, test
    plans. Then 1–2 code turns, so the code regime stays represented.
  - Harness shape: omp/Pi, Claude Code and Codex system prompts and tool schemas (public client text, no user data),
    thinking auto/on/effort levels.
- **Embedded code for review turns:** generated by the target itself in an earlier synthetic turn, or taken from
  permissively licensed public code. No private repos.
- **Privacy:** no user transcripts, no LiteLLM logs, no live session captures. All text is produced by the harness
  driving the model on synthetic prompts.
- **Mix *(proposal)*:** ~60 % planning/reasoning-heavy turns, ~40 % code and tool turns. The code share guards the GO
  bar's "code not worse than −0.2" (§5.3); Diffbot's data was code and agentic tool use only.
- **Volume:** at ~4.4k output tokens per request (B2 planning pass: 91,905 tokens / 21 requests), 30M tokens is
  ~6,800 requests, i.e. ~1,700 synthetic tasks of ~4 requests *(est.)*. Hold out 10 % of the synthetic tasks, split by
  task family, as an in-distribution validation set.

### 2.2 How many tokens

- **Proposal: 20–30M output tokens for the full run, 2M for the pilot.** The brief's 20–50M range is the plausible
  band. Diffbot's own count is unpublished.
- Reasons for the low end:
  - The trainable part is small (0.64 G parameters) and starts from a trained head.
  - Feature storage scales with tokens (§3.3): 50M tokens is ~770 GB even in FP8.
  - Generation is the dominant downtime cost (§2.4).
- Go to 50M only if the pilot's learning curve (held-out acceptance against tokens seen, at 0.5/1/2M) is still rising
  at 2M with no sign of flattening.

### 2.3 Temperature: train on sampled trajectories with soft targets

- **The labels do not depend on the sample.** The loss is KL to the target's full next-token distribution at each
  position, so temperature only decides which *contexts* the drafter is trained on.
- **Production is T = 1.** omp, Claude Code, Codex and opencode send temperature 1, and the engine defaults to 1 when
  the field is absent ([spec-sampling §1](spec-sampling-2026-12-10.md#1-motivation)). The drafter sees sampled
  contexts, which have higher entropy and less repetition than greedy chains. A head trained only on greedy text would
  be trained off-distribution for live traffic.
- **For the shipped greedy draft at T = 1**, a drafted token x is accepted with probability p(x), so the head should
  put its argmax on the target's mode. Forward KL(p‖q) does that.
- **If `WW_SPEC_SAMPLING` is adopted**, acceptance per position is Σ min(p, q) = 1 − TV(p, q)
  ([spec-sampling §2](spec-sampling-2026-12-10.md#2-what-the-engine-did-and-why-it-was-already-exact)), and KL bounds
  TV (Pinsker). So KL training also serves the sampled-draft path.
- **Mix *(proposal)*:** 75 % T = 1 trajectories, 25 % T = 0. The T = 0 share keeps the greedy harness numbers (the
  identity-gated fixtures) honest.
- **Target logits at T = 1**, i.e. raw logprobs. Store the top-64 plus the tail mass and compute KL on top-64 + one
  tail bucket, the same lower-bound construction as the pack's `recipe/kl/` protocol.

### 2.4 Generation cost on this box

| Source of the rate | Aggregate decode tok/s | Note |
|---|---:|---|
| C1, planning set, T = 1 | 160.9 | [planning set](../../benchmarks/reports/app-planning-20261210.md) |
| C3, app fixture, ~50k, T = 0 (sum of per-client decode) | 406.9 | 126.8 + 147.1 + 133.0, [app baseline](../../benchmarks/reports/app-baseline-20261209.md#concurrency-1-pass-each) |
| C6 short decode | 777.7 | [BENCHMARKS.md](../../BENCHMARKS.md) |
| **Assumed for generation (C6 at ~40–60k, T = 1)** | **~500 *(est.)*** | between C3 at ~50k and C6 short; T = 1 costs −13 to −18 % per step on these sets |

- **Generation time** at 500 tok/s, +15 % for prefill and turn overhead (prefill share 5–18 % in the C3 jsonl):
  2M tokens ≈ 1.3 h; 20M ≈ 12.8 h; 30M ≈ 19 h *(est.)*.
- **The run needs production down or a harness boot.** The dump flag (§3.2) is boot-only, and the box has one TP2
  server: generation can only run when `white-whale` is not serving. It can be split into night windows: the harness
  `EXIT` trap restores production (`model-cli switch white-whale`), as in sessions B and B2.

## 3. Features: extraction

### 3.1 What a training example needs

For an anchor position t of a sequence x, with block width W ∈ {7, 9}:

- Features F at positions max(0, t − 127) … t: the layer-37/38/39 inputs, 3 × 5,120. These fill the 128-row window.
- Token x_t (seed) and x_{t+1} … x_{t+W−1}. The Markov head is teacher-forced with these, as in the reference
  `forward_head`.
- The target distribution p(· | x_{≤t+i}) for i = 0 … W−1 (top-64 + tail).
- Optional: the target argmax at those positions (for greedy acceptance labels and the confidence head).

### 3.2 Extraction in the decode path (recommended): `WW_DRAFT_DUMP=dir`, default off, boot-only

- **Decode already computes everything needed.** Features are captured for all verify rows, the committed rows are
  known after `verify_proposals`, and every verify row has full target logits.
- **The flag adds, per committed row:**
  - D2H of the feature row (30 KiB BF16, or 15 KiB FP8 with a per-row scale);
  - a top-64 select over the row's logits, at T = 1 regardless of the request's sampling temperature;
  - the committed token id.
- **For each request, the last 128 prompt positions** (prefill already observes them, `src/model.rs:2236-2238`) go to
  disk with the same layout, so the window of the first output tokens is complete.
- **Cost *(est.)*.** ~4 committed rows per step × 30 KiB ≈ 120 KiB per step per session, ~15–20 MB/s at 500 tok/s:
  negligible next to the NVMe. The top-64 select is one small kernel per step on rows that already exist.
- **Identity.** None. Off by default; when on, it only reads buffers after the step's verification. It still gets
  a hash check on the default set at T = 0 (`f734cd21075a`).
- **Engineering *(est.)*: 1.5–2 days** (writer thread, file format, select kernel, test on the model-free paths).

**Alternative: teacher-forced prefill extractor.** A prefill mode that dumps features and top-64 logits for *every*
prompt position. It would allow re-extraction from stored transcripts without regenerating, but it needs the vocab
head on every row (today only the last) and a dump in the prompt lanes. That is 2–3 days *(est.)*, and since
generation already yields the data, it is not needed for this plan.

### 3.3 Storage

| Tokens | BF16 features (30 KiB) | FP8 + scale (15 KiB) | Top-64 targets (384 B) |
|---|---:|---:|---:|
| 2M (pilot) | 61 GB | 31 GB | 0.8 GB |
| 20M | 614 GB | 307 GB | 7.7 GB |
| 30M | 922 GB | 461 GB | 11.5 GB |
| 50M | 1.54 TB | 768 GB | 19 GB |

- `/mnt/models` has 1.3 TB free; `/home` has 226 GB free (`df`, 2026-12-09). So: FP8 features on `/mnt/models` for
  the full run, BF16 for the pilot.
- **Unknown: whether FP8 feature storage hurts.** The pilot measures it: the offline eval (§5) is run on held-out data
  with BF16 and with FP8-roundtripped features, and the full run stores FP8 only if the gap is < 0.02 accepted per
  step.

## 4. Training

### 4.1 Objective

- **Main loss.** For each anchor and each block position i = 0 … W−1: KL(p_target,i ‖ q_i) over top-64 + tail, where
  q_i is softmax(base logits_i + Markov bias(x_{t+i})). This is the Diffbot objective, applied at every block
  position, not only +1..+3: the engine drafts 7–9 positions and the marginal positions 8–9 still land ~0.49
  ([speculation study §2](speculation-acceptance-study-2026-12-07.md#2-where-acceptance-is-lost)).
- **Position weighting *(proposal)*:** w_i = P(the chain reaches i), estimated from the current head's acceptance
  curve. Early positions dominate the value; the first-token miss is the largest loss (~18 % of rounds at C1).
- **Confidence head (auxiliary, weight ~0.1):** BCE of `confidence_head.proj` against "position i accepted given all
  earlier positions accepted" (greedy: draft argmax = target argmax). It is one of the 65 tensors.
  - If it is not retrained, its calibration drifts with the new logits and the production gate (`fixed:0.4+survival:0.2`
    solo, `fixed:0.5+survival:0.2` batched) is tuned to the old head.
  - Either way the gate must be re-checked with `confidence_replay.py` on a new trace (§5).
- **Anti-forgetting (weight ~0.1):** KL(q_code-head ‖ q_new) on the code share of the data, so code acceptance stays
  within −0.2.

### 4.2 Which tensors

- The same 65 non-expert tensors Diffbot trained, initialised from `drafter-code-k7` (not the released head: the code
  head is the production head and is better on code; it is no worse on prose).
- **Frozen:** the routed experts (EXL3 in serving, FP4 in the original format), the shared vocab head and the
  embedding. The embedding and head are the target's own (`mtp[-1].head = self.head`, reference `:1215-1216`); they
  must stay frozen because the target uses them.
- **FP8 simulated in the forward** (fake-quant with straight-through gradients, 128×128 block scales) for the tensors
  stored as FP8, as Diffbot did.

### 4.3 Framework: a trainable PyTorch DSpark is the main build

- **No training script exists in the pack.** It has quantization (`recipe/quantize/quantize_mtp_exl3.py`: experts to
  EXL3, identity Hessian, ~9 min on one GPU; not a forward pass), KL capture (`recipe/kl/capture_server.py`, through a
  vLLM server) and benchmarks (`recipe/bench/`).
- **The base to start from: the reference `inference/model.py`.** It has `DSparkAttention` (`:1034`), the Markov and
  confidence heads (`:1080-1100`), `DSparkBlock` (`:1103`) and `forward_spec` (`:1278`). But it is
  `@torch.inference_mode()`, its docstring says nothing calls `forward_spec`, and its kernels are TileLang
  (`inference/kernel.py`) without backward passes:
  - `act_quant` / `fp8_gemm` → fake-quant in BF16 (STE).
  - `sparse_attn` over ≤ 128 + W keys → plain masked attention in PyTorch, which is tiny at this size.
  - `hc_split_sinkhorn` (20 iterations) → the same iterations in PyTorch, differentiable.
  - `fp4_gemm` for the frozen experts → dequantize the FP4 experts once to BF16 (13.6 G parameters ≈ 27 GB), then
    grouped matmuls that need input gradients only.
- **EXL3 vs FP4 experts.** Serving uses EXL3 3-bit experts quantized *from* the FP4 ones. Training against FP4 experts
  is a small mismatch, the same one Diffbot accepted. EXL3 dequant in PyTorch (trellis decode) is possible via
  exllamav3's kernels, but adds a dependency and 1–2 days *(est.)*. Not proposed; the offline eval uses the engine's
  own drafter outputs as the parity reference (§4.5).
- **Parity test, required before training.** On dumped features, the PyTorch forward (with FP4 experts) must reproduce
  the engine's drafter logits within a tolerance to be set from the pilot (top-1 agreement ≥ 99 % per position, KL <
  1e-3 *(proposal)*). The engine's own capture provides the reference: `WW_DRAFT_DUMP` can write the drafter's chosen
  tokens per round as well.
- **Effort *(est.)*: 3–4 days** for the port and the training loop, plus 0.5–1 day for the parity test. The data
  loader slices contiguous sequences, computes `main_proj`/`wkv` for the window once per chunk and runs all anchors of
  the chunk, as the reference prefill seeds the window.

### 4.4 Hyperparameters *(proposals; none are published)*

| Item | Proposal | Reason |
|---|---|---|
| Optimizer | AdamW, β (0.9, 0.95), wd 0, grad clip 1.0 | standard for fine-tunes |
| LR | 2e-5 peak (sweep 1e-5 / 5e-5 on the pilot), cosine, 200 warmup steps | starts from a trained head |
| Batch | ~256 anchors × W positions per step (W ∈ {7, 9}, 50/50) | the engine runs 9 solo, 7 batched; the block is non-causal, so width matters |
| Anchors | every 2nd position of each output sequence | neighbouring anchors are near duplicates |
| Epochs | 1–2 over 20–30M tokens | small trainable part |
| Precision | BF16 compute, FP32 master weights and Adam states | |

### 4.5 Memory and time

- **Memory *(est.)*, one RTX PRO 6000 (97.9 GiB):**
  - frozen BF16 experts: 27 GB;
  - trainable 0.64 G parameters × 16 B (BF16 weights, FP32 master, two FP32 moments, FP32 gradient): 10 GB;
  - frozen embedding and head: 2 × 1.3 GB;
  - activations: the logits are W × 129,280 × 4 B ≈ 4.7 MB per anchor at W = 9, so ~1.2 GB per 256 anchors.
  - Total: about 40–50 GB. It fits one card, and two cards run data-parallel.
- **The cards are not available while production runs.** Production holds both cards (TP2, KV pools, 80 GiB MoE cache
  each). GPU 0 (RTX 5080, 16 GiB) is the desktop plus Winnow (~12.1 GiB) and is too small. Training therefore needs
  production down.
- **Compute *(est.)*.** Active parameters per drafted position:
  - ~0.21 G non-expert per stage;
  - 3 routed experts × 35 M = 0.11 G per stage;
  - the 0.66 G vocab head once.
  - That is ~1.6 G per position, so ~6 × 1.6 G × 9 ≈ 86 GFLOP per anchor for forward and backward.
  - At 15 M anchors per epoch (30M tokens, every 2nd position): ~1.3 EFLOP.
  - At an assumed 60–120 TFLOP/s per card actually achieved (eager PyTorch, small GEMMs): **3–6 h per epoch on both
    cards**, 5–15 h for 1–2 epochs including evaluation passes.
  - This is the least certain number in the plan; the pilot measures it.

### 4.6 Packaging

- **Write the trained tensors in pack format:** FP8 e4m3 with 128×128 block scales (the 25 scale tensors), BF16/F32
  as stored. Copy the EXL3 experts and every other tensor of `drafter-code-k7` unchanged.
  `Weights::overlay_mtp` requires all 4,705 tensors with the same shapes and dtypes. **0.5 day.**
- **Engine:** `WW_DRAFTER=code` resolves to the fixed directory `drafter-code-k7` (`src/runtime.rs:1742`). Add
  `WW_DRAFTER_DIR=<path>` (boot-only, default unset) so candidate heads can be overlaid without replacing files in the
  pack. **0.5 day** with the config docs.

## 5. Evaluation without GPU retraining loops

### 5.1 Why the existing tools are not enough

- `WW_SPEC_PROBE`, `confidence_replay.py` and `gate_lever_replay.py` replay **recorded** rounds of the deployed head:
  gate policies over its traced confidences, never a different head's proposals. No tool re-runs the DSpark head on
  transcripts.
- A new head needs its own proposals, so the evaluator must run the drafter forward.

### 5.2 `tools/drafter_eval.py` (new, ~1 day)

- **Input:** dumped held-out sequences (features, committed tokens, target top-64, target argmax) and one or more
  heads (pack-format directories). It runs the PyTorch forward of §4.3 (inference only, one GPU), or on CPU for a
  small shard.
- **Round walk.**
  - **Greedy, exact.** Under greedy verification the committed sequence does not depend on the drafter (identity: the
    hashes are batch- and head-invariant). So on a T = 0 held-out transcript the evaluator can walk the true rounds:
    1. start at a position s and draft W from the window;
    2. apply the production gate policy to the head's confidences (`fixed:0.4+survival:0.2`, solo);
    3. take accepted a = the leading matches with the target argmax, capped at the kept length k;
    4. the next round starts at s + a + 1.
  - This reproduces the engine's drafted-round counters for the learned source.
  - Lookup rounds (`WW_PROMPT_LOOKUP`, output lookup) are taken from the dump's round sources and held fixed. They are
    3 % of planning tokens (visible segment) per B2.
  - **T = 1, expected value.** On T = 1 transcripts, the per-round expected accepted length of the plain rule is
    Σ_j Π_{i≤j} p(x̂_i), with x̂ the head's greedy chain and p from the stored top-64 (0 outside it). For
    `WW_SPEC_SAMPLING` it is the analogous product of (1 − TV) terms. These are expectations along a fixed trajectory,
    so they are approximate (the trajectory itself depends on the draws).
- **Output:** accepted/proposed per drafted step, per bucket (prose < 15 % code, mixed, code ≥ 50 %, by the line
  heuristic of `scripts/requests.py` in the B2 results), at W = 9 solo and W = 7 batched. Also the first-position miss
  rate, the acceptance curve by depth and the confidence-head calibration (reliability table).
- **Calibration gate for the tool itself:** with the current code head on the B2 planning greedy transcripts, it must
  reproduce the probe's thinking-segment **2.31 / 3.47** (T = 0) within ±0.1 accepted per step, and the prose bucket's
  1.73 / 2.76. If it cannot, the offline numbers are not trusted and every candidate needs a GPU boot.

### 5.3 GO bar (engine measurement, after the offline screen)

Fixtures: `app_build.py --tasks planning` and `--tasks default`. They are held out and never trained on.

| Metric | Today (code head) | GO | Source of today |
|---|---:|---:|---|
| Planning, T = 1, prose bucket, accepted per drafted step | 1.26 | **≥ 2.0** | B2 |
| Planning, T = 1, all thinking, accepted per drafted step | 1.74 | report (expect ≥ 2.3) | B2 |
| Planning, T = 0, all thinking | 2.31 | report | B2 |
| Default set, T = 0, thinking (code-heavy), accepted per drafted step | 3.22 | **≥ 3.02** (−0.2) | B2 re-derived from session B |
| Default set, T = 1, log acc per round | 2.60 | ≥ 2.40 | B2 |
| C1 decode tok/s, planning T = 1 | 160.9 | report; expect ≥ +15 % | B2 |
| Quality | GSM8K-200 98.5 %, HumanEval 96.3 % (pack, k=7) | unchanged within noise | `drafter-code-k7/README.md` |
| Gate replay (`confidence_replay.py` on a trace boot with the new head) | production policy | best policy within +1 % of the chosen one | [gate policy note](confidence-gate-policy-2026-12-07.md) |

- **Identity is not a criterion.** Greedy verification commits the target's argmax whatever is proposed, so T = 0 hashes
  must stay equal to the references (`2bb91304ddcd` planning, `f734cd21075a` default). That is a regression check of
  the overlay, not of the head. At T = 1 outputs differ run to run but are valid draws, since verification is exact.
- **Expected value at the bar *(est.)*.** Prose tokens per step ≈ 1 + accepted ≈ 2.26 → 3.0 (+33 %). The step grows
  by ~0.5 verify rows × ~1.0 ms (rows at C1, [speculation study §1.4](speculation-acceptance-study-2026-12-07.md#14-the-cost-side-rows-per-step-and-the-marginal-row))
  on ~16.7 ms (−3 %). Net about +28 % on prose requests (136 → ~175 tok/s).

### 5.4 Kill criteria

1. **Parity:** the PyTorch forward cannot match the engine drafter (top-1 agreement < 99 % per position) after 1 day of
   debugging → stop. The offline eval and training are then not trustworthy.
2. **Tool calibration:** `drafter_eval.py` misses the B2 probe numbers by > 0.1 → GPU-boot evaluation only. This
   doubles the downtime of each candidate; continue only to the pilot.
3. **Pilot (2M tokens):** held-out prose, T = 1 expected accepted per drafted step improves by **< +0.15** over the
   code head, at the best of three learning rates → stop. Record in the ledger that prose acceptance is not
   data-limited at this scale.
4. **Pilot learning curve:** flat between 1M and 2M tokens with the gain < +0.3 → do not scale to 20–30M (the GO bar
   needs +0.74).
5. **Full run:** held-out prose < +0.4 offline → do not boot. Engine GO bar missed (< 2.0 prose, or code < −0.2) →
   keep the code head and archive the candidate.
6. **Quality or identity regressions** (T = 0 hash change; GSM8K/HumanEval outside noise) → reject. A hash change
   means a bug in the overlay or the flag, since the head cannot change greedy outputs.

## 6. Unknowns, and what answers each

| Unknown | Why it matters | Answered by |
|---|---|---|
| **Is prose acceptance data-limited or entropy-limited?** | The released → code fine-tune moved code acceptance by only +0.1–0.3; prose may be intrinsically low (essay at T = 0: 0.79 accepted per step in the live probes) | Pilot learning curve (kill 3, 4) |
| Diffbot's data size, temperature, hyperparameters | Sets the scale of the run | Not published; the pilot sweep stands in |
| Generation rate at C6, ~50k, T = 1 | Downtime estimate (±50 %) | First hour of the pilot generation |
| Training throughput of eager PyTorch with dequantized experts | 5–15 h estimate | Pilot training |
| FP8 feature storage | Halves storage; accuracy unknown | Pilot A/B (§3.3) |
| Effect of the noise-token block width (config 5, served 7/9) | The head may need per-width training | Offline eval at W = 7 and 9 |
| Gate recalibration | Production policy tuned on the old head | Trace boot + `confidence_replay.py` |
| Interaction with `WW_SPEC_SAMPLING` | If adopted, q's calibration matters more than its argmax | Eval both rules offline (§5.2) |
| How well the planning set stands in for live sessions | Live ~1.07 accepted per step, fixture prose 1.26 | B2 says within ~0.2; a live probe boot would confirm |

## 7. Stages, days and downtime

| Stage | Work | Days *(est.)* | Production downtime *(est.)* |
|---|---|---:|---:|
| 0 | `WW_DRAFT_DUMP` + `WW_DRAFTER_DIR` (default off), tests; synthetic task generator | 2.5–3.5 | 0 |
| 1 | PyTorch trainable DSpark port, parity harness; `drafter_eval.py`; pack writer | 4.5–6 | 0 |
| P | Pilot: generate 2M tokens (BF16 + FP8 features), parity on real dumps, 3 LR arms, offline eval, kill 1–4 | 1.5 | ~4 h (gen 1.3 h, training ~2 h on two cards, checks) |
| 2 | Full generation 20–30M tokens (night windows) | 0.5 (operator) | 13–19 h |
| 3 | Training 1–2 epochs, offline eval, kill 5 | 1 | 5–15 h |
| 4 | Engine evaluation: overlay boot, planning/default at T = 0 and 1, trace boot + gate replay, quality gate | 1 | ~4 h |
| **Total** | | **10–13** | **~26–43 h ≈ 50–85 GPU-hours (two cards)** |

If the pilot kills the plan: ~8–10 days and ~4 h of downtime spent, and the ledger gets a measured answer to "is prose
drafting data-limited". The repo has never had that answer.

## Sources

- [Planning set report (B2)](../../benchmarks/reports/app-planning-20261210.md),
  [app baseline (B)](../../benchmarks/reports/app-baseline-20261209.md),
  [speculation study](speculation-acceptance-study-2026-12-07.md) §2, §3b2,
  [spec sampling](spec-sampling-2026-12-10.md), [tree low-confidence §3.3](tree-speculation-lowconf-2026-12-09.md),
  [confidence gate policy](confidence-gate-policy-2026-12-07.md).
- Pack (read only): `drafter-code-k7/README.md`, `drafter-code-fp8/README.md`, `docs/DRAFTER.md`, `config.json`,
  `inference/model.py`, `inference/kernel.py`, `recipe/quantize/`, `recipe/kl/README.md`.
- Hugging Face: `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` (the card points to `docs/DRAFTER.md`; no
  training details) and `deepseek-ai/DeepSeek-V4.1-Flash-1017` (no DSpark details on the card; recommended sampling
  T = 1.0, top_p 1.0).
- Engine: `src/runtime.rs:1742-1745`, `src/weights.rs:132-163`, `src/draft.rs`, `src/draft_attention.rs`,
  `src/batch.rs:317-327, 828-833`, `native/residual.cu:418-431`, `src/model.rs:52-72, 2236-2284, 2441, 2671-2677`.
