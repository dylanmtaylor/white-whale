<!-- status: promoted
conclusion: WW_SPEC_SAMPLING (default off, runtime-switchable) implements the exact speculative-sampling rule for temperature > 0: the learned chain is drawn from the drafter's own q (full Markov-biased row at every position, so no lossy fallback is needed) at the length the gate chose on the greedy chain, and verified on device (accept min(1, p/q), else a residual draw). CPU distribution tests pass (chi2 7.6-11.8 at df 7, two-position chain 21.2 at df 24); the lossy p-resample variant is measurably biased (chi2 28,350, TV 0.17). Key caveat: the greedy draft under the plain rule is already exact and optimal for a deterministic draft, so the gain depends on sum min(p,q) > p(argmax q), i.e. on drafter calibration; GPU (session C): kernels pass (0/500 rows, chi2 6.42), greedy byte-identical, T = 1 planning +3.4/+6.7 %, default +7.1/+10.8 %, C2 +1.6 %, C3 flat in the control spread, distribution and GSM8K gates pass, fallback_resamples 0: promoted. Adaptive draft (WW_SPEC_SAMPLING_ADAPTIVE_TAU, session F): kernels pass (full 129,280 vocabulary), greedy untouched, distribution gate passes; tau 0.9 gains on the default set (+1.4 to +5.8 %, two seeds) but planning is below both controls (-1.1/-1.5 %, thinking tokens/step 2.79 -> 2.69); tau 0.7 worse; not promoted, flag stays unset.
-->
# Speculative sampling for temperature > 0 (2026-12-10)

CPU-only implementation. Branch `perf/spec-sampling` from `main` `f50ed35e`. No GPU, container or server was used.
Bracket plan: [spec-sampling-bracket](../../benchmarks/harness/plans/spec-sampling-bracket.md).

## 1. Motivation

Measured 2026-12-10 on production: accepted drafts per step with thinking on, temperature 0 vs 1: planning text
1.43 vs 1.10, prose 0.79 vs 0.59, code 5.6 vs 5.9. Claude Code, omp, Codex and opencode send temperature 1, and the
engine defaults to 1 when the field is absent (`src/api.rs`, `prepare`).

## 2. What the engine did, and why it was already exact

Under temperature > 0 the target draws one token per verify row (`Session::scores` → `Runtime::sample_logits`,
Gumbel-max keyed by (id, row, seed)) and `verify_proposals` accepts draft token x iff the draw equals it. The drafter is
greedy: `ds4_markov` takes the argmax of the Markov-biased logits at each position. For such a deterministic draft
(q = δ_x) this **is** the speculative-sampling rule: x is accepted with probability p(x), and on rejection the committed
token is the target's draw conditioned on ≠ x, which is norm(max(0, p − δ_x)). No lossless rule can do better for a
fixed x: the committed token must equal x with probability exactly p(x). So the drop from 1.43 to 1.10 is not a
verification defect; it is the price of a point-mass draft on high-entropy text.

The gain needs a **sampled** draft. With x ~ q and the rule below, a position accepts with probability
Σ_v min(p(v), q(v)) = 1 − TV(p, q). For a calibrated drafter on high-entropy text that is well above p(argmax q) (two
equally likely tokens: 1.0 vs 0.5). It can also be **below** it: where the target is peaked and the drafter is not
(p = (0.9, 0.1), q = (0.6, 0.4): 0.7 vs 0.9), which is the code risk. `WW_SPEC_SAMPLING_DRAFT_TEMP` < 1 sharpens q
towards the greedy draft (q → δ_argmax as it goes to 0, which is today's path), so the bracket can find a setting that
keeps code flat.

## 3. The rule as implemented

Per draft position i of a learned round (session temperature T > 0, flag on):

- **q_i is known in full at every position.** The DSpark block computes base logits for all K positions in one pass
  (seed + mask tokens, independent of the drafted tokens); the Markov head adds a rank-256 bias that depends only on
  the previous token. `ds4_markov_sample_batch` recomputes the full row base_i + Markov(x_{i−1}) with the **drawn**
  x_{i−1} (read on device, no host sync), writes it to a per-round buffer (L × 129,280 floats), and draws x_i from
  softmax(row / tq), tq = T × `WW_SPEC_SAMPLING_DRAFT_TEMP`, by Gumbel-max (Philox key (id, i, 0, 0), a draft seed
  drawn from the session's rng). It is batched across the step's sampled sessions: per position one launch computes
  every active session's row (the Markov head is read once for all of them, each session's source embedding in shared
  memory), one scores and one reduces them, and the step has one id read-back. A nonfinite Markov-biased value is
  stored as −inf and is never drawn (Q = 0 there in the verification, so the rule stays exact); only NaN (an invalid
  source) or a row with no finite entry fails the chain. So the exact rule applies at the first position (the Markov row with the anchor) and
  at every deeper one. The "only q(x) known, resample from p" fallback the task allowed for is **not needed and not
  shipped**; its bias is measured in the tests (§6) to document why.
- **The length is fixed before the draw.** The confidence gate reads the drafted ids (the confidence head embeds
  them), so gating a sampled chain would condition each kept x_i on the gate passing and bias it. The drafter
  therefore runs exactly as before (greedy chain, gate, batch budgets, levers, tree decision) to choose L, and
  `draft::sample_chains` then draws a fresh chain of length L. L does not depend on the drawn tokens, so each x_i is
  distributed exactly as q_i given the drawn prefix. Consequence: the gate, the batch budgets, the levers and the
  confidence trace (`WW_CONFIDENCE_TRACE` lines) are all computed on the **greedy** chain while the committed tokens
  are **sampled**; a trace line pairs greedy confidences with sampled tokens, and the gate's calibration (tuned on
  greedy acceptance) is only a length heuristic here. Cost: one more Markov-head pass per draft position, shared by
  all sampled sessions of the step (§5).
- **Verification** (`ds4_spec_verify`, one block of 256 threads per row, one launch, one 2 × rows read-back): with
  P = softmax(p_i / T) and Q = softmax(q_i / tq) (online max/sum over the vocabulary), accept iff u_i · Q(x_i) < P(x_i)
  (u_i keyed (i, 0, 2, 0)), i.e. with probability min(1, P/Q); always draw the residual token by Gumbel-max over
  log(P − Q) where positive (keys (v, i, 1, 0)); the bonus row draws from P with exactly `ds4_sample`'s formula and key.
  The host scan (`spec_sampling::scan`) commits the accepted prefix and the first rejection's residual token, or the
  bonus token; an accepted EOS ends the round as in `verify_proposals`. Seeds: one fresh u64 per round from the
  session rng (the plain path draws one per round as well).
- **Split logits** (`WW_SPLIT_ARGMAX=1`, production): sampled sessions sit out the batched split selection
  (`preselect_split`) and their rows are gathered to the owner (`ds4_split_gather`, ~260 KB per row over the link).
- **Unchanged:** greedy sessions (no rng draw, no sampling: byte-identical with the flag on), lookup drafts and
  target-only rounds (deterministic drafts: the plain rule is already exact and optimal), tree rounds (the chain is
  dropped).
- **Plain-rule fallback** (`Mode::Plain`, counted as `fallback_resamples` on rejection): if the stored chain does not
  match the proposal, the logits arrive as preselected ids or the rows live on another device, the round is verified
  with the old rule, which is exact for *any* draft (the committed token is always the target's own draw). It is a
  lower-acceptance path, never a biased one. By construction it should not fire.
- **Runtime switch:** the flag is read once per step at proposal time; the round's verification follows the chain
  stored in `DraftState::spec_sampling` (cleared at every proposal, taken at every verification), never the flag. A flip
  between steps therefore cannot mix rules within a round.
- **Determinism:** the request `seed` field (new; any wire; a negative or non-integer value is a 400) seeds the session
  rng (`StdRng::seed_from_u64`), with the flag on **or off** (it also fixes the plain path's target draws); without it
  the rng is seeded from entropy as before (request ids are not replayable, so hashing them would add nothing). Given
  the same logits, the same seed reproduces every draft and target draw. Outputs differ from the flag-off path (both
  are valid samples of p).

## 4. Flags and counters

- `WW_SPEC_SAMPLING=0|1` (default 0), `WW_SPEC_SAMPLING_DRAFT_TEMP` in (0, 4] (default 1): both runtime-switchable
  (`/admin/flags`), validated at boot.
- `/metrics` `spec_sampling`: `steps` (learned rounds verified with a sampled chain), `proposed`, `accepted`,
  `residual_resamples` (rounds ending on a residual draw), `fallback_resamples` (rejections under the plain fallback).
  Present while the flag is on or once counted. The per-request `speculative source=learned` line gets a
  `spec_sampling steps=… proposed=… accepted=… residual_resamples=… fallback_resamples=…` suffix.

## 5. Costs (estimates, unmeasured)

Per step with S sampled sessions and longest chain L: L × (one Markov-row launch over all S sessions, reading the
129,280 × 256 bf16 head once, ~66 MB, ≈ 45–60 µs, plus S small dot products per vocabulary row; one scoring and one
reduction launch over S rows) and one id read-back, i.e. draft_ms + ≈ L × 0.05–0.07 ms per **step**, growing only
mildly with S (not L × 0.05 ms per session, which a per-session loop would cost: ~2.5–3 ms at six sessions). Held
memory: 517 KB × L of q rows per sampled session until verification (pooled, outside the decode arenas; ~50 MB for six
sessions at L = 16). Verification: one kernel per session (L + 1 blocks, each reading two rows twice, ~20–40 µs)
replacing the sample kernel; for split logits a gather of L + 1 half rows. The C2/C3 arm of the bracket checks the
multi-session cost before promotion.

## 6. Tests (CPU, `src/spec_sampling/tests.rs`; reference arithmetic = the kernels' Philox keys and formulas)

| Test | Result |
|---|---|
| Philox4x32-10 known answers (Random123) | pass (the reference equals curand's generator) |
| drafter draws vs q (200k, df 7) | chi2 5.10 (tq 1), 5.51 (tq 0.6); critical 29.88 at α = 1e-4 |
| exact rule, committed tokens vs p (200k, df 7) | chi2 7.99 (T 1/1), 11.42 (0.7/0.7), 7.59 (1/0.5), 11.84 (1.3/1); TV ≤ 0.0035 |
| lossy variant (accept min(1,p/q), resample from p) | chi2 28,350, TV 0.169 (token 0 +0.104, token 5 −0.090): biased, not shipped |
| acceptance vs Σ min(p,q) (200k) | 0.5814 vs 0.5818 (T 1), 0.5165 vs 0.5174 (T 0.7), within 4σ; the plain rule on a sampled draft would give 0.18 / 0.23, the greedy draft 0.25 / 0.31 |
| nonfinite drafter entry (−inf, 200k) | never drawn; draws vs q chi2 7.63 (df 6), committed vs p 14.03 (df 7); NaN / all −inf rows fail |
| two-position fake engine (dependent p2, q2; full rounds through `scan`, 200k) | joint chi2 21.24 at df 24 (critical 66.62), TV 0.0035, 0.66 accepted/round |
| greedy identity | temperature 0 or flag off: no request, no rng draw; nothing stored → plain rule |
| seed reproducibility | same seed → identical rounds; different seed → different |
| runtime switch | a flip after proposal keeps the stored round on the exact rule; next proposal plain; mismatch/selected/foreign device → plain |

GPU (ignored, `tools/test_gpu.sh spec_sampling_kernels`): `ds4_spec_verify` vs the reference row by row on random
4,096-wide rows (≤ 1 % rows may differ by float ULPs), the device committed-token histogram (20k, chi2 < 29.88), and
`ds4_markov_sample`'s rows (vs a CPU Markov bias, 1e-3; a −inf and a +inf base entry) and draws (the reference on the
kernel's own rows), and a batch of three sessions (lengths 4/2/3) bit-identical to three single-session calls.

## 7. GPU result (session C, 2026-12-10): promoted

[Report](../../benchmarks/reports/session-c-20261210.md).

- **Kernels and identity:** `spec_sampling_kernels` 0/500 verify rows differ, χ² 6.42. Every greedy hash is unchanged
  with the flag on.
- **T = 1, C1, seeded, C/X/C:**
  - planning 149.4 / 159.5 / 154.2 tok/s; thinking 1.45 → 1.79 accepted per step; +0.9 ms implied step;
  - default 196.6 / 217.9 / 203.5;
  - sampled acceptance 0.62 / 0.69 per proposed against the controls' 0.55 / 0.60 (Σ min(p, q) is above the greedy
    rate: the drafter is not mis-calibrated at T = 1).
- **Concurrency:** C2 +1.6 %. C3 flat inside an 11 % control spread. Multi-session draft ms is flat or lower, so the
  batched draws cost nothing measurable.
- **Gates:** distribution χ² pass (high-entropy prompt, independent seeds: p 0.058 / 0.070 / 0.133); GSM8K-200 T = 1
  97.5 vs 98.5 %; `fallback_resamples` 0.
- **Draft temperature:** the 0.7 / 0.5 arms were not needed (no code-side loss).

## 8. Open

- The planning gain is about half the tokens-per-step gain: the +0.9 ms per C1 step (sampled draws, q-row writes, verify) is the cost to cut.
- C3 with a fresh prefix tier per pass, to firm up the flat reading.
- The confidence gate was tuned on greedy acceptance; under sampling the per-position acceptance is Σ min(p,q), so the
  gate's threshold may deserve a separate tuning once the bracket shows the new accepted/step.
- `tools/app_build.py` sends no `seed` (it notes that the engine ignored it); with the field honoured, a seeded T = 1
  run can be repeated for paired arm comparisons.

## Adaptive draft (`WW_SPEC_SAMPLING_ADAPTIVE_TAU`, branch `perf/adaptive-draft`, measured in session F: not promoted)

**Session F (2026-12-10, [report](../../benchmarks/reports/session-f-20261210.md#a-adaptive-draft-ww_spec_sampling_adaptive_tau)):**
GPU kernels pass (full vocabulary included), greedy hashes untouched, distribution gate passes, `fallback_resamples` 0.
τ = 0.9 takes 41 % (planning) to 55–60 % (default) of positions: default set +1.4/+2.2 % and +3.9/+5.8 % tok/s on two
seeds (tokens/step +6.5/+7.3 %), planning −1.1/−1.5 % (thinking tokens/step 2.79 → 2.69, per-position acceptance
unchanged); τ = 0.7 default −5.9/−6.6 %. The plan's rule (other set inside the control spread) is not met: the flag
stays unset.

Draw the token by argmax when max_v q_i(v) ≥ τ, else sample from q_i. The choice depends only on q_i (drafter state and
the drawn prefix), never on the target, so the effective proposal distribution is q'_i = δ_argmax when confident and
q_i otherwise, and the exact rule with q'_i in place of q_i (residual norm(max(0, p − δ_x)) = p without x, i.e. the plain
rule, on confident positions) stays exact. It keeps the greedy draft's acceptance p(argmax q) where the drafter is sure
(code) and takes Σ min(p, q) where it is not (thinking, prose).

- **Flag:** `WW_SPEC_SAMPLING_ADAPTIVE_TAU`, unset/empty = off, a value in (0, 1]; 1 = the pure sampled draft (the host
  passes "off": a near-one-hot row's float normaliser rounds to 1, so τ = 1 in the kernel would not be pure sampling).
  Runtime-switchable, read once per step in `draft::sample_chains` (not in the scheduler). τ compares max q at the
  **draft** temperature tq = T × `WW_SPEC_SAMPLING_DRAFT_TEMP` (the q the verification uses).
- **Where the decision is made:** `score_draft_rows` (the Gumbel pass over each q row) also reduces, with τ on, the
  row's argmax (raw value desc, id asc) and its online (max, Σ exp) normaliser per 256-column block; `finish_draft_rows`
  combines them and takes the argmax where 1/S ≥ τ. No extra vocabulary read and no extra launch: per entry one
  division and the warp/block (max, sum) combines; scratch grows to 3 planes of winners.
- **One-hot mechanism:** `finish_draft_rows` raises that one q entry to m + c, c = max(128 · tq, 1e-3 · |m| + 1e-3).
  Every other finite entry is then ≥ 128 below the max after the division by tq, so `expf` underflows to exactly 0 and
  `ds4_spec_verify` sees Q = δ_x exactly (Q(x) = 1/1). Unchanged verify path: accept iff u · 1 < P(x) (probability
  P(x)); residual = log(P − Q) over r > 0, i.e. every v ≠ x with its P (P(x) − 1 ≤ 0 is skipped); P(x) = 1 leaves an
  empty residual, and the kernel's existing "keep x" branch applies. One 4-byte store per argmax position instead of
  rewriting the 517 KB row; a NaN row still fails the chain. Overflow guard: if m + c or (m + c)/tq is not finite
  (|m| near FLT_MAX) the position samples instead (still q-only, still exact).
- **Counters:** `/metrics` `spec_sampling.adaptive_argmax_positions` / `adaptive_sampled_positions` (server-wide, from
  a per-position flag in the same id read-back; not on the per-request line, which the scheduler builds). Recorded at
  proposal time: positions of rounds later verified with the plain rule or dropped still count.
- **Tests (CPU, `src/spec_sampling/tests.rs`):** one-hot rows exactly one-hot in the verification arithmetic (5 rows ×
  4 temperatures, -inf entries, maxima 3e4); committed vs p at 200k (always argmax, always sampled, two 50/50-style
  mixes; df 7); acceptance on a peaked q (p(argmax) 0.944 vs Σ min 0.815) above the sampled rule, bit-identical
  outcomes on a flat q; τ = 1 = pure sampling; greedy and failed rows untouched; runtime switch; a two-position
  chained engine whose argmax/sample choice depends on the drawn prefix (df 24). GPU (ignored,
  `spec_sampling_kernels` part 4): decisions, rows and draws vs the reference on spiked rows, the one-hot row through
  `ds4_spec_verify` (20k, chi2 and acceptance ≈ P(x)); part 5: one session at the full 129,280 vocabulary (strided
  loops, multi-warp (max, sum) merge), decisions vs the CPU, and the verify histogram on a row the device raised.
- **CPU results** (`cargo test --release`, 569 pass in the bin, 7 adaptive tests): committed vs p chi2 4.93 (peaked,
  all argmax), 7.99 (flat, none), 5.88 / 8.42 (mixed τ 0.7 / 0.5), critical 29.88; chained engine chi2 24.43 at df 24
  (328k argmax / 224k sampled positions); peaked acceptance 0.9450 (p(argmax) 0.9445) vs sampled 0.8148 (Σ min 0.8151).
  The GPU test part 4 has not run.
- **Bracket:** [adaptive-draft-bracket](../../benchmarks/harness/plans/adaptive-draft-bracket.md) (C / X0.9 / X0.7 / C
  on planning + default, T = 1, same seeds; distribution gate once for X0.7).
