<!-- status: open
conclusion: WW_SPEC_SAMPLING (default off, runtime-switchable) implements the exact speculative-sampling rule for temperature > 0: the learned chain is drawn from the drafter's own q (full Markov-biased row at every position, so no lossy fallback is needed) at the length the gate chose on the greedy chain, and verified on device (accept min(1, p/q), else a residual draw). CPU distribution tests pass (chi2 7.6-11.8 at df 7, two-position chain 21.2 at df 24); the lossy p-resample variant is measurably biased (chi2 28,350, TV 0.17). Key caveat: the greedy draft under the plain rule is already exact and optimal for a deterministic draft, so the gain depends on sum min(p,q) > p(argmax q), i.e. on drafter calibration; GPU bracket pending.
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
  the previous token. `ds4_markov_sample` recomputes the full row base_i + Markov(x_{i−1}) with the **drawn** x_{i−1}
  (read on device, no host sync), writes it to a per-round buffer (L × 129,280 floats), and draws x_i from
  softmax(row / tq), tq = T × `WW_SPEC_SAMPLING_DRAFT_TEMP`, by Gumbel-max (Philox key (id, i, 0, 0), a draft seed
  drawn from the session's rng). So the exact rule applies at the first position (the Markov row with the anchor) and
  at every deeper one. The "only q(x) known, resample from p" fallback the task allowed for is **not needed and not
  shipped**; its bias is measured in the tests (§6) to document why.
- **The length is fixed before the draw.** The confidence gate reads the drafted ids (the confidence head embeds
  them), so gating a sampled chain would condition each kept x_i on the gate passing and bias it. The drafter
  therefore runs exactly as before (greedy chain, gate, batch budgets, levers, tree decision) to choose L, and
  `draft::sample_chains` then draws a fresh chain of length L. L does not depend on the drawn tokens, so each x_i is
  distributed exactly as q_i given the drawn prefix. Cost: one more Markov-head pass per draft position (as many as the
  greedy chain: one 129,280 × 256 bf16 matvec, ~66 MB of reads) plus one sampling reduction.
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
- **Determinism:** the request `seed` field (new; any wire) seeds the session rng (`StdRng::seed_from_u64`); without it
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

Per sampled round of L drafts: L × (Markov row + reduction) ≈ L × 45–60 µs at full bandwidth (doubles the Markov part
of drafting); 517 KB × L of q rows held until verification (pooled, outside the decode arenas; ~50 MB for six sessions
at L = 16); the verification kernel (L + 1 blocks, each reading two rows twice, ~20–40 µs) replacing the sample
kernel; for split logits a gather of L + 1 half rows. Expected total ≲ 1 ms per step at L = 9, against the +20–25 %
goal on planning text at T = 1.

## 6. Tests (CPU, `src/spec_sampling/tests.rs`; reference arithmetic = the kernels' Philox keys and formulas)

| Test | Result |
|---|---|
| Philox4x32-10 known answers (Random123) | pass (the reference equals curand's generator) |
| drafter draws vs q (200k, df 7) | chi2 5.10 (tq 1), 5.51 (tq 0.6); critical 29.88 at α = 1e-4 |
| exact rule, committed tokens vs p (200k, df 7) | chi2 7.99 (T 1/1), 11.42 (0.7/0.7), 7.59 (1/0.5), 11.84 (1.3/1); TV ≤ 0.0035 |
| lossy variant (accept min(1,p/q), resample from p) | chi2 28,350, TV 0.169 (token 0 +0.104, token 5 −0.090): biased, not shipped |
| acceptance vs Σ min(p,q) (200k) | 0.5814 vs 0.5818 (T 1), 0.5165 vs 0.5174 (T 0.7), within 4σ; the plain rule on a sampled draft would give 0.18 / 0.23, the greedy draft 0.25 / 0.31 |
| two-position fake engine (dependent p2, q2; full rounds through `scan`, 200k) | joint chi2 21.24 at df 24 (critical 66.62), TV 0.0035, 0.66 accepted/round |
| greedy identity | temperature 0 or flag off: no request, no rng draw; nothing stored → plain rule |
| seed reproducibility | same seed → identical rounds; different seed → different |
| runtime switch | a flip after proposal keeps the stored round on the exact rule; next proposal plain; mismatch/selected/foreign device → plain |

GPU (ignored, `tools/test_gpu.sh spec_sampling_kernels`): `ds4_spec_verify` vs the reference row by row on random
4,096-wide rows (≤ 1 % rows may differ by float ULPs), the device committed-token histogram (20k, chi2 < 29.88), and
`ds4_markov_sample`'s rows (vs a CPU Markov bias, 1e-3) and draws (the reference on the kernel's own rows).

## 7. Open

- GPU: the kernel test above, then the bracket (plan) with the greedy identity arm, T = 1 app sets, code guard.
- If code regresses at draft temperature 1: try `WW_SPEC_SAMPLING_DRAFT_TEMP=0.5`, or a per-content choice.
- The confidence gate was tuned on greedy acceptance; under sampling the per-position acceptance is Σ min(p,q), so the
  gate's threshold may deserve a separate tuning once the bracket shows the new accepted/step.
- `tools/app_build.py` sends no `seed` (it notes that the engine ignored it); with the field honoured, a seeded T = 1
  run can be repeated for paired arm comparisons.
