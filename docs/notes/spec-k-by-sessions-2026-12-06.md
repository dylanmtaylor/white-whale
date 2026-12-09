<!-- status: promoted
conclusion: Session-count-dependent drafter width (`WW_SPEC_K_SOLO`, R3-4a); live (9).
link: ../../benchmarks/reports/r3-spec-k-solo-20261206.md
-->
# R3-4a: a drafter width that depends on the session count (`WW_SPEC_K_SOLO`)

TODO item 1, round 3, experiment R3-4a. Branch `experiment/spec-k-by-sessions`. The change is in code only. No GPU run has been done, so this note makes no performance claim.

## 1. Why

R3-1 ([report](../../benchmarks/reports/r3-speculation-c1-20261206.md)) measured `WW_SPEC_K=9` against the default width of 7 for the code drafter:

- **C1 404k: +3.2 %** (220.5 → 227.7 tok/s). Tokens per step rose from 5.86 to 6.35. Drafter positions 8 and 9 still land ~0.49 accepted tokens per step. Each extra drafted position costs ~0.64 ms (drafter plus verification).
- **Batched steps lose:** 25k C6 −3.3 %, C6 404k −1.2 %. At C6, `draft_width` rose from 37 to 48 tokens per step and `forward_ms` by ~4 ms, for +0.28 accepted tokens per round.
- **K=11 lost everywhere.**

All of K9's losses come from steps where several sessions decode. Its gain comes from steps where only one session decodes. `spec_k` is global today, so the two cannot be split without a code change.

## 2. Where the width is decided

All references are to `main` `2b1ff13`. Branch line numbers are given in brackets.

- **The width is set once at boot.** `spec_k()` (`src/model.rs:34`) resolves `WW_SPEC_K` (default 7 for code weights, 5 for released, 0 with `WW_DRAFTER=none`) into `Model::spec_k` (`src/model.rs:573`).
- **The width is applied per session per step** in `Model::step_batch` (`src/model.rs:1183` [1227]): `let width = self.spec_k.min(remaining)`. It becomes `Proposal::learned_width` and then `DraftInput::width`.
- **The drafter runs once per step.** `learned_proposals` (`src/model.rs:1448`) calls `draft::propose_many`, which is grouped when `WW_BATCH_DRAFT=1` and more than one session drafts, or per request otherwise. Every proposal is `width` rows long (`src/draft.rs:117-124`) before the confidence gate (`src/draft.rs:155`, `confidence::Gate::configured(concurrent_sessions, …)`) truncates it.
- **Verification checks the width.** `plan_decode` rejects a learned proposal longer than its `learned_width` (`src/model.rs:1505`). The target verifies `1 + proposal` rows per session.
- **What the scheduler passes in.** On every pass, `scheduler::schedule` (`src/api/scheduler.rs:571-584`) hands `step_batch` the resident slots that are `ready`. Waiting, held and swapped-out sessions are never in the slice.

## 3. What "sessions decoding in this step" means

The count is the number of sessions in the step's **verification batch**: the entries `step_batch` puts into `decoding`. A session counts when it is in the slice passed to `step_batch` and is:

- not suspended (`!is_suspended()`),
- not finished, and
- not mid-prompt (`!is_prefill()`, i.e. `pos >= prompt_len`).

So this is not the number of admitted sessions (`/metrics` `active`), and not the resident slots. These do not count:

- a session still prefilling, even though its chunk runs in the same step;
- a waiting or swapped request;
- a finished session.

`step_batch` already computed this predicate for prompt lookup (`single_client`, capped with `take(2)`). The branch computes the full count once, as `verifying` [1162]. `single_client` becomes `verifying == 1`, which is the same value as before. The width for the step is `SpecWidth::for_step(verifying)` [1168]. The count is known before any session's proposal is built, so every session in a step gets the same rule.

A step with one decoding session and one prefilling session therefore uses the solo width. Its verification batch has one session. The prompt chunk is a separate forward and is unaffected by the drafter width.

Counting the verifying sessions, rather than the sessions that use the learned drafter, is deliberate. A peer that verifies a prompt-lookup proposal still adds rows to the same target pass, so that step is batched. This is the regime where wider drafts lost in R3-1.

## 4. The rule

`WW_SPEC_K_SOLO=<k>` (`src/spec_width.rs`, included as `model::spec_width`):

| Verifying sessions in the step | Learned width |
|---|---|
| 0 | n/a (no decode) |
| 1 | `k` if `WW_SPEC_K_SOLO` is set to 1–16, else `WW_SPEC_K` |
| ≥ 2 | `WW_SPEC_K` (unchanged) |

- **Accepted values:** unset or `0` means off. `1..=16` is the drafter's proposal limit (`draft::MAX_DRAFT_WIDTH`, shared by `WW_SPEC_K`, `propose_many` and the confidence head). Anything else fails at boot, including an empty value. Under `WW_DRAFTER=none` the value is ignored, and the boot log says so.
- **Unchanged:** the prompt-lookup proposals (they never read `spec_k`), the confidence gate and its threshold (`concurrent_sessions == 1` already selects the unbatched threshold 0.4), `WW_CONFIDENCE_BATCH_DELTA` and the adaptive and fixed batch budgets. The budgets only act with more than one drafted request, and in those steps the width is `K`.
- **The width is still capped per session** by the remaining output (`step_k.min(remaining)`), as before.

### Buffers and rings

No buffer, ring or table is sized by `spec_k` at startup:

- **The drafter attention rings** are `WINDOW`-sized (128 positions per MTP stage, `src/draft_attention.rs:240`). They do not depend on the width.
- **The drafter's activations, logits, Markov ids and confidence outputs** are per-call transients from the transient pools or the decode arena v2 (`Drafter` class). They are allocated at the requested width on every call. R3-1 ran K=9 and K=11 with the production arena (128 MiB) with no fallback or fault.
- **The target's verify rows** use `begin_verify(pos, rows)` within the session's existing capacity (`prompt_len + limit`).

The only bound is therefore `max(K, K_SOLO) ≤ 16`, which the parser enforces. `SpecWidth::max()` returns the widest proposal a boot can draft. The boot line reports it, and it is the value any future width-sized buffer must use.

### Warm-up

The decode warm-up (`WW_WARMUP_DECODE=1`, the production default) already covers both widths:

- its single-session decode runs through `step_batch` with one verifying session, so it drafts at `K_SOLO`;
- its concurrent wave (6 → 4 sessions) drafts at `K`.

The first real request therefore does not pay first-shape costs for either width. The warm-up's steps are dropped from the counters (`spec_width::reset()` beside `step_timing::reset()`).

## 5. Why greedy outputs cannot change

Speculation is exact under greedy verification. `verify_proposals` (`src/model.rs:269`) walks the proposal and compares each drafted token with the target's own sample for that row. Under greedy decoding that sample is the argmax. It stops at the first mismatch and emits the target's token there; when every proposal matches, it emits the target's next token. Rejected rows are dropped with their KV (`finish_verify(committed)`).

The committed sequence is therefore the target's greedy continuation, whatever the drafter proposed and however wide the proposal was. The one assumption is that the target's logits for a row do not depend on how many rows share the pass. R3-1 checked this for widths 7, 9 and 11: hashes were identical in all 10 boots, across prime, C6, C1 and 25k. The A/B below checks it again.

With sampling (temperature > 0), each step draws one sample per verified row from a per-step seed, and the rows are consumed up to the first mismatch. A different width changes how many rows each step verifies and how many steps there are, so different random draws land on each position. Outputs then follow the same distribution but are not byte-identical. This is true of any `WW_SPEC_K` change too.

What changes in single-session steps:

- **Tokens per step:** R3-1 measured 6.35 against 5.86 at C1 404k.
- **Verification rows per step:** 8.29 against 7.30.
- **Drafter rows:** 9 against 7 before the gate, giving 7.35 against 6.35 proposals.
- **Step time:** 27.84 against 26.57 ms.

Batched steps are unchanged, apart from the single-session tails of C6 and 25k waves (see section 8).

## 6. The C1 fills (×1.08)

R3-1's fills are the phase delta of `decode_arena.decode_expert_fills` (`summarize.py`). Each C1 phase decodes the same greedy tokens in every arm: one client, 3 × 768 tokens, warm-up wave included. **The phase ratio is therefore already a per-committed-token ratio.**

| Arm | C1 fills | Fills per committed token (÷ 2,304) | Steps (2,304 ÷ tokens per step) | Fills per step |
|---|---:|---:|---:|---:|
| Controls A1–A5 | 1,025–1,087 (mean 1,053) | 0.445–0.472 | ~393 | ~2.68 |
| K9 | 1,119 | 0.486 | ~363 | ~3.08 |

- **Per token,** K9 is ×1.075 against its neighbours (1,056 / 1,025) and ×1.06 against the mean of the five controls. It is 3 % above the highest control (A4, 1,087). The controls themselves spread ±3 %.
- **Per step,** K9 is ×1.15: each step fills more because it verifies more rows.

### Is the increase inherent?

Partly. A step's misses come from the union of experts routed by its rows: target rows across 40 layers, plus the drafter's MoE rows. K9 has 1.136× the verification rows per step (8.29 / 7.30) and 1.29× the drafter rows (9 / 7), and commits 1.084× the tokens.

Rows whose routing is independent give an upper bound on target fills of 1.136 / 1.084 ≈ **×1.05 per committed token**. Consecutive tokens share most experts, so the union grows sublinearly in rows. With an exponent of 0.7 the ratio is 1.136^0.7 / 1.084 ≈ ×1.01.

Above that bound are:

- **The drafter's own expert uploads.** At 9 rows its MoE touches more drafter experts. These are about 1.2 per pass, and they are counted in the same counter if they miss.
- **The rejected suffix rows.** Positions 8–9 are accepted only about half the time, but they are routed and filled anyway. Their continuations are less likely, so they plausibly route to colder experts.

So a ×1.00–1.05 rise per token is expected. R3-1's ×1.075 is a single sample that sits at most ~3 % above that range, inside the controls' ±3 % spread.

### How the A/B should read fills

- Compare **C1 fills per committed token**: the phase delta divided by the committed C1 tokens. With identical hashes the denominator is identical, so this reduces to the phase-delta ratio.
- Gate it at ≤ ×1.05 against the mean of the bracketing controls, and also report it against the controls' range.
- Report fills per step only as context.
- If the X arm lands at ×1.05–1.08 while the controls spread ±3 %, call it unresolved at two samples rather than a failure. A third control-bracketed pair, or a C1-only rerun, settles it.
- Coding and 25k fills should match the controls, because their batched steps are unchanged.

## 7. The change

- **`src/spec_width.rs` (new, `model::spec_width`):**
  - `SpecWidth { multi, solo }`:
    - `parse` / `configured` read `WW_SPEC_K_SOLO`; unset or `0` means off, `1..=16` is accepted, anything else is rejected, and the value is ignored without a drafter;
    - `for_step(verifying)` and `solo_step(verifying)` apply the rule;
    - `max()` is the sizing bound;
    - `boot_line()` builds the boot log line.
  - Step counters `count_step` / `reset` / `stats`, and the `/metrics` fields.
- **`src/model.rs`:**
  - `Model::open` resolves `SpecWidth`, publishes it for the counters and logs the boot line only when the flag is set. The model keeps only `spec_k_solo: Option<usize>` beside `spec_k`. Each step rebuilds the rule from the current `spec_k`, so the two cannot disagree (the GPU test that lowers `spec_k` to 4 keeps full drafter coverage). The rule never widens when `spec_k` is 0.
  - `step_batch` counts `verifying` once, derives `single_client` from it (same value), computes `step_k` and uses it instead of `self.spec_k` for the learned width.
  - `Proposal` and `DecodePlan` carry `solo_width` to `finish_decode`, which records solo learned rounds.
  - The warm-up resets the counters.
  - The per-request `speculative source=learned …` line gains `solo_width=<k> solo_rounds=… solo_proposed=… solo_accepted=…`, only when the flag is on. The `source=… rounds=… proposed=… accepted=…` prefix is unchanged, so R3-1's `summarize.py` regex still matches.
- **`src/api.rs`:** `/metrics` gains the top-level fields `spec_k`, `spec_k_solo`, `spec_k_solo_steps` (steps with one verifying session; this also counts lookup-only and no-proposal steps) and `spec_k_multi_steps` (steps with two or more verifying sessions), only when the flag is on.

**Unset behaviour is byte-for-byte unchanged:**

- the width is `self.spec_k` for every step, because `for_step` returns `multi` when `solo` is `None`;
- no boot line, log field or `/metrics` key is added;
- the only new work per step is one `count()` over at most 6 sessions, replacing the old `take(2).count()`.

## 8. GPU validation plan (2-sample cap)

Run only when GPUs 1 and 2 are free. Use the R3-1 harness (`benchmarks/results/agents/r3-spec-20261206/`) with an image built from this branch, The harness forwards `WW_SPEC_K_SOLO` from `benchmarks/harness/override.yml` as a bare key (`WW_SPEC_K_SOLO:`, generated from `gen_override.py` `EXTRA`), like `WW_SPEC_K:`. Compose passes it only when it is set in the environment. It must not be forwarded as `${WW_SPEC_K_SOLO:-}`: the control arms would then get an empty value, which fails boot.

**Arms:** C / X / C on the same image, where X = `WW_SPEC_K_SOLO=9`. Every boot uses the production env (`production.env`, r68c) plus `WW_STEP_TIMING=1 WW_MOE_STATS=0`, a fresh prefix tier, core dumps, the watchdog, and an env check confirming the flag reached the container (X only).

**Each boot:**

1. Boot log: X prints `speculation width: WW_SPEC_K_SOLO=9 … WW_SPEC_K=7 …`, and C prints no such line.
2. Prime: the cold six-client 404k coding prime.
3. C6 404k: `long_decode.py --clients 6 --output 768 --rounds 2`.
4. C1 404k: `--clients 1 --rounds 2`.
5. 25k C6: `edit_scaling.py --clients 6 --waves 2 --vary 7`.
6. `/metrics` per phase, including `spec_k_solo_steps` and `spec_k_multi_steps` (X).

**Gates:**

| Gate | Pass condition |
|---|---|
| **C1 404k (primary)** | tok/s and tokens per step match the R3-1 K9 arm: ~227.7 tok/s, ~6.35 tokens per step (learned 7.35 proposed / 5.39 accepted per round), step ~27.8 ms. Above the neighbouring controls. Every C1 round is solo: `solo_rounds == rounds` on the C1 lines, and `spec_k_multi_steps` does not move during C1. |
| **C6 404k and 25k C6** | Match the controls (C6 within the 338–343 band, 25k within 525–526). `draft_width` in `step-timing` stays at the control's ~37 / ~35 tokens per multi-session step. Record the solo-step share of each phase (Δ`spec_k_solo_steps` ÷ (Δsolo + Δmulti)): wave tails and staggered arrivals legitimately run solo steps at 9, and a large share would explain a small difference. |
| **Hashes** | Identical to the controls in every phase (prime 6/6, C6, C1, 25k). |
| **Fills** | C1 fills per committed token ≤ ×1.05 against the mean of the bracketing controls (section 6 says how to read ×1.05–1.08). Coding and 25k fills ×≈1.00. |
| **Faults** | No Xid change, core, fatal line or `recovery=exhausted`. VRAM floors within the control range. Arena v2 counters clean (`check.py`). |

**Promotion if X wins:**

- set `WW_SPEC_K_SOLO=9` as an env default in the production profile and template (`deploy/profiles/tp2-prefill.yml`, the model-cli template, `production.env`);
- update the `docs/engine.md` row and the ledger;
- no image change is needed beyond the branch merge.

If C1 matches K9 but C6 or 25k drift, use the solo-step share to tell wave-tail effects from noise before rejecting.
