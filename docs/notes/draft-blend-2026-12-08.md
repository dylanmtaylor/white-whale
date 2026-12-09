<!-- status: rejected
conclusion: CPU replay of blended lookup + learned proposals: no-go, `WW_DRAFT_BLEND` not built.
link: ../../benchmarks/experiment-ledger.md#open-items-2026-12-09
-->
# Blending the lookup drafter with the learned MTP head (`WW_DRAFT_BLEND`): CPU replay, no-go (2026-12-08)

CPU-only. No GPU, container or harness was used. Branch `experiment/draft-blend` from `main` `79580a7` (production r79).
This is lever 2 of the [speculation acceptance study](speculation-acceptance-study-2026-12-07.md) (section 3d): build each
round's proposal from both sources instead of choosing one.

## 0. Result

**No blend variant meets the implementation bar, so `WW_DRAFT_BLEND` was not built.** The bar was at least +2 % on the
real agent transcripts, with 25k and C6 no worse than −0.5 %.

| Rule (production gate `fixed:0.4+survival:0.2/fixed:0.5+survival:0.2`) | Pi transcripts | 25k edits | C6 404k | C1 404k |
|---|---:|---:|---:|---:|
| **tail16**: learned draft + source continuation when the draft re-enters the prompt (the buildable blend) | **+0.86 %** (+0.68 % with the 25k learned model, +0.88 % at short-context cost) | **−1.10 %** (−1.57 % exact at threshold 0) | **−0.27 %** | 0 (never fires) |
| tail12 / tail8 (lower re-entry threshold) | +0.84 / +0.42 % | −1.10 / −1.07 % | −0.27 / −0.33 % | 0 |
| pessimistic bound of the same (wrong drafts still trigger tails) | +0.80 / −0.22 % | −1.10 / −1.19 % | −0.29 / −0.40 % | 0 |
| *oracle tail* (any tail rule, zero waste) | +4.05 % | −1.13 % | −0.03 % | 0 |
| *oracle trim within the learned width* (bound for variants b and c) | +1.31 % | +5.28 % | +0.92 % | 0 |
| *oracle trim* (bound for any rule that shortens lookup proposals) | +2.42 % | +10.05 % | +1.26 % | 0 |
| *oracle tail + trim* (ceiling for any blend) | +5.80 % | +10.51 % | +1.23 % | 0 |
| learned only (`WW_PROMPT_LOOKUP=0`), for scale | −0.34 % | −16.98 % | +0.14 % | 0 |

The numbers are predicted tok/s against today's rule on the same corpus. They use the study's row-cost model
(section 1.4), with 5 seeds and common random numbers for the modelled learned rounds. Raw output is in
`benchmarks/results/agents/draft-blend-20261208/`.

What the data says:

- **The real agent transcripts barely use lookup today.** Turning prompt lookup off would cost only 0.34 % on the Pi
  sessions, against 17 % on the 25k edit fixture.
  - Of the assistant text in the eight Pi sessions, about 75 % is reasoning: 112k characters of reasoning, 22k of bash
    arguments, 7.4k of `edit` arguments and 6.7k of `write` arguments.
  - The `write` calls produce new code, not copies of the source.
  - Lookup rounds on Pi land only 13.6 of 29.1 proposals.
  - So no rule that adds lookup tokens can move Pi by 2 %. The ceiling for any blend is +5.8 %. The best rule that can
    actually be built gets +0.9 %.
- **On edits a tail mostly merges the next lookup round into this one.**
  - A tail fires when the learned draft's suffix re-enters a source with a match of at least 16 tokens. At that point the
    next round would have been a lookup round anyway, so the tail only saves that round's bonus row and its fixed cost.
  - The longer running match also raises the adaptive lookup width (16 → 64 → 128) earlier, so the next edit wastes more
    rows.
  - At 25k a session round costs only ~1.4 ms of fixed time against 0.9 ms per row, so even a zero-waste oracle tail
    loses (−1.1 %).
  - At C6 the tails come from repeated output (the `repeated` path) and land 0.31 tokens per row, below the 0.36–0.45
    break-even.
- **Variants (b) and (c) have no room.**
  - Lookup rounds shorter than the learned width, the only place a learned extension could fill, are rare: 17 of 32k
    rounds on Pi, 25 of 11k at 25k, 21 at C6.
  - Even a perfect learned-draft-assisted trim of lookup proposals is bounded at +1.3 % on Pi.
- **The waste is lookup over-proposal, not a missing blend.** A perfect trim of lookup proposals would be worth +10 % at
  25k (11.5 % of verify rows are rejected lookup tokens). That is a lookup-length policy question (section 5).

## 1. Corpus and exactness

The corpus (Pi and 25k, `corpus.json.xz`) is **not committed**: it was removed from the branch for privacy (the Pi
turns are real agent transcripts). The author's copy is `~/.cache/ds4-pi-captures/draft-blend/corpus.json.xz`;
`tests/test_draft_blend_replay.py` runs its corpus check when `WW_DRAFT_BLEND_CORPUS` points at it and skips
otherwise. The C6/C1 corpus is also local only (the 404k prompts are 2.4M ids; re-render them with section 6).

| Fixture | Source | Prompts | Outputs | Learned rounds |
|---|---|---|---|---|
| **Pi** (real agent transcripts) | Eight round-45 Pi sessions (`/tmp/ds4-round45-observe/requests`: flags, selfupdate and variant tasks, long/short/cold; inspect, test, edit, test with `read`/`bash`/`edit`/`write` tool calls). 55 turns, 41,424 output tokens, prompts 1.6k–67k. | Every saved request rendered by the serving template and encoder | Turn N = request N+1's ids after request N's prompt, up to and including EOS. Prefix property checked on all 55 turns. | Not traced. Drawn from a trace fixture's learned rounds with the same lookup-match bucket (0, 4–7, 8–15, ≥ 16 tokens): `c1,25k` = fresh-code rounds from C1 (K = 9, solo like Pi), source-adjacent rounds from 25k. `25k` alone as a sensitivity. |
| **25k** | r74 trace boot `T` (`WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1`), 12 sessions | `edit_scaling.prompt(start)`, starts 50 + 60i + 7·wave, re-rendered: 25,625 ids = the traced `prompt=` | The traced `committed` ids | Traced: full-width curves and true accepted lengths |
| **C6 / C1 404k** | Same trace, 18 + 3 sessions | `histories.json` + the six code asks (`long_decode.py` `prepare`), re-rendered: lengths equal the traced 404,151–404,170 | Traced | Traced |

The prompts were rendered with the new ignored test `chat::tests::render_requests_for_replay` (`src/chat.rs`). It runs
`chat::render` plus `Prompt::encode`, exactly what the server tokenizes.

**The lookup port is exact.** `draft_blend_replay.py` ports `PromptLookup::propose` (`src/prompt_lookup.rs`):
- the 4-gram chain and the 128-token backward match;
- the adaptive widths;
- `prior_output_proposal`, `repeating_output` with the decimal extrapolation, the `single`/`repeated` policies and
  `WW_EXTEND_REPETITION`.

With production's lookup env and the trace's own threshold 0 (`--policy none`), the replay walks **every traced round
of 25k, C6 and C1 exactly**: 0 boundary mismatches and 0 source/length mismatches over 2,104 + 2,476 + 357 rounds
(`replay-threshold0.txt`). The Rust unit-test vectors pass on the port (`tests/test_draft_blend_replay.py`).

**Where the replay is a model.**
1. *Learned rounds at untraced positions.* Under the production gate, a round that cuts below the traced accepted length
   starts the next round where the trace never drafted. Every Pi learned round is in this position too. These rounds are
   drawn from bucketed traced rounds (`model` column). Rules are compared with common random numbers: the same draw at
   the same position.
   - The threshold-0 replay of 25k has **zero** modelled rounds for today and tail16 (a tail only follows a fully
     landed draft, and the next round is traced or a lookup). Its −1.57 % is the cleanest number.
2. *Wrong learned tokens.* A tail after a draft that missed depends on the unknown wrong token. `o` assumes no tail. `p`
   assumes the draft copied the source, so the tail fires and is wasted. The two bracket the truth.
3. *Costs.* `time = rounds/sessions × S_fixed + row_ms × rows + draft_ms × learned_rounds`, with `S_fixed` calibrated so
   that today reproduces the fixture's measured step.
   - C1 and Pi: 23.03 ms, 1.0 ms/row, 2.5 ms drafter per learned round.
   - C6: 62.7 / 0.9 / 1.3, 5.45 sessions.
   - 25k: 59.7 / 0.9 / 1.05, 5.33 sessions.
   - Pi at short-context cost (17 ms, 0.65 ms/row) changes tail16 by +0.02 points.
   - A linear row cost overstates 16–128-row rounds (expert reads saturate). That flatters rules that propose less and
     penalises long tails. It cannot turn +0.9 % into +2 %.
4. *Tokenization of Pi outputs* comes from re-rendering the history, not from the sampled ids. Tool-call parameters are
   re-serialised from JSON. Small boundary differences are possible.

## 2. Replay table (production gate, `--pi-model c1,25k`, 5 seeds)

Per fixture, `learned p/a` and `lookup p/a` are proposed/accepted per round, `tail` is rounds/proposed/accepted, and
`rounds`/`rows` are relative to today. Every rule commits the same recorded stream. A full table with the `cap` rows is
in `replay-production-gate.txt`.

| Fixture | Rule | Learned p/a | Lookup p/a | Tail rd/prop/acc | Tokens/round | Rows/round | Rounds | Rows | tok/s vs today |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Pi | today | 6.37/5.17 | 29.1/13.6 | – | 6.47 | 8.17 | – | – | 280.8 |
| Pi | tail16 | 6.37/5.17 | 39.6/19.0 | 606/11,159/4,927 | 6.58 | 8.33 | −1.7 % | +0.2 % | **+0.86 %** |
| Pi | tail8p | 6.35/5.13 | 36.2/17.1 | 1,633/27,498/8,513 | 6.65 | 8.83 | −2.7 % | +5.2 % | −0.22 % |
| Pi | oracle both | | | 1,849/14,865/14,865 | 6.81 | 8.02 | −5.0 % | −6.7 % | +5.80 % |
| 25k | today | 3.36/2.52 | 48.0/38.8 | – | 8.01 | 9.88 | – | – | 715.0 |
| 25k | tail16 | 3.35/2.51 | 52.8/41.7 | 213/2,997/2,229 | 8.13 | 10.21 | −1.5 % | +1.7 % | **−1.10 %** |
| 25k | oracle trim | | 48.0/38.8 | – | 8.01 | 8.75 | 0 | −11.5 % | +10.05 % |
| C6 | today | 5.16/4.34 | 21.7/7.3 | – | 5.37 | 6.33 | – | – | 467.0 |
| C6 | tail16 | 5.16/4.34 | 23.2/6.5 | 96/2,066/590 | 5.40 | 6.42 | −0.5 % | +0.9 % | **−0.27 %** |
| C1 | all rules | 6.45/5.24 | – | 0 | 6.24 | 7.45 | 0 | 0 | 0 |

Restricting the tail to solo steps would leave 25k and C6 at about 0, but Pi stays at +0.9 %, still under the bar.

## 3. The variants in the brief

- **(a) Lookup where it is long, MTP to extend or fill.**
  - The MTP head cannot extend a lookup run. It drafts only the positions right after the committed anchor, because it
    needs the target's layer 37–39 features, which exist only for verified positions.
  - "Fill where the lookup has no match" is today's rule.
  - The two directions that can be built:
    - *learned then source tail*: the tail rules above. Best at +0.9 % on Pi.
    - *short lookup then learned positions*: no opportunity (17 rounds on Pi).
- **(b) MTP conditioned on the lookup's first k tokens.**
  - The DSpark block is the seed plus noise rows (`128799`) refined by three MTP layers (`src/draft.rs`
    `propose_many`/`forward_logits`). Each stage attends to a 128-position window of committed target projections plus
    every row of the candidate block, including later noise rows (`src/draft_attention.rs`): this is what "not causal"
    means. No proposed token enters the block, so its vocabulary logits do not depend on any proposed token.
  - The proposed tokens enter only through the rank-256 Markov head (each token conditioned on the previous one) and the
    confidence head (which takes the ids).
  - Conditioning on lookup tokens therefore means forcing the Markov chain's prefix: a bigram nudge, not a re-draft. It
    helps only past the end of a short lookup proposal, which almost never happens (above).
- **(c) Width-2 tree at the first divergence.**
  - This needs the tree kernels the study parked (ancestor masks, per-path CSA pairing, KV compaction).
  - Its bound is the trim within the learned width plus a branch row. It is at most +1.3 % on Pi even with a perfect
    branch choice and free tree attention. Not built.

## 4. If this is ever revisited: the design that would have been built

This section is kept so the work does not have to be redone. Its preconditions failed here: Pi < +2 %, 25k < −0.5 %.

- **Rule (tail16).**
  - Where: in `step_batch`, right after the learned proposals come back from `learned_proposals`
    (`src/model.rs:1562-1583`), for each `ProposalSource::Learned` plan with `tokens.len() == k > 0`.
  - Compute `lookup.propose(ids ++ tokens, remaining − k, learned_ready = true, single_client)`, truncate it to
    `WW_LOOKUP_K − k`, and append it. The source becomes `Blend`, with an origin mask (`k` learned, then lookup).
  - `plan_decode` checks the learned part (`<= learned_width`) and the total (`<= WW_LOOKUP_K`, `<= remaining`).
- **Exactness.**
  - Only the proposal changes. `verify_proposals` still walks front to back, and the target's token at row i depends
    only on the committed prefix plus proposals 0..i−1. Greedy outputs are therefore identical, as for every lookup or
    width change.
  - No new host sync: the learned ids are already on the host after the gate's read-back, and the lookup is host-only.
  - The step's row total grows, and `decode_group` already splits at 512 rows.
- **Gate.**
  - The learned part is gated exactly as today, and the tail is appended after the gate's `keep`.
  - Tail positions have no MTP confidence. They pass through, as lookup rounds do today. The head's curve covers only the
    K drafted positions, and it scores the learned token, not the source token.
  - The trace would print `source=blend` with an origin mask, `scores=` for the learned prefix only.
  - Counters (`/metrics`, the request line) would be `learned`, `lookup`, `blend_learned_part` and `blend_lookup_part`.
- **Class A runtime flag.** It changes only proposal construction (host side, per step), so it is safe to flip between
  steps.
- **A/B.** A warm `C / X / C` bracket on 25k, C6/C1 404k and a real-transcript phase. The Pi requests can be replayed with
  `benchmarks/pi-edit/replay_gaps.py`, or as one request per turn. Gates: identical `rows[*].sha256`, transcript tok/s
  ≥ +2 %, 25k and C6 ≥ −0.5 %, C1 not worse.

## 5. Follow-up: lookup length policy (not a blend)

The oracle trim says rejected lookup tokens are 11.5 % of 25k's verify rows, 6.7 % on Pi and 2.5 % at C6.

- Simple caps on the lookup proposal are flat to slightly positive in this cost model. The results are non-monotonic
  because round boundaries move:
  - 25k: cap16 +1.7 %, cap32 +1.4 %, cap64 +0.9 %;
  - Pi: +0.1–0.4 %;
  - C6: 0 to +0.65 %.
- The linear row cost favours short proposals, and the ledger's GPU A/B rejected a fixed 128-token lookup in favour of
  the adaptive hybrid (`benchmarks/experiment-ledger.md` line 1630). A cap therefore needs a GPU A/B, not more replay.
- A better target is predicting the next divergence, for example stopping a lookup proposal at the next point where
  recent rounds diverged from the same source. `draft_blend_replay.py` can screen such a rule exactly on the lookup side:
  add a variant to `simulate`.

## 6. Reproduce

```bash
cd <repo>
A=benchmarks/harness/analysis/draft_blend_replay.py; T=benchmarks/results/agents/r74-20261207
python3 $A corpus requests --pi-dir /tmp/ds4-round45-observe/requests \
    --histories benchmarks/results/agents/vllm-gap-coding-20261205/histories.json --out /tmp/blend
CUDA_VISIBLE_DEVICES= WW_TEST_PACK=/mnt/models/dsv41-flash-exl3 WW_RENDER_IN=/tmp/blend/requests.json \
    WW_RENDER_OUT=/tmp/blend/ids.json cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    --bin ds4-flash-rs render_requests_for_replay -- --ignored
python3 $A corpus assemble --dir /tmp/blend --trace $T/T.server.log.gz --phases $T/T.meta --include-404k \
    --out /tmp/blend/corpus-full.json.xz            # without --include-404k: the Pi + 25k corpus
python3 $A replay /tmp/blend/corpus-full.json.xz --seeds 5 --pi-model c1,25k            # production gate
python3 $A replay /tmp/blend/corpus-full.json.xz --policy none --fixtures 25k,c6,c1     # exact walk of the trace
python3 $A replay "$WW_DRAFT_BLEND_CORPUS" --fixtures pi,25k   # Pi + 25k corpus only
python3 $A --self-test
```

The Pi captures live in `/tmp` (round 45). The local corpus keeps their token ids, so the Pi replay does not need
them. The raw request JSON is not committed: it contains the llm-setup sources, including placeholder API-key test literals.
