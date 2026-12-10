<!-- status: rejected
conclusion: NO-GO for a REST-style retrieval drafter (datastore of the model's own earlier output). CPU replay on 1.70M tokens of the app fixtures' own output: on planning thinking at T = 1 with a cross-prompt corpus (1.27–1.29M tokens) a >= 4-token suffix match fires on 10 % of positions and lands 0.84–0.90 tokens when it fires; even the oracle combination with DSpark (use retrieval only where it would land >= 2) gives +1.2 % tokens per step and -0.5 % tok/s after a 0.3 ms lookup, against the +15 % bar. Same-prompt corpora (optimistic) reach only +2.0 to +6.0 %. Reopen only with a datastore that holds the same task's earlier runs at >= 10x this size and a measured lookup cost well under 0.3 ms.
link: ../../benchmarks/results/agents/retrieval-drafter-20261210/tables.md
-->
# Retrieval drafter (REST-style) on the model's own planning text: premise study (2026-12-10)

CPU-only replay. No GPU, container or :8001 was used. Branch `study/retrieval-drafter` from `origin/main`
`82ac216f`. Tool: [`tools/rest_sim.py`](../../tools/rest_sim.py) (tests: `tests/test_rest_sim.py`). Raw numbers:
[rest_sim.json](../../benchmarks/results/agents/retrieval-drafter-20261210/rest_sim.json), all tables:
[tables.md](../../benchmarks/results/agents/retrieval-drafter-20261210/tables.md).

## 0. Summary

- **Question:** would a REST-style drafter raise accepted tokens per step on planning thinking? It would look up the current
  token suffix in a datastore of the model's own earlier output and propose the continuation found there. Today the DSpark
  drafter lands ~1.8 of ~2.96 proposed per step at T = 1 and 2.28 of 3.42 greedy.
- **Premise fails.** Cross-prompt corpus, planning thinking at T = 1 (`p-X`, production config):
  - a >= 4-token suffix match exists at **10.1 %** of positions and lands **0.84–0.90** tokens when it fires;
  - a >= 8-token match exists at **1.1 %** of positions (2.6 tokens when it fires);
  - only **1.7–1.9 %** of positions would land >= 2 tokens.
- **Combination model:** in-context lookup first (production), then retrieval where it would land >= 2 (oracle), else
  DSpark. Planning T = 1: **2.80 → 2.83 tokens per step (+1.2 %), −0.5 % tok/s** after a 0.3 ms lookup per step. A
  rule without the oracle loses 1.5–14 %.
- **Optimistic same-prompt corpora:**
  - same tasks at the other temperature: +3.8 % tokens per step, **+2.0 %** tok/s;
  - same tasks from every other run (seeded T = 1 siblings included): +7.8 % / **+6.0 %**.
  - Both stay far below the bar.
- **Recommendation: NO-GO** (bar: >= +15 % tok/s on planning text at T = 1 with the cross-prompt corpus). No engine
  work. The design sketch is therefore omitted; §6 lists what would have to change to reopen.

## 1. Corpus

Source: the per-request transcripts that `tools/app_build.py --transcripts` writes. These are the gitignored `*-tr/`
and `transcripts-*/` dirs of sessions B (`app-baseline-20261209/`), B2 (`app-planning-20261210/`) and C
(`session-c-20261210/`). No user-session text is used.

- **Generated text only:**
  - Every transcript is split at the user turn that starts its task.
  - The system prompt, the frozen synthetic history (`tools/app_history.py`), user turns and tool results are context,
    not corpus.
  - Corpus documents are the model's own output, one document per request: reasoning, then visible content, then
    tool-call name and arguments.
- **Tokeniser:** the checkpoint's `tokenizer.json` (`/mnt/models/dsv41-flash-exl3`, `tokenizers==0.22.2`). Each piece
  is tokenised separately, without chat-template tokens. The re-tokenised counts are within ~1 % of the engine's
  (p-X: 93.7k against 94.7k output tokens).
- **Deduplication:** 143 transcripts across 27 run dirs, 92 unique by generated-text hash.
  - Seeded controls repeat exactly: C1 = C2, and every greedy planning run equals B2's T0 pass.
  - A query's own text and its exact duplicates are always excluded.

| Part (unique) | Transcripts | Generated tokens | of which thinking |
|---|---:|---:|---:|
| planning set, T = 1 | 70 | 1,311,722 | 1,276,660 |
| planning set, T = 0 | 4 | 89,910 | 89,433 |
| default set, T = 1 | 13 | 219,469 | 149,562 |
| default set, T = 0 | 5 | 82,086 | 77,672 |
| **total** | **92** | **1,703,187** | 1,593,327 |

**Corpus variants per query task.** The query run is always excluded, and so is any transcript identical to it.

| Variant | Contents | Size per query task (planning queries) |
|---|---|---|
| `cross` | every run of **other tasks** (both sets, all temperatures) | 1.27–1.31M |
| `otherset` | only the other task set (default set for planning queries, planning set for default queries) | 0.30M / 1.40M |
| `same-otherT` *(optimistic)* | `cross` + the **same task at the other temperature** | 1.29–1.61M |
| `same-all` *(optimistic)* | `cross` + the same task from **every other run** (other seeds, arms, multi-client sessions) | 1.61–1.63M |
| `cross@0.25`, `cross@0.5` | a deterministic quarter / half of `cross` (corpus-size scaling) | 0.21–0.71M |

**Query runs:**

| Query | Run | Segment | Positions | Measured accepted/step | Step ms | Source |
|---|---|---|---:|---:|---:|---|
| `p-X:think` | session C arms2 `p-X` (planning, T = 1, `WW_SPEC_SAMPLING=1`, production) | thinking | 91,092 | 1.80 | 17.6 | [session C](../../benchmarks/reports/session-c-20261210.md) |
| `p-C1:think` | arms2 `p-C1` (planning, T = 1, flag off) | thinking | 76,192 | 1.45 | 16.7 | same |
| `p-G:think` | arms2 `p-G` (planning, greedy) | thinking | 89,433 | 2.28 | 16.9 | same, [B2](../../benchmarks/reports/app-planning-20261210.md) |
| `d-X:all` / `d-X:think` | arms2 `d-X` (default, T = 1, flag on) | all output / thinking | 103,773 / 52,570 | 3.30 / 1.69 | 19.6 | session C |
| `d-G:all` | arms2 `d-G` (default, greedy) | all output | 82,086 | 3.10 | 18.8 | session C |

## 2. Simulation

- **Index:** a hashed n-gram index over the corpus documents:
  - rolling 64-bit hashes at lengths 3, 4, 6, 8, 12, 16, 32, sorted arrays + bisect;
  - n-grams never cross a document, and continuations stop at the document end;
  - hits are verified token by token, and the matched length is extended exactly to 64.
- **Per query position** (the request's output so far):
  - Find the longest corpus suffix match `m`.
  - Propose up to k tokens from it. `long` policy: the continuation of the occurrence with the longest exact match.
    `freq` policy: REST's trie walk, a token-by-token majority vote over the occurrences at the matched level (at most
    256 sampled).
  - Count the proposed tokens equal to the actual next tokens before the first mismatch.
  - Fire for min length n if `m >= n`.
- **T = 1:** lookup drafts are verified with the plain rule (draw y ~ p, accept iff y = x, `src/spec_sampling.rs`). For
  a draft that does not depend on the future, the realised-text match therefore has the same distribution as the
  acceptance. Per the brief it is still labelled an **upper bound**.
- **In-context lookup (L), modelled like production** (`WW_PROMPT_LOOKUP=1`, `WW_OUTPUT_LOOKUP=repeated`,
  `WW_ADAPTIVE_LOOKUP=1`, `WW_LOOKUP_K=128`, [`src/prompt_lookup.rs`](../../src/prompt_lookup.rs)):
  - it fires on a >= 16-token match of the suffix anywhere earlier in the request's own context: all earlier messages,
    earlier reasoning included (the app fixture has tools, so it is kept), plus the output so far;
  - it uses the 32 most recent occurrences, the longest match wins, and the width is 16/64/128 by match length;
  - on planning thinking it fires on only 1.2 % (T = 1) / 3.1 % (greedy) of positions.
- **Combination model (walk over each request's segment):**
  - each step is L if it fires (production behaviour), else retrieval if the rule fires, else DSpark's mean `d`;
  - `oracle` rule: retrieval would land >= 2 (the brief's rule; an upper bound, see assumptions);
  - `match` rule: the match is >= n tokens, no oracle;
  - `d` is calibrated so the walk without retrieval reproduces the measured accepted per step (p-X: d = 1.78, base
    159.1 tok/s against 159.5 measured).
  - tok/s = tokens per step / (step ms + **0.3 ms lookup per step**, *assumption*). A sensitivity column adds +1 ms per
    retrieval step for wider verification (*assumption*).

**Assumptions that make the estimate optimistic** (all favour GO):
- The oracle knows which proposals land >= 2.
- The steps it replaces are assumed to land only DSpark's mean. Predictable text is where DSpark also does better than
  its mean.
- A two-branch tree that verifies both drafts would come closest to the oracle, but it costs extra rows.

## 3. Results: fire rate and accepted tokens (k = 9, `freq`; `long` within ±0.1)

Columns: fire rate / mean accepted when fired. "≥ 2" = share of all positions that would land at least 2.

| Query | Corpus | n = 3 | n = 4 | n = 6 | n = 8 | ≥ 2 at n = 3 |
|---|---|---|---|---|---|---:|
| **p-X:think** (T = 1) | **cross** | 24.1 % / 0.58 | **10.1 % / 0.90** | 2.7 % / 1.71 | 1.1 % / 2.59 | 2.9 % |
| p-X:think | otherset | 15.5 % / 0.55 | 6.2 % / 0.93 | 1.6 % / 1.70 | 0.7 % / 2.45 | 1.8 % |
| p-X:think | same-otherT *(optimistic)* | 35.0 % / 1.09 | 18.3 % / 1.61 | 7.2 % / 2.62 | 3.9 % / 3.34 | 7.5 % |
| p-X:think | same-all *(optimistic)* | 52.4 % / 1.36 | 32.5 % / 1.82 | 15.6 % / 2.67 | 9.3 % / 3.29 | 13.8 % |
| p-C1:think (T = 1) | cross | 25.1 % / 0.51 | 10.8 % / 0.81 | 2.9 % / 1.55 | 1.1 % / 2.35 | – |
| **p-G:think** (greedy) | **cross** | 27.8 % / 0.71 | 12.6 % / 1.13 | 3.8 % / 2.30 | 1.8 % / 3.55 | 3.8 % |
| p-G:think | same-otherT *(optimistic)* | 61.9 % / 1.53 | 41.2 % / 1.97 | 21.1 % / 2.80 | 12.8 % / 3.49 | 18.2 % |
| d-X:all (default, T = 1) | cross | 32.4 % / 0.87 | 17.4 % / 1.22 | 6.4 % / 2.02 | 3.2 % / 2.63 | – |
| d-X:think | cross | 29.4 % / 0.66 | 14.2 % / 1.02 | 4.3 % / 2.13 | 2.1 % / 3.18 | – |
| d-G:all (default, greedy) | cross | 32.5 % / 0.87 | 17.3 % / 1.28 | 6.6 % / 2.26 | 3.5 % / 3.07 | – |

Distributions of accepted tokens when fired, p-X cross (shares 0/1/2/3/4/5+):
- n = 4: 63/19/8/4/2/5 %;
- n = 8: 31/19/12/9/7/22 %.

At k = 5 instead of 9 the mean when fired drops by 0.1–0.8, because only the long tails are cut. The fire rates are
the same. Nearly every retrieval fire is new (the "fire w/o in-context" column in tables.md is within 0.5 points of
the fire rate), so the in-context lookup and retrieval barely overlap on prose.

## 4. Combination model estimate

Best setting per row (over n ∈ {3, 4, 6, 8, 12, 16, 32}, k ∈ {5, 9}, both policies). Gross = tokens per step change;
net = tok/s after the 0.3 ms lookup.

| Query | Corpus | Oracle rule: tokens/step, gross, **net** | No-oracle rule, best net |
|---|---|---|---|
| **p-X:think** (planning T = 1, the bar) | **cross** | 2.80 → 2.83, +1.2 %, **−0.5 %** | −1.5 % (n = 8) |
| p-X:think | otherset | 2.80 → 2.82, +0.8 %, −0.9 % | −1.6 % |
| p-X:think | same-otherT *(optimistic)* | 2.80 → 2.91, +3.8 %, **+2.0 %** | −0.9 % |
| p-X:think | same-all *(optimistic)* | 2.80 → 3.02, +7.8 %, **+6.0 %** | +0.0 % |
| p-C1:think (T = 1, flag off) | cross | 2.45 → 2.49, +1.6 %, −0.2 % | −1.6 % |
| p-C1:think | same-all *(optimistic)* | 2.45 → 2.67, +9.1 %, +7.2 % | +0.2 % |
| p-G:think (planning greedy) | cross | 3.28 → 3.32, +1.1 %, −0.6 % | −1.5 % |
| p-G:think | same-otherT *(optimistic)* | 3.28 → 3.54, +7.8 %, +5.9 % | −0.1 % |
| d-X:all (default T = 1) | cross | 4.30 → 4.33, +0.8 %, −0.7 % | −1.4 % |
| d-X:all | same-all *(optimistic)* | 4.30 → 4.42, +2.9 %, +1.3 % | −1.1 % |
| d-G:all (default greedy) | cross | 4.10 → 4.14, +1.1 %, −0.5 % | −1.4 % |
| d-G:all | same-otherT *(optimistic)* | 4.10 → 4.33, +5.5 %, +3.9 % | −0.2 % |

- **The best oracle setting is always n = 3** (most fires). Longer minimum matches land more per fire but fire too
  rarely.
- **Without the oracle, retrieval loses everywhere.** At n = 3–4 it replaces DSpark steps (1.78 accepted) with
  proposals that land 0.5–0.9: p-X cross n = 3 is −13.6 %, n = 4 is −5.6 %. At n >= 8 it rarely fires and only the
  lookup cost remains (−1.5 %).
- **Wider verification makes it worse:** +1 ms per retrieval step costs another 0.1–0.3 points (tables.md).
- **Default (code-heavy) set:** −0.5 to −0.7 % with the cross corpus. The code side would see no gain either. It would
  regress by the lookup cost if retrieval ran on every step.

**Corpus size scaling** (p-X:think, cross, oracle gross tokens per step): 0.21–0.30M tokens +0.4 %, 0.52–0.65M
+0.6 %, 1.27–1.29M +1.2 %. The n = 8 fire rate grows 0.2 → 0.4 → 1.1 %. The growth is roughly linear in the corpus
size, so the +17 % gross needed for +15 % net would take on the order of 15x more cross-prompt planning output
(~20M tokens) *(extrapolation, not measured)*. Even the same-prompt corpora, the most favourable ones available,
stop at +7.8 % gross.

## 5. Recommendation: NO-GO

The bar is >= +15 % tok/s on planning text at T = 1 with the cross-prompt corpus. The modelled result is −0.5 %
(oracle, upper bound), and +6.0 % with the most optimistic same-prompt corpus. The model's planning prose does not
repeat across tasks at the scale of a datastore this host could build from its own sessions:
- only 2.9 % of positions have a >= 3-token suffix whose corpus continuation lands >= 2 tokens;
- what does repeat is short (median accepted 0 at n <= 4).

The published 1.5–2x REST gains used multi-GB datastores of chat and code (The Stack, UltraChat) against
benchmarks whose answers are close to that data. The low acceptance on planning prose is a distribution problem
(high-entropy prose at T = 1), and a lookup table does not reach it.

No engine design is proposed. For the record, a retrieval drafter would have plugged in at the place where the
proposal is chosen:
- it would be a third fallback inside `PromptLookup::propose`, after the prompt and output lookup miss, so its tokens
  ride `ProposalSource::Lookup` (`src/model.rs`, decode step);
- verification would use the plain rule at T > 0, which is exact for deterministic drafts, so `WW_SPEC_SAMPLING` is
  untouched;
- greedy commits would be unchanged by construction.

The numbers above say it would fire where DSpark already does as well.

## 6. Reopen only if

- **A deployment repeats the same tasks** (e.g. a CI agent that rebuilds the same project). The same-prompt variants
  are then the realistic ones, and even those give at most +6–7 % here. Re-measure with `rest_sim.py` on that
  workload's transcripts before any engine work.
- **A cross-prompt corpus of >= ~20M tokens of the model's own planning output** exists and `cross@` scaling keeps
  its slope. A lookup at that size must also cost well under 0.3 ms per step.

## 7. Reproduce

```bash
# needs the gitignored transcript dirs (here: the main checkout's results)
env -u SHELLOPTS nice -n 10 uv run --no-project --with tokenizers==0.22.2 python tools/rest_sim.py tokenize \
    --root ~/llm/white-whale/benchmarks/results/agents --out /tmp/rest/tok.json.gz     # ~6 s
env -u SHELLOPTS nice -n 10 python3 tools/rest_sim.py sim --cache /tmp/rest/tok.json.gz --out /tmp/rest/result.json   # ~25 min, one core, <1 GB
python3 tools/rest_sim.py sim --cache /tmp/rest/tok.json.gz --out /tmp/rest/result.json \
    --queries p-X:think,p-G:think,d-X:all --variants cross@0.25,cross@0.5
python3 tools/rest_sim.py report /tmp/rest/result.json            # tables.md
```
