<!-- status: open
conclusion: CPU study and build of exact fast prompt tokenisation. HF tokenizers 0.22 encodes the 1.36 MB essay prompt (one segment) in 337-407 ms, and the regex is not the cost: HF runs all three pre-tokenizer splits on Oniguruma (not fancy-regex), whose search takes 27-37 ms per 1.4 MB fixture; the rest is HF's per-byte offset bookkeeping (single-segment 1.4 MB fixtures: pre-tokenizer 243-292 ms, BPE 28-50 ms). The 400k prompts are one segment each, so rayon over chat.rs segments gains nothing on them (378 vs 383 ms). Built WW_TOKENIZER=hf|fast|parallel (runtime flag, default hf): hand-written scanners for the three splits on a Unicode class table that equals Oniguruma's for every scalar value, plus a port of HF's BPE merge loop with a per-thread word cache; the essay prompt 7.8-9.1 ms (fast) and 1.8-2.1 ms (parallel, 8 threads, cuts at proven split points). Ids identical to HF on every fixture, 1,111,110 exhaustive edge strings and 200,000 random samples (222 MB). Alternatives: kitoken exact but 108 ms, bpe (rust-gems) and tiktoken-rs exact only on our pieces (21 and 39 ms), tiktoken-rs with one combined regex not exact (479/3000). Engine cargo build and tests pending the no-container gate; GPU read-out added to the context-restore plan.
link: ../../benchmarks/harness/plans/context-restore-bracket.md
-->
# Exact fast prompt tokenisation (2026-12-13)

Design, measurements and build of a faster, bit-exact replacement for the HF `tokenizers` encode of prompt text. For
anyone working on request preparation or the context-restore gap.

- **Context:** request preparation of a six-context ~401k restore costs 0.49–0.52 s per prompt when the text cache
  misses ([context-restore note §2](context-restore-400k-2026-12-13.md)); tokenising ~1.4 MB of text is most of it.
- **Scope:** CPU only. A GPU benchmark session ran on the host during every measurement, so absolute times carry
  that noise; all comparisons are same-run.
- **Branch:** `feature/tokenizer-fast`. Benchmark crate: `benchmarks/micro/tokenizer-20261213/`
  ([README](../../benchmarks/micro/README.md#tokenizer-2026-12-13)).

## Summary

- **The regex is not the cost.** `tokenizers` 0.22 with default features runs every `Split` regex on Oniguruma
  (`src/utils/onig.rs`), not `fancy-regex`. On the 1.4 MB fixtures the third split's Oniguruma search takes 27–37 ms; HF's
  encode takes 270–407 ms. The time goes to HF's `NormalizedString` bookkeeping (per-byte alignments, offsets, `Encoding`).
- **Segment parallelism does not help the 400k prompts.** Each is one user segment of 1.36–1.44 MB.
- **Built: `WW_TOKENIZER=hf|fast|parallel`** (runtime flag, default `hf`). On the essay prompt: 337–407 ms (`hf`),
  7.8–9.1 ms (`fast`), 1.8–2.1 ms (`parallel`).
- **Exact:** ids identical to HF on every fixture, every string of up to 6 characters over a 10-character edge
  alphabet (1,111,110 strings) and 200,000 random samples (222 MB).
- **Pending:** the engine `cargo test` (build gate: a model container was running all session) and the GPU read-out
  (`prepare_ms`) in the [context-restore bracket](../../benchmarks/harness/plans/context-restore-bracket.md).

## 1. Where the time goes

`ww-tokenizer-bench segments` and `breakdown`; best of 3, HF word cache warm (as on a running server).

| Fixture | Segments | > 64 KiB | MB |
|---|---:|---:|---:|
| essay-400k (`tools/long_ctx_decode.py`, 127,000 words, seed 4242) | 1 | 1 | 1.36 |
| vault-404k (coding-gap history, `vllm-gap-coding-20261205/histories.json`) | 2 | 1 | 1.44 |
| edit-25k (`tools/edit_scaling.py`, six prompts) | 6 | 6 | 0.48 |
| app-largest (largest `app_build` transcript) | 556 | 0 | 0.40 |
| mixed-1.4mb-one (repository code, JSON results, Markdown in one segment) | 1 | 1 | 1.48 |
| mixed-1.4mb-files (the same, one segment per file) | 89 | 0 | 1.48 |
| app-all-unique (every distinct transcript segment) | 4,911 | 0 | 11.14 |

Segments approximate the engine's: message texts, reasoning and tool-call argument values (`fixtures.py`).

| Fixture | HF encode ms | Pre-tokenizer ms | BPE ms | Stage-3 Oniguruma search ms | Pieces |
|---|---:|---:|---:|---:|---:|
| essay-400k | 337.3 | 291.9 | 28.3 | 27.3 | 379,719 |
| vault-404k | 359.2 | 287.1 | 30.9 | 29.9 | 404,106 |
| edit-25k | 83.6 | 67.4 | 8.3 | 13.6 | 153,564 |
| app-largest | 50.8 | 39.4 | 5.4 | 8.6 | 94,739 |
| mixed-1.4mb-one | 353.6 | 242.8 | 50.1 | 31.3 | 377,979 |
| mixed-1.4mb-files | 269.6 | 186.7 | 43.0 | 36.7 | 377,976 |

- HF: ~250 ms per MB, 4 MB/s.
- Pre-tokenizer = `pre_tokenize` on a `PreTokenizedString`; BPE = `Model::tokenize` on the pre-split pieces.
- The stage-3 column runs only the third regex over the whole segment: an upper bound on regex time.

## 2. Candidates

### 2.1 Speed and exactness on the fixtures

`ww-tokenizer-bench compare` (last run; `fast cold` empties the thread's word cache before each repetition).

| Fixture | HF ms | HF, segments on 8 threads | fast cold ms | fast ms | parallel ms (8 threads) | Exact |
|---|---:|---:|---:|---:|---:|---|
| essay-400k | 382.7 | 378.2 | 7.9 | 7.8 | 1.9 | yes |
| vault-404k | 385.7 | 399.7 | 8.3 | 8.1 | 1.6 | yes |
| edit-25k | 93.3 | 28.1 | 2.4 | 2.3 | 2.4 | yes |
| app-largest | 56.4 | 12.9 | 3.7 | 1.8 | 1.8 | yes |
| mixed-1.4mb-one | 359.7 | 363.4 | 22.4 | 10.3 | 2.6 | yes |
| mixed-1.4mb-files | 277.1 | 69.1 | 19.7 | 9.1 | 9.6 | yes |
| app-all-unique | 1,818.3 | 385.5 | 95.3 | 62.1 | 60.6 | yes |

- Essay prompt over three runs: HF 369.3 / 407.0 / 382.7 ms, fast 7.8 / 9.1 / 7.8 ms, parallel 1.8 / 2.1 / 1.9 ms.
- `fast`: 5.7 ms per MB warm (175 MB/s); `parallel`: 0.7 GB/s on the essay.
- `parallel` only cuts spans of 256 KiB or more, so many-segment fixtures stay at `fast` speed.

### 2.2 Libraries and backends

`ww-tokenizer-bench alternatives` (`--features alternatives`) and the `hf-fancy` crate; same fixtures, plus the
first 3,000 corpus samples (seed 20261213).

| Candidate | Version, licence | Essay ms | mixed-one ms | Exact | Verdict |
|---|---|---:|---:|---|---|
| HF `tokenizers`, Oniguruma (engine today) | 0.22.2, Apache-2.0 | 337–407 | 344–380 | reference | baseline |
| HF `tokenizers`, `fancy-regex` feature | 0.22.2 | 363.7 | 370.7 | fixtures 1/1 … 89/89 | no gain: the regex is not the cost |
| Lookahead-free stage-3 regex inside HF | — | — | — | — | not built: bounded by the 27–37 ms regex share (§1) |
| `tiktoken-rs`, one combined regex | 0.12.1, MIT | 26.4 | 52.9 | mixed-one 0/1, corpus 479/3000 | rejected: not exact (§2.3) |
| `tiktoken-rs` BPE on our pieces | 0.12.1, MIT | 39.2 | 53.1 | all, corpus 3000/3000 | slower than ours |
| `bpe` (rust-gems) backtracking on our pieces | 0.2.4, MIT | 21.4 | 34.2 | all, corpus 3000/3000 | slower than ours; needs the 3 special ids removed |
| `kitoken` (tokenizer.json import) | 0.11.1, BSD-2-Clause | 108.0 | 65.0 | all, corpus 3000/3000 | exact here, 14x slower than ours |
| `tokengeex` | 1.1.0 | — | — | — | not applicable: UnigramLM, cannot load a BPE vocabulary |
| `rs-bpe` | — | — | — | — | no crate of that name on crates.io |
| **Ours (`fast`)** | in tree, MIT | 7.8 (7.9 cold) | 10.3 (22.4 cold) | everything (§4) | **adopted** |

- Our-pieces rows include collecting the pieces as `String`s, so they overstate those crates' BPE time somewhat.
- No new crate enters the engine: `regex` and `onig` were already in the tree through `tokenizers`
  (THIRD_PARTY_NOTICES.md lists both); `onig` is a dev-dependency (the class-table test).

### 2.3 Why the rank-based libraries can agree, and where they cannot

- This vocabulary is rank-ordered: merge *i* produces token id 259 + *i*, and every merged token comes from exactly
  one merge (checked over all 127,741 merges).
- tiktoken-style BPE merges any adjacent pair whose concatenation is a token; HF merges only listed pairs. On this
  vocabulary they agreed on every test, but that is a measured property, not a construction.
- The combined regex `STAGE1|STAGE2|STAGE3` is not the nested split: `\s+(?!\S)` sees the end of a stage-1 piece in
  HF (so `"a   123"` keeps all three spaces together) but the next digit in one regex.

## 3. The fast path (`src/tokenizer_fast.rs`)

Accepted tokenizer.json shape, checked at build (anything else is refused): no normalizer; pre-tokenizer = three
`Split(Isolated)` regexes (`STAGE1..3`, compared as strings) then `ByteLevel(add_prefix_space=false,
use_regex=false)`; BPE without dropout, unk, byte fallback, prefixes, suffixes or `ignore_merges`.

| Part | How |
|---|---|
| Class table | `\p{N}`, `\p{L}`, `\p{M}`, `\p{P}`, `\p{S}`, `\s` per scalar value (1.1 MiB), built from the `regex` crate's tables; equal to Oniguruma's for all 1,112,064 scalar values (test) |
| Stage 1 `\p{N}{1,3}` | runs of N cut into 3s, gaps kept |
| Stage 2 CJK / kana runs | skipped when the text has no lead byte 0xE3–0xE9 |
| Stage 3 | one scanner implementing Oniguruma's leftmost-first backtracking per alternative (table below) |
| ByteLevel + BPE | GPT-2 byte table; port of HF `Word::merge_all` (same heap order, same stale-entry check); ids only, no offsets |
| Word cache | per thread, pieces of 2–64 bytes, cleared at 65,536 entries or when another tokenizer instance uses the thread |

Stage 3 at position `p` (character `c0`, next `c1`), first match wins:

| Alternative | Match |
|---|---|
| `[ASCII punct][A-Za-z]+` | `c0` + the ASCII-letter run |
| `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+` | `c0` + the L/M run when `c0` qualifies and `c1` is L/M; else the L/M run from `c0` |
| `␠?[\p{P}\p{S}]+[\r\n]*` | optional space + the P/S run + the newline run |
| `\s*[\r\n]+` | the whitespace run up to and including its last `\r`/`\n` |
| `\s+(?!\S)` then `\s+` | the run when it ends the piece; else the run minus its last character when it has two or more; else one character |

### 3.1 Parallel cuts (`safe_split`)

A cut before byte `i` is safe when no piece crosses it and every piece on both sides is unchanged:

- **R:** `b[i-1]` is graphic ASCII (`!`–`~`), `b[i]` is a space, `b[i+1]` an ASCII letter.
  - No N or CJK run crosses a space, so stages 1–2 keep a boundary at `i`.
  - No stage-3 match contains both `b[i-1]` and the space: letter, P/S and ASCII-letter runs stop at a space, and
    no whitespace run contains `b[i-1]`.
  - A match always starts at `i` (` ␠letters` is alternative 2), so the gap or match before ends there.
  - Nothing before `i` looks past it: runs stop at the space either way, and the lookahead only follows whitespace
    runs, which cannot end at `i - 1`.
- **N:** `b[i-1]` is `\n`, `b[i]` is graphic ASCII.
  - Every match containing the newline ends with its newline run (alternatives 3 and 4), at `i`.
  - The whitespace run containing it holds a newline, so alternative 4 wins before the lookahead alternative.
- Tested: the corpus runs with 64-byte minimum chunks, which puts cuts at nearly every eligible position.

## 4. Exactness evidence

| Set | Size | Mismatches |
|---|---:|---:|
| Fixtures of §1 (serial and parallel) | 7 fixtures, 17.8 MB | 0 |
| Exhaustive: every string of 1–6 characters over space, tab, `\n`, `\r`, `a`, `.`, `1`, U+00A0, U+0301, `中` (ids and HF's split pieces) | 1,111,110 strings | 0 |
| Random corpus, seed 1 (serial, and parallel with 64-byte chunks) | 100,000 samples, 110.8 MB | 0 |
| Random corpus, seed 777000001 | 100,000 samples, 110.9 MB | 0 |
| Random corpus, seed 5, fast path built from HF's own serialization (the engine's build path) | 5,000 samples, 5.6 MB | 0 |
| Class table vs Oniguruma | 1,112,064 scalar values × 6 classes | 0 |

- Corpus generator (`tokenizer_fast::corpus`): code in eight languages, JSON, Markdown, whitespace runs of 1–200
  characters (spaces, tabs, mixed, U+00A0, U+3000, VT, FF, trailing before `\n` / `\r\n`), numbers of 1–12 digits
  mixed with letters, CJK and kana, Korean, Thai, Arabic, Hebrew, Devanagari, emoji with ZWJ and variation selectors,
  combining marks after spaces, digits and punctuation, C0/C1 controls and random scalar values.
- Invalid UTF-8 never reaches the tokenizer: request bodies are parsed by `serde_json`, which refuses invalid UTF-8
  and lone surrogates, so every text is a valid `str`. U+FFFD and private-use characters are in the corpus.
- Engine unit tests (`src/tokenizer_mode.rs`, pack-gated; written, not yet run: build gate): the class table against Oniguruma; exhaustive strings
  up to 5 characters; 2,000 corpus samples; every file of `src/`, `docs/`, `tools/`, `native/`; the 25.6k edit
  prompt; serial, parallel and through `Prompt::encode_with` with and without the text cache.

## 5. Engine integration

- **Flag:** `WW_TOKENIZER=hf|fast|parallel` ([CONFIGURATION.md](../../CONFIGURATION.md)), runtime-switchable on a
  busy engine (ids do not change), read once per request when its prompt is encoded (`src/api.rs` `prepare`).
- **Build at boot:** from the served tokenizer's own serialization (`tokenizer_mode::build`). An unsupported shape
  leaves the fast path off with a log line; a boot with `fast` / `parallel` then fails, and `/admin/flags` refuses
  them.
- **Text cache:** `WW_AGENT_TEXT_CACHE` semantics unchanged: the same spans are memoised, with the same ids.
- **`parallel`:** its own 8-thread rayon pool (`ww-tokenize-N`), created at first use, so the experts' global pool
  is not touched. On the essay it saves ~6 ms over `fast`.
- **Proposed default:** `fast` once the engine tests pass and the GPU read-out confirms `prepare_ms`; `parallel`
  only if that read-out shows the remaining ~8 ms matter.

### 5.1 Expected effect (estimate)

- Pass-2 prime `prepare_ms` 0.49–0.52 s today. HF encode is 0.34–0.41 s of it on this host.
- With `fast`: ~0.09–0.18 s (subtracting the measured HF encode and adding 8 ms). Unmeasured; the GPU read-out
  decides.
- The rest of preparation (JSON parse of a 1.4 MB body, rendering) is untouched here.

## 6. Status and next

| Item | State |
|---|---|
| Micro-benchmark, exactness suite | done (this note) |
| Engine code, unit tests | written; `cargo test` pending the no-container build gate |
| GPU read-out | [context-restore bracket](../../benchmarks/harness/plans/context-restore-bracket.md), tokeniser flip in C2 / M2 |
| Default `fast` | after both of the above |
