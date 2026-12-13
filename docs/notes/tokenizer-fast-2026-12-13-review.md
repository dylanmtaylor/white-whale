<!-- status: record
conclusion: MERGE-with-fixes, after the engine build gate. Review of feature/tokenizer-fast (2439d221). No divergence found: an independent differential fuzzer (benchmarks/micro/tokenizer-fuzz-20261213, HF tokenizers 0.22.2 on Oniguruma 69.9.3 as reference, pieces and ids, serial and parallel cuts) ran 28.9M every-scalar-in-context cases, 65M random strings, 40,400 long documents (2-62 kB, then repeated past 256 KiB for parallel) and every added-token literal in text: 0 mismatches. Class table equals Oniguruma for every scalar value, including stage 3's negated and union classes. Added-token literals are not a divergence: the engine encodes message text with plain (added vocabulary removed) on both paths. Headline reproduced: essay 362.5 ms (HF) vs 8.0 ms (fast) vs 1.8 ms (parallel x8). Fixes on review/tokenizer-fast-fixes: CONFIGURATION.md was stale (gen_configuration --check and one Python test failed); word-cache hash seeded per process (crafted-collision hardening); per-thread scratch released after a piece over 65,536 bytes. Post-gate: engine cargo test, move tokenizer_mode::build before model.warm_up, keep parallel off until its 8 unpinned threads are checked against the CPU expert pools.
link: tokenizer-fast-2026-12-13.md
-->
# Review: exact fast prompt tokenisation (`WW_TOKENIZER`) (2026-12-13)

Independent review of `origin/feature/tokenizer-fast` (`2439d221`); design and measurements in the
[tokenizer note](tokenizer-fast-2026-12-13.md). CPU only: a GPU session ran during the review, so the engine crate was
not compiled. Every claim below comes from a standalone crate or from reading the diff.

**Verdict: MERGE-with-fixes, after the engine build gate.**

- Merge `review/tokenizer-fast-fixes` (the feature commit plus the review fixes, section 4).
- Before the merge, run the engine `cargo test` (section 6): the engine crate has never compiled with this change.
- Keep the default `hf` until the GPU read-out in the
  [context-restore bracket](../../benchmarks/harness/plans/context-restore-bracket.md); keep `parallel` off until
  finding L3 is checked.

## 1. Exactness: no divergence found

Tool: `benchmarks/micro/tokenizer-fuzz-20261213` ([README](../../benchmarks/micro/README.md#tokenizer-fuzzer-review-2026-12-13)),
written for this review. It includes `src/tokenizer_fast.rs` by path and builds the fast path the way the engine
does (`from_served`: the served tokenizer's own serialization).

- **Reference:** HF `tokenizers` 0.22.2 with Oniguruma (`onig` 6.5.3, `onig_sys` 69.9.3, the engine's lockfile
  versions), added vocabulary removed: the engine's `plain` tokenizer.
- **Per case:** the pre-tokenizer pieces (byte offsets, from HF's `pre_tokenize`), the ids of `encode`, and the ids of
  `encode_parallel_min` with 1- and 7-byte minimum chunks (a cut at every `safe_split` position).

| Set | Cases | Mismatches |
|---|---:|---:|
| `classes`: `\p{N}`, `\p{L}`, `\p{M}`, `\p{P}`, `\p{S}`, `\s`, plus `[^\r\n\p{L}\p{P}\p{S}]`, `[\p{L}\p{M}]`, `[\p{P}\p{S}]` as Oniguruma compiles them | 1,112,064 scalar values × 9 | 0 |
| `scalars`: every scalar value in 24 contexts (letters, space, punctuation, newline, digits, combining mark, CJK, NBSP, U+3000, CRLF) and as runs of 3 and 7 | 28,913,664 | 0 |
| `random` (seeds 1, 99, 20261213, 4242): 1–24 characters over 122 class-signature representatives and named edge characters; seed 4242 also draws any scalar value for 1/4 of the cases | 65,000,000 | 0 |
| `long` (seeds 1, 7, 31337): 2–62 kB documents (pieces over the 64-byte cache bound, letter / space / mark / punctuation runs of 65–465 characters, the author's corpus), then the same text repeated past 256 KiB through `encode_parallel` | 80,800 (40,400 documents × 2 paths) | 0 |
| `added`: each of the 1,283 added-token literals alone, inside words, between spaces, next to digits, repeated | 6,415 | 0 |
| Fixtures of the tokenizer note (regenerated with `fixtures.py`), serial and parallel | 7 fixtures, 17.8 MB | 0 |

Named edge characters in the `random` alphabet: U+0085, U+00A0, U+180E, U+200B–U+200D, U+2028, U+2029, U+FEFF,
U+3000, U+FE0F, U+1F3FD, U+E0001, VT, FF, U+001C, the CJK and kana range ends and their neighbours (U+3100, U+303F,
U+9FA6), Hangul, Khitan, Nag Mundari, Roman numerals, superscripts, fractions, Arabic-Indic and fullwidth digits.

### 1.1 Semantics checked by reading

| Question | Answer |
|---|---|
| Regex engine HF uses | Oniguruma (`src/utils/onig.rs`, `Regex::new`: Ruby syntax, no options). `Split(Isolated)` keeps matches and the gaps between them as pieces (`pattern.rs` `find_matches`) |
| Unicode version | Irrelevant for this lockfile: the table built from `regex-syntax` 0.8.12 equals Oniguruma's for every scalar value. A dependency bump is caught by the engine test `class_table_matches_oniguruma_for_every_scalar_value` (no pack needed) |
| Stage 3 alternation order | Matches Oniguruma's leftmost-first backtracking for all six alternatives (the note's table is right). Digits never reach stage 3 inside a longer piece: stage 1 isolates every `\p{N}` run, in groups of 3 from the run's start |
| Normalizer, post-processor | Normalizer: empty `Sequence`. Post-processor `ByteLevel(trim_offsets=false)` changes offsets only; `encode(s, false)` adds no special tokens |
| BPE options | `dropout`, `unk_token`, `continuing_subword_prefix`, `end_of_word_suffix` null; `fuse_unk`, `byte_fallback` false; `ignore_merges` absent. All 256 byte characters are in the vocabulary |
| Merge loop | Same heap order as HF's `Merge` (lowest rank, then lowest position), same stale-entry check, same neighbour pushes. Duplicate merges: the later rank wins on both sides (HashMap `collect`) |
| Added tokens (`<think>`, `｜DSML｜`, `<｜User｜>`, ...) | Not a divergence. The engine already encodes every ordinary-text span with `plain` (`src/chat.rs`, added vocabulary removed), so text that spells a control token is ordinary BPE on both paths; control tokens are pushed by id |

## 2. Findings

| Id | Severity | Finding | State |
|---|---|---|---|
| M1 | Medium | `CONFIGURATION.md` is stale on the branch: `src/main.rs` gained two lines, so three generated `src/main.rs:N` references moved. `gen_configuration.py --check` fails, and so does one of the 351 Python tests | Fixed (regenerated) |
| M2 | Medium | `tokenizer_mode::build` runs after `model.warm_up` in `api::serve`. A `WW_TOKENIZER=fast` or `parallel` boot on an unsupported tokenizer.json fails only after the whole warm-up (minutes) | Fixed (2026-12-13, main session): `build` now runs before `warm_up` in `api::serve`; compiled only at the post-gate build |
| L1 | Low | The word cache hashes request text with an unseeded rotate-multiply hash. A crafted prompt can put up to 65,536 cached pieces in one probe chain (authenticated API only) | Fixed: `SeededFx`, a per-process random start state for the word cache; the merge table keeps the unseeded hash (its keys are fixed) |
| L2 | Low | Per-thread scratch (`syms` 16 B and heap 12 B per byte of the longest piece) keeps its peak capacity. A 32 MiB letter run pins ~0.9 GiB in that `spawn_blocking` thread until tokio retires it (10 s idle) | Fixed: released after a text whose longest piece exceeded 65,536 bytes |
| L3 | Low | `parallel`: 8 threads, fixed (`POOL_THREADS`), unpinned. During decode, 2 ms bursts on 8 threads can land on the CPU expert pools' cores. The portability rule asks for a `WW_*` size | Open: keep `parallel` off; if it is ever promoted, add a thread-count variable and check decode step times during a large prompt |
| I1 | Info | Word-cache memory bound: 65,536 entries × (≤ 64 B key + ≤ 256 B ids) ≈ 20 MiB plus map overhead per thread, one cache per `spawn_blocking` thread (at most the encoder semaphore's count) | As designed |
| I2 | Info | The fuzzer's `long` mode overflowed 2 MiB rayon worker stacks inside Oniguruma's `match_at`; cause: nested work-stealing in the fuzzer itself. HF and fast on a fresh 2 MiB thread (tokio's default) encode every 1.4 MB fixture | Not an engine finding |

Runtime flag and text cache (read, not run):

- `configured()` is read once per request in `prepare` (`spawn_blocking`), so a flip applies from the next request;
  a request already past `prepare` keeps its ids. No `idle_only` needed: every value gives the same ids.
- Reset returns to the boot value; `fast` / `parallel` are refused while `AVAILABLE` is false; a `hf` boot is never
  affected by an unsupported shape (log line only).
- The text cache is keyed by text only. That is safe because the ids of a text do not depend on the mode
  (section 1); a mode flip therefore cannot serve ids another mode would not compute.

Conventions: flag registered in `FLAGS`, `env_registry`, `configuration.toml`, `override.yml` / `gen_override.py`
and the runtime-flag tests; no `DS4_` literals; no model-rotation tool mention; no key in the diff.

## 3. Measurements (CPU, GPU session running)

`ww-tokenizer-fuzz bench`, best of 3, fixtures regenerated by `fixtures.py`. Run 1 is the feature commit, run 2 the
fixes branch; the HF column moved by the same share, so the difference is host load (load average 4–10).

| Fixture | MB | HF ms (1 / 2) | fast cold ms | fast warm ms | parallel ×8 ms |
|---|---:|---:|---:|---:|---:|
| essay-400k | 1.36 | 362.5 / 418.7 | 8.0 / 9.4 | 7.8 / 9.1 | 1.8 / 1.8 |
| vault-404k | 1.44 | 388.0 / 431.9 | 8.4 / 9.7 | 8.2 / 9.4 | 1.8 / 2.0 |
| edit-25k | 0.48 | 92.2 / 106.5 | 2.4 / 2.8 | 2.4 / 2.7 | 2.4 / 2.7 |
| app-largest | 0.40 | 56.6 / 58.4 | 3.8 / 3.9 | 1.9 / 1.9 | 1.8 / 1.9 |
| app-all-unique | 11.14 | 1,697.9 / 1,716.6 | 97.6 / 99.2 | 64.1 / 71.3 | 62.4 / 68.9 |
| mixed-1.4mb-one | 1.48 | 393.8 / 369.1 | 19.6 / 20.3 | 9.1 / 9.1 | 3.5 / 3.9 |
| mixed-1.4mb-files | 1.48 | 288.1 / 289.8 | 19.7 / 19.6 | 9.3 / 9.0 | 9.9 / 9.6 |

- The note's headline (essay 337–407 ms → 7.8–9.1 ms `fast`, 1.8–2.1 ms `parallel`) reproduces.
- Boot cost (`boot`): class table 53 ms; `from_served` including it 137 ms.

## 4. Fixes on `review/tokenizer-fast-fixes`

| Change | Validation |
|---|---|
| `CONFIGURATION.md` regenerated | `gen_configuration.py --check`; Python tests 351 OK (5 skipped) |
| `src/tokenizer_fast.rs`: `SeededFx` for the word cache (L1) | Compiled in the fuzzer crate (no warnings); `scalars`, `random` 20M, `added`, `long` 20,000 and the fixtures: 0 mismatches |
| `src/tokenizer_fast.rs`: release `syms` / `heap` above `SCRATCH_KEEP` (L2) | Same runs |
| `benchmarks/micro/tokenizer-fuzz-20261213/` and its README section | This review |

Both code changes use `std` only and touch no engine interface. They still need the engine build (section 6).

## 5. Note and ledger accuracy

- The tokenizer note's numbers match this review's reproduction (section 3) and its claims of exactness hold on a
  larger, independent set (section 1).
- The note's §4 correctly marks the engine unit tests as written, not run.
- The ledger line and the bracket-plan addition (`C2` / `M2` flip, `prompt_tokens` gate) are consistent with the code.

## 6. After the engine build gate

1. `cargo test --release --locked --features recipe-prefill,flashinfer-prefill tokenizer_ runtime_flags:: chat::`:
   `tokenizer_mode::tests` (class table, exhaustive 5, corpus, sources, `Prompt::encode_with` with and without the
   text cache) and `tokenizer_switches_at_runtime_and_is_refused_without_the_fast_path`.
2. Move `tokenizer_mode::build` before `model.warm_up` in `api::serve` (M2); confirm a boot with `WW_TOKENIZER=fast`
   on a modified tokenizer.json fails at once.
3. GPU read-out as planned: pass-2 prime `prepare_ms` and `usage.prompt_tokens` equal between `hf` and `fast` arms.
4. Only if `parallel` is wanted: decode step times while a 1.4 MB prompt is prepared, `parallel` against `fast` (L3).
