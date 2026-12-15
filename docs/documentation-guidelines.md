# Documentation guidelines

How White Whale documentation is written and where each fact goes. Read it before you add to or edit any document in
this repo; reviewers check changes against it.

## 1. Purpose line

Every document opens with one or two lines that say what it is for and who should read it.

## 2. Document map

One place per fact. Every other place links to it.

| Document | Holds | Does not hold |
|---|---|---|
| [README.md](../README.md) | Summary: the headline table, at most 6 requirement rows, minimal run and operate commands, the project guide | Detailed numbers, image history |
| [BENCHMARKS.md](../BENCHMARKS.md) | The current White Whale vs vLLM comparison | Old comparisons ([benchmark history](notes/benchmark-history.md)) |
| [FINDINGS.md](../FINDINGS.md) | The optimisation journey: what was tried, what worked, why | The per-round record |
| [CHANGELOG.md](../CHANGELOG.md) | Production image history | Nothing else; never repeat image history inline elsewhere |
| [AGENTS.md](../AGENTS.md) | Working rules for agents: layout, build and test, benchmarking rules, records | Doc rules (this file), code conventions ([CONTRIBUTING.md](../CONTRIBUTING.md)) |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Conventions for code changes (runtime flags, production promotions) | Working rules (AGENTS.md) |
| [CONFIGURATION.md](../CONFIGURATION.md) | Every flag and setup variable | Hand edits: it is generated from `tools/configuration.toml`; edit the toml |
| [API.md](../API.md) | HTTP endpoints, request and response details | Flags |
| `docs/*.md` | Deep dives: requirements, setup, operate, workstation, names, engine, dashboard, [pack migration](pack-migration.md), [glossary](glossary.md) | Dated records |
| `docs/notes/*.md` | Dated records. The status sits in the header comment; `tools/gen_notes_index.py` builds the index | Rewrites: append a dated correction instead |
| `benchmarks/reports/*.md` | Session records | Current status |
| [benchmarks/experiment-ledger.md](../benchmarks/experiment-ledger.md) | The experiment record and the open-items list | — (there is no TODO.md) |

## 3. Truthfulness

- Every number is traceable to a report, the ledger, a note or raw data. Link it.
- Label untested things as untested, and estimates as estimates.
- Never change a fact or number while restyling.
- A correction is added with a date and a pointer. The original record stays.

## 4. Form

| Rule | Detail |
|---|---|
| Short paragraphs | No paragraph over ~4 rendered lines (~400 characters); no table cell over ~300 characters |
| Lists and tables | A sentence with more than two numbers or links becomes a table or list |
| Long cells | Move the detail to a list or a linked subsection under the table. CHANGELOG rows keep one row per image: a lead line, then labelled `<br>` lines (**Effect:**, **Identity:**, **Also brings:**, **Rollback:**), each part under ~300 characters |
| Structure | Use headings, not nested parentheses |
| Cross-references | No "see below" without an anchor link |
| Terms | Define a term at first use or link the [glossary](glossary.md) |
| Names | As in [names.md](names.md): White Whale, `white-whale`, vLLM, DeepSeek V4.1 Flash, RTX PRO 6000 Blackwell |
| Units | tok/s, ms, s; GiB for binary sizes (VRAM, buffers), GB only where the source uses decimal units; en dash for ranges (4.0–4.5 s) |
| Tense | Present tense for current behaviour; past tense with a date for measurements |
| Voice | Active voice: "the engine", not "we" (FINDINGS may keep the journey voice) |
| Plain words | One idea per sentence; no hedges ("somewhat", "fairly", "it seems") |

## 5. Process

- Before committing, run:
  - `python3 tools/check_links.py`
  - `python3 tools/check_names.py`
  - `python3 -m unittest discover -s tests -p 'test_docs*'` and `-p 'test_names*'`
  - `python3 tools/gen_configuration.py --check` and `python3 tools/gen_notes_index.py --check`
- A new fact goes to its owning document as a row. Never append it to a README sentence.
- Every production promotion gets a CHANGELOG entry, a ledger entry and an updated status line.
- Every dated note gets an index entry (rerun `tools/gen_notes_index.py`).

## 6. Example

From [FINDINGS.md](../FINDINGS.md) (2026-12-11 readability sweep). Before: one sentence with three facts, four
parentheticals and two links.

> The memory side produced its own fixes: deferred and all-device frees (rounds 18b and 34), evict-until-free on an
> OOM retry (round 35b) and physical preflight of large scratch (rounds 51–56) ([ledger, rounds 34–42](../benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials),
> [round 56](../benchmarks/experiment-ledger.md#round-56-smaller-scratch-preflight-with-2-gib-expert-headroom-2026-12-03)).

After: a lead line with the links, then one fact per bullet.

> The memory side produced its own fixes ([ledger, rounds 34–42](../benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials), [round 56](../benchmarks/experiment-ledger.md#round-56-smaller-scratch-preflight-with-2-gib-expert-headroom-2026-12-03)):
>
> - deferred and all-device frees (rounds 18b and 34);
> - evict-until-free on an OOM retry (round 35b);
> - physical preflight of large scratch (rounds 51–56).
