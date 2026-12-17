# Docs index

The map of White Whale's documentation: start here to find the document that owns a topic.

Long-lived references (kept current):

| Document | What it covers |
|---|---|
| [thelio-192.md](../deploy/thelio-192.md) | Experimental 192 GiB host profile, preflight and first inference on a Thelio Mira AI |
| [requirements.md](requirements.md) | Hardware, software, fixed sizing, memory and storage budget, platform caveats |
| [setup.md](setup.md) | Install on a new host: run the published image with `deploy/compose.published.yml`, or build the image and use `tools/ww` |
| [operate.md](operate.md) | The `tools/ww` commands, metrics, runtime flags, upgrade, rollback, prefix tier and live swap |
| [workstation.md](workstation.md) | What runs on the benchmark workstation: TP2 profile defaults, its env-file bridge and model rotation |
| [names.md](names.md) | Container, image, binary and variable names, rename aliases |
| [engine.md](engine.md) | Engine internals: generation, drafters, memory, recovery |
| [serving.md](serving.md) | API pointer, prefix and live-KV tiers, context limits |
| [testing.md](testing.md) | Test suites and how to run them |
| [dashboard.md](dashboard.md) | The live terminal dashboard (`white-whale top`, `ww-top`) and the `/metrics` extension spec |
| [glossary.md](glossary.md) | Benchmark, engine and speculation terms (C1/C6, TTFT, prime, drafter, prefix tier, ...) |
| [documentation-guidelines.md](documentation-guidelines.md) | How the documentation is written and where each fact goes; read before editing any document |

Root documents:

| Document | What it covers |
|---|---|
| [README](../README.md) | Summary: what White Whale is, headline numbers, requirements, run, operate |
| [CHANGELOG.md](../CHANGELOG.md) | Production images, newest first, with what changed |
| [CONFIGURATION.md](../CONFIGURATION.md) | Every setup variable, engine flag, runtime flag, route, CLI flag and Compose profile (generated) |
| [BENCHMARKS.md](../BENCHMARKS.md) | The current White Whale vs vLLM comparison and its method |
| [FINDINGS.md](../FINDINGS.md) | The optimisation journey: method, phases, what worked and what did not, with sources |
| [API.md](../API.md) | Request and response details of the HTTP API |
| [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) | Third-party licenses and notices |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Engine conventions for changes (new flags are runtime-switchable by default) |
| [AGENTS.md](../AGENTS.md) | Working notes for coding agents: layout, build/test, benchmarking rules |

Records:

- [Design and analysis notes](notes/README.md): every dated note with its status (open, promoted, measured, rejected, superseded, record) and conclusion.
- [Experiment ledger](../benchmarks/experiment-ledger.md): measured outcomes of every round and the [open items](../benchmarks/experiment-ledger.md#open-items-2026-12-09). The retired TODO.md queue's final snapshot is `git show 57a1834:TODO.md`.
- [Benchmark harness](../benchmarks/harness/README.md): how to measure, warm bracket mode, analysis scripts and pitfalls.
