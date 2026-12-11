# Docs index

Long-lived references (kept current):

| Document | What it covers |
|---|---|
| [engine.md](engine.md) | Engine internals: generation, drafters, memory, recovery |
| [serving.md](serving.md) | API pointer, prefix and live-KV tiers, context limits |
| [testing.md](testing.md) | Test suites and how to run them |
| [dashboard.md](dashboard.md) | The `ww-top` live terminal dashboard and the `/metrics` extension spec |

Root documents:

| Document | What it covers |
|---|---|
| [README](../README.md) | What White Whale is, headline numbers, requirements, setup, operation, build |
| [CONFIGURATION.md](../CONFIGURATION.md) | Every setup variable, engine flag, runtime flag, route, CLI flag and Compose profile (generated) |
| [BENCHMARKS.md](../BENCHMARKS.md) | The current White Whale vs vLLM comparison and its method |
| [FINDINGS.md](../FINDINGS.md) | The optimisation journey: method, phases, what worked and what did not, with sources |
| API.md (forthcoming) | Request and response details of the HTTP API |
| [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) | Third-party licenses and notices |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Engine conventions for changes (new flags are runtime-switchable by default) |

Records:

- [Design and analysis notes](notes/README.md): every dated note with its status (open, promoted, measured, rejected, superseded, record) and conclusion.
- [Experiment ledger](../benchmarks/experiment-ledger.md): measured outcomes of every round and the [open items](../benchmarks/experiment-ledger.md#open-items-2026-12-09). The retired TODO.md queue's final snapshot is `git show 57a1834:TODO.md`.
- [Benchmark harness](../benchmarks/harness/README.md): how to measure, warm bracket mode, analysis scripts and pitfalls.
