# White Whale

![white-whale top: the live dashboard's overview page, generation and prompt-processing rates, active requests, efficiency gauges and both GPUs](docs/images/dashboard-overview.png)

*`white-whale top`, the built-in terminal dashboard ([docs/dashboard.md](docs/dashboard.md)), on production `white-whale:4c1fe9e` with one 196k-token coding session generating.*

White Whale is a ground-up Rust and CUDA inference engine for [DeepSeek V4.1 Flash, Diffbot EXL3 3bpw](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000), tuned for two NVIDIA RTX PRO 6000 Blackwell GPUs.

- **APIs:** it serves the Anthropic Messages, OpenAI Chat Completions and OpenAI Responses APIs plus DeepSeek-compatible paths directly to harnesses ([API.md](API.md)).
- **Features:** long contexts, concurrent sessions, prefix caching, and RAM/disk KV offload.
- **Where the numbers come from:** it was built and tuned on one system, the [benchmark workstation](#benchmark-workstation), and every published number comes from it. Other systems that meet the [requirements](#requirements) can run it but may not reach the same performance.
- **Names:** the crate, binary and image are `white-whale` ([names](docs/names.md)).

## Headline benchmarks

White Whale `tp2-r82` against the local vLLM recipe for the same checkpoint (2026-12-08). Both ran on the same two GPUs with the same scripts and prompts, with a fresh boot per run and three runs per engine. The values are medians. Details, ranges, per-run values and the method are in [BENCHMARKS.md](BENCHMARKS.md).

| Measure | White Whale | vLLM | Ratio |
|---|---:|---:|---:|
| Cold single-prompt prefill, 60k / 196k / 505k tokens | 13.0k / 12.9k / 12.2k tok/s | 9.9k / 10.0k / 9.4k tok/s | 1.32x / 1.29x / 1.29x |
| Cold single-prompt TTFT, 60k / 196k / 505k | 4.6 / 15.2 / 41.5 s | 6.1 / 19.6 / 53.5 s | 1.32x / 1.29x / 1.29x |
| Cold six-client 404k prime, to the last first token | 181 s (13.4k tok/s) | 269 s (9.0k tok/s) | 1.49x |
| Warm exact-repeat TTFT, 60k / 196k / 505k | 0.05 / 0.08 / 0.10 s | 0.19 / 0.28 / 0.43 s | 3.6x / 3.5x / 4.2x |
| First token after the prime (C6 404k, slowest client) | 1.20 s | 1.85 s | 1.5x |
| Mean TTFT in the six-client 404k burst | 181 s | 159 s | 0.88x (vLLM serves prompts one at a time) |
| Decode C1, one 404k coding session | 331 tok/s | 279 tok/s | 1.19x |
| Decode C6, six 404k coding sessions | 526 tok/s | 392 tok/s | 1.34x |
| 25.6k coding edits, C1 / C6 | 476 / 733 tok/s | 252 / 447 tok/s | 1.89x / 1.64x |
| Warm short coding decode, 1 / 4 / 6 clients | 431 / 764 / 778 tok/s | 252 / 450 / 495 tok/s | 1.71x / 1.70x / 1.57x |

Notes on the comparison:

- Both engines decode with their speculative drafters on, as served: White Whale with its production settings (DSpark drafter, code-tuned head, confidence gate, lookup drafting), vLLM with the recipe's DSpark k=5.
- Agent turns on the ~40k planning fixture are not in this table: White Whale answers tool turns in 0.22–0.24 s median (since 2026-12-11, [session L](benchmarks/reports/session-l-20261211.md)) and, since 2026-12-12, user turns in 0.24–0.25 s median for clients that re-send the reasoning (own-output reuse; 1.04–1.20 s without it, [session S](benchmarks/reports/session-s-20261213.md)), against vLLM's 0.18–0.27 s ([planning set](BENCHMARKS.md#planning-set-white-whale-vs-vllm-same-drafter)).
- Tokens per step, and so tok/s, depend on what the model writes ([throughput by content class](BENCHMARKS.md#throughput-by-content-class)); no row here is a drafter-off number.
- Restoring six cached 400k contexts took 2.6 s against vLLM's 1.5 s in the comparison; since 2026-12-13 it takes 0.82 s (asynchronous disk restores and the fast tokenizer, [session Y](benchmarks/reports/session-y-20261213.md)), not measured back to back.
- Both engines retrieved 5/5 needles at ~401k tokens in every run.
- White Whale's gated outputs are bit-identical across runs and to the A1/e0–e2/r68c reference classes.

Where vLLM still leads:

- mean and first-client TTFT of a burst (49 s first client against 180 s; arrival order reaches 31 s with identical outputs and, since `WW_PREFIX_EVICT=chain`, a first warm wave within 2 % of round robin, but is off because agent user turns got slower, [session X](benchmarks/reports/session-x-20261213.md));
- six concurrent cold prompts sharing a prefix (2.7 s against 12.4 s in the comparison; 3.4 s since `WW_PREFIX_SHARE=1`, [session G](benchmarks/reports/session-g-20261211.md); 2.6 s since `WW_PREFIX_SHARE_EXTENT=step`, [session W](benchmarks/reports/session-w-20261213.md), below vLLM's 2.66–3.17 s but not measured back to back);
- its intermittent best single-prompt prefill samples;
- the slowest client's first token in the first decode wave of the 400k essays (4.0–4.5 s against 5.4–6.0 s);
- a slightly shorter C1 step (18.32 against 18.68 ms) and more tokens per C6 step (4.79 against 4.62);
- the 100k needle at a 400-token budget (2/2 in two of three runs against 1/2);
- app-fixture decode at ~40–55k context, planning text above all: T = 1 188 against 161–167 tok/s (since session Q's split verification and session U's `WW_PDL=1`: 164–166 → 167–169 tok/s on one boot, [session U](benchmarks/reports/session-u-20261213.md)), C3 aggregate 306 against 240 ([planning set vs vLLM](BENCHMARKS.md#planning-set-white-whale-vs-vllm-same-drafter)).

The full list is in [BENCHMARKS.md](BENCHMARKS.md#where-vllm-still-wins). Earlier benchmark tables and reports are collected in [docs/notes/benchmark-history.md](docs/notes/benchmark-history.md).

## Requirements

| What | Needed |
|---|---|
| GPUs | **2 × NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120)**, enforced at startup; other GPUs on the host are fine (`WW_GPUS` picks the two) |
| Driver / CUDA | Driver 615.71.09 tested (reports CUDA 13.4; the CUDA 13.5 runtime runs on it) |
| Docker + NVIDIA toolkit | Docker 29.10.1 + Compose v5.8.0, NVIDIA Container Toolkit 1.20.2 with the `nvidia` runtime registered (tested) |
| Host RAM | 256 GB tested; less was not tested |
| Storage | NVMe: ~328 GiB model pack + ~192 GiB prefix and live-swap tiers |
| Model | [`diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000), revision `6110453b` |

CPU, build toolchain, fixed sizing, the memory budget and platform caveats (PCIe lanes, x8 + x8 boards): [docs/requirements.md](docs/requirements.md).

## Run

Compose runs `${WW_TP2_IMAGE:-white-whale:latest}` with the TP2 profile (`deploy/profiles/tp2-prefill.yml`, the production settings). Full walk-through, the `deploy/.env` variables and both image paths: [docs/setup.md](docs/setup.md).

```sh
# 1. Image: build this checkout as white-whale:latest (LATEST=1), or pull a release and pin it (tools/ww switch-image TAG)
LATEST=1 env -u SHELLOPTS bash deploy/build-image.sh source
#    docker pull ghcr.io/theogravity/white-whale:<version>
# 2. Setup: set WW_API_KEY (empty = open server on 0.0.0.0), WW_GPUS and WW_MODEL_DIR
cp deploy/.env.example deploy/.env
# 3. Start with the TP2 profile (creates the prefix directory, adds deploy/bundled-cuda.env for the self-contained image, waits until healthy)
tools/ww up
# 4. Health check: container, image, /health, /v1/models
tools/ww status
```

`tools/ww` (Python 3, standard library only) wraps Docker Compose with these files; every subcommand and what it runs: [Operate](docs/operate.md#commands).

Point a client at it: send `"model": "DeepSeek V4.1 Flash"` with `Authorization: Bearer $WW_API_KEY` to the Anthropic, OpenAI or DeepSeek routes ([API.md](API.md), [serving guide](docs/serving.md)), or print a coding client's launch line: `eval "$(tools/ww client claude)"` (also `codex`, `pi`, `omp`, `opencode`).

## Operate

| Task | Command |
|---|---|
| Start / stop | `tools/ww up`, `tools/ww down` (graceful; up to 4 min for in-flight requests) |
| State, logs, settings | `tools/ww status`, `tools/ww logs -f`, `tools/ww env` |
| Metrics / dashboard | `GET /metrics` (bearer token), live view [`ww-top`](docs/dashboard.md) |
| Upgrade / rollback | `tools/ww switch-image TAG` / `tools/ww rollback` (older tags: [CHANGELOG.md](CHANGELOG.md)), `tools/ww down` + `tools/ww up` |

Health, runtime flags, reasoning style, upgrade, rollback and the prefix-tier wipe rule: [docs/operate.md](docs/operate.md).

## Project guide

| Topic | Documentation |
|---|---|
| Hardware, sizing, memory budget, platform | [Requirements](docs/requirements.md) |
| Install, build or pull the image | [Setup](docs/setup.md) |
| Stop, logs, metrics, flags, upgrade, rollback, prefix tier | [Operate](docs/operate.md) |
| What runs on the benchmark workstation | [Workstation](docs/workstation.md) |
| Production images and what changed | [CHANGELOG.md](CHANGELOG.md) |
| Container, image, binary and variable names (rename aliases) | [Names](docs/names.md) |
| HTTP API: endpoints, wires, client recipes | [API.md](API.md) |
| API clients, context limits, KV offload | [Serving guide](docs/serving.md) |
| Reproduce benchmarks | [Benchmark index](benchmarks/) |
| Every variable, flag, route and profile | [CONFIGURATION.md](CONFIGURATION.md) |
| Design and analysis notes, open items | [Notes index](docs/notes/README.md) · [Open items](benchmarks/experiment-ledger.md#open-items-2026-12-09) |
| Architecture and tuning options | [Engine guide](docs/engine.md) |
| Build and test | [Testing guide](docs/testing.md) · CPU suite: `env -u SHELLOPTS bash tools/test_all.sh` |
| Live dashboard (`white-whale top`, also via `docker exec -it white-whale white-whale top`) | [Dashboard guide](docs/dashboard.md) |
| How it got fast | [FINDINGS.md](FINDINGS.md) |
| Conventions for changes | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Working notes for coding agents: layout, build/test, benchmarking rules | [AGENTS.md](AGENTS.md) |
| Terms used across the docs (C1/C6, prime, TTFT, drafter, ...) | [Glossary](docs/glossary.md) |
| How the docs are written | [Documentation guidelines](docs/documentation-guidelines.md) |
| Historical experiments and profiles | [Experiment ledger](benchmarks/experiment-ledger.md) · [Development history](docs/notes/development-history.md) · [Benchmark history and fixed faults](docs/notes/benchmark-history.md) · [Compose profiles](deploy/profiles/) |

## Benchmark workstation

| Component | Configuration |
|---|---|
| CPU | AMD Ryzen Threadripper PRO 9965WX, 24 cores / 48 threads |
| Memory | 256 GB DDR5-5600 |
| Inference GPUs | 2 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 96 GB each |
| Desktop GPU | NVIDIA GeForce RTX 5080, excluded from benchmarks |
| Storage | Samsung 9100 PRO NVMe drives |

- The current comparison ([BENCHMARKS.md](BENCHMARKS.md)) ran at the 600 W default with no clock lock: stock GPU clocks, 600 W, no offsets (`<run>.ambient` in its 2026-12-08 results; `/etc/lact/config.yaml` sets only the power cap and fans).
- Some older results in [docs/notes/benchmark-history.md](docs/notes/benchmark-history.md) used 375 W per inference GPU.
- Detailed CPU/GPU settings and their benchmark dates are in [workstation measurements](benchmarks/results/workstation/); that folder records the 2026-11-25 overclocked state (+450 MHz core / +4000 MHz VRAM offsets, 180 W CPU cap).

## Acknowledgements

White Whale builds on work by others:

- [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) for the DeepSeek V4.1 Flash model, its prompt format and the DSpark drafter, [FlashMLA](https://github.com/deepseek-ai/FlashMLA) and [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) (the index scorer ports DeepGEMM's SM120 MQA scheduling).
- [Diffbot](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000) for the calibrated EXL3 pack, the code-tuned drafter and the recipe kernels and CPU expert runtime.
- turboderp's [ExLlamaV3](https://github.com/turboderp-org/exllamav3) for the EXL3 format and kernels.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) for the SM120 sparse-MLA prefill kernel.
- [vLLM](https://github.com/vllm-project/vllm), the reference implementation the engine is measured against, and [LMCache](https://github.com/LMCache/LMCache), its prefix-cache tiers.
- Hugging Face [tokenizers](https://github.com/huggingface/tokenizers) for tokenization.
- NVIDIA's [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit), [CUB](https://github.com/NVIDIA/cccl), cuBLAS and cuBLASLt.

Licenses and the required notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

The engine, tools, and documentation are licensed under MIT. Model weights, CUDA libraries, and third-party dependencies retain their respective licenses. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
