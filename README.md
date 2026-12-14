# White Whale

![white-whale top: the live dashboard's overview page, generation and prompt-processing rates, active requests, efficiency gauges and both GPUs](docs/images/dashboard-overview.png)

White Whale is a ground-up Rust and CUDA inference engine for [DeepSeek V4.1 Flash, Diffbot EXL3 3bpw](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000), tuned for two NVIDIA RTX PRO 6000 Blackwell GPUs.

- **APIs:** it serves the Anthropic Messages, OpenAI Chat Completions and OpenAI Responses APIs plus DeepSeek-compatible paths directly to harnesses ([API.md](API.md)).
- **Features:** long contexts, concurrent sessions, prefix caching, and RAM/disk KV offload.
- **Where the numbers come from:** it was built and tuned on one system, the [benchmark workstation](#benchmark-workstation), and every published number comes from it. Other systems that meet the [requirements](#requirements) can run it but may not reach the same performance.
- **Names:** the crate, binary and image are `white-whale` ([names](docs/names.md)).

## Headline benchmarks

The table compares production White Whale (`white-whale:4c1fe9e`) with the local vLLM recipe for the same checkpoint
(session V, 2026-12-14). Per-run values, the method and the caveats are in [BENCHMARKS.md](BENCHMARKS.md).

- Both engines ran on the same two GPUs with the same scripts and prompts, a fresh boot per run.
- Each engine ran **two runs (the user's decision, not three)**; values are the mean of the two runs.
- Terms such as TTFT, C1 / C6 and prime are defined in the [glossary](docs/glossary.md).

| Measure | White Whale | vLLM | Δ |
|---|---:|---:|---:|
| Cold single-prompt TTFT, 60k / 196k / 505k tokens\* | 4.75 / 14.95 / 39.47 s | 10.11 / 32.86 / 86.13 s | −53 / −55 / −54 % |
| Cold six-client 404k prime, to the last first token\* | 183.9 s | 413.1 s | −55 % |
| Warm exact-repeat TTFT, 60k / 196k / 505k | 0.077 / 0.091 / 0.119 s | 0.192 / 0.281 / 0.429 s | −60 / −68 / −72 % |
| Decode C1 / C6, 404k coding sessions | 332 / 591 tok/s | 282 / 396 tok/s | +18 / +49 % |
| 25.6k coding edits, C1 / C6 | 482 / 736 tok/s | 252 / 454 tok/s | +92 / +62 % |
| Six cached ~401k contexts restored (essays, second pass) | 0.85 s | 1.55 s | −45 % |
| 400k essays, six clients, second pass | 330 tok/s | 192 tok/s | +72 % |
| Planning C1, T = 0 / T = 1 (seed bases 1000, 20261210) | 192 / 180 / 175 tok/s | 201 / 190 / 192 tok/s | −4.3 / −5.5 / −8.6 % |
| Planning C3, T = 1, aggregate | 268 tok/s | 312 tok/s | −14 % |
| Agent turns, median TTFT: tool / user | 0.238 / 0.215 s | 0.189 / 0.253 s | +26 / −15 % |

\* vLLM's prefill ran with its [Engram tables](docs/glossary.md#engram) mostly out of the page cache (2.4 % cached in V2).
This session did not control that. With a third of the tables cached, vLLM's cold 505k prompt took 52.6 s
([BENCHMARKS.md](BENCHMARKS.md#vllm-prefill-depends-on-the-page-cache)).

Notes on the comparison:

- Both engines decode with their speculative [drafters](docs/glossary.md#drafter) on, as served:
  - White Whale with its production settings: DSpark drafter, code-tuned head, confidence gate, lookup drafting;
  - vLLM with the recipe's DSpark k=5.
- Tokens per step, and so tok/s, depend on what the model writes ([throughput by content class](BENCHMARKS.md#throughput-by-content-class)). No row here is a drafter-off number.
- Both engines retrieved 5/5 needles at ~401k tokens in every run.
- White Whale's outputs were identical across runs and to the frozen references.

Where vLLM still leads ([details](BENCHMARKS.md#where-vllm-still-wins)):

| Case | White Whale | vLLM | Note |
|---|---:|---:|---|
| Planning decode at ~40–55k context | Planning rows above | | |
| Tool-turn TTFT | Agent-turn row above | | |
| First client of a six-prompt burst | 184 s | 70 s | White Whale reaches the last first token 229 s sooner |
| C1 step (slightly shorter in vLLM) | 18.31 ms | 17.89 ms | White Whale commits 6.10 tokens per step, vLLM 5.07 |

Earlier benchmark tables and reports are collected in [docs/notes/benchmark-history.md](docs/notes/benchmark-history.md).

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

Most installations run the published image `ghcr.io/theogravity/white-whale:<version>`. It is self-contained: the CUDA runtime is bundled, and only the NVIDIA driver comes from the host.

- `deploy/compose.published.yml` runs it with the production settings, using plain Docker Compose.
- Full walk-through, logs, upgrade and rollback: [Setup, Run the published image](docs/setup.md#run-the-published-image).

```sh
# 1. Requirements: two RTX PRO 6000 Blackwell cards, NVIDIA Container Toolkit, ~520 GiB NVMe (table above)
# 2. Model pack (~328 GiB) at the pinned revision, into the compose default directory
hf download diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000 \
  --revision 6110453b901e4b51da66f539f3802b5c7f18e8e8 --local-dir /mnt/models/dsv41-flash-exl3
# 3. The compose file: clone the repo (or fetch only the compose file and its plan, see Setup)
git clone https://github.com/theogravity/white-whale.git && cd white-whale
# 4. Three variables in deploy/.env, beside the compose file (an empty WW_API_KEY = open server on 0.0.0.0)
cat > deploy/.env <<EOF
WW_API_KEY=$(openssl rand -hex 32)
WW_GPUS=1,2
WW_MODEL_DIR=/mnt/models/dsv41-flash-exl3
EOF
# 5. Prefix tier directory (~192 GiB on NVMe; the container runs as 1000:1000, see Setup), then start
mkdir -p ~/.cache/ds4-flash-rs/prefix && chmod 700 ~/.cache/ds4-flash-rs/prefix
docker compose -f deploy/compose.published.yml up -d
# 6. Check: health (no key), the model list (bearer token), the live dashboard
curl -s http://127.0.0.1:8001/health
set -a; . deploy/.env; set +a
AUTH=$(mktemp); printf 'Authorization: Bearer %s\n' "$WW_API_KEY" > "$AUTH"   # key off the command line
curl -fsS http://127.0.0.1:8001/v1/models -H @"$AUTH"
docker exec -it white-whale white-whale top
```

Point a client at it: send `"model": "DeepSeek V4.1 Flash"` with `Authorization: Bearer $WW_API_KEY` to the Anthropic, OpenAI or DeepSeek routes ([API.md](API.md), [serving guide](docs/serving.md)).

**Build it yourself:** the image builds from this checkout, and `tools/ww` (Python 3, standard library only) is the development path: start and stop, image pins, rollback, client launch lines such as `eval "$(tools/ww client claude)"`. Steps: [Setup on another machine](docs/setup.md#setup-on-another-machine); every `ww` command: [Operate](docs/operate.md#commands).

## Operate

`C` stands for `docker compose -f deploy/compose.published.yml`. The `tools/ww` column is the development path from a checkout.

| Task | Published image | `tools/ww` |
|---|---|---|
| Start / stop | `C up -d`, `C down` (graceful; up to 4 min for in-flight requests) | `tools/ww up`, `tools/ww down` |
| State, logs | `C ps`, `GET /health`, `docker logs -f white-whale` | `tools/ww status`, `tools/ww logs -f`, `tools/ww env` |
| Metrics / dashboard | `GET /metrics` (bearer token), `docker exec -it white-whale white-whale top` ([dashboard](docs/dashboard.md)) | The same, or `tools/ww top` |
| Upgrade | Set `WW_VERSION=<version>` in `deploy/.env`, or use a newer copy of the compose file; then `C up -d` | `tools/ww switch-image TAG`, then `tools/ww down` + `tools/ww up` |
| Rollback | Set `WW_VERSION=<older version>` (versions: [CHANGELOG.md](CHANGELOG.md)); then `C up -d` | `tools/ww rollback`, then `tools/ww down` + `tools/ww up` |

Health, runtime flags, reasoning style, upgrade, rollback and the prefix-tier wipe rule: [docs/operate.md](docs/operate.md).

## Project guide

| Topic | Documentation |
|---|---|
| Hardware, sizing, memory budget, platform | [Requirements](docs/requirements.md) |
| Run the published image, or build it yourself | [Setup](docs/setup.md) |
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

- The current comparison ([BENCHMARKS.md](BENCHMARKS.md)) ran with stock GPU clocks: the 600 W default, no clock lock, no offsets.
  The record is `<run>.ambient` in its 2026-12-08 results; `/etc/lact/config.yaml` sets only the power cap and fans.
- Some older results in [docs/notes/benchmark-history.md](docs/notes/benchmark-history.md) used 375 W per inference GPU.
- Detailed CPU/GPU settings and their benchmark dates are in [workstation measurements](benchmarks/results/workstation/).
  That folder records the 2026-11-25 overclocked state: +450 MHz core and +4000 MHz VRAM offsets, a 180 W CPU cap.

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
