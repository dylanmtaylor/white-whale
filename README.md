# White Whale

White Whale is a ground-up Rust and CUDA inference engine for [DeepSeek V4.1 Flash, Diffbot EXL3 3bpw](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000), tuned for two NVIDIA RTX PRO 6000 Blackwell GPUs. It provides Anthropic Messages and OpenAI Chat Completions APIs and supports long contexts, concurrent sessions, prefix caching, and RAM/disk KV offload. The binary, crate and image tags are still `ds4-flash-rs` pending a rename round.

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

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's gated outputs are bit-identical across runs and to the r68c references.

Where vLLM still leads:

- mean and first-client TTFT of a burst;
- six concurrent cold prompts sharing a prefix (2.7 s against 12.4 s);
- restoring six cached 400k contexts (1.5 s against 2.6 s);
- its intermittent best single-prompt prefill samples.

See [BENCHMARKS.md](BENCHMARKS.md#where-vllm-still-wins). Earlier benchmark tables and reports are collected in [docs/benchmark-history.md](docs/benchmark-history.md).

## Run

Requirements: Linux, Rust, CUDA Toolkit, Docker Compose, NVIDIA Container Toolkit, and the model checkpoint downloaded to `/mnt/models/dsv41-flash-exl3`.

The production TP2 image is `ds4-flash-rs:tp2-r82-20261208` (also tagged `ds4-flash-rs:latest`), selected 2026-12-08 after the r82 bracket. Its settings are `benchmarks/harness/production.env`, mirrored in the model-cli template and listed in `deploy/profiles/tp2-prefill.yml`; that profile's default image tag predates r82, so set `DS4_TP2_IMAGE`. The Xid 31 prompt-path fault of 2026-12-04/05 was traced to an LSE stride bug in the FlashInfer sparse-MLA prefill launch and fixed (`benchmarks/reports/lse-stride-fix-validation-20261205.md`); every later image passes the 400k retrieval gate, poison-mode lifetime boots and the full A/B brackets with bit-identical greedy outputs.

The benchmark workstation uses the pinned image alias. For a local build, prepare the exact runtime and export its own image override from this repository.

```sh
runtime=dc75087
build_dir=$(mktemp -d)
git worktree add --detach "$build_dir/runtime" "$runtime"
git clone https://github.com/flashinfer-ai/flashinfer.git "$build_dir/flashinfer"
git -C "$build_dir/flashinfer" checkout 946200de1ae94fc93fdd0926f0a13afd1fa7f0f1
(cd "$build_dir/runtime" && DS4_FLASHINFER_DIR="$build_dir/flashinfer" CARGO_TARGET_DIR="$build_dir/runtime/target" cargo build --release --locked --features recipe-prefill,flashinfer-prefill)
export DS4_TP2_IMAGE=ds4-flash-rs:peer-fence-local-build
docker build --label "org.opencontainers.image.revision=$runtime" -t "$DS4_TP2_IMAGE" "$build_dir/runtime"
```

Start the profile from this repository with the pinned alias or the local build override.

```sh
export LITELLM_MASTER_KEY='your-local-litellm-key'
export DS4_RUN_UID="$(id -u)" DS4_RUN_GID="$(id -g)"
install -d -m 700 "$HOME/.cache/ds4-flash-rs/prefix"
docker compose -f compose.yml -f deploy/profiles/tp2-prefill.yml up --no-build -d --wait
curl -fsS http://127.0.0.1:8001/health
```

The root Compose file enables the recommended measured TP2 coding defaults: the 8k prefill chunk, LFU expert eviction, peer-index split, batch-aware speculative confidence, batched top-k, output consensus, repeated-output lookup, and text caching. It serves six resident sessions with a 512k context and RAM/disk KV rotation. The `tp2-prefill.yml` overlay selects the pinned benchmark image. For this workstation’s existing `model-cli` setup, select the configured image with `model-cli switch dsv41-flash-rust`; the vLLM profile remains available as `dsv41-flash-exl3`.

## Project guide

| Topic | Documentation |
|---|---|
| API clients, context limits, KV offload | [Serving guide](docs/serving.md) |
| Reproduce benchmarks | [Benchmark index](benchmarks/) |
| Architecture and tuning options | [Engine guide](docs/engine.md) |
| Build and test | [Testing guide](docs/testing.md) |
| Historical experiments and profiles | [Experiment ledger](benchmarks/experiment-ledger.md) · [Development history](docs/development-history.md) · [Compose profiles](deploy/profiles/) |

## Benchmark workstation

| Component | Configuration |
|---|---|
| CPU | AMD Ryzen Threadripper PRO 9965WX, 24 cores / 48 threads |
| Memory | 256 GB DDR5-5600 |
| Inference GPUs | 2 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 96 GB each |
| Desktop GPU | NVIDIA GeForce RTX 5080, excluded from benchmarks |
| Storage | Samsung 9100 PRO NVMe drives |

The current comparison ([BENCHMARKS.md](BENCHMARKS.md)) ran at the 600 W default with no clock lock; some older results in [docs/benchmark-history.md](docs/benchmark-history.md) used 375 W per inference GPU. Detailed CPU/GPU settings and their benchmark dates are in [workstation measurements](benchmarks/results/workstation/).

## Acknowledgements

White Whale builds on work by others:
[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) for the DeepSeek V4.1 Flash model, its prompt format and the DSpark drafter, [FlashMLA](https://github.com/deepseek-ai/FlashMLA) and [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) (the index scorer ports DeepGEMM's SM120 MQA scheduling);
[Diffbot](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000) for the calibrated EXL3 pack, the code-tuned drafter and the recipe kernels and CPU expert runtime;
turboderp's [ExLlamaV3](https://github.com/turboderp-org/exllamav3) for the EXL3 format and kernels;
[FlashInfer](https://github.com/flashinfer-ai/flashinfer) for the SM120 sparse-MLA prefill kernel;
[vLLM](https://github.com/vllm-project/vllm), the reference implementation the engine is measured against, and [LMCache](https://github.com/LMCache/LMCache), its prefix-cache tiers;
Hugging Face [tokenizers](https://github.com/huggingface/tokenizers) for tokenization;
and NVIDIA's [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit), [CUB](https://github.com/NVIDIA/cccl), cuBLAS and cuBLASLt.
Licenses and the required notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

The engine, tools, and documentation are licensed under MIT. Model weights, CUDA libraries, and third-party dependencies retain their respective licenses. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
