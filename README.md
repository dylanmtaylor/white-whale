# White Whale

> **Thelio Mira AI fork** · [Start here for the experimental 192 GiB host profile](deploy/thelio-192.md).
> The upstream benchmarks refer to the original Threadripper workstation. The Thelio configuration awaits hardware testing.

![white-whale top: the live dashboard overview, generation and prompt-processing rates, active requests, efficiency gauges and both GPUs](docs/images/dashboard-overview.png)

White Whale is a ground-up Rust and CUDA inference engine for [DeepSeek V4.1 Flash 1214, Diffbot EXL3 3bpw](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000), tuned for two NVIDIA RTX PRO 6000 Blackwell GPUs.

- **Faster decode than vLLM:** on the same two GPUs and the same checkpoint, White Whale generates 25–118 % more tokens per
  second than a tuned vLLM stack at every tested concurrency (1–6 sessions) and context (4k–400k tokens): 419–602 tok/s
  for one session, 682–896 tok/s aggregate for six ([decode table](#headline-benchmarks)). Cached prompts also return
  2–4x sooner; vLLM still leads cold prefill and planning text ([where vLLM leads](BENCHMARKS.md#where-vllm-still-wins)).
- **APIs:** it serves the Anthropic Messages, OpenAI Chat Completions and OpenAI Responses APIs plus DeepSeek-compatible paths directly to harnesses ([API.md](API.md)).
- **Features:** long contexts, concurrent sessions, prefix caching, and RAM/disk KV offload.
- **Where the numbers come from:** it was built and tuned on one system, the [benchmark workstation](#benchmark-workstation), and every published number comes from it. Other systems that meet the [requirements](#requirements) can run it but may not reach the same performance.
- **Names:** the crate, binary and image are `white-whale` ([names](docs/names.md)).

## Contents

- [Headline benchmarks](#headline-benchmarks)
- [Requirements](#requirements)
- [Run](#run)
  - [Run without cloning](#run-without-cloning)
  - [Run from a clone](#run-from-a-clone)
  - [Live dashboard](#live-dashboard)
  - [Next steps](#next-steps)
- [Operate](#operate)
- [Project guide](#project-guide)
- [Benchmark workstation](#benchmark-workstation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Headline benchmarks

Two tables compare White Whale with production's settings with vLLM as served by the author's own stack for the same
checkpoint, [deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000) at
commit [`03ce658b`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/03ce658b2ff77575f25a36c8bc518739d034141c)
(its 1214 state), both on the 1214 pack. That stack is Diffbot's vLLM recipe plus its own tuning (Engram tables read
from NVMe, LMCache RAM and disk tiers, CPU host experts for decode), not stock vLLM.

- The first table is decode throughput by concurrency and context (session decode-matrix, 2026-12-16,
  `white-whale:413f851`); the second covers prefill, first tokens, the other decode fixtures, planning and quality
  (session cmp-1214, 2026-12-15, `white-whale:6e82f9a` = `v1.0.0`). Per-run values, the method and the caveats are in
  [BENCHMARKS.md](BENCHMARKS.md).
- Both engines ran on the same two GPUs with the same scripts and prompts, a fresh boot per run, at a 225 W CPU socket
  cap.
- Each engine ran **two runs**; values are the mean of the two runs.
- Terms such as TTFT, C1 / C6 and prime are defined in the [glossary](docs/glossary.md).

**Decode tok/s by concurrency and context, White Whale against vLLM** (aggregate over all clients;
[per run and per client](BENCHMARKS.md#decode-by-concurrency-and-context)):

| Context (prompt tokens per client) | | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---:|---:|---:|---:|---:|---:|
| ~4k (4,095) | White Whale | 419 | 596 | 722 | 786 | 847 | 896 |
| | vLLM | 278 | 419 | 531 | 606 | 426‡ | 702 |
| | Δ | **+51 %** | **+42 %** | **+36 %** | **+30 %** | **+99 %** | **+28 %** |
| ~25k (25,629) | White Whale | 450 | 618 | 729 | 815 | 874 | 863 |
| | vLLM | 276 | 422 | 506 | 578 | 405‡ | 642 |
| | Δ | **+63 %** | **+47 %** | **+44 %** | **+41 %** | **+116 %** | **+35 %** |
| ~32k (32,807) | White Whale | 602 | 634 | 682 | 752 | 806 | 811 |
| | vLLM | 276 | 412 | 478 | 557 | 392‡ | 648 |
| | Δ | **+118 %** | **+54 %** | **+43 %** | **+35 %** | **+106 %** | **+25 %** |
| ~128k (131,129) | White Whale | 457 | 524 | 633 | 706 | 761 | 730 |
| | vLLM | 261 | 380 | 466 | 519 | 371‡ | 572 |
| | Δ | **+75 %** | **+38 %** | **+36 %** | **+36 %** | **+105 %** | **+28 %** |
| ~400k (399,929) | White Whale | 424 | 496 | 594 | 663 | 689 | 682 |
| | vLLM | 265 | 341 | 437 | 460 | 331‡ | 507 |
| | Δ | **+60 %** | **+45 %** | **+36 %** | **+44 %** | **+108 %** | **+34 %** |

Fixture: the 25.6k code-edit task scaled to each context, every client its own prompt (no shared prefix), greedy,
default thinking, 1,500 output tokens; prompts prefilled first, timing from the first token. Host: CPU socket cap
225 W, both GPUs at stock clocks (no offset, 600 W limit). Two fresh-boot runs per engine, mean; White Whale is
25–118 % faster in every cell.

- **Content, not context, moves the single-client cells:** each cell times two edit tasks, and the edited function differs per
  context; White Whale's two 25k tasks ran at 534 and 366 tok/s. The 32k C1 cell's two tasks happen to suit its drafters.
- **vLLM's Engram tables were 6–39 % in the page cache during its runs** (White Whale's 87–100 %): its decode reads the rows
  it misses from NVMe every step. How much a warm cache would add was not measured
  ([page cache](BENCHMARKS.md#vllm-prefill-and-the-page-cache)).

‡ vLLM is slower at C5 than at C4 in every context, most likely because five sequences miss its captured CUDA graph
sizes (untested; [details](BENCHMARKS.md#vllm-at-c5)).

**Prefill, first tokens and the other fixtures** (session cmp-1214; the CPU cap was user-reported then):

| Measure | White Whale | vLLM | Δ |
|---|---:|---:|---:|
| Cold single-prompt prefill rate, 60k / 196k / 505k tokens\* | 13.1k / 13.3k / 12.8k tok/s | 15.5k / 15.2k / 14.0k tok/s | −15 / −12 / −9 % |
| Six-client 404k cold prime, aggregate prefill rate | 13.5k tok/s | 13.0k tok/s | +3 % |
| Cold single-prompt TTFT, 60k / 196k / 505k tokens\* | 4.57 / 14.71 / 39.59 s | 3.88 / 12.89 / 36.06 s | +18 / +14 / +10 % |
| Cold six-client 404k prime, to the last first token† | 180.2 s | 186.3 s | −3 % |
| Cold six-client 404k prime, first client's first token† | 180.0 s | 37.7 s | +378 % |
| Warm exact-repeat TTFT, 60k / 196k / 505k | 0.082 / 0.084 / 0.110 s | 0.163 / 0.247 / 0.412 s | −50 / −66 / −73 % |
| Six cached ~401k contexts restored (essays, second pass) | 0.82 s | 1.42 s | −42 % |
| 400k essays, six clients, second pass | 339 tok/s | 218 tok/s | +55 % |
| Planning C1, T = 0 / T = 1 (seed bases 1000, 20261210) | 198 / 188 / 183 tok/s | 207 / 191 / 204 tok/s | −4.6 / −1.5 / −10.3 % |
| Planning C3, T = 1, aggregate | 255 tok/s | 319 tok/s | −20 % |
| Agent turns, median TTFT: tool / user | 0.191 / 0.224 s | 0.174 / 0.236 s | +10 / −5 % |
| GSM8K-200 / HumanEval-164 (greedy, thinking off) | 99.0 / 98.2 % | 98.5 / 97.6 % | |

\* vLLM's cold prefill is 2.2–2.6x faster than in the 1017-pack comparison of 2026-12-14 (session V, 180 W CPU cap).
Its Engram tables were 64–75 % in the page cache here, White Whale's ~100 %
([BENCHMARKS.md](BENCHMARKS.md#vllm-prefill-and-the-page-cache)).

- † **Six-client prime: a scheduling choice, not prefill speed.** White Whale advances all six prompts together, so all
  first tokens arrive at ~180 s; vLLM serves them roughly one at a time (38 / 112 / 186 s first / mean / last). Total
  work and finish time are about equal; White Whale's arrival order (not the default) gave the first client 31 s
  ([details](BENCHMARKS.md#six-client-prime-first-client-against-last-first-token)).

Notes on the comparison:

- Both engines decode with their speculative [drafters](docs/glossary.md#drafter) on, as served:
  - White Whale with its production settings: the pack's DSpark drafter (released head, solo width 6), confidence
    gate, lookup drafting;
  - vLLM with the recipe's DSpark k=5.
- Tokens per step, and so tok/s, depend on what the model writes ([throughput by content class](BENCHMARKS.md#throughput-by-content-class)). No row here is a drafter-off number.
- Both engines retrieved 5/5 needles at ~401k tokens in every run.
- White Whale's outputs were identical across runs and to the frozen references.

Where vLLM leads ([details](BENCHMARKS.md#where-vllm-still-wins)):

| Case | White Whale | vLLM | Note |
|---|---:|---:|---|
| Cold single-prompt prefill | Cold-TTFT row above | | New on 1214 at 225 W; White Whale still reaches the last first token of a six-client prime first |
| Planning decode at ~40–55k context | Planning rows above | | |
| Tool-turn TTFT | Agent-turn row above | | |
| First client of a six-prompt burst | 180.0 s | 37.7 s | Prompt order, not prefill speed (†); White Whale's last first token comes 6 s sooner |

Earlier benchmark tables and reports are collected in [docs/notes/benchmark-history.md](docs/notes/benchmark-history.md).

## Requirements

| What | Needed |
|---|---|
| GPUs | **2 × NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120)**, enforced at startup; other GPUs on the host are fine (`WW_GPUS` picks the two) |
| Driver / CUDA | Driver 615.71.09 tested (reports CUDA 13.4; the CUDA 13.5 runtime runs on it) |
| Docker + NVIDIA toolkit | Docker 29.10.1 + Compose v5.8.0, NVIDIA Container Toolkit 1.20.2 with the `nvidia` runtime registered (tested) |
| Host RAM | 256 GB tested; less was not tested |
| Storage | NVMe: ~328 GiB model pack + ~192 GiB prefix and live-swap tiers |
| Model | [`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000), revision `aae4c056` (the 1214 pack only; 1017: [requirements](docs/requirements.md#model-pack)) |

CPU, build toolchain, fixed sizing, the memory budget and platform caveats (PCIe lanes, x8 + x8 boards): [docs/requirements.md](docs/requirements.md).

## Run

Most installations run the published image `ghcr.io/theogravity/white-whale:<version>`. It is self-contained: the CUDA runtime is bundled, and only the NVIDIA driver comes from the host. Full walk-through, logs, upgrade and rollback: [Setup, Run the published image](docs/setup.md#run-the-published-image).

### Run without cloning

Requirements: the [table above](#requirements). The compose file below (like every compose file on `main`) needs image `1.0.0` or later; the 1017 pack runs on image `1017` with the `1017-pack` tag's compose file ([Setup, The 1017 pack](docs/setup.md#the-1017-pack)). Download the model pack (~328 GiB) at the pinned revision:

```sh
hf download diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000 \
  --revision aae4c05689a832b9e9c2ab682c4674a1537bd6a2 --local-dir /mnt/models/dsv41-flash-1214-exl3
```

In an empty directory, write `.env` (Compose reads the `.env` beside `compose.yml`):

```sh
cat > .env <<EOF
# Bearer token clients send; empty = open server on 0.0.0.0
WW_API_KEY=$(openssl rand -hex 32)
# The two RTX PRO 6000 Blackwell cards: host indices or UUIDs (nvidia-smi -L)
WW_GPUS=1,2
# The model pack directory
WW_MODEL_DIR=/mnt/models/dsv41-flash-1214-exl3
# Prefix tier and live KV swap (~192 GiB, NVMe)
WW_HOST_PREFIX_DIR=$HOME/.cache/white-whale/prefix
# Optional: pin a release (default latest), e.g. WW_VERSION=1.0.0 (1.0.0 or later); versions: CHANGELOG.md
# Optional: another bundled plan, e.g. WW_COLD_PLAN=/plans/cold-agent30.json (list: docs/setup.md)
EOF
chmod 600 .env
```

Create the prefix tier directory. The container runs as `1000:1000`; if `id -u` / `id -g` differ, add `WW_RUN_UID` / `WW_RUN_GID` to `.env`:

```sh
. ./.env
mkdir -p "$WW_HOST_PREFIX_DIR" && chmod 700 "$WW_HOST_PREFIX_DIR"
```

The image bundles the expert placement plans the engine loads at boot (`/plans`), so there is nothing to download.

Save this as `compose.yml`. It sets only the production settings that differ from the engine defaults; `tests/test_readme_compose.py` checks that it runs the same engine settings as `deploy/compose.published.yml`.

<details>
<summary><code>compose.yml</code> (click to expand)</summary>

```yaml
# White Whale from the published image: only the settings that differ from the engine defaults
# (tests/test_readme_compose.py checks it against deploy/compose.published.yml). Every variable: CONFIGURATION.md.
name: models
services:
  white-whale:
    image: ghcr.io/theogravity/white-whale:${WW_VERSION:-latest}
    container_name: white-whale
    init: true
    restart: always
    # In-flight requests get up to 4 min on a stop (WW_SHUTDOWN_DRAIN_S drains them first).
    stop_grace_period: 4m
    # Must be able to write WW_HOST_PREFIX_DIR (id -u / id -g).
    user: "${WW_RUN_UID:-1000}:${WW_RUN_GID:-1000}"
    runtime: nvidia
    # Serves on the host's port WW_PORT (default 8001) on every interface.
    network_mode: host
    command: ["serve", "--model-dir", "/mnt/models/dsv41-flash-1214-exl3", "--host", "0.0.0.0", "--port", "${WW_PORT:-8001}", "--max-model-len", "524288", "--chunk-size", "${WW_PREFILL_CHUNK:-12288}"]
    healthcheck:
      test: ["CMD", "bash", "-ec", "exec 3<>/dev/tcp/127.0.0.1/${WW_PORT:-8001}; echo -en 'GET /health HTTP/1.0\r\n\r\n' >&3; read -r line <&3; [[ $$line == *' 200 '* ]]"]
      interval: 15s
      timeout: 5s
      # /health answers 503 `starting` while the engine boots.
      start_period: 600s
      retries: 3
    volumes:
      # Prefix tier + live KV swap (~192 GiB, NVMe): must exist, mode 700, owned by WW_RUN_UID:WW_RUN_GID.
      - type: bind
        source: ${WW_HOST_PREFIX_DIR:-${HOME}/.cache/white-whale/prefix}
        target: /prefix
        bind:
          create_host_path: false
      # The model pack, at the fixed container path.
      - ${WW_MODEL_DIR:-/mnt/models/dsv41-flash-1214-exl3}:/mnt/models/dsv41-flash-1214-exl3:ro
    environment:
      # ==== 1. Your settings, from .env: WW_API_KEY and WW_GPUS are required; the rest are optional overrides ====
      # Bearer token from WW_API_KEY in .env (empty = OPEN SERVER on 0.0.0.0); the engine reads it under this name.
      LITELLM_MASTER_KEY: ${WW_API_KEY:-}
      WW_MODEL_ID: ${WW_MODEL_ID:-DeepSeek V4.1 Flash}  # served model id (API.md, Overview)
      RAYON_NUM_THREADS: "${RAYON_NUM_THREADS:-24}"  # host CPU threads: set to the physical core count
      CUDA_DEVICE_ORDER: PCI_BUS_ID
      NVIDIA_VISIBLE_DEVICES: ${WW_GPUS:-1,2}  # WW_GPUS: the two inference cards (host indices or UUIDs)
      CUDA_VISIBLE_DEVICES: "0,1"  # inside the container they are always devices 0 and 1
      # ==== 2. Production settings: leave them as they are (every value differs from the engine default; CONFIGURATION.md) ====
      WW_SWAP_DIR: /prefix/live
      WW_PREFIX_RAM_MIB: ${WW_PREFIX_RAM_MIB:-6144}  # prefix tier, RAM (6 GiB)
      WW_PREFIX_DIR: /prefix
      WW_MOE_CACHE_GIB: "${WW_MOE_CACHE_GIB:-80}"  # expert slot cache budget per GPU (GiB)
      WW_MOE_HEADROOM_MIB: "${WW_MOE_HEADROOM_MIB:-1536}"  # free VRAM the expert cache leaves untouched
      WW_PREFILL_SHARD_SHARE: "${WW_PREFILL_SHARD_SHARE:-0.7}"  # cache share prompt shards may take while nothing decodes
      WW_PREFILL_GPU_POOL_PAIRS: "${WW_PREFILL_GPU_POOL_PAIRS:-1}"  # pool compressor KV pairs on the GPU during prompts
      WW_DECODE_DEVICE_PAIRS: "${WW_DECODE_DEVICE_PAIRS:-1}"  # keep the unpaired decode compressor row on the GPU
      WW_SCRATCH_PREFLIGHT: "${WW_SCRATCH_PREFLIGHT:-1}"  # evict expert slots before a large new scratch buffer
      WW_SCRATCH_RECOVERY_MARGIN_MIB: "${WW_SCRATCH_RECOVERY_MARGIN_MIB:-512}"  # extra MiB scratch OOM recovery tries to free
      WW_RESERVE_ON_FAIL: "${WW_RESERVE_ON_FAIL:-1}"  # scratch tries the allocation first, evicts only on failure
      WW_FAST_BUILD: "${WW_FAST_BUILD:-1}"  # fast decode descriptor builder kernel
      WW_TP_DENSE: "1"  # dense projections split across both GPUs
      WW_TP2_PREFILL: "1"  # prompt MoE layers as TP2 rank shards
      WW_PREFILL_LT: "1"  # wide prompt projections through cuBLASLt MXFP8
      WW_PREFILL_BOUNDED_REPLAY: "1"  # prompt chunks replay only a bounded decoder tail
      WW_PREFILL_INDEX_MMA: "1"  # prompt indexer on the BF16 tensor-core scorer
      WW_TP2_PACKED_INPUT: "1"  # TP2 prompt broadcast sent as FP16
      WW_TP2_PEER_BOUNDARY: "${WW_TP2_PEER_BOUNDARY:-1}"  # direct peer copy at prompt GPU boundaries
      WW_TP2_PEER_DMA: "${WW_TP2_PEER_DMA:-1}"  # direct peer DMA for the TP2 prompt broadcast/collect
      WW_TP2_STAGE_WEIGHTS: "${WW_TP2_STAGE_WEIGHTS:-1}"  # upload rank-shard weights through a staging slab
      WW_PREFILL_BLAS: "${WW_PREFILL_BLAS:-1}"  # wide packed prompt GEMMs through cuBLAS
      WW_TRANSIENT_POOL_MIB: "${WW_TRANSIENT_POOL_MIB:-12288}"  # per-GPU cap on idle pooled transient buffers
      WW_FLASHINFER_PREFILL: "${WW_FLASHINFER_PREFILL:-1}"  # prompt attention on the FlashInfer SM120 kernel
      WW_TP_DENSE_BF16_WIRE: "${WW_TP_DENSE_BF16_WIRE:-1}"  # tensor-parallel exchanges as packed BF16
      WW_PREFILL_INDEX_FP8: "${WW_PREFILL_INDEX_FP8:-1}"  # prompt indexer on the FP8 tensor-core scorer
      WW_PREFILL_DECODER_PRUNE: "${WW_PREFILL_DECODER_PRUNE:-1}"  # far prompt chunks skip decoder layers 21-39
      WW_EXPERT_EVICTION: "${WW_EXPERT_EVICTION:-lfu}"  # expert slot cache eviction policy
      WW_BATCH_TOPK: "${WW_BATCH_TOPK:-1}"  # tiled top-k for multi-row index selection
      WW_C1_OUTPUT_CONSENSUS: "${WW_C1_OUTPUT_CONSENSUS:-1}"  # single-client repeated-output drafts
      WW_EXTEND_REPETITION: "${WW_EXTEND_REPETITION:-1}"  # longer repeated-output proposals
      WW_HEAD_ROW_TILES: "${WW_HEAD_ROW_TILES:-1}"  # vocabulary head tiled by row count in verification
      WW_OUTPUT_LOOKUP: "${WW_OUTPUT_LOOKUP:-repeated}"  # drafts from the session's own recent output
      WW_AGENT_TEXT_CACHE: "${WW_AGENT_TEXT_CACHE:-1}"  # cache of tokenized chat text spans
      WW_IDLE_TOOL_PREFILL_MAX_TOKENS: "${WW_IDLE_TOOL_PREFILL_MAX_TOKENS:-32768}"  # longest session prefilled on idle GPUs during a tool call
      WW_TP2_INDEX: "${WW_TP2_INDEX:-1}"  # prompt indexer scoring split with the peer GPU
      WW_PREFILL_SAMPLED_TOPK: "${WW_PREFILL_SAMPLED_TOPK:-1}"  # exact sampled top-512 prompt selection
      WW_EXPERT_PREAD: "${WW_EXPERT_PREAD:-1}"  # parallel pread of cold prompt experts
      WW_TP2_SHARD_FROM_FULL: "${WW_TP2_SHARD_FROM_FULL:-1}"  # cut prompt rank shards from resident full slots
      WW_HOST_PAGE_POLICY: "${WW_HOST_PAGE_POLICY:-cold}"  # host pages of GPU-resident experts marked cold
      WW_GPU_SLOT_TABLE: "${WW_GPU_SLOT_TABLE:-1}"  # device mirror of the expert slot pointers
      WW_GPU_DISPATCH: "${WW_GPU_DISPATCH:-1}"  # decode routing and descriptors built on the GPU
      WW_GPU_ROUTER: "${WW_GPU_ROUTER:-1}"  # GPU router for prompt chunks
      WW_RECIPE_PREFILL: "${WW_RECIPE_PREFILL:-1}"  # prompt experts on the Diffbot recipe kernels
      WW_GPU_ROUTER_FULL: "${WW_GPU_ROUTER_FULL:-1}"  # GPU router also on the full-slot prompt path
      WW_HALF_STAGE: "${WW_HALF_STAGE:-1}"  # prompt activations staged to the peer in half precision
      WW_PROMPT_GROUPS: "${WW_PROMPT_GROUPS:-4}"  # prompt expert slices per GPU per layer
      WW_OVERLAP_PREFILL_ENGRAM: "${WW_OVERLAP_PREFILL_ENGRAM:-1}"  # Engram gather overlapped with prompt layers
      WW_GPU_EMBED: "${WW_GPU_EMBED:-1}"  # token embeddings gathered on the GPU
      WW_FUSE_RESIDUAL: "${WW_FUSE_RESIDUAL:-1}"  # fused residual expand and next-branch prepare
      WW_GROUP_ATTN: "${WW_GROUP_ATTN:-1}"  # one decode attention launch for all sessions
      WW_GROUP_ROT: "${WW_GROUP_ROT:-1}"  # grouped decode rotations and window packing
      WW_GROUP_WIN: "${WW_GROUP_WIN:-1}"  # grouped decode window-ring writes
      WW_POOL_CLASSES: "${WW_POOL_CLASSES:-0}"  # size-class transient buffers: off
      WW_LAZY_CAPACITY: "${WW_LAZY_CAPACITY:-1}"  # fully resident decode layers skip the capacity query
      WW_HALVES_CONCURRENT: "${WW_HALVES_CONCURRENT:-1}"  # parallel-dense input halves cross the link together
      WW_FUSED_FINISH: "${WW_FUSED_FINISH:-1}"  # peer expert sums added inside finish
      WW_HALF_COLLECT: "${WW_HALF_COLLECT:-1}"  # peer expert sums sent as FP16
      WW_EARLY_STAGE: "${WW_EARLY_STAGE:-1}"  # MoE activation sent to the peer before the router
      WW_MOVE_BF16: "${WW_MOVE_BF16:-1}"  # BF16 residual hand-off at layer 20
      WW_FLASH_ROT: "${WW_FLASH_ROT:-1}"  # prompt attention rotations fused into the flash path
      WW_H_BF16: "${WW_H_BF16:-1}"  # BF16 residual streams on prompts
      WW_Q_BF16: "${WW_Q_BF16:-1}"  # BF16 query projection on head-parallel prompts
      WW_O_BF16: "${WW_O_BF16:-1}"  # BF16 attention output halves on head-parallel prompts
      WW_STAGE_STREAM: "${WW_STAGE_STREAM:-1}"  # early peer staging on its own stream
      WW_WARMUP: "${WW_WARMUP:-1}"  # warm-up prompt before serving
      WW_PEER_PAGES: "${WW_PEER_PAGES:-1}"  # peer flash pages kept across prompt chunks
      WW_COLLECT_SLICES: "${WW_COLLECT_SLICES:-4}"  # token slices of the peer FP16 collect
      WW_WOB_SLICES: "${WW_WOB_SLICES:-4}"  # token slices of the wo_b halves exchange
      WW_RANK_DROP: "${WW_RANK_DROP:-1}"  # free prompt rank shards when no prompt runs
      WW_REUSE_QUANT: "${WW_REUSE_QUANT:-1}"  # reuse quantized inputs across prompt projections
      WW_Y_BF16: "${WW_Y_BF16:-1}"  # BF16 MoE output for the fused residual
      WW_DECODE_INDEX_MMA: "${WW_DECODE_INDEX_MMA:-3}"  # decode indexer: tensor-core + multi-row scorer
      WW_FREE_ALL_DEVICES: "${WW_FREE_ALL_DEVICES:-1}"  # deferred frees fence both GPUs
      WW_FREE_BATCH: "${WW_FREE_BATCH:-1}"  # idle-pool reclaim behind one fence per batch
      WW_DECODE_ARENA: "${WW_DECODE_ARENA:-2}"  # per-step decode bump arena
      WW_DECODE_ARENA_MIB: "${WW_DECODE_ARENA_MIB:-128}"  # decode arena cap per GPU (MiB)
      WW_SPEC_K_SOLO: "${WW_SPEC_K_SOLO:-6}"  # drafter width with one verifying session
      WW_SPEC_SAMPLING: "${WW_SPEC_SAMPLING:-1}"  # speculative sampling for temperature > 0
      WW_SPEC_VERIFY_SPLIT: "${WW_SPEC_VERIFY_SPLIT:-64}"  # sampled verification spread over 64 GPU blocks
      WW_SPEC_VERIFY_PREFETCH: "${WW_SPEC_VERIFY_PREFETCH:-8}"  # split-verify normaliser prefetch
      WW_PREFIX_GRID: "${WW_PREFIX_GRID:-1}"  # prefix restores at chunk multiples
      WW_HEAD_PARALLEL_MIXED: "${WW_HEAD_PARALLEL_MIXED:-1}"  # head-parallel prompt attention beside decode
      WW_PREFIX_SHARE: "${WW_PREFIX_SHARE:-1}"  # shared-prefix dedup for concurrent prompts
      WW_PREFIX_SHARE_EXTENT: "${WW_PREFIX_SHARE_EXTENT:-step}"  # share up to a common cold step end
      WW_PREFIX_EVICT: "${WW_PREFIX_EVICT:-chain}"  # RAM prefix tier evicts superseded checkpoints first
      WW_PREFIX_RESTORE_ASYNC: "${WW_PREFIX_RESTORE_ASYNC:-1}"  # disk prefix restores read from queue time
      WW_TOKENIZER: "${WW_TOKENIZER:-fast}"  # exact fast tokenizer
      WW_PREFIX_QUEUE_PIN: "${WW_PREFIX_QUEUE_PIN:-1}"  # queue-time pins of RAM prefix restores
      WW_COLD_RESIDENT_FIRST: "${WW_COLD_RESIDENT_FIRST:-1}"  # cold experts run from VRAM when resident
      WW_PREFIX_TURN_STEPS: "${WW_PREFIX_TURN_STEPS:-1}"  # prompt steps end at turn boundaries
      WW_IDLE_OWN_OUTPUT: "${WW_IDLE_OWN_OUTPUT:-1}"  # idle re-prefill of the next agent turn
      WW_EARLY_STAGING: "${WW_EARLY_STAGING:-1}"  # decode MoE entry staged on the link stream
      WW_FETCH_SPLIT: "${WW_FETCH_SPLIT:-1}"  # resident experts run before fetched ones
      WW_HC_SIDE_STREAM: "${WW_HC_SIDE_STREAM:-1}"  # hyper-connection tail on a side stream
      WW_PROMPT_BUFFER_RELEASE: "${WW_PROMPT_BUFFER_RELEASE:-1}"  # release prompt-sized buffers after prompts
      WW_HOP_FUSION: "${WW_HOP_FUSION:-staging,tp,collect}"  # decode hops fused as P2P stores
      WW_HOP_FUSION_TP_RETURN: "${WW_HOP_FUSION_TP_RETURN:-direct}"  # fused TP return stored directly
      WW_MEMINFO_CACHE: "${WW_MEMINFO_CACHE:-2}"  # anchored free-VRAM estimate
      WW_RES_ACQUIRE_LITE: "${WW_RES_ACQUIRE_LITE:-1}"  # cheaper expert-slot bookkeeping
      WW_UPLOAD_STREAM: "${WW_UPLOAD_STREAM:-attn,route}"  # attention uploads and router read-back on a copy stream
      WW_EXPAND_PREPARE_V2: "${WW_EXPAND_PREPARE_V2:-1}"  # load-hoisted expand/prepare kernels
      WW_STABLE_DOT_WS: "${WW_STABLE_DOT_WS:-1}"  # weight-stationary stable_dot
      WW_ROUTE_TOPK_V2: "${WW_ROUTE_TOPK_V2:-1}"  # register-state router top-k
      WW_FAST_ATTN_V2: "${WW_FAST_ATTN_V2:-1}"  # decode attention core v2
      WW_INDEX_SELECT_BATCH: "${WW_INDEX_SELECT_BATCH:-1}"  # batched decode index selection
      WW_INDEX_SELECT_RADIX: "${WW_INDEX_SELECT_RADIX:-1}"  # radix-select index kernels
      WW_EXPERT_GRID_FIT: "${WW_EXPERT_GRID_FIT:-1}"  # expert launches sized to the exact job count
      WW_PDL: "${WW_PDL:-1}"  # programmatic dependent launch on decode
      WW_DECODE_FUSE: "${WW_DECODE_FUSE:-hop}"  # exact launch-fusion group hop
      WW_QKV_PREP_FUSE: "${WW_QKV_PREP_FUSE:-1}"  # fused window-key norm, rotation and packing
      WW_SPLIT_ARGMAX: "${WW_SPLIT_ARGMAX:-1}"  # target token from per-GPU vocabulary halves
      WW_VERIFY_MX_TILES_UPTO: "${WW_VERIFY_MX_TILES_UPTO:-48}"  # one token tile for small verifications
      WW_CONFIDENCE_POLICY: "${WW_CONFIDENCE_POLICY:-fixed:0.4+survival:0.2/fixed:0.5+survival:0.2}"  # drafter confidence gate (solo / multi)
      WW_CUBLAS_WORKSPACE_MIB: "${WW_CUBLAS_WORKSPACE_MIB:-32}"  # engine-owned cuBLAS workspace (MiB)
      WW_PROMPT_INDEX_V2: "${WW_PROMPT_INDEX_V2:-1}"  # prompt indexer v2 scorer
      WW_PROMPT_PEER_WORK: "${WW_PROMPT_PEER_WORK:-1}"  # prompt hyper-connection work on the owner
      WW_PREFIX_STORE_ASYNC: "${WW_PREFIX_STORE_ASYNC:-1}"  # prefix stores on a store stream
      WW_ENGRAM_RETURN_SLICED: "${WW_ENGRAM_RETURN_SLICED:-1}"  # sliced Engram tensor-parallel return
      WW_FAST_ATTN_V3: "${WW_FAST_ATTN_V3:-1}"  # decode attention core v3 (head-group sharing)
      WW_FAST_ATTN_V3_MIN_ROWS: "${WW_FAST_ATTN_V3_MIN_ROWS:-16}"  # v3 only for launches of 16+ rows
      WW_INDEX_SCORE_EPILOGUE: "${WW_INDEX_SCORE_EPILOGUE:-2}"  # index scorer epilogue mode
      WW_HEAD_TOKEN_TILES: "${WW_HEAD_TOKEN_TILES:-8}"  # token tiles per vocabulary-head CTA
      WW_STABLE_DOT_WS_R: "${WW_STABLE_DOT_WS_R:-8}"  # rows per stable_dot CTA
      WW_STABLE_DOT_WS_TB: "${WW_STABLE_DOT_WS_TB:-4}"  # tokens per stable_dot CTA
      WW_COLD_PLAN: "${WW_COLD_PLAN:-/plans/cold-planning-1214.json}"  # cold-expert plan, bundled at /plans (WW_HOT_PIN needs it)
      WW_COLD_PROMPT: "${WW_COLD_PROMPT:-1}"  # wide prompts run cold experts from host copies
      WW_HOT_PIN: "${WW_HOT_PIN:-1}"  # load and pin the hot set at startup
      WW_FULL_TAIL_ROWS: "${WW_FULL_TAIL_ROWS:-524288}"  # prompts below this run on full slots
      WW_DRAFTER: ${WW_DRAFTER:-released}
      WW_CONFIDENCE_THRESHOLD: ${WW_CONFIDENCE_THRESHOLD:-0.4}
      WW_PROMPT_LOOKUP: ${WW_PROMPT_LOOKUP:-1}
      WW_ADAPTIVE_LOOKUP: ${WW_ADAPTIVE_LOOKUP:-1}
      WW_LOOKUP_K: ${WW_LOOKUP_K:-128}
      WW_VERIFY_MX_TILES: ${WW_VERIFY_MX_TILES:-4}
      WW_PREFILL_MX_TILES: ${WW_PREFILL_MX_TILES:-4}
      WW_PARALLEL_PREFILL_ROUTER: ${WW_PARALLEL_PREFILL_ROUTER:-1}
      WW_PACKED_DENSE: ${WW_PACKED_DENSE:-1}
      WW_FAST_RMS: ${WW_FAST_RMS:-1}
      WW_FAST_ATTN: ${WW_FAST_ATTN:-1}
      WW_GPU_INDEX: ${WW_GPU_INDEX:-1}
      WW_GPU_COMPRESS: ${WW_GPU_COMPRESS:-1}
      WW_EXPERT_PARALLEL: ${WW_EXPERT_PARALLEL:-1}
      WW_MOE_PACKED_DECODE: ${WW_MOE_PACKED_DECODE:-1}
      WW_MOE_FUSED: ${WW_MOE_FUSED:-1}
      WW_SLOT_ASYNC_ALLOC: ${WW_SLOT_ASYNC_ALLOC:-1}
      WW_HEAD_PARALLEL_PREFILL: ${WW_HEAD_PARALLEL_PREFILL:-1}
      # ==== End of the production settings ====
      # ==== 3. Engine defaults, kept so prefix snapshots stay shared with deploy/compose.published.yml ====
      WW_PREFILL_ROUTER_BOUNDS: "${WW_PREFILL_ROUTER_BOUNDS:-0}"  # CPU prompt-router pruning: off
      WW_TP2_GROUP_ROWS: "${WW_TP2_GROUP_ROWS:-2048}"  # routed rows per TP2 prompt expert group
      WW_WIDE_STAGE: "${WW_WIDE_STAGE:-1}"  # wide backbone batches staged through the peer
      WW_COLD_CTAS: ${WW_COLD_CTAS:-0}
      WW_PEER_REDUCE: ${WW_PEER_REDUCE:-1}
      WW_PREFILL_BATCHED_MQA: ${WW_PREFILL_BATCHED_MQA:-0}
      WW_PACKED_INDEX: ${WW_PACKED_INDEX:-1}
      WW_EXPERT_STAGED: ${WW_EXPERT_STAGED:-1}
      # ==== End of settings ====
```

</details>

Start it, then check health (no key), the model list (bearer token) and open the live dashboard (the screenshot at the top; arrow keys switch pages, `?` help, `q` quits; [dashboard guide](docs/dashboard.md)):

```sh
docker compose up -d --wait
curl -s http://127.0.0.1:8001/health
AUTH=$(mktemp); printf 'Authorization: Bearer %s\n' "$WW_API_KEY" > "$AUTH"   # key off the command line
curl -fsS http://127.0.0.1:8001/v1/models -H @"$AUTH"
docker exec -it white-whale white-whale top
```

### Run from a clone

A clone runs `deploy/compose.published.yml`, which lists every production setting, also those at their engine defaults:

```sh
# 1. Requirements: two RTX PRO 6000 Blackwell cards, NVIDIA Container Toolkit, ~520 GiB NVMe (table above)
# 2. Model pack (~328 GiB) at the pinned revision, into the compose default directory
hf download diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000 \
  --revision aae4c05689a832b9e9c2ab682c4674a1537bd6a2 --local-dir /mnt/models/dsv41-flash-1214-exl3
# 3. The compose file: clone the repo (or fetch only the compose file, see Setup); the image bundles the plans
git clone https://github.com/theogravity/white-whale.git && cd white-whale
# 4. Three variables in deploy/.env, beside the compose file (an empty WW_API_KEY = open server on 0.0.0.0)
cat > deploy/.env <<EOF
WW_API_KEY=$(openssl rand -hex 32)
WW_GPUS=1,2
WW_MODEL_DIR=/mnt/models/dsv41-flash-1214-exl3
EOF
# 5. Prefix tier directory (~192 GiB on NVMe; the container runs as 1000:1000, see Setup), then start
mkdir -p ~/.cache/white-whale/prefix && chmod 700 ~/.cache/white-whale/prefix
docker compose -f deploy/compose.published.yml up -d
# 6. Check: health (no key), the model list (bearer token), the live dashboard
curl -s http://127.0.0.1:8001/health
set -a; . deploy/.env; set +a
AUTH=$(mktemp); printf 'Authorization: Bearer %s\n' "$WW_API_KEY" > "$AUTH"   # key off the command line
curl -fsS http://127.0.0.1:8001/v1/models -H @"$AUTH"
docker exec -it white-whale white-whale top
```

### Live dashboard

The engine ships a terminal dashboard, `white-whale top`: the screenshot at the top of this page. It shows generation and prompt speed, every active request, cache and drafter efficiency, and both GPUs, refreshed every second.

```sh
# Inside the running engine container (finds the API key itself)
docker exec -it white-whale white-whale top
# From another machine or terminal, with the published image (key from the environment)
docker run --rm -it --network host -e WW_API_KEY ghcr.io/theogravity/white-whale:latest top --base http://127.0.0.1:8001
```

- **Keys:** left / right arrows switch pages, `?` shows help, `q` quits.
- **Scripts:** `white-whale top --json` prints one snapshot; `--log FILE.csv` records a time series.
- Every page, field and option: [dashboard guide](docs/dashboard.md).

### Next steps

Point a client at it: send `"model": "DeepSeek V4.1 Flash"` with `Authorization: Bearer $WW_API_KEY` to the Anthropic, OpenAI or DeepSeek routes ([API.md](API.md), [serving guide](docs/serving.md)).

**Build it yourself:** the image builds from this checkout, and `tools/ww` (Python 3, standard library only) is the development path: start and stop, image pins, rollback, client launch lines such as `eval "$(tools/ww client claude)"`. Steps: [Setup on another machine](docs/setup.md#setup-on-another-machine); every `ww` command: [Operate](docs/operate.md#commands).

## Operate

`C` stands for `docker compose -f deploy/compose.published.yml` in a clone, or `docker compose` beside the [no-clone `compose.yml`](#run-without-cloning). The `tools/ww` column is the development path from a checkout.

| Task | Published image | `tools/ww` |
|---|---|---|
| Start / stop | `C up -d`, `C down` (graceful; up to 4 min for in-flight requests) | `tools/ww up`, `tools/ww down` |
| State, logs | `C ps`, `GET /health`, `docker logs -f white-whale` | `tools/ww status`, `tools/ww logs -f`, `tools/ww env` |
| Metrics / dashboard | `GET /metrics` (bearer token), `docker exec -it white-whale white-whale top` ([dashboard](docs/dashboard.md)) | The same, or `tools/ww top` |
| Upgrade | `C pull && C up -d` (the default tag is `latest`), or set `WW_VERSION=<version>` in `deploy/.env` and `C up -d` | `tools/ww switch-image TAG`, then `tools/ww down` + `tools/ww up` |
| Rollback | Set `WW_VERSION=<older version>` (versions: [CHANGELOG.md](CHANGELOG.md)); then `C up -d` | `tools/ww rollback`, then `tools/ww down` + `tools/ww up` |

Health, runtime flags, reasoning style, upgrade, rollback and the prefix-tier wipe rule: [docs/operate.md](docs/operate.md).

## Project guide

| Topic | Documentation |
|---|---|
| Hardware, sizing, memory budget, platform | [Requirements](docs/requirements.md) |
| Run the published image, or build it yourself | [Setup](docs/setup.md) |
| Stop, logs, metrics, flags, upgrade, rollback, prefix tier | [Operate](docs/operate.md) |
| Move the engine to a new model pack | [Pack migration](docs/pack-migration.md) |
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

- [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) for the DeepSeek V4.1 Flash model, its prompt format and the DSpark drafter, [FlashMLA](https://github.com/deepseek-ai/FlashMLA) and [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) (the index scorer ports DeepGEMM's SM120 MQA scheduling).
- [Diffbot](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000) for the calibrated EXL3 packs (1214, and 1017 with its code-tuned drafter) and the recipe kernels and CPU expert runtime.
- turboderp's [ExLlamaV3](https://github.com/turboderp-org/exllamav3) for the EXL3 format and kernels, and the [QTIP](https://github.com/Cornell-RelaxML/qtip) research (Tseng et al., Cornell RelaxML) on trellis-coded quantization that EXL3 builds on.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) for the SM120 sparse-MLA prefill kernel.
- [vLLM](https://github.com/vllm-project/vllm), the reference implementation the engine is measured against, and [LMCache](https://github.com/LMCache/LMCache), its prefix-cache tiers.
- Hugging Face [tokenizers](https://github.com/huggingface/tokenizers) for tokenization.
- [Tokio](https://github.com/tokio-rs/tokio), [hyper](https://github.com/hyperium/hyper) and [axum](https://github.com/tokio-rs/axum) for the HTTP server behind every API, and [ratatui](https://github.com/ratatui/ratatui) with [crossterm](https://github.com/crossterm-rs/crossterm) for the `white-whale top` dashboard.
- [xxHash](https://github.com/Cyan4973/xxHash) (Yann Collet) and [BLAKE3](https://github.com/BLAKE3-team/BLAKE3) for the prefix-snapshot checksums.
- [LiteLLM](https://github.com/BerriAI/litellm), the proxy in front of the engine on the benchmark workstation and the optional context-errors integration.
- NVIDIA's [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit), [CUB](https://github.com/NVIDIA/cccl), cuBLAS and cuBLASLt.

Companion project: [deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000), the author's vLLM serving stack for the same checkpoint and the reference every comparison here runs against.

Licenses and the required notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

The engine, tools, and documentation are licensed under MIT. Model weights, CUDA libraries, and third-party dependencies retain their respective licenses. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
