# Requirements

What a host needs to run White Whale, for anyone choosing or checking hardware before setup: hardware, software, sizing, memory and storage budget, and platform caveats. Summary: [README, Requirements](../README.md#requirements).

## Requirements table

| What | Needed | Notes |
|---|---|---|
| GPUs | **2 × NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120)** | Enforced at startup and assumed by the sizing ([below](#gpu-check-and-fixed-sizing)). Other GPUs on the host are fine; `WW_GPUS` picks the two |
| NVIDIA driver | 615.71.09 tested | It reports CUDA 13.4; the CUDA 13.5 runtime runs on it through minor-version compatibility |
| Docker / Compose | Docker 29.10.1 with Compose v5.8.0 tested | No lower bound is claimed; Compose must support nested `${A:-${B:?}}` defaults and `runtime:` |
| NVIDIA Container Toolkit | The `nvidia` runtime registered (`sudo nvidia-ctk runtime configure --runtime=docker`; tested 1.20.2) | Compose selects the GPUs through `runtime: nvidia` + `NVIDIA_VISIBLE_DEVICES` |
| Host RAM | 256 GB tested; less was not tested | Budget [below](#memory-and-storage-budget) |
| Storage | NVMe: ~328 GiB model pack + ~192 GiB for the prefix (64 GiB) and live-swap (128 GiB) tiers | The Engram tables are read randomly from the pack |
| CPU | x86-64; tested on a 24-core Threadripper PRO 9965WX | Set `RAYON_NUM_THREADS` to the physical core count (default 24, this host's; not derived) |
| Model | [`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000), revision `aae4c05689a832b9e9c2ab682c4674a1537bd6a2` | The 1214 pack only: the engine refuses any other checkpoint at boot ([below](#model-pack)) |
| Container paths | `/mnt/models/dsv41-flash-1214-exl3`, `/prefix`, `/plans` | Container paths are fixed; only the host side is configurable |
| Build | Docker BuildKit only (`deploy/build-image.sh source`), or on the host: CUDA 13.5 toolkit, Rust 1.100, FlashInfer `946200de` (`deploy/build-image.sh host`) | [Build the image](setup.md#build-the-image) |

## Model pack

| Pack | Repository and revision | Served by |
|---|---|---|
| 1214 (recommended, the only one this version serves) | [`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000) at `aae4c05689a832b9e9c2ab682c4674a1537bd6a2`; default directory `/mnt/models/dsv41-flash-1214-exl3` | This version (`src/pack.rs` checks `config.json` at boot) |
| 1017 | [`diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000) at `6110453b901e4b51da66f539f3802b5c7f18e8e8` (the workstation's weights carry `451f7dcb`, byte-identical weight and JSON files) | The `1017-pack` tag, image `ghcr.io/theogravity/white-whale:1017` (same digest as `0.1.1`) |

- Both revisions were read from each download's `.cache/huggingface` metadata. Later revisions of either repository are untested.
- What differs between the packs and what the engine does about it: [1214 pack note](notes/pack-1214-2026-12-14.md).
- The build reads the pack's `recipe/kernels/` (`WW_RECIPE_DIR`); those files are byte-identical in both packs.

## GPU check and fixed sizing

- The engine refuses to start unless exactly two CUDA devices are visible and both report a name containing "RTX PRO 6000" and compute capability 12.0 (memory size is not checked).
- Kernels are built for sm_120 only (`WW_CUDA_ARCH` sm_120 / sm_120f / sm_120a).
- `plans/cold-local.json` depends on the model and the 2 × 96 GB split, not on the host.

The sizing is fixed, not re-derived per host, and assumes these cards:

| Setting | TP2 profile | Base `compose.yml` alone |
|---|---:|---:|
| Expert cache per GPU | 80 GiB | 88 GiB |
| MoE headroom | 1 GiB | 4 GiB |
| Transient pool | 12 GiB | 4 GiB |

It also assumes a 524,288-token context, six resident sessions and the KV tiers [below](#memory-and-storage-budget).

## Memory and storage budget

| Use | Size |
|---|---|
| Pinned cold experts (host RAM) | ~70 GB |
| Page cache for the Engram tables (host RAM) | ~100 GB |
| Engine process (host RAM) | ~12 GB |
| Live-KV RAM tier + prefix RAM tier (host RAM) | 48 GiB + 6 GiB = 54 GiB |
| Model pack (NVMe) | ~328 GiB |
| Prefix tier + live swap (NVMe) | 64 GiB + 128 GiB = ~192 GiB |

## Platform

- White Whale was built and tuned on the [benchmark workstation](../README.md#benchmark-workstation), and every published number comes from it.
- Other systems that meet the hard requirements (two RTX PRO 6000 cards, ≥ 256 GB RAM) can run it but may not reach the same performance. Other platforms are untested.
- The CPU model is not the constraint: decode is GPU-paced. At six sessions the host spends 33.4 ms of each step waiting in the route read-back ([kernel roofline](notes/kernel-roofline-r73-2026-12-07.md)).
- Other x86-64 CPUs are untested; set `RAYON_NUM_THREADS` to their physical core count.
- The GPUs need two CPU-attached PCIe slots, for two kinds of traffic:
  - cold experts are copied from pinned host RAM over PCIe ([static expert placement](notes/static-expert-placement.md));
  - the two cards exchange activations peer-to-peer in every layer ([hop fusion](notes/r4-9-hop-fusion-2026-12-06.md)).
- The link generation and width of the tested Threadripper PRO slots were not recorded.
- **Untested:** a platform that splits the lanes x8 + x8 (as AM5 boards do) halves each card's link bandwidth for expert fetches and peer-to-peer copies; expect lower throughput at high concurrency.
- Host RAM: 256 GB is the tested configuration. The budget above sums to ~236 GB with both RAM tiers full, so 192 GB would not hold it.
- The model pack needs an NVMe drive, because the Engram tables are read randomly from it (the tested pack drive sits on a PCIe Gen5 x4 link, [round 8](../benchmarks/reports/round8-20261129.md)).
- The optional CPU-experts path (`WW_CPU_EXPERTS=1`) pays off only from about 180 GB/s of DRAM bandwidth ([research note](notes/research-next-levers-2026-11-30.md)). It is off in production; platforms with less memory bandwidth leave it off.
