# White Whale

White Whale is a ground-up Rust and CUDA inference engine for [DeepSeek V4.1 Flash, Diffbot EXL3 3bpw](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000), tuned for two NVIDIA RTX PRO 6000 Blackwell GPUs. It serves the Anthropic Messages, OpenAI Chat Completions and OpenAI Responses APIs plus DeepSeek-compatible paths directly to harnesses ([API.md](API.md)), and supports long contexts, concurrent sessions, prefix caching, and RAM/disk KV offload. The crate, binary and image are `white-whale` ([names](#names-you-will-see)).

Requires two NVIDIA RTX PRO 6000 Blackwell GPUs (enforced) and about 256 GB of host RAM; see [Requirements](#requirements). White Whale was built and tuned on one system, the [benchmark workstation](#benchmark-workstation) (two RTX PRO 6000 Blackwell on a Threadripper PRO 9965WX with 256 GB RAM and NVMe), and every published number comes from it: you can try it on other systems that meet the hard requirements, but may not reach the same performance, and other platforms are untested.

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

Both engines decode with their speculative drafters on, as served: White Whale with its production settings (DSpark drafter, code-tuned head, confidence gate, lookup drafting), vLLM with the recipe's DSpark k=5. Tokens per step, and so tok/s, depend on what the model writes ([throughput by content class](BENCHMARKS.md#throughput-by-content-class)); no row here is a drafter-off number. Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's gated outputs are bit-identical across runs and to the A1/e0–e2/r68c reference classes.

Where vLLM still leads:

- mean and first-client TTFT of a burst;
- six concurrent cold prompts sharing a prefix (2.7 s against 12.4 s in the comparison; 3.4 s since `WW_PREFIX_SHARE=1`, [session G](benchmarks/reports/session-g-20261211.md));
- restoring six cached 400k contexts (1.5 s against 2.6 s);
- its intermittent best single-prompt prefill samples;
- the slowest client's first token in the first decode wave of the 400k essays (4.0–4.5 s against 5.4–6.0 s);
- a slightly shorter C1 step (18.32 against 18.68 ms) and more tokens per C6 step (4.79 against 4.62);
- the 100k needle at a 400-token budget (2/2 in two of three runs against 1/2).
- app-fixture decode at ~40–55k context, planning text above all: T = 1 188 against 161–167 tok/s, C3 aggregate 306 against 240 (2026-12-10, [planning set vs vLLM](BENCHMARKS.md#planning-set-white-whale-vs-vllm-same-drafter)).

The full list is in [BENCHMARKS.md](BENCHMARKS.md#where-vllm-still-wins). Earlier benchmark tables and reports are collected in [docs/notes/benchmark-history.md](docs/notes/benchmark-history.md).

## Run

- Compose runs `${WW_TP2_IMAGE:-white-whale:latest}`. `white-whale:latest` is a **local tag** you build from this checkout ([below](#build-the-image)); release builds are also published as `ghcr.io/theogravity/white-whale:<version>` ([below](#pull-a-published-image)).
- This workstation's production image is **`white-whale:79e7cbe`** (= `white-whale:latest`, since 2026-12-11 [session G](benchmarks/reports/session-g-20261211.md): `e7f7602` plus the shared-prefix dedup `WW_PREFIX_SHARE=1` (concurrent prompts with a common prefix compute it once: six cold 25.6k edits reach their slowest first token in 3.4 s instead of 12.4 s, outputs unchanged); `e7f7602` was `28ff1bc`'s engine plus the `WW_THINK_STYLE` flag, run with `WW_THINK_STYLE=none` since 2026-12-11 (terse 2026-12-10 to 2026-12-11, user decision after paired runs showed no effect); `ds4-flash-rs:ww-env-latest` is the deprecated pre-rename alias kept for one release cycle; rollbacks `white-whale:e7f7602`, `white-whale:28ff1bc`, `white-whale:aa5341d`, `white-whale:31c2377`, `white-whale:da0c298`, `white-whale:013676d`, `ds4-flash-rs:api-efaf4ca` and `ds4-flash-rs:ww-env-6c3a5e2`), running as container `white-whale` with the prefix tier in `~/.cache/white-whale/prefix`. Since 2026-12-09 it runs r82's engine code and settings with the `WW_*` environment names, the direct harness API ([API.md](API.md)) and the stage 2/3 names, with bit-identical outputs at temperature 0; `da0c298` added the default-off spec probe, gate levers and prefix grid, and `31c2377` runs with `WW_SPEC_SAMPLING=1` (exact speculative sampling for temperature > 0 requests, [session C](benchmarks/reports/session-c-20261210.md)) and, since [session D](benchmarks/reports/session-d-20261210.md), `WW_PREFIX_GRID=1` (prefix restores at chunk multiples: agent turns that cross a chunk boundary resume ~1 s sooner, outputs unchanged); `aa5341d` ([session E](benchmarks/reports/session-e-20261210.md)) adds the opt-in policy flags `WW_THINKING_TEMPERATURE` and `WW_SPEC_ACCEPT=typical`, both off (measured there; the defaults are the user's choice); `28ff1bc` ([session F](benchmarks/reports/session-f-20261210.md)) adds the adaptive draft `WW_SPEC_SAMPLING_ADAPTIVE_TAU`, unset (measured, not promoted); since 2026-12-11 it runs with `WW_HEAD_PARALLEL_MIXED=1` (prompt attention split across both GPUs also while other sessions decode: greedy text no longer depends on concurrent decode, fresh prompts during decode reach their first token ~18 % sooner, [head-parallel mixed](benchmarks/reports/head-parallel-mixed-20261211.md)) ([app baseline](benchmarks/reports/app-baseline-20261209.md), [env validation](benchmarks/reports/ww-env-validation-20261209.md), [direct-API validation](benchmarks/reports/direct-api-validation-20261209.md), [rename switch](benchmarks/reports/rename-switch-20261209.md)); its settings are in `deploy/profiles/tp2-prefill.yml` and the model-cli template.
- The benchmark tables were measured on `tp2-r82-20261208`.

### Requirements

| What | Needed | Notes |
|---|---|---|
| GPUs | **2 × NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120)** | Enforced at startup and assumed by the sizing ([below](#gpu-check-and-fixed-sizing)). Other GPUs on the host are fine; `WW_GPUS` picks the two |
| NVIDIA driver | 615.71.09 tested | It reports CUDA 13.4; the CUDA 13.5 runtime runs on it through minor-version compatibility |
| Docker / Compose | Docker 29.10.1 with Compose v5.8.0 tested | No lower bound is claimed; Compose must support nested `${A:-${B:?}}` defaults and `runtime:` |
| NVIDIA Container Toolkit | The `nvidia` runtime registered (`sudo nvidia-ctk runtime configure --runtime=docker`; tested 1.20.2) | Compose selects the GPUs through `runtime: nvidia` + `NVIDIA_VISIBLE_DEVICES` |
| Host RAM | 256 GB tested; less was not tested | Budget [below](#memory-and-storage-budget) |
| Storage | NVMe: ~328 GiB model pack + ~192 GiB for the prefix (64 GiB) and live-swap (128 GiB) tiers | The Engram tables are read randomly from the pack |
| CPU | x86-64; tested on a 24-core Threadripper PRO 9965WX | Set `RAYON_NUM_THREADS` to the physical core count (default 24, this host's; not derived) |
| Model | [`diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000), revision `6110453b901e4b51da66f539f3802b5c7f18e8e8` | The workstation's weights carry revision `451f7dcb` (byte-identical weight and JSON files in `6110453b`, whose `recipe/` the engine build uses). Later revisions (the repo's `main` is at `df0e545f`) are untested. Container paths (`/mnt/models/dsv41-flash-exl3`, `/prefix`, `/plans`) are fixed; only the host side is configurable |
| Build | Docker BuildKit only (`deploy/build-image.sh source`), or on the host: CUDA 13.5 toolkit, Rust 1.100, FlashInfer `946200de` (`deploy/build-image.sh host`) | |

#### GPU check and fixed sizing

- The engine refuses to start unless exactly two CUDA devices are visible and both report a name containing "RTX PRO 6000" and compute capability 12.0 (memory size is not checked).
- The sizing is fixed, not re-derived per host, and assumes these cards: 80 GiB expert cache per GPU, 1 GiB MoE headroom and a 12 GiB transient pool in the TP2 profile (the base `compose.yml` alone: 88 / 4 / 4 GiB), a 524,288-token context, six resident sessions and the KV tiers below.
- Kernels are built for sm_120 only (`WW_CUDA_ARCH` sm_120 / sm_120f / sm_120a).
- `plans/cold-local.json` depends on the model and the 2 × 96 GiB split, not on the host.

#### Memory and storage budget

| Use | Size |
|---|---|
| Pinned cold experts (host RAM) | ~70 GB |
| Page cache for the Engram tables (host RAM) | ~100 GB |
| Engine process (host RAM) | ~12 GB |
| Live-KV RAM tier + prefix RAM tier (host RAM) | 48 GiB + 6 GiB = 54 GiB |
| Model pack (NVMe) | ~328 GiB |
| Prefix tier + live swap (NVMe) | 64 GiB + 128 GiB = ~192 GiB |

#### Platform

- White Whale was built and tuned on the [benchmark workstation](#benchmark-workstation), and every published number comes from it. Other systems that meet the hard requirements (two RTX PRO 6000 cards, ≥ 256 GB RAM) can run it but may not reach the same performance; other platforms are untested.
- The CPU model is not the constraint: decode is GPU-paced, and at six sessions the host spends 33.4 ms of each step waiting in the route read-back ([kernel roofline](docs/notes/kernel-roofline-r73-2026-12-07.md)). Other x86-64 CPUs should work (untested); set `RAYON_NUM_THREADS` to their physical core count.
- The GPUs need two CPU-attached PCIe slots: cold experts are copied from pinned host RAM over PCIe ([static expert placement](docs/notes/static-expert-placement.md)) and the two cards exchange activations peer-to-peer in every layer ([hop fusion](docs/notes/r4-9-hop-fusion-2026-12-06.md)). The link generation and width of the tested Threadripper PRO slots were not recorded.
- **Untested:** a platform that splits the lanes x8 + x8 (as AM5 boards do) halves each card's link bandwidth for expert fetches and peer-to-peer copies; expect lower throughput at high concurrency.
- Host RAM: 256 GB is the tested configuration. The budget above sums to ~236 GB with both RAM tiers full, so 192 GB would not hold it.
- The model pack needs an NVMe drive, because the Engram tables are read randomly from it (the tested pack drive sits on a PCIe Gen5 x4 link, [round 8](benchmarks/reports/round8-20261129.md)).
- The optional CPU-experts path (`WW_CPU_EXPERTS=1`) pays off only from about 180 GB/s of DRAM bandwidth ([research note](docs/notes/research-next-levers-2026-11-30.md)) and is off in production, so platforms with less memory bandwidth simply leave it off.

### Names you will see

| Name | Where | Why |
|---|---|---|
| `white-whale` / `white-whale-bench` | Compose service `white-whale` in every compose file. Container `white-whale` from this repo's `compose.yml` and from model-cli (`docker logs white-whale`); `white-whale-bench` for the benchmark harness's engine (`benchmarks/harness/override.yml`), so it is never mistaken for production. The repo's `compose.yml` and model-cli share compose project `models` and service `white-whale`, so they address the same container (stop one before using the other); the harness runs as its own project `white-whale-bench` (`docker compose -p white-whale-bench ...`) and never touches either | Renamed 2026-12-09 ([rename note, stage 2](docs/notes/rename-white-whale-2026-12-09.md)). Before: `dsv41-flash-exl3` (this repo and the harness, the vLLM recipe's name) and `dsv41-flash-rust` (model-cli). A production container still named `dsv41-flash-rust` is recognised by model-cli and the harness for one release cycle |
| `DeepSeek V4.1 Flash` | The `model` field clients send (`--served-model-name` in `compose.yml` and `deploy/profiles/tp2-prefill.yml`) | |
| `white-whale:*`, `ds4-flash-rs:*` | Image tags | `white-whale:<short sha>` and `white-whale:latest` are the primary names (`deploy/build-image.sh`). `ds4-flash-rs:ww-env-latest` is a deprecated alias of `white-whale:latest` for one release cycle; older `ds4-flash-rs:*` tags name the images that reports and arm strings measured and are kept |
| `white-whale` (binary, crate), `libwhitewhale.a` | `/usr/local/bin/white-whale` in the image, `target/release/white-whale`, the native library | Renamed from `ds4-flash-rs` / `libds4.a` (stage 3). The image keeps a deprecated `/usr/local/bin/ds4-flash-rs` symlink for one release cycle. The native `ds_*`/`ds4_*` symbols and the `DS4KV004` snapshot magic stay (binary compatibility of stored prefix tiers) |
| `x-ww-*-max-tokens` | Response headers when the output budget is capped ([API.md](API.md#response-headers)) | The pre-rename `x-ds4-*` twins are sent too for one release cycle |
| `~/.cache/ds4-flash-rs/prefix` | Default prefix tier (`WW_HOST_PREFIX_DIR`) | Kept as the default for one release cycle because existing tiers live there; migrate with `mv ~/.cache/ds4-flash-rs/prefix ~/.cache/white-whale/prefix` (server down; only the `prefix` subdirectory) and set `WW_HOST_PREFIX_DIR`. The boot line `prefix tier: ...` shows what was mounted |
| `WW_*` | Environment variables | The old `DS4_` prefix still works as a deprecated alias; each legacy name used logs one boot line (`env: <legacy name> is deprecated, use <WW_ name>`) |
| `White Whale` | The `engine` field of `/metrics` | |

### Setup on another machine

1. Download the pack (any NVMe path; ~328 GiB):
   `hf download diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000 --revision 6110453b901e4b51da66f539f3802b5c7f18e8e8 --local-dir /data/dsv41-flash-exl3`
2. `cp deploy/.env.example deploy/.env` (gitignored) and set (every variable: [CONFIGURATION.md](CONFIGURATION.md#setup-variables)):
   - `WW_API_KEY`: any bearer token; no LiteLLM is needed, it is just the token clients send.
   - `WW_GPUS`: the two RTX PRO 6000 cards, as host indices or UUIDs from `nvidia-smi -L`.
   - `WW_MODEL_DIR`: the pack.
   - Where they differ from the defaults: `WW_HOST_PREFIX_DIR`, `WW_PORT`, `WW_RUN_UID`/`WW_RUN_GID`, `RAYON_NUM_THREADS`.
3. Create the prefix directory, owned by the container user: `install -d -m 700 "$HOME/.cache/ds4-flash-rs/prefix"` (or your `WW_HOST_PREFIX_DIR`).
4. Build the image (next section): `env -u SHELLOPTS bash deploy/build-image.sh source`.
5. Start it (the self-contained image does not need the host CUDA toolkit, hence `bundled-cuda.env` after `.env`). The `ww` function is reused under [Operate](#operate):
   ```sh
   ww() { docker compose --env-file deploy/.env --env-file deploy/bundled-cuda.env -f compose.yml -f deploy/profiles/tp2-prefill.yml "$@"; }
   ww up --no-build -d --wait
   ```
   Boot pins ~70 GB of cold experts in host RAM (in total) and loads a static hot set of ~67 GiB per GPU into VRAM ([static expert placement](docs/notes/static-expert-placement.md)). Boot to serving measured ~80–100 s with a warm page cache; a cold first boot was not measured.
6. Smoke test:
   ```sh
   set -a; . deploy/.env; set +a
   curl -fsS "http://127.0.0.1:${WW_PORT:-8001}/health"
   curl -fsS "http://127.0.0.1:${WW_PORT:-8001}/v1/chat/completions" -H "Authorization: Bearer $WW_API_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"model":"DeepSeek V4.1 Flash","messages":[{"role":"user","content":"Say hi"}],"max_tokens":32}'
   ```
   With wrong cards in `WW_GPUS` the engine refuses to start with `inference GPUs: ... Set WW_GPUS ...`; with Compose's `restart: always` the container restarts in a loop, and `docker logs white-whale` shows the refusal.

### Operate

Run these from the checkout, with `ww` defined as in step 5 (host-built image: drop `--env-file deploy/bundled-cuda.env`).

- Stop: `ww down` (graceful; up to 4 min for in-flight requests).
- Logs: `docker logs -f white-whale`.
- `GET /health`: 200 once the engine serves; no key needed (the Compose healthcheck uses it).
- `GET /metrics`: JSON engine counters (prefix tiers, runtime flags, the `engine` name); needs the bearer token.
- Reasoning style: `WW_THINK_STYLE` (engine default and this installation since 2026-12-11: `none`; `terse` puts a short bullet-style reasoning instruction in front of the system prompt of thinking requests). Clients opt in per request with `think_style: "terse"` / `thinking.style: "terse"` ([API.md](API.md#reasoning-style)).
- `GET`/`POST /admin/flags`, `POST /admin/flags/reset`: read and switch runtime flags without a reboot; needs the bearer token ([runtime flags](CONFIGURATION.md#runtime-flags-endpoint)). On by default. `WW_ADMIN_FLAGS=0` removes the routes (404); `compose.yml` does not pass it, so set it under `environment:` in an extra `-f` override file.
- Upgrade:
  1. update the checkout;
  2. rebuild (`env -u SHELLOPTS bash deploy/build-image.sh source`);
  3. `ww down`;
  4. wipe the prefix tier (below);
  5. `ww up --no-build -d --wait`.

The KV tiers live in `WW_HOST_PREFIX_DIR` (mounted at `/prefix`):

- `<sha256>.kv`: prefix snapshots (64 GiB disk tier, least recently written or restored evicted first: a restore refreshes the file's mtime), restored across boots.
- `live/`: the live-KV swap of interrupted requests (128 GiB disk tier). It holds anonymous files only, so nothing in it survives the process.
- `.cache.lock`: the store's lock file.

The directory is not split per image. A snapshot key (`src/prefix.rs`, `namespace`) covers only:

- four base switches (`WW_FAST_RMS`, `WW_PACKED_DENSE`, `WW_FAST_ATTN`, `WW_TP_DENSE`);
- the prefill-path switches `WW_PREFILL_LT`, `WW_PREFILL_BLAS`, `WW_PREFILL_BOUNDED_REPLAY`, `WW_PREFILL_GPU_POOL_PAIRS`, `WW_FLASHINFER_PREFILL`, `WW_PREFILL_BATCHED_MQA` / `WW_PREFILL_INDEX_FP8` / `WW_PREFILL_INDEX_MMA`, `WW_RECIPE_PREFILL` and `WW_TP2_PREFILL`;
- the chunk size;
- the contents of `tokenizer.json`, `config.json` and the safetensors index;
- each checkpoint shard's size, inode, mtime and ctime (not its contents).

It does not cover the engine binary or other prompt-path flags (for example `WW_H_BF16`, `WW_Q_BF16`, `WW_PROMPT_INDEX_V2`, `WW_GPU_ROUTER`), so a new image or such a flag change restores the old snapshots as-is. When you switch images or change any prompt-path flag, stop the server and wipe the tier (the next boot starts cold):

```sh
set -a; . deploy/.env; set +a
ww down
find "${WW_HOST_PREFIX_DIR:-$HOME/.cache/ds4-flash-rs/prefix}" -maxdepth 1 -name '*.kv' -delete
```

`.cache.lock` and `live/` can stay. (The benchmark harness keeps a separate tier per image id instead; see `benchmarks/harness/README.md`.)

### Build the image

`deploy/build-image.sh` builds the current checkout (revision label = `git rev-parse HEAD`) and reads unset build names from `deploy/.env`. Without a tag argument it tags `white-whale:<short sha>` and moves `white-whale:latest` (the Compose default) plus the deprecated alias `ds4-flash-rs:ww-env-latest`; with `WW_TP2_IMAGE` set or a tag argument it tags only that name (`LATEST=1` also moves the moving tags).

```sh
# Self-contained (deploy/Dockerfile.source): pinned nvidia/cuda:13.5.0-devel builder, CUDA runtime libraries bundled.
# Needs the pack's recipe/ directory ($WW_MODEL_DIR/recipe); FlashInfer 946200de is fetched unless WW_FLASHINFER_DIR is set.
env -u SHELLOPTS bash deploy/build-image.sh source
# Host fast path (the workstation's): cargo build on the host, then the root Dockerfile copies the binary;
# the container mounts the host toolkit (WW_CUDA_DIR, default /usr/local/cuda), so run it without bundled-cuda.env.
git clone https://github.com/flashinfer-ai/flashinfer.git /tmp/flashinfer && git -C /tmp/flashinfer checkout 946200de1ae94fc93fdd0926f0a13afd1fa7f0f1
WW_FLASHINFER_DIR=/tmp/flashinfer env -u SHELLOPTS bash deploy/build-image.sh host
```

Why two Dockerfiles, what the self-contained image bundles and why `bundled-cuda.env` moves the CUDA bind instead of removing it: [portability note, Image build](docs/notes/portability-2026-12-09.md#image-build).

### Pull a published image

Release tags are built by [`.github/workflows/release-image.yml`](.github/workflows/release-image.yml) from `deploy/Dockerfile.source` (the self-contained image; no GPU is used by the build) and pushed to the GitHub container registry with build provenance and an SBOM:

The repository and its package are private today: log in first with a token that has `read:packages` (`echo "$GHCR_TOKEN" | docker login ghcr.io -u <github user> --password-stdin`); a public package needs no login. Artifact attestations are only created once the repository is public.

```sh
docker pull ghcr.io/theogravity/white-whale:<version>          # also :<major>.<minor>, :latest (non-prerelease), :sha-<short>
# select it instead of the local tag; it bundles CUDA, so add bundled-cuda.env after .env
WW_TP2_IMAGE=ghcr.io/theogravity/white-whale:<version> \
  docker compose --env-file deploy/.env --env-file deploy/bundled-cuda.env -f compose.yml -f deploy/profiles/tp2-prefill.yml up -d --wait
```

- `WW_TP2_IMAGE` (or a line in `deploy/.env`) selects the image; the default stays the local `white-whale:latest`, which this workstation builds with `deploy/build-image.sh`.
- Licences: the engine is MIT; the image also contains NVIDIA's CUDA runtime libraries (`libcudart`, `libcublas`, `libcublasLt`) under the NVIDIA CUDA EULA (label `org.opencontainers.image.licenses=MIT AND LicenseRef-NVIDIA-CUDA-EULA`; details in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- The build fetches the model pack's `recipe/kernels/` at the revision pinned above and FlashInfer 946200de; the weights are not in the image.
- Release procedure: `git tag v0.1.0 && git push origin v0.1.0` runs the workflow and publishes `ghcr.io/theogravity/white-whale:0.1.0` (`workflow_dispatch` with the tag republishes it). Pull requests that touch the Dockerfiles or the workflow only run `docker build --check`.

### This workstation

The TP2 profile (`deploy/profiles/tp2-prefill.yml`) is required for the production settings; the root Compose file alone is not the recommended configuration. It serves six resident sessions with a 512k context and RAM/disk KV rotation, and enables the measured TP2 coding defaults:

- the 12,288-token prefill chunk (`WW_PREFILL_CHUNK`);
- LFU expert eviction and the peer-index split;
- batch-aware speculative confidence and batched top-k;
- output consensus, repeated-output lookup and text caching.

With no setup variables set, every default is this workstation's:

| Setting | Default |
|---|---|
| GPUs | host GPUs 1 and 2 |
| Model pack | `/mnt/models/dsv41-flash-exl3` |
| Port | 8001 |
| CUDA toolkit | the host's `/usr/local/cuda` |

With the existing `model-cli` setup:

- `model-cli switch white-whale` runs container `white-whale` with `${WW_TP2_IMAGE:-white-whale:latest}` (`dsv41-flash-rust` is the deprecated alias id; a container still running under that old name is stopped and replaced on the next switch); overrides go in `~/llm/models/.env`.
- The vLLM profile remains available as `dsv41-flash-exl3`.

By hand, with the LiteLLM key from that file (stop production first: it holds GPUs 1 and 2 and port 8001):

```sh
model-cli stop
export WW_RUN_UID="$(id -u)" WW_RUN_GID="$(id -g)"
install -d -m 700 "$HOME/.cache/ds4-flash-rs/prefix"
docker compose --env-file ../models/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml up --no-build -d --wait
curl -fsS http://127.0.0.1:8001/health
```

- Coding clients go through LiteLLM on port 4000: `eval "$(model-cli claude white-whale)"` (also `codex`, `pi`).
- `docker inspect -f '{{.Config.Image}}' white-whale` shows which image serves.

## Project guide

| Topic | Documentation |
|---|---|
| HTTP API: endpoints, wires, client recipes | [API.md](API.md) |
| API clients, context limits, KV offload | [Serving guide](docs/serving.md) |
| Reproduce benchmarks | [Benchmark index](benchmarks/) |
| Every variable, flag, route and profile | [CONFIGURATION.md](CONFIGURATION.md) |
| Design and analysis notes, open items | [Notes index](docs/notes/README.md) · [Open items](benchmarks/experiment-ledger.md#open-items-2026-12-09) |
| Architecture and tuning options | [Engine guide](docs/engine.md) |
| Build and test | [Testing guide](docs/testing.md) · CPU suite: `env -u SHELLOPTS bash tools/test_all.sh` |
| Live engine dashboard (`ww-top`) | [Dashboard guide](docs/dashboard.md) |
| How it got fast | [FINDINGS.md](FINDINGS.md) |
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
