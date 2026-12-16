# Setup

How to install White Whale on a new host, for anyone setting it up outside the benchmark workstation. Summary: [README, Run](../README.md#run). Hardware and sizing first: [requirements](requirements.md).

| Path | For | Section |
|---|---|---|
| Published image + `deploy/compose.published.yml` | Most installations: no build, no repo tooling | [Run the published image](#run-the-published-image) |
| Build from this checkout + `tools/ww` | Development, or a host that builds its own image | [Setup on another machine](#setup-on-another-machine), [Build the image](#build-the-image) |

## Run the published image

The release image `ghcr.io/theogravity/white-whale:<version>` is self-contained: it bundles the CUDA runtime libraries, and only the NVIDIA driver comes from the host. The package is public, so the pull needs no login.

`deploy/compose.published.yml` runs it with exactly the production settings, using plain Docker Compose:

- it is `compose.yml` + the [TP2](glossary.md#tp2) profile `deploy/profiles/tp2-prefill.yml` + `deploy/bundled-cuda.env`, merged into one file;
- `tests/test_compose_published.py` fails when the two drift apart;
- it uses the same project and container names as `tools/ww` (`models`, `white-whale`), so one engine runs per host whichever path started it.

### 1. Check the host

The [requirements](requirements.md) apply unchanged:

- two RTX PRO 6000 Blackwell cards;
- Docker with Compose and the NVIDIA Container Toolkit, with the `nvidia` runtime registered;
- 256 GB host RAM (tested);
- NVMe for the ~328 GiB pack and ~192 GiB of KV tiers.

### 2. Download the model pack

Download it with the `hf` CLI, at the pinned revision, into the compose default directory (`WW_MODEL_DIR` selects another):

```sh
hf download diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000 \
  --revision aae4c05689a832b9e9c2ab682c4674a1537bd6a2 --local-dir /mnt/models/dsv41-flash-1214-exl3
```

### 3. Get the compose file

Clone the repository:

```sh
git clone https://github.com/theogravity/white-whale.git && cd white-whale
```

Or fetch only the compose file, in the repository's layout. Relative paths resolve from the compose file's directory, so `./no-host-cuda` is the empty CUDA stand-in:

```sh
mkdir -p white-whale/deploy/no-host-cuda && cd white-whale
curl -fsSLo deploy/compose.published.yml https://raw.githubusercontent.com/theogravity/white-whale/main/deploy/compose.published.yml
```

- **Image version:** the compose files on `main` need image `1.0.0` or later (`0.2.x` also serves 1214 but warns about settings it does not know). Older images (`0.1.x`, `1017`) serve only the 1017 pack: [the 1017 pack](#the-1017-pack).

Without the repository layout: [README, Run without cloning](../README.md#run-without-cloning) has a standalone `compose.yml` with only the settings that differ from the engine defaults, plus the `.env`, ready to copy and paste.

#### Bundled plans

The image (`0.1.1` and later) bundles every `plans/*.json` of its release at `/plans`, so nothing is downloaded. The production settings load a [cold plan](glossary.md#cold-plan) at boot (`WW_COLD_PLAN`, `WW_HOT_PIN=1`) and refuse to start without it.

| File | Built for | Read by |
|---|---|---|
| `cold-planning-1214.json` | **Default.** The 1214 pack's expert statistics: coding x 1 + two planning runs x 0.5 each, 4,900 cold experts; production since 2026-12-15 ([session pack-1214](../benchmarks/reports/session-pack-1214-20261214.md)) | `WW_COLD_PLAN` |
| `cold-planning-1214-draft.json` | `cold-planning-1214.json`'s cold lists unchanged plus a `draft` list: the 128 most-missed drafter experts (1.59 GiB pinned host RAM) from the 1214 statistics of C6 404k x 1, C1 404k x 0.5 and two planning runs x 0.5 each; measured flat against the default, not used in production ([session cmp-1214](../benchmarks/reports/final-native-vs-vllm-20261215.md#part-1-pinned-drafter-experts)) | `WW_COLD_PLAN` |
| `cold-planning.json` | The same recipe on the 1017 pack's statistics, 4,900 cold experts; production 2026-12-13 to 12-15 ([session AC](../benchmarks/reports/session-ac-20261213.md)) | `WW_COLD_PLAN` |
| `cold-local.json` | Coding statistics (Nov 29, 1017 pack), 4,900 cold experts; production before 2026-12-13 | `WW_COLD_PLAN` |
| `cold-mixed.json` | Merged expert statistics of several workloads, 4,900 cold experts; not used in production | `WW_COLD_PLAN` |
| `cold-agent30-1214.json` | The 1214 recipe's agent plan (`plan-1214-agent30-c512.json`), backbone layers 0–39, 5,296 cold experts (`tools/convert_recipe_plan.py`); not used in production (more cold routings than `cold-planning-1214.json` on every 1214 workload) | `WW_COLD_PLAN` |
| `cold-agent30.json` | The 1017 recipe's agent plan (`plan-1017-agent30-c512.json`), backbone layers 0–39; not used in production | `WW_COLD_PLAN` |
| `balance-planning.json` | Decode expert balance: the most-routed experts of a planning run, 1.0 GiB per device (built against `cold-local.json`); off in production | `WW_BALANCE_PLAN` |

- **Ranked on 1017:** every plan but `cold-planning-1214.json` and `cold-agent30-1214.json` was ranked on the 1017 pack's routing; they still load on 1214 ([1214 pack note](notes/pack-1214-2026-12-14.md#cold-plans)).
- **Switch plans:** set `WW_COLD_PLAN=/plans/<file>` in `deploy/.env`, then `up -d`. The plan is read at boot only.
- **Own plans:** a bind mount at `/plans` replaces the whole bundled set; uncomment the plans volume in `deploy/compose.published.yml` (`WW_PLANS_DIR`). `tools/make_plan.py` builds a plan.
- **Image `0.1.0`** bundles none: pinned to it, fetch `https://raw.githubusercontent.com/theogravity/white-whale/v0.1.0/plans/cold-planning.json` into `plans/` and uncomment that volume.

### 4. Set the variables

Compose reads `deploy/.env`, the `.env` beside the compose file; variables exported in the shell win over it. Three variables matter, plus one recommended:

```sh
cat > deploy/.env <<EOF
WW_API_KEY=$(openssl rand -hex 32)
WW_GPUS=1,2
WW_MODEL_DIR=/mnt/models/dsv41-flash-1214-exl3
WW_DEFAULT_MAX_TOKENS=65536
EOF
chmod 600 deploy/.env
```

| Variable | Default | Set it to |
|---|---|---|
| `WW_API_KEY` | empty | Any bearer token, e.g. `openssl rand -hex 32`; clients send it as `Authorization: Bearer` or `x-api-key` ([API.md, Auth](../API.md#auth)) |
| `WW_GPUS` | `1,2` | The two RTX PRO 6000 cards, as host indices or UUIDs from `nvidia-smi -L` |
| `WW_MODEL_DIR` | `/mnt/models/dsv41-flash-1214-exl3` | The pack directory |
| `WW_DEFAULT_MAX_TOKENS` | empty | `65536` (recommended). Empty: an OpenAI-wire request without `max_tokens` may generate up to the whole window (~524k tokens) ([API.md, Limits](../API.md#limits)) |

- Where they differ from the defaults: `WW_HOST_PREFIX_DIR`, `WW_PORT`, `WW_RUN_UID`/`WW_RUN_GID`, `RAYON_NUM_THREADS` (the physical core count), `WW_VERSION`, `WW_COLD_PLAN` ([bundled plans](#bundled-plans)).
- Every variable: [CONFIGURATION.md](../CONFIGURATION.md#setup-variables); `deploy/.env.example` lists them with comments.
- `deploy/.env` is also the file `tools/ww` reads. `WW_TP2_IMAGE` there has no effect on the published file, which selects its image with `WW_VERSION`.

> **Open server:** with an empty `WW_API_KEY` the engine needs no key. It binds `0.0.0.0` with host networking, so anyone who can reach the port can generate, and the boot log warns `OPEN SERVER on 0.0.0.0:...`. Set a key on any host that others can reach.

### 5. Create the prefix tier directory

`tools/ww up` creates this directory; with plain Compose, create it once before the first start:

```sh
mkdir -p ~/.cache/white-whale/prefix && chmod 700 ~/.cache/white-whale/prefix
```

- **Path:** the default is `$HOME/.cache/white-whale/prefix` (since 2026-12-15; before it, the pre-rename path, [names](names.md)); `WW_HOST_PREFIX_DIR` moves it.
- **Must exist:** the bind has `create_host_path: false`, so a missing directory fails the start.
- **Owner:** the container runs as `WW_RUN_UID:WW_RUN_GID` (default `1000:1000`), which must be able to write it. If `id -u` / `id -g` differ, set `WW_RUN_UID=$(id -u)` and `WW_RUN_GID=$(id -g)` in `deploy/.env`, or `sudo chown 1000:1000` the directory. The engine refuses to boot on a tier it cannot write.
- **Size:** ~192 GiB on NVMe: 64 GiB of [prefix](glossary.md#prefix-tier) snapshots (`*.kv`, kept across restarts) and the 128 GiB live-KV swap (`live/`). Contents, upgrades and the wipe rule: [Operate, Prefix tier and live swap](operate.md#prefix-tier-and-live-swap).

### 6. Start

```sh
docker compose -f deploy/compose.published.yml up -d          # add --wait to return once the container is healthy
```

- The first start pulls the image.
- The boot pins ~70 GB of [cold experts](glossary.md#cold-plan) in host RAM and loads a ~67 GiB [hot set](glossary.md#hot-set) per GPU into VRAM ([static expert placement](notes/static-expert-placement.md)).
- Boot to serving measured ~80–100 s with a warm page cache; a cold first boot was not measured.
- Meanwhile `GET /health` answers 503 `starting`. The healthcheck allows 600 s before it marks the container `unhealthy`.

### 7. Check it

```sh
docker compose -f deploy/compose.published.yml ps     # STATUS "healthy" once it serves
curl -s http://127.0.0.1:8001/health                  # 200 once serving; no key needed
set -a; . deploy/.env; set +a
AUTH=$(mktemp); printf 'Authorization: Bearer %s\n' "$WW_API_KEY" > "$AUTH"   # key off the command line
curl -fsS http://127.0.0.1:8001/v1/models -H @"$AUTH"
curl -fsS http://127.0.0.1:8001/v1/chat/completions -H @"$AUTH" \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek V4.1 Flash","messages":[{"role":"user","content":"Say hi"}],"max_tokens":32}'
rm -f "$AUTH"
docker exec -it white-whale white-whale top            # live dashboard (docs/dashboard.md)
```

With wrong cards in `WW_GPUS` the engine refuses to start with `inference GPUs: ... Set WW_GPUS ...`. Compose's `restart: always` then restarts it in a loop; `docker logs white-whale` shows the refusal.

### Logs, stop, upgrade and rollback

`C` stands for `docker compose -f deploy/compose.published.yml`. The same commands with their `tools/ww` equivalents: [Operate, Without tools/ww](operate.md#without-toolsww).

| Task | Command |
|---|---|
| Logs | `docker logs -f white-whale` (or `C logs -f`) |
| Stop | `C down`: graceful. Open requests get up to `WW_SHUTDOWN_DRAIN_S` (120 s) to finish, and the 4 min `stop_grace_period` lets the prefix tier flush |
| Upgrade | The default tag is `latest`: `C pull && C up -d` after taking the newer release's compose file (`git pull`, or fetch it again as in [step 3](#3-get-the-compose-file)) so new settings come along; or set `WW_VERSION=<version>` in `deploy/.env`; then `C up -d` |
| Rollback | Set `WW_VERSION=<older version>` in `deploy/.env`, then `C up -d`. Versions: the `## vX.Y.Z` sections of [CHANGELOG.md](../CHANGELOG.md) |

- `C up -d` recreates the container when the image changes; `C pull` first fetches a moved tag.
- **Upgrade and the prefix tier:** the tier stays. Snapshots of other arithmetic are misses, not errors ([Operate](operate.md#prefix-tier-and-live-swap)).
- **Rollback and the prefix tier:** every published version is newer than the prompt-path epoch (2026-12-13), so a rollback between published versions needs no wipe.
- **The 1017 pack:** see [The 1017 pack](#the-1017-pack) below.
- **Rollback and the settings:** an older image ignores `WW_*` names it does not know, with the boot warning `env: warning: unknown WW_* names, ignored`. For exactly the older release's settings, use the compose file from the commit that release was tagged at.

### The 1017 pack

This version serves the 1214 pack only and refuses any other. The 1017 pack (`diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000`) runs on the `1017-pack` git tag, with that tag's compose file and plans:

| Item | 1017 route |
|---|---|
| Image | `ghcr.io/theogravity/white-whale:1017` (same digest as `0.1.1`): `WW_VERSION=1017` in `deploy/.env` |
| Compose file | `https://raw.githubusercontent.com/theogravity/white-whale/1017-pack/deploy/compose.published.yml`, fetched into `deploy/` as in [step 3](#3-get-the-compose-file) |
| Plans | Bundled in the image at `/plans` (the `1017-pack` tag's `plans/*.json`); own plans: `https://raw.githubusercontent.com/theogravity/white-whale/1017-pack/plans/<file>` |
| Pack | `WW_MODEL_DIR` at the 1017 pack (that file's default: `/mnt/models/dsv41-flash-exl3`) |

- Do not use `main`'s compose file with this image: it mounts the pack where the 1017 binary does not look, and its settings (`WW_DRAFTER=released`, cold plans) belong to the 1214 release.
- Give each pack its own `WW_HOST_PREFIX_DIR` to keep both tiers warm ([1214 pack note](notes/pack-1214-2026-12-14.md#prefix-tier)).

## Setup on another machine

Build the image from this checkout and run it with `tools/ww` (development, or a host that builds its own image). The published image needs none of this: [Run the published image](#run-the-published-image).

1. Download the pack (any NVMe path; ~328 GiB):
   `hf download diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000 --revision aae4c05689a832b9e9c2ab682c4674a1537bd6a2 --local-dir /data/dsv41-flash-1214-exl3`
2. `cp deploy/.env.example deploy/.env` (gitignored) and set (every variable: [CONFIGURATION.md](../CONFIGURATION.md#setup-variables)):
   - `WW_API_KEY`: any bearer token, e.g. `openssl rand -hex 32`. It is just the token clients send; no LiteLLM is needed. Left empty, the server is open: it binds `0.0.0.0` with host networking, so anyone who can reach the port can generate ([API.md, Auth](../API.md#auth)).
   - `WW_DEFAULT_MAX_TOKENS`: keep the example's `65536`. If it is empty, an OpenAI-wire request without `max_tokens` may generate up to the whole window (~524k tokens) and hold a GPU slot for hours ([API.md, Limits](../API.md#limits)).
   - `WW_GPUS`: the two RTX PRO 6000 cards, as host indices or UUIDs from `nvidia-smi -L`.
   - `WW_MODEL_DIR`: the pack.
   - Where they differ from the defaults: `WW_HOST_PREFIX_DIR`, `WW_PORT`, `WW_RUN_UID`/`WW_RUN_GID`, `RAYON_NUM_THREADS`.
3. Build the image ([next section](#build-the-image)): `LATEST=1 env -u SHELLOPTS bash deploy/build-image.sh source`. With `LATEST=1` the build becomes `white-whale:latest`, the image Compose runs.
4. Start it: `tools/ww up` ([Operate](operate.md#commands) lists every `ww` subcommand). It runs this command and returns once the container is healthy:
   ```sh
   docker compose -p models --env-file deploy/.env --env-file deploy/bundled-cuda.env \
     -f compose.yml -f deploy/profiles/tp2-prefill.yml up --no-build -d --wait
   ```
   - **Prefix directory:** `tools/ww up` creates it with mode 700. Run as root, it is owned by `WW_RUN_UID`/`WW_RUN_GID`; otherwise you own it, with a warning when those ids differ from `id -u`/`id -g`.
   - **Unwritable tier:** the engine refuses to boot on a tier it cannot write ([Operate](operate.md#prefix-tier-and-live-swap)).
   - **`deploy/bundled-cuda.env`** is added because the self-contained image does not need the host CUDA toolkit (label `io.whitewhale.cuda=bundled-*`). A host-built image runs without it; `--bundled-cuda` / `--host-cuda` override the choice.
   - **Resolved settings:** `tools/ww env` shows every resolved setup variable and where it came from.

   What the boot does ([static expert placement](notes/static-expert-placement.md)):

   - it pins ~70 GB of [cold experts](glossary.md#cold-plan) in host RAM (in total);
   - it loads a static [hot set](glossary.md#hot-set) of ~67 GiB per GPU into VRAM;
   - boot to serving measured ~80–100 s with a warm page cache; a cold first boot was not measured.
5. Smoke test: `tools/ww status` (container, image, `GET /health`, `GET /v1/models` with the key), then one request:
   ```sh
   set -a; . deploy/.env; set +a
   AUTH=$(mktemp); printf 'Authorization: Bearer %s\n' "$WW_API_KEY" > "$AUTH"   # key off the command line
   curl -fsS "http://127.0.0.1:${WW_PORT:-8001}/v1/chat/completions" -H @"$AUTH" \
     -H 'Content-Type: application/json' \
     -d '{"model":"DeepSeek V4.1 Flash","messages":[{"role":"user","content":"Say hi"}],"max_tokens":32}'
   rm -f "$AUTH"
   ```
   With wrong cards in `WW_GPUS` the engine refuses to start with `inference GPUs: ... Set WW_GPUS ...`; with Compose's `restart: always` the container restarts in a loop, and `tools/ww logs` shows the refusal.

## Build the image

`deploy/build-image.sh` builds the current checkout (revision label = `git rev-parse HEAD`) and reads unset build names from the env files (`deploy/.env` and the file its `WW_ENV_FILE` line bridges).

- **Tags:** `white-whale:<short sha>` (or the tag argument) and nothing else. Only `LATEST=1` also moves `white-whale:latest` (the Compose default), from any checkout (since 2026-12-13, [ops review pass 4, S1](notes/code-review-ops-pass4-2026-12-13.md#s1-the-latest-rule-still-does-not-fire-when-a-roll-happens)).
- **Without `LATEST=1`** it prints the two ways to run the build: `LATEST=1 deploy/build-image.sh …` (production follows `white-whale:latest`) or `tools/ww switch-image white-whale:<short sha>` (a pin). A pin in the env files or the shell is named; it changes no tag.
- **Uncommitted changes or untracked files** only print a warning that names them: the image carries them under HEAD's revision label.
- Which image production runs: [Operate, Image selection](operate.md#image-selection).
- **`WW_TARGET_CPU`** picks the CPU target of the binary:
  - unset (default): the portable x86-64 binary that every published image uses;
  - set (`znver5`, `native`, `x86-64-v4`): adds `-C target-cpu=<value>`. This native build runs only on CPUs with those instructions and is labelled `io.whitewhale.target-cpu` on the image.
- Use a native build only when a side-by-side measurement shows a significant end-to-end gain. The engine's host path is mostly launch- and wait-bound, so the usual answer is none ([CPU audit](notes/pcie-nvme-bandwidth-audit-2026-12-13.md)).

```sh
# Self-contained (deploy/Dockerfile.source): pinned nvidia/cuda:13.5.0-devel builder, CUDA runtime libraries bundled.
# Needs the pack's recipe/ directory ($WW_MODEL_DIR/recipe); FlashInfer 946200de is fetched unless WW_FLASHINFER_DIR is set.
LATEST=1 env -u SHELLOPTS bash deploy/build-image.sh source
# Host fast path (the workstation's): cargo build on the host, then the root Dockerfile copies the binary;
# the container mounts the host toolkit (WW_CUDA_DIR, default /usr/local/cuda), so run it without bundled-cuda.env.
git clone https://github.com/flashinfer-ai/flashinfer.git /tmp/flashinfer && git -C /tmp/flashinfer checkout 946200de1ae94fc93fdd0926f0a13afd1fa7f0f1
LATEST=1 WW_FLASHINFER_DIR=/tmp/flashinfer env -u SHELLOPTS bash deploy/build-image.sh host
```

Why two Dockerfiles, what the self-contained image bundles and why `bundled-cuda.env` moves the CUDA bind instead of removing it: [portability note, Image build](notes/portability-2026-12-09.md#image-build).

## Native build

`build.rs` compiles the CUDA units in `native/` with nvcc and archives them into `libwhitewhale.a`. Two things make
repeated builds fast without changing their output (measurements: [nvcc build cache note](notes/nvcc-build-cache-2026-12-13.md)):

- **Parallel nvcc.** `WW_NVCC_JOBS` processes at once; default `min(cargo's job count, 8)` (cargo's `-j` or
  `CARGO_BUILD_JOBS`, else the CPU count). Every unit keeps its own flags; members are archived in sorted file order.
- **Shared object cache.** Every compiled object is stored under `WW_NVCC_CACHE` (default
  `$HOME/.cache/white-whale-nvcc`, one directory for every checkout and worktree). A unit whose inputs match an entry
  is copied instead of compiled.

| Variable | Default | Effect |
|---|---|---|
| `WW_NVCC_JOBS` | `min(cargo jobs, 8)` | Concurrent nvcc processes; `1` = serial |
| `WW_NVCC_CACHE` | `$HOME/.cache/white-whale-nvcc` | Cache directory; empty (`WW_NVCC_CACHE=`) = off, every unit is compiled |
| `WW_NVCC_CACHE_MIB` | `4096` | Size limit; after each build the least recently used entries (by mtime) are evicted |

Cache layout and key:

- One file per object: `<key>.o`, `key` = SHA-256 of the toolchain identity, the full nvcc argument list and every
  file `nvcc -M` lists for the unit (its path and its bytes; system and CUDA headers included).
- Toolchain identity: nvcc's resolved path, `nvcc --version`, `nvcc.profile`, the host compiler nvcc runs
  (`NVCC_CCBIN` or `gcc`: `--version` and its `cc1plus` path) and `NVCC_PREPEND_FLAGS` / `NVCC_APPEND_FLAGS`.
- So another `WW_CUDA_ARCH`, cargo feature (`-D` defines, the FlashInfer and recipe include paths), nvcc or header
  byte is a miss. The build's `OUT_DIR` is written as a placeholder, so other checkouts hit; units whose flags or
  generated headers could embed that path (`-g`, `-lineinfo`, `__FILE__`) keep it literal.
- Entries are written atomically (temporary file, then rename); concurrent builds can share the directory.
- nvcc writes its temporary file name with the process id into each object's symbol table (`tmpxft_<pid>_...`);
  `build.rs` zeroes those eight digits, which makes objects, the archive and the binary reproducible. A cache hit is
  byte-identical to a fresh compile.
- `cargo build -vv` (or `target/<profile>/build/white-whale-*/output`) shows one summary line per build:
  `white-whale nvcc: 20 units, 8 jobs, 0 compiled, 20 cache hits, ...`.
- The self-contained image build (`deploy/Dockerfile.source`) sets `WW_NVCC_CACHE=`; it compiles every unit.

## Pull a published image

Where the published image comes from, and how to run it with `tools/ww` instead of [the single compose file](#run-the-published-image). Release tags are built by [`.github/workflows/release-image.yml`](../.github/workflows/release-image.yml) and pushed to the GitHub container registry with build provenance and an SBOM.

- The workflow builds `deploy/Dockerfile.source`, the self-contained image; the build uses no GPU.
- The repository and its package are public; a public package needs no login.
- For a private package, log in first with a token that has `read:packages`: `echo "$GHCR_TOKEN" | docker login ghcr.io -u <github user> --password-stdin`.
- Artifact attestations are only created once the repository is public.

```sh
docker pull ghcr.io/theogravity/white-whale:<version>          # also :<major>.<minor>, :latest (non-prerelease), :sha-<short>
tools/ww switch-image ghcr.io/theogravity/white-whale:<version>  # WW_TP2_IMAGE in the pin file
tools/ww up                                                      # it bundles CUDA: ww adds bundled-cuda.env
```

- `WW_TP2_IMAGE` selects the image ([Operate, Image selection](operate.md#image-selection)). It is a line in the pin file (the bridged env file, else `deploy/.env`), written by `tools/ww switch-image`, or set in the shell.
- Without `WW_TP2_IMAGE`, production runs the local `white-whale:latest`, which `LATEST=1 deploy/build-image.sh` moves.
- Licences: the engine is MIT. The image also contains NVIDIA's CUDA runtime libraries (`libcudart`, `libcublas`, `libcublasLt`) under the NVIDIA CUDA EULA. Its label is `org.opencontainers.image.licenses=MIT AND LicenseRef-NVIDIA-CUDA-EULA`; details in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
- The build fetches the model pack's `recipe/kernels/` at the [pinned revision](requirements.md#requirements-table) and FlashInfer 946200de; the weights are not in the image.
- Release procedure: add a `## vX.Y.Z` CHANGELOG section, then `git tag vX.Y.Z && git push origin vX.Y.Z` runs the workflow and publishes `ghcr.io/theogravity/white-whale:X.Y.Z` (also `X.Y` and `latest`). A `workflow_dispatch` with the tag republishes it.
- Pull requests that touch the Dockerfiles or the workflow only run `docker build --check`.
