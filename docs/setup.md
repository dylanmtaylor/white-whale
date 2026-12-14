# Setup

How to install White Whale on a new host, for anyone setting it up outside the benchmark workstation: download the pack, fill `deploy/.env`, build or pull the image, start and smoke-test it. Summary: [README, Run](../README.md#run). Hardware and sizing first: [requirements](requirements.md).

## Setup on another machine

1. Download the pack (any NVMe path; ~328 GiB):
   `hf download diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000 --revision 6110453b901e4b51da66f539f3802b5c7f18e8e8 --local-dir /data/dsv41-flash-exl3`
2. `cp deploy/.env.example deploy/.env` (gitignored) and set (every variable: [CONFIGURATION.md](../CONFIGURATION.md#setup-variables)):
   - `WW_API_KEY`: any bearer token (e.g. `openssl rand -hex 32`); no LiteLLM is needed, it is just the token clients send. Left empty, the server is open: it binds `0.0.0.0` with host networking, so anyone who can reach the port can generate ([API.md, Auth](../API.md#auth)).
   - `WW_DEFAULT_MAX_TOKENS`: keep the example's `65536`. Empty means an OpenAI-wire request without `max_tokens` may generate up to the whole window (~524k tokens) and hold a GPU slot for hours ([API.md, Limits](../API.md#limits)).
   - `WW_GPUS`: the two RTX PRO 6000 cards, as host indices or UUIDs from `nvidia-smi -L`.
   - `WW_MODEL_DIR`: the pack.
   - Where they differ from the defaults: `WW_HOST_PREFIX_DIR`, `WW_PORT`, `WW_RUN_UID`/`WW_RUN_GID`, `RAYON_NUM_THREADS`.
3. Build the image ([next section](#build-the-image)): `env -u SHELLOPTS bash deploy/build-image.sh source`.
4. Start it: `tools/ww up` ([Operate](operate.md#commands) lists every `ww` subcommand). It creates the prefix directory (mode 700; owned by `WW_RUN_UID`/`WW_RUN_GID` when run as root, else by you, with a warning when those ids differ from `id -u`/`id -g`; the engine refuses to boot on a tier it cannot write, [Operate](operate.md#prefix-tier-and-live-swap)) and runs this, which returns once the container is healthy:
   ```sh
   docker compose -p models --env-file deploy/.env --env-file deploy/bundled-cuda.env \
     -f compose.yml -f deploy/profiles/tp2-prefill.yml up --no-build -d --wait
   ```
   `deploy/bundled-cuda.env` is added because the self-contained image does not need the host CUDA toolkit (label `io.whitewhale.cuda=bundled-*`; a host-built image runs without it, `--bundled-cuda` / `--host-cuda` override). `tools/ww env` shows every resolved setup variable and where it came from.

   Boot pins ~70 GB of [cold experts](glossary.md#cold-plan) in host RAM (in total) and loads a static [hot set](glossary.md#hot-set) of ~67 GiB per GPU into VRAM ([static expert placement](notes/static-expert-placement.md)). Boot to serving measured ~80–100 s with a warm page cache; a cold first boot was not measured.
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

- **Without a tag argument** it tags `white-whale:<short sha>`. It also moves `white-whale:latest` (the Compose default) and the deprecated alias `ds4-flash-rs:ww-env-latest` only when all three hold (since 2026-12-13, [ops review pass 2, N4](notes/code-review-ops-pass2-2026-12-13.md#n4-a-tag-less-build-moves-productions-tag)):
  - production follows the moving tags (`WW_TP2_IMAGE` unset, `white-whale:latest` or `ds4-flash-rs:ww-env-latest`);
  - the checkout is clean (no uncommitted change, no untracked file; ignored paths such as agent worktrees under `.claude/` do not count, [pass 3, R1](notes/code-review-ops-pass3-2026-12-13.md#r1-the-latest-tag-rule-never-fires-on-this-workstation));
  - it is the production checkout (`WW_PROD_REPO` when set, else a checkout with `deploy/.env`; a linked worktree has none), or `FORCE=1`.

  Otherwise it prints why the moving tags stayed and the `tools/ww switch-image` line that runs the build.
- **`WW_TP2_IMAGE` pinned to another image** (`tools/ww switch-image`, `tools/ww rollback`): the build never retags that name. It gets `white-whale:<short sha>` only and prints the `tools/ww switch-image` line that selects it (since 2026-12-13, [ops review M10](notes/code-review-ops-2026-12-13.md#m10-a-default-image-build-can-retag-the-production-selection)).
- **With a tag argument** it tags only that name. `LATEST=1` moves the moving tags to the build (from a checkout with uncommitted changes only with `FORCE=1`); `LATEST=0` never moves them. Building the selected name itself from a checkout with uncommitted changes needs `FORCE=1`.
- **`WW_TARGET_CPU` unset (default)** builds the portable x86-64 binary that every published image uses. **Set** (`znver5`, `native`, `x86-64-v4`) it adds `-C target-cpu=<value>`: a native build that runs only on CPUs with those instructions, labelled `io.whitewhale.target-cpu` on the image. Use it only when a side-by-side measurement shows a significant end-to-end gain; the engine's host path is mostly launch- and wait-bound, so the usual answer is none ([CPU audit](notes/pcie-nvme-bandwidth-audit-2026-12-13.md)).

```sh
# Self-contained (deploy/Dockerfile.source): pinned nvidia/cuda:13.5.0-devel builder, CUDA runtime libraries bundled.
# Needs the pack's recipe/ directory ($WW_MODEL_DIR/recipe); FlashInfer 946200de is fetched unless WW_FLASHINFER_DIR is set.
env -u SHELLOPTS bash deploy/build-image.sh source
# Host fast path (the workstation's): cargo build on the host, then the root Dockerfile copies the binary;
# the container mounts the host toolkit (WW_CUDA_DIR, default /usr/local/cuda), so run it without bundled-cuda.env.
git clone https://github.com/flashinfer-ai/flashinfer.git /tmp/flashinfer && git -C /tmp/flashinfer checkout 946200de1ae94fc93fdd0926f0a13afd1fa7f0f1
WW_FLASHINFER_DIR=/tmp/flashinfer env -u SHELLOPTS bash deploy/build-image.sh host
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

Release tags are built by [`.github/workflows/release-image.yml`](../.github/workflows/release-image.yml) from `deploy/Dockerfile.source` (the self-contained image; no GPU is used by the build) and pushed to the GitHub container registry with build provenance and an SBOM.

The repository and its package are private today: log in first with a token that has `read:packages` (`echo "$GHCR_TOKEN" | docker login ghcr.io -u <github user> --password-stdin`); a public package needs no login. Artifact attestations are only created once the repository is public.

```sh
docker pull ghcr.io/theogravity/white-whale:<version>          # also :<major>.<minor>, :latest (non-prerelease), :sha-<short>
tools/ww switch-image ghcr.io/theogravity/white-whale:<version>  # WW_TP2_IMAGE in deploy/.env
tools/ww up                                                      # it bundles CUDA: ww adds bundled-cuda.env
```

- `WW_TP2_IMAGE` (a line in `deploy/.env`, written by `tools/ww switch-image`, or the shell) selects the image; the default stays the local `white-whale:latest`, which this workstation builds with `deploy/build-image.sh`.
- Licences: the engine is MIT; the image also contains NVIDIA's CUDA runtime libraries (`libcudart`, `libcublas`, `libcublasLt`) under the NVIDIA CUDA EULA (label `org.opencontainers.image.licenses=MIT AND LicenseRef-NVIDIA-CUDA-EULA`; details in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).
- The build fetches the model pack's `recipe/kernels/` at the [pinned revision](requirements.md#requirements-table) and FlashInfer 946200de; the weights are not in the image.
- Release procedure: `git tag v0.1.0 && git push origin v0.1.0` runs the workflow and publishes `ghcr.io/theogravity/white-whale:0.1.0` (`workflow_dispatch` with the tag republishes it). Pull requests that touch the Dockerfiles or the workflow only run `docker build --check`.
