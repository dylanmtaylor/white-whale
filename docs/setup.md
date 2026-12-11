# Setup

How to install White Whale on a new host, for anyone setting it up outside the benchmark workstation: download the pack, fill `deploy/.env`, build or pull the image, start and smoke-test it. Summary: [README, Run](../README.md#run). Hardware and sizing first: [requirements](requirements.md).

## Setup on another machine

1. Download the pack (any NVMe path; ~328 GiB):
   `hf download diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000 --revision 6110453b901e4b51da66f539f3802b5c7f18e8e8 --local-dir /data/dsv41-flash-exl3`
2. `cp deploy/.env.example deploy/.env` (gitignored) and set (every variable: [CONFIGURATION.md](../CONFIGURATION.md#setup-variables)):
   - `WW_API_KEY`: any bearer token; no LiteLLM is needed, it is just the token clients send.
   - `WW_GPUS`: the two RTX PRO 6000 cards, as host indices or UUIDs from `nvidia-smi -L`.
   - `WW_MODEL_DIR`: the pack.
   - Where they differ from the defaults: `WW_HOST_PREFIX_DIR`, `WW_PORT`, `WW_RUN_UID`/`WW_RUN_GID`, `RAYON_NUM_THREADS`.
3. Create the prefix directory, owned by the container user: `install -d -m 700 "$HOME/.cache/ds4-flash-rs/prefix"` (or your `WW_HOST_PREFIX_DIR`).
4. Build the image ([next section](#build-the-image)): `env -u SHELLOPTS bash deploy/build-image.sh source`.
5. Start it (the self-contained image does not need the host CUDA toolkit, hence `bundled-cuda.env` after `.env`). The `ww` function is reused in [Operate](operate.md):
   ```sh
   ww() { docker compose --env-file deploy/.env --env-file deploy/bundled-cuda.env -f compose.yml -f deploy/profiles/tp2-prefill.yml "$@"; }
   ww up --no-build -d --wait
   ```
   Boot pins ~70 GB of [cold experts](glossary.md#cold-plan) in host RAM (in total) and loads a static [hot set](glossary.md#hot-set) of ~67 GiB per GPU into VRAM ([static expert placement](notes/static-expert-placement.md)). Boot to serving measured ~80–100 s with a warm page cache; a cold first boot was not measured.
6. Smoke test:
   ```sh
   set -a; . deploy/.env; set +a
   curl -fsS "http://127.0.0.1:${WW_PORT:-8001}/health"
   curl -fsS "http://127.0.0.1:${WW_PORT:-8001}/v1/chat/completions" -H "Authorization: Bearer $WW_API_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"model":"DeepSeek V4.1 Flash","messages":[{"role":"user","content":"Say hi"}],"max_tokens":32}'
   ```
   With wrong cards in `WW_GPUS` the engine refuses to start with `inference GPUs: ... Set WW_GPUS ...`; with Compose's `restart: always` the container restarts in a loop, and `docker logs white-whale` shows the refusal.

## Build the image

`deploy/build-image.sh` builds the current checkout (revision label = `git rev-parse HEAD`) and reads unset build names from `deploy/.env`.

- **Without a tag argument** it tags `white-whale:<short sha>` and moves `white-whale:latest` (the Compose default) plus the deprecated alias `ds4-flash-rs:ww-env-latest`.
- **With `WW_TP2_IMAGE` set or a tag argument** it tags only that name (`LATEST=1` also moves the moving tags).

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

## Pull a published image

Release tags are built by [`.github/workflows/release-image.yml`](../.github/workflows/release-image.yml) from `deploy/Dockerfile.source` (the self-contained image; no GPU is used by the build) and pushed to the GitHub container registry with build provenance and an SBOM.

The repository and its package are private today: log in first with a token that has `read:packages` (`echo "$GHCR_TOKEN" | docker login ghcr.io -u <github user> --password-stdin`); a public package needs no login. Artifact attestations are only created once the repository is public.

```sh
docker pull ghcr.io/theogravity/white-whale:<version>          # also :<major>.<minor>, :latest (non-prerelease), :sha-<short>
# select it instead of the local tag; it bundles CUDA, so add bundled-cuda.env after .env
WW_TP2_IMAGE=ghcr.io/theogravity/white-whale:<version> \
  docker compose --env-file deploy/.env --env-file deploy/bundled-cuda.env -f compose.yml -f deploy/profiles/tp2-prefill.yml up -d --wait
```

- `WW_TP2_IMAGE` (or a line in `deploy/.env`) selects the image; the default stays the local `white-whale:latest`, which this workstation builds with `deploy/build-image.sh`.
- Licences: the engine is MIT; the image also contains NVIDIA's CUDA runtime libraries (`libcudart`, `libcublas`, `libcublasLt`) under the NVIDIA CUDA EULA (label `org.opencontainers.image.licenses=MIT AND LicenseRef-NVIDIA-CUDA-EULA`; details in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).
- The build fetches the model pack's `recipe/kernels/` at the [pinned revision](requirements.md#requirements-table) and FlashInfer 946200de; the weights are not in the image.
- Release procedure: `git tag v0.1.0 && git push origin v0.1.0` runs the workflow and publishes `ghcr.io/theogravity/white-whale:0.1.0` (`workflow_dispatch` with the tag republishes it). Pull requests that touch the Dockerfiles or the workflow only run `docker build --check`.
