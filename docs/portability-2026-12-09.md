# Portability: set up White Whale on another machine by configuration only (2026-12-09)

Branch `chore/portability` (engine, from `chore/rename-white-whale` 91d6838) and `chore/portability` in
`~/llm` (from `chore/ww-env-prefix` d2d8793, model-cli template). CPU-only work; the GPU validation plan at
the end was run on 2026-12-09 after the merge ([validation report](../benchmarks/reports/ww-env-validation-20261209.md));
what it skipped is listed there.

**Goal.** Everything machine-specific (which GPUs, where the model pack lives, the API key, the port, the
directories, the CUDA toolkit, how the image is built) is a variable with this workstation's value as the
default. With no new variable set the effective container is unchanged here (see "No-op on this host").

## Variables

All are read by Compose (interpolation) unless noted; put them in `deploy/.env` (from
`deploy/.env.example`, gitignored) and pass `--env-file deploy/.env`. On the workstation's model-cli stack
the same names go in `~/llm/models/.env`, the env file Compose reads for `~/llm/models/*.yml`.

| Name | Default | Where used | What it controls |
|---|---|---|---|
| `WW_API_KEY` | none (required; falls back to `LITELLM_MASTER_KEY`) | `compose.yml`, model-cli template, engine (`serve`), harness `load_key` | Bearer token clients must send. Compose passes it to the container as `LITELLM_MASTER_KEY` (the name every image, including pre-portability ones, reads); the engine itself now also reads `WW_API_KEY` first (then `DSV41_API_KEY`, `LITELLM_MASTER_KEY`). No LiteLLM needed |
| `WW_GPUS` | `1,2` | `compose.yml` (`NVIDIA_VISIBLE_DEVICES`), model-cli template, harness (`nvidia-smi -i`, GPU-in-use checks, VRAM samplers), `tools/six_capacity.py` | The two inference GPUs: host indices or UUIDs (`nvidia-smi -L`), comma-separated, exactly two |
| `WW_MODEL_DIR` | `/mnt/models/dsv41-flash-exl3` | `compose.yml`, model-cli template, `override.yml` (`WW_CPUEXP_DIR` default), `deploy/build-image.sh` | Host path of the model pack, mounted read-only at the fixed container path `/mnt/models/dsv41-flash-exl3` |
| `WW_HOST_PREFIX_DIR` | `$HOME/.cache/ds4-flash-rs/prefix` | `compose.yml`, model-cli template, harness | Prefix cache (64 GiB disk tier) and live KV swap (`/prefix/live`, 128 GiB disk tier): ~192 GiB, NVMe. Must exist and be writable by `WW_RUN_UID` (the bind does not create it; `lib.sh` creates it for harness runs) |
| `WW_PLANS_DIR` | `./plans` (repo root; was `$HOME/llm/custom-deepseek-4.1-flash-inference-engine/plans`) | `compose.yml`, model-cli template (absolute default there) | Static expert placement plans (`WW_COLD_PLAN=/plans/cold-local.json`) |
| `WW_CUDA_DIR` | `/usr/local/cuda` | `compose.yml`, model-cli template, `deploy/build-image.sh host` (`CUDA_HOME`) | Host CUDA 13 toolkit mounted at `/usr/local/cuda` for images built with the root `Dockerfile`. `deploy/bundled-cuda.env` sets it to the empty `./deploy/no-host-cuda` |
| `WW_HOST_CUDA_TARGET` | `/usr/local/cuda` | `compose.yml` | Container path of the `WW_CUDA_DIR` bind. `deploy/bundled-cuda.env` sets `/opt/no-host-cuda`, so the self-contained image's bundled `/usr/local/cuda/lib64` stays visible |
| `WW_PORT` | `8001` | `compose.yml` / `tp2-prefill.yml` / `recipe-prefill.yml` command and healthcheck, model-cli template, harness (`BASE`), `warm_bracket.py`, hang watchdog | HTTP port (host networking) |
| `WW_TP2_IMAGE` | `ds4-flash-rs:ww-env-latest` | `tp2-prefill.yml`, `deploy/build-image.sh` | Engine image (local tag) |
| `WW_RUN_UID` / `WW_RUN_GID` | `1000` | `compose.yml` | Container user; must own `WW_HOST_PREFIX_DIR` |
| `RAYON_NUM_THREADS` | `24` | `compose.yml`, engine | Host thread pool; 24 = the 9965WX's physical cores. Set to the physical core count |
| `WW_ENV_FILE` | `~/llm/models/.env` if it exists, else `deploy/.env` | harness (`lib.sh`, `warm_bracket.sh`, hang watchdog) | Env file the harness passes to Compose and reads the key from. The error for a missing key names both files |
| `WW_BASE` | `http://127.0.0.1:$WW_PORT` | harness, `warm_bracket.py` | Engine URL for every driver and client (`--base`) |
| `WW_RECIPE_DIR` | `$WW_MODEL_DIR/recipe` | `build.rs`, `deploy/build-image.sh` | The pack's `recipe/` dir: the Diffbot expert GEMM kernel the `recipe-prefill` feature compiles (named build context `recipe` for the source build) |
| `WW_FLASHINFER_DIR` | host build: required; source build: fetched from GitHub | `build.rs`, `deploy/build-image.sh` | FlashInfer checkout at `946200de` (`csrc/`, `include/`; build.rs checks `tools/flashinfer-sm120.sha256`) |
| `WW_CPU_EXPERTS_CPUS` | unset: derived (was `0-4,6-10,12-16,18-22`) | engine (`WW_CPU_EXPERTS=1` only; off in production) | CPU expert pool. Unset now derives one logical CPU per physical core of the allowed set (`/proc/self/status`; per core the lowest allowed SMT sibling from `/sys`, so cpusets of second threads work), leaving every sixth core free, and logs it. The sixth-core rule mirrors the 9965WX's six-core CCDs (one core per CCD free; exactly the old default there) and is only a heuristic on other CPUs. Refuses with a message when fewer than two cores result |

`WW_GPUS`, `WW_MODEL_DIR`, `WW_CUDA_DIR`, `WW_PORT` are registered in `src/env_registry.rs` `UNREAD`
(Compose only); `WW_API_KEY` in `FLAGS` (read by `src/main.rs`).

## GPU selection

`compose.yml` and the model-cli template used `deploy.resources.reservations.devices` with
`device_ids: ["1", "2"]`. A Compose list can not be built from one variable, and a single `"1,2"` item
would break Docker 29's CDI translation (`nvidia.com/gpu=1,2` is not a device). So the container now uses
`runtime: nvidia` with `NVIDIA_VISIBLE_DEVICES: ${WW_GPUS:-1,2}` (and `NVIDIA_DRIVER_CAPABILITIES:
compute,utility`, the toolkit's default for an unset value). The NVIDIA Container Toolkit accepts indices,
UUIDs and comma lists there (in `auto` mode on this host it resolves them through the CDI spec, which lists
`nvidia.com/gpu=0..2` and the three UUIDs). Requirements: the `nvidia` runtime registered with Docker
(`nvidia-ctk runtime configure --runtime=docker`, present here in `/etc/docker/daemon.json`) and
`accept-nvidia-visible-devices-envvar-when-unprivileged = true` (the toolkit default; commented out, so in
effect, in `/etc/nvidia-container-runtime/config.toml` here). One name, `WW_GPUS`, is used everywhere, the
name the harness already used.

Inside the container the cards are always devices 0 and 1 (`CUDA_VISIBLE_DEVICES: "0,1"` unchanged,
`CUDA_DEVICE_ORDER=PCI_BUS_ID`). At startup, before any CUDA context exists, the engine calls
`ds_check_inference_devices` (`native/dense.cu`): exactly two visible devices, each named
`RTX PRO 6000` with compute capability 12.0 (the test `ds_dense_create` already applied per device).
Otherwise it exits with, e.g.,
`inference GPUs: CUDA device 0 (NVIDIA GeForce RTX 5080, sm_120) is not an RTX PRO 6000 Blackwell (sm_120). Set WW_GPUS to the host indices or UUIDs (nvidia-smi -L) of exactly two RTX PRO 6000 Blackwell GPUs (container NVIDIA_VISIBLE_DEVICES=void, CUDA_VISIBLE_DEVICES=0,1)`
(verbatim from the 2026-12-09 GPU run with `WW_GPUS=0,1`).
The check uses only `cudaGetDeviceCount` / `cudaGetDeviceProperties` (no `cudaSetDevice`, no context), so
a wrongly selected card is only enumerated. The message names `WW_GPUS` (Compose-only, so the engine
prints the `NVIDIA_VISIBLE_DEVICES` its own process sees, which on this host is `void`: in CDI mode the
NVIDIA runtime injects the devices and rewrites the variable in the container process's environment; `docker exec env`
and `docker inspect` still show the configured value, e.g. `0,1`).

## Image build

- `Dockerfile` (unchanged): the workstation fast path, copies a host-built `target/release/ds4-flash-rs`;
  the container mounts the host toolkit (`WW_CUDA_DIR`). `deploy/build-image.sh host` runs the cargo build
  and this Dockerfile.
- `deploy/Dockerfile.source` (+ `Dockerfile.source.dockerignore`): builder
  `nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa7179…8bc2` (CUDA 13.5.0 = the host toolkit the production
  binaries were built with, `/usr/local/cuda/version.json`), Rust 1.100.0 via rustup, FlashInfer `946200de`
  fetched (or `--build-context flashinfer=<dir>`), the pack's `recipe/` as the required named context
  `recipe`; `cargo build --release --locked --features recipe-prefill,flashinfer-prefill`. Runtime stage:
  the same pinned `ubuntu:24.04` as `Dockerfile`, the binary, and `libcudart.so.13`, `libcublas.so.13`,
  `libcublasLt.so.13` (the binary's only CUDA `NEEDED` entries) in `/usr/local/cuda/lib64`, its RUNPATH.
  Labels: `io.whitewhale.env-prefix=WW_`, `io.whitewhale.cuda=bundled-13.5`, revision. Self-contained except
  for the driver (injected by the NVIDIA runtime). Run it with `--env-file deploy/.env --env-file
  deploy/bundled-cuda.env`: Compose has no "remove one volume" primitive, and an overlay that `!override`s
  the volume list also drops mounts other files add (the harness `/cpuexp`), so the CUDA bind is never
  removed, only moved: `WW_CUDA_DIR=./deploy/no-host-cuda` mounted at `WW_HOST_CUDA_TARGET=/opt/no-host-cuda`.
  With the default bind the host toolkit shadows the bundled libraries, which also works.
- `deploy/build-image.sh source`: `docker build -f deploy/Dockerfile.source --build-context
  recipe=$WW_RECIPE_DIR --build-arg REVISION=$(git rev-parse HEAD) -t $WW_TP2_IMAGE .`. `DRY_RUN=1` prints it.
- Checked: `docker build --check` (no warnings) for both Dockerfiles, with and without the named contexts.
  Both images were built on 2026-12-09 (`ww-env-6c3a5e2` host, `ww-env-src-6c3a5e2` source;
  [validation report](../benchmarks/reports/ww-env-validation-20261209.md)).

The README's old build recipe checked out `runtime=dc75087`, which predates the `WW_*` rename and reads
the legacy-prefix build variables (`WW_FLASHINFER_DIR` was ignored, so the build panicked); it now builds HEAD.
`deploy/profiles/recipe-prefill.yml` passed `--bind 0.0.0.0:8001`, which the CLI does not accept; it now
passes `--host 0.0.0.0 --port ${WW_PORT:-8001}`.

## What stays host-fixed

- **Hardware class.** Two RTX PRO 6000 Blackwell 96 GB cards (enforced), sm_120 kernels (`WW_CUDA_ARCH`
  sm_120 / sm_120f / sm_120a only).
- **Sizing, not re-derived:** `WW_MOE_CACHE_GIB` 80 (TP2 profile; 88 in the base compose), `WW_MOE_HEADROOM_MIB` 1024, `WW_TRANSIENT_POOL_MIB` 12288, 524,288-token context, six resident
  sessions, live tiers 48 GiB RAM / 128 GiB disk, prefix tiers 6 GiB RAM / 64 GiB disk. They assume the
  96 GiB cards, which the card check guarantees.
- **`plans/cold-local.json`** (static expert placement: which experts live in pinned host RAM) was built
  from this workstation's expert-routing statistics. It is shipped and host-independent in effect: it
  depends on the model and the 2 × 96 GiB VRAM split, both fixed; a different workload mix could favour a
  different plan (`tools/make_plan.py`), not a different machine.
- **Host RAM:** 256 GB tested (~70 GB pinned cold experts, ~100 GB Engram page cache, ~12 GB process,
  54 GiB RAM tiers). **Disk:** ~328 GiB pack + ~192 GiB tiers, NVMe.
- **Model pack revision:** weights and JSON files at `451f7dcb` (byte-identical in `6110453b`, checked
  through the HF tree API), `recipe/` at `6110453b`; documented download pins `6110453b`. The repo's `main`
  has moved on (`df0e545f`, untested).
- **CPU:** `RAYON_NUM_THREADS=24` is this host's physical core count (documented, not derived).
- Engine defaults that name this host's pack path (`--model-dir`, `WW_PACK` in a test) are container paths:
  the mount target stays `/mnt/models/dsv41-flash-exl3`, so they need no change.

## No-op on this host

`docker compose config` rendered before (chore/rename-white-whale 91d6838) and after, with no new variable
set and a dummy key file, from the main checkout's directory (`--project-directory`, as production runs):

- `compose.yml`, `+ tp2-prefill.yml`, `+ tp2-prefill.yml + benchmarks/harness/override.yml`: identical
  except the GPU mechanism: `deploy.resources.reservations.devices` (driver nvidia, `device_ids` 1, 2,
  capabilities gpu) is replaced by `runtime: nvidia` plus `NVIDIA_VISIBLE_DEVICES: 1,2` and
  `NVIDIA_DRIVER_CAPABILITIES: compute,utility`. Same two cards, same container-local
  `CUDA_VISIBLE_DEVICES=0,1`, same mounts (plans resolves to the same directory; CUDA, pack and cpuexp
  sources unchanged), same command, healthcheck, key and every `WW_*` value.
- `+ recipe-prefill.yml`: additionally `--bind 0.0.0.0:8001` becomes `--host 0.0.0.0 --port 8001` (the fix).
- The model-cli template (stamped by `templates.StampAll` into a scratch dir, then `docker compose config`):
  the same GPU change and nothing else.

## GPU validation plan (to run later, GPU owner)

**Run 2026-12-09 on `main` 6c3a5e2** ([report](../benchmarks/reports/ww-env-validation-20261209.md)): steps 1-4 (source image with `bundled-cuda.env`;
the host-toolkit-over-bundled variant of step 4 not run) and 6 passed; step 5 (`WW_PORT=8002`) not run.
Not run, explicitly: the second half of step 4 (the source image with the host toolkit mounted over the bundled
libraries); step 5; the README's Setup flow as written (`deploy/.env` + the `ww` function + `ww up`). Boot 4 went
through the harness with the two `bundled-cuda.env` names exported, from a `git worktree` checkout rather than a
`git clone`; boot 2 was the only hand-run Compose boot.

Run after the `final-vllm-20261209` session; each boot through the harness (`lib.sh server_up`, production
stopped and restored by an EXIT trap), cold prime on an empty prefix tier so hashes compare with r82.

1. **Explicit `WW_GPUS=1,2`** with the host-built image of this branch (`deploy/build-image.sh host`,
   tag `ds4-flash-rs:ww-env-<sha>`): `docker inspect` shows `Runtime=nvidia`, `NVIDIA_VISIBLE_DEVICES=1,2`;
   `nvidia-smi` shows the engine on GPUs 1 and 2 only; `warm_bracket.py plan C C` + `run --prime cold` +
   `report`: prime, C6, C1, 25k and 100k needle hashes identical to r82; boot log has no
   `inference GPUs:` line.
2. **UUID form:** `WW_GPUS=$(nvidia-smi -i 1,2 --query-gpu=uuid --format=csv,noheader | paste -sd,)`; same
   checks (C/C hashes = step 1).
3. **Wrong cards:** `WW_GPUS=0,1` (GPU 0 = RTX 5080). The container must exit within seconds with the
   `inference GPUs: CUDA device 0 (NVIDIA GeForce RTX 5080, ...) is not an RTX PRO 6000 Blackwell` message;
   during the attempt `nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv` lists no engine process
   on GPU 0 and GPU 0's memory use is unchanged (enumeration only). Also `WW_GPUS=1` (one card): exits with
   `inference GPUs: 1 CUDA device(s) visible, the engine needs exactly 2. Set WW_GPUS to ...` (same suffix).
   Both refusals verified 2026-12-09 (`benchmarks/reports/ww-env-validation-20261209.md`): exit code 1 after ~5 s,
   GPU 0 memory unchanged, no process on GPU 0, no Xid.
4. **Clean-checkout source build:** `git clone` this branch into an empty dir, `deploy/build-image.sh source`
   (no host toolkit used), then boot with `--env-file deploy/bundled-cuda.env` (harness: export the two names) and repeat step 1's hashes;
   `docker exec dsv41-flash-exl3 ls /usr/local/cuda/lib64` shows the three bundled libraries and
   `ldd /usr/local/bin/ds4-flash-rs` resolves them there. Then the same image without `bundled-cuda.env`
   (host toolkit mounted over them): same hashes.
5. **Port:** `WW_PORT=8002` boot: healthcheck healthy, `/health` on 8002, nothing on 8001.
6. **model-cli:** after merging `~/llm chore/portability`, `go run . sync` twice, `model-cli switch
   dsv41-flash-rust`, `docker inspect dsv41-flash-rust` shows the same GPUs/mounts, LiteLLM `api_base` still
   `:8001`.
