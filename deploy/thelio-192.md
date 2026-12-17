# First run on a 192 GiB Thelio Mira AI

Use this guide to test White Whale on a Ryzen 9 9950X with two 96 GB RTX PRO 6000 Blackwell Max-Q cards.
**Experimental.** The [Thelio profile](compose.thelio-192.yml) runs the upstream 1.2.0 image.
Hardware fit, throughput and long-context stability still need measurement on the target machine.

## Why try this configuration

The [1214 run](../benchmarks/reports/session-pack-1214-20261214.md) pinned 60.8 GiB of cold experts.
The [weight loader](../src/weights.rs) memory-maps the Engram tables. With locking disabled, Linux can reclaim those
pages for other uses. A smaller page cache may make repeated long prompts slower.

| Resource | Trial setting | Reason |
|---|---|---|
| Live key/value (KV) cache for suspended sessions | 2 GiB RAM, down from 48 GiB | [Swap storage](../src/swap.rs) can use disk when RAM fills. |
| Prompt prefix cache | 6 GiB RAM | Keeps the upstream budget for prompt reuse. |
| Sessions | Six GPU slots and six admitted sessions | Limits additional queued or suspended work. Begin with one client. |
| CPU | 16 Rayon workers, CPU experts disabled | The [platform notes](../docs/requirements.md#platform) place the optional CPU path above the bandwidth available on dual-channel DDR5-3600. |
| Storage | Model on fast NVMe, separate writable cache directory | The two disk tiers can consume another 192 GiB. |

These limits reduce the combined RAM cache ceiling by 46 GiB. The tiers fill on demand, so idle usage may change little.
Allowing roughly 12 GiB for the engine gives a planning subtotal near 81 GiB including cold experts and full RAM tiers.
The [memory budget](../docs/requirements.md#memory-and-storage-budget) also needs space for the OS, driver, temporary buffers and file cache.
This estimate does not bound peak usage.

## Check the target machine

Use Linux with Docker Compose and the NVIDIA Container Toolkit configured for the NVIDIA runtime
([setup](../docs/setup.md)). Run these checks on the Thelio before starting a container.

```bash
nvidia-smi --query-gpu=index,name,memory.total,compute_cap,pci.bus_id --format=csv
nvidia-smi topo -m
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
free -h
docker compose version
docker info --format '{{json .Runtimes}}'
```

Confirm two compute capability 12.0 cards with peer reads and writes marked OK in both directions.
The profile selects GPU indices 0 and 1. Set `WW_GPUS` if they differ. Stop if peer access is unavailable.
An x8/x8 lane split can limit throughput even when peer access works. Keep the display workload small during the test.

## Stage the checkpoint

Copy the full Diffbot 1214 EXL3 directory to the fast NVMe. If you have a SHA-256 list for the transfer,
run `sha256sum -c /absolute/path/to/checksums.sha256` from inside that directory. For a fresh download,
use the [pinned checkpoint](../docs/setup.md#2-download-the-model-pack). Keep the writable cache on NVMe as well.

Run the following in Bash from the repository root. Adjust the two host paths first.
Use a new cache directory and keep this shell open so the same temporary API key is available for the test and shutdown.

```bash
export WW_MODEL_DIR=/mnt/models/dsv41-flash-1214-exl3
export WW_HOST_PREFIX_DIR="$HOME/.cache/white-whale/thelio-192"
export WW_RUN_UID="$(id -u)" WW_RUN_GID="$(id -g)"
export WW_API_KEY="$(openssl rand -hex 32)"
mkdir -p -m 700 "$WW_HOST_PREFIX_DIR"
df -h "$WW_MODEL_DIR" "$WW_HOST_PREFIX_DIR"
ls "$WW_MODEL_DIR"/model-*-of-00048.safetensors | wc -l
test -r "$WW_MODEL_DIR/config.json" && test -r "$WW_MODEL_DIR/model.safetensors.index.json"
trial=(docker compose --env-file /dev/null -f deploy/compose.thelio-192.yml)
"${trial[@]}" config --quiet
```

Confirm 48 shards, readable metadata and enough space for the disk tiers. Use a clean shell without unrelated
`WW_*` overrides. The service binds its port to loopback, requires a key and leaves automatic restart disabled.
Avoid sharing rendered configuration or container inspection output because it contains the key.

## Start and test

Keep the GPUs free of other inference jobs. In another terminal, watch `vmstat 1` for sustained swap activity
and `nvidia-smi -l 2` for GPU memory use. The following command waits up to 15 minutes for readiness.

```bash
"${trial[@]}" up -d --wait --wait-timeout 900
python3 tools/thelio_smoke.py
```

The [smoke test](../tools/thelio_smoke.py) checks health, compares the local metadata fingerprint with the served
1214 pack and expects a greedy answer of 42. It cannot detect corrupted tensor bytes. Use the transfer checksums for that.

On failure, inspect `"${trial[@]}" logs --tail 100` and `docker inspect -f '{{.State.OOMKilled}}' white-whale-thelio`.
Stop if memory pressure persists or the engine fails to allocate GPU memory. Record available RAM, swap activity,
free VRAM on each card and the first error before changing settings.

After a clean first run, repeat a representative prompt and compare cold and warm time to first token.
Increase to two clients, then six, before increasing context length. Check for stable memory use, consistent answers
and no sustained swap traffic at each step. If long prompts slow down, check NVMe activity and major page faults.
The [upstream results](../BENCHMARKS.md) describe another platform.

## Shut down

```bash
"${trial[@]}" down
unset WW_API_KEY
```

The model and cache directories remain on disk. If the original shell closed, recreate the shell settings with a
fresh temporary key to run `down`. The next start accepts the new key.
