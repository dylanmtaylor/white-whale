# This workstation

What runs on the [benchmark workstation](../README.md#benchmark-workstation): the TP2 profile, its defaults, the model-cli integration and the by-hand commands. It is for the operator of that host; other hosts start from [setup](setup.md). Back to the [README](../README.md).

- Current image: **`white-whale:a4421c3`** (= `latest`, since 2026-12-11 session L), container `white-whale`, settings in `deploy/profiles/tp2-prefill.yml`. Every production image and what changed: [CHANGELOG.md](../CHANGELOG.md).
- The benchmark tables were measured on `tp2-r82-20261208`; every promotion since is listed in the [ledger](../benchmarks/experiment-ledger.md).
- The prefix tier lives in `~/.cache/white-whale/prefix`.

## TP2 profile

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

## model-cli

- `model-cli switch white-whale` runs container `white-whale` with `${WW_TP2_IMAGE:-white-whale:latest}` (`dsv41-flash-rust` is the deprecated alias id; a container still running under that old name is stopped and replaced on the next switch); overrides go in `~/llm/models/.env`.
- The vLLM profile remains available as `dsv41-flash-exl3`.
- Coding clients go through LiteLLM on port 4000: `eval "$(model-cli claude white-whale)"` (also `codex`, `pi`).

## By hand

With the LiteLLM key from that file (stop production first: it holds GPUs 1 and 2 and port 8001):

```sh
model-cli stop
export WW_RUN_UID="$(id -u)" WW_RUN_GID="$(id -g)"
install -d -m 700 "$HOME/.cache/white-whale/prefix"
docker compose --env-file ../models/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml up --no-build -d --wait
curl -fsS http://127.0.0.1:8001/health
```

`docker inspect -f '{{.Config.Image}}' white-whale` shows which image serves.
