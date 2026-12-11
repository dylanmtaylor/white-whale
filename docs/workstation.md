# This workstation

What runs on the [benchmark workstation](../README.md#benchmark-workstation): the TP2 profile, its defaults, how production starts and the model-rotation integration. Back to the [README](../README.md).

- Current image: **`white-whale:a56ac98`** (= `latest`), container `white-whale`, settings in `deploy/profiles/tp2-prefill.yml`. Every production image and what changed: [CHANGELOG.md](../CHANGELOG.md).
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

## Start and stop

Production is `tools/ww up` / `tools/ww down` from the production checkout ([Operate](operate.md#commands)); the benchmark harness restores production the same way. Both need this `deploy/.env` in that checkout (gitignored; create it once, `tools/ww up` refuses to start without an env file):

```sh
WW_ENV_FILE=~/llm/models/.env   # the bridge: key, prefix dir and overrides from the workstation's stack
WW_DEFAULT_MAX_TOKENS=65536     # output cap of the workstation's shared clients (the rotation template's value)
```

- `WW_ENV_FILE` is the one bridge to files outside the checkout: `tools/ww`, the harness, `tools/ww_env.py` and `ww-top` read the file it names (here `LITELLM_MASTER_KEY`, `WW_HOST_PREFIX_DIR`, `WW_THINK_STYLE`), and its values win over `deploy/.env`. Without that line nothing under `~/llm` is read.
- `tools/ww env` shows the resolved values and their source; `tools/ww status` the container, image and health.

## model-cli integration (this workstation only)

`model-cli` is the workstation's private rotation tool (the `~/llm` repo: one model at a time on GPUs 1 and 2, LiteLLM routing on port 4000). It is not needed to run, operate or benchmark the engine.

- `model-cli switch white-whale` / `model-cli stop` start and stop the same container: its generated compose file (`~/llm/models/white-whale.yml`, from the template `~/llm/model-cli/templates/models/white-whale.yml`) mirrors `compose.yml` + `deploy/profiles/tp2-prefill.yml` with project `models`, service and container `white-whale`, image `${WW_TP2_IMAGE:-white-whale:latest}`, overrides in `~/llm/models/.env` (bridged here by `WW_ENV_FILE`). Use it to switch between White Whale and the other rotation models (the vLLM recipe is `dsv41-flash-exl3`); `switch` also stops a container still named `dsv41-flash-rust` (the deprecated alias id).
- The template keeps its own copy of the settings: after promoting a setting in `deploy/profiles/tp2-prefill.yml`, update the template and run `model-cli sync` so both start the same engine.
- Coding clients through LiteLLM (web search via SearXNG, spend logs): `eval "$(model-cli claude white-whale)"` (also `codex`, `pi`, `omp`); direct to the engine: `tools/ww client ...`.
- `tools/ww up` and `model-cli switch` address the same container; stop the running one with either tool before switching to a different rotation model.
