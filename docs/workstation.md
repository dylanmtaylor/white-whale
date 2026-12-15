# This workstation

What runs on the [benchmark workstation](../README.md#benchmark-workstation): the TP2 profile, its defaults, how production starts and the model-rotation integration. It is for the operator of that host; other hosts start from [setup](setup.md). Back to the [README](../README.md).

- Current image: **`white-whale:9a40c5e`** on the 1214 pack (pinned in `~/llm/models/.env` with `tools/ww switch-image`
  since 2026-12-15, [session pack-1214](../benchmarks/reports/session-pack-1214-20261214.md)). `latest` is still
  `4c1fe9e` (1017 pack, which this host no longer has) until the merge promotes `9a40c5e`.
- Until `feature/pack-1214` is merged, production runs from the session worktree `/tmp/ww-1214` (its `compose.yml`,
  profile and `plans/`; a `deploy/.env` there bridges to `~/llm/models/.env`), because the production checkout's
  `compose.yml` still mounts the deleted 1017 path. After the merge: update the production checkout, then
  `tools/ww down && tools/ww up` from it.
- Container `white-whale`, settings in `deploy/profiles/tp2-prefill.yml`.
- Every production image, what it changed and its rollback: [CHANGELOG.md](../CHANGELOG.md).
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
| Model pack | `/mnt/models/dsv41-flash-1214-exl3` (the 1214 pack; the 1017 pack was deleted from this host on 2026-12-14, while the image `ghcr.io/theogravity/white-whale:1017` and the `1017-pack` tag remain) |
| Port | 8001 |
| CUDA toolkit | the host's `/usr/local/cuda` |

## Start and stop

Production is `tools/ww up` / `tools/ww down` from the production checkout ([Operate](operate.md#commands)). The benchmark harness restores production the same way.

Both need this `deploy/.env` in that checkout. It is gitignored: create it once, because `tools/ww up` refuses to start without an env file.

```sh
WW_ENV_FILE=~/llm/models/.env   # the bridge: key, prefix dir and overrides from the workstation's stack
WW_DEFAULT_MAX_TOKENS=65536     # output cap of the workstation's shared clients (the rotation template's value)
```

- **Which checkout the harness restores from** (`benchmarks/harness/lib.sh`; `WW_PROD_REPO` overrides):
  - the checkout it runs from, when that one has `deploy/.env`;
  - from a linked worktree (no `deploy/.env`), the main worktree's `tools/ww`, compose files and `plans/`.
- Production therefore follows whatever branch that checkout has checked out. Keep promoted settings on it, or point `WW_PROD_REPO` at a checkout of `main`.
- `restore_production` writes `<out>/restore.log`.
- `WW_DEFAULT_MAX_TOKENS=65536` lives only in this `deploy/.env`: a shell that exports `WW_ENV_FILE` makes that file the only env file and drops it.
- `WW_ENV_FILE` is the one bridge to files outside the checkout. Without that line nothing under `~/llm` is read.
  - `tools/ww`, the harness, `tools/ww_env.py` and `ww-top` read the file it names; here it holds `LITELLM_MASTER_KEY`, `WW_HOST_PREFIX_DIR` and `WW_THINK_STYLE`.
  - Its values win over `deploy/.env`.
- `tools/ww env` shows the resolved values and their source; `tools/ww status` the container, image and health.

## model-cli integration (this workstation only)

`model-cli` is the workstation's private rotation tool (the `~/llm` repo: one model at a time on GPUs 1 and 2, LiteLLM routing on port 4000). It is not needed to run, operate or benchmark the engine.

- `model-cli switch white-whale` / `model-cli stop` start and stop the same container. Use them to switch between White Whale and the other rotation models (the vLLM recipe is `dsv41-flash-exl3`).
- Its generated compose file mirrors `compose.yml` + `deploy/profiles/tp2-prefill.yml`:

  | Item | Value |
  |---|---|
  | Generated file | `~/llm/models/white-whale.yml` |
  | Template | `~/llm/model-cli/templates/models/white-whale.yml` |
  | Project | `models` |
  | Service and container | `white-whale` |
  | Image | `${WW_TP2_IMAGE:-white-whale:latest}` |
  | Overrides | `~/llm/models/.env` (bridged here by `WW_ENV_FILE`) |

- The pre-rename alias id and container name were retired on 2026-12-15 ([names](names.md)); the engine and its harness no longer treat that container as production.
- The template keeps its own copy of the settings. After promoting a setting in `deploy/profiles/tp2-prefill.yml`, update the template and run `model-cli sync` so both start the same engine.
- Order: the image first (`LATEST=1 deploy/build-image.sh promote` or `tools/ww switch-image`), then the template and `model-cli sync`. Then `model-cli switch` never starts the old image with a flag it does not know.
- Image selection here ([Operate, Image selection](operate.md#image-selection); since 2026-12-13, [ops review pass 4, S1 and S2](notes/code-review-ops-pass4-2026-12-13.md#s2-the-documented-undo-re-splits-the-two-launchers)):
  - the pin file is `~/llm/models/.env` (the bridged file). The template's `${WW_TP2_IMAGE:-white-whale:latest}` reads it, so `tools/ww`, the harness restore and `model-cli` start the same image;
  - `deploy/.env` never carries `WW_TP2_IMAGE`; `tools/ww` refuses until a leftover line is deleted;
  - roll production to the image the session tested: `LATEST=1 env -u SHELLOPTS bash deploy/build-image.sh promote white-whale:<sha>` (a retag, nothing is built), or `tools/ww switch-image white-whale:<sha>`;
  - never a rebuild of HEAD at roll time and never a manual `docker tag` ([ops review pass 5, T2](notes/code-review-ops-pass5-2026-12-13.md#t2-latest1-promotes-a-rebuild-not-the-tested-image));
  - follow `white-whale:latest` again: `tools/ww switch-image latest` (not a hand edit).
- Harness values for this host:
  - `vllm_reference.sh`: `VLLM_COMPOSE=~/llm/models/dsv41-flash-exl3.yml` (project directory `~/llm/models`, whose `.env` has the key; project `models`);
  - `turn_ttft.sh end`: `LITELLM_BASE=http://127.0.0.1:4000 LITELLM_MODEL="DeepSeek V4.1 Flash (Rust TP2)"` sends its smoke through LiteLLM as before (default: the engine directly).
- Coding clients through LiteLLM (web search via SearXNG, spend logs): `eval "$(model-cli claude white-whale)"` (also `codex`, `pi`, `omp`); direct to the engine: `tools/ww client ...`.
- `tools/ww up` and `model-cli switch` address the same container; stop the running one with either tool before switching to a different rotation model.
