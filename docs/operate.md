# Operate

Day-to-day operation of a running White Whale, for whoever runs the server: stop, logs, health and metrics, runtime flags, upgrade and rollback, and the on-disk KV tiers. Summary: [README, Operate](../README.md#operate).

## Commands

`tools/ww` (Python 3, standard library only; run it from anywhere, it finds the checkout from its own path) wraps Docker Compose and the HTTP API. It reads the setup variables as Compose does: the shell, then the env files, then the compose default. Env files: `deploy/.env`, plus the file its `WW_ENV_FILE` line names (that file wins), or only `$WW_ENV_FILE` when the shell sets it. Container and project names come from `compose.yml` (`white-whale`, `models`).

| Command | What it runs |
|---|---|
| `ww up [--profile tp2\|base] [-f FILE]... [--no-wait] [--timeout S]` | `docker compose -p models --env-file ... -f compose.yml -f deploy/profiles/tp2-prefill.yml up --no-build -d --wait`, then `GET /health`. Refuses when the image is missing; creates the prefix directory for `WW_RUN_UID`/`WW_RUN_GID` (chown as root, else a warning when they cannot write it); adds `deploy/bundled-cuda.env` for a self-contained image (`--bundled-cuda` / `--host-cuda` override); stops and removes a container still running under the pre-rename name ([names](names.md)). `--profile base` runs `compose.yml` alone |
| `ww down [--timeout S]` | `docker compose ... down --timeout 240` (graceful; up to 4 min for in-flight requests) |
| `ww status [--json]` | `docker inspect` (state, image, health), `GET /health`, `GET /v1/models` with the key; exit 1 unless `/health` answers 200 |
| `ww logs [-f] [--tail N]` | `docker logs [-f] [--tail N] white-whale` |
| `ww env [--json]` | Prints the resolved setup variables (`WW_PORT`, `WW_GPUS`, `WW_MODEL_DIR`, `WW_HOST_PREFIX_DIR`, `WW_TP2_IMAGE`, ...) with their source, the env files and where the key comes from (never the key) |
| `ww client claude\|codex\|pi\|omp\|opencode [--base URL] [--model ID] [--json]` | Prints a launch line against the direct API ([API.md, Client recipes](../API.md#client-recipes)): `eval "$(tools/ww client claude)"`. Model: `deepseek-flash` when accepted, else `WW_MODEL_ID`; key: `WW_API_KEY` (any placeholder for an open server). Pi and omp get a launch-scoped provider extension, opencode a config file, in `$XDG_CACHE_HOME/white-whale/` |
| `ww top [ARGS...]` | `white-whale top` on the host when the binary is on `PATH`, else `docker exec -it white-whale white-whale top` (needs an image with the `top` subcommand); the standalone dashboard is [`ww-top`](dashboard.md) |
| `ww switch-image TAG` | Sets `WW_TP2_IMAGE=TAG` in `deploy/.env` and records the previous value in a `# ww: previous WW_TP2_IMAGE=...` line |
| `ww rollback [--dry-run]` | Selects the last recorded previous image, else the [CHANGELOG.md](../CHANGELOG.md) entry after the current one |

Further operations:

- `GET /health`: 200 once the engine serves; no key needed (the Compose healthcheck uses it).
- `GET /metrics`: JSON engine counters (prefix tiers, runtime flags, the `engine` name); needs the bearer token. Live view: [`ww-top`](dashboard.md).
- Reasoning style: `WW_THINK_STYLE`. The engine default is `none`, and this installation has used `none` since 2026-12-11. `terse` puts a short bullet-style reasoning instruction in front of the system prompt of thinking requests. Clients opt in per request with `think_style: "terse"` / `thinking.style: "terse"` ([API.md](../API.md#reasoning-style)).
- `GET`/`POST /admin/flags`, `POST /admin/flags/reset`: read and switch runtime flags without a reboot; needs the bearer token ([runtime flags](../CONFIGURATION.md#runtime-flags-endpoint)). On by default. `WW_ADMIN_FLAGS=0` removes the routes (404); `compose.yml` does not pass it, so set it under `environment:` in an extra `-f` override file.
- Which image serves: `tools/ww status`.

## Upgrade and rollback

Upgrade:

1. update the checkout;
2. rebuild (`env -u SHELLOPTS bash deploy/build-image.sh source`), or pull a release and `tools/ww switch-image TAG`;
3. `tools/ww down`;
4. wipe the prefix tier ([below](#prefix-tier-and-live-swap));
5. `tools/ww up`.

Rollback: every production image is listed in [CHANGELOG.md](../CHANGELOG.md), and any older tag there is a rollback. `tools/ww rollback` selects the previous image (`--dry-run` prints it), `tools/ww switch-image TAG` any other; switching images needs the same `tools/ww down` and prefix-tier wipe as an upgrade.

## Prefix tier and live swap

The KV tiers live in `WW_HOST_PREFIX_DIR` (mounted at `/prefix`):

- `<sha256>.kv`: [prefix](glossary.md#prefix-tier) snapshots, restored across boots. The disk tier holds 64 GiB; the least recently written or restored file is evicted first (a restore refreshes the file's mtime).
- `live/`: the live-KV swap of interrupted requests (128 GiB disk tier). It holds anonymous files only, so nothing in it survives the process.
- `.cache.lock`: the store's lock file.

Ownership (since 2026-12-13, [ops review M9](notes/code-review-ops-2026-12-13.md#m9-an-unusable-tier-directory-disables-the-disk-tier-silently)):

- The container runs as `WW_RUN_UID:WW_RUN_GID` (default `1000:1000`); that user must be able to create files in the directory.
- A tier directory the engine cannot create, write or lock fails the boot with the reason and the fix. Before, it served without the disk tier and re-prefilled every stored context after each restart.
- `WW_PREFIX_DISK_OPTIONAL=1` restores the lenient behaviour (one log line, disk tier off); `WW_PREFIX_DISK_MIB=0` turns the tier off on purpose.
- `tools/ww up` creates a missing directory for the run ids when run as root, and warns when they cannot write it (`sudo chown <uid>:<gid> <dir>`, or set `WW_RUN_UID`/`WW_RUN_GID` in `deploy/.env`). Check after a move of the tier (rename stage 3) too.

The directory is not split per image. A snapshot key (`src/prefix.rs`, `namespace`) covers only:

- four base switches (`WW_FAST_RMS`, `WW_PACKED_DENSE`, `WW_FAST_ATTN`, `WW_TP_DENSE`);
- the prefill-path switches `WW_PREFILL_LT`, `WW_PREFILL_BLAS`, `WW_PREFILL_BOUNDED_REPLAY`, `WW_PREFILL_GPU_POOL_PAIRS`, `WW_FLASHINFER_PREFILL`, `WW_PREFILL_BATCHED_MQA` / `WW_PREFILL_INDEX_FP8` / `WW_PREFILL_INDEX_MMA`, `WW_RECIPE_PREFILL` and `WW_TP2_PREFILL`;
- the chunk size;
- the contents of `tokenizer.json`, `config.json` and the safetensors index;
- each checkpoint shard's size, inode, mtime and ctime (not its contents).

It does not cover the engine binary or other prompt-path flags (for example `WW_H_BF16`, `WW_Q_BF16`, `WW_PROMPT_INDEX_V2`, `WW_GPU_ROUTER`), so a new image or such a flag change restores the old snapshots as-is. When you switch images or change any prompt-path flag, stop the server and wipe the tier (the next boot starts cold):

```sh
tools/ww down
tools/ww env | grep WW_HOST_PREFIX_DIR    # the tier directory
find "<that directory>" -maxdepth 1 -name '*.kv' -delete
```

`.cache.lock` and `live/` can stay. The benchmark harness keeps a separate tier per image id instead ([`benchmarks/harness/README.md`](../benchmarks/harness/README.md)).

Tier sizes, capacity and scheduling: [serving guide](serving.md).

## Live dashboard

- In the container: `docker exec -it white-whale white-whale top`. Host build: `white-whale top --base http://127.0.0.1:8001`; standalone crate: `ww-top`.
- Scripts: `white-whale top --json` prints one `/metrics` snapshot and exits 0 when the engine answered.
- Details, flags and keys: [docs/dashboard.md](dashboard.md).
