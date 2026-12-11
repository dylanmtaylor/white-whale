# Operate

Day-to-day operation of a running White Whale, for whoever runs the server: stop, logs, health and metrics, runtime flags, upgrade and rollback, and the on-disk KV tiers. Summary: [README, Operate](../README.md#operate).

## Commands

Run these from the checkout, with `ww` defined as in [setup step 5](setup.md#setup-on-another-machine) (host-built image: drop `--env-file deploy/bundled-cuda.env`).

- Stop: `ww down` (graceful; up to 4 min for in-flight requests).
- Logs: `docker logs -f white-whale`.
- `GET /health`: 200 once the engine serves; no key needed (the Compose healthcheck uses it).
- `GET /metrics`: JSON engine counters (prefix tiers, runtime flags, the `engine` name); needs the bearer token. Live view: [`ww-top`](dashboard.md).
- Reasoning style: `WW_THINK_STYLE`. The engine default is `none`, and this installation has used `none` since 2026-12-11. `terse` puts a short bullet-style reasoning instruction in front of the system prompt of thinking requests. Clients opt in per request with `think_style: "terse"` / `thinking.style: "terse"` ([API.md](../API.md#reasoning-style)).
- `GET`/`POST /admin/flags`, `POST /admin/flags/reset`: read and switch runtime flags without a reboot; needs the bearer token ([runtime flags](../CONFIGURATION.md#runtime-flags-endpoint)). On by default. `WW_ADMIN_FLAGS=0` removes the routes (404); `compose.yml` does not pass it, so set it under `environment:` in an extra `-f` override file.
- Which image serves: `docker inspect -f '{{.Config.Image}}' white-whale`.
- With model-cli (this workstation): `model-cli switch white-whale` / `model-cli stop`; details in [workstation](workstation.md).

## Upgrade and rollback

Upgrade:

1. update the checkout;
2. rebuild (`env -u SHELLOPTS bash deploy/build-image.sh source`);
3. `ww down`;
4. wipe the prefix tier ([below](#prefix-tier-and-live-swap));
5. `ww up --no-build -d --wait`.

Rollback: every production image is listed in [CHANGELOG.md](../CHANGELOG.md), and any older tag there is a rollback. `WW_TP2_IMAGE` (or a line in `deploy/.env`) selects the image ([setup](setup.md#pull-a-published-image)); switching images needs the same `ww down` and prefix-tier wipe as an upgrade.

## Prefix tier and live swap

The KV tiers live in `WW_HOST_PREFIX_DIR` (mounted at `/prefix`):

- `<sha256>.kv`: [prefix](glossary.md#prefix-tier) snapshots, restored across boots. The disk tier holds 64 GiB; the least recently written or restored file is evicted first (a restore refreshes the file's mtime).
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

`.cache.lock` and `live/` can stay. The benchmark harness keeps a separate tier per image id instead ([`benchmarks/harness/README.md`](../benchmarks/harness/README.md)).

Tier sizes, capacity and scheduling: [serving guide](serving.md).

## Live dashboard

- In the container: `docker exec -it white-whale white-whale top`. Host build: `white-whale top --base http://127.0.0.1:8001`; standalone crate: `ww-top`.
- Scripts: `white-whale top --json` prints one `/metrics` snapshot and exits 0 when the engine answered.
- Details, flags and keys: [docs/dashboard.md](dashboard.md).
