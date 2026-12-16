# Operate

Day-to-day operation of a running White Whale, for whoever runs the server: stop, logs, health and metrics, runtime flags, upgrade and rollback, and the on-disk KV tiers. Summary: [README, Operate](../README.md#operate).

## Commands

`tools/ww` wraps Docker Compose and the HTTP API. It needs only Python 3 and its standard library, and runs from anywhere: it finds the checkout from its own path.

- **Setup variables:** read as Compose does: the shell, then the env files, then the compose default.
- **Env files:** `deploy/.env`, plus the file its `WW_ENV_FILE` line names (that file wins), or only `$WW_ENV_FILE` when the shell sets it.
- **Names:** container and project names come from `compose.yml` (`white-whale`, `models`).

| Command | What it runs |
|---|---|
| `ww up [--profile tp2\|base] [-f FILE]... [--no-wait] [--timeout S] [--force]` | `docker compose -p models --env-file ... -f compose.yml -f deploy/profiles/tp2-prefill.yml up --no-build -d --wait`, then `GET /health`. Checks and extras: [`ww up`](#ww-up) |
| `ww down [--timeout S]` | `docker compose ... down --timeout 240` (graceful; up to 4 min for in-flight requests) |
| `ww status [--json]` | `docker inspect` (state, image, health), `GET /health`, `GET /v1/models` with the key; prints the `/health` state (`starting` with its phase, `down` with the reason) and where the image pin comes from (`pin`); exit 1 unless `/health` answers 200 |
| `ww logs [-f] [--tail N]` | `docker logs [-f] [--tail N] white-whale` |
| `ww env [--json]` | Prints the resolved setup variables (`WW_PORT`, `WW_GPUS`, `WW_MODEL_DIR`, `WW_HOST_PREFIX_DIR`, `WW_TP2_IMAGE`, ...) with their source, the env files and where the key comes from (never the key) |
| `ww client claude\|codex\|pi\|omp\|opencode [--base URL] [--model ID] [--json]` | Prints a launch line against the direct API ([API.md, Client recipes](../API.md#client-recipes)): `eval "$(tools/ww client claude)"`<br>Model: `deepseek-flash` when accepted, else `WW_MODEL_ID`; key: `WW_API_KEY` (any placeholder for an open server)<br>Pi and omp get a launch-scoped provider extension, opencode a config file, in `$XDG_CACHE_HOME/white-whale/` |
| `ww top [ARGS...]` | `white-whale top` on the host when the binary is on `PATH`, else `docker exec -it white-whale white-whale top` (needs an image with the `top` subcommand); the standalone dashboard is [`ww-top`](dashboard.md) |
| `ww switch-image TAG` | Pins `WW_TP2_IMAGE=TAG` in the pin file and records the previous pin in a `# ww: previous WW_TP2_IMAGE=...` line ([Image selection](#image-selection)); `TAG` = `latest` removes the pin |
| `ww unpin` | Same as `ww switch-image latest`: production follows `white-whale:latest` |
| `ww rollback [--dry-run]` | Pins the image production ran before; its source depends on the state: [`ww rollback`](#ww-rollback) |

### `ww up`

Besides the Compose call, `ww up`:

- refuses when the image is missing;
- creates the prefix directory for `WW_RUN_UID`/`WW_RUN_GID`: a chown when run as root, else a warning when they cannot write it;
- adds `deploy/bundled-cuda.env` for a self-contained image (`--bundled-cuda` / `--host-cuda` override).

`--profile base` runs `compose.yml` alone.

`ww up` never starts production beside another GPU job (since 2026-12-14, [ops review pass 8, W4](notes/code-review-ops-pass8-2026-12-13.md#w4-toolsww-up-starts-production-beside-a-running-harness-engine)):

- it refuses with exit 75 while the harness engine `white-whale-bench` runs, naming it and `docker compose -p white-whale-bench down`;
- it holds the [GPU job lock](../benchmarks/harness/README.md#gpu-job-lock) for the compose call. The lock is taken without waiting, by the harness's reentrant rule, so a harness restore proceeds. Held by another job: exit 75 with the holders. A lock file that does not exist is not created;
- `--force` skips both checks.

### `ww rollback`

`ww rollback` pins the image production ran before. It uses one source per state and names the source it used:

| State | Source |
|---|---|
| Pinned | The pin file's last `# ww: previous` line |
| Following `white-whale:latest` | The image the docker tag `white-whale:previous` names: what production ran before the last move of `latest` ([Upgrade and rollback](#upgrade-and-rollback)) |
| Otherwise | The [CHANGELOG.md](../CHANGELOG.md) entry after the current one |

A `white-whale:previous` equal to `latest` (a rebuild that changed nothing) is ignored with a note.

### Without tools/ww

The published image runs from `deploy/compose.published.yml` with plain Docker Compose ([Setup, Run the published image](setup.md#run-the-published-image)). `C` stands for `docker compose -f deploy/compose.published.yml`; Compose reads `deploy/.env`, the `.env` beside the file.

| `ww` command | Plain Compose |
|---|---|
| `ww up` | Once: create the prefix directory ([Setup, step 5](setup.md#5-create-the-prefix-tier-directory)). Then `C up -d --wait` |
| `ww down` | `C down` (graceful; the 4 min `stop_grace_period`) |
| `ww logs [-f]` | `docker logs [-f] white-whale`, or `C logs [-f]` |
| `ww status` | `C ps` (state, image, health), then `curl -s http://127.0.0.1:8001/health`, and `GET /v1/models` with the bearer token |
| `ww switch-image TAG` | Set `WW_VERSION=<version>` in `deploy/.env`, then `C up -d`: Compose recreates the container on the new image |
| `ww rollback` | The same with an older version ([CHANGELOG.md](../CHANGELOG.md)) |
| `ww top` | `docker exec -it white-whale white-whale top` |

What `ww up` does beyond the Compose call ([`ww up`](#ww-up)), and the plain-Compose counterpart:

- **Missing image:** `ww up` refuses; Compose pulls the published image.
- **Prefix directory:** `ww up` creates it (mode 700); with plain Compose it is the one-line pre-step above.
- **`deploy/bundled-cuda.env`:** its two values are the defaults in the published file.
- **Harness engine, GPU job lock:** these checks protect the benchmark workstation and its harness; a host without them needs no counterpart.

### Further operations

- `GET /health` answers 200 once the engine serves ([API.md, Health](../API.md#health)). No key is needed; the Compose healthcheck uses it.
  - 503 `starting` while the engine loads, with the boot `progress` (percent) and `step`; the log prints a `boot: N%`
    line per 5 % ([API.md, Boot progress](../API.md#boot-progress)).
  - 503 `down` with the reason after a fault. The process then exits after `WW_FAULT_EXIT_SECONDS` and the restart policy restarts it.
- `GET /metrics`: JSON engine counters (prefix tiers, runtime flags, the `engine` name); needs the bearer token. Live view: [`ww-top`](dashboard.md).
- Reasoning style: `WW_THINK_STYLE`. The engine default is `none`, and this installation has used `none` since 2026-12-11. `terse` puts a short bullet-style reasoning instruction in front of the system prompt of thinking requests. Clients opt in per request with `think_style: "terse"` / `thinking.style: "terse"` ([API.md](../API.md#reasoning-style)).
- `GET`/`POST /admin/flags`, `POST /admin/flags/reset`: read and switch runtime flags without a reboot; needs the bearer token ([runtime flags](../CONFIGURATION.md#runtime-flags-endpoint)).
  - The routes are on by default; `WW_ADMIN_FLAGS=0` removes them (404).
  - `compose.yml` does not pass `WW_ADMIN_FLAGS`, so set it under `environment:` in an extra `-f` override file.
- Which image serves: `tools/ww status`.
- Free VRAM: the target is ≥ 1.4 GiB per GPU in decode phases, met by `WW_MOE_HEADROOM_MIB=1536`. Prompt phases dip
  lower by design and recover without failed allocations
  ([decision](notes/transient-headroom-2026-12-15.md#5-conclusion)).
  - If other work (a desktop) shares the inference GPUs, set `WW_TRANSIENT_FLOOR_MIB=768` (+2.4 % cold 404k prime)
    through `POST /admin/flags` or an extra `-f` override file. Default 0.

## Image selection

Two rules, one condition each (since 2026-12-13, [ops review pass 4, S1 and S2](notes/code-review-ops-pass4-2026-12-13.md#s1-the-latest-rule-still-does-not-fire-when-a-roll-happens)):

| Rule | What it says |
|---|---|
| Tag | `deploy/build-image.sh` moves `white-whale:latest` only with `LATEST=1`. Otherwise the build gets `white-whale:<short sha>` (or its TAG argument) and nothing else. Uncommitted changes or untracked files only print a warning that names them |
| Pin | `WW_TP2_IMAGE` lives in one file, the pin file: the env file `deploy/.env` bridges (`WW_ENV_FILE`) when there is one, else `deploy/.env`. No pin: production runs `white-whale:latest` |

| Goal | Command |
|---|---|
| Roll production to the image a session tested | `LATEST=1 deploy/build-image.sh promote white-whale:<sha>` from the production checkout, then `tools/ww down && tools/ww up` ([`promote`](#promote-and-latest1-builds)) |
| Production follows a new build | `LATEST=1 deploy/build-image.sh host`, then `tools/ww down && tools/ww up`. Not for a roll ([why](#promote-and-latest1-builds)) |
| Pin an image (a build, a release, a rollback target) | `tools/ww switch-image <image>`, then `tools/ww down && tools/ww up` |
| Follow `white-whale:latest` again | `tools/ww switch-image latest` (or `tools/ww unpin`) |
| See where the image comes from | `tools/ww status` (line `pin`), `tools/ww env` (`image pin`) |

### Promote and `LATEST=1` builds

- `promote` is a retag of the existing image; nothing is built.
  - It prints the image's revision label.
  - It tags the image production runs `white-whale:previous`, for `tools/ww rollback`.
  - It warns when a pin is active, and when run from another checkout or a linked worktree.
- A `LATEST=1` build, once it succeeded, also tags the image production runs `white-whale:previous`, then moves `latest`, like `promote`.
- A `LATEST=1` build is not for a roll: it builds the checkout's HEAD, which no session tested ([ops review pass 5, T2](notes/code-review-ops-pass5-2026-12-13.md#t2-latest1-promotes-a-rebuild-not-the-tested-image)).

### Pin file rules

- `switch-image`, `unpin` and `rollback` rewrite the pin file atomically: temp file and rename, mode and other lines kept, the key never printed.
- They refuse before any change: a read-only or root-owned file, a directory without write access, a missing bridged file.
- With a bridge, `deploy/.env` never carries `WW_TP2_IMAGE`. While it does, `ww up`, `env`, `switch-image`, `unpin` and `rollback` refuse with a one-line fix (delete the line, then `switch-image` to keep a pin); `ww status` shows `CONFLICT`.
- A bridge set in the shell (`WW_ENV_FILE`) makes Compose skip `deploy/.env`: no conflict then.
- A `WW_TP2_IMAGE` exported in the shell overrides the pin file (Compose order); `switch-image` says so.
- `ww up`, `rollback` and the harness restore (`tools/ww up`) all resolve the image from the pin file.

## Upgrade and rollback

This section covers the `tools/ww` path. With `deploy/compose.published.yml`, an upgrade or rollback is a change of `WW_VERSION` ([Without tools/ww](#without-toolsww)).

Upgrade:

1. update the checkout;
2. rebuild with `LATEST=1` (`LATEST=1 env -u SHELLOPTS bash deploy/build-image.sh source`), or pull a release and `tools/ww switch-image TAG` ([Image selection](#image-selection));
3. `tools/ww down`;
4. `tools/ww up`.

A move to a new model pack is more than an upgrade: [Pack migration](pack-migration.md).

Rollback: every production image is listed in [CHANGELOG.md](../CHANGELOG.md), and any older tag there is a rollback.

- `tools/ww rollback` selects the previous image; `--dry-run` prints it. Its sources, in order: [`ww rollback`](#ww-rollback).
- `tools/ww switch-image TAG` selects any other.
- Switching images needs the same `tools/ww down` as an upgrade.
- A rollback to an image older than the prompt-path epoch (2026-12-13) also needs the prefix-tier wipe ([Prefix tier and live swap](#prefix-tier-and-live-swap)).

How `white-whale:previous` works:

- `white-whale:previous` is one host-wide docker tag, moved by every path that moves `white-whale:latest` (since 2026-12-13, [ops review pass 7, V4](notes/code-review-ops-pass7-2026-12-13.md#v4-rollback-loses-its-target-after-a-latest1-build-or-a-worktree-promote)); no file in any checkout records the previous image.
- It names the image production ran before the move: the pinned image when a pin is set, else `latest` (since 2026-12-14, [pass 8, W2](notes/code-review-ops-pass8-2026-12-13.md#w2-white-whaleprevious-follows-latest-not-production)).
- It moves by image id, right before `latest` moves and only after a build succeeded, so a failed build moves no tag ([pass 8, W1](notes/code-review-ops-pass8-2026-12-13.md#w1-keep_previous-records-a-move-that-has-not-happened-yet)).
- `promote` refuses `white-whale:previous` and the moving tags as its source; `tools/ww rollback` is the rollback.
- It is read only while production follows `latest`. After an `unpin` the pin file's history line stays for a later pinned rollback; to go back to that pin instead, `tools/ww switch-image <pin>`.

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
- Under `sudo`, `~` and `$HOME` are the invoking user's home (`SUDO_USER`), not root's. This applies to the `WW_ENV_FILE` line and the tier default.
- `tools/ww up` refuses to start when the bridged env file is missing, because it holds the key and the host's settings (since 2026-12-13, [ops review pass 2, N3](notes/code-review-ops-pass2-2026-12-13.md#n3-sudo-toolsww-up-loses-the-key-and-moves-the-tier)).

The directory is not split per image. A snapshot key (`src/prefix.rs`, `namespace_with`) covers:

- the prompt-path epoch `PROMPT_PATH_EPOCH`, bumped in every change that alters the arithmetic of a prompt chunk ([CONTRIBUTING.md](../CONTRIBUTING.md#prefix-tier-epoch));
- the boot values of every prompt-numerics flag (`PROMPT_NUMERICS_FLAGS`: for example `WW_H_BF16`, `WW_Q_BF16`, `WW_PROMPT_INDEX_V2`, `WW_GPU_ROUTER`; the list and the reasons: [review P1](notes/code-review-prefix-2026-12-13.md#p1-the-namespace-misses-the-engine-build-and-most-prompt-path-flags-high));
- the chunk size and `WW_PREFIX_GRID`;
- the contents of `tokenizer.json`, `config.json` and the safetensors index, and the model pack fingerprint over the last two (since 2026-12-14, `/metrics` `model_pack`);
- each checkpoint shard's size, inode, mtime and ctime (not its contents).

A snapshot written with one checkpoint therefore never restores into another. Epoch 2 (2026-12-14) came with the 1214 pack, so the first boot on it starts cold; to keep a 1017 tier warm for the `1017-pack` image, give each pack its own `WW_HOST_PREFIX_DIR`. Live KV swap images are anonymous files of one process and never cross a restart ([1214 pack note](notes/pack-1214-2026-12-14.md#prefix-tier)).

A snapshot stored under another epoch or other flag values is a miss, not an error: the next boot starts cold for those prompts, and the old files age out of the LRU. The key does not cover the engine build: an image that keeps the epoch keeps the tier (a docs-only roll stays warm).

When to wipe the tier:

- for correctness: no longer after an upgrade or a flag change, only after a rollback to an image older than the epoch (2026-12-13), whose key does not cover the flags;
- for space: whenever the old files should go at once instead of aging out.

Runtime flips of the flags in `RUNTIME_PROMPT_NUMERICS` (`/admin/flags`) are not in the key. On a production tier, change them at boot instead.

To wipe, stop the server first:

```sh
tools/ww down
tools/ww env | grep WW_HOST_PREFIX_DIR    # the tier directory
find "<that directory>" -maxdepth 1 \( -name '*.kv' -o -name '.tmp*' \) -delete
```

Temp files (`.tmp*`) of a disk store interrupted by a kill are also removed at every boot (`/metrics` `prefix_tier.tmp_files_removed`).

`.cache.lock` and `live/` can stay. The benchmark harness keeps a separate tier per image id instead ([`benchmarks/harness/README.md`](../benchmarks/harness/README.md)).

Tier sizes, capacity and scheduling: [serving guide](serving.md).

## Live dashboard

- In the container: `docker exec -it white-whale white-whale top`. Host build: `white-whale top --base http://127.0.0.1:8001`; standalone crate: `ww-top`.
- Scripts: `white-whale top --json` prints one `/metrics` snapshot and exits 0 when the engine answered.
- Details, flags and keys: [docs/dashboard.md](dashboard.md).
