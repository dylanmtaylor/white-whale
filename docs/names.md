# Names you will see

Container, image, binary, header, path and variable names, including the deprecated aliases kept from the 2026-12-09 rename. Read it when a log, tag or path uses a name you do not recognise. Back to the [README](../README.md).

| Name | Where | Why |
|---|---|---|
| `white-whale` / `white-whale-bench` | Compose service `white-whale` in every compose file; the two container names ([containers and projects](#compose-projects-and-the-legacy-container)) | Renamed 2026-12-09 ([rename note, stage 2](notes/rename-white-whale-2026-12-09.md)); old names in [the same section](#compose-projects-and-the-legacy-container) |
| `DeepSeek V4.1 Flash` | The `model` field clients send (`--served-model-name` in `compose.yml` and `deploy/profiles/tp2-prefill.yml`) | |
| `white-whale:*`, `ds4-flash-rs:*` | Image tags | `white-whale:<short sha>` and `white-whale:latest` are the primary names (`deploy/build-image.sh`). `ds4-flash-rs:ww-env-latest` is a deprecated alias of `white-whale:latest` for one release cycle; older `ds4-flash-rs:*` tags name the images that reports and arm strings measured and are kept |
| `white-whale` (binary, crate), `libwhitewhale.a` | `/usr/local/bin/white-whale` in the image, `target/release/white-whale`, the native library | Renamed from `ds4-flash-rs` / `libds4.a` (stage 3). The image keeps a deprecated `/usr/local/bin/ds4-flash-rs` symlink for one release cycle. The native `ds_*`/`ds4_*` symbols and the `DS4KV004` snapshot magic stay (binary compatibility of stored prefix tiers) |
| `x-ww-*-max-tokens` | Response headers when the output budget is capped ([API.md](../API.md#response-headers)) | The pre-rename `x-ds4-*` twins are sent too for one release cycle |
| `~/.cache/ds4-flash-rs/prefix` | Default prefix tier (`WW_HOST_PREFIX_DIR`) | Kept as the default for one release cycle because existing tiers live there ([migration](#prefix-tier-migration)) |
| `WW_*` | Environment variables | The old `DS4_` prefix still works as a deprecated alias; each legacy name used logs one boot line (`env: <legacy name> is deprecated, use <WW_ name>`) |
| `White Whale` | The `engine` field of `/metrics` | |

## Compose projects and the legacy container

| Container | Started by | Note |
|---|---|---|
| `white-whale` | This repo's `compose.yml` (`tools/ww up`; `tools/ww logs`) | Production |
| `white-whale-bench` | The benchmark harness's engine (`benchmarks/harness/override.yml`) | Never mistaken for production |

- Before the rename: `dsv41-flash-exl3` (this repo and the harness, the vLLM recipe's name) and `dsv41-flash-rust` (the workstation's production container).
- `compose.yml` sets compose project `models`, service `white-whale`. Any wrapper around it (`tools/ww`, the workstation's rotation tool, see [workstation](workstation.md)) addresses the same container.
- The harness runs as its own project `white-whale-bench` (`docker compose -p white-whale-bench ...`) and never touches it.
- A production container still named `dsv41-flash-rust` is recognised by `tools/ww` (`up` replaces it) and the harness for one release cycle.

## Prefix tier migration

- Migrate with `mv ~/.cache/ds4-flash-rs/prefix ~/.cache/white-whale/prefix` while the server is down; move only the `prefix` subdirectory.
- Then set `WW_HOST_PREFIX_DIR`.
- The boot line `prefix tier: ...` shows what was mounted.
