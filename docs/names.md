# Names you will see

Container, image, binary, header, path and variable names, and the history of the 2026-12-09 rename. Read it when a log, tag or path uses a name you do not recognise. Back to the [README](../README.md).

| Name | Where | Note |
|---|---|---|
| `white-whale` / `white-whale-bench` | Compose service `white-whale` in every compose file; the two container names ([containers and projects](#compose-projects-and-containers)) | |
| `DeepSeek V4.1 Flash` | The `model` field clients send (`--served-model-name` in `compose.yml` and `deploy/profiles/tp2-prefill.yml`) | |
| `white-whale:*` | Image tags | `white-whale:<short sha>` and `white-whale:latest` (`deploy/build-image.sh`) |
| `ds4-flash-rs:*` | Historical image tags | Name the images that reports and arm strings measured; kept, never moved |
| `white-whale` (binary, crate), `libwhitewhale.a` | `/usr/local/bin/white-whale` in the image, `target/release/white-whale`, the native library | The native `ds_*`/`ds4_*` symbols and the `DS4KV004` snapshot magic stay (binary compatibility of stored prefix tiers) |
| `x-ww-*-max-tokens` | Response headers when the output budget is capped ([API.md](../API.md#response-headers)) | |
| `~/.cache/white-whale/prefix` | Default prefix tier (`WW_HOST_PREFIX_DIR`) | |
| `WW_*` | Environment variables | The only names read |
| `White Whale` | The `engine` field of `/metrics` | |

## Compose projects and containers

| Container | Started by | Note |
|---|---|---|
| `white-whale` | This repo's `compose.yml` (`tools/ww up`; `tools/ww logs`) | Production |
| `white-whale-bench` | The benchmark harness's engine (`benchmarks/harness/override.yml`) | Never mistaken for production |

- `compose.yml` sets compose project `models`, service `white-whale`. Any wrapper around it (`tools/ww`, the workstation's rotation tool, see [workstation](workstation.md)) addresses the same container.
- The harness runs as its own project `white-whale-bench` (`docker compose -p white-whale-bench ...`) and never touches it.

## Rename history

The engine was renamed from `ds4-flash-rs` to White Whale on 2026-12-09 ([rename note](notes/rename-white-whale-2026-12-09.md)). Every alias it kept was retired on 2026-12-15: only this workstation had used the old names.

| Old name | New name | Renamed | Alias until 2026-12-15 |
|---|---|---|---|
| `DS4_*` environment variables | `WW_*` | Stage 1b | `DS4_X` read when `WW_X` was unset. Now not read: the boot reports it as an unknown name (fatal with `WW_STRICT_ENV=1`); `/admin/flags` and the harness refuse it. Convert old files with `tools/env_rename.py` |
| Image `ds4-flash-rs:ww-env-latest` | `white-whale:latest` | Stage 2 | Moved with `white-whale:latest`; `deploy/tag-alias.sh` removed |
| Containers `dsv41-flash-exl3`, `dsv41-flash-rust` | `white-whale`, `white-whale-bench` | Stage 2 | `dsv41-flash-rust` counted as production by `tools/ww` and the harness |
| Binary and crate `ds4-flash-rs`, library `libds4.a` | `white-whale`, `libwhitewhale.a` | Stage 3 | Image symlink `/usr/local/bin/ds4-flash-rs` |
| Headers `x-ds4-*-max-tokens` | `x-ww-*-max-tokens` | Stage 3 | Sent beside the new names |
| Prefix tier `~/.cache/ds4-flash-rs/prefix` | `~/.cache/white-whale/prefix` | 2026-12-15 | Was the default; production already mounted the new path |

A host with a tier at the old path: move it while the server is down (`mv ~/.cache/ds4-flash-rs/prefix ~/.cache/white-whale/prefix`), or set `WW_HOST_PREFIX_DIR`. The boot line `prefix tier: ...` shows what was mounted.
