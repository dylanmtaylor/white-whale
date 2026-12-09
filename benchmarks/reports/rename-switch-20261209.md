# White Whale rename, stages 2 and 3: production switch (2026-12-09)

This was the GPU session from the [rename note](../../docs/notes/rename-white-whale-2026-12-09.md#gpu-session-stages-2-and-3-one-production-down-window),
run on engine `main` 013676d and ~/llm `main` d28e7fe, which had already been merged, synced and installed. It ran
03:16-04:05 PST on host GPUs 1,2; GPU 0 was not used. Evidence is under `/tmp/ww-rename-switch/` on the workstation
and is not committed; paths below are relative to it.

**Verdict: pass. Production now runs container `white-whale` on `white-whale:013676d` (= `white-whale:latest` =
`ds4-flash-rs:ww-env-latest`).** The prefix tier now lives at `~/.cache/white-whale/prefix`, and all 503 snapshots were
kept. Greedy outputs are bit-identical to r82. Xid 519 -> 519. The checkout directory rename is still pending; it was
deferred because the agent worktrees under /tmp hang off this checkout.

## Image (step 1)

`git worktree add --detach /tmp/ww-main-rename origin/main` (0 changed files), then
`WW_FLASHINFER_DIR=/tmp/flashinfer-946200de deploy/build-image.sh host white-whale:013676d`. Cargo took 85 s
(`build.log`). The tag was explicit, so no other tag moved during the build.

| Tag(s) after step 3 | Image id |
|---|---|
| `white-whale:013676d`, `white-whale:latest`, `ds4-flash-rs:ww-env-latest` | `sha256:eb3404a99dcb47f38ecc7953158bb763e9940bcf4ccb07e33433f6d021c971b7` |
| rollback: `ds4-flash-rs:api-efaf4ca`, `white-whale:api-efaf4ca` | `sha256:0c140ff3aab0...6a73710` |
| rollback: `ds4-flash-rs:ww-env-6c3a5e2`, `white-whale:ww-env-6c3a5e2` | `sha256:76a59a15c861...3c29` |
| `ds4-flash-rs:latest` (r82, untouched) | `sha256:715d3ba38851...05aa` |

Image metadata: entrypoint `/usr/local/bin/white-whale`. Labels: `io.whitewhale.env-prefix=WW_`, `io.whitewhale.image=white-whale`,
`org.opencontainers.image.revision=013676dbb7c8...`. `docker create` + `docker export | tar t` shows
`usr/local/bin/white-whale` (84.9 MB) and the symlink `usr/local/bin/ds4-flash-rs -> white-whale`. Building did not start a GPU container.

## Identity (step 2)

`WW_IMAGE=white-whale:013676d STOP_PRODUCTION=1 PRIME=cold PHASES=c6,c1,25k,needle warm_bracket.sh C C`, run from
the worktree (`identity/`). The harness ran as `white-whale-bench`. It stopped `dsv41-flash-rust` and, on its first
real run, moved `~/.cache/ds4-warm-bracket` to `~/.cache/white-whale-bracket` once.

| Phase | C1 | C2 | Reference (direct-API validation = r82) |
|---|---|---|---|
| prime (six 404k), cold | ok, `50f2bb3e38a0` | - | `50f2bb3e38a0` |
| prime-coding / prime-25k | ok, `eed032bedf26` / `c0203cd51cd1` | - | same |
| C6 404k (18 rows) | ok, `998fc871fe10` | ok, `998fc871fe10` | `998fc871fe10` |
| C1 404k (3 rows) | ok, `8dfdab7eb628` | ok, `8dfdab7eb628` | `8dfdab7eb628` |
| 25k (2 x 6) | ok, `83501200f849` | ok, `83501200f849` | `83501200f849` |
| 100k needle | ok, `bca8b3906203` | ok, `bca8b3906203` | `bca8b3906203` |

Digests come from `benchmarks/results/agents/ww-env-validation-20261209/scripts/hsum.py`, run over both sessions.

The sanity line is not a gate: C1 step 18.75 / 18.69 ms, C6 forward 37.50 / 37.73 ms, C6 step 42.38 / 42.85 ms, 25k
742.5 / 748.1 tok/s, cold prime 187.2 s, boot 84 s. Control spread was 0.32 % / 0.6 % / 0.75 %. All values are within noise of
api-efaf4ca (18.72 / 37.52 / 749.0).

The harness boot printed the new line `prefix tier: /prefix (0 snapshots, 0 MiB of 65536 MiB disk), ram 6144 MiB`. Zero
is expected because the cold prime uses an emptied scratch tier; the N > 0 check is in step 4. The exit trap ran
`model-cli switch white-whale`, which started container `white-whale` on the API image `0c140ff3aab0` because the tags
had not moved yet. It came up healthy. Xid stayed at 519.

## Down window (step 4)

| Step | Result |
|---|---|
| `model-cli stop` | 9 s; no `white-whale` or `dsv41-flash-rust` container left (`docker ps -a`) |
| tier before | `~/.cache/ds4-flash-rs/prefix`: 503 `.kv` snapshots, 523 entries, 65,505 MiB |
| move | `install -d -m 700 ~/.cache/white-whale && mv ~/.cache/ds4-flash-rs/prefix ~/.cache/white-whale/prefix` (same filesystem); 503 / 523 / 65,505 MiB after. The other entries (`benchmark-vllm-cache*`, `gap-20261126`, `placement-44`, `profiles`, `tool-gap-45`) stay in `~/.cache/ds4-flash-rs/` |
| `~/llm/models/.env` | appended `WW_HOST_PREFIX_DIR=/home/theo/.cache/white-whale/prefix` (gitignored) |
| `go run . sync` | regenerated files byte-identical (no tracked change in ~/llm); compose resolves the path from `models/.env` |
| `model-cli switch white-whale` | `serving` after 81 s; healthy. Container `white-whale`, image id `eb3404a99dcb` (`white-whale:latest`), mount `/home/theo/.cache/white-whale/prefix:/prefix` |
| boot line | `prefix tier: /prefix (503 snapshots, 65229 MiB of 65536 MiB disk), ram 6144 MiB`: the same 503 snapshots |
| env | `WW_*` variables (keys excluded) identical to the previous production container |
| `/metrics` | `engine: White Whale`; `/v1/models` = canonical + 4 aliases |

## Smoke (step 5)

| Check | Result |
|---|---|
| Headers | `/v1/chat/completions` with a 479,994-token prompt and no `max_tokens`: 200, answer `pong`. Response carries `x-ww-effective-max-tokens: 44294` = `x-ds4-effective-max-tokens`, and `x-ww-default-max-tokens: 65536` = `x-ds4-default-max-tokens` (`headers.txt`). Short prompts get no header, by design |
| `tools/api_conformance.py --base http://127.0.0.1:8001` | 7 ok, 2 FAIL. These are the known tool bug, with the same traces as this morning: `openai chat: TypeError: 'NoneType' object is not subscriptable` and `anthropic messages stream: IndexError` (`conformance.log`) |
| Claude Code direct (`ANTHROPIC_BASE_URL=http://127.0.0.1:8001`, model `deepseek-flash`) | `pong`, 1 turn, 6 s |
| Codex direct (`wire_api="responses"`, `deepseek-flash`) | `pong`, 2 s |
| Pi `model-cli pi --direct white-whale` | `pong`, 2 s |
| LiteLLM `anthropic/` route with `thinking: enabled` | `thinking` + `text` (`144`) blocks, `end_turn` |
| `model-cli switch dsv41-flash-rust` | deprecation warning, then "already running"; `StartedAt` unchanged (`11:37:53.67Z`) |
| `model-cli list` | `White Whale` running, `dsv41-flash-rust (alias of white-whale, deprecated)`, no legacy-container note |
| Xid | 519 before and after |

Trap seen during the smoke: the first Codex and Pi runs came from a background shell whose stdin was open but never
written. `codex exec` ("Reading additional input from stdin...") and `pi -p` both waited until their 600 s timeout. The
engine logged no error. With `< /dev/null` both answered in 2 s. Close stdin when a harness runs non-interactively.

## Not done here

- Checkout directory rename (5b of the GPU session): deferred by the coordinator.
- Tooling dry runs (`hang_stacks.sh` with `DRY_RUN=1`, `perf_capture.sh`) and the omp, opencode and DeepSeek-SDK
  harness smokes. Those passed this morning on the same engine code, so only the fast subset was repeated.
