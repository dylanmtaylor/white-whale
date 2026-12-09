# Direct-API merge: GPU validation and production switch (2026-12-09)

GPU session for the `feature/direct-api` merge (engine `main` efaf4ca, ~/llm `main` 85cff7b), following the
[GPU validation plan in API.md](../../API.md#gpu-validation-plan-live-server-tiny-requests). Run 02:33-03:15 PST on
host GPUs 1,2 (GPU 0 untouched). Evidence stayed under `/tmp/api-validation/` on the workstation (not committed);
paths below are relative to it.

**Verdict: pass. Production now runs `ds4-flash-rs:ww-env-latest` = `ds4-flash-rs:api-efaf4ca`.** Greedy outputs are
bit-identical to r82 (prime, C6, C1, 25k, 100k needle). Every harness worked against the engine directly: Claude Code,
Codex, Pi, omp, opencode, plus the OpenAI SDK used DeepSeek-style. The LiteLLM routes are unchanged. Xid 519 -> 519.
The one failing check is a bug in `tools/api_conformance.py` itself, not in the server (see Findings).

## Image

| Tag(s) | Image id | Build |
|---|---|---|
| `ds4-flash-rs:api-efaf4ca`, `ds4-flash-rs:ww-env-latest`, `white-whale:api-efaf4ca`, `white-whale:latest` | `sha256:0c140ff3aab0a70b799d29ca2fbc7171581fdbf0ec73afaf3bc2707ea6a73710` | `WW_FLASHINFER_DIR=/tmp/flashinfer-946200de deploy/build-image.sh host ds4-flash-rs:api-efaf4ca` from a clean `git worktree add /tmp/ww-main-api origin/main` (cargo 87 s, `build.log`) |
| rollback: `ds4-flash-rs:ww-env-6c3a5e2`, `white-whale:ww-env-6c3a5e2` | `sha256:76a59a15c861...3c29` | unchanged |

Labels: `io.whitewhale.env-prefix=WW_`, `org.opencontainers.image.revision=efaf4cadf234...`. The build used an
explicit tag, so `ww-env-latest` was moved only after validation (step 4). `ds4-flash-rs:latest` (r82) was not touched.

## Identity (step 2)

`WW_IMAGE=ds4-flash-rs:api-efaf4ca STOP_PRODUCTION=1 PRIME=cold PHASES=c6,c1,25k,needle warm_bracket.sh C C`
(`identity/`; production stopped and restored on the old image by the trap).

| | C1 | C2 | ww-env validation (= r82) |
|---|---|---|---|
| prime (six 404k), cold | ok, digest `50f2bb3e38a0` | - | `50f2bb3e38a0` |
| C6 404k (18 rows) | ok, `998fc871fe10` | ok, `998fc871fe10` | `998fc871fe10` |
| C1 404k (3 rows) | ok, `8dfdab7eb628` | ok, `8dfdab7eb628` | `8dfdab7eb628` |
| 25k (2 x 6) | ok, `83501200f849` | ok, `83501200f849` | `83501200f849` |
| 100k needle | ok, `bca8b3906203` | ok, `bca8b3906203` | `bca8b3906203` |

"ok" means the harness identity gate matched the frozen references. Digests come from the previous report's `scripts/hsum.py`.

These timings are a sanity check, not a gate. C1 step 18.72 / 18.67 ms, C6 forward 37.52 / 37.78 ms, C6 step 42.87 / 42.71 ms,
25k 749.0 / 745.4 tok/s, cold prime 189.2 s, boot 84 s. The control spread was 0.27 % / 0.7 % / 0.48 %. All values are within noise of
ww-env-6c3a5e2 (18.57 / 37.10 / 750.6).

## API smoke on the new image (step 3)

Boots used `lib.sh server_up WW_DEFAULT_MAX_TOKENS=65536` with `production.env`, port 8001 (`scripts/boot.sh`).

| Check | Result | Evidence |
|---|---|---|
| a. `api_conformance.py --base http://127.0.0.1:8001` (keyed) | 7 ok, 2 FAIL caused by the tool (Findings 1). The same two shapes were re-run by hand and pass: chat `finish_reason=stop`, usage sums, `cached_tokens=256`; Anthropic stream `message_start`...`message_stop`. A forced tool call works on both wires: `get_weather {"city":"Paris"}`, `stop_reason=tool_use` | `conformance-keyed.log`, `conformance-recheck.log` |
| b. Open boot (`WW_ENV_FILE` empty, no key in env) | Boot lines `api key: none (open server)`, `warning: OPEN SERVER on 0.0.0.0:8001: ...`, `admin flags: disabled`. No header needed: `/v1/models` 200, `/models` 200, `/metrics` 200, chat 200. A bogus bearer is ignored (200). `/admin/flags` GET and `/reset` POST 404 (JSON). Conformance gives the same 7/2 | `open-boot.log`, `smoke-open.server.log` |
| b. Open boot + `WW_ADMIN_FLAGS=1` | `admin flags: enabled (OPEN SERVER, explicit WW_ADMIN_FLAGS=1)`; `/admin/flags` 200 (26 flags); reset 200 | `open-boot.log`, `smoke-open-admin.server.log` |
| b. Keyed boot | `serving "DeepSeek V4.1 Flash" (aliases: deepseek-flash, deepseek-v4-flash, deepseek-chat, deepseek-reasoner) on 0.0.0.0:8001 (engine: White Whale; api key: required)`; no header gives 401 | `smoke-keyed.server.log` |
| c. Claude Code 2.1.296 direct (`ANTHROPIC_BASE_URL=http://127.0.0.1:8001`, all model vars `deepseek-flash`, `claude -p`) | pong: `pong`, 3 s. tool: Write + Read in 3 turns, `hello.txt` = `hi`, 5 s. image: a 32x32 PNG through Read. The placeholder path gave no 400; the model decoded the pixels with a script ("solid red"), 5 turns. Later requests read 36,864 / 61,440 cached tokens. Client-side note `[claude-code:unrecognized_model]` only | `claude/*.json` |
| d. Codex 0.173.0 direct (scratch `CODEX_HOME`, `wire_api="responses"`, `web_search="disabled"`, model `deepseek-flash`) | pong 2 s. Tool: file created, `cat hello.txt` = `hi`, 3 s. A logging proxy shows every request carries the `namespace` tool `multi_agent_v1` (`close_agent, resume_agent, send_input, spawn_agent, wait_agent`) next to 7 function tools. The second request replays `reasoning`, `function_call`, `function_call_output`, and the answer completes | `codex/*.jsonl`, `codex/proxy-requests.jsonl` |
| e. Pi 1.4.0 `model-cli pi --direct white-whale` + `-p` | pong; tool (bash `cat`) prints `hi` | `pi/` |
| e. omp 19.4.9 `model-cli omp --direct white-whale` + `-p` | pong; tool prints `hi`. The aws-mcp and hillclimb MCP warnings come from the user config and are unrelated | `omp/` |
| e. opencode 1.18.18 (scratch `OPENCODE_CONFIG`, `@ai-sdk/openai-compatible`, base `http://127.0.0.1:8001/v1/`) | `opencode run -m whitewhale/deepseek-flash` returns `pong` in 5 s | `opencode/` |
| f. OpenAI SDK, DeepSeek style (`base_url=http://127.0.0.1:8001`, `/chat/completions`) | `deepseek-reasoner` streaming: 19 `reasoning_content` deltas, answer `51`. Usage has `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` and `reasoning_tokens=20`. `deepseek-chat`: `pong`, `reasoning_content` null, `reasoning_tokens=0`. `deepseek-chat` + `chat_template_kwargs.thinking=true`: 38 chars of reasoning. `/models` lists 5 ids | `deepseek-sdk.log` |
| g. Errors and ids | Unknown model gives 404 on all three wires. OpenAI and Responses return `code: model_not_found`; Anthropic returns `not_found_error`. All carry `request-id` = `x-request-id`. `/v1/models` = canonical + 4 aliases; `/models/deepseek-flash` 200; `/anthropic/v1/models/nope` 404. Every response echoes the requested id | `errors.log` |

## Production switch and LiteLLM (step 4)

Steps: `model-cli stop`, then `docker tag ds4-flash-rs:api-efaf4ca ds4-flash-rs:ww-env-latest` (plus the `white-whale:`
tags above), then `model-cli switch white-whale`. The container became healthy and runs image `0c140ff3aab0`. It has 0 `DS4_` env
names and 0 deprecation lines. `WW_DEFAULT_MAX_TOKENS=65536` and `WW_MODEL_ID=DeepSeek V4.1 Flash` are set.

| Check (through :4000, LiteLLM master key) | Result |
|---|---|
| `anthropic/` route (`DeepSeek V4.1 Flash (Rust TP2)`), `thinking: enabled` | `thinking` + `text` blocks (`144`), `end_turn`; the streaming answer has `ping`, `thinking_delta` and `text_delta` events |
| `openai/` and `deepseek/` routes | answers `56` with `reasoning_content` |
| `openai/` route without `max_tokens` | A 469,053-token prompt gives `llm_provider-x-ds4-default-max-tokens: 65536` and `llm_provider-x-ds4-effective-max-tokens: 55235` (= window room); answer `pong`. Short prompts get no header, because the header is only sent when the window caps the budget |
| Claude Code WebSearch via `eval $(model-cli claude)` | `claude -p` answered "Wednesday, December 9, 2026" with 4 cited sources in 2 turns. The engine reported 0 request errors, so LiteLLM's interception rewrote the server tool |
| `/metrics` | `engine: White Whale`. There is no build or revision field, so the build is identified by the container image id `0c140ff3aab0` and its revision label `efaf4ca` |

## Findings

1. **`tools/api_conformance.py` live mode reports false FAILs.** `Check.scripted(cond, what)` receives an
   already-evaluated condition, so `r.choices[0].message.tool_calls[0]` (chat) and `final.content[2]` (Anthropic
   stream) raise when the live model answers "Say hi in three words." without calling the tool. The fix is to
   pass the condition lazily (a lambda) or guard the index. The server shapes are correct (`conformance-recheck.log`).
2. **The engine logs nothing for successful requests.** There is no line with the wire, model or request id, so harness evidence
   comes from client output and `/metrics` counters. Error lines carry `id=-` rather than the `req_<hex>` id the client
   received (`request error id=- phase=request class=bad_request: The model ...`).
3. `/metrics` has no build or revision field (see the table above).
4. During the Claude Code direct turns (~20k-token prompts) the log showed
   `MoE allocation OOM resource=peer-staging device=1 ... recovery=retry` twice. Both were followed by
   `scratch recovery ... evicted 0 slots` and the requests succeeded. The existing retry path handled them, and there was no error.
5. LiteLLM logged one `redis_cache.py ... FakeAnthropicMessagesStreamIterator is not JSON serializable` on the
   WebSearch request. This is LiteLLM's response cache failing on its web-search interception stream; the request succeeded.

Xid: 519 before, 519 after the identity bracket, 519 after the three API boots and the switch.
