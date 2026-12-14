<!-- status: record
conclusion: MERGE-with-fixes. Review of fix/api-request-semantics (671bd0d1: API review M2, M3, M4, M5 docs; ops review M12), merged with main 858f94e8 on review/api-semantics-fixes. Four defects fixed there: a stop inside the calls marker after its blank line (" ", "<", "calls") broke tool calls when the decoder split the marker (F3, found by a new chunk-boundary differential test); a stop held back at the output limit gave Responses `incomplete` while OpenAI said `stop` (F1); 1,024 idle kept-alive clients held every connection slot for the 600 s idle timeout, and the cap check was full one connection early (F5); stops did not apply to a malformed call returned as text (F2). Identity without stops holds (committed wire fixtures, legacy shapes). Cargo 835 + 6 + 14, Python 428 OK. GPU gates listed, not run (CPU-only review).
link: code-review-api-2026-12-13.md
-->
# Review: API request semantics (`fix/api-request-semantics`), 2026-12-13

Independent CPU-only review of the fixes for [API review](code-review-api-2026-12-13.md) M2, M3, M4 and M5 and
[ops review](code-review-ops-2026-12-13.md) M12, for whoever merges the branch or runs its GPU gate.

## 1. Verdict and branches

**MERGE-with-fixes:** merge `review/api-semantics-fixes`, not the feature branch alone.

| Item | Value |
|---|---|
| Reviewed | `fix/api-request-semantics` at 671bd0d1 (on main beed8edf) |
| Fixes branch | `review/api-semantics-fixes`: merge of main 858f94e8 (4da65753), fixes 81162dbd, this note, merge of main a37713b7 (0e290fc5) |
| Conflicts | `CONFIGURATION.md` (regenerated), `code-review-ops-2026-12-13.md` (both appended sections kept, main's first) |

The design is sound: stops search only the answer, a calls block that does not parse becomes text, and the new
connection layer never cuts a request in flight. The defects are in the hold-back edge cases and the cap.

## 2. Findings, ranked

| Id | Severity | Finding | Status |
|---|---|---|---|
| F3 | Medium | A stop inside the calls marker after its blank line breaks the tool call when the marker arrives in pieces | Fixed |
| F1 | Medium | A stop held back at the output limit: wires disagree on the finish reason | Fixed |
| F5 | Medium | Idle kept-alive clients can hold every connection slot for 600 s; the cap check is one connection early | Fixed |
| F2 | Low | Stops do not apply to a malformed calls block returned as answer text | Fixed |
| F4 | Low | Two stops at one position: the reported stop depended on how the text was split | Fixed (tie); rest recorded |
| F6 | Low | Bytes of a pipelined next request read during a request do not start the header clock | Recorded |
| F7 | Low | API.md: Anthropic `stop_reason` with an earlier parsed call; stop spelling precedence | Fixed (docs) |
| F8 | Info | No CHANGELOG text for the client-visible changes | Text in §5 for the promotion entry |

### F3: stop inside the calls marker (`src/chat.rs` `Parser::push`)

- **Failing input:** tools offered, `stop: [" "]` (also `"<"`, `"calls"`), the decoder yields `"Hi"`, `"\n\n"`,
  `"<｜DSML｜"`, `" calls"`, `">..."`.
- **Feature branch:** answer `"Hi\n\n<｜DSML｜"`, stop `" "` fired, the call is lost. With `"<"` the blank line before
  the call is sent as text.
- **Cause:** a held stop split the buffer at the stop's start, so the text before it (the marker's blank line and
  `<｜DSML｜`) was sent and the marker could no longer match.
- **Fix:** the hold keeps everything from the possible marker's start: `split = min(stop index, len - pending)`.
- **Found by** `chat::tests::stop_and_tool_parsing_do_not_depend_on_chunk_boundaries` (400 generated outputs, fed
  whole, per character and in random pieces; case 25 failed before the fix).

### F1: held stop at the output limit (`src/api.rs` `Active::consume`)

- **Failing input:** tools offered, `stop: ["\n\n"]`, the output reaches `max_tokens` right after a blank line.
- **Feature branch:** the final push fires the held stop, but `length` was computed before it. OpenAI `stop`,
  Anthropic `stop_sequence`, Responses `incomplete` with `max_output_tokens`.
- **Fix:** `length` is computed after the final push. Every wire reports the stop
  (`a_stop_held_back_at_the_output_limit_ends_the_answer_on_every_wire`, stream and non-stream).
- At end of sequence (EOS) the branch was already consistent: the stop fires and `length` is false.

### F5: connection cap (`src/api/http_server.rs`)

- **Failing input:** 1,024 clients each send one `GET /health` (no key needed for a response) and keep the connection
  open. Every slot is held for the 600 s idle timeout; LiteLLM and monitoring wait in the accept queue.
- **Off by one:** the accept loop holds one permit while it waits, so `available_permits() == 0` already at 1,023
  connections; the cap warning fired then.
- **Fix:**
  - while every slot is taken, a kept-alive connection with no request in flight is shut down gracefully at its
    next deadline check (within ~1 s; a request arriving meanwhile is still served);
  - new counter `/metrics` `http.closed_idle_at_cap`;
  - the cap check counts this server's open connections; the warning fires when the last slot is taken;
  - the open-connection gauge is a guard, so a panicking handler no longer leaks it.
- **Tests:** `connections_over_the_cap_wait_to_be_accepted` (rewritten: the slot holder is in flight, then yields
  after its response), `idle_connections_below_the_cap_stay_open`, `expired(..., full)` cases.
- **Residual, not fixed:** in-flight requests still hold slots (a stalled body up to the idle timeout on an open
  server; with a key, auth answers 401 before the body is read). Header slow-loris costs an attacker a reconnect
  every 30 s per slot. Per-client limits belong in a proxy.

### F2: stops in a malformed call returned as text

- **Failing input:** `stop: ["Paris"]`, the model writes a calls block whose JSON value `{Paris` does not parse.
- **Feature branch:** the whole raw block, `Paris` included, is the answer; the stop never fires.
- **Fix:** the raw text ends before the first stop match and the output stops there
  (`a_stop_inside_a_malformed_tool_call_ends_the_answer_on_every_wire`).
- A stop that begins in answer text already sent and ends inside the block cannot be taken back (documented).

### F4: stop ties and token boundaries

- Two stops at one position (`["abc", "ab"]`, text `"xabc"`): a whole push reported `abc` (list order), a split
  push `ab`. Now the shorter wins in both.
- **Recorded, not fixed:** a longer stop that starts earlier against a shorter one that completes first
  (`["xabc", "ab"]`) still depends on the token boundaries. Stream and non-stream share one path, so both wires
  agree; vLLM behaves the same way.

### F6: pipelined bytes (Low, recorded)

- `Conn::read` starts the header clock only when no request is in flight. A next request whose first bytes hyper
  reads during the current one gets the idle timeout (600 s) instead of the header timeout (30 s).

## 3. Checked and sound

| Area | Result |
|---|---|
| Identity without stops | `stop` is `None`, so no hold and the old control path; `committed_api_fixtures_match_fresh_captures` and the legacy shapes pass; fixture-mode `tools/api_conformance.py` 10/10 |
| Stream = non-stream | Both use `Active::consume` and `Parser`; only `Output` rendering differs; the semantics tests check both |
| Reasoning | Never searched; returned complete; a thinking-only answer with a stop ends `end_turn` |
| UTF-8 | `partial_marker_len` cuts at char boundaries; the differential test uses `é` and `日本` |
| Stop values | Empty strings 400 (`prepare`); whitespace stops allowed (the F3 trigger) |
| M3 streaming | A call is sent only after its block parses, whole; no `tool_calls` delta is ever abandoned |
| M3 classes | Bad JSON value, unbalanced tag, duplicate parameter, nested opener, opener then prose: text. An unknown tool name is not malformed: returned as a call, as on main. Arguments are always an object |
| M3 length | A block cut by `max_tokens` is dropped, finish `length`, as on main. Right call: half a DSML block is markup, not an answer |
| M3 usage | Every generated token is counted before parsing; the raw text's tokens are completion tokens |
| M4 HTTP/2 | Not a regression: axum's default features have `http1` only; the crate never enabled `http2` |
| M4 axum parity | No `ConnectInfo`, no upgrades used; axum set no `TCP_NODELAY` either; graceful shutdown: stop accepting, `graceful_shutdown` per connection, wait for all slots |
| M4 in flight | Starts at the service call (headers parsed), before the body; an 800 ms first byte and a 1 s stream outlive 200 ms timeouts (socket tests) |
| M4 tools | `tools/ww status` and the harness `wait_healthy` open a connection per probe: unaffected |
| M12 | Fields reach the same `prepare`: `n > 1` is 400 on every wire; `seed` u64; `reasoning.effort` beats `reasoning_effort`, `text.format` beats `response_format`, `stop_sequences` beats `stop` |
| Conventions | `env_registry` has the three names; boot-only reasons in `tools/configuration.toml`; compose pass-through; `CONFIGURATION.md` regenerated; no pre-rename literals, no keys in the diff |

Red on main (read from the old parser, run on a worktree of main 858f94e8): both checks of
`main_regressions_stop_in_reasoning_and_malformed_call_error` fail there (a stop cut the reasoning; `push` returned
the DSML error that became a 500) and pass on the branch.

## 4. Tests

| Suite | Result (fixes branch, 2026-12-13) |
|---|---|
| Engine `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (`tools/ww_build.sh`) | 835 passed, 130 ignored; 6; 14 (after the merge of main a37713b7; 830 before it) |
| Python `unittest discover -s tests` | 428 OK, 5 skipped |
| `tools/api_conformance.py` (fixtures) | 10 passed |
| Docs | `check_links`, `check_names`, `gen_configuration --check`, `gen_notes_index --check` clean |

New tests: the chunk-boundary differential, the hold-back details, the red-on-main pair, two wire tests (F1, F2), the
below-cap keep-alive test and the rewritten cap test.

## 5. Client-visible changes (for the promotion's CHANGELOG entry)

- A stop sequence ends only the answer; the reasoning is returned complete and stops inside tool calls are ignored.
- A malformed or unterminated tool call answers 200 with the raw text (finish `stop` / `end_turn`) instead of 500;
  `/metrics` `tool_call_parse_failures`.
- Responses requests honour and validate `seed`, `stop`, `n`, `chat_template_kwargs`, `reasoning_effort`,
  `thinking`, `response_format` (invalid values: 400).
- HTTP: 30 s header and 600 s idle deadlines, 1,024 connections, idle connections yield at the cap; `/metrics`
  `http`.

## 6. GPU gates (one production boot of the fixes branch image)

Not run by this review (CPU only).

1. **G-0:** prime = `PRIME_REF`, coding prime = `A1_TURN1`, C1 3/3, planning `c72046787758` (turn steps on), `plan1`.
   The parser changes touch only text with stop sequences or malformed calls, so every hash must hold.
2. **Conformance:** `uv run --no-project --with openai --with anthropic python tools/api_conformance.py --base http://127.0.0.1:8001`.
3. **Streamed stop:** one streamed request per wire (`/v1/chat/completions`, `/chat/completions` with a DeepSeek
   alias, `/v1/messages`, `/v1/responses`) with thinking on, tools offered and `stop: ["\n\n"]`: the reasoning is
   complete, no streamed text contains `"\n\n"`, the finish reason is the stop's.
4. **Tool call per wire:** the same four routes with the `get_weather` prompt and `stop: [" ", "<"]`: the call parses
   (F3), `tool_call_parse_failures` unchanged.
5. **`/metrics` `http`:** present; `connections_open` returns to the idle level after the run.

## 7. GPU gates run (appended 2026-12-13, [session AD](../../benchmarks/reports/session-ad-20261213.md))

| Gate (§6) | Result |
|---|---|
| 1 G-0 | pass |
| 2 conformance (live) | 9 passed, 0 failed |
| 3 streamed stop `["\n\n"]`, thinking on, tools offered | pass on the four routes: no streamed text contains the stop, the reasoning is returned, finish `stop` / `stop` / `stop_sequence` / `completed` |
| 4 tool call, `stop: [" ", "<"]` | pass on the four routes: the call parses; `tool_call_parse_failures` 0 → 0 |
| 5 `/metrics` `http` | present; `connections_open` back to the idle level; a stalled reader closed by the 60 s write deadline (`closed_write_stalled` 0 → 1) |
