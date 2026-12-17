<!-- status: record
conclusion: MERGE. Review of feature/tool-calls (40bba57a..2de3bc3c on main 19f56e4d): duplicate-parameter merge, parallel_tool_calls false / disable_parallel_tool_use, forced tool_choice by seeding the assistant turn. No High or Medium finding. Every non-forced prompt renders byte-identically (the seed is the only new rendering and needs Required/Named plus a generation prompt); the 12 goldens re-derive from the pack's encoding.py; the seed ends on a token boundary of the canonical tokenization. Six Low findings: a forced call cut by max_tokens returns nothing (undocumented), forced/unknown tool_choice without tools changed from served to 400 (the CHANGELOG reads as if it was always a 400), own-output replay always misses a turn with dropped calls, test gaps, and two by-design notes. Python suite 580 OK (22 skipped).
-->
# Review: tool calls — duplicate parameters, parallel calls, forced tool choice (2026-12-16)

Independent read-only review of `origin/feature/tool-calls` (`40bba57a`, `75b91a40`, `e4fe024a`, `2de3bc3c`),
diffed against `origin/main` (`19f56e4d`). CPU only: no cargo, no GPU, no engine.

**Verdict: MERGE.** No High or Medium finding. The Low findings below are documentation and test follow-ups; none
changes output, crashes, breaks a client or touches cache keys.

## Method

| Check | Result |
|---|---|
| Diff read in full: `src/chat.rs`, `src/api.rs`, `src/api/scheduler.rs`, the three test files, `tools/gen_encoding_goldens.py` | done |
| Goldens re-derived from `/mnt/models/dsv41-flash-1214-exl3/encoding/encoding.py` (segments and engine requests of all 12 cases, the generator's own `CASES`, `load_encoder`, `segments`, `engine_request`) | 12 / 12 match the fixture |
| Seed end against the canonical tokenization (fixture ids) | clean boundary, see below |
| Python suite, `WW_TEST_SANDBOX=1 python3 -m unittest discover -s tests -p 'test_*.py'` | 580 tests OK, 22 skipped; sandbox blocked-command log empty |
| `cargo test` | not run (instruction: another build on the machine) |

## Claims verified

### 1. Identical repeated DSML parameter

- `parse_invoke` (`src/chat.rs:1193`): a repeat is accepted only when the `string` flag is the same and the value is
  equal. `"true"`: byte-equal text. `"false"`: equal `serde_json::Value` after parsing.
- A different value or flag fails the invoke, so the whole block is text, as before (`malformed_block`, `:1298`).
- Errors name the invoke: `parse_calls` (`:1237`) wraps them as `invoke N (name)`.
- `tool_call_duplicate_params_merged` is added only when the whole block parsed (`:1254`).
- Nothing new is accepted besides the identical repeat. Header, flag and terminator parsing are unchanged, so
  arguments cannot be split differently. Comparison details: L5.

### 2. Parallel calls

- Several invokes in one block were already returned as separate calls on all wires. The new
  `src/api/tool_call_tests.rs` cases cover OpenAI, the DeepSeek route, Anthropic and Responses, streamed and not.
  Ids are distinct and OpenAI `index` runs 0, 1, 2.
- `three_parallel_calls_*` goldens: re-derived from the reference (above), and checked in Rust on the OpenAI,
  Anthropic and Responses shapes.
- `ToolRules::single_call` (`:1123`, read by `tool_rules`, `:1150`) keeps the first call of the answer. It drops
  every later call, in the same block or a later one, before any event is emitted (`Parser::push`, `:1403`).
  - Streamed tool-call indices therefore stay contiguous, and `finish_reason` stays `tool_calls` / `tool_use`.
  - The prompt is unchanged.
- Anthropic `disable_parallel_tool_use` is read from the `tool_choice` object whatever its `type` (`auto`, `any`,
  `tool`). A named choice sets `single_call` on every wire.
- Re-sent history: the client never sees a dropped call, so it can never re-send its id. History rendering sorts
  results by the ids of the re-sent calls only (`:992`), so nothing expects the dropped ids.
- A malformed invoke among several still turns the whole block into text (unchanged `parse_calls` contract).

### 3. Forced tool choice

- `tool_choice` (`:495`) accepts every spelling on every wire. `allowed_tools`, hosted-tool choices, a type-less
  object and non-string/non-object values are a 400.
- `tool_schemas` (`:527`): a forced choice needs tools; a named tool must be in `tools`. `none` returns before
  reading `tools` (`2de3bc3c`), as before.
- The seed (`render_blank`, `:1046`) is added only when the choice is `Required` / `Named` **and** the prompt ends in
  a generation prompt.
  - With thinking on, `</think>` closes the reasoning first. `keep == thinking` holds at the final generation prompt
    whenever tools are offered (`keep_all`), so the closing tag always matches the `<think>` that opened it.
- The parser starts in `Phase::Tools`, with the seed as `tool_open` / `tool_body` (`Parser::seeded`, `:1279`).
  - The seed is never streamed.
  - `reasoning()` is false from the first token, so `reasoning_tokens` is 0, every step samples at the request
    temperature (`scheduler.rs:1179`), and no reasoning block opens on any wire.
  - Output-token counts are generated tokens only; the seed counts as prompt (input) tokens.
- Streaming, all four wires: the first event after the start events is the call. OpenAI sends one chunk with
  `index` 0 and the id `call-<id>-0`. Anthropic sends `content_block_start` (`tool_use`, index 0), one
  `input_json_delta`, then `content_block_stop`. Responses sends `output_item.added` and the argument events at
  `output_index` 0. The finish reason is `tool_calls` / `tool_use` / `completed`.
- Byte identity of non-forced prompts: verified in the rendering code, not only in the goldens.
  - The only new emission is the seed block, behind `seed != ToolSeed::None`.
  - `generation` is bookkeeping only.
  - `tool_schemas` returns the same schemas for `auto`, absent and `none`, with or without tools.
  - `render_with` drops the seed and is otherwise unchanged.
  - No prompt changes, so no prefix epoch bump is needed.
- Seed tokenization against the reference (fixture ids):
  - `" calls>\n"` encodes as `10699 1018`, and the canonical `" calls>\n<"` as `10699 1018 30`.
  - `">\n"` encodes as `3816`, followed by `<` = `30`, in every re-rendered invoke of `three_parallel_calls_and_results`.
  - So the seed ends on a token boundary of the canonical rendering: there is no token-healing artefact.
  - The re-sent forced turn (`<｜Assistant｜><think></think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="X">\n…`)
    renders the seeded prompt's tokens followed by the call. A client that re-serialises arguments identically
    therefore hits the prefix past the seed.
- Grounding-marker rule: the seed writes the tool name with `Prompt::text`, as `Call::render` does for re-sent
  calls, and as the reference does (`_tool_name_for_encoding`, not `_assistant_content`). The seed holds no
  assistant-written text, so the control-token rule does not apply to it.
- Prefix cache: snapshot keys and turn clips (`prefix_turn::clips_with`) are functions of the token ids only, so a
  seeded prompt can neither collide with nor corrupt an unseeded one.
- Own-output reuse: `virtual_next` (`src/own_output.rs:304`) needs the prompt to end in `<｜Assistant｜>` +
  `<think>`/`</think>`. A seeded prompt does not, so no replay is predicted.
  - `resent_reasoning_in_tool_turn` does not credit the re-sent forced turn: its reasoning is empty.

## Findings

All Low. Each lists its location, the scenario and the fix.

### R1 (Low): a forced call cut by the output limit returns nothing, undocumented

- **Where:** `src/api.rs:2258-2266` (`length` skips `abandon_call`) with `Parser::seeded` (`src/chat.rs:1279`).
- **Scenario:** `tool_choice: "required"` or a named tool, with a `max_tokens` the call does not fit in.
  - The parser is still in `Phase::Tools` at the limit, and the block is dropped as for an unforced truncated call.
  - OpenAI gets `content: ""` with `finish_reason: "length"`; Anthropic `content: []` with `max_tokens`;
    Responses `incomplete` with no output.
  - This is consistent with the unforced path, but a forced request then has no visible output at all, and API.md
    "Forced tool choice" does not say so.
- **Fix:** add one bullet to API.md "Forced tool choice", plus an API-level test with a scripted length stop inside
  the seeded block.

### R2 (Low): a forced or unknown `tool_choice` without tools changed from served to 400

- **Where:** `src/chat.rs:527` (`tool_schemas`), `:495` (`tool_choice`); `src/api.rs:465` (`tool_rules`, before render).
- **Scenario:** on `main`, `req["tools"].is_null()` returned before `tool_choice` was looked at (`main`
  `src/chat.rs:479`). A request without tools and with `"required"`, a named tool, or any unrecognised shape was
  served as plain chat.
  - Now `required` / named without tools is a 400, and so is any unrecognised shape.
  - This is reasonable, but CHANGELOG "Unreleased" reads as if these were always 400s.
  - A client that always sends a `tool_choice` but sometimes no tools now fails. No such client was found in the
    fixtures: Codex 0.173 sends `auto` with tools.
- **Fix:** one CHANGELOG clause: "previously served with the choice ignored when the request had no tools".

### R3 (Low, performance only): own-output replay always misses a turn whose calls were dropped

- **Where:** `src/own_output.rs:304` (`virtual_next` appends the full generated output) with `single_call`.
- **Scenario:** with `parallel_tool_calls: false`, the engine predicts the next prompt from everything it generated,
  dropped invokes included. The client re-sends one call, so the replay misses at the second invoke.
  - The cost is idle GPU time only; exactness is unaffected (keys are token ids).
  - The Codex fixture sends `parallel_tool_calls: true`, so production traffic is not known to hit this.
- **Fix:** none needed now. If a harness that sends `false` shows up, skip the replay when `dropped_calls > 0`.

### R4 (Low): test gaps on the seeded path

- **Where:** `src/api/tool_call_tests.rs:218`.
- **Gaps:**
  - No API-level case for a seeded block cut by `max_tokens` (R1), or ended by EOS without `</｜DSML｜ calls>`.
    The text return of the EOS case is covered only at parser level (`a_seeded_parser_continues_the_calls_block`).
  - No assertion on usage: `completion_tokens` / `output_tokens` equal the scripted tokens and
    `reasoning_tokens` is 0 for a thinking request.
  - The scripted engine does not assert that the prompt ids it received end in the seed. The chat-level
    `forced_choice_seeds_the_assistant_turn` covers the rendering.
- **Fix:** add the three cases.

### R5 (Low, by design): JSON-equality edge cases of the duplicate merge

- **Where:** `src/chat.rs:1215-1226`.
- **Cases:**
  - `string="false"` repeats that are numerically equal but spelled differently (`100` vs `1e2` / `100.0`) differ as
    `serde_json::Value` (u64 vs f64). They conflict, so the block is text: safe.
  - Objects with another key order compare equal (`preserve_order` IndexMap equality ignores order). They merge
    and keep the first spelling: the same call.
- **Fix:** none. Optionally state "number spellings must match" in API.md "Tools".

### R6 (Low, pre-existing semantics): a stop sequence `"\n\n"` on a malformed seeded block

- **Where:** `src/chat.rs:1311` (`malformed_block` applies stops to the raw block).
- **Scenario:** a forced request with `stop: ["\n\n"]` whose block does not parse. The raw text starts with the
  seed's `\n\n`, so it is cut to empty and the answer ends `stop_sequence` with no text.
  - The same holds for an unforced malformed block (its `tool_open` also starts with `\n\n`), so this is not new.
- **Fix:** none required; it could be noted with R1.

## Not findings (checked)

- **Seed with `response_format`, `think_style`, `deepseek-reasoner` (forced thinking), `thinking_temperature`:**
  rendering and sampling behave as described above. The style instruction is applied to the system prompt as for
  any thinking request, so the prefix is shared.
- **`count_tokens` with a forced choice:**
  - The seed is counted as prompt, which is what the request would cost.
  - An assistant-last history gets no seed (`generation` false).
- **Responses:**
  - `parallel_tool_calls` is now copied by `responses_request`.
  - `{"type":"function","name":X}` is read as named.
  - The names are checked against the flattened tools.
- **Single call + a malformed first block:** the block is text, and the first valid call of a later block is kept
  (`calls` counts only returned calls). Consistent with "first call of the answer".
