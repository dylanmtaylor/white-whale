#!/usr/bin/env python3
"""Parse White Whale's three wires with the official SDK parsers (API.md, "Conformance").

Two modes:
  fixtures (default, CPU only): replay tests/fixtures/api/ (captured from the scripted TestEngine by
      `cargo test ... capture_api_fixtures -- --ignored`) through an httpx MockTransport, so the `openai`
      and `anthropic` clients parse exactly the bytes the server emits. Asserts the scripted content.
  live (GPU session): --base http://127.0.0.1:8001 [--model ID]; key from WW_API_KEY / API_KEY / the env
      files (tools/ww_env.py; none for an open server). Sends tiny requests (max 64 output tokens, a prompt
      that asks for the single get_weather tool, thinking off on the chat / messages routes so the call fits)
      and asserts shapes only. A tool call is optional live: when the model answers without one, the
      tool-call checks print "skipped: model did not call a tool" instead of failing.
  --shapes-only: live semantics (shapes, optional tool calls) on fixture replay, e.g. a saved live capture.

Run with the SDKs, no install needed:
  uv run --no-project --with openai --with anthropic python tools/api_conformance.py
  uv run --no-project --with openai --with anthropic python tools/api_conformance.py --base http://127.0.0.1:8001
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tools/ww_env.py, also under python3 -I
import ww_env  # noqa: E402

import anthropic  # noqa: E402
import openai  # noqa: E402

try:  # current SDKs ship their own fork of httpx and reject plain httpx clients
    import httpx2 as httpx  # noqa: E402
except ImportError:
    import httpx  # noqa: E402

FIXTURES = ww_env.REPO / "tests" / "fixtures" / "api"
TOOL_OPENAI = [{"type": "function", "function": {"name": "get_weather", "description": "Weather",
                                                  "parameters": {"type": "object",
                                                                 "properties": {"city": {"type": "string"}}}}}]
TOOL_RESPONSES = [{"type": "function", "name": "get_weather", "description": "Weather",
                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
TOOL_ANTHROPIC = [{"name": "get_weather", "description": "Weather",
                   "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]


def fixture_transport(directory: Path) -> httpx.MockTransport:
    """Answer each request with the fixture captured for the same path, stream flag and model."""
    index = json.loads((directory / "requests.json").read_text())

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        for name, rec in index.items():
            if rec["method"] != request.method or rec["path"] != request.url.path:
                continue
            want = rec["body"]
            if (want is None) != (body is None):
                continue
            if want is not None and (bool(want.get("stream")) != bool(body.get("stream"))
                                     or want.get("model") != body.get("model")
                                     or (len(json.dumps(want)) > 4096) != (len(json.dumps(body)) > 4096)):
                continue
            content = (directory / name).read_bytes()
            kind = "text/event-stream" if name.endswith(".sse") else "application/json"
            return httpx.Response(rec["status"], content=content, headers={"content-type": kind})
        return httpx.Response(599, json={"error": f"no fixture for {request.method} {request.url.path}"})

    return httpx.MockTransport(handler)


OPTIONAL = (IndexError, KeyError, TypeError, AttributeError, StopIteration)  # an absent tool call


class Check:
    def __init__(self, live: bool):
        self.live, self.passed, self.failed, self.skipped = live, 0, 0, []

    def __call__(self, name, fn):
        try:
            fn()
            self.passed += 1
            print(f"ok    {name}")
        except Exception as e:  # noqa: BLE001  (report every check)
            self.failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")

    def scripted(self, cond, what):
        """Content assertion that only holds for the scripted fixtures. `cond` is a zero-arg callable: it is never
        evaluated live (it may index structure a live answer does not have)."""
        if self.live:
            return
        try:
            ok = cond()
        except OPTIONAL as e:
            raise AssertionError(f"{what}: {type(e).__name__}: {e}") from e
        assert ok, what

    def tool(self, get, shape, what, exact=None):
        """An optional tool call: `get()` returns it (or raises / returns None when the answer has none).
        Fixtures: it must be there and pass `shape` and `exact`. Live: absent -> skipped (recorded, not a failure);
        present -> `shape` must hold."""
        try:
            call = get()
        except OPTIONAL:
            call = None
        if call is None:
            if self.live:
                self.skipped.append(what)
                print(f"skip  {what}: skipped: model did not call a tool")
                return
            raise AssertionError(f"{what}: no tool call")
        assert shape(call), f"{what}: shape"
        if not self.live and exact is not None:
            assert exact(call), what


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="live server root, e.g. http://127.0.0.1:8001 (default: replay fixtures)")
    ap.add_argument("--fixtures", type=Path, default=FIXTURES)
    ap.add_argument("--model", default=None, help="model id (default: WW_MODEL_ID or DeepSeek V4.1 Flash)")
    ap.add_argument("--shapes-only", action="store_true", help="live semantics on fixture replay (shapes only, "
                    "optional tool calls)")
    a = ap.parse_args(argv)
    live = a.base is not None or a.shapes_only
    model = a.model or ww_env.model_id()
    if a.base is not None:
        key = ww_env.client_key(a.base) or "no-key"  # SDKs insist on a value; an open server ignores it
        http = httpx.Client(timeout=600)
        root = a.base.rstrip("/")
    else:
        key, root = "fixture-key", "http://fixture.invalid"
        http = httpx.Client(transport=fixture_transport(a.fixtures))
    oa = openai.OpenAI(base_url=root + "/v1", api_key=key, http_client=http, max_retries=0)
    an = anthropic.Anthropic(base_url=root, api_key=key, http_client=http, max_retries=0)
    check = Check(live)
    user = [{"role": "user", "content": "x x" if a.base is None else
             "What is the weather in Paris right now? Call the get_weather tool with city Paris."}]
    # live: thinking off so a tool call fits in 64 tokens (a forced `tool_choice` would skip the reasoning anyway)
    off = {"thinking": {"type": "disabled"}} if a.base is not None else None

    def weather(name, args):
        """Shape of a get_weather call: the name, and arguments that parse to an object."""
        parsed = json.loads(args) if isinstance(args, str) else args
        return name == "get_weather" and isinstance(parsed, dict)

    def chat():
        r = oa.chat.completions.create(model=model, messages=user, tools=TOOL_OPENAI, max_tokens=64,
                                       stream_options=None, extra_body=off)
        assert r.object == "chat.completion" and r.model == model
        assert r.usage.prompt_tokens_details is not None and r.usage.completion_tokens_details is not None
        assert r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens
        check.tool(lambda: r.choices[0].message.tool_calls[0].function,
                   lambda f: weather(f.name, f.arguments), "chat tool call",
                   exact=lambda f: f.arguments == '{"city":"Paris"}')
        check.tool(lambda: r.choices[0].message.tool_calls[0], lambda c: r.choices[0].finish_reason == "tool_calls",
                   "chat finish reason")
        check.scripted(lambda: r.usage.prompt_tokens_details.cached_tokens == 5, "cached tokens")
        check.scripted(lambda: r.usage.completion_tokens_details.reasoning_tokens == 4, "reasoning tokens")

    def chat_stream():
        text, calls, usage = "", [], None
        for chunk in oa.chat.completions.create(model=model, messages=user, tools=TOOL_OPENAI, max_tokens=64,
                                                stream=True, stream_options={"include_usage": True},
                                                extra_body=off):
            if chunk.usage:
                usage = chunk.usage
            for c in chunk.choices:
                text += c.delta.content or ""
                calls += c.delta.tool_calls or []
        assert usage is not None and usage.prompt_tokens_details is not None
        check.scripted(lambda: text == "Hello world.", "stream content")
        check.tool(lambda: calls[0].function, lambda f: f.name == "get_weather", "chat stream tool call")

    def responses():
        r = oa.responses.create(model=model, input=user[0]["content"], instructions="Be brief.",
                                tools=TOOL_RESPONSES, max_output_tokens=64)
        assert r.object == "response" and r.status in ("completed", "incomplete") and r.model == model
        assert r.usage.input_tokens_details is not None and r.usage.output_tokens_details is not None
        types = [item.type for item in r.output]
        check.scripted(lambda: types == ["reasoning", "message", "function_call"], f"output items {types}")
        check.scripted(lambda: r.output_text == "Hello world.", "output_text")
        check.scripted(lambda: r.usage.input_tokens_details.cached_tokens == 3, "cached tokens")

    def responses_stream():
        seen = []
        with oa.responses.stream(model=model, input=user[0]["content"], instructions="Be brief.",
                                 tools=TOOL_RESPONSES, max_output_tokens=64) as s:
            for event in s:
                seen.append(event.type)
            final = s.get_final_response()
        assert seen[:2] == ["response.created", "response.in_progress"], seen[:2]
        assert seen[-1] in ("response.completed", "response.incomplete"), seen[-1]
        assert final.usage is not None
        check.scripted(lambda: [i.type for i in final.output] == ["reasoning", "message", "function_call"],
                       "final items")
        check.scripted(lambda: final.output_text == "Hello world.", "final output_text")

    def messages():
        m = an.messages.create(model=model, max_tokens=64, messages=user, tools=TOOL_ANTHROPIC, extra_body=off)
        assert m.type == "message" and m.model == model
        assert m.usage.cache_read_input_tokens is not None and m.usage.cache_creation_input_tokens == 0
        check.scripted(lambda: [b.type for b in m.content] == ["thinking", "text", "tool_use"], "content blocks")
        check.scripted(lambda: m.usage.cache_read_input_tokens == 7, "cache read")
        check.tool(lambda: next(b for b in m.content if b.type == "tool_use"),
                   lambda b: weather(b.name, b.input) and m.stop_reason == "tool_use", "messages tool_use")

    def messages_stream():
        events = []
        with an.messages.stream(model=model, max_tokens=64, messages=user, tools=TOOL_ANTHROPIC, extra_body=off) as s:
            for event in s:
                events.append(event.type)
            final = s.get_final_message()
        assert events[0] == "message_start" and final.usage.output_tokens > 0
        check.scripted(lambda: [b.type for b in final.content] == ["thinking", "text", "tool_use"], "content blocks")
        check.tool(lambda: next(b for b in final.content if b.type == "tool_use"),
                   lambda b: weather(b.name, b.input), "messages stream tool input",
                   exact=lambda b: b.input == {"city": "Paris"})
        check.scripted(lambda: final.usage.cache_read_input_tokens == 7, "cache read")

    def count_tokens():
        n = an.messages.count_tokens(model=model, messages=user, tools=TOOL_ANTHROPIC)
        assert n.input_tokens > 0

    def models():
        ids = [m.id for m in oa.models.list()]
        assert model in ids or not live, ids
        page = an.models.list()
        assert all(m.type == "model" and m.display_name for m in page.data)
        check.scripted(lambda: ids[0] == "DeepSeek V4.1 Flash" and "deepseek-reasoner" in ids, f"ids {ids}")

    def unknown_model():
        try:
            oa.chat.completions.create(model="gpt-4o", messages=user, max_tokens=8)
            raise AssertionError("expected a 404")
        except openai.NotFoundError as e:
            assert e.code == "model_not_found", e.code
        try:
            an.messages.create(model="gpt-4o", max_tokens=8, messages=user)
            raise AssertionError("expected a 404")
        except anthropic.NotFoundError as e:
            assert e.body["error"]["type"] == "not_found_error"

    def overflow():
        long = "x " * 600_000
        with oa.responses.stream(model=model, input=long, max_output_tokens=8) as s:
            failed = [e for e in s if e.type == "response.failed"]
        assert failed and failed[0].response.error.code == "context_length_exceeded"

    for name, fn in [("openai chat", chat), ("openai chat stream", chat_stream), ("responses", responses),
                     ("responses stream", responses_stream), ("anthropic messages", messages),
                     ("anthropic messages stream", messages_stream), ("anthropic count_tokens", count_tokens),
                     ("models (both SDKs)", models), ("unknown model 404 (both SDKs)", unknown_model),
                     ("responses overflow -> response.failed", overflow)]:
        if a.base is not None and name.startswith("responses overflow"):
            continue  # a 600k-token prompt is not a tiny request; the fixture covers it
        check(name, fn)
    skipped = f", {len(check.skipped)} tool check(s) skipped (no tool call)" if check.skipped else ""
    mode = "live " + a.base if a.base is not None else "fixtures, shapes only" if live else "fixtures"
    print(f"{check.passed} passed, {check.failed} failed{skipped} ({mode})")
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(main())
