#!/usr/bin/env python3
"""Parse White Whale's three wires with the official SDK parsers (API.md, "Conformance").

Two modes:
  fixtures (default, CPU only): replay tests/fixtures/api/ (captured from the scripted TestEngine by
      `cargo test ... capture_api_fixtures -- --ignored`) through an httpx MockTransport, so the `openai`
      and `anthropic` clients parse exactly the bytes the server emits. Asserts the scripted content.
  live (GPU session): --base http://127.0.0.1:8001 [--model ID]; key from WW_API_KEY / API_KEY / the env
      files (tools/ww_env.py; none for an open server). Sends tiny requests (max 64 output tokens) and
      asserts shapes only.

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


class Check:
    def __init__(self, live: bool):
        self.live, self.passed, self.failed = live, 0, 0

    def __call__(self, name, fn):
        try:
            fn()
            self.passed += 1
            print(f"ok    {name}")
        except Exception as e:  # noqa: BLE001  (report every check)
            self.failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")

    def scripted(self, cond, what):
        """Content assertion that only holds for the scripted fixtures."""
        if not self.live:
            assert cond, what


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="live server root, e.g. http://127.0.0.1:8001 (default: replay fixtures)")
    ap.add_argument("--fixtures", type=Path, default=FIXTURES)
    ap.add_argument("--model", default=None, help="model id (default: WW_MODEL_ID or DeepSeek V4.1 Flash)")
    a = ap.parse_args()
    live = a.base is not None
    model = a.model or ww_env.model_id()
    if live:
        key = ww_env.client_key(a.base) or "no-key"  # SDKs insist on a value; an open server ignores it
        http = httpx.Client(timeout=600)
        root = a.base.rstrip("/")
    else:
        key, root = "fixture-key", "http://fixture.invalid"
        http = httpx.Client(transport=fixture_transport(a.fixtures))
    oa = openai.OpenAI(base_url=root + "/v1", api_key=key, http_client=http, max_retries=0)
    an = anthropic.Anthropic(base_url=root, api_key=key, http_client=http, max_retries=0)
    check = Check(live)
    user = [{"role": "user", "content": "x x" if not live else "Say hi in three words."}]

    def chat():
        r = oa.chat.completions.create(model=model, messages=user, tools=TOOL_OPENAI, max_tokens=64,
                                       stream_options=None)
        assert r.object == "chat.completion" and r.model == model
        assert r.usage.prompt_tokens_details is not None and r.usage.completion_tokens_details is not None
        assert r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens
        check.scripted(r.choices[0].message.tool_calls[0].function.arguments == '{"city":"Paris"}', "tool call")
        check.scripted(r.usage.prompt_tokens_details.cached_tokens == 5, "cached tokens")
        check.scripted(r.usage.completion_tokens_details.reasoning_tokens == 4, "reasoning tokens")
        check.scripted(r.choices[0].finish_reason == "tool_calls", "finish reason")

    def chat_stream():
        text, calls, usage = "", [], None
        for chunk in oa.chat.completions.create(model=model, messages=user, tools=TOOL_OPENAI, max_tokens=64,
                                                stream=True, stream_options={"include_usage": True}):
            if chunk.usage:
                usage = chunk.usage
            for c in chunk.choices:
                text += c.delta.content or ""
                calls += c.delta.tool_calls or []
        assert usage is not None and usage.prompt_tokens_details is not None
        check.scripted(text == "Hello world." and calls[0].function.name == "get_weather", "stream content")

    def responses():
        r = oa.responses.create(model=model, input=user[0]["content"], instructions="Be brief.",
                                tools=TOOL_RESPONSES, max_output_tokens=64)
        assert r.object == "response" and r.status in ("completed", "incomplete") and r.model == model
        assert r.usage.input_tokens_details is not None and r.usage.output_tokens_details is not None
        types = [item.type for item in r.output]
        check.scripted(types == ["reasoning", "message", "function_call"], f"output items {types}")
        check.scripted(r.output_text == "Hello world.", "output_text")
        check.scripted(r.usage.input_tokens_details.cached_tokens == 3, "cached tokens")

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
        check.scripted([i.type for i in final.output] == ["reasoning", "message", "function_call"], "final items")
        check.scripted(final.output_text == "Hello world.", "final output_text")

    def messages():
        m = an.messages.create(model=model, max_tokens=64, messages=user, tools=TOOL_ANTHROPIC)
        assert m.type == "message" and m.model == model
        assert m.usage.cache_read_input_tokens is not None and m.usage.cache_creation_input_tokens == 0
        check.scripted([b.type for b in m.content] == ["thinking", "text", "tool_use"], "content blocks")
        check.scripted(m.stop_reason == "tool_use" and m.usage.cache_read_input_tokens == 7, "stop/usage")

    def messages_stream():
        events = []
        with an.messages.stream(model=model, max_tokens=64, messages=user, tools=TOOL_ANTHROPIC) as s:
            for event in s:
                events.append(event.type)
            final = s.get_final_message()
        assert events[0] == "message_start" and final.usage.output_tokens > 0
        check.scripted([b.type for b in final.content] == ["thinking", "text", "tool_use"], "content blocks")
        check.scripted(final.content[2].input == {"city": "Paris"}, "tool input")
        check.scripted(final.usage.cache_read_input_tokens == 7, "cache read")

    def count_tokens():
        n = an.messages.count_tokens(model=model, messages=user, tools=TOOL_ANTHROPIC)
        assert n.input_tokens > 0

    def models():
        ids = [m.id for m in oa.models.list()]
        assert model in ids or not live, ids
        page = an.models.list()
        assert all(m.type == "model" and m.display_name for m in page.data)
        check.scripted(ids[0] == "DeepSeek V4.1 Flash" and "deepseek-reasoner" in ids, f"ids {ids}")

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
        if live and name.startswith("responses overflow"):
            continue  # a 600k-token prompt is not a tiny request; the fixture covers it
        check(name, fn)
    print(f"{check.passed} passed, {check.failed} failed ({'live ' + a.base if live else 'fixtures'})")
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(main())
