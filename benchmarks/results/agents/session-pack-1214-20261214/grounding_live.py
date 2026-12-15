#!/usr/bin/env python3
"""Session pack-1214, gate: the 1214 grounding goldens through a live engine on all four wires.

usage: grounding_live.py BASE OUT.json   (API_KEY in the environment; never on the command line)

Each case of tests/fixtures/encoding/pack-1214-grounding.json (the pack's reference encoder: encode_messages +
tokenize_prompt) is sent as a greedy 1-token request on
  openai     POST /v1/chat/completions   (the golden request as is)
  deepseek   POST /chat/completions      (same body; model deepseek-chat for thinking-disabled cases, else
                                          deepseek-reasoner: the aliases set the thinking default, API.md)
  anthropic  POST /v1/messages           (converted: thinking / text / tool_use blocks, tool_result blocks,
                                          system messages in place) + POST /v1/messages/count_tokens
  responses  POST /v1/responses          (converted: message / reasoning / function_call / function_call_output items)
and the prompt token count each wire reports must equal len(golden ids). Grounding markers rendered as text would be
several tokens each, so a marker in a tool-call argument that is not a control token changes the count."""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "tools"))
import ww_env  # noqa: E402

BASE = sys.argv[1].rstrip("/")
OUT = Path(sys.argv[2])
KEY = os.environ["API_KEY"]
GOLD = json.loads((REPO / "tests/fixtures/encoding/pack-1214-grounding.json").read_text())
MODEL = ww_env.model_id()


def post(path, body):
    r = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                               {"Content-Type": "application/json", **ww_env.auth_headers(KEY)})
    try:
        with urllib.request.urlopen(r, timeout=300) as f:
            return f.status, json.load(f)
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")[:500]}


def to_anthropic(req):
    msgs, out = req["messages"], []
    for m in msgs:
        if m["role"] == "system":
            out.append({"role": "system", "content": m["content"]})
        elif m["role"] == "user":
            out.append({"role": "user", "content": [{"type": "text", "text": m["content"]}]})
        elif m["role"] == "assistant":
            blocks = []
            if m.get("reasoning_content"):
                blocks.append({"type": "thinking", "thinking": m["reasoning_content"], "signature": ""})
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for c in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"],
                               "input": json.loads(c["function"]["arguments"])})
            out.append({"role": "assistant", "content": blocks})
        elif m["role"] == "tool":
            blk = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if out and out[-1]["role"] == "user" and all(b.get("type") == "tool_result" for b in out[-1]["content"]):
                out[-1]["content"].append(blk)
            else:
                out.append({"role": "user", "content": [blk]})
    body = {"model": MODEL, "max_tokens": 1, "temperature": 0, "messages": out}
    if req.get("tools"):
        body["tools"] = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                          "input_schema": t["function"]["parameters"]} for t in req["tools"]]
    if req.get("thinking"):
        body["thinking"] = req["thinking"]
    return body


def to_responses(req):
    items = []
    for m in req["messages"]:
        if m["role"] in ("system", "user"):
            items.append({"type": "message", "role": m["role"],
                          "content": [{"type": "input_text", "text": m["content"]}]})
        elif m["role"] == "assistant":
            if m.get("reasoning_content"):
                items.append({"type": "reasoning", "summary": [],
                              "content": [{"type": "reasoning_text", "text": m["reasoning_content"]}]})
            if m.get("content"):
                items.append({"type": "message", "role": "assistant",
                              "content": [{"type": "output_text", "text": m["content"]}]})
            for c in m.get("tool_calls") or []:
                items.append({"type": "function_call", "call_id": c["id"], "name": c["function"]["name"],
                              "arguments": c["function"]["arguments"]})
        elif m["role"] == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
    body = {"model": MODEL, "max_output_tokens": 1, "temperature": 0, "input": items}
    if req.get("tools"):
        body["tools"] = [{"type": "function", "name": t["function"]["name"],
                          "description": t["function"].get("description", ""),
                          "parameters": t["function"]["parameters"]} for t in req["tools"]]
    if req.get("thinking"):
        body["thinking"] = req["thinking"]
    return body


rows, ok = [], True
for case in GOLD["cases"]:
    req = case["request"] if isinstance(case["request"], dict) else json.loads(case["request"])
    ids = case["ids"] if isinstance(case["ids"], list) else json.loads(case["ids"])
    want = len(ids)
    res = {"case": case["name"], "golden_tokens": want}
    oa = dict(req, model=MODEL, max_tokens=1, temperature=0)
    st, d = post("/v1/chat/completions", oa)
    res["openai"] = (st, (d.get("usage") or {}).get("prompt_tokens"), d.get("error"))
    # DeepSeek's thinking aliases (API.md): deepseek-reasoner forces thinking on, deepseek-chat defaults it off
    ds = "deepseek-chat" if (req.get("thinking") or {}).get("type") == "disabled" else "deepseek-reasoner"
    st, d = post("/chat/completions", dict(oa, model=ds))
    res["deepseek"] = (st, (d.get("usage") or {}).get("prompt_tokens"), d.get("error"))
    ab = to_anthropic(req)
    st, d = post("/v1/messages", ab)
    u = d.get("usage") or {}
    res["anthropic"] = (st, (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
                        + (u.get("cache_creation_input_tokens") or 0) if st == 200 else None, d.get("error"))
    ct = {k: v for k, v in ab.items() if k not in ("max_tokens", "temperature")}
    st, d = post("/v1/messages/count_tokens", ct)
    res["anthropic_count_tokens"] = (st, d.get("input_tokens"), d.get("error"))
    st, d = post("/v1/responses", to_responses(req))
    res["responses"] = (st, (d.get("usage") or {}).get("input_tokens"), d.get("error"))
    res["pass"] = all(res[w][0] == 200 and res[w][1] == want
                      for w in ("openai", "deepseek", "anthropic", "anthropic_count_tokens", "responses"))
    ok &= res["pass"]
    rows.append(res)
    print(json.dumps(res, ensure_ascii=False))
OUT.write_text(json.dumps(dict(ok=ok, rows=rows), indent=1, ensure_ascii=False))
print("grounding live:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
