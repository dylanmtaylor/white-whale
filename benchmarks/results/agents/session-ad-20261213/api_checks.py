#!/usr/bin/env python3
"""Session AD step 2: live API semantics checks on a held engine (api-semantics review §6 gates 3-5, api-liveness
write deadline). Key from API_KEY (environment), never on the command line.
usage: api_checks.py BASE OUTDIR {stop|tools|slow}
  stop   one streamed request per wire (chat, DeepSeek alias on /chat/completions, messages, responses), thinking on,
         tools offered, stop ["\\n\\n"]: no streamed answer text contains the stop, reasoning non-empty, finish reason.
  tools  the get_weather prompt per wire with stop [" ", "<"]: the call parses; /metrics tool_call_parse_failures.
  slow   a streamed long answer whose reader stops reading (4 KiB receive buffer): the server closes it after the write
         deadline; /metrics http.closed_write_stalled increments; connections_open returns to the idle level."""
import http.client, json, os, socket, sys, time, urllib.parse
sys.path.insert(0, "/home/theo/llm/white-whale/tools")
import ww_env  # noqa: E402
BASE, OUT, MODE = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
KEY = os.environ["API_KEY"]
U = urllib.parse.urlparse(BASE)
MODEL = ww_env.model_id()
HDR = {"Content-Type": "application/json", **ww_env.auth_headers(KEY), "anthropic-version": "2023-06-01"}
TOOL_O = [{"type": "function", "function": {"name": "get_weather", "description": "Weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
TOOL_R = [{"type": "function", "name": "get_weather", "description": "Weather",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
TOOL_A = [{"name": "get_weather", "description": "Weather",
           "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
STOP_PROMPT = ("Write three short paragraphs about lighthouses, separated by blank lines. Do not call any tool. "
               "Think briefly first.")
TOOL_PROMPT = "What is the weather in Paris right now? Call the get_weather tool with city Paris."


def metrics():
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=30)
    c.request("GET", "/metrics", headers=HDR); m = json.loads(c.getresponse().read()); c.close(); return m


def body(wire, prompt, stop, max_tokens=1500, thinking=True):
    if wire in ("chat", "deepseek"):
        b = {"model": MODEL if wire == "chat" else "deepseek-reasoner", "stream": True, "max_tokens": max_tokens,
             "temperature": 0, "messages": [{"role": "user", "content": prompt}], "tools": TOOL_O, "stop": stop}
        if thinking: b["thinking"] = {"type": "enabled"}
        return ("/v1/chat/completions" if wire == "chat" else "/chat/completions"), b
    if wire == "messages":
        b = {"model": MODEL, "stream": True, "max_tokens": max_tokens, "temperature": 0,
             "messages": [{"role": "user", "content": prompt}], "tools": TOOL_A, "stop_sequences": stop}
        if thinking: b["thinking"] = {"type": "enabled", "budget_tokens": 1024}
        return "/v1/messages", b
    b = {"model": MODEL, "stream": True, "max_output_tokens": max_tokens, "temperature": 0, "input": prompt,
         "tools": TOOL_R, "stop": stop}
    if thinking: b["reasoning"] = {"effort": "low"}
    return "/v1/responses", b


def stream(wire, prompt, stop, **kw):
    path, b = body(wire, prompt, stop, **kw)
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=600)
    c.request("POST", path, json.dumps(b), HDR)
    r = c.getresponse()
    res = {"wire": wire, "path": path, "status": r.status, "answer_deltas": [], "reasoning": "", "calls": [], "finish": None, "events": 0}
    if r.status != 200:
        res["error"] = r.read().decode()[:500]; return res
    args = {}
    for raw in r:
        line = raw.decode().rstrip("\n")
        if not line.startswith("data:"):
            continue
        d = line[5:].strip()
        if d == "[DONE]":
            break
        e = json.loads(d); res["events"] += 1
        if wire in ("chat", "deepseek"):
            for ch in e.get("choices") or []:
                dl = ch.get("delta") or {}
                if dl.get("content"): res["answer_deltas"].append(dl["content"])
                if dl.get("reasoning_content"): res["reasoning"] += dl["reasoning_content"]
                for tc in dl.get("tool_calls") or []:
                    a = args.setdefault(tc.get("index", 0), {"name": None, "arguments": ""})
                    f = tc.get("function") or {}
                    if f.get("name"): a["name"] = f["name"]
                    a["arguments"] += f.get("arguments") or ""
                if ch.get("finish_reason"): res["finish"] = ch["finish_reason"]
        elif wire == "messages":
            t = e.get("type")
            if t == "content_block_start" and (e.get("content_block") or {}).get("type") == "tool_use":
                args[e["index"]] = {"name": e["content_block"]["name"], "arguments": ""}
            elif t == "content_block_delta":
                dl = e["delta"]
                if dl.get("type") == "text_delta": res["answer_deltas"].append(dl["text"])
                elif dl.get("type") == "thinking_delta": res["reasoning"] += dl["thinking"]
                elif dl.get("type") == "input_json_delta": args[e["index"]]["arguments"] += dl["partial_json"]
            elif t == "message_delta":
                res["finish"] = e["delta"].get("stop_reason"); res["stop_sequence"] = e["delta"].get("stop_sequence")
        else:
            t = e.get("type")
            if t == "response.output_text.delta": res["answer_deltas"].append(e["delta"])
            elif t == "response.reasoning_text.delta": res["reasoning"] += e["delta"]
            elif t == "response.function_call_arguments.done": args[e["output_index"]] = {"name": e.get("name"), "arguments": e["arguments"]}
            elif t in ("response.completed", "response.incomplete", "response.failed"):
                res["finish"] = e["response"].get("status"); res["incomplete"] = e["response"].get("incomplete_details")
    c.close()
    for a in args.values():
        try:
            a["parsed"] = json.loads(a["arguments"]); a["ok"] = a["name"] == "get_weather" and isinstance(a["parsed"], dict)
        except ValueError:
            a["ok"] = False
        res["calls"].append(a)
    return res


WIRES = ("chat", "deepseek", "messages", "responses")
out = []
ok = True
if MODE == "stop":
    m0 = metrics()
    for w in WIRES:
        r = stream(w, STOP_PROMPT, ["\n\n"])
        ans = "".join(r["answer_deltas"])
        r["delta_has_stop"] = any("\n\n" in x for x in r["answer_deltas"])
        r["answer_has_stop"] = "\n\n" in ans
        r["answer_len"], r["reasoning_len"] = len(ans), len(r["reasoning"])
        r["pass"] = (r["status"] == 200 and not r["delta_has_stop"] and not r["answer_has_stop"] and r["reasoning_len"] > 0
                     and r["finish"] in ("stop", "stop_sequence", "completed"))
        ok &= r["pass"]; r["answer"] = ans[:400]; r["reasoning"] = r["reasoning"][-300:]
        del r["answer_deltas"]; out.append(r)
    m1 = metrics()
    out.append({"tool_call_parse_failures": [m0.get("tool_call_parse_failures"), m1.get("tool_call_parse_failures")]})
elif MODE == "tools":
    m0 = metrics()
    for w in WIRES:
        r = stream(w, TOOL_PROMPT, [" ", "<"], max_tokens=600, thinking=False)
        r["answer"] = "".join(r["answer_deltas"])[:400]; del r["answer_deltas"]
        r["pass"] = r["status"] == 200 and len(r["calls"]) >= 1 and all(a["ok"] for a in r["calls"])
        ok &= r["pass"]; out.append(r)
    m1 = metrics()
    f0, f1 = m0.get("tool_call_parse_failures"), m1.get("tool_call_parse_failures")
    out.append({"tool_call_parse_failures": [f0, f1], "pass": f0 == f1})
    ok &= f0 == f1
elif MODE == "slow":
    m0 = metrics(); h0 = m0.get("http") or {}
    path, b = body("chat", "Write a very long, detailed essay (at least 20000 words) on the history of navigation.",
                   None, max_tokens=60000, thinking=False)
    del b["stop"], b["tools"]
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    s.connect((U.hostname, U.port))
    req = json.dumps(b).encode()
    head = f"POST {path} HTTP/1.1\r\nHost: {U.hostname}\r\nContent-Length: {len(req)}\r\n" + "".join(f"{k}: {v}\r\n" for k, v in HDR.items()) + "\r\n"
    s.sendall(head.encode() + req)
    first = s.recv(2048)
    t0 = time.time(); r = {"first_bytes": first[:120].decode(errors="replace"), "samples": []}
    closed_at = None
    while time.time() - t0 < 540:
        time.sleep(15)
        m = metrics(); h = m.get("http") or {}
        live = [x for x in m.get("requests") or [] if x.get("phase") not in ("done", "cancelled")]
        r["samples"].append({"t": round(time.time() - t0), "closed_write_stalled": h.get("closed_write_stalled"),
                             "connections_open": h.get("connections_open"), "live": len(live),
                             "out_tokens": [x.get("output_tokens") for x in live]})
        if (h.get("closed_write_stalled") or 0) > (h0.get("closed_write_stalled") or 0):
            closed_at = time.time() - t0; break
    s.close(); time.sleep(5)
    m1 = metrics(); h1 = m1.get("http") or {}
    r.update({"closed_after_s": closed_at, "http_before": h0, "http_after": h1,
              "pass": (h1.get("closed_write_stalled") or 0) > (h0.get("closed_write_stalled") or 0)})
    ok &= r["pass"]; out.append(r)
    time.sleep(20); out.append({"http_idle_after": (metrics().get("http") or {})})
json.dump(out, open(f"{OUT}/api-{MODE}.json", "w"), indent=1)
print(json.dumps([{k: v for k, v in x.items() if k in ("wire", "status", "finish", "pass", "answer_len", "reasoning_len", "delta_has_stop", "calls", "closed_after_s", "tool_call_parse_failures")} for x in out])[:1500])
sys.exit(0 if ok else 1)
