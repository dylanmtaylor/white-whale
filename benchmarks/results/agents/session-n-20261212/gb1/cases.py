"""G-b1 (iv) a user turn after a thinking response without tools, (v) a tool turn after a call with compact JSON
arguments; both through LiteLLM's anthropic route. Prints own_output counter deltas (key never printed)."""
import json, os, urllib.request
key = next(l.split("=", 1)[1].strip().strip('"') for l in open(os.path.expanduser("~/llm/lite-llm/.env"))
           if l.startswith("LITELLM_MASTER_KEY="))
MODEL = "DeepSeek V4.1 Flash (Rust TP2)"
def post(body):
    r = urllib.request.Request("http://127.0.0.1:4000/v1/messages", json.dumps(body).encode(),
                               {"x-api-key": key, "content-type": "application/json", "anthropic-version": "2023-06-01"})
    return json.load(urllib.request.urlopen(r, timeout=300))
def own():
    r = urllib.request.Request("http://127.0.0.1:8001/metrics", headers={"Authorization": "Bearer " + key})
    return json.load(urllib.request.urlopen(r, timeout=30))["own_output"]
def delta(a, b):
    return {k: b[k] - a[k] for k in a if isinstance(a[k], (int, float)) and not isinstance(a[k], bool) and b[k] != a[k]}
SYS = "You are a careful assistant. " + "Background notes: " + " ".join(f"note {i}: keep answers short." for i in range(150))
# (iv)
m0 = own()
msgs = [{"role": "user", "content": "Think it through, then answer: what is 17*23? Explain the steps in detail."}]
a = post({"model": MODEL, "max_tokens": 4000, "system": SYS, "thinking": {"type": "enabled", "budget_tokens": 3000}, "messages": msgs})
m1 = own()
msgs += [{"role": "assistant", "content": a["content"]}, {"role": "user", "content": "And 19*21?"}]
b = post({"model": MODEL, "max_tokens": 4000, "system": SYS, "thinking": {"type": "enabled", "budget_tokens": 3000}, "messages": msgs})
m2 = own()
print("(iv) blocks", [c["type"] for c in a["content"]], "usage1", a["usage"], "usage2", b["usage"])
print("(iv) own_output after turn 1:", delta(m0, m1), " after turn 2:", delta(m1, m2))
# (v)
tools = [{"name": "set_values", "description": "Store a list of integers and a flag.",
          "input_schema": {"type": "object", "properties": {"values": {"type": "array", "items": {"type": "integer"}},
                                                           "flag": {"type": "boolean"}}, "required": ["values", "flag"]}}]
msgs = [{"role": "user", "content": "Call set_values with values 3, 7 and 11 and flag true. Write a long careful plan in your reasoning first."}]
c = post({"model": MODEL, "max_tokens": 4000, "system": SYS, "tools": tools, "thinking": {"type": "enabled", "budget_tokens": 3000}, "messages": msgs})
m3 = own()
use = [x for x in c["content"] if x["type"] == "tool_use"]
print("(v) blocks", [x["type"] for x in c["content"]], "tool input", use[0]["input"] if use else None, "usage", c["usage"])
if use:
    msgs += [{"role": "assistant", "content": c["content"]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use[0]["id"], "content": "stored"}]}]
    d = post({"model": MODEL, "max_tokens": 4000, "system": SYS, "tools": tools, "thinking": {"type": "enabled", "budget_tokens": 3000}, "messages": msgs})
    m4 = own()
    print("(v) usage2", d["usage"], "own_output after turn 1:", delta(m2, m3), " after turn 2:", delta(m3, m4))
