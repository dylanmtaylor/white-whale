#!/usr/bin/env python3
"""Session F helper: flags <json> (reset + set + verify), metrics <out> (full /metrics JSON), xid."""
import json, sys, time
sys.path.insert(0, "/home/theo/llm/white-whale/tools")
import ww_env
from urllib.request import Request, urlopen
BASE = ww_env.base_url(); KEY = ww_env.client_key(BASE)
def call(method, path, body=None):
    req = Request(BASE + path, None if body is None else json.dumps(body).encode(),
                  {"Content-Type": "application/json", **ww_env.auth_headers(KEY)}, method=method)
    with urlopen(req, timeout=600) as r:
        return json.load(r)
cmd = sys.argv[1]
if cmd == "flags":
    want = json.loads(sys.argv[2])
    for attempt in range(20):
        try:
            call("POST", "/admin/flags/reset", {})
            if want:
                call("POST", "/admin/flags", {"set": want})
            break
        except Exception as e:
            print("retry", e, file=sys.stderr); time.sleep(3)
    snap = call("GET", "/admin/flags")
    bad = {k: snap["flags"].get(k) for k, v in want.items() if (snap["flags"].get(k) or "") != v}
    print(json.dumps({"generation": snap["generation"], "set": want, "bad": bad,
                      "spec": {k: v for k, v in snap["flags"].items() if any(t in k for t in ("SPEC_SAMPLING","SPEC_ACCEPT","THINKING_TEMP","PREFIX_GRID","INTERLEAVE"))}}))
    sys.exit(1 if bad else 0)
elif cmd == "get":
    print(json.dumps(call("GET", "/admin/flags")))
elif cmd == "metrics":
    m = call("GET", "/metrics"); m["_t"] = time.time()
    json.dump(m, open(sys.argv[2], "w"))
