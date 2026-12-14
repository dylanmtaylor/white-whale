#!/usr/bin/env python3
"""usage: sampler.py <base> <out.jsonl> <stop file>: every 5 s one compact /metrics line (session AC stress): time,
batch_steps, the expert_cache block, every key containing 'resident_dispatch' (top level and decode_moe), active."""
import json, os, sys, time, urllib.request
sys.path.insert(0, "/home/theo/llm/white-whale/tools")
import ww_env  # noqa: E402
base, out, stop = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
h = ww_env.auth_headers(os.environ.get("API_KEY") or ww_env.api_key())
with open(out, "a") as f:
    while not os.path.exists(stop):
        try:
            m = json.load(urllib.request.urlopen(urllib.request.Request(base + "/metrics", headers=h), timeout=10))
            rd = {k: v for k, v in m.items() if "resident_dispatch" in k}
            rd.update({k: v for k, v in (m.get("decode_moe") or {}).items() if "resident_dispatch" in k})
            f.write(json.dumps({"t": time.time(), "batch_steps": m.get("batch_steps"), "active": m.get("active"),
                                "expert_cache": m.get("expert_cache"), "rd": rd}) + "\n"); f.flush()
        except Exception as e:  # noqa: BLE001
            f.write(json.dumps({"t": time.time(), "error": str(e)}) + "\n"); f.flush()
        time.sleep(5)
