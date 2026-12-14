#!/usr/bin/env python3
"""Exit 0 when production (:8001) has no foreign request in flight and none finished in the last QUIET seconds
(default 90); prints the state. Exit 0 also when production is down (nothing to protect)."""
import json, os, sys, time, urllib.request
sys.path.insert(0, "/home/theo/llm/white-whale/tools")
import ww_env  # noqa: E402
quiet = float(os.environ.get("QUIET", "90"))
try:
    req = urllib.request.Request("http://127.0.0.1:8001/metrics", headers=ww_env.auth_headers(ww_env.api_key()))
    m = json.load(urllib.request.urlopen(req, timeout=10))
except OSError as e:
    print(f"production unreachable ({e}): treat as idle"); sys.exit(0)
now = time.time() * 1000
live = [r for r in m.get("requests") or [] if r.get("phase") not in ("done", "cancelled")]
recent = [r for r in m.get("requests") or [] if r.get("finished_at") and now - r["finished_at"] < quiet * 1000]
print(f"active={m.get('active')} queue={m.get('queue')} live={len(live)} recent={len(recent)}")
sys.exit(1 if live or recent or (m.get("active") or 0) > 0 else 0)
