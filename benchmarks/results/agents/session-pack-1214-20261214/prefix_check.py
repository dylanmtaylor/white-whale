#!/usr/bin/env python3
"""Session pack-1214, prefix-tier gate. usage: prefix_check.py BASE LABEL OUT.jsonl  (API_KEY in the environment)

Sends one deterministic ~45k-token greedy request (docs of this checkout as the document, 256 output tokens, thinking
on) on /v1/chat/completions and appends: label, prompt tokens, restored (cached) tokens, wall, TTFT-free wall, and the
sha256 of reasoning + content. Pass 1 on an empty tier must restore 0; an identical repeat (same boot: RAM tier; after
a graceful restart on the same tier: disk tier) must restore most of the prompt and return the same text."""
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "tools"))
import ww_env  # noqa: E402

base, label, out = sys.argv[1].rstrip("/"), sys.argv[2], Path(sys.argv[3])
doc = ""
for f in ["CONFIGURATION.md", "docs/engine.md", "docs/serving.md", "FINDINGS.md"]:
    p = REPO / f
    if p.exists():
        doc += f"\n\n===== {f} =====\n" + p.read_text()
doc = doc[:180_000]
body = {"model": ww_env.model_id(), "temperature": 0, "max_tokens": 256,
        "messages": [{"role": "system", "content": "You are a careful technical reviewer."},
                     {"role": "user", "content": "Read the document below, then name the three settings that matter "
                      "most for decode speed and say why in one sentence each.\n\n" + doc}]}
req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json", **ww_env.auth_headers(os.environ["API_KEY"])})
t0 = time.time()
d = json.load(urllib.request.urlopen(req, timeout=900))
wall = time.time() - t0
m = d["choices"][0]["message"]
u = d.get("usage") or {}
text = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
rec = dict(label=label, prompt_tokens=u.get("prompt_tokens"),
           cached_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
           completion_tokens=u.get("completion_tokens"), wall_s=round(wall, 2),
           sha256=hashlib.sha256(text.encode()).hexdigest(), finish=d["choices"][0].get("finish_reason"),
           doc_sha=hashlib.sha256(doc.encode()).hexdigest()[:12])
with out.open("a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
