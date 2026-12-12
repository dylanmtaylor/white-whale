"""poll_requests.py OUT STOPFILE: sample /metrics requests[] every second; append each finished row once (by id) to
OUT (jsonl). Multi-client app_build runs carry no per-row own_output_wait_ms (no sampler at C > 1): this fills it."""
import json, os, sys, time, urllib.request
out, stop = sys.argv[1], sys.argv[2]
key = next(l.split("=", 1)[1].strip() for l in open(os.path.expanduser("~/llm/lite-llm/.env")) if l.startswith("LITELLM_MASTER_KEY="))
seen = set()
with open(out, "a") as f:
    while not os.path.exists(stop):
        try:
            req = urllib.request.Request("http://127.0.0.1:8001/metrics", headers={"Authorization": f"Bearer {key}"})
            m = json.load(urllib.request.urlopen(req, timeout=5))
            for r in m.get("requests") or []:
                if r.get("phase") == "done" and r.get("id") not in seen:
                    seen.add(r["id"]); f.write(json.dumps(dict(r, sampled_at=time.time())) + "\n"); f.flush()
        except Exception:
            pass
        time.sleep(1.0)
