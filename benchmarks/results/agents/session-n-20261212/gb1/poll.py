"""Poll /metrics every 0.5 s: append every requests[] row once it is finished (dedupe by id) to OUT, and the
own_output block at start / on SIGTERM. Usage: poll.py OUT (key from ~/llm/lite-llm/.env, never printed)."""
import json, os, signal, sys, time, urllib.request

out = sys.argv[1]
key = next(l.split("=", 1)[1].strip().strip('"') for l in open(os.path.expanduser("~/llm/lite-llm/.env"))
           if l.startswith("LITELLM_MASTER_KEY="))
base = os.environ.get("BASE", "http://127.0.0.1:8001")


def metrics():
    r = urllib.request.Request(base + "/metrics", headers={"Authorization": "Bearer " + key})
    return json.load(urllib.request.urlopen(r, timeout=10))


seen = set()
f = open(out, "a")
def snap(tag):
    m = metrics()
    f.write(json.dumps({"event": tag, "t": time.time(), "own_output": m.get("own_output"),
                        "prefix": {k: v for k, v in m.items() if k.startswith("prefix")}}) + "\n"); f.flush()
running = True
def stop(*_):
    global running; running = False
signal.signal(signal.SIGTERM, stop)
snap("start")
while running:
    try:
        for r in metrics().get("requests", []):
            if r.get("phase") == "done" and r["id"] not in seen:
                seen.add(r["id"]); f.write(json.dumps({"event": "request", **r}) + "\n"); f.flush()
    except Exception as e:  # noqa: BLE001
        f.write(json.dumps({"event": "error", "error": str(e)}) + "\n")
    time.sleep(0.5)
snap("end")
