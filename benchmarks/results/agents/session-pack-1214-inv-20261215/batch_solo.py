"""usage: batch_solo.py BASE OUT.json: end-to-end batch-vs-solo greedy check through the live API (session
pack-1214-inv). Short prompts (under one 64-token block with the template, so no prefix store point: every send is
fresh) on the DeepSeek wire (deepseek-chat, thinking off), temperature 0, 160 output tokens:
  1. probe: the first request of this script sent twice (is a repeat identical);
  2. the three prompts concurrently (three threads, released together), then each solo;
  3. again concurrently (repeatability).
Prints per prompt the sha256 prefix of each text and whether batch == solo. The key comes from API_KEY."""
import concurrent.futures as cf, hashlib, json, os, sys, threading, time, urllib.request
BASE, OUT = sys.argv[1], sys.argv[2]
KEY = os.environ.get("API_KEY", "")
PROMPTS = [
    "Write a short Python function that merges two sorted lists.",
    "Explain in three sentences why the sky looks blue.",
    "List five prime numbers above 100 and say how you checked them.",
]
def send(text, tag):
    body = json.dumps({"model": "deepseek-chat", "messages": [{"role": "user", "content": text}],
                       "temperature": 0, "max_tokens": 160, "stream": False}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        j = json.load(r)
    c = j["choices"][0]["message"].get("content") or ""
    u = j.get("usage", {})
    return {"tag": tag, "sha": hashlib.sha256(c.encode()).hexdigest()[:12], "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"), "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "s": round(time.time() - t0, 2), "text": c}
def concurrent(tag):
    gate = threading.Barrier(len(PROMPTS))
    def one(i):
        gate.wait()
        return send(PROMPTS[i], f"{tag}-{i}")
    with cf.ThreadPoolExecutor(len(PROMPTS)) as ex:
        return list(ex.map(one, range(len(PROMPTS))))
res = {"probe": [send(PROMPTS[0], "probe-1"), send(PROMPTS[0], "probe-2")]}
res["batch1"] = concurrent("batch1")
res["solo"] = [send(p, f"solo-{i}") for i, p in enumerate(PROMPTS)]
res["batch2"] = concurrent("batch2")
json.dump(res, open(OUT, "w"), indent=1)
print("probe repeat equal:", res["probe"][0]["sha"] == res["probe"][1]["sha"], [r["sha"] for r in res["probe"]],
      "prompt tokens", [r["prompt_tokens"] for r in res["probe"]])
for i in range(len(PROMPTS)):
    b1, s, b2 = res["batch1"][i]["sha"], res["solo"][i]["sha"], res["batch2"][i]["sha"]
    print(f"prompt {i}: batch1 {b1} solo {s} batch2 {b2} -> batch == solo: {b1 == s and b2 == s}; "
          f"tokens {res['solo'][i]['prompt_tokens']} cached {[res[k][i]['cached'] for k in ('batch1', 'solo', 'batch2')]}")
