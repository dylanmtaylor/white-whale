"""r80: starvation probe for DS4_PROMPT_ORDER. A long cold prompt (cold_prefill.py-style codes, --long-words) starts at
t=0; a short cold prompt (--short-words) starts --delay s later. Prints both TTFTs (from each request's own start) and
the short one's wait. usage: mixed_short.py --seed S [--long-words 62000] [--short-words 1500] [--delay 4]"""
import argparse, json, os, random, threading, time
from urllib.request import Request, urlopen
p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True); p.add_argument("--long-words", type=int, default=62000)
p.add_argument("--short-words", type=int, default=1500); p.add_argument("--delay", type=float, default=4.0)
p.add_argument("--base", default="http://127.0.0.1:8001"); p.add_argument("--model", default="DeepSeek V4.1 Flash")
a = p.parse_args()
key = os.environ.get("API_KEY") or os.environ.get("DSV41_API_KEY") or os.environ["LITELLM_MASTER_KEY"]
def prompt(seed, n):
    rng = random.Random(seed)
    words = [f"{rng.choice(('alpha', 'beta', 'gamma', 'delta', 'omega', 'kappa'))}{rng.randint(0, 99999)}" for _ in range(n)]
    return "Here is a list of codes. Reply with only the FIRST code, nothing else.\n" + " ".join(words)
res = {}
t0 = time.perf_counter()
def run(name, text, delay):
    time.sleep(delay)
    body = {"model": a.model, "messages": [{"role": "user", "content": text}], "max_tokens": 16, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    start = time.perf_counter(); first = None; usage = {}
    with urlopen(Request(a.base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                         {"Authorization": "Bearer " + key, "Content-Type": "application/json"}), timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data:"): continue
            d = line[5:].strip()
            if d == b"[DONE]": break
            o = json.loads(d)
            if o.get("usage"): usage = o["usage"]
            for c in o.get("choices", []):
                dl = c.get("delta", {})
                if first is None and (dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")): first = time.perf_counter()
    res[name] = dict(start_s=round(start - t0, 2), ttft_s=round(first - start, 2) if first else None,
                     done_s=round(time.perf_counter() - t0, 2), prompt_tokens=usage.get("prompt_tokens"))
th = [threading.Thread(target=run, args=("long", prompt(a.seed, a.long_words), 0)),
      threading.Thread(target=run, args=("short", prompt(a.seed + 1, a.short_words), a.delay))]
for t in th: t.start()
for t in th: t.join()
print(json.dumps(dict(kind="mixed_short", seed=a.seed, delay=a.delay, **res)), flush=True)
