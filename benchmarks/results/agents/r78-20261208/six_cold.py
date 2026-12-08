"""r78: six concurrent cold random-code prompts (cold_prefill.py's prompt format, one seed per stream), streamed, with
per-stream TTFT. Same client for the native engine and vLLM (no engine-specific /metrics). usage:
six_cold.py --seed S [--words 127000] [--clients 6] [--max-tokens 128] [--base http://127.0.0.1:8001]"""
import argparse, json, os, random, threading, time
from urllib.request import Request, urlopen
p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True); p.add_argument("--words", type=int, default=127000)
p.add_argument("--clients", type=int, default=6); p.add_argument("--max-tokens", type=int, default=128)
p.add_argument("--base", default="http://127.0.0.1:8001"); p.add_argument("--model", default="DeepSeek V4.1 Flash")
a = p.parse_args()
key = os.environ.get("API_KEY") or os.environ.get("DSV41_API_KEY") or os.environ["LITELLM_MASTER_KEY"]
prompts = []
for k in range(a.clients):
    rng = random.Random(a.seed + k)
    words = [f"{rng.choice(('alpha', 'beta', 'gamma', 'delta', 'omega', 'kappa'))}{rng.randint(0, 99999)}" for _ in range(a.words)]
    prompts.append((words[0], "Here is a list of codes. Reply with only the FIRST code, nothing else.\n" + " ".join(words)))
res = [None] * a.clients
t0 = time.perf_counter()
def run(k):
    needle, prompt = prompts[k]
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    start = time.perf_counter(); first = None; text = []; usage = {}; n = 0
    with urlopen(Request(a.base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                         {"Authorization": "Bearer " + key, "Content-Type": "application/json"}), timeout=7200) as r:
        for line in r:
            if not line.startswith(b"data:"): continue
            d = line[5:].strip()
            if d == b"[DONE]": break
            o = json.loads(d)
            if o.get("usage"): usage = o["usage"]
            for c in o.get("choices", []):
                delta = c.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    n += 1
                    if first is None: first = time.perf_counter()
                    text.append(delta.get("content") or "")
    end = time.perf_counter()
    res[k] = dict(client=k, start_s=round(start - t0, 3), ttft_s=round(first - t0, 2) if first else None,
                  done_s=round(end - t0, 2), prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                  answer_ok=needle in "".join(text))
th = [threading.Thread(target=run, args=(k,)) for k in range(a.clients)]
for t in th: t.start()
for t in th: t.join()
wall = time.perf_counter() - t0
tt = sorted(r["ttft_s"] for r in res if r and r["ttft_s"])
tok = sum(r["prompt_tokens"] or 0 for r in res if r)
print(json.dumps(dict(kind="six_cold", seed=a.seed, words=a.words, wall_s=round(wall, 2), prompt_tokens=tok,
                      ttft_sorted=tt, ttft_mean=round(sum(tt) / len(tt), 2) if tt else None, last_ttft=tt[-1] if tt else None,
                      prefill_tok_s_to_last_first_token=round(tok / tt[-1]) if tt else None, rows=res)), flush=True)
