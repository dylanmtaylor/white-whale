"""r81: agents-pattern probe for DS4_PROMPT_ORDER. Five agent clients run turns on growing single-message histories
(base ~6.4k tokens, each turn appends a new 1.6k-9k-token suffix, so the next turn restores the previous turn's
checkpoints and prefills the rest; 64 output tokens (tool-call sized), 2 s tool time; r81 BC1M ran the first version:
300 output tokens, turns classified by start time). After --lead s of steady turns one cold long
prompt (--long-words, 127000 ~ 404k tokens) arrives. The probe runs until the long prompt's response ends plus --tail s.
Prints one JSON line per request (kind short / long) and a summary line: long TTFT, short-turn TTFT mean / p50 / max for
turns whose wait for the first token overlaps the long prompt's ("during", plus their mean turn latency), and for the
turns that ended before the long prompt arrived ("before").
usage: agents_probe.py --seed S [--agents 5] [--long-words 127000] [--lead 20] [--tail 5]"""
import argparse, json, os, random, statistics, threading, time
from urllib.request import Request, urlopen
p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True); p.add_argument("--agents", type=int, default=5)
p.add_argument("--long-words", type=int, default=127000); p.add_argument("--base-words", type=int, default=2000)
p.add_argument("--suffix-words", default="500,2800"); p.add_argument("--max-tokens", type=int, default=64)
p.add_argument("--think", type=float, default=2.0); p.add_argument("--lead", type=float, default=20.0)
p.add_argument("--tail", type=float, default=5.0); p.add_argument("--limit", type=float, default=900.0)
p.add_argument("--base", default="http://127.0.0.1:8001"); p.add_argument("--model", default="DeepSeek V4.1 Flash")
a = p.parse_args()
key = os.environ.get("API_KEY") or os.environ.get("DSV41_API_KEY") or os.environ["LITELLM_MASTER_KEY"]
lo, hi = (int(x) for x in a.suffix_words.split(","))
def words(rng, n):
    return " ".join(f"{rng.choice(('alpha', 'beta', 'gamma', 'delta', 'omega', 'kappa'))}{rng.randint(0, 99999)}" for _ in range(n))
HEAD = "Here is a growing list of codes. Reply with the LAST code of the list and one sentence about it.\n"
t0 = time.perf_counter(); lock = threading.Lock(); out = []; state = {"long_start": None, "long_first": None, "long_done": None, "stop": False}
def emit(rec):
    with lock:
        out.append(rec); print(json.dumps(rec), flush=True)
def request(text, max_tokens):
    body = {"model": a.model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    start = time.perf_counter(); first = None; usage = {}; err = None
    try:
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
                    if first is None and (dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")):
                        first = time.perf_counter()
    except Exception as e:
        err = repr(e)[:300]
    return start, first, time.perf_counter(), usage, err
def agent(i):
    rng = random.Random(a.seed * 1000 + i); hist = HEAD + words(rng, a.base_words); turn = 0
    while not state["stop"] and time.perf_counter() - t0 < a.limit:
        s, f, e, u, err = request(hist, a.max_tokens)
        emit(dict(kind="short", agent=i, turn=turn, start_s=round(s - t0, 3), ttft_s=round(f - s, 3) if f else None,
                  first_s=round((f or e) - t0, 3), done_s=round(e - t0, 3), prompt_tokens=u.get("prompt_tokens"), error=err))
        turn += 1
        time.sleep(a.think)
        hist += " " + words(rng, rng.randint(lo, hi))
def long_req():
    time.sleep(a.lead)
    rng = random.Random(a.seed * 1000 + 999)
    text = "Here is a list of codes. Reply with only the FIRST code, nothing else.\n" + words(rng, a.long_words)
    state["long_start"] = time.perf_counter()
    s, f, e, u, err = request(text, 16)
    state["long_first"] = f or e; state["long_done"] = e
    emit(dict(kind="long", start_s=round(s - t0, 2), ttft_s=round(f - s, 2) if f else None, done_s=round(e - t0, 2),
              prompt_tokens=u.get("prompt_tokens"), error=err))
    time.sleep(a.tail); state["stop"] = True
th = [threading.Thread(target=agent, args=(i,)) for i in range(a.agents)] + [threading.Thread(target=long_req)]
for t in th: t.start()
for t in th: t.join()
lg = [r for r in out if r["kind"] == "long"][0]
def st(rows):
    x = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
    return dict(n=len(rows), mean=round(statistics.mean(x), 3) if x else None, p50=round(statistics.median(x), 3) if x else None,
                max=round(max(x), 3) if x else None)
sh = [r for r in out if r["kind"] == "short"]
# during: the turn waited for its first token while the long prompt waited for its own (the two waits overlap);
# before: turns (not the cold first one) that ended before the long prompt arrived
ls_, lf_ = lg["start_s"], lg["start_s"] + (lg["ttft_s"] or 0)
dur = [r for r in sh if r["start_s"] < lf_ and r["first_s"] > ls_]
bef = [r for r in sh if r["turn"] > 0 and r["done_s"] <= ls_]
lat = [r["done_s"] - r["start_s"] for r in dur]
print(json.dumps(dict(kind="agents_summary", seed=a.seed, long_ttft_s=lg["ttft_s"], long_tokens=lg["prompt_tokens"],
                      during=st(dur), during_turn_latency_mean=round(statistics.mean(lat), 3) if lat else None,
                      before=st(bef), turns=len(sh), errors=sum(1 for r in out if r.get("error")))), flush=True)
