#!/usr/bin/env python3
"""Fresh prompts arriving during a 6-client decode wave (the mixed-step case of WW_HEAD_PARALLEL_MIXED).

Per wave: six 25.6k code-edit decoders (tools/edit_scaling.py prompts, restored from the prefix tier after the warm-up
wave, max_tokens --decode-tokens, greedy) stream with per-event timestamps. Once all six decode (+--lead s), the wave's
tails are sent one after another (--gap s between a tail's last token and the next send): cold random-code prompts of
`words` words with fixed seeds (same prompts on every boot), max_tokens --tail-tokens, greedy. Per tail: prompt tokens,
TTFT, the decoders' aggregate decode rate inside [send, first token] and the reference rate of the same wave outside
every tail window (all six decoding), content/reasoning hashes.

  tail_decode.py --base URL --waves "330,2600,5200;660,1300,4000" --seed 20261211 > out.jsonl
"""
import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

sys.path.insert(0, "/home/theo/llm/white-whale/tools")
import edit_scaling  # noqa: E402
import ww_env  # noqa: E402


def stream(url, key, body):
    """POST a streaming chat request; return (send, [(t, n_tokens_event)], usage, reasoning, content, finish)."""
    req = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **ww_env.auth_headers(key)})
    events, usage, finish, parts = [], None, None, {"r": [], "c": []}
    send = time.monotonic()
    with urlopen(req, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                continue
            ev = json.loads(data)
            if ev.get("error"):
                raise RuntimeError(ev["error"])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta") or {}
                r = d.get("reasoning_content") or d.get("reasoning") or ""
                c = d.get("content") or ""
                if r or c:
                    events.append(time.monotonic())
                    parts["r"].append(r)
                    parts["c"].append(c)
                finish = ch.get("finish_reason") or finish
    return send, events, usage, "".join(parts["r"]), "".join(parts["c"]), finish


def tail_body(words, seed, max_tokens):
    rng = random.Random(seed)
    w = [f"{rng.choice(('alpha', 'beta', 'gamma', 'delta', 'omega', 'kappa'))}{rng.randint(0, 99999)}" for _ in range(words)]
    prompt = "Here is a list of codes. Reply with only the FIRST code, nothing else.\n" + " ".join(w)
    return {"model": ww_env.model_id(), "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}


def decoder_body(start, max_tokens):
    return {"model": ww_env.model_id(), "stream": True, "stream_options": {"include_usage": True},
            "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": edit_scaling.prompt(start)}]}


def rate(decs, a, b):
    """Decoders' aggregate tokens/s in [a, b] (events scaled by each stream's tokens per event)."""
    if b <= a:
        return None
    tok = 0.0
    for d in decs:
        per = d["tokens"] / max(len(d["events"]), 1)
        tok += per * sum(1 for t in d["events"] if a <= t < b)
    return tok / (b - a)


def wave(url, key, w, tails, args):
    shift = 7 * w
    n = args.decoders
    starts = [50 + 60 * i + shift for i in range(n)]
    decs = [None] * n
    out_tails = []

    def run_tails():
        if not tails:
            return
        # wait until all six decoders stream
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            seen = [bool(firsts[i]) for i in range(n)]
            if all(seen):
                break
            time.sleep(0.05)
        time.sleep(args.lead)
        for k, words in enumerate(tails):
            seed = args.seed + 1000 * (w - args.warmup) + k
            s, ev, u, r, c, f = stream(url, key, tail_body(words, seed, args.tail_tokens))
            out_tails.append(dict(wave=w, idx=k, words=words, seed=seed, send=s, first=ev[0] if ev else None,
                                  end=ev[-1] if ev else None, prompt_tokens=(u or {}).get("prompt_tokens"),
                                  output=(u or {}).get("completion_tokens"), finish=f,
                                  reasoning_sha=hashlib.sha256(r.encode()).hexdigest(),
                                  content_sha=hashlib.sha256(c.encode()).hexdigest()))
            time.sleep(args.gap)

    # first-token watch: a shared list the decoder threads fill through their event lists
    firsts = [None] * n

    def run_dec_watch(i):
        body = decoder_body(starts[i], args.decode_tokens)
        req = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **ww_env.auth_headers(key)})
        events, usage, finish, parts = [], None, None, []
        send = time.monotonic()
        with urlopen(req, timeout=1800) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    continue
                ev = json.loads(data)
                if ev.get("error"):
                    raise RuntimeError(ev["error"])
                usage = ev.get("usage") or usage
                for ch in ev.get("choices", []):
                    d = ch.get("delta") or {}
                    t = (d.get("reasoning_content") or d.get("reasoning") or "") + "\x01" + (d.get("content") or "")
                    if t != "\x01":
                        events.append(time.monotonic())
                        parts.append(t)
                        if firsts[i] is None:
                            firsts[i] = events[0]
                    finish = ch.get("finish_reason") or finish
        decs[i] = dict(start=starts[i], send=send, events=events,
                       tokens=(usage or {}).get("completion_tokens", len(events)), finish=finish,
                       sha=hashlib.sha256("".join(parts).encode()).hexdigest())

    with ThreadPoolExecutor(7) as pool:
        futs = [pool.submit(run_dec_watch, i) for i in range(n)]
        tf = pool.submit(run_tails)
        for f in futs + [tf]:
            f.result()
    if not n:  # solo tails (the reference regime: no decoder in any step)
        for t in out_tails:
            t["ttft_s"] = round(t["first"] - t["send"], 4) if t["first"] else None
            for k in ("send", "first", "end"):
                t.pop(k, None)
            print(json.dumps(dict(kind="tail", solo=True, **t)), flush=True)
        return
    t0 = min(d["send"] for d in decs)
    all_on = max(d["events"][0] for d in decs)        # all decoders streaming from here
    first_end = min(d["events"][-1] for d in decs)     # until the first decoder finishes
    windows = [(t["send"], t["first"]) for t in out_tails if t["first"]]
    # reference: all-six-decoding time outside every tail window (its own decode included in neither)
    ref_tok = ref_s = 0.0
    edges = sorted([all_on, first_end] + [x for wdw in windows for x in wdw if all_on < x < first_end])
    for a, b in zip(edges, edges[1:]):
        if any(s <= a and b <= f for s, f in windows):
            continue
        r = rate(decs, a, b)
        if r is not None:
            ref_tok += r * (b - a)
            ref_s += b - a
    ref = ref_tok / ref_s if ref_s else None
    for t in out_tails:
        t["ttft_s"] = round(t["first"] - t["send"], 4) if t["first"] else None
        t["overlapped"] = bool(t["first"] and t["send"] >= all_on and t["first"] <= first_end)
        t["dec_tok_s_during"] = round(rate(decs, t["send"], t["first"]), 2) if t["first"] else None
        t["dec_ratio"] = round(t["dec_tok_s_during"] / ref, 4) if ref and t["dec_tok_s_during"] else None
        for k in ("send", "first", "end"):
            t[k + "_s"] = round(t.pop(k) - t0, 3) if t.get(k) else None
        print(json.dumps(dict(kind="tail", **t)), flush=True)
    print(json.dumps(dict(kind="wave", wave=w, tails=len(tails), ref_dec_tok_s=round(ref, 2) if ref else None,
                          ref_s=round(ref_s, 2), all_on_s=round(all_on - t0, 3), first_end_s=round(first_end - t0, 3),
                          dec_tokens=[d["tokens"] for d in decs], dec_finish=[d["finish"] for d in decs],
                          dec_sha=[d["sha"][:12] for d in decs],
                          whole_tok_s=round(sum(d["tokens"] for d in decs) / (max(d["events"][-1] for d in decs) - t0), 2))),
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=ww_env.base_url())
    ap.add_argument("--waves", default="330,2600,5200;660,1300,4000", help="';'-separated waves of ','-separated word counts")
    ap.add_argument("--warmup", type=int, default=1, help="tail-free waves first")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--decoders", type=int, default=6, help="0 = tails alone (solo reference hashes)")
    ap.add_argument("--decode-tokens", type=int, default=3000)
    ap.add_argument("--tail-tokens", type=int, default=64)
    ap.add_argument("--lead", type=float, default=2.0)
    ap.add_argument("--gap", type=float, default=1.5)
    args = ap.parse_args()
    key = os.environ.get("DSV41_API_KEY") or os.environ.get("API_KEY") or ww_env.client_key(args.base)
    url = args.base.rstrip("/") + "/v1/chat/completions"
    plan = [[]] * args.warmup + [[int(x) for x in w.split(",") if x] for w in args.waves.split(";")]
    for w, tails in enumerate(plan):
        wave(url, key, w, tails, args)


if __name__ == "__main__":
    main()
