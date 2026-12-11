#!/usr/bin/env python3
"""Multi-turn GSM8K quality probe: the turn-step quality co-gate (turn-steps review finding 1).

Single-turn probes (GSM8K / HumanEval / needles) have no assistant start in their last chunk, so with
WW_PREFIX_TURN_STEPS=1 they run the pre-flag steps and cannot see the new path (a wide prompt step starting at a
64-aligned clip off the chunk grid). Here every request is a few-shot conversation: E solved GSM8K items as
user / assistant turns (the gold answer as `#### N`; the local gsm8k-test.jsonl has bare answers, calculator
annotations are stripped where present), then the question. With the default 120 exemplars a prompt is ~8k tokens
with an assistant start every ~70 tokens, so a turn-step engine prefills it in ~7 clip steps (gap 1,024), the
flag-off engine in one step. Nothing is restored between questions (the prompts are
shorter than one chunk and differ before their last_prefix), so every request runs its full cold schedule.

  python3 -I quality_multiturn.py --out RUN.jsonl [--n 200] [--exemplars 120] [--conc 4] [--base URL]
  python3 -I quality_multiturn.py --out COLD.jsonl --n 6 --conc 1 --vary-exemplars   many-clip cold cost (solo)
  python3 -I quality_multiturn.py --compare A.jsonl B.jsonl     accuracy of both, answer and text agreement
  python3 -I quality_multiturn.py --out CHAIN.jsonl --chain 4 --n 200 --exemplars 8 [--conc 4]
                                                               chained: each conversation asks --chain questions in
                                                               turn and re-sends the model's OWN answers as the
                                                               history (own-output reuse, WW_IDLE_OWN_OUTPUT /
                                                               WW_PREFIX_OWN_OUTPUT_KV: plans/turn-ttft-round2.md
                                                               phase 2); index = chain * K + step, so --compare works

Greedy, thinking off (as the recipe probe), think_style none, max_tokens 512. Each line: index, gold, answer,
correct, prompt_tokens, sha256 of the text (chained runs also chain, step, restored = the usage's cached prompt
tokens). Key and base resolve as for the other tools (tools/ww_env.py).

The gold exemplars of the plain mode are not the model's own outputs, so they cannot see a restore of decode-written
KV (docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md section 2.3); `--chain` can: from the second question on,
every prompt holds the model's previous answers verbatim (thinking off: the template re-renders an answer as its text
and the end-of-sentence token, exactly the generated tokens when the text round-trips through the tokenizer).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import ww_env  # noqa: E402

EVAL = os.environ.get("EVALDATA", os.path.expanduser("~/dsv41-evaldata"))
SYSTEM = "Solve the math word problem. Reason step by step, then give the final answer on its own line as '#### <number>'."


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_num(ans: str) -> str:
    return ans.split("####")[-1].strip().replace(",", "")


def clean_solution(ans: str) -> str:
    body, _, final = ans.rpartition("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\n#### {final.strip()}" if body else f"#### {final.strip()}"


def last_number(text: str) -> str | None:
    m = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?[\d,]*\.?\d+", text)
    if not m:
        return None
    x = m[-1].replace(",", "").rstrip(".")
    try:
        f = float(x)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return x


def messages(items, exemplars, q):
    msgs = [{"role": "system", "content": SYSTEM}]
    for e in exemplars:
        msgs += [{"role": "user", "content": e["question"]}, {"role": "assistant", "content": clean_solution(e["answer"])}]
    msgs.append({"role": "user", "content": q["question"]})
    return msgs


def ask(base, key, model, msgs, max_tokens):
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": max_tokens, "think_style": "none",
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **ww_env.auth_headers(key)})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    msg = out["choices"][0]["message"]
    return (msg.get("content") or ""), out.get("usage", {}), time.time() - t0


def cached_tokens(usage) -> int | None:
    """Prompt tokens the engine restored (OpenAI usage: prompt_tokens_details.cached_tokens)."""
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens")


def chain_messages(exemplars, history, q):
    """A chained request: the system prompt, the exemplars, the chain's earlier questions with the model's own answers,
    then the question."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for e in exemplars:
        msgs += [{"role": "user", "content": e["question"]}, {"role": "assistant", "content": clean_solution(e["answer"])}]
    for question, answer in history:
        msgs += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    msgs.append({"role": "user", "content": q["question"]})
    return msgs


def run_chain(args):
    """`--chain K`: n questions in n / K conversations of K questions each; inside a conversation the requests are
    sequential and each re-sends the model's own earlier answers; conversations run --conc at a time."""
    items = load(os.path.join(EVAL, "gsm8k-test.jsonl"))
    ex = items[args.exemplar_start:args.exemplar_start + args.exemplars]
    qs = items[:args.n]
    k = args.chain
    chains = [list(range(c * k, min((c + 1) * k, len(qs)))) for c in range((len(qs) + k - 1) // k)]
    base = args.base or ww_env.base_url()
    key = ww_env.client_key(base)
    model = args.model or ww_env.model_id()

    def one_chain(c):
        history, rows = [], []
        for step, i in enumerate(chains[c]):
            text, usage, s = ask(base, key, model, chain_messages(ex, history, qs[i]), args.max_tokens)
            g, a = gold_num(qs[i]["answer"]), last_number(text)
            rows.append(dict(index=i, chain=c, step=step, gold=g, answer=a, correct=a is not None and float(a) == float(g),
                             prompt_tokens=usage.get("prompt_tokens"), restored=cached_tokens(usage),
                             output_tokens=usage.get("completion_tokens"), seconds=round(s, 3),
                             sha256=hashlib.sha256(text.encode()).hexdigest()[:12], text=text))
            history.append((qs[i]["question"], text))
        return rows

    with ThreadPoolExecutor(args.conc) as pool, open(args.out, "w") as f:
        rows = []
        for rs in pool.map(one_chain, range(len(chains))):
            for r in rs:
                rows.append(r)
                f.write(json.dumps(r) + "\n")
        n_ok = sum(r["correct"] for r in rows)
        later = [r for r in rows if r["step"] > 0]
        summ = dict(summary=True, n=len(rows), correct=n_ok, accuracy=round(n_ok / len(rows), 4), chain=k,
                    exemplars=args.exemplars, chained_correct=sum(r["correct"] for r in later), chained_n=len(later),
                    prompt_tokens_mean=round(sum(r["prompt_tokens"] or 0 for r in rows) / len(rows)))
        f.write(json.dumps(summ) + "\n")
    print(json.dumps(summ))


def run(args):
    items = load(os.path.join(EVAL, "gsm8k-test.jsonl"))
    ex = items[args.exemplar_start:args.exemplar_start + args.exemplars]
    qs = items[:args.n]
    # --vary-exemplars: question i gets the window shifted by i (a different first exemplar, so no two prompts share
    # a stored prefix: every request is a full cold prefill; the many-clip cold-cost probe, run with --conc 1)
    exs = [items[args.exemplar_start + i:args.exemplar_start + i + args.exemplars] if args.vary_exemplars else ex
           for i in range(len(qs))]
    base = args.base or ww_env.base_url()
    key = ww_env.client_key(base)
    model = args.model or ww_env.model_id()

    def one(i):
        text, usage, s = ask(base, key, model, messages(items, exs[i], qs[i]), args.max_tokens)
        g, a = gold_num(qs[i]["answer"]), last_number(text)
        return dict(index=i, gold=g, answer=a, correct=a is not None and float(a) == float(g),
                    prompt_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                    seconds=round(s, 3), sha256=hashlib.sha256(text.encode()).hexdigest()[:12], text=text)

    with ThreadPoolExecutor(args.conc) as pool, open(args.out, "w") as f:
        rows = []
        for r in pool.map(one, range(len(qs))):
            rows.append(r)
            f.write(json.dumps(r) + "\n")
        n_ok = sum(r["correct"] for r in rows)
        summ = dict(summary=True, n=len(rows), correct=n_ok, accuracy=round(n_ok / len(rows), 4),
                    exemplars=args.exemplars, prompt_tokens_mean=round(sum(r["prompt_tokens"] or 0 for r in rows) / len(rows)))
        f.write(json.dumps(summ) + "\n")
    print(json.dumps(summ))


def compare(a, b):
    ra = {r["index"]: r for r in load(a) if "index" in r}
    rb = {r["index"]: r for r in load(b) if "index" in r}
    common = sorted(set(ra) & set(rb))
    same_text = sum(ra[i]["sha256"] == rb[i]["sha256"] for i in common)
    same_ans = sum(ra[i]["answer"] == rb[i]["answer"] for i in common)
    flips = [(i, ra[i]["correct"], rb[i]["correct"]) for i in common if ra[i]["correct"] != rb[i]["correct"]]
    print(json.dumps(dict(n=len(common), acc_a=sum(ra[i]["correct"] for i in common), acc_b=sum(rb[i]["correct"] for i in common),
                          same_text=same_text, same_answer=same_ans,
                          a_only_correct=[i for i, x, y in flips if x], b_only_correct=[i for i, x, y in flips if y])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--exemplars", type=int, default=120)
    p.add_argument("--exemplar-start", type=int, default=1000)
    p.add_argument("--conc", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--vary-exemplars", action="store_true", help="shift the exemplar window per question (all cold)")
    p.add_argument("--chain", type=int, default=0,
                   help="K > 1: conversations of K questions that re-send the model's own answers (own-output reuse)")
    p.add_argument("--base")
    p.add_argument("--model")
    a = p.parse_args()
    if a.compare:
        compare(*a.compare)
    elif a.out and a.chain > 1:
        run_chain(a)
    elif a.out:
        run(a)
    else:
        p.error("--out or --compare")


if __name__ == "__main__":
    main()
