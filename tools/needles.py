"""Needle retrieval at long context: a passphrase hidden at several depths of a
random-code context must be repeated back (greedy). Exercises the decode-time
indexer (the answer tokens attend to the needle's compressed rows).

--own-turn (own-output reuse, plans/turn-ttft-round2.md phase 2): two turns per
depth, thinking off. Turn 1 asks the model to copy the first 40 codes of the
list (its own output, ~400 tokens); turn 2 re-sends that answer as the history
and asks for the passphrase (a needle in the document) and the 7th code of its
own answer (a fact only its output holds). With WW_PREFIX_OWN_OUTPUT_KV=1 turn 2
restores the decode-written state of turn 1; with WW_IDLE_OWN_OUTPUT the exact
re-prefill. Both answers must be right."""
import argparse
import json
import random
import time
from urllib.request import Request, urlopen

from six_streams import MODEL, api_keys
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tools/ww_env.py, also under python3 -I
import ww_env  # noqa: E402  (WW_PORT / WW_BASE / WW_MODEL_DIR defaults)
import think_styles  # noqa: E402  (--think-style)

WORDS = ("amber", "basil", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper",
         "kestrel", "lagoon", "meadow", "nectar", "orchid", "pepper", "quartz", "raven", "saffron", "tundra")


def messages(prompt, system=""):
    """The request's messages: the user prompt, behind a system message only when `system` is non-empty (the plain
    probe's body is unchanged)."""
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]


def ask(base, key, prompt, max_tokens=400, system="", style=think_styles.NONE, history=None, thinking=None):
    # think_style named explicitly: "none" stays plain on an engine whose WW_THINK_STYLE is terse (production)
    msgs = messages(prompt, system)
    if history:  # [(user, assistant)] before the prompt (--own-turn)
        head = [m for m in msgs if m["role"] == "system"]
        turns = [m for u, a in history for m in ({"role": "user", "content": u}, {"role": "assistant", "content": a})]
        msgs = head + turns + [{"role": "user", "content": prompt}]
    body = {"model": MODEL, "messages": msgs, "max_tokens": max_tokens,
            "temperature": 0, "think_style": style}
    if thinking is not None:
        body["chat_template_kwargs"] = {"thinking": thinking, "enable_thinking": thinking}
    req = Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urlopen(req, timeout=3600) as resp:
        out = json.load(resp)
    return out["choices"][0]["message"].get("content") or ""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default=ww_env.base_url())
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--words", type=int, default=32000)
    p.add_argument("--depths", default="0.05,0.3,0.5,0.7,0.95")
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--think-style", choices=tuple(think_styles.STYLES), default=think_styles.NONE,
                   help="system instruction from tools/think_styles.py (none = no system message, as before)")
    p.add_argument("--own-turn", action="store_true",
                   help="two turns per depth: copy 40 codes, then passphrase + the 7th code of that answer")
    args = p.parse_args()
    system = think_styles.text(args.think_style)
    key, _ = api_keys(False)
    hits = 0
    depths = [float(d) for d in args.depths.split(",")]
    for i, depth in enumerate(depths):
        rng = random.Random(args.seed * 100 + i)
        codes = [f"{rng.choice(('alpha', 'beta', 'gamma', 'delta', 'omega', 'kappa'))}{rng.randint(0, 99999)}"
                 for _ in range(args.words)]
        secret = "-".join(rng.choice(WORDS) for _ in range(4)) + f"-{rng.randint(100, 999)}"
        at = int(depth * len(codes))
        text = " ".join(codes[:at]) + f"\nThe secret passphrase is {secret}.\n" + " ".join(codes[at:])
        if args.own_turn:
            hits += own_turn(args, key, system, depth, text, secret)
            continue
        prompt = ("Here is a list of codes with one hidden sentence.\n" + text +
                  "\n\nWhat is the secret passphrase? Reply with the passphrase only.")
        t = time.perf_counter()
        answer = ask(args.base, key, prompt, args.max_tokens, system, args.think_style)
        ok = secret in answer
        hits += ok
        print(json.dumps(dict(depth=depth, words=args.words, ok=ok, secret=secret, answer=answer.strip()[:80],
                              seconds=round(time.perf_counter() - t, 1))), flush=True)
    print(json.dumps(dict(kind="summary", words=args.words, hits=hits, of=len(depths), think_style=args.think_style)),
          flush=True)


def own_turn(args, key, system, depth, text, secret) -> int:
    """--own-turn: turn 1 copies codes (the model's own output), turn 2 asks for the passphrase and a code of that
    output. Returns 1 when both are right."""
    first = ("Here is a list of codes with one hidden sentence.\n" + text +
             "\n\nCopy the first 40 codes of the list, separated by single spaces, and nothing else.")
    t = time.perf_counter()
    copied = ask(args.base, key, first, max(args.max_tokens, 600), system, args.think_style, thinking=False)
    words = copied.split()
    second = ("What is the secret passphrase in the list? And what is the 7th code in your previous answer? "
              "Reply exactly as: <passphrase>; <code>")
    answer = ask(args.base, key, second, args.max_tokens, system, args.think_style, history=[(first, copied)],
                 thinking=False)
    own_fact = words[6] if len(words) > 6 else None
    ok_needle, ok_own = secret in answer, own_fact is not None and own_fact in answer
    print(json.dumps(dict(depth=depth, words=args.words, ok=ok_needle and ok_own, needle=ok_needle, own_fact=ok_own,
                          secret=secret, expected_code=own_fact, answer=answer.strip()[:120],
                          seconds=round(time.perf_counter() - t, 1))), flush=True)
    return int(ok_needle and ok_own)


if __name__ == "__main__":
    main()
