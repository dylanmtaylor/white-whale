#!/usr/bin/env python3
"""Repeat the published 25.6k code edits and record per-stream timing and output identity.

Default: the published fixture (a 700-function module, 25,625 prompt tokens, 1,500 output tokens, every client the same
module, so the prompts share all but their last line). The decode matrix (benchmarks/harness/decode.sh FUNCTIONS= /
DISTINCT=1) sizes the module with --functions and gives every client its own module with --distinct, so no two
clients share a prefix: a client-specific first line and argument names, the same kind of code and edit request.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from threading import Barrier
from time import monotonic
from urllib.request import Request, urlopen
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tools/ww_env.py, also under python3 -I
import ww_env  # noqa: E402  (WW_PORT / WW_BASE / WW_MODEL_DIR defaults)

PUBLISHED_FUNCTIONS = 700
PUBLISHED_PROMPT_TOKENS = 25625
EDITED = 41  # functions requested per edit: func_<start> through func_<start + 40>
# --distinct: client c's argument names (one token each, so the clients' prompts are the same size)
DISTINCT_ARGS = [("x", "y"), ("a", "b"), ("u", "v"), ("m", "n"), ("p", "q"), ("s", "t")]


def prompt(start, functions=PUBLISHED_FUNCTIONS, client=None):
    """The edit request for func_<start>..func_<start+40> of a `functions`-function module.

    client None: the published module (shared by every client). client c: c's own module (first line and argument
    names differ from every other client's, so the prompts share no prefix beyond the chat template's first tokens).
    """
    a, b = ("x", "y") if client is None else DISTINCT_ARGS[client]
    funcs = [
        f"def func_{i}({a}, {b}):\n    result = {a} * {i} + {b}\n    if result > {i * 3}:\n"
        f"        return result - {i}\n    return result\n"
        for i in range(functions)
    ]
    head = "Here is a Python module:\n\n" if client is None else f"Here is the Python module service_{client}.py:\n\n"
    return (head + "\n".join(funcs)
            + f"\n\nRewrite func_{start} through func_{start + 40} with type hints and a one-line docstring each. Output only code.")


def start_of(client, shift, functions=PUBLISHED_FUNCTIONS):
    """First requested function of `client` in a wave shifted by `shift` (the published 50 + 60 * client + shift,
    wrapped so the 41 requested functions exist in a smaller module)."""
    return (50 + 60 * client + shift) % (functions - EDITED + 1)


def stream(url, key, start, text, barrier, max_tokens=1500, expect_prompt=PUBLISHED_PROMPT_TOKENS,
           require_function=True):
    body = {"model": ww_env.model_id(), "stream": True, "stream_options": {"include_usage": True},
            "max_tokens": max_tokens, "temperature": 0, "messages": [{"role": "user", "content": text}]}
    req = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **ww_env.auth_headers(key)})
    usage = finish = first = None
    done = False
    chunks = {"reasoning": [], "content": []}
    barrier.wait(timeout=30)
    began = monotonic()
    with urlopen(req, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                continue
            event = json.loads(data)
            if event.get("error"):
                raise ValueError(f"inference stream error at function {start}: {event['error']!r}")
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice["delta"]
                thought = delta.get("reasoning_content") or delta.get("reasoning")
                answer = delta.get("content")
                if first is None and (answer or thought):
                    first = monotonic()
                if answer:
                    chunks["content"].append(answer)
                if thought:
                    chunks["reasoning"].append(thought)
                finish = choice.get("finish_reason") or finish
    end = monotonic()
    if first is None or not done or finish != "length" or not usage or usage["completion_tokens"] != max_tokens:
        raise ValueError(f"incomplete edit at function {start}, finish={finish!r}, usage={usage!r}")
    result = dict(start_function=start, prompt_sha256=sha256(text.encode()).hexdigest(),
                  usage=usage, first=first, end=end, began=began)
    for k, parts in chunks.items():
        encoded = "".join(parts).encode()
        result[k + "_sha256"] = sha256(encoded).hexdigest()
        result[k + "_bytes"] = len(encoded)
    result["first_function_present"] = f"def func_{start}(".encode() in "".join(chunks["content"]).encode()
    if (expect_prompt and usage["prompt_tokens"] != expect_prompt) or (require_function
                                                                       and not result["first_function_present"]):
        raise ValueError(f"mismatched prompt length or missing requested function {start}")
    return result


def wave(url, key, clients, shift=0, functions=PUBLISHED_FUNCTIONS, distinct=False, max_tokens=1500,
         expect_prompt=PUBLISHED_PROMPT_TOKENS):
    # `shift` moves every client's requested range so each wave asks for
    # different functions (distinct completions; see --vary).
    starts = [start_of(i, shift, functions) for i in range(clients)]
    barrier = Barrier(clients)
    with ThreadPoolExecutor(max_workers=clients) as pool:
        # --distinct (the decode matrix): a reply that does not start the requested function still decoded its
        # max_tokens; the check is recorded per row (first_function_present), not enforced
        futures = [pool.submit(stream, url, key, s, prompt(s, functions, i if distinct else None), barrier,
                               max_tokens, expect_prompt, not distinct)
                   for i, s in enumerate(starts)]
        rows = [f.result() for f in futures]
    for i, r in enumerate(rows):
        r["client"] = i
    tokens = sum(r["usage"]["completion_tokens"] for r in rows)
    earliest = min(r["began"] for r in rows)
    latest = max(r["end"] for r in rows)
    durations = [r["end"] - r["first"] for r in rows]
    shared = latest - min(r["first"] for r in rows)
    overlap = min(r["end"] for r in rows) - max(r["first"] for r in rows)
    if overlap <= 0:
        raise RuntimeError("streams did not overlap")
    for r in rows:
        # per-client decode rate: tokens after the first one over first token -> last byte
        r["client_tok_s"] = (r["usage"]["completion_tokens"] - 1) / max(r["end"] - r["first"], 1e-9)
        for k in ["began", "first", "end"]:
            r[k + "_s"] = r.pop(k) - earliest
    return dict(upstream_tok_s=tokens/max(durations), shared_tok_s=(tokens-clients)/shared,
                whole_wave_tok_s=tokens/(latest-earliest), overlap_s=overlap, rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clients", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--waves", type=int, default=7, help="first wave is warm-up")
    parser.add_argument("--base", default=ww_env.base_url())
    parser.add_argument("--vary", type=int, default=0,
                        help="shift the requested functions by this many per wave, so output-class "
                             "comparisons average over distinct completions (0 = same prompts every wave)")
    parser.add_argument("--functions", type=int, default=PUBLISHED_FUNCTIONS,
                        help="functions in the module, i.e. the prompt size (~36.6 tokens each; default 700 = the "
                             "published 25,625-token fixture)")
    parser.add_argument("--distinct", action="store_true",
                        help="every client its own module (no shared prefix between clients); the requested-function "
                             "check is then recorded per row (first_function_present), not enforced")
    parser.add_argument("--max-tokens", type=int, default=1500,
                        help="output tokens per request; every request must stop on this length")
    parser.add_argument("--expect-prompt-tokens", type=int, default=None,
                        help="required usage.prompt_tokens per request (default: 25,625 for the published fixture, "
                             "otherwise not checked, only recorded; 0 = never checked)")
    args = parser.parse_args(argv)
    if args.waves < 1:
        parser.error("--waves must be positive")
    if args.functions < EDITED + 1:
        parser.error(f"--functions must be at least {EDITED + 1}")
    if args.max_tokens < 2:
        parser.error("--max-tokens must be at least 2")
    expect = args.expect_prompt_tokens
    if expect is None:
        expect = PUBLISHED_PROMPT_TOKENS if args.functions == PUBLISHED_FUNCTIONS and not args.distinct else 0
    key = os.environ.get("DSV41_API_KEY") or os.environ["API_KEY"]
    url = args.base.rstrip("/") + "/v1/chat/completions"
    for idx in range(args.waves):
        print(json.dumps(dict(wave=idx, warmup=not idx, functions=args.functions, distinct=args.distinct,
                              max_tokens=args.max_tokens,
                              **wave(url, key, args.clients, idx * args.vary, args.functions, args.distinct,
                                     args.max_tokens, expect))), flush=True)


if __name__ == "__main__":
    main()
