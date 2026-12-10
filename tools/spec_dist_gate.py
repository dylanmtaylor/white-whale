#!/usr/bin/env python3
"""Distribution gate for WW_SPEC_SAMPLING (spec-sampling bracket plan, section 2d).

Two arms sample the same target distribution p by different routes (flag off: greedy draft + plain rule; flag on:
sampled draft + exact speculative-sampling rule). One moderate-entropy prompt, thinking off, `max_tokens` 6,
temperature 1, a distinct `seed` per request (0..N-1, the same seeds in both arms). Token 1 comes from the prefill
(no draft involved); tokens 2-4 are produced by verified rounds. Per position, a chi-square homogeneity test between
the arms over the pooled top categories (+ "other" and "end" for outputs that stop before that position) must give
p > 0.01 at positions 2, 3 and 4. A failure is a defect, not noise.

  # on a running engine (the key resolves as for the other tools): arm off, arm on, then the test
  python3 tools/spec_dist_gate.py collect --label off --set '{}' --out dist-off.jsonl
  python3 tools/spec_dist_gate.py collect --label on --set '{"WW_SPEC_SAMPLING": "1"}' --out dist-on.jsonl
  uv run --with tokenizers==0.22.2 python3 tools/spec_dist_gate.py test dist-off.jsonl dist-on.jsonl

`collect` resets the runtime flags (`POST /admin/flags/reset`), applies `--set` and verifies it with `GET`, then sends
the requests sequentially (C1). `test` re-tokenises the outputs with the checkpoint tokenizer (`tokenizers` package;
re-tokenising the decoded text is the same map in both arms, so the test stays a homogeneity test of the outputs).
Exit 0 pass, 1 fail, 2 usage / setup error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from urllib.request import Request, urlopen

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ww_env  # noqa: E402

PROMPT = "Write one sentence about a lighthouse keeper."
POSITIONS = (2, 3, 4)
ALPHA = 0.01


def _post(base, key, path, body):
    req = Request(base.rstrip("/") + path, json.dumps(body).encode(),
                  {"Content-Type": "application/json", **ww_env.auth_headers(key)})
    with urlopen(req, timeout=600) as r:
        return json.load(r)


def _get(base, key, path):
    with urlopen(Request(base.rstrip("/") + path, headers=ww_env.auth_headers(key)), timeout=60) as r:
        return json.load(r)


def collect(a) -> int:
    key = ww_env.client_key(a.base)
    want = json.loads(a.set)
    _post(a.base, key, "/admin/flags/reset", {})
    if want:
        _post(a.base, key, "/admin/flags", {"set": want})
    flags = _get(a.base, key, "/admin/flags")
    cur = flags.get("current") or flags.get("flags") or {}
    for k, v in want.items():
        got = cur.get(k) if isinstance(cur, dict) else None
        if isinstance(cur, dict) and (got or "") != v:
            print(f"flag {k}: wanted {v!r}, GET shows {got!r}", file=sys.stderr)
            return 2
    t0 = time.time()
    with open(a.out, "w") as f:
        for s in range(a.seed0, a.seed0 + a.n):
            body = {"model": a.model, "temperature": a.temperature, "seed": s, "max_tokens": a.max_tokens,
                    "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": a.prompt}]}
            d = _post(a.base, key, "/v1/chat/completions", body)
            ch = d["choices"][0]
            f.write(json.dumps(dict(label=a.label, seed=s, content=ch["message"].get("content") or "",
                                    finish=ch.get("finish_reason"),
                                    completion_tokens=(d.get("usage") or {}).get("completion_tokens"))) + "\n")
    print(f"{a.label}: {a.n} requests in {time.time() - t0:.0f} s, flags {json.dumps(want)}", file=sys.stderr)
    return 0


# ---------------------------------------------------------------------------------------------- statistics
def gammq(s: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(s, x) (Numerical Recipes: series below s + 1, continued fraction above)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(s)
    if x < s + 1:
        ap, total, delta = s, 1.0 / s, 1.0 / s
        for _ in range(10000):
            ap += 1
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-x + s * math.log(x) - gln))
    b = x + 1 - s
    c, d = 1e300, 1 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - s)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(-x + s * math.log(x) - gln) * h


def homogeneity(ca: Counter, cb: Counter, top: int = 20, min_pooled: int = 10):
    """Chi-square homogeneity of two category counts: the pooled top categories with >= min_pooled observations
    (at most `top`), the rest folded into "other" (kept when it has observations). Returns (chi2, df, p, table)."""
    pooled = ca + cb
    keep = [c for c, n in pooled.most_common(top) if n >= min_pooled]
    rows = [(c, ca[c], cb[c]) for c in keep]
    oa, ob = sum(ca.values()) - sum(r[1] for r in rows), sum(cb.values()) - sum(r[2] for r in rows)
    if oa + ob:
        rows.append(("<other>", oa, ob))
    na, nb = sum(r[1] for r in rows), sum(r[2] for r in rows)
    n = na + nb
    chi2 = 0.0
    for _, x, y in rows:
        t = x + y
        for obs, tot in ((x, na), (y, nb)):
            e = t * tot / n
            chi2 += (obs - e) ** 2 / e if e else 0.0
    df = len(rows) - 1
    p = gammq(df / 2, chi2 / 2) if df > 0 else 1.0
    return chi2, df, p, rows


def token_lists(path, tok):
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out.append(tok.encode(r["content"], add_special_tokens=False).ids)
    return out


def test(a) -> int:
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
    except ImportError:
        print("needs the tokenizers package: uv run --with tokenizers==0.22.2 python3 tools/spec_dist_gate.py test ...",
              file=sys.stderr)
        return 2
    tok = Tokenizer.from_file(a.tokenizer)
    ta, tb = token_lists(a.a, tok), token_lists(a.b, tok)
    res, ok = [], True
    for pos in POSITIONS:
        def cat(ids):
            return str(ids[pos - 1]) if len(ids) >= pos else "<end>"
        ca, cb = Counter(cat(x) for x in ta), Counter(cat(x) for x in tb)
        chi2, df, p, rows = homogeneity(ca, cb)
        names = {r[0]: (tok.decode([int(r[0])]) if r[0].isdigit() else r[0]) for r in rows}
        res.append(dict(position=pos, chi2=round(chi2, 3), df=df, p=p, passed=p > ALPHA,
                        rows=[[names[c], x, y] for c, x, y in rows]))
        ok &= p > ALPHA
        print(f"token {pos}: chi2 {chi2:.2f} df {df} p {p:.4f} {'pass' if p > ALPHA else 'FAIL'}", file=sys.stderr)
    first = Counter(x[0] for x in ta if x), Counter(x[0] for x in tb if x)
    chi1, df1, p1, _ = homogeneity(Counter(map(str, first[0].elements())), Counter(map(str, first[1].elements())))
    print(f"token 1 (prefill, no draft; reference): chi2 {chi1:.2f} df {df1} p {p1:.4f}", file=sys.stderr)
    print(json.dumps(dict(a=a.a, b=a.b, n_a=len(ta), n_b=len(tb), alpha=ALPHA, passed=ok, positions=res,
                          token1=dict(chi2=round(chi1, 3), df=df1, p=p1)), ensure_ascii=False))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--base", default=ww_env.base_url())
    c.add_argument("--model", default=ww_env.model_id())
    c.add_argument("--label", required=True)
    c.add_argument("--set", default="{}", help='runtime flags for the arm, e.g. {"WW_SPEC_SAMPLING": "1"}')
    c.add_argument("--n", type=int, default=1000)
    c.add_argument("--seed0", type=int, default=0)
    c.add_argument("--max-tokens", type=int, default=6)
    c.add_argument("--temperature", type=float, default=1.0)
    c.add_argument("--prompt", default=PROMPT)
    c.add_argument("--out", required=True)
    t = sub.add_parser("test")
    t.add_argument("a")
    t.add_argument("b")
    t.add_argument("--tokenizer", default=ww_env.model_file("tokenizer.json"))
    a = ap.parse_args(argv)
    return collect(a) if a.cmd == "collect" else test(a)


if __name__ == "__main__":
    sys.exit(main())
