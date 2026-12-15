"""100k needle output-class probe (r78 bisect tool, r79 identity gate). Sends the tools/needles.py prompts (same seed and
depths) and prints one JSON line per depth with the content and reasoning hashes (first 12 hex digits of SHA-256) and
the completion token count, so two images or settings can be compared beyond pass / fail.

The reference (r68c = r71 = r74 = r75 = r77 with WW_CUBLAS_WORKSPACE_MIB=32 or unset, r78 / r79), seed 3901,
32,000 words (~101k tokens), 400 tokens, greedy:
  depth 0.3   content 8cc7e58933b4                         reasoning 435d90451b4e
  depth 0.95  content 4a6fdf5d7a52 (the passphrase)        reasoning 99aebefcbe6c
  (the 1214 pack, session pack-1214 2026-12-14; the 1017 class was e3b0c44298fc (empty, finish length) /
  061524684184 and 4a6fdf5d7a52 / c7a81ed537b4)
r76 / r77 with the 8 MiB cuBLAS workspace gave bad6440fb197 / a225ed9fcac7 (depth 0.3 answered, 0.95 empty).

usage: needle_hash.py [--seed 3901] [--words 32000] [--depths 0.3,0.95] [--max-tokens 400] [--base http://127.0.0.1:8001]"""
import argparse, hashlib, json, random, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
sys.path.insert(0, str(Path(__file__).resolve().parent))
from six_streams import MODEL, api_keys  # noqa: E402
from needles import WORDS  # noqa: E402
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tools/ww_env.py, also under python3 -I
import ww_env  # noqa: E402  (WW_PORT / WW_BASE / WW_MODEL_DIR defaults)

# (content, reasoning) per depth for seed 3901, 32,000 words, 400 tokens
REFERENCE = {0.3: ("8cc7e58933b4", "435d90451b4e"), 0.95: ("4a6fdf5d7a52", "99aebefcbe6c")}  # 1214 pack (2026-12-14)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3901); p.add_argument("--words", type=int, default=32000)
    p.add_argument("--depths", default="0.3,0.95"); p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--base", default=ww_env.base_url())
    a = p.parse_args(); key, _ = api_keys(False)
    for depth in (float(d) for d in a.depths.split(",")):
        i = [0.05, 0.3, 0.5, 0.7, 0.95].index(depth)  # needles.py seeds by the depth's index in its default list
        rng = random.Random(a.seed * 100 + i)
        codes = [f"{rng.choice(('alpha', 'beta', 'gamma', 'delta', 'omega', 'kappa'))}{rng.randint(0, 99999)}" for _ in range(a.words)]
        secret = "-".join(rng.choice(WORDS) for _ in range(4)) + f"-{rng.randint(100, 999)}"
        at = int(depth * len(codes))
        text = " ".join(codes[:at]) + f"\nThe secret passphrase is {secret}.\n" + " ".join(codes[at:])
        prompt = "Here is a list of codes with one hidden sentence.\n" + text + "\n\nWhat is the secret passphrase? Reply with the passphrase only."
        body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens, "temperature": 0,
                "think_style": "none"}  # NEEDLE_REF is style-off: explicit on a terse-default engine (production)
        t = time.perf_counter()
        with urlopen(Request(a.base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                             {"Authorization": "Bearer " + key, "Content-Type": "application/json"}), timeout=3600) as r:
            out = json.load(r)
        m = out["choices"][0]["message"]; c = m.get("content") or ""; rs = m.get("reasoning_content") or ""
        print(json.dumps(dict(depth=depth, ok=secret in c, answer=c.strip()[:60], content_sha=hashlib.sha256(c.encode()).hexdigest()[:12],
                              reasoning_sha=hashlib.sha256(rs.encode()).hexdigest()[:12], reasoning_head=rs[:160], usage=out.get("usage"),
                              finish=out["choices"][0].get("finish_reason"), seconds=round(time.perf_counter() - t, 1))), flush=True)


if __name__ == "__main__":
    main()
