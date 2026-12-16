"""r81 (from r80): tools/needles.py prompts (same seeds/depths), records content / reasoning hashes per depth. Changes for
the r81 OOM reproduction: an HTTP error is recorded and the next prompt still runs (no raise), every line carries the
request start time and the free VRAM of host GPUs 1 and 2 sampled right before the request (nvidia-smi), exit 1 if any
request failed. usage: needle_hash.py --seed 3901 --words 32000 [--depths 0.3,0.95] [--max-tokens 400]"""
# Session cmp-1214: copied one directory deeper (cmp/), so the tools path is parents[5].
import argparse, hashlib, json, random, subprocess, sys, time
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "tools"))
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from six_streams import MODEL, api_keys
from needles import WORDS
p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True); p.add_argument("--words", type=int, default=32000)
p.add_argument("--depths", default="0.05,0.3,0.5,0.7,0.95"); p.add_argument("--max-tokens", type=int, default=400)
a = p.parse_args(); key, _ = api_keys(False)
def free_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits", "-i", "1,2"],
                             capture_output=True, text=True, timeout=10).stdout
        return {l.split(",")[0].strip(): int(l.split(",")[1]) for l in out.strip().splitlines()}
    except Exception:
        return None
failed = 0
for depth in (float(d) for d in a.depths.split(",")):
    i = [0.05, 0.3, 0.5, 0.7, 0.95].index(depth)  # needles.py seeds by the depth's index in its default list
    rng = random.Random(a.seed * 100 + i)
    codes = [f"{rng.choice(('alpha', 'beta', 'gamma', 'delta', 'omega', 'kappa'))}{rng.randint(0, 99999)}" for _ in range(a.words)]
    secret = "-".join(rng.choice(WORDS) for _ in range(4)) + f"-{rng.randint(100, 999)}"
    at = int(depth * len(codes))
    text = " ".join(codes[:at]) + f"\nThe secret passphrase is {secret}.\n" + " ".join(codes[at:])
    prompt = "Here is a list of codes with one hidden sentence.\n" + text + "\n\nWhat is the secret passphrase? Reply with the passphrase only."
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens, "temperature": 0}
    pre = dict(seed=a.seed, depth=depth, start=datetime.now().isoformat(timespec="seconds"), free_mib_before=free_mib())
    t = time.perf_counter()
    try:
        with urlopen(Request("http://127.0.0.1:8001/v1/chat/completions", json.dumps(body).encode(),
                             {"Authorization": "Bearer " + key, "Content-Type": "application/json"}), timeout=3600) as r:
            out = json.load(r)
    except HTTPError as e:
        failed += 1
        print(json.dumps(dict(**pre, http_error=e.code, body=e.read().decode(errors="replace")[:2000],
                              seconds=round(time.perf_counter() - t, 1), free_mib_after=free_mib())), flush=True)
        continue
    m = out["choices"][0]["message"]; c = m.get("content") or ""; rs = m.get("reasoning_content") or ""
    print(json.dumps(dict(**pre, ok=secret in c, answer=c.strip()[:60], content_sha=hashlib.sha256(c.encode()).hexdigest()[:12],
                          reasoning_sha=hashlib.sha256(rs.encode()).hexdigest()[:12], reasoning_head=rs[:160], usage=out.get("usage"),
                          finish=out["choices"][0].get("finish_reason"), seconds=round(time.perf_counter() - t, 1))), flush=True)
sys.exit(1 if failed else 0)
