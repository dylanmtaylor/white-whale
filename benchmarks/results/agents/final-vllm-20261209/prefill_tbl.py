"""r80: prefill-side table per arm: prime wall (meta) and six_streams seconds, per-client prime TTFT (mean/min/max), prime
hashes vs reference, single-prompt TTFT (prompts a/b: 60k/196k/505k), essays (prime s, per-client ttft, waves, errors),
100k needle hashes, /metrics prefill counters (copy hide, prompt_order, prompt_lanes). Usage: prefill_tbl.py <dir> <label>..."""
import json, re, sys
from pathlib import Path
d = Path(sys.argv[1])
PRIME = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
def mj(label, phase):
    try: return json.loads((d / f"{label}.metrics-{phase}.json").read_text())
    except Exception: return {}
for L in sys.argv[2:]:
    m = (d / f"{L}.meta").read_text() if (d / f"{L}.meta").exists() else ""
    out = {"label": L}
    pw = re.search(r"prime_wall_s=([\d.]+)", m); out["prime_wall_s"] = round(float(pw.group(1)), 1) if pw else None
    pr = lines(d / f"{L}.prime.jsonl")
    if pr:
        r = pr[0]; t = [x["ttft_s"] for x in r["rows"]]
        out.update(prime_s=round(r["seconds"], 1), ttft_mean=round(sum(t) / len(t), 1), ttft_min=round(min(t), 1),
                   ttft_max=round(max(t), 1), ttft=[round(x, 1) for x in t],
                   prime_hash=f"{sum(x['sha256'][:8] == PRIME[i] for i, x in enumerate(r['rows']))}/6",
                   six_passes=r.get("six_target_passes_delta"), order=r.get("prompt_order"))
    for s in "ab":
        q = lines(d / f"{L}-{s}.jsonl")
        if q: out[f"prompts_{s}"] = [(x["prompt_tokens"], round(x["ttft_s"], 2), x["reasoning_sha256"][:8], x["reused"], x["passed"]) for x in q]
    nh = lines(d / f"{L}-nhash.jsonl")
    if nh: out["needle"] = [(r["depth"], r["content_sha"][:6], r["reasoning_sha"][:6]) if "content_sha" in r else (r["depth"], "HTTP", r.get("http_error")) for r in nh]
    eo = d / f"{L}-400k.out"
    if eo.exists():
        out["essay"] = eo.read_text().strip().splitlines()[-1][:200]
        ej = lines(d / f"{L}-400k.jsonl")
        pe = [r for r in ej if r.get("kind") == "prime"]
        if pe:
            out["essay_ttft"] = pe[0].get("ttft_s")
            out["essay_hash"] = sorted({(o["content_sha256"][:6], o["reasoning_sha256"][:6]) for o in pe[0]["outputs"]})
        wv = [r for r in ej if r.get("kind") != "prime"]
        if wv:
            out["essay_waves"] = [sorted({(o.get("content_sha256", "")[:6], o.get("reasoning_sha256", "")[:6]) for o in r.get("outputs", [])}) for r in wv]
    fm = mj(L, "final") or mj(L, "prime")
    pm = mj(L, "prime")
    ch = {k.replace("prefill_copy_hide_", ""): v for k, v in pm.items() if k.startswith("prefill_copy_hide_")}
    if ch: out["copy_hide@prime"] = ch
    for k in ("prompt_order", "prompt_lanes"):
        if pm.get(k): out[f"{k}@prime"] = pm[k]
    print(json.dumps(out))
