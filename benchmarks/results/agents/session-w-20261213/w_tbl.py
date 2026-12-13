"""Session W tables: burst arms (prime, C6 waves, RAM tier, probe, B2) and B1 (salted six-edit fan-outs vs N)."""
import json, statistics, sys
from pathlib import Path
S = Path(__file__).resolve().parent
sys.path.insert(0, str(S.parents[2] / "harness"))
PRIME_REF = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]

def lines(p):
    return [json.loads(l) for l in open(p) if l.strip().startswith("{")] if p.exists() else []

def burst(arm):
    O = S / arm / "runs"
    if not (O / "prime.jsonl").exists():
        return None
    pr = lines(O / "prime.jsonl")[-1]
    rows = sorted(pr["rows"], key=lambda r: r["agent"])
    t = sorted(r["ttft_s"] for r in rows)
    ph = [r["sha256"][:8] for r in rows]
    w = {d["wave"]: d for d in lines(O / "c6.jsonl") if "wave" in d}
    c6h = {i: [r["sha256"][:8] for r in sorted(d["rows"], key=lambda r: r["agent"])] for i, d in w.items()}
    w0 = sorted(r["ttft_s"] for r in w[0]["rows"]) if 0 in w else []
    m = json.load(open(O / "metrics-c6-after.json"))
    ev = m.get("prefix_evict") or {}
    bursts = ev.get("bursts") or []
    ps = m.get("prefix_share") or {}
    probe = [d for p in sorted(O.glob("probe-*.jsonl")) for d in lines(p) if d.get("kind") == "agents_summary"]
    return dict(arm=arm, prime_first=t[0], prime_mean=statistics.mean(t), prime_last=t[-1], prime_ok=ph == PRIME_REF,
                prime_order=pr.get("prompt_order"),
                w0_first=w0[0] if w0 else None, w0_mean=statistics.mean(w0) if w0 else None, w0_last=w0[-1] if w0 else None,
                w0_done=w[0]["seconds"] if 0 in w else None,
                w1_toks=w[1]["aggregate_decode_tok_s"] if 1 in w else None,
                w1_first_max=max(r["ttft_s"] for r in w[1]["rows"]) if 1 in w else None,
                w2_toks=w[2]["aggregate_decode_tok_s"] if 2 in w else None,
                c6_ok=all(c6h.get(i) == A1 for i in (0, 1, 2)),
                evict={k: v for k, v in ev.items() if k != "bursts"},
                bursts=[{k: b.get(k) for k in ("id", "prompts", "stores", "victims_earlier", "victims_current", "victims_oldest", "kept_out", "restores_ram", "restores_disk", "restore_misses")} for b in bursts],
                share_fallbacks=ps.get("fallbacks"),
                w1_tier=wave_tier(bursts, 0), w2_tier=wave_tier(bursts, 1),
                probe=[dict(seed=d["seed"], long=d["long_ttft_s"], during_max=d["during"]["max"], during_p50=d["during"]["p50"], before_max=d["before"]["max"]) for d in probe])

def wave_tier(bursts, k):
    """RAM / disk / miss restores of warm wave k+1: the bursts after the last storing six-prompt burst (the cold C6
    wave), grouped six prompts per wave (a wave can open two bursts when its first admission restores alone)."""
    last = max(i for i, b in enumerate(bursts) if b.get("stores") and b.get("prompts") == 6)
    acc, n, out = [0, 0, 0], 0, []
    for b in bursts[last + 1:]:
        acc = [acc[0] + b["restores_ram"], acc[1] + b["restores_disk"], acc[2] + b["restore_misses"]]
        n += b["prompts"]
        if n >= 6:
            out.append(acc); acc, n = [0, 0, 0], 0
    return out[k] if k < len(out) else None

def edits(p):
    d = lines(p)
    if not d:
        return None
    rows = sorted(d[0]["rows"], key=lambda r: r["start_function"])
    return dict(first_max=max(r["first_s"] for r in rows), hashes=[(r["content_sha256"][:10], r["reasoning_sha256"][:10]) for r in rows])

def share_delta(O, tag):
    a = json.load(open(O / f"metrics-{tag}-before.json")).get("prefix_share") or {}
    b = json.load(open(O / f"metrics-{tag}-after.json")).get("prefix_share") or {}
    return {k: b.get(k, 0) - a.get(k, 0) for k in ("leaders", "followers", "restores", "restores_chunk", "restores_step_end", "fallbacks", "rows_saved", "window_masked_restarts")} | {"extent": b.get("extent"), "pinned": b.get("pinned")}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "burst"):
        for arm in ("C1", "X1a", "X2a", "C2", "X2b", "X1b"):
            r = burst(arm)
            if r:
                print(json.dumps(r))
    if which in ("all", "b1"):
        H = S / "H" / "runs"; N = S / "C1" / "runs"
        pre = {"L1": 1, "S1": 2, "S2": 3, "L2": 4}
        for arm, i in pre.items():
            e = edits(H / f"b1-{arm}.jsonl")
            if not e:
                continue
            n = edits(N / f"nref-{i}.jsonl")
            print(json.dumps(dict(arm=arm, first_max=round(e["first_max"], 3), eq_N=(n["hashes"] == e["hashes"]) if n else None,
                                  N_first_max=round(n["first_max"], 3) if n else None, share=share_delta(H, f"b1-{arm}"))))
