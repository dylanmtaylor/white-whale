"""Session X tables: burst arms (prime, C6 waves, RAM tier by class, probe), the 400k essays' pass 2 (restore tier and
timing per client, hashes vs pass 1) and the multi-turn own-output check (/metrics own_output deltas, restore lines)."""
import datetime, json, os, re, statistics, sys
from pathlib import Path
S = Path(__file__).resolve().parent
PRIME_REF = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]
BURST_KEYS = ("id", "prompts", "stores", "victims_oldest", "victims_superseded", "victims_final", "victims_protected",
              "kept_out", "restores_ram", "restores_disk", "restore_misses")


def lines(p):
    return [json.loads(l) for l in open(p) if l.strip().startswith("{")] if p.exists() else []


def wave_tier(bursts, k):
    """RAM / disk / miss restores of warm wave k+1 (session W's rule: bursts after the cold C6 burst, six prompts per
    wave)."""
    stor = [i for i, b in enumerate(bursts) if b.get("stores") and b.get("prompts") == 6]
    if not stor:
        return None
    acc, n, out = [0, 0, 0], 0, []
    for b in bursts[stor[-1] + 1:]:
        acc = [acc[0] + b.get("restores_ram", 0), acc[1] + b.get("restores_disk", 0), acc[2] + b.get("restore_misses", 0)]
        n += b.get("prompts", 0)
        if n >= 6:
            out.append(acc); acc, n = [0, 0, 0], 0
    return out[k] if k < len(out) else None


def burst(arm):
    O = S / arm / "runs"
    if not (O / "c6.jsonl").exists():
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
    probe = [d for p in sorted(O.glob("probe-*.jsonl")) for d in lines(p) if d.get("kind") == "agents_summary"]
    return dict(arm=arm, prime_first=t[0], prime_mean=round(statistics.mean(t), 2), prime_last=t[-1],
                prime_ok=ph == PRIME_REF, w0_first=w0[0] if w0 else None,
                w0_mean=round(statistics.mean(w0), 2) if w0 else None, w0_last=w0[-1] if w0 else None,
                w0_done=round(w[0]["seconds"], 2) if 0 in w else None,
                w1_toks=w[1]["aggregate_decode_tok_s"] if 1 in w else None,
                w1_first_max=max(r["ttft_s"] for r in w[1]["rows"]) if 1 in w else None,
                w2_toks=w[2]["aggregate_decode_tok_s"] if 2 in w else None,
                c6_ok=all(c6h.get(i) == A1 for i in (0, 1, 2)),
                evict={k: v for k, v in ev.items() if k != "bursts"},
                bursts=[{k: b.get(k) for k in BURST_KEYS if b.get(k) is not None} for b in bursts],
                w1_tier=wave_tier(bursts, 0), w2_tier=wave_tier(bursts, 1),
                probe=[dict(seed=d["seed"], long=d["long_ttft_s"], during_max=d["during"]["max"],
                            during_p50=d["during"]["p50"]) for d in probe])


TS = re.compile(r'^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)')


def epoch(line):
    m = TS.match(line)
    return datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp() if m else None


def essays(arm):
    O = S / arm / "runs"
    E = O / "essays"
    p1, p2 = lines(E / f"{arm}-400k.jsonl"), lines(E / f"{arm}-400k2.jsonl")
    if not p1 or not p2:
        return None
    pr2 = p2[0]
    same = [a["outputs"] == b["outputs"] for a, b in zip(p1, p2)]
    t0 = os.path.getmtime(O / "metrics-essay2-before.json")
    log = (O / "essay-restores.log").read_text().splitlines() if (O / "essay-restores.log").exists() else []
    tiers, events = [], []
    for l in log:
        e = epoch(l)
        if e is None or e < t0:
            continue
        m = re.search(r'prefix tier=(\w+) tokens=(\d+)', l)
        if m and len(tiers) < 6:
            tiers.append((round(e - t0, 3), m.group(1), int(m.group(2))))
        if '"event":"kv_restore"' in l and len(events) < 6:
            try:
                ev = json.loads(l[l.index("{"):])
                events.append({k: ev.get(k) for k in ev if k.endswith("_ms") or k in ("tier", "source", "tokens")})
            except ValueError:
                pass
    return dict(arm=arm, p2_ttft=pr2["ttft_s"], p2_last=max(pr2["ttft_s"]), p2_seconds=round(pr2["seconds"], 2),
                p1_prime_last=max(p1[0]["ttft_s"]), hashes_equal=all(same) and len(p1) == len(p2),
                p2_tiers=[t[1] for t in tiers], p2_ram=sum(t[1] == "ram" for t in tiers),
                p2_disk=sum(t[1] == "disk" for t in tiers), p2_tier_times=[t[0] for t in tiers],
                kv_restore=events,
                waves_toks=[d.get("aggregate_tok_s") for d in p2 if d.get("kind") == "wave"])


def own(arm):
    O = S / arm / "runs"
    if not (O / "metrics-own-after.json").exists():
        return None
    a = json.load(open(O / "metrics-own-before.json")).get("own_output") or {}
    b = json.load(open(O / "metrics-own-after.json")).get("own_output") or {}
    d = {k: b[k] - a.get(k, 0) for k in b if isinstance(b[k], (int, float)) and not isinstance(b[k], bool)}
    ea = json.load(open(O / "metrics-own-before.json")).get("prefix_evict") or {}
    eb = json.load(open(O / "metrics-own-after.json")).get("prefix_evict") or {}
    ed = {k: eb[k] - ea.get(k, 0) for k in eb if isinstance(eb[k], (int, float)) and not isinstance(eb[k], bool)}
    recs = [r for r in lines(O / "own.jsonl") if not r.get("summary") and r.get("rows")]
    rows = [x for r in recs for x in r["rows"]]
    by = {}
    for x in rows:
        by.setdefault(x.get("class"), []).append(x.get("ttft_s"))
    kinds = {}
    for x in rows:
        g = x.get("grid_line") or {}
        kinds[g.get("kind")] = kinds.get(g.get("kind"), 0) + 1
    return dict(arm=arm, own_output=d, prefix_evict=ed, protected_now=eb.get("protected"),
                requests=len(rows), ttft_median={k: round(statistics.median(v), 2) for k, v in by.items() if v and None not in v},
                restore_kinds=kinds, tasks=len(recs))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    arms = sys.argv[2:] or [p.name for p in sorted(S.iterdir()) if p.is_dir() and p.name != "H"]
    for arm in arms:
        for f in ((burst,) if which == "burst" else (essays,) if which == "essays" else (own,) if which == "own" else (burst, essays, own)):
            r = f(arm)
            if r:
                print(json.dumps(r))
