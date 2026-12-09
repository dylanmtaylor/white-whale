"""r81 (B): prompt order v2 per-arm table. usage: b_tbl.py <dir> <full-arm>... [-- <probe-arm>...]
Full arms: prime (six_streams s, TTFT mean / min / max, prompt_order counters), the first C6 phase after the prime
(prefix restores RAM / disk delta between the prime and coding snapshots, pins, pinned at phase end, `prefix tier=disk`
log lines inside the coding window), essays (prime s, per-client TTFT), single prompts. Probe arms: starvation probe
(short / long TTFT per seed, short_first / burst_yields) and the agents probe summary lines."""
import gzip, json, re, sys
from datetime import datetime, timezone
from pathlib import Path
d = Path(sys.argv[1]); args = sys.argv[2:]
full = args[:args.index("--")] if "--" in args else args
probe = args[args.index("--") + 1:] if "--" in args else []
def mj(L, ph):
    try: return json.loads((d / f"{L}.metrics-{ph}.json").read_text())
    except Exception: return {}
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
PO = ("chunks", "mixed_chunks", "deferred", "guard_yields", "short_first", "burst_yields")
PX = ("prefix_restored_from_ram", "prefix_restored_from_disk", "prefix_pins", "prefix_pins_consumed", "prefix_pins_released", "prefix_pins_capped")
for L in full:
    meta = (d / f"{L}.meta").read_text()
    pr = lines(d / f"{L}.prime.jsonl"); p = pr[0] if pr else {}
    pm, cm = mj(L, "prime").get("prompt_order") or {}, mj(L, "coding").get("prompt_order") or {}
    print(f"{L}: prime {p.get('seconds', 0):.1f} s TTFT mean/min/max {p.get('ttft_mean_s', 0):.1f}/{p.get('ttft_min_s', 0):.1f}/{p.get('ttft_max_s', 0):.1f} "
          f"order={pm.get('mode')} " + " ".join(f"{k}={pm.get(k)}" for k in PO))
    print(f"   prime prefix: " + " ".join(f"{k.replace('prefix_', '')}={pm.get(k)}" for k in PX) + f" pinned_end={pm.get('prefix_pinned')}")
    delta = {k.replace("prefix_", ""): (cm.get(k) or 0) - (pm.get(k) or 0) for k in PX}
    # `prefix tier=disk` lines inside the coding window (phase_prime .. phase_coding stamps, local time -> UTC log stamps)
    t = {m.group(1): datetime.fromisoformat(m.group(2)).astimezone(timezone.utc) for m in re.finditer(r"^phase_(\w+) (\S+)$", meta, re.M)}
    disk = ram = 0
    lp = d / f"{L}.server.log.gz"
    if lp.exists() and "prime" in t and "coding" in t:
        for l in gzip.open(lp, "rt", errors="replace"):
            if "prefix tier=" not in l: continue
            ts = datetime.fromisoformat(l.split(" ", 1)[0][:26] + "+00:00")
            if t["prime"] <= ts <= t["coding"]:
                disk += "tier=disk" in l; ram += "tier=ram" in l
    print(f"   C6 phase (warm-up + 2 waves): delta " + " ".join(f"{k}={v}" for k, v in delta.items()) +
          f" pinned_end={cm.get('prefix_pinned')} log tier=disk {disk} tier=ram {ram}")
    c6 = lines(d / f"{L}.jsonl")
    for w in c6:
        if "rows" in w:
            fs = [x.get("ttft_s") for x in w["rows"]]
            print(f"   C6 wave {w.get('wave')}: agg {round(w.get('aggregate_decode_tok_s') or 0, 1)} six_target_passes {(w.get('delta') or {}).get('six_target_passes')} restores ram/disk {(w.get('delta') or {}).get('prefix_restored_from_ram', '-')}/{(w.get('delta') or {}).get('prefix_restored_from_disk', '-')} "
                  f"first tokens {[round(x, 2) if x is not None else None for x in fs]}")
    es = lines(d / f"{L}-400k.jsonl")
    if es:
        e = es[0]; tt = e.get("ttft_s", [])
        print(f"   essays prime {e.get('seconds', 0):.1f} s TTFT per client {tt} mean {sum(tt) / len(tt):.1f} min {min(tt)} max {max(tt)}")
        out = (d / f"{L}-400k.out").read_text().strip().splitlines()
        print(f"   essays: {out[-1] if out else ''}")
    for s in ("a", "b"):
        rows = lines(d / f"{L}-{s}.jsonl")
        if rows: print(f"   prompts {s}: " + " / ".join(str(r.get("ttft_s", r.get("seconds"))) for r in rows))
for L in probe:
    m = mj(L, "mixed").get("prompt_order") or {}
    for r in lines(d / f"{L}-mixed.jsonl"):
        print(f"{L} probe seed {r['seed']}: short TTFT {r['short']['ttft_s']} long TTFT {r['long']['ttft_s']} (short {r['short']['prompt_tokens']} long {r['long']['prompt_tokens']} tokens)")
    print(f"{L} order={m.get('mode')} " + " ".join(f"{k}={m.get(k)}" for k in PO))
    for r in lines(d / f"{L}-agents.jsonl"):
        if r.get("kind") == "agents_summary":
            print(f"{L} agents " + json.dumps({k: v for k, v in r.items() if k != "kind"}))
