"""usage: tables.py BOOT...: the tables of session transient-headroom (one row per boot; from session pack-1214-inv's
tables_v.py). VRAM: min nvidia-smi memory.free (MiB) per GPU per phase (vram-phases.json). Speed: planning C1 T = 1 =
output tokens / decode seconds over halves A + B, misses per step from /metrics deltas over both halves; C1 / C6 404k
= the harness arm's median wave tok/s (misses per step between the arm's snapshots); 25k = the arm's 25k phase; cg =
coding guard C6 after planning. Prime wall times from the harness log; 25k TTFT = the latest first token of each wave
(first_s, seconds after the wave's first request) in the cold prime-25k pass and in the arm's 25k phase."""
import json, os, re, sys
S = os.path.dirname(os.path.abspath(__file__))
def rows(path):
    return [json.loads(l) for l in open(path) if l.strip().startswith("{")]
def summ(path):
    r = rows(path)
    return ([x for x in r if x.get("summary")] or r or [{}])[-1]
def g(m, key, sub):
    return ((m.get(sub) or {}) if sub else m).get(key, 0)
def mdelta(o, tag, key, sub):
    a, b = (json.load(open(f"{o}/metrics-{tag}-{w}.json")) for w in ("before", "after"))
    return g(b, key, sub) - g(a, key, sub)
def snap_delta(d, a, b, key, sub):
    return g(json.load(open(f"{d}/C1/metrics-{b}.json")), key, sub) - g(json.load(open(f"{d}/C1/metrics-{a}.json")), key, sub)
def planning(o, seed, i):
    tok = sec = miss = steps = 0
    for h in "AB":
        tag = f"t1-{h}-s{seed}-{i}-M"
        s = summ(f"{o}/{tag}.jsonl")
        t, r = s.get("output_tokens") or 0, s.get("decode_tok_s") or 0
        tok += t; sec += t / r if r else 0
        miss += mdelta(o, tag, "misses", "expert_cache"); steps += mdelta(o, tag, "batch_steps", None)
    return tok / sec, miss / steps
def ttft25(path):
    return [round(max(x["first_s"] for x in w["rows"]), 2) for w in rows(path) if "rows" in w and "shared_tok_s" in w]
phases = [("prime", "six cold 404k"), ("prime-coding", "coding prime"), ("prime-25k", "25k prime"), ("c6", "C6 decode"),
          ("c1", "C1 404k"), ("25k", "25k"), ("gf", "planning greedy"), ("t1", "planning T=1"), ("cg", "coding guard")]
which = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("vram", "speed", "time") else "all"
boots = [b for b in sys.argv[1:] if b not in ("vram", "speed", "time")]
setting = lambda b: open(f"{S}/run.log").read().split(f"boot {b} image=")[1].split("BOOT_ENV=[")[1].split("]")[0].replace("WW_PREFIX_TURN_STEPS=1", "").replace("WW_TRANSIENT_FLOOR_MIB=", "floor ").strip()
if which in ("all", "vram"):
    print("| Boot | Setting | " + " | ".join(p[1] for p in phases) + " | min all |")
    print("|---|---|" + "---:|" * (len(phases) + 1))
    for b in boots:
        v = json.load(open(f"{S}/{b}/vram-phases.json"))
        t1 = {q: min(v[k][q] for k in v if k.startswith("t1-") and q in v[k]) for q in ("1", "2")}
        cells = [f"{(t1 if k == 't1' else v.get(k, {})).get('1', '–')} / {(t1 if k == 't1' else v.get(k, {})).get('2', '–')}" for k, _ in phases]
        print(f"| {b} | {setting(b)} | " + " | ".join(cells) + f" | {v['_all']['1']} / {v['_all']['2']} |")
if which in ("all", "speed"):
    print("\n| Boot | Setting | Planning T=1 s1000 / s20261210 tok/s | misses/step | C1 404k tok/s (misses/step) | C6 404k tok/s (misses/step) | 25k tok/s | coding guard tok/s (misses/step) | planning greedy tok/s (misses/step) | gf digest |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for b in boots:
        d = f"{S}/{b}"; o = f"{d}/runs"
        arm = json.loads(open(f"{d}/arms.jsonl").readline())["phases"]
        p1, m1 = planning(o, 1000, 1); p2, m2 = planning(o, 20261210, 2)
        cg = summ(f"{o}/cg.jsonl"); cgt = cg.get("median_decode_tok_s") or cg.get("aggregate_decode_tok_s")
        cgm = mdelta(o, "cg", "misses", "expert_cache") / max(1, mdelta(o, "cg", "batch_steps", None))
        gfs = summ(f"{o}/gf.jsonl"); gft = gfs.get("decode_tok_s") or 0
        gfm = mdelta(o, "gf", "misses", "expert_cache") / max(1, mdelta(o, "gf", "batch_steps", None))
        mps = lambda a, z: snap_delta(d, a, z, "misses", "expert_cache") / max(1, snap_delta(d, a, z, "batch_steps", None))
        k25 = arm.get("25k", {})
        print(f"| {b} | {setting(b)} | {p1:.1f} / {p2:.1f} | {m1:.3f} / {m2:.3f} | {arm['c1']['median_up_tok_s']} ({mps('c6', 'c1'):.2f}) | "
              f"{arm['c6']['median_up_tok_s']} ({mps('before', 'c6'):.2f}) | {k25.get('tok_s', '–')} | {cgt:.1f} ({cgm:.2f}) | {gft:.1f} ({gfm:.2f}) | {gfs.get('sha256', '')[:12]} |")
if which in ("all", "time"):
    print("\n| Boot | Setting | Prime six 404k s | Coding prime s | 25k prime s | 25k prime TTFT per wave s | Arm 25k TTFT per wave s | Retries (kernel scratch) | v1 floor passes | v2 top-ups evicting (slots) | Exhausted |")
    print("|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|")
    for b in boots:
        out = open(f"{S}/{b}.out").read()
        wall = {m.group(1): m.group(2) for m in re.finditer(r" prime (\S+): ([\d.]+) s", out)}
        hold = open(f"{S}/{b}.hold.out").read() if os.path.exists(f"{S}/{b}.hold.out") else ""
        rl = [l for l in open(f"{S}/run.log") if f"{b} fatal-grep lines" in l]
        m = re.search(r"OOM retries (\d+) \(kernel-scratch (\d+)\), exhausted (\d+), floor passes (\d+)", rl[-1]) if rl else None
        t25p = ttft25(f"{S}/{b}/prime-25k.jsonl") if os.path.exists(f"{S}/{b}/prime-25k.jsonl") else "–"
        t25a = ttft25(f"{S}/{b}/C1/25k.jsonl") if os.path.exists(f"{S}/{b}/C1/25k.jsonl") else "–"
        r = (m.group(1), m.group(2), m.group(4), m.group(3)) if m else ("–",) * 4
        tu = ev = 0
        if os.path.exists(f"{S}/{b}/runs/server.log.gz"):
            import gzip
            for line in gzip.open(f"{S}/{b}/runs/server.log.gz", "rt", errors="replace"):
                if "transient floor:" in line:
                    k = re.search(r"evicted_slots=(\d+)", line)
                    if k and int(k.group(1)):
                        tu += 1; ev += int(k.group(1))
        print(f"| {b} | {setting(b)} | {wall.get('prime', '–')} | {wall.get('prime-coding', '–')} | {wall.get('prime-25k', '–')} | {t25p} | {t25a} | {r[0]} ({r[1]}) | {r[2]} | {tu} ({ev}) | {r[3]} |")
