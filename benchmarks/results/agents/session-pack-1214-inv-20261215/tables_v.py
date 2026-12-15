"""usage: tables_v.py BOOT...: the VRAM-bracket table of session pack-1214-inv (one row per boot).
VRAM: min nvidia-smi memory.free (MiB) per GPU per phase (vram-phases.json, vram_phases.py). Speed: planning C1 T = 1 =
output tokens / decode seconds over halves A + B (app_build summaries), misses per step from /metrics deltas over both
halves; C1 / C6 404k = the harness arm's median wave tok/s; cg = coding guard C6 after planning (long_decode)."""
import json, os, sys
S = os.path.dirname(os.path.abspath(__file__))
def summ(path):
    rows = [json.loads(l) for l in open(path) if l.strip().startswith("{")]
    return ([r for r in rows if r.get("summary")] or rows or [{}])[-1]
def mdelta(o, tag, key, sub):
    a, b = (json.load(open(f"{o}/metrics-{tag}-{w}.json")) for w in ("before", "after"))
    g = lambda m: ((m.get(sub) or {}) if sub else m).get(key, 0)
    return g(b) - g(a)
def planning(o, seed, i):
    tok = sec = miss = steps = 0
    for h in "AB":
        tag = f"t1-{h}-s{seed}-{i}-M"
        s = summ(f"{o}/{tag}.jsonl")
        t, r = s.get("output_tokens") or 0, s.get("decode_tok_s") or 0
        tok += t; sec += t / r if r else 0
        miss += mdelta(o, tag, "misses", "expert_cache"); steps += mdelta(o, tag, "batch_steps", None)
    return tok / sec, miss / steps
phases = [("prime", "prime"), ("prime-coding", "coding prime"), ("c6", "C6 decode"), ("c1", "C1"), ("gf", "planning greedy"),
          ("t1", "planning T=1"), ("cg", "coding guard")]
hdr = "| Boot | Setting | " + " | ".join(p[1] for p in phases) + " | min all | planning T=1 s1000 / s20261210 tok/s | misses/step | C1 404k | C6 404k | cg tok/s (misses/step) | gf digest |"
print(hdr); print("|" + "---|" * (hdr.count("|") - 1))
for b in sys.argv[1:]:
    d = f"{S}/{b}"; o = f"{d}/runs"
    v = json.load(open(f"{d}/vram-phases.json"))
    t1 = {g: min(v[k][g] for k in v if k.startswith("t1-") and g in v[k]) for g in ("1", "2")}
    cells = []
    for key, _ in phases:
        x = t1 if key == "t1" else v.get(key, {})
        cells.append(f"{x.get('1', '–')} / {x.get('2', '–')}")
    al = v["_all"]
    arm = json.loads(open(f"{d}/arms.jsonl").readline())["phases"]
    p1, m1 = planning(o, 1000, 1); p2, m2 = planning(o, 20261210, 2)
    cg = summ(f"{o}/cg.jsonl"); cgt = cg.get("median_decode_tok_s") or cg.get("aggregate_decode_tok_s")
    cgm = mdelta(o, "cg", "misses", "expert_cache") / max(1, mdelta(o, "cg", "batch_steps", None))
    gf = summ(f"{o}/gf.jsonl").get("sha256", "")[:12]
    env = open(f"{S}/{b}.out").read().split("BOOT_ENV", 1)
    setting = open(f"{S}/run.log").read().split(f"boot {b} image=")[1].split("BOOT_ENV=[")[1].split("]")[0].replace("WW_PREFIX_TURN_STEPS=1", "").strip() or "control"
    print(f"| {b} | {setting} | " + " | ".join(cells) + f" | {al['1']} / {al['2']} | {p1:.1f} / {p2:.1f} | {m1:.3f} / {m2:.3f} | "
          f"{arm['c1']['median_up_tok_s']} | {arm['c6']['median_up_tok_s']} | {cgt:.1f} ({cgm:.2f}) | {gf} |")
