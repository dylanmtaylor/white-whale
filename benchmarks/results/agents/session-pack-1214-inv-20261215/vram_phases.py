"""usage: vram_phases.py SESSION_DIR NAME: min nvidia-smi memory.free (MiB) per GPU per phase of one stage_v.sh boot.
Phases: prime / prime-coding / prime-25k / prime-plan1 (warm_bracket.sh '<ts> prime <name>: <s> s' lines, start = end -
duration), the arm's c6 / c1 ('<ts>   c6: <s> s'), and the hold runs (runs.log 'start X' / 'end X'). Writes
NAME/vram-phases.json and prints one line."""
import json, re, sys, datetime as dt
S, N = sys.argv[1], sys.argv[2]
def ts(s):
    return dt.datetime.fromisoformat(s).timestamp()
phases = []
for line in open(f"{S}/{N}.out"):
    m = re.match(r"(\S+) prime (\S+): ([\d.]+) s", line) or re.match(r"(\S+)\s+(c6|c1|25k|plan1): ([\d.]+) s", line)
    if m:
        end = ts(m.group(1)); phases.append((m.group(2), end - float(m.group(3)), end))
starts = {}
for line in open(f"{S}/{N}/runs/runs.log"):
    m = re.match(r"(\S+) (start|end) (\S+)", line)
    if not m:
        continue
    if m.group(2) == "start":
        starts[m.group(3)] = ts(m.group(1))
    elif m.group(3) in starts:
        phases.append((m.group(3), starts.pop(m.group(3)), ts(m.group(1))))
rows = []
for line in open(f"{S}/{N}/vram.csv"):
    p = [x.strip() for x in line.split(",")]
    if len(p) != 5 or not p[2].isdigit():
        continue
    t = dt.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
    rows.append((t, p[1], int(p[2])))
out = {}
for name, a, b in phases:
    for g in ("1", "2"):
        v = [f for t, gg, f in rows if gg == g and a <= t <= b]
        if v:
            out.setdefault(name, {})[g] = min(v)
allv = {g: min(f for t, gg, f in rows if gg == g) for g in ("1", "2") if any(gg == g for _, gg, _ in rows)}
out["_all"] = allv
json.dump(out, open(f"{S}/{N}/vram-phases.json", "w"), indent=1)
print(f"{N} VRAM min memory.free MiB per phase (GPU1/GPU2):", "; ".join(f"{k} {v.get('1')}/{v.get('2')}" for k, v in out.items()))
