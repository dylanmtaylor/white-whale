"""r73: decide the combined arm XALL. Usage: python3 -I pick-xall.py <dir>; env XALL_BASE = spec prefix
('XALL:abx,<common>,<K>'), ENV_XA / ENV_XB1 / ENV_XB2 / ENV_XC = each arm's ',ENV=VAL...,CHECK=...' tail.
An arm 'beat the first control C' when it ran clean (runner.log 'end <arm> rc=0 check=ok') and
(C1 step <= C - 0.03 ms or C6 forward <= C - 0.15 ms) with neither C1 step > C + 0.05 nor C6 forward > C + 0.3.
XB: XB2 if it won and is not worse than XB1 by > 0.03 ms C1 / 0.15 ms C6 (or XB1 lost), else XB1 if it won.
Prints the XALL spec when >= 2 flags won (one winner alone is already measured), else SKIP."""
import json, os, re, subprocess, sys
from pathlib import Path
d = Path(sys.argv[1])
log = (d / "runner.log").read_text() if (d / "runner.log").exists() else ""
def s(label):
    if not (d / f"{label}.meta").exists(): return None
    if not re.search(rf"end {label} rc=0 check=ok", log): return None
    j = json.loads(subprocess.run([sys.executable, "-I", str(d / "summarize.py"), str(d), label], capture_output=True, text=True).stdout)
    return (j.get("c1", {}) or {}).get("step_ms"), j.get("step_timing", {}).get("coding", {}).get("forward_ms")
c = s("C")
res = {a: s(a) for a in ("XA", "XB1", "XB2", "XC")}
def won(x):
    if not c or not x or None in x or None in c: return False
    d1, d6 = x[0] - c[0], x[1] - c[1]
    return (d1 <= -0.03 or d6 <= -0.15) and d1 <= 0.05 and d6 <= 0.3
w = {a: won(x) for a, x in res.items()}
parts = []
if w["XA"]: parts.append("XA")
if w["XB2"] and (not w["XB1"] or (res["XB2"][0] <= res["XB1"][0] + 0.03 and res["XB2"][1] <= res["XB1"][1] + 0.15)): parts.append("XB2")
elif w["XB1"]: parts.append("XB1")
if w["XC"]: parts.append("XC")
print(f"pick-xall: C {c} {res} won {w} -> {parts if len(parts) >= 2 else 'SKIP'}", file=sys.stderr)
print(os.environ["XALL_BASE"] + "".join(os.environ[f"ENV_{p}"] for p in parts) if len(parts) >= 2 else "SKIP")
