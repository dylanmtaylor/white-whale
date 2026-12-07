"""r71: choose X4's collect mode from the bracket's X1 (push) and X2 (direct) arms and print the X4 spec.
Usage: python3 -I pick-x4.py <dir>; env X4_TEMPLATE = the X4 spec with '{MODE}' for the collect mode tokens
(e.g. ',DS4_HOP_FUSION_COLLECT=direct,CHECK=--hfcmode:direct' or ',CHECK=--hfcmode:push').
Rule: an arm with FAULT-<label> or a failed check is excluded; else the lower C1 step ms wins, and within 0.15 ms
(below the C1 control spread of r70) the lower C6 coding forward_ms. Prints the choice to stderr."""
import json, os, subprocess, sys
from pathlib import Path
d = Path(sys.argv[1])
def arm(label):
    if (d / f"FAULT-{label}").exists() or not (d / f"{label}.meta").exists():
        return None
    log = (d / "runner.log").read_text()
    end = [l for l in log.splitlines() if f" end {label} " in l]
    if not end or "check=ok" not in end[-1]:
        return None
    s = json.loads(subprocess.run([sys.executable, "-I", str(d / "summarize.py"), str(d), label], capture_output=True, text=True).stdout)
    return (s.get("c1", {}).get("step_ms"), s.get("step_timing", {}).get("coding", {}).get("forward_ms"))
a, b = arm("X1"), arm("X2")
mode = "push"
if a and b and a[0] and b[0]:
    if b[0] < a[0] - 0.15 or (abs(b[0] - a[0]) <= 0.15 and b[1] is not None and a[1] is not None and b[1] < a[1]):
        mode = "direct"
elif b and not a:
    mode = "direct"
print(f"pick-x4: X1 {a} X2 {b} -> {mode}", file=sys.stderr)
tok = ",DS4_HOP_FUSION_COLLECT=direct,CHECK=--hfcmode:direct" if mode == "direct" else ",CHECK=--hfcmode:push"
print(os.environ["X4_TEMPLATE"].replace("{MODE}", tok))
