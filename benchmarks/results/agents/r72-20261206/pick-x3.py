"""r72: decide whether the cap arm X3 (X2 + DS4_HOP_FUSION_STAGING_X_ROWS=16) runs. Usage: python3 -I pick-x3.py <dir>;
env X3_TEMPLATE = the X3 spec. Rule: X3 runs when X1 or X2 (no fault, check ok) has a C6 404k coding forward_ms more
than 0.3 ms above the control C's (C/D agreed within 0.08 ms in r71), or when C6 forward is missing for an arm that
ran; else prints SKIP. Prints the decision to stderr."""
import json, os, subprocess, sys
from pathlib import Path
d = Path(sys.argv[1])
def fwd(label):
    if not (d / f"{label}.meta").exists():
        return None
    s = json.loads(subprocess.run([sys.executable, "-I", str(d / "summarize.py"), str(d), label], capture_output=True, text=True).stdout)
    return s.get("step_timing", {}).get("coding", {}).get("forward_ms")
c, x1, x2 = fwd("C"), fwd("X1"), fwd("X2")
run = c is None or any(x is None or x > c + 0.3 for x in (x1, x2))
print(f"pick-x3: C {c} X1 {x1} X2 {x2} -> {'run X3' if run else 'SKIP'}", file=sys.stderr)
print(os.environ["X3_TEMPLATE"] if run else "SKIP")
