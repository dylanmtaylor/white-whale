"""r82: minimum free VRAM (MiB) per GPU during the prime (from the arm's .vram samples between `serving` and
`phase_prime` in .meta), plus host pinned/RSS is not sampled here. Usage: prime_vram.py <dir> <label>..."""
import re, sys
from datetime import datetime
from pathlib import Path
d = Path(sys.argv[1])
for L in sys.argv[2:]:
    m = (d / f"{L}.meta").read_text()
    t0 = datetime.fromisoformat(re.search(r"^serving (\S+)", m, re.M).group(1))
    t1 = datetime.fromisoformat(re.search(r"^phase_prime (\S+)", m, re.M).group(1))
    a, b = t0.strftime("%H:%M:%S"), t1.strftime("%H:%M:%S")
    mins = [1 << 30, 1 << 30]
    for l in (d / f"{L}.vram").read_text().splitlines():
        p = l.split()
        if len(p) < 5 or not (a <= p[0] <= b): continue
        v = [int(x) for x in re.findall(r"\d+, (\d+)", l)]
        if len(v) == 2: mins = [min(mins[i], v[i]) for i in range(2)]
    print(f"{L}: prime min free MiB GPU1 {mins[0]} GPU2 {mins[1]}")
