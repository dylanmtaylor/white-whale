"""r82: one markdown row per arm: prime s (six_streams), TTFT mean / min / max, hashes (check line), 100k needle,
single prompts 60k / 196k / 505k (a; b), C1 step ms, C6 forward ms and waves 0/1/2 tok/s, 25k tok/s, essays (last /
first client TTFT). Uses prefill_tbl.py + summarize.py output. Usage: r82_tbl.py <dir> <label>..."""
import json, re, subprocess, sys
from pathlib import Path
d = Path(sys.argv[1]); here = Path(__file__).parent
print("| Arm | prime s | TTFT mean / min / max | needle | 60k / 196k / 505k (a; b) | C1 ms | C6 fwd ms, waves | 25k | essays last / first |")
print("|---|---:|---|---|---|---:|---|---:|---|")
for L in sys.argv[2:]:
    p = json.loads(subprocess.run([sys.executable, "-I", str(here / "prefill_tbl.py"), str(d), L], capture_output=True, text=True).stdout)
    s = subprocess.run([sys.executable, "-I", str(here / "summarize.py"), str(d), L], capture_output=True, text=True).stdout
    r = next((json.loads(x) for x in s.splitlines() if x.startswith("{")), {})
    c1 = r.get("c1", {}); c6 = r.get("c6", {})
    nd = "r68c 2/2" if [tuple(x[1:]) for x in p.get("needle", [])] == [("e3b0c4", "061524"), ("4a6fdf", "c7a81e")] else str(p.get("needle"))
    pr = lambda k: " / ".join(f"{x[1]:.2f}" for x in p.get(k, [])) or "-"
    ess = "-"
    if p.get("essay_ttft"): ess = f"{max(p['essay_ttft']):.1f} / {min(p['essay_ttft']):.1f}"
    st = r.get("step_timing", {}).get("coding", {}); w25 = r.get("25k_waves") or []
    print(f"| {L} | {p.get('prime_s')} | {p.get('ttft_mean')} / {p.get('ttft_min')} / {p.get('ttft_max')} | {nd} | {pr('prompts_a')}; {pr('prompts_b')} | "
          f"{c1.get('step_ms')} | {st.get('forward_ms')}, {' / '.join(str(x) for x in c6.get('waves_up', []))} | {w25[-1] if w25 else '-'} | {ess} |")
