"""brief.py <dir> <label>...: one line per arm from summarize.py (C1 / C6 / 25k, step, spec per round, fills)."""
import json, subprocess, sys
d = sys.argv[1]
for l in sys.argv[2:]:
    x = json.loads(subprocess.run([sys.executable, "-I", f"{d}/summarize.py", d, l], capture_output=True, text=True).stdout)
    c1 = x.get("c1", {}); st = x.get("step_timing", {}); sp = x.get("spec", {})
    def s(ph, src="learned"):
        v = sp.get(ph, {}).get(src); return f"{v['proposed_per_round']}/{v['accepted_per_round']}({v['rounds']})" if v else "-"
    print(f"{l:4} C1 {c1.get('median_up')} {c1.get('waves_up')} step {c1.get('step_ms')} tps {c1.get('tokens_per_step')} rows {c1.get('verify_rows_per_step')} "
          f"| C6 {x.get('c6',{}).get('median_up')} {x.get('c6',{}).get('waves_up')} d/f/fin {st.get('coding',{}).get('draft_ms')}/{st.get('coding',{}).get('forward_ms')}/{st.get('coding',{}).get('finish_ms')} w {st.get('coding',{}).get('draft_width')} "
          f"| 25k {x.get('25k_mean')} {x.get('25k_waves')} f {st.get('25k',{}).get('forward_ms')} | fills {x.get('fills')} "
          f"| learned c1 {s('c1')} c6 {s('coding')} 25k {s('25k')} lookup c6 {s('coding','lookup')} 25k {s('25k','lookup')}")
