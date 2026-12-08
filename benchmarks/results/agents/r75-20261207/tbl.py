"""r74: one row per arm from summarize73.py output (stdin): C1 step ms / tok/s, C6 tok/s + draft/forward/finish, 25k, fills, VRAM floors."""
import sys, json
for l in sys.stdin:
    if not l.startswith('{'): continue
    r = json.loads(l); c1 = r.get('c1', {}); c6 = r.get('c6', {}); st = r.get('step_timing', {})
    s6 = st.get('coding', {}); s25 = st.get('25k', {}); k25 = {'mean': r.get('25k_mean'), 'waves': r.get('25k_waves')}
    f = r.get('fills', {}); v = r.get('vram_min', {})
    g = lambda d, k: d.get(k) if isinstance(d, dict) else None
    print(f"{r['label']:5} C1 {g(c1,'median_up')} step {g(c1,'step_ms')} | C6 {g(c6,'median_up')} {g(c6,'waves_up')} "
          f"d/f/f {g(s6,'draft_ms')}/{g(s6,'forward_ms')}/{g(s6,'finish_ms')} | 25k {k25['mean']} {k25['waves']} "
          f"fwd {g(s25,'forward_ms')} | fills {f.get('coding')}/{f.get('c1')}/{f.get('25k')} | vram coding {v.get('coding:1')}/{v.get('coding:2')} "
          f"c1 {v.get('c1:1')}/{v.get('c1:2')} 25k {v.get('25k:1')}/{v.get('25k:2')} prime {v.get('prime:1')}/{v.get('prime:2')} | hashes {g(c6,'hash_A1')} {g(c1,'hash_A1')}")
