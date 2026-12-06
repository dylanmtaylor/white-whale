import json,sys
for l in sys.stdin:
    d=json.loads(l); c6=d.get('c6',{}); c1=d.get('c1',{}); st=d.get('step_timing',{})
    print(f"{d['label']:3} prime {d.get('prime_s')} | c6 {c6.get('median_up')} {c6.get('waves_up')} fwd {st.get('coding',{}).get('forward_ms')} draft {st.get('coding',{}).get('draft_ms')} | c1 {c1.get('median_up')} {c1.get('waves_up')} step {c1.get('step_ms')} tps {c1.get('tokens_per_step')} | 25k {d.get('25k_mean')} {d.get('25k_waves')} fwd {st.get('25k',{}).get('forward_ms')}")
    print(f"    fills {d.get('fills')} vram {d.get('vram_min')} faults moe_oom={d.get('faults',{}).get('moe_oom_retry_lines')} xid={d.get('faults',{}).get('xid_after')}")
