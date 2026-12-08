"""r76: per-arm table from summarize.py output (stdin) plus the r76 extras read from the run directory (argv[1]):
prime_wall_s, boot s, free VRAM after boot, boot lines (confidence policy, dense context), meminfo verify counters
(max in-step overestimate per device, real_by_reason[11] `untracked` at boot and final), arena v2 fallbacks / oversize and
the indexer class fallbacks, index_select_batch groups per layer, C1 fills per committed token, drafter rows/step."""
import json, re, sys
from pathlib import Path
d = Path(sys.argv[1]); MIB = 1 << 20
def mj(label, phase):
    try: return json.loads((d / f"{label}.metrics-{phase}.json").read_text())
    except Exception: return {}
rows = [json.loads(l) for l in sys.stdin if l.startswith("{")]
for r in rows:
    L = r["label"]; m = (d / f"{L}.meta").read_text()
    c1 = r.get("c1", {}); c6 = r.get("c6", {}); st = r.get("step_timing", {}); s6 = st.get("coding", {}); s25 = st.get("25k", {})
    f = r.get("fills", {}); v = r.get("vram_min", {})
    pw = re.search(r"prime_wall_s=([\d.]+)", m); vab = re.search(r"vram_after_boot (.*)", m)
    fin = mj(L, "final"); boot = mj(L, "boot")
    mi = fin.get("meminfo_cache", {}); mib = boot.get("meminfo_cache", {})
    a2 = fin.get("decode_arena_v2", {}); idx = {c["class"]: c for c in a2.get("classes", [])}.get("indexer", {})
    isb = fin.get("index_select_batch", {})
    bl = (d / f"{L}.bootlines").read_text().splitlines() if (d / f"{L}.bootlines").exists() else []
    pol = [x.split("confidence policy: ", 1)[1].split(" (")[0] for x in bl if "confidence policy: " in x]
    dc = [re.sub(r".*dense context: ", "", x) for x in bl if "dense context:" in x]
    waves = len(c1.get("waves_up", [])) or 1
    bs6 = r.get("counters", {}).get("coding", {}).get("batch_steps"); n6 = len(c6.get("waves_up", []))
    t6 = round(6 * 768 * n6 / bs6, 3) if bs6 and n6 else None
    ms6 = round((s6.get("draft_ms", 0) + s6.get("forward_ms", 0) + s6.get("finish_ms", 0)) / t6, 3) if t6 and s6 else None
    sp = r.get("spec", {}).get("c1", {}).get("learned", {})
    out = [f"{L:4}",
           f"C1 {c1.get('median_up')} tok/s step {c1.get('step_ms')} ms tok/step {c1.get('tokens_per_step')} rows/step {c1.get('verify_rows_per_step')}",
           f"C6 {c6.get('median_up')} {c6.get('waves_up')} d/f/f {s6.get('draft_ms')}/{s6.get('forward_ms')}/{s6.get('finish_ms')}",
           f"C6 tok/step {t6} step-ms/token {ms6}",
           f"C1 learned prop/acc per round {sp.get('proposed_per_round')}/{sp.get('accepted_per_round')} rounds {sp.get('rounds')}",
           f"25k {r.get('25k_mean')} {r.get('25k_waves')} fwd {s25.get('forward_ms')}",
           f"prime {r.get('prime_s')} wall {pw.group(1)[:6] if pw else None} boot_s {r.get('boot_s')}",
           f"fills {f.get('coding')}/{f.get('c1')}/{f.get('25k')} c1/token {round(f['c1'] / (768 * waves), 4) if f.get('c1') else None}",
           f"vram_after_boot {vab.group(1).strip() if vab else None}",
           f"vram_min coding {v.get('coding:1')}/{v.get('coding:2')} c1 {v.get('c1:1')}/{v.get('c1:2')} 25k {v.get('25k:1')}/{v.get('25k:2')}",
           f"hashes {c6.get('hash_A1')} {c1.get('hash_A1')} prime {r.get('prime_hash_ok')}",
           f"meminfo over MiB {[round(x / MIB, 1) for x in mi.get('max_overestimate_bytes', [])]} cross {[round(x / MIB, 1) for x in mi.get('max_cross_step_overestimate_bytes', [])]} compared {mi.get('compared')} untracked boot/final {(mib.get('real_by_reason') or [None] * 12)[11:12]}/{(mi.get('real_by_reason') or [None] * 12)[11:12]} n_reasons {len(mi.get('real_by_reason', []))}",
           f"arena2 fallbacks {a2.get('arena_v2_fallbacks')} oversize {a2.get('arena_v2_oversize')} indexer_fb {idx.get('fallbacks')} hw {[x.get('arena_v2_high_water') for x in a2.get('devices', [])]}",
           f"isb layers {isb.get('layers')} groups {isb.get('groups')} g/l {round(isb['groups'] / isb['layers'], 3) if isb.get('layers') else None}",
           f"policy {pol} dense {len(dc)} lazy {sum('lazy' in x for x in dc)}",
           f"faults {r.get('faults')}"]
    print(" | ".join(out))
    for x in dc: print("      dense:", x)
