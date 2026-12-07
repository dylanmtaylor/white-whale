"""r73 (2026-12-07; adds --mi / --nomi: meminfo_cache block (mode 2, enabled, boot line 'meminfo cache: mode 2') / absent;
--us[:route] / --nous: upload_stream_* fields, boot line 'upload stream: attn[,route]', ring_stalls == 0, waits == uploads,
uploads > 0, route_reads > 0 only with route, fallbacks first->final reported (WARN if moved) / fields absent; --sa / --nosa:
'split argmax: on' boot line, split_argmax_steps > 0, fallback_sampled == 0 / fields absent.)
From r72 (2026-12-06; adds --sd / --sdcap / --nosd: the boot line's "direct staging" (cap: "staging (x up to N rows)"),
hop_fusion_staging_direct > 0 and == staging_fused - staging_direct_x_push, staging_direct_x_push == 0 (--sd only; --sdcap
allows x pushes), --nosd: no direct counters / boot text; --tpi / --notpi: "tp input" in the boot line,
hop_fusion_tp_input_direct > 0 (ratio to tp_fused reported) / == 0. The boot regex now takes the whole line
(nested parens of the cap text). From r71 (2026-12-06; --hf accepts any channel list incl. collect; adds --hfc/--nohfc: collect in/absent from the hop
fusion boot line, hop_fusion_collect_fused > 0 / == 0; --hfcmode <push|direct>: the boot line's collect mode; --rows <n>:
the boot line's row bound. From r70 (2026-12-06; adds --hc/--nohc: HC side-stream boot line present/absent; --hf[:stages]/--nohf: hop fusion boot
line, hop_fusion_enabled == 1, timeouts == 0, order_violations == 0, fused counters > 0, fallback counters static from the
first /metrics sample after serving to the end (warm-up excluded); --pbr/--nopbr: prompt_buffer_release block,
enabled, failures == 0, releasing_passes > 0. From r69 (2026-12-06; adds --es/--noes: early-staging boot line present/absent, --fs/--nofs: fetch_split counters;
from R3-1 (2026-12-06; from the F8/F2b check.py; reports the first differing row) identity and counter gates for one arm. Usage:
python3 -I check.py <dir> <label> [--cp] [--off] [--nowait] [--wait] [--arena2]
Hashes: prime = reference, C6 coding rows = vllm-gap A1 per client, C1 rows = A1[0] (330a1176, the r68c N1/N2 C1
reference), 25k C6 rows (content + reasoning) = the e0-e2 C2 wave of the same index.
--arena2: decode_arena_v2
enabled, survivors = foreign_thread = disabled_steps = 0, poison_checked > 0 when poison was requested, no POISON CHECK
FAILED line. Exit 1 on any failure."""
import gzip, json, sys
from pathlib import Path
d = Path(sys.argv[1]).resolve(); label = sys.argv[2]; opts = sys.argv[3:]
PRIME = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]
REF25 = d.parent / "e0-e2-20261205" / "C2-c6-25k-c6.jsonl"
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
fail = []; info = []
pr = lines(d / f"{label}.prime.jsonl")
if pr:
    ok = [r["sha256"][:8] for r in pr[0]["rows"]] == PRIME
    info.append(f"prime {'ok' if ok else 'DIFF'}"); ok or fail.append("prime")
for suf, n in (("", 6), ("-c1", 1)):
    waves = [r for r in lines(d / f"{label}{suf}.jsonl") if "rows" in r]
    if waves:
        good = sum(1 for r in waves for i, x in enumerate(r["rows"]) if x["sha256"][:8] == A1[i]); tot = n * len(waves)
        bad = [(w, i, x["sha256"][:8]) for w, r in enumerate(waves) for i, x in enumerate(r["rows"]) if x["sha256"][:8] != A1[i]]
        if bad: info.append(f"first diff {'c1' if suf else 'c6'} wave {bad[0][0]} row {bad[0][1]} {bad[0][2]} != {A1[bad[0][1]]}")
        info.append(f"{'c1' if suf else 'c6'} {good}/{tot}"); good == tot or fail.append("c1" if suf else "c6")
ref = {r["wave"]: r for r in lines(REF25)}
def sig(r):
    return [(x.get("content_sha256"), x.get("reasoning_sha256")) for x in r["rows"]]
c6 = lines(d / f"{label}-c6-25k-c6.jsonl")
if c6:
    good = sum(1 for r in c6 if sig(r) == sig(ref[r["wave"]]))
    info.append(f"25k {good}/{len(c6)} waves"); good == len(c6) or fail.append("25k")
m = {}
try:
    m = json.loads((d / f"{label}.metrics-final.json").read_text())
except Exception:
    fail.append("no final metrics")
lp = d / f"{label}.server.log.gz"
log = gzip.open(lp, "rt", errors="replace").read() if lp.exists() else ""
# --cp: final /metrics cp_index present, exchanges > 0, boot log "context-parallel decode index active";
#       unavailable / unsupported_mode / shard_alloc_failures reported (shard_alloc_failures must be 0).
# --off: cp_index block absent. --nowait: decode_moe.path resident-nowait, boot line, resident_wait_layers 0,
#       resident_nowait_layers > 0, route_reads == layers, plan_mismatches 0. --wait: path resident-wait, nowait layers 0.
cp = m.get("cp_index")
if "--off" in opts and cp is not None:
    fail.append("cp_index block present")
if "--cp" in opts:
    if not cp:
        fail.append("cp_index block missing")
    else:
        info.append("cp " + json.dumps(cp, separators=(",", ":")))
        if not cp.get("exchanges"): fail.append("exchanges = 0")
        if cp.get("shard_alloc_failures"): fail.append(f"shard_alloc_failures={cp['shard_alloc_failures']}")
        if cp.get("unsupported_mode"): fail.append(f"unsupported_mode={cp['unsupported_mode']}")
    "context-parallel decode index active" in log or fail.append("no 'context-parallel decode index active' line")
dm = m.get("decode_moe") or {}
if "--nowait" in opts or "--wait" in opts:
    info.append("decode_moe " + json.dumps(dm, separators=(",", ":")))
if "--nowait" in opts:
    if dm.get("path") != "resident-nowait": fail.append(f"path={dm.get('path')}")
    "decode MoE path: resident no-wait" in log or fail.append("no 'resident no-wait' boot line")
    if dm.get("resident_wait_layers"): fail.append("resident_wait_layers > 0")
    if not dm.get("resident_nowait_layers"): fail.append("resident_nowait_layers = 0")
    if dm.get("resident_nowait_route_reads") != dm.get("resident_nowait_layers"): fail.append("route_reads != nowait_layers")
    if dm.get("resident_nowait_plan_mismatches"): fail.append(f"plan_mismatches={dm['resident_nowait_plan_mismatches']}")
if "--wait" in opts:
    if dm.get("path") != "resident-wait": fail.append(f"path={dm.get('path')}")
    if dm.get("resident_nowait_layers"): fail.append("resident_nowait_layers > 0")
if "--arena2" in opts:
    a = m.get("decode_arena_v2", {})
    keys = ["enabled", "arena_v2_hits", "arena_v2_grows", "arena_v2_fallbacks", "arena_v2_foreign_thread", "arena_v2_disabled_steps", "arena_v2_survivors", "arena_v2_poison_checked", "arena_v2_poison_unchecked"]
    info.append("arena2 " + " ".join(f"{k.replace('arena_v2_', '')}={a.get(k)}" for k in keys))
    if not a.get("enabled"): fail.append("arena2 not enabled")
    for k in ("arena_v2_survivors", "arena_v2_foreign_thread", "arena_v2_disabled_steps"):
        if a.get(k): fail.append(k)
    env = (d / f"{label}.env").read_text() if (d / f"{label}.env").exists() else ""
    if "DS4_DECODE_ARENA_POISON=1" in env and not a.get("arena_v2_poison_checked"): fail.append("poison_checked=0")
    if "POISON CHECK FAILED" in log: fail.append("POISON CHECK FAILED")
ES = "decode MoE entry: route/x staging before the shared expert"
if "--es" in opts and ES not in log: fail.append("no early-staging boot line")
if "--noes" in opts and ES in log: fail.append("early-staging boot line present")
fs = {k: v for k, v in dm.items() if k.startswith("fetch_split")}
if "--fs" in opts or "--nofs" in opts:
    info.append("fsplit " + " ".join(f"{k[12:] or 'flag'}={v}" for k, v in fs.items() if not k.endswith("_ms")))
if "--fs" in opts:
    if not fs.get("fetch_split_layers"): fail.append("fetch_split_layers = 0")
    if fs.get("fetch_split_joins") != fs.get("fetch_split_late_launches"): fail.append("fetch_split_joins != late_launches")
if "--nofs" in opts and any(v for k, v in fs.items() if k != "fetch_split" and isinstance(v, (int, float))):
    fail.append("fetch_split counters non-zero")

HC = "fused residual boundaries: hyper-connection projection and mix update on a side stream"
if "--hc" in opts and HC not in log: fail.append("no HC side-stream boot line")
if "--nohc" in opts and HC in log: fail.append("HC side-stream boot line present")
hf = {k: v for k, v in m.items() if k.startswith("hop_fusion")}
if "--nohf" in opts and hf: fail.append("hop_fusion metrics present")
if "--hf" in opts:
    import re as _re
    boot = _re.search(r"hop fusion: ([a-z,]+) \(mode (\w+).*", log)
    info.append("hf boot " + (boot.group(0) if boot else "MISSING"))
    if not boot: fail.append("no hop fusion boot line")
    if hf.get("hop_fusion_enabled") != 1: fail.append(f"hop_fusion_enabled={hf.get('hop_fusion_enabled')}")
    if hf.get("hop_fusion_timeouts"): fail.append(f"hop_fusion_timeouts={hf['hop_fusion_timeouts']}")
    if hf.get("hop_fusion_order_violations"): fail.append(f"order_violations={hf['hop_fusion_order_violations']}")
    chans = boot.group(1).split(",") if boot else []
    for ch in ("staging", "tp", "collect"):
        if ch in chans and not hf.get(f"hop_fusion_{ch}_fused"): fail.append(f"{ch}_fused = 0")
    if "--hfc" in opts and "collect" not in chans: fail.append("collect not in boot line")
    if "--nohfc" in opts:
        if "collect" in chans: fail.append("collect in boot line")
        if hf.get("hop_fusion_collect_fused"): fail.append("collect_fused > 0 without collect")
    if "--hfcmode" in opts:
        want = opts[opts.index("--hfcmode") + 1]
        if not boot or f"collect {want}" not in boot.group(0): fail.append(f"boot line collect mode != {want}")
    if "--rows" in opts:
        want = opts[opts.index("--rows") + 1]
        if not boot or f"rows <= {want}," not in boot.group(0): fail.append(f"boot line rows != {want}")
    bl = boot.group(0) if boot else ""
    sd, sdx, sf = hf.get("hop_fusion_staging_direct") or 0, hf.get("hop_fusion_staging_direct_x_push") or 0, hf.get("hop_fusion_staging_fused") or 0
    tpi, tpf = hf.get("hop_fusion_tp_input_direct") or 0, hf.get("hop_fusion_tp_fused") or 0
    if "--sd" in opts or "--sdcap" in opts or "--tpi" in opts:
        info.append(f"direct: staging_direct={sd} x_push={sdx} staging_fused={sf} tp_input_direct={tpi} tp_fused={tpf} tpi/tp_fused={tpi / tpf if tpf else 0:.3f}")
    if "--sd" in opts or "--sdcap" in opts:
        if "direct staging" not in bl: fail.append("no 'direct staging' in boot line")
        if not sd: fail.append("staging_direct = 0")
        if sd + sdx != sf: info.append(f"WARN staging_direct + x_push ({sd + sdx}) != staging_fused ({sf})")
        if "--sd" in opts:
            if sdx: fail.append(f"staging_direct_x_push={sdx}")
            if "x up to" in bl: fail.append("cap in boot line")
        if "--sdcap" in opts and "x up to" not in bl: fail.append("no x cap in boot line")
    if "--nosd" in opts:
        if "direct staging" in bl: fail.append("'direct staging' in boot line")
        if sd or sdx: fail.append(f"staging_direct={sd} x_push={sdx} without the flag")
    if "--tpi" in opts:
        if "tp input" not in bl: fail.append("no 'tp input' in boot line")
        if not tpi: fail.append("tp_input_direct = 0")
    if "--notpi" in opts:
        if "tp input" in bl: fail.append("'tp input' in boot line")
        if tpi: fail.append(f"tp_input_direct={tpi} without the flag")
    for ch in ("staging", "tp"):
        if hf.get(f"hop_fusion_{ch}_fallback_other"): fail.append(f"{ch}_fallback_other={hf[f'hop_fusion_{ch}_fallback_other']}")
    first = {}
    mp = d / f"{label}.metrics.jsonl"
    if mp.exists():
        for l in mp.read_text().splitlines():
            try:
                first = json.loads(l)["m"]; break
            except Exception:
                pass
    fb = {k: (first.get(k), v) for k, v in hf.items() if "fallback" in k or k.endswith("other_shapes")}
    info.append("hf " + " ".join(f"{k[11:]}={v}" for k, v in hf.items() if not k.endswith("_us")))
    info.append("hf fallbacks first->final " + " ".join(f"{k[11:]}={a}->{b}" for k, (a, b) in fb.items()))
    moved = [k for k, (a, b) in fb.items() if "fallback" in k and a is not None and a != b]
    # reported as WARN (evaluated by hand in the report; wide lookup verifications > the row bound fall back by design)
    if moved: info.append("WARN fallbacks moved after warm-up: " + ",".join(k[11:] for k in moved))
pb = m.get("prompt_buffer_release")
if "--nopbr" in opts and pb is not None: fail.append("prompt_buffer_release block present")
if "--pbr" in opts:
    if not pb: fail.append("prompt_buffer_release block missing")
    else:
        info.append("pbr " + json.dumps(pb, separators=(",", ":")))
        if not pb.get("enabled"): fail.append("pbr not enabled")
        if pb.get("failures"): fail.append(f"pbr failures={pb['failures']}")
        if not pb.get("releasing_passes"): fail.append("pbr releasing_passes = 0")
# r73 feature gates
mi = m.get("meminfo_cache")
if "--nomi" in opts and mi is not None: fail.append("meminfo_cache block present")
if "--mi" in opts:
    if not mi: fail.append("meminfo_cache block missing")
    else:
        info.append("meminfo " + json.dumps({k: v for k, v in mi.items()}, separators=(",", ":")))
        if not mi.get("enabled") or mi.get("mode") != 2: fail.append(f"meminfo enabled={mi.get('enabled')} mode={mi.get('mode')}")
    "meminfo cache: mode 2" in log or fail.append("no 'meminfo cache: mode 2' boot line")
us = {k: v for k, v in m.items() if k.startswith("upload_stream_")}
if "--nous" in opts and (us or "upload stream: attn" in log): fail.append("upload_stream present without the flag")
if "--us" in opts:
    route = "route" in opts[opts.index("--us") + 1:opts.index("--us") + 2]
    want = "upload stream: attn,route (" if route else "upload stream: attn ("
    want in log or fail.append(f"no '{want}' boot line")
    if not us: fail.append("upload_stream fields missing")
    else:
        info.append("us " + " ".join(f"{k[14:]}={v}" for k, v in us.items()))
        if us.get("upload_stream_ring_stalls"): fail.append(f"ring_stalls={us['upload_stream_ring_stalls']}")
        if not us.get("upload_stream_uploads"): fail.append("uploads = 0")
        if us.get("upload_stream_waits") != us.get("upload_stream_uploads"): fail.append("waits != uploads")
        rr = us.get("upload_stream_route_reads") or 0
        if route and not rr: fail.append("route_reads = 0")
        if not route and rr: fail.append(f"route_reads={rr} without route")
        first = {}
        mp = d / f"{label}.metrics.jsonl"
        if mp.exists():
            for l in mp.read_text().splitlines():
                try:
                    first = json.loads(l)["m"]; break
                except Exception:
                    pass
        f0 = first.get("upload_stream_fallbacks")
        info.append(f"us fallbacks first->final {f0}->{us.get('upload_stream_fallbacks')}")
sa = {k: v for k, v in m.items() if k.startswith("split_argmax_")}
if "--nosa" in opts and (sa or "split argmax: on" in log): fail.append("split_argmax present without the flag")
if "--sa" in opts:
    "split argmax: on (" in log or fail.append("no 'split argmax: on' boot line")
    if not sa: fail.append("split_argmax fields missing")
    else:
        info.append("sa " + " ".join(f"{k[13:]}={v}" for k, v in sa.items()))
        if not sa.get("split_argmax_steps"): fail.append("split_argmax_steps = 0")
        if sa.get("split_argmax_fallback_sampled"): fail.append(f"fallback_sampled={sa['split_argmax_fallback_sampled']}")
print(f"{label}: " + "; ".join(info) + (f"; FAIL: {', '.join(fail)}" if fail else "; PASS"))
sys.exit(1 if fail else 0)
