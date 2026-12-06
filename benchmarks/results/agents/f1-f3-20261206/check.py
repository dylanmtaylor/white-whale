"""F1/F3 (2026-12-06) adds --ring / --meminfo / --off: --ring needs the boot line "peer output ring: N slot(s)" and a final
/metrics peer_output_ring block with slot_waits = stale_marks_cleared = 0; --meminfo needs the "meminfo cache:" boot line and
max_overestimate_bytes <= 64 MiB on every device; --off needs both blocks absent and no ring/meminfo boot line.
F2 (2026-12-05) adds --nowait / --wait: the boot log's decode MoE path line and the final /metrics decode_moe block must
show the no-wait branch ran (path resident-nowait, nowait layers > 0, waiting layers = 0) or the waiting branch ran
(path resident-wait, nowait layers = 0), and --arena2 also requires disabled_steps = 0.
Identity and lifetime gates for one arm. Usage: python3 -I check.py <dir> <label> [--arena2] [--ref LABEL] [--homes-threads]
Prime hashes = reference, coding rows = vllm-gap A1 per client in every wave, 25k C6 rows (content + reasoning) = the
e0-e2 C2 wave of the same index; with --ref, the 1- and 6-client id25k waves equal LABEL's; with --arena2 the final
/metrics decode_arena_v2 block must be enabled with survivors = foreign_thread = 0 (and poison_checked > 0 when poison
was requested); with --homes-threads, homes_threads failed/stopped steps = 0 and threaded steps > 0. Exit 1 on any failure."""
import json, sys
from pathlib import Path
d = Path(sys.argv[1]).resolve(); label = sys.argv[2]; opts = sys.argv[3:]
PRIME = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]
REF25 = d.parent / "e0-e2-20261205" / "C2-c6-25k-c6.jsonl"
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
fail = []; info = []
noa1 = "--noA1" in opts
pr = lines(d / f"{label}.prime.jsonl")
if pr:
    ok = [r["sha256"][:8] for r in pr[0]["rows"]] == PRIME
    info.append(f"prime {'ok' if ok else 'DIFF'}{' (info)' if noa1 else ''}"); ok or noa1 or fail.append("prime")
waves = [r for r in lines(d / f"{label}.jsonl") if "rows" in r]
if waves and not noa1:
    good = sum(1 for r in waves for i, x in enumerate(r["rows"]) if x["sha256"][:8] == A1[i]); n = 6 * len(waves)
    info.append(f"coding {good}/{n}"); good == n or fail.append("coding")
ref = {r["wave"]: r for r in lines(REF25)}
def sig(r):
    return [(x.get("content_sha256"), x.get("reasoning_sha256")) for x in r["rows"]]
c6 = lines(d / f"{label}-c6-25k-c6.jsonl")
if c6 and not noa1:
    good = sum(1 for r in c6 if sig(r) == sig(ref[r["wave"]]))
    info.append(f"25k {good}/{len(c6)} waves"); good == len(c6) or fail.append("25k")
if "--ref" in opts:
    rl = opts[opts.index("--ref") + 1]
    for c in ("c1", "c6"):
        a = lines(d / f"{label}-id25k-{c}.jsonl"); b = lines(d / f"{rl}-id25k-{c}.jsonl")
        if a and b:
            same = len(a) == len(b) and all(sig(x) == sig(y) for x, y in zip(a, b))
            info.append(f"id25k-{c} vs {rl} {'same' if same else 'DIFF'} ({len(a)} waves)"); same or fail.append(f"id25k-{c}")
    rp = lines(d / f"{rl}.prime.jsonl")
    if pr and rp:
        same = [r["sha256"] for r in pr[0]["rows"]] == [r["sha256"] for r in rp[0]["rows"]]
        info.append(f"prime vs {rl} {'same' if same else 'DIFF'}"); same or fail.append(f"prime vs {rl}")
    rw = [r for r in lines(d / f"{rl}.jsonl") if "rows" in r]
    if waves and rw:
        h0 = [x["sha256"] for x in rw[0]["rows"]]
        good = sum(1 for r in waves for i, x in enumerate(r["rows"]) if x["sha256"] == h0[i]); n = 6 * len(waves)
        info.append(f"coding vs {rl} {good}/{n}"); good == n or fail.append(f"coding vs {rl}")
    rc6 = {r["wave"]: r for r in lines(d / f"{rl}-c6-25k-c6.jsonl")}
    if c6 and rc6:
        common = [r for r in c6 if r["wave"] in rc6]
        good = sum(1 for r in common if sig(r) == sig(rc6[r["wave"]]))
        info.append(f"25k vs {rl} {good}/{len(common)}"); good == len(common) or fail.append(f"25k vs {rl}")
if noa1 and waves:
    info.append(f"coding vs A1 (info) {sum(1 for r in waves for i, x in enumerate(r['rows']) if x['sha256'][:8] == A1[i])}/{6 * len(waves)}")
if noa1 and c6:
    info.append(f"25k vs C2 (info) {sum(1 for r in c6 if sig(r) == sig(ref[r['wave']]))}/{len(c6)}")
m = {}
try:
    m = json.loads((d / f"{label}.metrics-final.json").read_text())
except Exception:
    pass
if "--arena2" in opts:
    a = m.get("decode_arena_v2", {})
    keys = ["enabled", "arena_v2_bytes", "arena_v2_high_water", "arena_v2_hits", "arena_v2_grows", "arena_v2_fallbacks", "arena_v2_oversize",
            "arena_v2_foreign_thread", "arena_v2_disabled_steps", "arena_v2_survivors", "arena_v2_consolidations", "arena_v2_poison_checked", "arena_v2_poison_unchecked"]
    info.append("arena2 " + " ".join(f"{k.replace('arena_v2_', '')}={a.get(k)}" for k in keys))
    if not a.get("enabled"): fail.append("arena2 not enabled")
    if a.get("arena_v2_survivors"): fail.append("survivors")
    if a.get("arena_v2_foreign_thread"): fail.append("foreign_thread")
    if a.get("arena_v2_disabled_steps"): fail.append("disabled_steps")
    env = (d / f"{label}.env").read_text() if (d / f"{label}.env").exists() else ""
    if "DS4_DECODE_ARENA_POISON=1" in env and not a.get("arena_v2_poison_checked"): fail.append("poison_checked=0")
if "--nowait" in opts or "--wait" in opts:
    import gzip
    lp = d / f"{label}.server.log.gz"
    log = gzip.open(lp, "rt", errors="replace").read() if lp.exists() else ""
    dm = m.get("decode_moe", {})
    info.append("decode_moe " + json.dumps(dm, separators=(",", ":")))
    nw, wt = dm.get("resident_nowait_layers") or 0, dm.get("resident_wait_layers") or 0
    if "--nowait" in opts:
        if "decode MoE path: resident no-wait (DS4_RESIDENT_NOWAIT=1)" not in log: fail.append("no-wait boot line missing")
        if dm.get("path") != "resident-nowait": fail.append("path != resident-nowait")
        if not nw: fail.append("nowait_layers=0")
        if wt: fail.append("wait_layers>0")
    else:
        if "decode MoE path: resident waiting (DS4_RESIDENT_NOWAIT unset)" not in log: fail.append("waiting boot line missing")
        if dm.get("path") != "resident-wait": fail.append("path != resident-wait")
        if nw: fail.append("nowait_layers>0")
        if not wt: fail.append("wait_layers=0")
    if "POISON CHECK FAILED" in log: fail.append("POISON CHECK FAILED")
if "--homes-threads" in opts:
    h = m.get("homes_threads", {})
    info.append("homes_threads " + json.dumps(h, separators=(",", ":"))[:600])
    if not h.get("homes_threads_steps"): fail.append("no threaded steps")
    if h.get("failed_steps") or h.get("stopped_steps"): fail.append("failed/stopped steps")
if "--ring" in opts or "--meminfo" in opts or "--off" in opts:
    import gzip
    lp = d / f"{label}.server.log.gz"
    log = gzip.open(lp, "rt", errors="replace").read() if lp.exists() else ""
    r, mi = m.get("peer_output_ring"), m.get("meminfo_cache")
    if "--off" in opts:
        if r is not None or mi is not None: fail.append("ring/meminfo block present")
        if "peer output ring:" in log or "meminfo cache:" in log: fail.append("ring/meminfo boot line present")
    if "--ring" in opts:
        info.append("ring " + json.dumps(r, separators=(",", ":")))
        if "slot(s) per device" not in log: fail.append("ring boot line missing")
        if not r or not r.get("enabled"): fail.append("ring not enabled")
        elif r.get("slot_waits") or r.get("stale_marks_cleared"): fail.append("slot_waits/stale_marks_cleared > 0")
        elif not r.get("hits"): fail.append("ring hits = 0")
    if "--meminfo" in opts:
        info.append("meminfo " + json.dumps(mi, separators=(",", ":")))
        if "meminfo cache: up to" not in log: fail.append("meminfo boot line missing")
        if not mi or not mi.get("enabled"): fail.append("meminfo not enabled")
        elif max(mi.get("max_overestimate_bytes") or [0]) > 64 << 20: fail.append("overestimate > 64 MiB")
print(f"{label}: " + "; ".join(info) + (f"; FAIL: {', '.join(fail)}" if fail else "; PASS"))
sys.exit(1 if fail else 0)
