"""r73 verify-boot gate for DS4_MEMINFO_CACHE=2 DS4_MEMINFO_CACHE_VERIFY=1 (docs/c6-host-path-2026-12-06.md §5).
Usage: python3 -I mv.py <dir> <label>. Per phase (prime / coding / c1 / final25k): deltas of real_by_reason and the
served share verify / (verify + moved + new_step); final max_*_bytes per device; the server log's 'new max' lines
with timestamps mapped to phases. Gate: in-step max_overestimate_bytes <= 64 MiB on both devices, coding share >= 0.7."""
import gzip, json, re, sys
from datetime import datetime
from pathlib import Path
d = Path(sys.argv[1]); label = sys.argv[2]
R = ["out_of_scope", "no_sync", "new_step", "periodic", "drift", "low_water", "verify", "sample_failed", "moved", "alloc_failure", "prequery"]
meta = (d / f"{label}.meta").read_text()
def mj(p):
    try: return json.loads((d / f"{label}.metrics-{p}.json").read_text()).get("meminfo_cache") or {}
    except Exception: return {}
phases = [p for p in ("prime", "coding", "c1", "final25k") if (d / f"{label}.metrics-{p}.json").exists()]
prev = {}; out = {"label": label, "phases": {}}
for p in phases:
    cur = mj(p)
    a = prev.get("real_by_reason") or [0] * len(R); b = cur.get("real_by_reason") or [0] * len(R)
    dr = {R[i]: b[i] - a[i] for i in range(len(R))}
    den = dr["verify"] + dr["moved"] + dr["new_step"]
    out["phases"][p] = {"real_by_reason": {k: v for k, v in dr.items() if v}, "served_share": round(dr["verify"] / den, 3) if den else None,
                        "skipped": (cur.get("queries_skipped") or 0) - (prev.get("queries_skipped") or 0),
                        "real": (cur.get("queries_real") or 0) - (prev.get("queries_real") or 0),
                        "max_over": cur.get("max_overestimate_bytes"), "max_under": cur.get("max_underestimate_bytes"),
                        "max_cross_over": cur.get("max_cross_step_overestimate_bytes")}
    prev = cur
fin = mj("final") or prev
out["final"] = {k: fin.get(k) for k in ("max_overestimate_bytes", "max_underestimate_bytes", "max_cross_step_overestimate_bytes", "max_cross_step_underestimate_bytes", "compared", "compared_cross_step", "resync_races", "invalidations", "prequery_skipped_router_ready", "prequery_not_needed")}
st = {}
for k in ("serving", "phase_prime", "phase_coding", "phase_c1", "phase_final25k", "phase_final"):
    x = re.search(rf"^{k} (\S+)$", meta, re.M)
    if x: st[k] = datetime.fromisoformat(x.group(1))
lp = d / f"{label}.server.log.gz"
lines = []
if lp.exists():
    for l in gzip.open(lp, "rt", errors="replace"):
        if "meminfo cache: device=" in l:
            ts = l.split()[0]
            try: t = datetime.fromisoformat(ts.replace("Z", "+00:00")[:26] + "+00:00" if ts.endswith("Z") else ts)
            except Exception: t = None
            ph = "?"
            if t:
                for k, v in sorted(st.items(), key=lambda kv: kv[1]):
                    if t.astimezone(v.tzinfo) > v: ph = "after " + k
            lines.append(f"{ph}: {l.strip()[:220]}")
out["new_max_lines"] = lines
MiB = 1 << 20
over = max(out["final"].get("max_overestimate_bytes") or [0])
share = out["phases"].get("coding", {}).get("served_share")
out["gate"] = {"max_in_step_over_mib": round(over / MiB, 1), "coding_share": share,
               "pass": over <= 64 * MiB and share is not None and share >= 0.7}
print(json.dumps(out, indent=1))
