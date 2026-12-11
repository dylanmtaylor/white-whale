"""Session M Part C tables: per arm and phase, from arms.jsonl and the per-phase /metrics snapshots.
python3 -I an.py <partc dir>"""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1])


def flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{p}{k}."))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[p[:-1]] = d
    return out


def delta(a, b):
    fa, fb = flat(a), flat(b)
    return {k: fb[k] - fa.get(k, 0) for k in fb if isinstance(fb[k], (int, float))}


arms = [json.loads(x) for x in open(D / "arms.jsonl")]
rows = []
for r in arms:
    name = r["name"]
    prev = json.load(open(D / name / "metrics-before.json"))
    for ph in r["phases_run"]:
        cur = json.load(open(D / name / f"metrics-{ph}.json"))
        dd = delta(prev, cur)
        prev = cur
        p = r["phases"][ph]
        bs = dd.get("batch_steps") or 0
        miss = dd.get("expert_cache.misses") or 0
        lp, lf = dd.get("decode_moe.fetch_late_one_passes", 0), dd.get("decode_moe.fetch_late_one_fallbacks", 0)
        row = dict(arm=name, phase=ph, ok=p["hashes"]["ok"], hashes=f"{p['hashes']['good']}/{p['hashes']['total']}",
                   steps=bs, fills_per_step=round(dd.get("decode_arena.decode_expert_fills", 0) / bs, 3) if bs else None,
                   misses=miss, early=dd.get("decode_moe.fetch_early_copies", 0),
                   early_ratio=round(dd.get("decode_moe.fetch_early_copies", 0) / miss, 3) if miss else None,
                   late_one=lp, late_fb=lf, late_share=round(lp / (lp + lf), 3) if lp + lf else None,
                   late_launches=dd.get("decode_moe.fetch_split_late_launches"),
                   flat=dd.get("decode_moe.expert_flat_launches", 0))
        for k in ("step_ms", "forward_ms", "tok_s", "tokens_per_step", "rows_per_step"):
            if p.get(k) is not None:
                row[k] = p[k]
        if ph == "plan1":
            dec_s = p["output_tokens"] / p["tok_s"]
            row["plan_step_ms"] = round(dec_s / bs * 1000, 3)
            row["plan_rows"] = round(1 + dd.get("draft_proposed", 0) / bs, 3)
            row["sha"] = ",".join(v[:12] for v in (p["hashes"].get("rows") or {}).values())
        rows.append(row)
for row in rows:
    print(json.dumps(row))
