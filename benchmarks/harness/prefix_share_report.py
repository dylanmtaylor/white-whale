#!/usr/bin/env python3
"""Summarise a prefix_share.sh session (plans/shared-prefix-bracket.md).

  python3 benchmarks/harness/prefix_share_report.py --out <session dir>   # writes <out>/summary.json, prints tables

Per fixture arm (L*, S*): wave 0 / wave 1 first tokens (slowest, median), wave totals, aggregate tok/s, per-request
content / reasoning hashes, cached tokens, /metrics deltas (prompt_tokens, prefix_reused_tokens, prefix_share.*,
prefix_tier.ram_bytes). Identity: every S request hash against L1 (and L1 against L2). App arms (AS, AL): session and
per-task hashes, per-client decode tok/s, aggregate tok/s, TTFT of rows that computed > 2k tokens, prefix_share delta.
"""
import argparse
import json
import statistics
from pathlib import Path

SHARE_KEYS = ["leaders", "followers", "restores", "chunks_shared", "rows_saved", "waits_ms", "fallbacks", "pinned",
              "dropped"]


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def jsonl(path):
    try:
        return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    except (OSError, ValueError):
        return []


def delta(d, tag):
    a, b = load(d / f"metrics-{tag}-before.json"), load(d / f"metrics-{tag}-after.json")
    if not a or not b:
        return {}
    out = {k: b.get(k, 0) - a.get(k, 0) for k in ("prompt_tokens", "prefix_reused_tokens", "requests_started",
                                                   "generated_tokens")}
    out["request_errors"] = (b.get("request_errors") or {}).get("total", 0) - (a.get("request_errors") or {}).get("total", 0)
    sa, sb = a.get("prefix_share") or {}, b.get("prefix_share") or {}
    out["share"] = {k: (sb.get(k, 0) or 0) - (sa.get(k, 0) or 0) for k in SHARE_KEYS} if sb else None
    out["share_pinned_end"] = sb.get("pinned")
    out["ram_bytes_end"] = (b.get("prefix_tier") or {}).get("ram_bytes")
    out["ram_capacity"] = (b.get("prefix_tier") or {}).get("ram_capacity")
    return out


def waves(d, tag):
    res = []
    for w in jsonl(d / f"{tag}.jsonl"):
        rows = sorted(w["rows"], key=lambda r: r["start_function"])
        firsts = [r["first_s"] for r in rows]
        res.append(dict(
            wave=w["wave"], slowest_first_s=max(firsts), median_first_s=statistics.median(firsts),
            total_s=max(r["end_s"] for r in rows), upstream_tok_s=w["upstream_tok_s"],
            whole_wave_tok_s=w["whole_wave_tok_s"],
            first_s=[round(x, 3) for x in firsts],
            cached=[(r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") for r in rows],
            hashes=[(r["start_function"], r["content_sha256"][:12], r["reasoning_sha256"][:12]) for r in rows]))
    return res


def app(d, tag):
    recs = jsonl(d / f"{tag}.jsonl")
    tasks = [r for r in recs if "task" in r and "rows" in r]
    summ = next((r for r in recs if r.get("summary")), {})
    per_client = {}
    for t in tasks:
        per_client.setdefault(t["client"], []).append(t)
    ttft = [row["ttft_s"] for t in tasks for row in t["rows"]
            if row.get("ttft_s") is not None and (row.get("prompt_tokens", 0) - (row.get("restored") or 0)) > 2048]
    return dict(
        sha=summ.get("sha256"), aggregate_tok_s=summ.get("aggregate_tok_s"),
        clients={c: dict(tasks=[(t["task"], t["sha256"][:6]) for t in ts],
                         decode_tok_s=round(sum(t["output_tokens"] for t in ts) / max(sum(t["decode_s"] for t in ts), 1e-9), 1))
                 for c, ts in sorted(per_client.items())},
        ttft_gt2k=dict(n=len(ttft), mean=round(statistics.mean(ttft), 3) if ttft else None,
                       median=round(statistics.median(ttft), 3) if ttft else None, sum=round(sum(ttft), 2)),
        errors=summ.get("errors"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    summary = {"fixture": {}, "app": {}}
    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        name = d.name
        meta = dict(l.split("=", 1) for l in (d / "meta").read_text().splitlines() if "=" in l) if (d / "meta").exists() else {}
        if (d / "c6.jsonl").exists():
            summary["fixture"][name] = dict(meta=meta, c6=waves(d, "c6"), c1=waves(d, "c1"),
                                            c6_delta=delta(d, "c6"), c1_delta=delta(d, "c1"))
        elif (d / "app.jsonl").exists():
            summary["app"][name] = dict(meta=meta, app=app(d, "app"), app_delta=delta(d, "app"),
                                        planning=app(d, "planning"), planning_delta=delta(d, "planning"))
    fx = summary["fixture"]
    ref = fx.get("L1")
    ident = {}
    if ref:
        for name, arm in fx.items():
            ok = total = 0
            for tag in ("c6", "c1"):
                for wa, wr in zip(arm[tag], ref[tag]):
                    for ha, hr in zip(wa["hashes"], wr["hashes"]):
                        total += 1
                        ok += ha == hr
            ident[name] = f"{ok}/{total}"
    summary["identity_vs_L1"] = ident
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("arm  ident  w0 slowest/median s  w0 total s  w0 tok/s  w1 slowest s  w1 tok/s  c1 w0/w1 first s  "
          "w0 prompt_tokens  share delta (c6)")
    for name, arm in fx.items():
        c6, c1, dl = arm["c6"], arm["c1"], arm["c6_delta"]
        if len(c6) < 2:
            print(name, "incomplete"); continue
        print(f"{name:4} {ident.get(name, '-'):6} {c6[0]['slowest_first_s']:.2f}/{c6[0]['median_first_s']:.2f}"
              f"  {c6[0]['total_s']:.2f}  {c6[0]['whole_wave_tok_s']:.1f}  {c6[1]['slowest_first_s']:.2f}"
              f"  {c6[1]['whole_wave_tok_s']:.1f}  {c1[0]['slowest_first_s'] if c1 else '-'}/{c1[1]['slowest_first_s'] if len(c1) > 1 else '-'}"
              f"  {dl.get('prompt_tokens')}  {dl.get('share')}")
    for name, arm in summary["app"].items():
        for tag in ("app", "planning"):
            a = arm[tag]
            print(f"{name} {tag}: sha {a['sha']} agg {a['aggregate_tok_s']} clients "
                  f"{ {c: v['decode_tok_s'] for c, v in a['clients'].items()} } ttft>2k {a['ttft_gt2k']} "
                  f"share {arm[tag + '_delta'].get('share')}")


if __name__ == "__main__":
    main()
