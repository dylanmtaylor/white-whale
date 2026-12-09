"""Re-derive the segment split of recorded app_build runs with the thinking-only fix (a request with no visible delta,
e.g. a length stop inside the reasoning, is all thinking; before the fix it was counted as visible), then print
app_build's report table. Writes <name>.reseg.jsonl next to the input. Usage: resegment.py FILE.jsonl..."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "tools"))
import app_build as ab  # noqa: E402
for path in sys.argv[1:]:
    recs = ab.fold_log([json.loads(l) for l in open(path)])
    moved = 0
    for r in recs:
        for x in r.get("rows", []):
            if x.get("thinking_tokens") and x.get("ttfv_s") is None and "thinking_steps" not in x \
                    and "visible_steps" in x:
                x["thinking_steps"], x["visible_steps"] = x["visible_steps"], 0
                if "visible_probe" in x:
                    x["thinking_probe"] = x.pop("visible_probe")
                moved += 1
        if "rows" in r:
            r["segments"] = ab.segment_summary(r["rows"])
    tasks = [r for r in recs if "rows" in r]
    s = next(r for r in recs if r.get("summary"))
    s["segments"] = ab.segment_summary([x for r in tasks for x in r["rows"]])
    s.setdefault("settings", {}).setdefault("temperature", 0.0)
    out = path.replace(".jsonl", ".reseg.jsonl")
    with open(out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"== {os.path.basename(path)}: {moved} thinking-only requests moved to the thinking segment")
    print("\n".join(ab.report_lines(tasks, s)))
