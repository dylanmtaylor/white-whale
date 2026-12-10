#!/usr/bin/env python3
"""Per-task (C1 arms) and per-request-kind acceptance from vLLM's 10 s `SpecDecoding metrics` log lines.

Each log line covers the 10 s before its timestamp. A line is attributed to a task when its whole window lies inside
that task's [t0, t1]; to the thinking segment of a request when the window lies inside [began + ttft, began + ttft +
thinking_s]. Sums Accepted / Drafted tokens; drafts = drafted / 5 (k = 5). Usage: per_task.py <dir> <arm>..."""
import gzip
import json
import re
import sys
from datetime import datetime
from pathlib import Path

D = Path(sys.argv[1])
K = 5
RE = re.compile(r"^(\S+) .*SpecDecoding metrics: .*Accepted: (\d+) tokens, Drafted: (\d+) tokens")
log = D / "server.log.gz"
lines = (gzip.open(log, "rt", errors="replace") if log.exists() else open(D / "server.log", errors="replace"))
iv = []
for line in lines:
    m = RE.match(line)
    if m:
        t = datetime.fromisoformat(m.group(1).replace("Z", "+00:00")).timestamp()
        iv.append((t - 10.0, t, int(m.group(2)), int(m.group(3))))


def agg(windows):
    a = d = 0
    for lo, hi in windows:
        for s, e, acc, dr in iv:
            if s >= lo and e <= hi:
                a += acc; d += dr
    return dict(acc_per_step=round(a * K / d, 3) if d else None, drafted=d)


for arm in sys.argv[2:]:
    for line in (D / f"{arm}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "task" not in r or "rows" not in r:
            continue
        think = [(row["began"] + row["ttft_s"], row["began"] + row["ttft_s"] + row["thinking_s"])
                 for row in r["rows"] if row.get("thinking_s")]
        print(json.dumps(dict(arm=arm, task=r["task"], decode_tok_s=r["decode_tok_s"], all=agg([(r["t0"], r["t1"])]),
                              thinking=agg(think), thinking_share=r.get("thinking_share"))))
