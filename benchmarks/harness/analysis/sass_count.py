#!/usr/bin/env python3
"""usage: sass_count.py <cuobjdump -sass dump> <kernel,kernel,...>

Static SASS instruction-class counts (loads, stores, ldmatrix, MMA, conversions, barriers) per kernel
whose mangled name contains <len><kernel>E (or <len><kernel>I<args>E for a template instance, reported as
kernel<args>). Used by docs/notes/attention-core-v2-2026-12-07.md and docs/notes/attention-core-v3-2026-12-07.md."""
import re, sys, collections
text = open(sys.argv[1]).read()
want = sys.argv[2].split(",")
funcs = re.split(r"\n\s+Function : ", text)
for f in funcs[1:]:
    name = f.split("\n", 1)[0].strip()
    short = [w for w in want if re.search(r"\d" + w + "E", name)]
    if not short:
        short = [w + "<" + m.group(1) + ">" for w in want for m in [re.search(r"\d" + w + r"ILi(\d+)E", name)] if m]
    if not short: continue
    c = collections.Counter()
    for line in f.splitlines():
        m = re.search(r"/\*[0-9a-f]{4}\*/\s+(@!?U?P\w+\s+)?([A-Z0-9_.]+)", line)
        if not m: continue
        op = m.group(2)
        base = op.split(".")[0]
        if base in ("LD","ST","LDG","STG","LDS","STS","LDSM","LDGSTS","LDL","STL","HMMA","F2FP","F2F","BAR","SHFL","MUFU","LDC","LDGDEPBAR","DEPBAR","ULDC"):
            c[op] += 1
        c["_total"] += 1
    print(short[0], dict(sorted(c.items())))
