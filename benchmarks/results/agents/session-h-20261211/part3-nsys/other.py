import re, sqlite3, sys, collections, pathlib
src = pathlib.Path("/home/theo/llm/white-whale/benchmarks/harness/analysis/nsys_families.py").read_text()
blk = src[src.index("FAMILIES = ["):src.index("fam_re =")]
ns = {}; exec(blk, ns); FAM = [re.compile(p) for f, p in ns["FAMILIES"]]
out = {}
for path in sys.argv[1:]:
    db = sqlite3.connect(path); names = dict(db.execute("select id,value from StringIds"))
    K = db.execute("select start,end,deviceId,shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    d0 = min(k[2] for k in K); steps = sum(1 for k in K if names[k[3]] == "gather_embed" and k[2] == d0)
    c = collections.Counter(); n = collections.Counter()
    for s, e, d, k in K:
        nm = names[k]
        if not any(r.search(nm) for r in FAM): c[nm] += (e - s) / 2; n[nm] += 0.5
    out[path] = ({k: v / 1e6 / steps for k, v in c.items()}, {k: v / steps for k, v in n.items()})
a, b = out[sys.argv[1]], out[sys.argv[2]]
keys = sorted(set(a[0]) | set(b[0]), key=lambda k: -(b[0].get(k, 0) - a[0].get(k, 0)))
for k in keys[:12]: print(f"{k[:50]:50s} {a[0].get(k,0):7.3f} -> {b[0].get(k,0):7.3f} ms/step/GPU  n {a[1].get(k,0):6.1f} -> {b[1].get(k,0):6.1f}")
