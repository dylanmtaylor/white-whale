import re, sqlite3, sys, collections, pathlib
src = pathlib.Path("/home/theo/llm/white-whale/benchmarks/harness/analysis/nsys_families.py").read_text()
blk = src[src.index("FAMILIES = ["):src.index("fam_re =")]
ns = {}; exec(blk, ns); FAM = [(f, re.compile(p)) for f, p in ns["FAMILIES"]]
def family(n):
    for f, r in FAM:
        if r.search(n): return f
    return "other"
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id,value from StringIds"))
K = db.execute("select start,end,deviceId,shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
devs = sorted({k[2] for k in K}); span = max(k[1] for k in K) - min(k[0] for k in K)
steps = sum(1 for k in K if names[k[3]] == "gather_embed" and k[2] == devs[0])
fam = collections.Counter(); busy = collections.Counter()
for s, e, d, n in K:
    fam[(family(names[n]), d)] += e - s; busy[d] += e - s
print(f"window {span/1e9:.3f}s steps(gather_embed@dev{devs[0]}) {steps} -> {span/1e6/steps:.2f} ms/step")
for d in devs: print(f"GPU{d} kernel-busy {busy[d]/1e6/steps:.2f} ms/step")
fs = sorted({f for f, _ in fam}, key=lambda f: -sum(fam[(f, d)] for d in devs))
for f in fs: print(f"{f:45s} " + " ".join(f"{fam[(f,d)]/1e6/steps:7.3f}" for d in devs))
