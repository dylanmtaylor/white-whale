"""r70: kernel-duration comparison for the HC side-stream nsys gate (router GEMM / attention projection must not get
more than ~1 us longer) plus the on-path HC tail kernels from the idle-ledger JSON (critical_path.kernels_by_phase_name).
usage: python3 hc_contention.py <ctrl.sqlite> <x.sqlite> [<ctrl.idle-ledger.json> <x.idle-ledger.json>]"""
import sqlite3, sys, statistics as st, json
def load(p):
    c = sqlite3.connect('file:' + p + '?mode=ro', uri=True)
    S = dict(c.execute("select id,value from StringIds"))
    out = {}
    for d, n, gx, gy, dur in c.execute("select deviceId,shortName,gridX,gridY,end-start from CUPTI_ACTIVITY_KIND_KERNEL"):
        name = S[n]
        if name in ("stable_dot", "mx_project", "mx_sum", "prepare", "route_topk_kernel", "mix_update", "expand_prepare", "normalize_rows"):
            out.setdefault((name, gx, gy), []).append(dur / 1e3)
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
print(f"{'kernel (grid)':40} {'n ctrl':>8} {'ctrl us':>8} {'n x':>8} {'x us':>8} {'delta':>7}")
for k in sorted(a, key=lambda k: -len(a[k])):
    if k not in b or len(a[k]) < 500: continue
    ma, mb = st.mean(a[k]), st.mean(b[k])
    print(f"{k[0] + ' ' + str(k[1]) + 'x' + str(k[2]):40} {len(a[k]):8} {ma:8.2f} {len(b[k]):8} {mb:8.2f} {mb - ma:+7.2f}")
if len(sys.argv) > 4:
    for p in sys.argv[3:5]:
        cp = json.load(open(p))["critical_path"]["kernels_by_phase_name"]
        rows = {k: v for k, v in (cp.items() if isinstance(cp, dict) else []) if any(x in k for x in ("mix_update", "stable_dot", "mx_sum"))}
        print(p.split('/')[-1], json.dumps(rows)[:900])
