#!/usr/bin/env python3
"""usage (from the repository root): owner_shapes.py <sqlite> [--mx]
Per launch shape of the owner-phase kernels, with the verification row count of the same
`attn_q` range (gridZ of that range's `fast_qk_g`, one z-block per row) in the grouping key.

grid.y of `mx_project` alone is ambiguous: native/dense.cu uses one token tile below 32 rows
(grid.y = ceil(rows / 8)) and DS4_VERIFY_MX_TILES (production 4) from 32 rows
(grid.y = ceil(rows / 32)), so grid.y 1 is 1-8 rows or 32 rows, and grid.y 2 is 9-16 or 33-64 rows.
The row count resolves it. --mx prints only mx_project, grouped by (grid, rows, tiles)."""
import sys, runpy, collections, statistics, io, contextlib
path = sys.argv[1]; mx_only = "--mx" in sys.argv
sys.argv = ['x', path]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('benchmarks/harness/analysis/nsys_owner_phase.py')
inst, li, names, steps = g['inst'], g['li'], g['names'], g['steps']
KEEP = ('mx_project', 'score_mma_keys', 'fast_qk_g', 'fast_pv_g', 'fast_keys_g', 'sample_threshold',
        'finish_compact_top', 'stable_dot', 'transform_heads', 'normalize_rows')
sh = collections.defaultdict(list); shl = collections.defaultdict(collections.Counter)
for j, ks in inst.items():
    if li[j] is None: continue
    core = [k for k in ks if names[k[4]].startswith('fast_')]
    own = core[0][2] if core else ks[0][2]
    qk = [k for k in ks if names[k[4]] == 'fast_qk_g']
    rows = qk[0][8] if qk else None
    for k in ks:
        n = names[k[4]]; role = 'owner' if k[2] == own else 'peer'
        if n not in KEEP or (mx_only and n != 'mx_project'): continue
        tiles = None
        if n == 'mx_project' and rows:
            tiles = 4 if k[7] == -(-rows // 32) and rows >= 32 else 1 if k[7] == -(-rows // 8) else '?'
        key = (n, role, (k[6], k[7], k[8]), k[9], rows, tiles)
        sh[key].append(k[1] - k[0]); shl[key][li[j]] += 1
for key, v in sorted(sh.items(), key=lambda x: (x[0][0], x[0][2][0], x[0][4] or 0, x[0][1]) if mx_only else -sum(x[1])):
    if not mx_only and sum(v) / 1e6 / steps < 0.05: continue
    v = sorted(v); ls = sorted(shl[key])
    print(f"{key[0]:18} {key[1]:5} grid{key[2]} blk{key[3]:4} rows {str(key[4]):>4} tiles {str(key[5]):>4} "
          f"n/step {len(v)/steps:6.2f} p50 {v[len(v)//2]/1e3:7.1f} mean {statistics.mean(v)/1e3:7.1f} "
          f"min {v[0]/1e3:6.1f} ms/step {sum(v)/1e6/steps:6.3f} layers {ls if len(ls) < 12 else str(len(ls)) + 'L'}")
