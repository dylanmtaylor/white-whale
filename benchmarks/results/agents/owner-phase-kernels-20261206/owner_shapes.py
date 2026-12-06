import sys, runpy, collections, statistics
sys.argv=[ 'x', sys.argv[1]]
import io, contextlib
buf=io.StringIO()
with contextlib.redirect_stdout(buf):
    g=runpy.run_path('benchmarks/harness/analysis/nsys_owner_phase.py')
inst,li,names,steps,K=g['inst'],g['li'],g['names'],g['steps'],g['K']
want=set(sys.argv[2:]) if len(sys.argv)>2 else None
# per kernel shape on owner
sh=collections.defaultdict(list); shl=collections.defaultdict(collections.Counter)
lay=collections.defaultdict(list)
for j,ks in inst.items():
    if li[j] is None: continue
    core=[k for k in ks if names[k[4]].startswith('fast_')]
    own=core[0][2] if core else ks[0][2]
    for k in ks:
        n=names[k[4]]; role='owner' if k[2]==own else 'peer'
        if n in('mx_project','score_mma_keys','fast_qk_g','fast_pv_g','fast_keys_g','sample_threshold','finish_compact_top','stable_dot','transform_heads','normalize_rows'):
            key=(n,role,(k[6],k[7],k[8]),(k[9],))
            sh[key].append(k[1]-k[0]); shl[key][li[j]]+=1
    # layer timeline for one instance of select layers
    lay[li[j]].append(sorted(ks))
for key,v in sorted(sh.items(), key=lambda x:-sum(x[1])):
    if sum(v)/1e6/steps<0.05: continue
    v=sorted(v); ls=sorted(shl[key])
    print(f"{key[0]:18} {key[1]:5} grid{key[2]} blk{key[3][0]:4} n/step {len(v)/steps:6.1f} p50 {v[len(v)//2]/1e3:7.1f} mean {statistics.mean(v)/1e3:7.1f} ms/step {sum(v)/1e6/steps:6.3f} layers {ls if len(ls)<12 else str(len(ls))+'L'}")
import pickle
