#!/usr/bin/env python3
"""usage: t1_path.py <sqlite> [<sqlite> ...]
Session O: the T = 1 speculative-sampling path per decode step of a WW_NVTX=1 light capture, against the greedy commit
path of a paired capture. Standard library only; opens the export read-only. Traced microseconds per step.

Step = engine-thread interval between consecutive target-pass `gather_embed` launches on device 0.
Per step:
  rows        verify rows: T = 1 `spec_verify_rows` read-back bytes / 8 (accepted, token); greedy `finish_split` bytes / 4 (ids)
  pre-forward host interval from the return of the drafter's last select read-back (D2H right before the first
              `markov_rows_batch` launch, or before the target `gather_embed@0` when no sampling runs) to the target
              `gather_embed@0` launch. At T = 1 it holds the Markov sampling chain (3 kernels per drafted position, id
              read-back). Both GPUs are drained at its start (the read-back is blocking), so it is on the critical path.
  commit      from the GPU end of the target head (last `mx_sum` before the commit kernels) to the return of the commit
              read-back (T = 1: peer copy of the logits halves + `split_interleave` + draft H2D + `spec_verify_rows`
              + 2 x rows D2H; greedy: `score_rows` x 2 + candidate copy + `finish_split` + D2H).
Kernel and copy GPU times inside both intervals, the blocking-call wait, launches and syncs are listed.
"""
import collections, sqlite3, statistics, sys

SAMPLE_K = ("markov_rows_batch", "score_draft_rows", "finish_draft_rows")
COMMIT_K = ("spec_verify_rows", "split_interleave", "score_rows", "finish_split")

def analyse(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(db.execute("select id,value from StringIds"))
    best = {}
    for r in db.execute("select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"):
        c = r[3]
        if c not in best or (r[1] - r[0]) > (best[c][1] - best[c][0]):
            best[c] = r
    rt = sorted(best.values())
    main = collections.Counter(r[4] for r in rt).most_common(1)[0][0]
    K = {c: (names[s], d, a, b) for c, s, d, a, b in db.execute(
        "select correlationId,shortName,deviceId,start,end from CUPTI_ACTIVITY_KIND_KERNEL")}
    M = {c: (k, n, d, a, b) for c, k, n, d, a, b in db.execute(
        "select correlationId,copyKind,bytes,deviceId,start,end from CUPTI_ACTIVITY_KIND_MEMCPY")}
    ev = [(s, e, names[n].split("_v")[0], c) for s, e, n, c, g in rt if g == main and names[n] != "cuKernelGetName"]
    kn = lambda r: K[r[3]][0] if r[3] in K else None
    g0 = [i for i, r in enumerate(ev) if kn(r) == "gather_embed" and K[r[3]][1] == 0]
    out = []
    for a, b in zip(g0, g0[1:]):
        seg = ev[a:b]
        st = dict(wall=(ev[b][0] - ev[a][0]) / 1e3)
        # commit: anchor = first commit kernel launch, or the logits peer copy right before split_interleave
        ci = next((k for k, r in enumerate(seg) if kn(r) in COMMIT_K), None)
        if ci is None:
            continue
        si = next((k for k, r in enumerate(seg) if kn(r) == "split_interleave"), None)
        kind = "t1" if any(kn(r) == "spec_verify_rows" for r in seg) else "greedy"
        # commit read-back: first blocking cudaMemcpy D2H after the anchor
        rb = next((k for k in range(ci, len(seg)) if seg[k][2] == "cudaMemcpy" and seg[k][3] in M and M[seg[k][3]][0] == 2), None)
        if rb is None:
            continue
        st["rows"] = M[seg[rb][3]][1] / (8 if kind == "t1" else 4)
        hs = [k for k in range(ci) if kn(seg[k]) == "mx_sum"]
        if not hs:
            continue
        head_end = max(K[seg[k][3]][3] for k in hs[-2:])
        c0, c1 = head_end, seg[rb][1]
        st["commit"] = (c1 - c0) / 1e3
        st["commit_wait"] = (seg[rb][1] - seg[rb][0]) / 1e3
        kk = collections.Counter(); cp = 0.
        for r in seg[hs[-1] + 1:rb + 1]:
            if r[3] in K and kn(r) not in ("mx_sum", "mx_project"):
                kk[kn(r)] += (K[r[3]][3] - K[r[3]][2]) / 1e3
            elif r[3] in M:
                cp += (M[r[3]][4] - M[r[3]][3]) / 1e3
        st["commit_k"] = kk; st["commit_copy"] = cp
        st["kind"] = kind
        # pre-forward: the previous step's tail = this step's segment end; use the NEXT segment start region:
        # find, before ev[b] (next target gather_embed@0), the sampling chain and the last select read-back.
        tail = seg[rb + 1:]
        mk = [k for k, r in enumerate(tail) if kn(r) == "markov_rows_batch"]
        st["positions"] = len(mk)
        first = mk[0] if mk else len(tail)
        sel = [k for k in range(first) if tail[k][2] == "cudaMemcpy" and tail[k][3] in M and M[tail[k][3]][0] == 2]
        if not sel:
            continue
        p0 = tail[sel[-1]][1]
        st["pre"] = (ev[b][0] - p0) / 1e3
        sk = 0.; nsync = 0; wait = 0.
        for r in tail[sel[-1] + 1:]:
            if kn(r) in SAMPLE_K:
                sk += (K[r[3]][3] - K[r[3]][2]) / 1e3
            if r[2] in ("cudaMemcpy", "cudaEventSynchronize", "cudaStreamSynchronize", "cudaDeviceSynchronize"):
                nsync += 1; wait += (r[1] - r[0]) / 1e3
        st["pre_kernels"] = sk; st["pre_syncs"] = nsync; st["pre_wait"] = wait
        st["launches"] = sum(1 for r in seg if r[2].startswith("cudaLaunch"))
        out.append(st)
    return out

for path in sys.argv[1:]:
    S = analyse(path)
    print(f"== {path}: {len(S)} complete steps")
    for kind in ("t1", "greedy"):
        T = [s for s in S if s["kind"] == kind]
        if not T:
            continue
        m = lambda k: statistics.mean(s[k] for s in T)
        md = lambda k: statistics.median(s[k] for s in T)
        print(f"  {kind}: steps {len(T)}, wall mean {m('wall'):.1f} us (median {md('wall'):.1f}), rows {m('rows'):.2f}, "
              f"drafted positions sampled {m('positions'):.2f}, launches/step {m('launches'):.0f}")
        print(f"    pre-forward interval: mean {m('pre'):.1f} us (median {md('pre'):.1f}); sampling kernels {m('pre_kernels'):.1f} us; "
              f"blocking calls {m('pre_syncs'):.2f} waiting {m('pre_wait'):.1f} us")
        print(f"    commit interval (head end -> commit read-back returned): mean {m('commit'):.1f} us (median {md('commit'):.1f}); "
              f"read-back call {m('commit_wait'):.1f} us; copies {m('commit_copy'):.1f} us")
        kk = collections.Counter()
        for s in T:
            kk.update(s["commit_k"])
        print("    commit kernels us/step: " + ", ".join(f"{k} {v / len(T):.1f}" for k, v in kk.most_common(8)))
        by = collections.defaultdict(list)
        for s in T:
            by[s["positions"]].append(s["pre"])
        print("    pre-forward by sampled positions: " + ", ".join(f"{p}: {statistics.mean(v):.1f} us (n={len(v)})" for p, v in sorted(by.items())))
