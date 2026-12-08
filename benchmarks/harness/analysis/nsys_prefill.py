#!/usr/bin/env python3
"""Prompt-chunk (prefill) breakdown of an nsys light capture (`-t cuda,nvtx`, `DS4_NVTX=1`).

usage: nsys_prefill.py <capture.sqlite> <server.log[.gz]> [--json out.json] [--top N]

Chunk windows come from the engine's `DS4_PREFILL_TIMING=1` lines (`prefill-timing pos=P rows=R ... total_ms=T`,
printed at chunk end; the server log must carry `docker logs -t` timestamps). They are mapped onto the capture's clock
with TARGET_INFO_SESSION_START_TIME. Per chunk fully inside the capture:
  - wall ms, GPU kernel busy per device, both busy, exactly one busy (which), neither (+ copy-only time);
  - GPU kernel ms per device by family (name patterns below) and the top kernels;
  - copies by kind (H2D / D2H / D2D / P2P): count, MB, ms (union) and how much of it ran while no kernel ran;
  - host ms per NVTX range on the engine thread(s) (sum of the outermost instances of each name);
  - per NVTX top-level phase (attention / moe): wall ms and per-device busy inside it, i.e. where one GPU waits.
Also: the gap between chunks (scheduler, prefix stores, the other sessions) and the order in which sessions' chunks run.
"""
import bisect, gzip, json, re, sqlite3, sys
from collections import defaultdict
from datetime import datetime, timezone

FAMILIES = [  # first match wins (on the demangled/short name); names from the r78 prime captures
    ("expert_ep", r"dof_gemm|dof::|k_d_out|recipe_scatter|recipe_rows|k_gather_blk|k_guad_blk|unpack_weight|s8b|exl3"),
    ("attn_core", r"sparse_mla|prefill_mg|flash_indices|rot_cast_q|cast_rot_out|fmha"),
    ("indexer", r"score_mma|score_fp8_rows|score_bf16_rows|prepare_index_fp8|index_ids|sample_threshold|collect_above|finish_compact|materialize_rescue|select_tile|stage_index|merge_threshold|chronological|radix|ib_"),
    ("dense_gemm", r"cutlass|nvjet|gemm|Kernel2|xmma|mx_project"),
    ("quant_pack", r"quantize|pack_bf16|unpack_cols|f32_to_half|cast|convert"),
    ("tp_peer_reduce", r"finish_peer|reduce_rows|scatter_result|interleave|gather_rows"),
    ("residual_hc", r"expand_prepare|hc_proj|prepare|apply|rms|norm|residual|mix|split_sum"),
    ("shared_expert", r"shared_swiglu|swiglu"),
    ("router", r"route|router|stable_dot|topk|gate_score"),
    ("compress", r"compress|pool|wkv|kv_pack|pack_kv"),
    ("embed_engram", r"embed|engram"),
]
FAM_RE = [(n, re.compile(p, re.I)) for n, p in FAMILIES]


def fam(name):
    for n, r in FAM_RE:
        if r.search(name):
            return n
    return "other"


def union(iv):
    if not iv:
        return []
    iv = sorted(iv)
    out = [list(iv[0])]
    for s, e in iv[1:]:
        if s > out[-1][1]:
            out.append([s, e])
        elif e > out[-1][1]:
            out[-1][1] = e
    return out


def total(iv):
    return sum(e - s for s, e in iv)


def clip(iv, a, b):
    out = []
    for s, e in iv:
        s2, e2 = max(s, a), min(e, b)
        if e2 > s2:
            out.append((s2, e2))
    return out


def inter(a, b):  # intersection of two sorted unions
    i = j = 0; out = []
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def minus(a, b):  # a \ b, both sorted unions
    out = []; j = 0
    for s, e in a:
        cur = s
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                out.append((cur, b[k][0]))
            cur = max(cur, b[k][1])
            k += 1
        if cur < e:
            out.append((cur, e))
    return out


class Index:
    """Intervals sorted by start for fast window queries (intervals are short relative to windows)."""
    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda r: r[0])
        self.starts = [r[0] for r in self.rows]

    def window(self, a, b, pad=5_000_000_000):
        i = bisect.bisect_left(self.starts, a - pad)
        j = bisect.bisect_right(self.starts, b)
        return [r for r in self.rows[i:j] if r[1] > a and r[0] < b]


def log_chunks(path, session_utc_ns):
    op = gzip.open if path.endswith(".gz") else open
    out = []
    for line in op(path, "rt", errors="replace"):
        if "prefill-timing pos=" not in line:
            continue
        ts, _, rest = line.partition(" ")
        m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\.?(\d*)Z", ts)
        if not m:
            continue
        sec = int(datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
        frac = (m.group(2) + "000000000")[:9]
        end_utc = sec * 1_000_000_000 + int(frac)
        kv = dict(re.findall(r"(\w+)=([\w.]+)", rest))
        tot = float(kv["total_ms"])
        end = end_utc - session_utc_ns
        out.append(dict(pos=int(kv["pos"]), rows=int(kv["rows"]), total_ms=tot, gap_ms=float(kv.get("gap_ms", 0)),
                        start=end - int(tot * 1e6), end=end, timing={k: float(v) for k, v in kv.items() if k.endswith("_ms")}))
    return out


def main():
    a = sys.argv[1:]
    db_path, log_path = a[0], a[1]
    jout = a[a.index("--json") + 1] if "--json" in a else None
    top = int(a[a.index("--top") + 1]) if "--top" in a else 12
    db = sqlite3.connect(db_path)
    sess = db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    strings = dict(db.execute("select id, value from StringIds"))
    kn = db.execute("select start, end, deviceId, streamId, coalesce(demangledName, shortName) from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    kernels = [(s, e, d, st, strings.get(n, str(n))) for s, e, d, st, n in kn]
    devs = sorted({k[2] for k in kernels})
    kidx = Index(kernels)
    # CUPTI labels a copy from pinned host memory allocated under device 0's context into device 1 as PtoP
    # (srcKind pinned, srcDeviceId 0): classify by the memory kinds instead, so those count as H2D on device 1.
    rows_ = db.execute("select start, end, copyKind, bytes, srcDeviceId, dstDeviceId, deviceId, srcKind, dstKind from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
    def kind_of(ck, sk, dk):
        if sk in (0, 1) and dk == 2: return 1
        if sk == 2 and dk in (0, 1): return 2
        return ck
    copies = Index([(s_, e_, kind_of(ck, sk, dk), by, sd, dd, dev) for s_, e_, ck, by, sd, dd, dev, sk, dk in rows_])
    nv = db.execute("select start, end, coalesce(text, (select value from StringIds where id = textId)), globalTid from NVTX_EVENTS where end is not null").fetchall()
    nvidx = Index(nv)
    cap0 = min(k[0] for k in kernels); cap1 = max(k[1] for k in kernels)
    chunks = log_chunks(log_path, sess)
    inside = [c for c in chunks if c["start"] >= cap0 and c["end"] <= cap1]
    print(f"capture {db_path}: kernels {len(kernels)} devices {devs} span {(cap1 - cap0) / 1e9:.2f} s; "
          f"log chunks {len(chunks)}, fully inside {len(inside)}")
    KIND = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}
    res = []
    for c in inside:
        A, B = c["start"], c["end"]; wall = B - A
        ks = kidx.window(A, B)
        busy = {d: union(clip([(k[0], k[1]) for k in ks if k[2] == d], A, B)) for d in devs}
        both = inter(busy[devs[0]], busy[devs[-1]]) if len(devs) > 1 else busy[devs[0]]
        either = union([x for d in devs for x in busy[d]])
        cs = copies.window(A, B)
        cunion = union(clip([(x[0], x[1]) for x in cs], A, B))
        copy_only = minus(cunion, either)
        fams = {d: defaultdict(float) for d in devs}; names = defaultdict(float)
        for s, e, d, st, n in ks:
            dur = min(e, B) - max(s, A)
            if dur > 0:
                fams[d][fam(n)] += dur / 1e6; names[(d, n[:90])] += dur / 1e6
        cp = defaultdict(lambda: [0, 0.0, []])
        for s, e, kind, by, sd, dd, dev in cs:
            k = KIND.get(kind, str(kind)) + (f" {sd}->{dd}" if kind == 10 else f" d{dev}")
            cp[k][0] += 1; cp[k][1] += by / 1e6; cp[k][2].append((max(s, A), min(e, B)))
        cps = {k: dict(n=v[0], MB=round(v[1], 1), ms=round(total(union(v[2])) / 1e6, 2),
                       ms_no_kernel=round(total(minus(union(v[2]), either)) / 1e6, 2)) for k, v in sorted(cp.items())}
        # NVTX: host ms per range name (outermost instance per thread), and per-phase GPU busy
        rng = [r for r in nvidx.window(A, B)]
        byname = defaultdict(list)
        for s, e, t, tid in rng:
            byname[(t, tid)].append((max(s, A), min(e, B)))
        host = defaultdict(float)
        for (t, tid), iv in byname.items():
            host[t] += total(union(iv)) / 1e6
        phases = {}
        inl = union([iv for (t, tid), ivs in byname.items() if t in ("attention", "moe") for iv in ivs])
        for ph in ("attention", "moe", "outside"):
            if ph == "outside":
                piv = minus([(A, B)], inl)
            else:
                piv = union([iv for (t, tid), ivs in byname.items() if t == ph for iv in ivs])
            if not piv:
                continue
            pb = {d: total(inter(busy[d], piv)) / 1e6 for d in devs}
            pboth = total(inter(both, piv)) / 1e6; pe = total(inter(either, piv)) / 1e6
            pf = {}
            for s_, e_, d_, st_, n_ in ks:
                for a_, b_ in piv:  # piv is a sorted union; kernels are short, so per-interval overlap is enough
                    if b_ <= s_:
                        continue
                    if a_ >= e_:
                        break
                    pf[(d_, fam(n_))] = pf.get((d_, fam(n_)), 0) + (min(e_, b_) - max(s_, a_)) / 1e6
            phases[ph] = dict(wall_ms=round(total(piv) / 1e6, 1), **{f"busy_d{d}": round(pb[d], 1) for d in devs},
                              both=round(pboth, 1), neither=round(total(piv) / 1e6 - pe, 1),
                              copy_only=round(total(inter(copy_only, piv)) / 1e6, 1),
                              families={f"d{d}": {k[1]: round(v, 1) for k, v in sorted(pf.items(), key=lambda x: -x[1]) if k[0] == d} for d in devs})
        r = dict(pos=c["pos"], rows=c["rows"], wall_ms=round(wall / 1e6, 1), gap_ms=c["gap_ms"],
                 **{f"busy_d{d}": round(total(busy[d]) / 1e6, 1) for d in devs},
                 both=round(total(both) / 1e6, 1), either=round(total(either) / 1e6, 1),
                 neither=round((wall - total(either)) / 1e6, 1), copy_only=round(total(copy_only) / 1e6, 1),
                 families={f"d{d}": {k: round(v, 1) for k, v in sorted(fams[d].items(), key=lambda x: -x[1])} for d in devs},
                 top=[(f"d{d}", n, round(v, 1)) for (d, n), v in sorted(names.items(), key=lambda x: -x[1])[:top]],
                 copies=cps, host={k: round(v, 1) for k, v in sorted(host.items(), key=lambda x: -x[1])},
                 phases=phases, timing=c["timing"])
        res.append(r)
    # gaps between consecutive chunks inside the capture (scheduler / stores / another session's tail)
    for i in range(1, len(inside)):
        res[i]["gap_before_ms"] = round((inside[i]["start"] - inside[i - 1]["end"]) / 1e6, 1)
    for r in res:
        print(f"\n== chunk pos={r['pos']} rows={r['rows']} wall {r['wall_ms']} ms (gap before {r.get('gap_before_ms', '-')}, "
              f"engine gap_ms {r['gap_ms']})")
        print("  busy " + " ".join(f"{k}={r[k]}" for k in r if k.startswith("busy_d")) +
              f" both={r['both']} either={r['either']} neither={r['neither']} copy_only={r['copy_only']}")
        for d, f in r["families"].items():
            print(f"  {d} families: " + ", ".join(f"{k} {v}" for k, v in f.items()))
        print("  phases: " + json.dumps(r["phases"]))
        print("  host (NVTX): " + ", ".join(f"{k} {v}" for k, v in list(r["host"].items())[:14]))
        print("  copies: " + "; ".join(f"{k}: n={v['n']} {v['MB']} MB {v['ms']} ms (no kernel {v['ms_no_kernel']})" for k, v in r["copies"].items()))
        print("  top kernels: " + "; ".join(f"{d} {n} {v}" for d, n, v in r["top"]))
        t = r["timing"]
        print("  engine timing: " + ", ".join(f"{k[:-3]} {v}" for k, v in t.items() if v and k not in ("total_ms",)))
    if res:
        keys = [k for k in res[0] if isinstance(res[0][k], (int, float))]
        print("\n== mean over chunks inside the capture: " + ", ".join(f"{k} {sum(r.get(k, 0) for r in res) / len(res):.1f}" for k in keys))
    if jout:
        json.dump(dict(chunks=res, all_log_chunks=[{k: c[k] for k in ("pos", "rows", "total_ms", "gap_ms")} for c in chunks]),
                  open(jout, "w"), indent=1)


if __name__ == "__main__":
    main()
