"""Native-vs-vLLM comparison, session V (2026-12-13; from final-vllm-20261209/final_tbl.py: A1 -> A1_TURN1, production runs turn steps): per-run metrics (runs.jsonl), hash stability, and the side-by-side
markdown table (median [min-max] over the three runs per engine).
Usage: python3 -I final_tbl.py <dir> N1 N2 N3 -- V1 V2 V3"""
import gzip, json, re, sys
from datetime import datetime
from pathlib import Path
from statistics import median, mean

d = Path(sys.argv[1]).resolve(); args = sys.argv[2:]
NAT = args[:args.index("--")]; VLL = args[args.index("--") + 1:]
PRIME = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
# Session cmp-1214: the 1214 references (warm_bracket.py A1_TURN1, NEEDLE_REF, REF25); the 1017 values were
# A1_TURN1 330a1176 a11f7946 8d7f5dee 1ac08116 3081156e a1b8808e, needle e3b0c44298fc / 061524684184 and
# 4a6fdf5d7a52 / c7a81ed537b4, REF25 e0-e2-20261205/C2-c6-25k-c6.jsonl.
A1 = ["5371c7ce", "5bf2caa0", "d966ca31", "fc4f4c6d", "f2bb6152", "95a0849b"]  # warm_bracket.py A1_TURN1 (1214)
NEEDLE = {0.3: ("8cc7e58933b4", "435d90451b4e"), 0.95: ("4a6fdf5d7a52", "99aebefcbe6c")}
REF25 = d.parents[1] / "session-pack-1214-20261214" / "ref25-1214-I1-prime-25k.jsonl"
SIZES = {19000: "60k", 62000: "196k", 160000: "505k"}


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []


def meta(L):
    p = d / f"{L}.meta"
    return p.read_text() if p.exists() else ""


def ts(m, key):
    x = re.search(rf"^{key} (\S+)", m, re.M)
    return datetime.fromisoformat(x.group(1)) if x else None


def prom(L, phase):
    out = {}
    p = d / f"{L}.prom-{phase}.txt"
    if not p.exists():
        return out
    for l in p.read_text().splitlines():
        m = re.match(r"^(vllm:[a-zA-Z_:]+)(\{[^}]*\})? ([0-9.eE+-]+)$", l)
        if m and not m.group(1).endswith("_bucket"):
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def run_metrics(L, engine):
    r = {"label": L, "engine": engine}
    m = meta(L)
    b0, s0 = ts(m, "boot_start"), ts(m, "serving")
    if b0 and s0: r["boot_s"] = (s0 - b0).total_seconds()
    r["client_failures"] = int(re.search(r"client_failures=(\d+)", m).group(1)) if "client_failures=" in m else None
    r["xid"] = (re.search(r"xid_before=(\d+)", m).group(1), (re.search(r"xid_after=(\d+)", m) or [None, None])[1])
    # prime
    pr = lines(d / f"{L}.prime.jsonl")
    if pr:
        p = pr[0]; t = [x["ttft_s"] for x in p["rows"]]
        toks = sum(x.get("prompt", 0) for x in p["rows"])
        r.update(prime_s=p["seconds"], prime_last_ttft=max(t), prime_ttft_mean=mean(t), prime_ttft_min=min(t),
                 prime_ttft_max=max(t), prime_tokens=toks, prime_rate=toks / max(t) if toks else None,
                 prime_hash=[x["sha256"][:8] for x in p["rows"]], prime_valid=p.get("all_valid"),
                 prime_decode_after=p.get("aggregate_decode_tok_s"))
    # C6 / C1 404k coding
    for key, f, n in (("c6", f"{L}.jsonl", 6), ("c1", f"{L}-c1.jsonl", 1)):
        w = [x for x in lines(d / f) if "aggregate_decode_tok_s" in x and "wave" in x]
        if not w: continue
        meas = [x for x in w if not x["warmup"]]
        r[f"{key}_waves"] = [x["aggregate_decode_tok_s"] for x in w]
        r[f"{key}_mean"] = mean(x["aggregate_decode_tok_s"] for x in meas)
        r[f"{key}_wall_mean"] = mean(x["wall_tok_s"] for x in meas)
        r[f"{key}_w0_s"] = w[0]["seconds"]
        r[f"{key}_hash"] = [[y["sha256"][:8] for y in x["rows"]] for x in w]
        r[f"{key}_span"] = [x["decode_span_s"] for x in w]
        if len(w) > 1:
            tt = [y["ttft_s"] for y in w[1]["rows"]]
            r[f"{key}_w1_ttft_max"] = max(tt); r[f"{key}_w1_ttft_mean"] = mean(tt)
        tw0 = [y["ttft_s"] for y in w[0]["rows"]]
        r[f"{key}_w0_ttft_max"] = max(tw0); r[f"{key}_w0_ttft_min"] = min(tw0)
    # 25k (2 waves, C6 and C1) and short decode (7 waves, C1/C4/C6)
    for key, f in (("k25c6", f"{L}-c6-25k-c6.jsonl"), ("k25c1", f"{L}-c6-25k-c1.jsonl"),
                   ("s1", f"{L}-short-c1.jsonl"), ("s4", f"{L}-short-c4.jsonl"), ("s6", f"{L}-short-c6.jsonl")):
        w = [x for x in lines(d / f) if "shared_tok_s" in x]
        if not w: continue
        meas = [x for x in w if not x.get("warmup")]
        r[f"{key}_waves"] = [x["shared_tok_s"] for x in w]
        r[f"{key}_med"] = median(x["shared_tok_s"] for x in meas) if meas else None
        r[f"{key}_first"] = w[0]["shared_tok_s"]
        r[f"{key}_ttft"] = median(y["first_s"] - y["began_s"] for x in meas for y in x["rows"]) if meas else None
        r[f"{key}_sig"] = [[(y.get("content_sha256", "")[:8], y.get("reasoning_sha256", "")[:8]) for y in x["rows"]] for x in w]
    # single prompts
    for s in "awb":
        for x in lines(d / f"{L}-{s}.jsonl"):
            k = SIZES.get(x["words"])
            r[f"p{s}_{k}_ttft"] = x["ttft_s"]; r[f"p{s}_{k}_rate"] = x["input_tok_s"]
            r[f"p{s}_{k}_tokens"] = x["prompt_tokens"]
            r[f"p{s}_{k}_hash"] = (x.get("content_sha256", "")[:8], x["reasoning_sha256"][:8])
            r[f"p{s}_{k}_reused"] = x.get("reused"); r[f"p{s}_{k}_passed"] = x.get("passed")
    # needles
    nh = lines(d / f"{L}-nhash.jsonl")
    r["n100_hash"] = [(x["depth"], x.get("content_sha"), x.get("reasoning_sha")) for x in nh]
    r["n100_r68c"] = all(NEEDLE.get(x["depth"]) == (x.get("content_sha"), x.get("reasoning_sha")) for x in nh) and len(nh) == 2
    n4 = lines(d / f"{L}-needles.jsonl")
    r["n400_ok"] = sum(1 for x in n4 if x.get("ok")); r["n400_n"] = len(n4)
    r["n400_s"] = [x.get("seconds") for x in n4]
    r["n400_hash"] = [(x["depth"], x.get("content_sha"), x.get("reasoning_sha")) for x in n4]
    r["n400_answers"] = [x.get("answer") for x in n4]
    # essays
    for e in ("400k", "400k2"):
        ej = lines(d / f"{L}-{e}.jsonl")
        pe = [x for x in ej if x.get("kind") == "prime"]; wv = [x for x in ej if x.get("kind") == "wave"]
        if pe:
            r[f"e{e}_prime_s"] = pe[0]["seconds"]; r[f"e{e}_ttft"] = pe[0]["ttft_s"]
            r[f"e{e}_tokens"] = sum(pe[0]["prompt_tokens"])
            r[f"e{e}_prime_hash"] = [(o.get("content_sha256", "")[:8], o.get("reasoning_sha256", "")[:8]) for o in pe[0]["outputs"]]
        r[f"e{e}_waves"] = [x["aggregate_tok_s"] for x in wv]
        r[f"e{e}_wave_hash"] = [[(o.get("content_sha256", "")[:8], o.get("reasoning_sha256", "")[:8]) for o in x["outputs"]] for x in wv]
        r[f"e{e}_wave_ttft"] = [x["ttft_s"] for x in wv]
        out = d / f"{L}-{e}.out"
        if out.exists():
            mm = re.search(r"request_errors=(\d+)", out.read_text()); r[f"e{e}_errors"] = int(mm.group(1)) if mm else None
    # engine counters
    if engine == "native":
        s = json.loads(next((x for x in __import__("subprocess").run([sys.executable, "-I", str(d / "summarize.py"), str(d), L],
                        capture_output=True, text=True).stdout.splitlines() if x.startswith("{")), "{}"))
        r["c1_step_ms"] = (s.get("c1") or {}).get("step_ms"); r["c1_tokens_per_step"] = (s.get("c1") or {}).get("tokens_per_step")
        st = (s.get("step_timing") or {}).get("coding") or {}
        r["c6_forward_ms"] = st.get("forward_ms"); r["c6_draft_ms"] = st.get("draft_ms"); r["c6_finish_ms"] = st.get("finish_ms")
        cc = (s.get("counters") or {}).get("coding") or {}
        r["c6_batch_steps"] = cc.get("batch_steps")
        if cc.get("multi_decode_steps"):
            spw = cc["multi_decode_steps"] / 3  # multi-session decode steps per wave (3 waves incl. warm-up)
            r["c6_tokens_per_step"] = 768 / spw  # per sequence
            spans = r.get("c6_span") or []
            if spans: r["c6_step_ms"] = mean(spans[1:]) / spw * 1000
        r["faults"] = s.get("faults")
    else:
        for ph, prev, clients in (("coding", "prime", 6), ("c1", "coding", 1)):
            a, b = prom(L, prev), prom(L, ph)
            dr = b.get("vllm:spec_decode_num_drafts_total", 0) - a.get("vllm:spec_decode_num_drafts_total", 0)
            ac = b.get("vllm:spec_decode_num_accepted_tokens_total", 0) - a.get("vllm:spec_decode_num_accepted_tokens_total", 0)
            dt = b.get("vllm:spec_decode_num_draft_tokens_total", 0) - a.get("vllm:spec_decode_num_draft_tokens_total", 0)
            pre = b.get("vllm:num_preemptions_total", 0) - a.get("vllm:num_preemptions_total", 0)
            key = "c6" if ph == "coding" else "c1"
            if dr:
                r[f"{key}_tokens_per_step"] = (ac + dr) / dr; r[f"{key}_accept"] = ac / dt if dt else None
                spans = r.get(f"{key}_span") or []
                # steps per sequence per wave = drafts / clients / waves (3 waves incl. warm-up)
                spw = dr / clients / max(1, len(spans))
                if spans: r[f"{key}_step_ms"] = mean(spans[1:]) / spw * 1000
            r[f"{key}_preemptions"] = pre
    return r


def fmt(v, nd=1):
    if v is None: return "-"
    return f"{v:,.{nd}f}"


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals: return None
    return median(vals), min(vals), max(vals)


def cell(vals, nd=1):
    a = agg(vals)
    if not a: return "-"
    return f"{fmt(a[0], nd)} [{fmt(a[1], nd)}–{fmt(a[2], nd)}]"


runs = {L: run_metrics(L, "native") for L in NAT} | {L: run_metrics(L, "vllm") for L in VLL}
with open(d / "runs.jsonl", "w") as f:
    for L, r in runs.items():
        f.write(json.dumps(r) + "\n")

# rows: (title, key or function, higher-is-better, decimals, unit)
def pool(labels, *keys):
    return [runs[L].get(k) for L in labels for k in keys]

ROWS = []
for k in ("60k", "196k", "505k"):
    ROWS.append((f"Cold TTFT {k} (s, seeds a+b: 6 samples)", ("pa_%s_ttft" % k, "pb_%s_ttft" % k), False, 2))
    ROWS.append((f"Cold prefill rate {k} (tok/s)", ("pa_%s_rate" % k, "pb_%s_rate" % k), True, 0))
for k in ("60k", "196k", "505k"):
    ROWS.append((f"Warm exact-repeat TTFT {k} (s)", ("pw_%s_ttft" % k,), False, 3))
ROWS += [
    ("Six-client 404k cold prime: wall to last first token (s)", ("prime_last_ttft",), False, 1),
    ("Prime aggregate prefill rate (tok/s)", ("prime_rate",), True, 0),
    ("Prime per-client TTFT mean (s)", ("prime_ttft_mean",), False, 1),
    ("Prime per-client TTFT min (s)", ("prime_ttft_min",), False, 1),
    ("Prime per-client TTFT max (s)", ("prime_ttft_max",), False, 1),
    ("Second cold 6 x 404k prefill on the same boot (C6 wave 0, s)", ("c6_w0_ttft_max",), False, 1),
    ("C6 404k coding decode, mean of waves 1-2 (tok/s)", ("c6_mean",), True, 1),
    ("C6 404k first-token delay, wave 1 after the prime (max, s)", ("c6_w1_ttft_max",), False, 2),
    ("C6 404k tokens per step per sequence", ("c6_tokens_per_step",), True, 2),
    ("C6 404k step from client spans (ms)", ("c6_step_ms",), False, 1),
    ("C6 404k native forward_ms (step timer)", ("c6_forward_ms",), False, 2),
    ("C1 404k coding decode, mean of waves 1-2 (tok/s)", ("c1_mean",), True, 1),
    ("C1 404k step (ms)", ("c1_step_ms",), False, 2),
    ("C1 404k tokens per step", ("c1_tokens_per_step",), True, 2),
    ("C1 404k first token, wave 1 (s)", ("c1_w1_ttft_max",), False, 2),
    ("25k edits C6, measured wave (tok/s)", ("k25c6_med",), True, 1),
    ("25k edits C1, measured wave (tok/s)", ("k25c1_med",), True, 1),
    ("Short decode C1, median of 6 waves (tok/s)", ("s1_med",), True, 1),
    ("Short decode C4, median of 6 waves (tok/s)", ("s4_med",), True, 1),
    ("Short decode C6, median of 6 waves (tok/s)", ("s6_med",), True, 1),
    ("Short decode C1 first wave (tok/s)", ("s1_first",), True, 1),
    ("Short decode C1 first token, median (s)", ("s1_ttft",), False, 2),
    ("400k essays pass 1: cold prime (s)", ("e400k_prime_s",), False, 1),
    ("400k essays pass 1: decode waves (tok/s, both waves)", ("e400k_waves",), True, 1),
    ("400k essays pass 2: prime (cache hit, s)", ("e400k2_prime_s",), False, 1),
    ("400k essays pass 2: decode waves (tok/s, both waves)", ("e400k2_waves",), True, 1),
    ("400k needles: mean seconds per request", ("n400_s",), False, 1),
    ("Boot to serving (s)", ("boot_s",), False, 0),
]


def values(labels, keys):
    out = []
    for L in labels:
        for k in keys:
            v = runs[L].get(k)
            if isinstance(v, list):
                out += [x for x in v if isinstance(x, (int, float))]
            elif isinstance(v, (int, float)):
                out.append(v)
    return out


print("| Metric | White Whale median [min–max] | vLLM median [min–max] | Native / vLLM | Winner |")
print("|---|---:|---:|---:|---|")
for title, keys, hib, nd in ROWS:
    a, b = agg(values(NAT, keys)), agg(values(VLL, keys))
    ratio = winner = "-"
    if a and b and a[0] and b[0]:
        if hib:
            ratio = f"{a[0] / b[0]:.2f}x"; winner = "native" if a[0] > b[0] else "vLLM"
        else:
            ratio = f"{b[0] / a[0]:.2f}x faster" if a[0] < b[0] else f"{a[0] / b[0]:.2f}x slower"
            winner = "native" if a[0] < b[0] else "vLLM"
    print(f"| {title} | {cell(values(NAT, keys), nd)} | {cell(values(VLL, keys), nd)} | {ratio} | {winner} |")

print()
print("Per-run values:")
KEYS = ["boot_s", "prime_last_ttft", "prime_ttft_mean", "prime_rate", "c6_w0_ttft_max", "c6_waves", "c6_w1_ttft_max",
        "c6_forward_ms", "c6_step_ms", "c6_tokens_per_step", "c1_waves", "c1_step_ms", "c1_tokens_per_step", "k25c6_waves", "k25c1_waves",
        "s1_waves", "s4_waves", "s6_waves", "pa_60k_ttft", "pa_196k_ttft", "pa_505k_ttft", "pb_60k_ttft", "pb_196k_ttft",
        "pb_505k_ttft", "pw_60k_ttft", "pw_196k_ttft", "pw_505k_ttft", "e400k_prime_s", "e400k_waves", "e400k2_prime_s",
        "e400k2_waves", "n400_ok", "n400_s", "n100_r68c", "c6_preemptions", "c1_preemptions", "c1_accept", "c6_accept", "client_failures", "xid"]
def short(v):
    if isinstance(v, float): return f"{v:.2f}"
    if isinstance(v, list): return "/".join(short(x) for x in v)
    return str(v)
print("| key | " + " | ".join(runs) + " |"); print("|---|" + "---|" * len(runs))
for k in KEYS:
    print(f"| {k} | " + " | ".join(short(runs[L].get(k)) for L in runs) + " |")

print()
print("Hash stability (identical across the engine's runs?):")
HK = ["prime_hash", "c6_hash", "c1_hash", "k25c6_sig", "k25c1_sig", "s1_sig", "s4_sig", "s6_sig", "n100_hash", "n400_hash",
      "e400k_prime_hash", "e400k_wave_hash", "e400k2_wave_hash"] + [f"p{s}_{k}_hash" for s in "awb" for k in ("60k", "196k", "505k")]
for k in HK:
    for name, labels in (("native", NAT), ("vLLM", VLL)):
        vs = [json.dumps(runs[L].get(k)) for L in labels]
        print(f"  {k:18s} {name:6s}: {'identical' if len(set(vs)) == 1 else 'DIFFER (' + str(len(set(vs))) + ' classes)'}")
n = runs[NAT[0]] if NAT else {}
for L in NAT:
    r = runs[L]
    print(f"  {L}: prime==ref {r.get('prime_hash') == PRIME}; C6 A1 rows {sum(1 for w in r.get('c6_hash', []) for i, h in enumerate(w) if h == A1[i])}/"
          f"{6 * len(r.get('c6_hash', []))}; C1 A1 {sum(1 for w in r.get('c1_hash', []) if w[0] == A1[0])}/{len(r.get('c1_hash', []))}; "
          f"100k needle r68c {r.get('n100_r68c')}")
ref = {x["wave"]: x for x in lines(REF25)}
for L in NAT:
    w = [x for x in lines(d / f"{L}-c6-25k-c6.jsonl") if "rows" in x]
    good = sum(1 for x in w if [(y.get("content_sha256"), y.get("reasoning_sha256")) for y in x["rows"]] ==
               [(y.get("content_sha256"), y.get("reasoning_sha256")) for y in ref[x["wave"]]["rows"]])
    print(f"  {L}: 25k C6 waves = e0-e2 reference {good}/{len(w)}")
for L in runs:
    r = runs[L]
    print(f"  {L}: needles 400k {r['n400_ok']}/{r['n400_n']} answers={r['n400_answers']}")
