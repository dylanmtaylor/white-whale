"""Flag bisect for the mixed-requests diagnostic (cuda_mixed_diag, binary main-diag).
crit 'batch': under T plus a subset of production.env's WW_* (P minus T's keys), does the three-session batch give the
3-token prompt the token of its warm solo run (abc a == solo a #2)? T fails, P passes: find the P flags that fix it.
crit 'cold': with P minus a subset, is the cold first solo run equal to the warm one (first-step KV a#1 == a#2)?
P fails, T passes: find the P flags whose removal fixes it.
Each probe is one test process (~7 s)."""
import re, subprocess, sys, os
S = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(S, "T")
prod = [l.strip() for l in open("/tmp/ww-inv/benchmarks/harness/production.env") if l.startswith("WW_")]
prod = [l for l in prod if not re.match(r"WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=", l)]
texp = {"WW_DRAFTER", "WW_PREFIX_RAM_MIB", "WW_PREFIX_DISK_MIB", "WW_PREFIX_DIR", "WW_PROMPT_LOOKUP", "WW_OUTPUT_LOOKUP",
        "WW_ADAPTIVE_LOOKUP", "WW_LOOKUP_K", "WW_C1_OUTPUT_CONSENSUS", "WW_AGENT_TEXT_CACHE",
        "WW_IDLE_TOOL_PREFILL_MAX_TOKENS", "WW_BATCH_TOPK", "WW_EXTEND_REPETITION", "WW_HEAD_ROW_TILES", "WW_EXPERT_EVICTION"}
flags = [l for l in prod if l.split("=", 1)[0] not in texp]
n = [0]
def probe(crit, subset):
    n[0] += 1
    tag = f"bis-{crit}-{n[0]:02d}"
    if crit == "batch":
        args = ["T"] + subset
    elif crit == "cold2":  # T + WW_FUSE_RESIDUAL=1 + subset: does the cold first run differ from the warm one?
        args = ["T", "WW_FUSE_RESIDUAL=1"] + [f for f in subset if not f.startswith("WW_FUSE_RESIDUAL=")]
    else:  # P minus subset: run on T plus (flags - subset)
        args = ["T"] + [f for f in flags if f not in subset]
    r = subprocess.run(["env", "-u", "SHELLOPTS", "bash", os.path.join(S, "run1.sh"), tag, os.environ.get("DIAG_BIN", "main-diag"), args[0],
                        "model::batch::tests::cuda_mixed_diag"] + args[1:], capture_output=True, text=True)
    log = open(os.path.join(T, tag + ".log")).read()
    m2 = re.search(r"DIAG solo a #1 (\[[^\]]*\]) c #1 \[[^\]]*\] a #2 (\[[^\]]*\]) \(first-step KV a#1 == a#2: (\w+)\)", log)
    mb = re.search(r"DIAG batch abc: \[(\[[^\]]*\])", log)
    if not (m2 and mb):
        print(tag, "no DIAG lines; rc", r.returncode, flush=True)
        return None
    ks = re.findall(r"DIAGK n=1 final KV of session 0 at pos \d+: (\w+)", log)
    cold_differs = m2.group(3) == "false" or (len(ks) >= 3 and ks[0] != ks[2])
    ok = (mb.group(1) == m2.group(2)) if crit == "batch" else cold_differs if crit == "cold2" else (not cold_differs)
    print(f"{tag} {crit} |subset|={len(subset)} solo#1 {m2.group(1)} solo#2 {m2.group(2)} kv {m2.group(3)} abc-a {mb.group(1)} final-KV #1/#2 {ks[0] if ks else '-'}/{ks[2] if len(ks) > 2 else '-'} -> {'PASS' if ok else 'fail'}  {' '.join(subset) if len(subset) <= 8 else ''}", flush=True)
    return ok
def ddmin(crit, items):
    """Smallest subset (greedy halving) for which probe passes; items must pass as a whole."""
    cur = list(items)
    gran = 2
    while len(cur) >= 2:
        size = max(1, len(cur) // gran)
        chunks = [cur[i:i + size] for i in range(0, len(cur), size)]
        reduced = False
        for c in chunks:
            if probe(crit, c):
                cur, gran, reduced = c, 2, True
                break
        if not reduced:
            for c in chunks:
                comp = [x for x in cur if x not in c]
                if comp and probe(crit, comp):
                    cur, gran, reduced = comp, max(gran - 1, 2), True
                    break
        if not reduced:
            if gran >= len(cur):
                break
            gran = min(len(cur), gran * 2)
    return cur
crit = sys.argv[1]
print(f"{len(flags)} production flags beyond T's exports", flush=True)
full = probe(crit, flags)
print("full set passes:", full, flush=True)
if full:
    res = ddmin(crit, flags)
    print("MINIMAL", crit, res, flush=True)
