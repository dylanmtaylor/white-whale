"""R3-1 (2026-12-06; from the F8/F2b check.py; reports the first differing row) identity and counter gates for one arm. Usage:
python3 -I check.py <dir> <label> [--cp] [--off] [--nowait] [--wait] [--arena2]
Hashes: prime = reference, C6 coding rows = vllm-gap A1 per client, C1 rows = A1[0] (330a1176, the r68c N1/N2 C1
reference), 25k C6 rows (content + reasoning) = the e0-e2 C2 wave of the same index.
r79: 100k needle (needle_hash.py --seed 3901 --words 32000, depths 0.3 / 0.95, 400 tokens; <label>-nhash.jsonl, arm
kind abxn or nhash): content and reasoning hashes per depth = the r68c reference (r78 B68 = B71 = B74 = B75 = B77w32).
A difference is an output-class change on the prompt path (r76's 8 MiB cuBLAS workspace moved it; r78 section 1).
--arena2: decode_arena_v2
enabled, survivors = foreign_thread = disabled_steps = 0, poison_checked > 0 when poison was requested, no POISON CHECK
FAILED line. Exit 1 on any failure."""
import gzip, json, sys
from pathlib import Path
d = Path(sys.argv[1]).resolve(); label = sys.argv[2]; opts = sys.argv[3:]
PRIME = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]
NEEDLE = {0.3: ("e3b0c44298fc", "061524684184"), 0.95: ("4a6fdf5d7a52", "c7a81ed537b4")}  # (content, reasoning)
# --needle-r77: expect the r76 / r77 class instead (8 MiB cuBLAS workspace; the controls of the r79 workspace bracket)
NEEDLE_R77 = {0.3: ("8cc7e58933b4", "bad6440fb197"), 0.95: ("e3b0c44298fc", "a225ed9fcac7")}
if "--needle-r77" in opts: NEEDLE = NEEDLE_R77
REF25 = d.parent / "e0-e2-20261205" / "C2-c6-25k-c6.jsonl"
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
fail = []; info = []
pr = lines(d / f"{label}.prime.jsonl")
if pr:
    ok = [r["sha256"][:8] for r in pr[0]["rows"]] == PRIME
    info.append(f"prime {'ok' if ok else 'DIFF'}"); ok or fail.append("prime")
for suf, n in (("", 6), ("-c1", 1)):
    waves = [r for r in lines(d / f"{label}{suf}.jsonl") if "rows" in r]
    if waves:
        good = sum(1 for r in waves for i, x in enumerate(r["rows"]) if x["sha256"][:8] == A1[i]); tot = n * len(waves)
        bad = [(w, i, x["sha256"][:8]) for w, r in enumerate(waves) for i, x in enumerate(r["rows"]) if x["sha256"][:8] != A1[i]]
        if bad: info.append(f"first diff {'c1' if suf else 'c6'} wave {bad[0][0]} row {bad[0][1]} {bad[0][2]} != {A1[bad[0][1]]}")
        info.append(f"{'c1' if suf else 'c6'} {good}/{tot}"); good == tot or fail.append("c1" if suf else "c6")
ref = {r["wave"]: r for r in lines(REF25)}
def sig(r):
    return [(x.get("content_sha256"), x.get("reasoning_sha256")) for x in r["rows"]]
c6 = lines(d / f"{label}-c6-25k-c6.jsonl")
if c6:
    good = sum(1 for r in c6 if sig(r) == sig(ref[r["wave"]]))
    info.append(f"25k {good}/{len(c6)} waves"); good == len(c6) or fail.append("25k")
nh = lines(d / f"{label}-nhash.jsonl")
if (d / f"{label}-nhash.jsonl").exists():
    # r81: --allow-oom (production repro arms): HTTP 500 "out of memory" rows are reported, not failed; every answered
    # depth must still match. Any other HTTP error fails.
    errs = [r for r in nh if "http_error" in r]
    oomrows = [r for r in errs if r["http_error"] == 500 and "out of memory" in r.get("body", "")]
    if errs: info.append(f"needle100k errors {len(errs)} (oom {len(oomrows)} at depth {[r['depth'] for r in oomrows]})")
    if errs and not ("--allow-oom" in opts and len(oomrows) == len(errs)): fail.append("needle100k http error")
    ans = [r for r in nh if "http_error" not in r]
    bad = [r["depth"] for r in ans if NEEDLE.get(r["depth"]) != (r["content_sha"], r["reasoning_sha"])]
    seen = {r["depth"] for r in ans} | ({r["depth"] for r in oomrows} if "--allow-oom" in opts else set())
    good = len(ans) - len(bad)
    info.append(f"needle100k{'(r77 class)' if NEEDLE is NEEDLE_R77 else ''} {good}/{len(NEEDLE)}" + (f" (diff at depth {bad})" if bad else ""))
    if bad or seen != set(NEEDLE): fail.append("needle100k")
for x in sorted(d.glob(f"{label}-nhashx-*.jsonl")):
    rows = lines(x); e = [r for r in rows if "http_error" in r]
    info.append(f"{x.stem.split('-', 1)[1]} {len(rows) - len(e)}/{len(rows)} answered")
    if e and "--allow-oom" not in opts: fail.append(f"{x.stem} http error")
m = {}
try:
    m = json.loads((d / f"{label}.metrics-final.json").read_text())
except Exception:
    fail.append("no final metrics")
lp = d / f"{label}.server.log.gz"
log = gzip.open(lp, "rt", errors="replace").read() if lp.exists() else ""
# --cp: final /metrics cp_index present, exchanges > 0, boot log "context-parallel decode index active";
#       unavailable / unsupported_mode / shard_alloc_failures reported (shard_alloc_failures must be 0).
# --off: cp_index block absent. --nowait: decode_moe.path resident-nowait, boot line, resident_wait_layers 0,
#       resident_nowait_layers > 0, route_reads == layers, plan_mismatches 0. --wait: path resident-wait, nowait layers 0.
cp = m.get("cp_index")
if "--off" in opts and cp is not None:
    fail.append("cp_index block present")
if "--cp" in opts:
    if not cp:
        fail.append("cp_index block missing")
    else:
        info.append("cp " + json.dumps(cp, separators=(",", ":")))
        if not cp.get("exchanges"): fail.append("exchanges = 0")
        if cp.get("shard_alloc_failures"): fail.append(f"shard_alloc_failures={cp['shard_alloc_failures']}")
        if cp.get("unsupported_mode"): fail.append(f"unsupported_mode={cp['unsupported_mode']}")
    "context-parallel decode index active" in log or fail.append("no 'context-parallel decode index active' line")
dm = m.get("decode_moe") or {}
if "--nowait" in opts or "--wait" in opts:
    info.append("decode_moe " + json.dumps(dm, separators=(",", ":")))
if "--nowait" in opts:
    if dm.get("path") != "resident-nowait": fail.append(f"path={dm.get('path')}")
    "decode MoE path: resident no-wait" in log or fail.append("no 'resident no-wait' boot line")
    if dm.get("resident_wait_layers"): fail.append("resident_wait_layers > 0")
    if not dm.get("resident_nowait_layers"): fail.append("resident_nowait_layers = 0")
    if dm.get("resident_nowait_route_reads") != dm.get("resident_nowait_layers"): fail.append("route_reads != nowait_layers")
    if dm.get("resident_nowait_plan_mismatches"): fail.append(f"plan_mismatches={dm['resident_nowait_plan_mismatches']}")
if "--wait" in opts:
    if dm.get("path") != "resident-wait": fail.append(f"path={dm.get('path')}")
    if dm.get("resident_nowait_layers"): fail.append("resident_nowait_layers > 0")
if "--arena2" in opts:
    a = m.get("decode_arena_v2", {})
    keys = ["enabled", "arena_v2_hits", "arena_v2_grows", "arena_v2_fallbacks", "arena_v2_foreign_thread", "arena_v2_disabled_steps", "arena_v2_survivors", "arena_v2_poison_checked", "arena_v2_poison_unchecked"]
    info.append("arena2 " + " ".join(f"{k.replace('arena_v2_', '')}={a.get(k)}" for k in keys))
    if not a.get("enabled"): fail.append("arena2 not enabled")
    for k in ("arena_v2_survivors", "arena_v2_foreign_thread", "arena_v2_disabled_steps"):
        if a.get(k): fail.append(k)
    env = (d / f"{label}.env").read_text() if (d / f"{label}.env").exists() else ""
    if "DS4_DECODE_ARENA_POISON=1" in env and not a.get("arena_v2_poison_checked"): fail.append("poison_checked=0")
    if "POISON CHECK FAILED" in log: fail.append("POISON CHECK FAILED")
# r81 --scratch: the candidate's dense-scratch recovery: scratch_recovery_failures 0 in the final /metrics, no
# `request error` line with phase prefill / decode / admit / resume, request_errors.out_of_memory 0.
if "--scratch" in opts:
    sr = {k: m.get(k) for k in ("scratch_recoveries", "scratch_recovery_failures")}
    re_ = m.get("request_errors") or {}
    info.append(f"scratch {sr} request_errors {re_} dense-scratch lines {log.count('scratch recovery: dense-scratch')}")
    if sr.get("scratch_recovery_failures"): fail.append("scratch_recovery_failures > 0")
    if re_.get("out_of_memory"): fail.append("request_errors.out_of_memory > 0")
    if "scratch recovery failed" in log: fail.append("scratch recovery failed line")
    for ph in ("prefill", "decode", "admit", "resume"):
        if f"phase={ph} " in log: fail.append(f"request error phase={ph}")
print(f"{label}: " + "; ".join(info) + (f"; FAIL: {', '.join(fail)}" if fail else "; PASS"))
sys.exit(1 if fail else 0)
