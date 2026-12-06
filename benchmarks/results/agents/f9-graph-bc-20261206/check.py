"""F9 (decode graphs stage B/C, 2026-12-06) identity and counter gates for one arm. Usage:
python3 -I check.py <dir> <label> [--graph] [--verify] [--inject] [--off] [--arena2]
Hashes: prime = reference, C6 coding rows = vllm-gap A1 per client, C1 rows = A1[0] (330a1176, the r68c N1/N2 C1
reference), 25k C6 rows (content + reasoning) = the e0-e2 C2 wave of the same index.
--graph: final /metrics decode_graph present, disabled false, capture_failed / node_mismatch / input_mismatch /
span_error / region_failed / capture_disabled = 0 (--inject: capture_failed = 1), routes_mismatched = 0, head and tail
replays > 0; --verify additionally routes_verified > 0. --off: decode_graph block absent. --arena2: decode_arena_v2
enabled, survivors = foreign_thread = disabled_steps = 0, poison_checked > 0 when poison was requested, no POISON CHECK
FAILED line. Exit 1 on any failure."""
import gzip, json, sys
from pathlib import Path
d = Path(sys.argv[1]).resolve(); label = sys.argv[2]; opts = sys.argv[3:]
PRIME = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]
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
        info.append(f"{'c1' if suf else 'c6'} {good}/{tot}"); good == tot or fail.append("c1" if suf else "c6")
ref = {r["wave"]: r for r in lines(REF25)}
def sig(r):
    return [(x.get("content_sha256"), x.get("reasoning_sha256")) for x in r["rows"]]
c6 = lines(d / f"{label}-c6-25k-c6.jsonl")
if c6:
    good = sum(1 for r in c6 if sig(r) == sig(ref[r["wave"]]))
    info.append(f"25k {good}/{len(c6)} waves"); good == len(c6) or fail.append("25k")
m = {}
try:
    m = json.loads((d / f"{label}.metrics-final.json").read_text())
except Exception:
    fail.append("no final metrics")
lp = d / f"{label}.server.log.gz"
log = gzip.open(lp, "rt", errors="replace").read() if lp.exists() else ""
g = m.get("decode_graph")
if "--off" in opts and g is not None:
    fail.append("decode_graph block present")
if "--graph" in opts:
    if not g:
        fail.append("decode_graph block missing")
    else:
        fb = g.get("graph_fallbacks", {})
        info.append("graph " + json.dumps({k: g.get(k) for k in ("mode", "disabled", "graph_replays", "graph_captures", "replays_by_segment", "captures_by_segment", "graphs", "nodes_by_segment", "real_rows", "padded_rows", "table_uploads", "routes_verified", "routes_mismatched")}, separators=(",", ":")))
        info.append("fallbacks " + json.dumps(fb, separators=(",", ":")))
        if g.get("disabled"): fail.append("disabled")
        cf = fb.get("capture_failed", 0)
        if "--inject" in opts:
            cf == 1 or fail.append(f"capture_failed={cf} (expected 1)")
            "INJECT_FAIL launching" in log or fail.append("no injected-launch log line")
        elif cf: fail.append(f"capture_failed={cf}")
        for k in ("node_mismatch", "input_mismatch", "span_error", "region_failed", "capture_disabled"):
            if fb.get(k): fail.append(f"{k}={fb[k]}")
        if g.get("routes_mismatched"): fail.append("routes_mismatched")
        rb = g.get("replays_by_segment", {})
        if not rb.get("head") or not rb.get("tail"): fail.append("head/tail replays = 0")
        if "--verify" in opts and not g.get("routes_verified"): fail.append("routes_verified = 0")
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
print(f"{label}: " + "; ".join(info) + (f"; FAIL: {', '.join(fail)}" if fail else "; PASS"))
sys.exit(1 if fail else 0)
