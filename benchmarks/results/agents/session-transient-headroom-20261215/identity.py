"""usage: identity.py BOOT...: greedy and T = 1 identity across the boots of session transient-headroom: the harness
prime / arm verdicts (prime hashes, coding rows vs A1_TURN1, 25k vs REF25, C6 / C1 rows), the planning greedy digest
(reference 04b240a7b7a0 with turn steps on at boot) and every T = 1 half's task hashes (equal across boots)."""
import json, os, sys
S = os.path.dirname(os.path.abspath(__file__))
def last(path):
    rows = [json.loads(l) for l in open(path) if l.strip().startswith("{")]
    return ([r for r in rows if r.get("summary")] or rows or [{}])[-1]
ref = None
for b in sys.argv[1:]:
    d = f"{S}/{b}"
    sess = json.load(open(f"{d}/session.json"))
    pr = sess.get("prime_result") or {}
    prime_ok = {k: v.get("hashes_ok") for k, v in pr.items() if isinstance(v, dict) and "hashes_ok" in v}
    arm = json.loads(open(f"{d}/arms.jsonl").readline())["phases"]
    arm_h = {k: f"{(v.get('hashes') or {}).get('good')}/{(v.get('hashes') or {}).get('total')}" for k, v in arm.items()}
    gf = last(f"{d}/runs/gf.jsonl").get("sha256", "")[:12]
    t1 = {}
    for f in sorted(os.listdir(f"{d}/runs")):
        if f.startswith("t1-") and f.endswith(".jsonl"):
            t1[f[:-6]] = last(f"{d}/runs/{f}").get("hashes")
    same = "reference" if ref is None else ("equal" if t1 == ref else "DIFFERENT")
    ref = ref or t1
    print(f"{b}: prime {prime_ok}; arm {arm_h}; planning greedy {gf} ({'ok' if gf == '04b240a7b7a0' else 'DIFF'}); T=1 halves {len(t1)} {same}")
