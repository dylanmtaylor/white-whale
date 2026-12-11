"""Per-request G-b1 table from an engine log (WW_TIMING_RESTORES=1 + own-output check lines) and the poller's
requests. Usage: analyze.py ENGINE_LOG REQUESTS_JSONL [--json OUT]."""
import json, re, sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from decode import piece  # noqa: E402

log = open(sys.argv[1], errors="replace").read().splitlines()
reqs = [json.loads(l) for l in open(sys.argv[2]) if '"event": "request"' in l]
since = next((json.loads(l)["t"] for l in open(sys.argv[2]) if '"event": "start"' in l), 0)
def started(r):
    import datetime
    v = r.get("started_at")
    if isinstance(v, (int, float)):
        return v / (1000 if v > 1e11 else 1)
    try:
        return datetime.datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0
reqs = [r for r in reqs if started(r) >= since - 1 and r["prompt_tokens"] > 64]
replays = {}   # E -> end_clip
for l in log:
    m = re.search(r"own-output replay tokens=(\d+) from=(\d+) rows=(\d+) end_clip=(\d)", l)
    if m:
        replays[int(m.group(1))] = dict(start=int(m.group(2)), rows=int(m.group(3)), end_clip=m.group(4) == "1")
checks, restores = {}, {}
for i, l in enumerate(log):
    m = re.search(r"own-output check prompt=(\d+) rendering=(\d+) common=(\d+) e=(\d+) reaches_e=(\w+) covered=(\w+) want=(\[.*?\]) got=(\[.*?\])", l)
    if m:
        p = int(m.group(1)); want = json.loads(m.group(7)); got = json.loads(m.group(8))
        checks[p] = dict(rendering=int(m.group(2)), common=int(m.group(3)), e=int(m.group(4)),
                         reaches_e=m.group(5) == "true", covered=m.group(6) == "true", want=want, got=got)
    m = re.search(r"prefix grid restore=(\S+) tokens=(\d+) prompt=(\d+) rows_saved=(\d+)$", l.strip())
    if m:
        restores[int(m.group(3))] = dict(kind=m.group(1), tokens=int(m.group(2)))
rows = []
for r in sorted(reqs, key=lambda r: r.get("started_at") or 0):
    p = r["prompt_tokens"]; c = checks.get(p); rs = restores.get(p, {})
    kind = "first/other"
    if c:
        tail = c["got"][c["got"].index(128803) + 1:] if c["covered"] and 128803 in c["got"] else []
        txt = "".join(piece(t) for t in tail[:4])
        kind = "tool" if "result" in txt or "tool" in txt else ("user" if c["covered"] else "?")
    rep = replays.get(c["e"]) if c else None
    hit = bool(c and rs.get("tokens") == c["e"] and c["reaches_e"])
    restorable = bool(rep and (rep["end_clip"] or c["e"] == (p - 1) // 64 * 64))
    diff = ""
    if c and not c["reaches_e"]:
        k = c["want"].index(c["want"][0])  # window starts 6 before the first difference
        lo = min(6, c["common"])
        diff = f"want {''.join(piece(t) for t in c['want'][lo:lo+8])!r} got {''.join(piece(t) for t in c['got'][lo:lo+8])!r}"
    rows.append(dict(prompt=p, restored=r.get("restored_prefix_tokens"), computed=p - (r.get("restored_prefix_tokens") or 0),
                     ttft_ms=r.get("ttft_ms"), out=r.get("generated_tokens"), wire=r.get("wire"), restore=rs.get("kind", "none"),
                     turn=kind if c else "no-rendering", resend_exact=(c["reaches_e"] if c else None),
                     replay=("not run" if c and not rep else (f"{rep['rows']} rows end_clip={int(rep['end_clip'])}" if rep else "")),
                     eligible=restorable and bool(c and c["reaches_e"]), restorable=restorable, e=c["e"] if c else None, hit=hit, diff=diff))
print(f"{'prompt':>7} {'restored':>8} {'comp':>6} {'ttft':>7} {'out':>5} {'turn':>12} {'restore':>17} {'exact':>5} {'E':>6} {'replay':>22} {'elig':>4} hit  diff")
for x in rows:
    print(f"{x['prompt']:>7} {x['restored'] or 0:>8} {x['computed']:>6} {x['ttft_ms'] or 0:>7.0f} {x['out'] or 0:>5} {x['turn']:>12} "
          f"{x['restore']:>17} {str(x['resend_exact']):>5} {x['e'] or 0:>6} {x['replay']:>22} {int(x['eligible']):>4} {int(x['hit'])}  {x['diff']}")
el = [x for x in rows if x["eligible"]]
print(f"requests {len(rows)}; with a rendering {sum(1 for x in rows if x['resend_exact'] is not None)}; re-send exact "
      f"{sum(1 for x in rows if x['resend_exact'])}; restorable (replay ran, E a step end of the next prompt) {sum(x['restorable'] for x in rows)}; eligible (restorable and re-send exact) {len(el)}; hits {sum(x['hit'] for x in rows)}"
      f" (eligible hits {sum(x['hit'] for x in el)})")
if "--json" in sys.argv:
    json.dump(rows, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
