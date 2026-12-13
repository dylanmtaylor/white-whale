"""Session X own-output check: per conversation, each completed idle replay (image at E) and the next foreground
request of that conversation: restored at E (hit; tier), below E (fallback), or no replay before it.
Input: <arm>/runs/own.jsonl (app_build rows: client, prompt_tokens, began) and own-lines.txt (engine log, -t)."""
import datetime, json, os, re, sys
from pathlib import Path
S = Path(__file__).resolve().parent


def ts(line):
    return datetime.datetime.fromisoformat(line[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()


def attr(arm):
    O = S / arm / "runs"
    t0 = os.path.getmtime(O / "metrics-own-before.json")
    recs = [json.loads(l) for l in open(O / "own.jsonl") if l.startswith("{")]
    reqs = {}
    for r in recs:
        if r.get("rows") and r.get("client") is not None:
            reqs[r["client"]] = sorted(r["rows"], key=lambda x: x["began"])
    owner = {}
    for c, rows in reqs.items():
        for x in rows:
            owner.setdefault(x["prompt_tokens"], set()).add(c)
    ev, tier = [], None
    for l in open(O / "own-lines.txt"):
        if not l[:4].isdigit() or ts(l) < t0:
            continue
        m = re.search(r'prefix tier=(\w+) tokens=(\d+)', l)
        if m:
            tier = (m.group(1), int(m.group(2)))
            continue
        m = re.search(r'prefix grid restore=([\w-]+) tokens=(\d+) prompt=(\d+) rows_saved=\d+( idle)?', l)
        if m:
            ev.append(dict(t=ts(l), kind=m.group(1), tokens=int(m.group(2)), prompt=int(m.group(3)), idle=bool(m.group(4)),
                           tier=tier[0] if tier and tier[1] == int(m.group(2)) else None))
            continue
        m = re.search(r'own-output replay tokens=(\d+) from=(\d+)', l)
        if m and ev and ev[-1]["idle"]:
            ev[-1]["replay_E"] = int(m.group(1))
    replays = {c: [] for c in reqs}
    out = []
    for e in ev:
        if e["idle"]:
            if "replay_E" not in e:
                continue
            # the conversation whose last finished request precedes the rendering and whose next request follows it
            cands = []
            for c, rows in reqs.items():
                prev = [x for x in rows if x["end"] <= e["t"] + 0.5]
                nxt = [x for x in rows if x["began"] >= e["t"] - 0.5]
                if prev and prev[-1]["prompt_tokens"] < e["prompt"] and (not nxt or nxt[0]["prompt_tokens"] >= e["replay_E"]):
                    # the rendering = previous prompt + its output + a few template tokens
                    gap = e["prompt"] - prev[-1]["prompt_tokens"] - (prev[-1].get("output_tokens") or 0)
                    if -8 <= gap <= 64:
                        cands.append((abs(gap), c))
            if len(cands) == 1 or (cands and sorted(cands)[0][0] < sorted(cands)[1][0]):
                replays[min(cands)[1]].append((e["t"], e["replay_E"]))
            else:
                replays.setdefault("unattributed", []).append((e["t"], e["replay_E"]))
            continue
        cs = owner.get(e["prompt"], set())
        if len(cs) != 1:
            out.append(dict(prompt=e["prompt"], status="unattributed"))
            continue
        c = next(iter(cs))
        done = [E for t, E in replays[c] if t < e["t"] and E <= e["prompt"]]
        exp = max(done) if done else None
        status = "no-replay" if exp is None else "hit" if e["tokens"] == exp else "above" if e["tokens"] > exp else "fallback"
        out.append(dict(client=c, prompt=e["prompt"], kind=e["kind"], tokens=e["tokens"], tier=e["tier"], expected=exp,
                        status=status))
    summary = {}
    for o in out:
        k = o["status"] + (f"/{o.get('tier')}" if o["status"] in ("hit", "fallback") else "")
        summary[k] = summary.get(k, 0) + 1
    return dict(arm=arm, summary=summary, replays={c: [E for _, E in v] for c, v in replays.items()}, requests=out)


if __name__ == "__main__":
    for arm in [a for a in sys.argv[1:] if a != "-v"]:
        r = attr(arm)
        print(json.dumps(r if "-v" in sys.argv else {k: r[k] for k in ("arm", "summary")}))
