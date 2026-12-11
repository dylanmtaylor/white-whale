#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Drafter-diff probe, step V (plans/drafter-diff-probe.md): replay White Whale's greedy app-fixture requests on the
vLLM reference with the target forced to White Whale's exact output ids, and compare the DSpark acceptance of both
engines on identical text.

    replay.py --ww-run DIR --vllm-base URL --out FILE [--tasks a,b] [--ctk JSON]

--ww-run is a White Whale held-boot run directory with
  <arm>.jsonl          app_build.py's records (per request: prompt_tokens, output_tokens, sha256)
  transcripts/<project>.json   app_build.py --transcripts (the conversations)
  server.log           the engine log with WW_CONFIDENCE_TRACE=1 `draft-confidence` lines
                       (`docker logs -t`, plain or .gz)
and --arm names the JSONL (default greedy-A).

Per request: the forced ids are [-1] + the concatenated `committed` lists of the request's trace session (index 0,
the prompt's sampled token, is not in the trace and stays free). The vLLM request is the same chat body app_build
sends (messages up to that assistant turn, tools, temperature 0) plus chat_template_kwargs, `ignore_eos`,
`max_tokens` = len(forced) and `vllm_xargs.force_ids`; /metrics is read before and after (C1, one request at a time).

Gates (a failing request is reported and left out of the totals): vLLM prompt_tokens == White Whale's; the output
digest (app_build.output_digest) == White Whale's row sha256; completion tokens == len(forced).
Output: one JSON line per request (both engines' rounds, accepted, accepted per position 1-5) and a summary line.
"""
import argparse
import gzip
import json
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))
import app_build  # noqa: E402
import ww_env  # noqa: E402

TRACE = re.compile(r"draft-confidence kept=(\d+) accepted=(\d+) scores=\[[^\]]*\] session=(\d+) step=\d+ round=(\d+) "
                   r"source=(\w+) width=(\d+) .*?pos=(\d+) prompt=(\d+) committed=\[([^\]]*)\]")
SPEC = re.compile(r'^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total\{[^}]*\} (\S+)$')
POS = re.compile(r'^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\} (\S+)$')
K = 5


def sessions(log: Path):
    """Trace sessions in admission order: {id: dict(prompt, rounds=[(source, width, kept, accepted, committed)])}."""
    opener = gzip.open if log.suffix == ".gz" else open
    out = {}
    with opener(log, "rt", errors="replace") as f:
        for line in f:
            m = TRACE.search(line)
            if not m:
                continue
            kept, acc, sid, rnd, src, width, pos, prompt, committed = m.groups()
            s = out.setdefault(int(sid), dict(prompt=int(prompt), rounds=[]))
            ids = [int(x) for x in committed.split(",") if x.strip()]
            s["rounds"].append((int(rnd), src, int(width), int(kept), int(acc), ids))
    for s in out.values():
        s["rounds"].sort()
    return out


def ww_counts(rounds):
    learned = [r for r in rounds if r[1] == "learned" and r[3] == K]
    per_pos = [sum(1 for r in learned if r[4] > i) for i in range(K)]
    return dict(rounds=len(learned), accepted=sum(r[4] for r in learned), per_pos=per_pos,
                other_rounds=len(rounds) - len(learned))


def vllm_metrics(base, key):
    req = Request(base.rstrip("/") + "/metrics", headers=ww_env.auth_headers(key))
    with urlopen(req, timeout=60) as r:
        text = r.read().decode()
    d = dict(drafts=0.0, draft_tokens=0.0, accepted_tokens=0.0, per_pos=[0.0] * K)
    for line in text.splitlines():
        m = SPEC.match(line)
        if m:
            d[m.group(1)] += float(m.group(2))
        m = POS.match(line)
        if m and int(m.group(1)) < K:
            d["per_pos"][int(m.group(1))] += float(m.group(2))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ww-run", required=True)
    ap.add_argument("--arm", default="greedy-A")
    ap.add_argument("--vllm-base", required=True)
    ap.add_argument("--model", default=ww_env.model_id())
    ap.add_argument("--ctk", default='{"thinking": true, "reasoning_effort": "high"}')
    ap.add_argument("--tasks", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="first request only (step V0)")
    args = ap.parse_args()
    run = Path(args.ww_run)
    key = ww_env.client_key(args.vllm_base)
    log = next(p for p in (run / "server.log", run / "server.log.gz") if p.exists())
    sess = sessions(log)
    order = sorted(sess)
    records = [json.loads(x) for x in (run / f"{args.arm}.jsonl").read_text().splitlines() if x.strip()]
    tasks = [r for r in records if "task" in r and "rows" in r and not r.get("summary")]
    want = set(filter(None, args.tasks.split(",")))
    cursor = 0
    totals = dict(ok=0, failed=0, ww_rounds=0, ww_acc=0, ww_pos=[0] * K, v_drafts=0.0, v_acc=0.0, v_pos=[0.0] * K)
    with open(args.out, "w") as out:
        for rec in tasks:
            transcript = None
            for p in (run / "transcripts").glob("*.json"):
                t = json.loads(p.read_text())
                if t["task"] == rec["task"]:
                    transcript = t
            if transcript is None:
                raise SystemExit(f"no transcript for {rec['task']}")
            msgs = transcript["messages"]
            # the task's own requests are the last len(rows) assistant turns: the frozen agent history (--history)
            # before the task has assistant messages of its own
            turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"][-len(rec["rows"]):]
            for row, at in zip(rec["rows"], turns):
                # the next trace session with this prompt length and output length
                while cursor < len(order):
                    s = sess[order[cursor]]
                    cursor += 1
                    n = 1 + sum(len(r[5]) for r in s["rounds"])
                    if s["prompt"] == row["prompt_tokens"] and n == row["output_tokens"]:
                        break
                else:
                    raise SystemExit(f"no trace session for {rec['task']} request {row['turn']}/{row['request']}")
                if want and rec["task"] not in want:
                    continue
                forced = [-1] + [t for r in s["rounds"] for t in r[5]]
                extra = {"chat_template_kwargs": json.loads(args.ctk), "ignore_eos": True,
                         "vllm_xargs": {"force_ids": ",".join(map(str, forced))}}
                m0 = vllm_metrics(args.vllm_base, key)
                o = app_build.request(args.vllm_base, key, msgs[:at], len(forced), args.model, extra)
                m1 = vllm_metrics(args.vllm_base, key)
                u = o["usage"] or {}
                gates = dict(prompt=u.get("prompt_tokens") == row["prompt_tokens"],
                             digest=app_build.output_digest([o]) == row["sha256"],
                             length=u.get("completion_tokens") == len(forced))
                ww = ww_counts(s["rounds"])
                v = dict(drafts=m1["drafts"] - m0["drafts"], accepted=m1["accepted_tokens"] - m0["accepted_tokens"],
                         per_pos=[b - a for a, b in zip(m0["per_pos"], m1["per_pos"])])
                line = dict(task=rec["task"], turn=row["turn"], request=row["request"], tokens=len(forced),
                            gates=gates, ww=ww, vllm=v)
                if not gates["digest"]:
                    # keep vLLM's parsed output beside the record: a digest failure with equal prompt and length is
                    # a free index 0 or a parser rendering difference; this file tells which (session K: undiagnosed)
                    with open(args.out + ".outputs.jsonl", "a") as f:
                        f.write(json.dumps(dict(task=rec["task"], turn=row["turn"], request=row["request"],
                                                reasoning=o["reasoning"], content=o["content"], calls=o["calls"],
                                                finish=o["finish"])) + "\n")
                out.write(json.dumps(line) + "\n")
                out.flush()
                if all(gates.values()):
                    totals["ok"] += 1
                    totals["ww_rounds"] += ww["rounds"]
                    totals["ww_acc"] += ww["accepted"]
                    totals["v_drafts"] += v["drafts"]
                    totals["v_acc"] += v["accepted"]
                    for i in range(K):
                        totals["ww_pos"][i] += ww["per_pos"][i]
                        totals["v_pos"][i] += v["per_pos"][i]
                else:
                    totals["failed"] += 1
                print(json.dumps(line), file=sys.stderr)
                if args.dry_run:
                    break
            if args.dry_run:
                break
        t = totals
        summary = dict(summary=True, ok=t["ok"], failed=t["failed"],
                       ww_acc_per_round=round(t["ww_acc"] / t["ww_rounds"], 4) if t["ww_rounds"] else None,
                       vllm_acc_per_draft=round(t["v_acc"] / t["v_drafts"], 4) if t["v_drafts"] else None,
                       ww_per_pos=[round(x / t["ww_rounds"], 4) for x in t["ww_pos"]] if t["ww_rounds"] else None,
                       vllm_per_pos=[round(x / t["v_drafts"], 4) for x in t["v_pos"]] if t["v_drafts"] else None,
                       ww_rounds=t["ww_rounds"], vllm_drafts=t["v_drafts"])
        out.write(json.dumps(summary) + "\n")
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
