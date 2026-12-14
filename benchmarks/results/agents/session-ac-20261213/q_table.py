#!/usr/bin/env python3
"""usage: q_table.py ARM...: session AC queue-pin-only arms (context-restore round 3, "pin exercised" row). Per arm:
pass-2 last TTFT and per-client TTFTs, pass-2 prime restores by tier (RAM / disk, async), wave max TTFT pass 1 / pass 2,
P3b last TTFT, synchronous fallbacks (prefix_restore_async.sync_reads) after pass 1 / pass 2 / at the end, the queue-pin
counters, identity (pass 2 = pass 1 per client, prompt tokens, C6 rows = A1), essay wave and C6 median tok/s."""
import importlib.util, json, sys
from pathlib import Path
S = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("an", S / "analyze.py"); an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)
print("| Arm | Pass-2 last TTFT (s) | Pass-2 prime RAM / disk (async) | Wave max TTFT p1 / p2 (s) | P3b (s) | sync reads p1 / p2 / end | pin taken / refused / capped / held | Identity | Essay waves p1 / p2 tok/s | C6 tok/s |")
print("|---|---:|---|---|---:|---|---|---|---|---:|")
for a in sys.argv[1:]:
    r = an.arm(a)
    runs = S / a / "runs"
    lo, hi = an.window(runs, "400k2")
    p2 = an.loadj(runs / "essays" / f"{a}-400k2.jsonl"); p1 = an.loadj(runs / "essays" / f"{a}-400k.jsonl")
    tl = [t for t in an.tier_lines(runs, lo, hi) if t[1] > 399000][:6]  # the prime: the first six ~401k restores of pass 2
    ram = sum(t[0] == "ram" for t in tl); disk = sum(t[0] == "disk" for t in tl); asy = sum(t[2] for t in tl)
    sr = [json.load(open(runs / f"metrics-{t}-after.json"))["prefix_restore_async"]["sync_reads"] for t in ("400k", "400k2", "c6")]
    pin = json.load(open(runs / "metrics-c6-after.json")).get("prefix_queue_pin") or {}
    wmax = lambda rows: ", ".join(f"{max(w['ttft_s']):.2f}" for w in rows[1:])
    ident = r["identity_p2_eq_p1"] and r["prompt_tokens_eq"] and r["c6_rows_eq_A1"]
    print(f"| {a} | **{r['p2_last_ttft']:.2f}** ({', '.join(f'{x:.2f}' for x in r['p2_ttfts'])}) | {ram} / {disk} ({asy}) | {wmax(p1)} / {wmax(p2)} | "
          f"{r['p3b_last_ttft']:.2f} | {sr[0]} / {sr[1]} / {sr[2]} | "
          f"{pin.get('taken', '–')} / {pin.get('evictions_refused', '–')} / {pin.get('capped', '–')} / {pin.get('held', '–')} | "
          f"{'p2 = p1, tokens equal, C6 = A1' if ident else 'DIFF'} | {r['waves_tok_s_p1']} / {r['waves_tok_s_p2']} | {r['c6_median_decode_tok_s']} |")
