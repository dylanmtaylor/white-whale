#!/usr/bin/env python3
"""Model multi-side confidence-gate policies at C3 from a solo (C1) WW_CONFIDENCE_TRACE log (CPU only).

docs/notes/multi-session-c3-2026-12-11.md §4. Each traced learned round (ideally a gate-off trace boot, full-width
curves) is treated as one session's multi round:
  - scores truncated to the multi width (WW_SPEC_K, 7 in production);
  - the policy side applied (confidence_replay.parse_side), kept k, accepted = min(traced accepted, k);
  - SESSIONS sessions per step, rows = SESSIONS * (1 + mean kept);
  - step(policy) = S_REF + row_ms * (rows(policy) - rows(reference)).
Greedy only: acceptance at T = 1 is not the traced greedy prefix. The round-boundary caveat of confidence_replay.py
applies (a policy cutting below the accepted length is an approximation, conservative).

  c3_gate_model.py TRACE.log[.gz] --s-ref 27.1 --row-ms 0.7,0.93,1.1 [--reference SIDE] [--width 7] [--sessions 3]
                   SIDE [SIDE ...]
Example (the note's table): the B2 trace boot,
  c3_gate_model.py benchmarks/results/agents/app-planning-20261210/app/trace.server.log.gz \
      fixed:0.5+survival:0.2 fixed:0.4+survival:0.2 cap:5 none
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_replay as cr  # noqa: E402


def run(rounds, spec: str, width: int):
    side = cr.parse_side(spec)
    prop = acc = cut = 0
    for r in rounds:
        sc = r.scores[:width]
        k = min([x.stop(sc) for x in side], default=len(sc))
        a_full = min(r.accepted, width)
        prop += k
        acc += min(a_full, k)
        cut += k < a_full
    n = len(rounds)
    return prop / n, acc / n, cut / n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("sides", nargs="+", help="multi-side policies (confidence_replay grammar, one side, no '/')")
    ap.add_argument("--s-ref", type=float, default=27.1, help="measured C3 step ms under the reference (session D)")
    ap.add_argument("--row-ms", default="0.7,0.93,1.1", help="ms per verify row at C3, comma list")
    ap.add_argument("--reference", default="fixed:0.5+survival:0.2", help="production multi side")
    ap.add_argument("--width", type=int, default=7)
    ap.add_argument("--sessions", type=int, default=3)
    a = ap.parse_args(argv)
    rows_ms = [float(x) for x in a.row_ms.split(",")]
    rounds, _ = cr.read_log(a.log)
    learned = [r for r in rounds if r.source == "learned" and r.scores and len(r.scores) >= a.width]
    if not learned:
        print("no learned rounds with full-width scores", file=sys.stderr)
        return 1
    gated = sum(1 for r in learned if r.kept < len(r.scores))
    print(f"learned rounds {len(learned)} (gated by the trace boot {gated}); width {a.width}, {a.sessions} sessions")
    rp, ra, _ = run(learned, a.reference, a.width)
    ref_rows, ref_tok = a.sessions * (1 + rp), 1 + ra
    print(f"reference {a.reference}: proposed {rp:.3f} accepted {ra:.3f} rows/step {ref_rows:.2f}; "
          f"breakeven acceptance per added row at {rows_ms[len(rows_ms) // 2]} ms: "
          f"{rows_ms[len(rows_ms) // 2] * a.sessions * ref_tok / a.s_ref:.3f}")
    print("multi side".ljust(34) + " prop   acc   rows  cut%  " + "  ".join(f"step@{m:.2f}  d%" for m in rows_ms))
    for spec in a.sides:
        p, acc, c = run(learned, spec, a.width)
        rows, tok = a.sessions * (1 + p), 1 + acc
        cells = []
        for m in rows_ms:
            step = a.s_ref + m * (rows - ref_rows)
            cells.append(f"{step:6.2f} {100 * ((tok / step) / (ref_tok / a.s_ref) - 1):+5.1f}")
        print(f"{spec:34s} {p:5.2f} {acc:5.3f} {rows:5.2f} {100 * c:4.1f}  " + "  ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
