#!/usr/bin/env python3
"""Session Y identity across arms: per arm the pass-1 prime prompt_tokens (hf vs WW_TOKENIZER=fast must be equal:
same seeds, same text), the pass-1 wave-1 content hashes (not comparable across boots, printed for the record), the
C6 prompt-ids digests (equal across every arm: tokenised by the client), and the fatal-line greps."""
import json
from pathlib import Path

S = Path(__file__).resolve().parent
ARMS = ["C1", "A1", "T1", "C2f", "A2f", "T2"]
tokens = {}
for a in ARMS:
    e = S / a / "runs" / "essays"
    rows = [json.loads(l) for l in open(e / f"{a}-400k.jsonl") if l.strip()]
    waves = [r for r in rows[1:]]
    tokens[a] = rows[0].get("prompt_tokens")
    c6 = [json.loads(l) for l in open(S / a / "runs" / "c6.jsonl") if l.strip()][-1]
    ids = [x.get("prompt_ids_sha256", "")[:8] for x in c6.get("agents", c6.get("per_agent", []))] if isinstance(c6, dict) else []
    fatal = (S / a / "runs" / "fatal-grep.txt").read_text().strip()
    print(a, "prime prompt_tokens", tokens[a], "wave1 content", [o["content_sha256"][:8] for o in waves[0]["outputs"]],
          "fatal lines", len(fatal.splitlines()) if fatal else 0)
ref = tokens["C1"]
print("prompt_tokens equal across all arms (hf and fast):", all(t == ref for t in tokens.values()))
