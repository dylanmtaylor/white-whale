#!/usr/bin/env python3
"""Write the tokenizer micro-benchmark fixtures: one JSON file per fixture with the text segments the engine
encodes separately (message contents between control tokens). Output dir: argv[1] (default /tmp/ww-tok-fixtures)."""
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import edit_scaling  # noqa: E402
import long_ctx_decode  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ww-tok-fixtures"
os.makedirs(OUT, exist_ok=True)


def write(name, segments):
    segments = [s for s in segments if s]
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump({"name": name, "segments": segments}, f, ensure_ascii=False)
    print(f"{name}: {len(segments)} segments, {sum(len(s.encode()) for s in segments)} bytes")


def message_segments(messages):
    """Approximates the engine's segments: each message text, reasoning and tool-call argument value."""
    out = []
    for m in messages:
        for key in ("content", "reasoning_content"):
            v = m.get(key)
            if isinstance(v, str):
                out.append(v)
            elif isinstance(v, list):
                out += [b.get("text", "") for b in v if isinstance(b, dict)]
        calls = m.get("tool_calls")
        if isinstance(calls, str):
            out.append(calls)
        elif isinstance(calls, list):
            for c in calls:
                args = c.get("function", {}).get("arguments", "")
                try:
                    out += [v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                            for v in json.loads(args).values()]
                except (ValueError, AttributeError):
                    out.append(args)
    return out


# 1. The 400k essay prime (tools/long_ctx_decode.py, WORDS=127000, seed 4242): one 1.4 MB user segment.
write("essay-400k", [long_ctx_decode.context(4242, 127000) + "Reply with OK."])
# 2. The coding-gap vault history (404k input): one 1.44 MB user segment plus the reply.
hist = json.load(open(os.path.join(ROOT, "benchmarks/results/agents/vllm-gap-coding-20261205/histories.json")))
write("vault-404k", message_segments(hist["sessions"][0]["messages"]))
# 3. The six 25.6k code edits (tools/edit_scaling.py starts).
write("edit-25k", [edit_scaling.prompt(50 + 60 * i) for i in range(6)])
# 4. app_build transcripts (agent sessions: system prompt, tool calls, tool results, reasoning).
paths = sorted(glob.glob(os.path.join(ROOT, "benchmarks/results/agents/**/transcripts*/*.json"), recursive=True))
largest, segs, seen = [], [], set()
for p in paths:
    try:
        t = json.load(open(p))
    except ValueError:
        continue
    s = message_segments(t.get("messages", []) if isinstance(t, dict) else [])
    if sum(map(len, s)) > sum(map(len, largest)):
        largest = s
    for x in s:
        if x not in seen:
            seen.add(x)
            segs.append(x)
write("app-largest", largest)
write("app-all-unique", segs)
# 5. Mixed 1.4 MB agent transcript: repository code (Rust, CUDA, Python, shell), JSON results and Markdown prose.
files = []
for pat in ("src/*.rs", "native/*.cu", "tools/*.py", "benchmarks/harness/*.sh", "docs/*.md", "docs/notes/*.md",
            "benchmarks/results/agents/*.json"):
    files += sorted(glob.glob(os.path.join(ROOT, pat)))
parts, size, kinds = [], 0, {}
for p in files:
    ext = os.path.splitext(p)[1]
    if kinds.get(ext, 0) > 300_000:
        continue
    text = open(p, encoding="utf-8", errors="replace").read()[:60_000]
    kinds[ext] = kinds.get(ext, 0) + len(text)
    parts.append(text)
    size += len(text.encode())
    if size > 1_450_000:
        break
write("mixed-1.4mb-one", ["\n\n".join(parts)])
write("mixed-1.4mb-files", parts)
