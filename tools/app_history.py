#!/usr/bin/env python3
"""Deterministic frozen agent history for tools/app_build.py (`--history N`): ~N tokens of earlier app-building work
(user requests, planning in `reasoning_content`, write_file / run tool calls with complete file contents, canned tool
results, short answers), prepended before a session's first task so its prompts start in the ~40-55k regime of a real
coding-agent session instead of ~3k.

Pure stdlib and seeded (`random.Random(seed)`): the same (seed, N) gives byte-identical messages on every host, with or
without the `tokenizers` module, so prompts (and greedy outputs) are reproducible and the prefix tier restores them.
Sizing uses a character proxy (CHARS_PER_TOKEN, calibrated against the checkpoint tokenizer on this generator's own
output; tests/test_app_build.py checks the real count is within +-2 % of N when `tokenizers` is importable). The count
is of message text (reasoning, content, tool-call names and arguments, tool results) plus MESSAGE_OVERHEAD per message;
the rendered prompt adds the system prompt, the tool definitions and the template's role markers on top.

  python3 tools/app_history.py --tokens 40000 --seed 1 > history.json      # inspect
  uv run --with tokenizers==0.22.2 python tools/app_history.py --tokens 40000 --count   # real token count
"""
import argparse
import hashlib
import json
import os
import random
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tools/ww_env.py, also under python3 -I

VERSION = 1
DEFAULT_SEED = 20261209
# Characters per token by text kind, calibrated with the checkpoint tokenizer (tokenizers 0.22.2) on this generator's
# output (seeds 1-8, 60k each): planning prose 4.78, answers / user turns 4.42, tool results 3.32, write_file
# arguments (JSON-escaped source) 3.33 .py / 3.27 .rs / 3.15 .ts, run arguments 3.18.
CPT_REASONING, CPT_CONTENT, CPT_TOOL, CPT_RUN = 4.78, 4.42, 3.32, 3.18
CPT_ARGS = {".py": 3.33, ".rs": 3.27, ".ts": 3.15}
CHARS_PER_TOKEN = 3.25  # file content, for sizing the last file before the size() correction
MESSAGE_OVERHEAD = 6  # role / tool-call markers per message (approximate)

# Earlier projects of the same family as app_build's tasks: (project dir, language, one-line request).
PROJECTS = [
    ("notes-app", "py", "a Markdown notes service with FastAPI: create, edit, full-text search and tags, SQLite storage"),
    ("kanban-board", "ts", "a Kanban board in Vite + TypeScript: columns, drag and drop cards, local storage persistence"),
    ("weather-cli", "rs", "a Rust CLI that fetches forecasts, caches them on disk and prints a coloured table"),
    ("inventory-api", "py", "an inventory REST API: products, stock movements, low-stock alerts and CSV export"),
    ("chat-widget", "ts", "an embeddable chat widget in TypeScript with a message list, typing indicator and themes"),
    ("log-parser", "rs", "a Rust log analyser: parse nginx access logs, aggregate per path and status, top-N report"),
    ("budget-dashboard", "ts", "a budget dashboard page: monthly totals, category chart and an editable expense table"),
    ("image-resizer", "py", "a Python batch image resizer with a worker pool, presets and a JSON manifest of outputs"),
]
VERBS = ["load", "parse", "build", "render", "update", "validate", "compute", "format", "merge", "filter", "sort",
         "apply", "resolve", "collect", "encode", "decode", "fetch", "store", "index", "split", "normalize", "group"]
NOUNS = ["entry", "record", "item", "card", "column", "token", "report", "summary", "config", "request", "response",
         "session", "cache", "row", "event", "batch", "query", "filter", "budget", "category", "manifest", "preset"]
ADJ = ["pending", "active", "visible", "sorted", "cached", "raw", "total", "current", "next", "previous", "default"]
PLAN = [
    "The {noun} model needs a stable identifier so the {other} layer can refer to it without copying data.",
    "I will keep {verb}_{noun} pure and move the side effects into the caller, which makes the tests trivial.",
    "Edge cases: an empty {noun} list, a duplicate {other}, and a {adj} value that arrives before its parent.",
    "The order of files matters: types first, then the {noun} module, then the {other} module that depends on it.",
    "For validation I reject a {noun} whose {other} is missing instead of guessing a default, and report the field.",
    "Performance is not a concern at this size; a linear scan over {noun} values is fine and keeps the code obvious.",
    "The test for {verb}_{noun} should cover the {adj} case and the boundary where the {other} count is exactly zero.",
    "Wait, the {other} also needs the {adj} flag, otherwise the UI cannot tell the two states apart. I will add it.",
    "Let me reconsider the {noun} storage: an append-only list with an index by id is simpler than a nested map.",
    "Errors should carry the {noun} id and the operation, so a failing {verb} call is easy to trace in the logs.",
    "The {adj} {noun} is derived, not stored, so it can never go out of sync with the {other} it comes from.",
    "So the plan: write the {noun} types, implement {verb}_{other}, wire it into the entry point, then run the tests.",
]
ASK = [
    "Next, add {verb} support for the {noun} and make sure the {other} view updates. Keep the tests passing.",
    "The {noun} handling is slow with many {other} items and crashes on an empty list. Fix it and add a test.",
    "Refactor the {noun} module so {verb}_{noun} is reusable, and add a {adj} filter to the {other} list.",
    "Please add input validation for the {noun} fields and a clear error message when the {other} is missing.",
]
DONE = [
    "Done: {verb}_{noun} is implemented with tests; the {other} module uses it. All tests pass.",
    "Updated the {noun} module and added the {adj} filter. Build and tests are green.",
    "Fixed the empty-list crash in {verb}_{noun} and added a regression test; everything passes.",
]
TESTS = {"py": ("python -m pytest -q", "============ {n} passed in 0.{ms} s ============"),
         "ts": ("npm run build && npx vitest run", "vite v6.0.7 building for production...\n✓ {m} modules transformed.\n"
                " Test Files  {f} passed ({f})\n      Tests  {n} passed ({n})"),
         "rs": ("cargo test", "running {n} tests\n" + "." * 8 + "\ntest result: ok. {n} passed; 0 failed; 0 ignored")}
EXT = {"py": ".py", "ts": ".ts", "rs": ".rs"}


def _words(r: random.Random) -> dict[str, str]:
    return dict(verb=r.choice(VERBS), noun=r.choice(NOUNS), other=r.choice(NOUNS), adj=r.choice(ADJ))


def _fn_py(r: random.Random) -> str:
    w = _words(r)
    name, arg = f"{w['verb']}_{w['noun']}", w["other"]
    lines = [f"def {name}({arg}s: list[dict], {w['adj']}: bool = False) -> list[dict]:",
             f'    """{w["verb"].capitalize()} each {w["noun"]} from the {arg} list ({w["adj"]} ones first)."""',
             "    out = []"]
    for _ in range(r.randint(3, 7)):
        v = _words(r)
        lines.append(r.choice([
            f"    for {v['noun']} in {arg}s:\n        if {v['noun']}.get(\"{v['other']}\") is None:\n"
            f"            raise ValueError(f\"{v['noun']} {{{v['noun']}.get('id')}}: missing {v['other']}\")",
            f"    {v['adj']}_{v['noun']} = [x for x in {arg}s if x.get(\"{v['adj']}\") == {w['adj']}]",
            f"    out.extend(sorted({arg}s, key=lambda x: (x.get(\"{v['other']}\") or 0, x.get(\"id\"))))",
            f"    total = sum(int(x.get(\"{v['noun']}\", 0)) for x in {arg}s)\n    if total < 0:\n"
            f"        raise ValueError(\"negative {v['noun']} total\")",
        ]))
    lines.append("    return out")
    return "\n".join(lines)


def _fn_ts(r: random.Random) -> str:
    w = _words(r)
    name = w["verb"] + w["noun"].capitalize()
    typ = w["other"].capitalize()
    lines = [f"export function {name}(items: {typ}[], {w['adj']} = false): {typ}[] {{",
             f"  // {w['verb']} every {w['noun']}; {w['adj']} items keep their position",
             f"  const out: {typ}[] = [];"]
    for _ in range(r.randint(3, 7)):
        v = _words(r)
        lines.append(r.choice([
            f"  for (const {v['noun']} of items) {{\n    if ({v['noun']}.{v['other']} === undefined) {{\n"
            f"      throw new Error(`{v['noun']} ${{{v['noun']}.id}}: missing {v['other']}`);\n    }}\n  }}",
            f"  const {v['adj']}{v['noun'].capitalize()} = items.filter((x) => x.{v['adj']} === {w['adj']});",
            f"  out.push(...[...items].sort((a, b) => (a.{v['other']} ?? 0) - (b.{v['other']} ?? 0)));",
            f"  const total = items.reduce((s, x) => s + (x.{v['noun']} ?? 0), 0);\n"
            f"  if (total < 0) throw new Error(\"negative {v['noun']} total\");",
        ]))
    lines.append("  return out;\n}")
    return "\n".join(lines)


def _fn_rs(r: random.Random) -> str:
    w = _words(r)
    typ = w["other"].capitalize()
    lines = [f"pub fn {w['verb']}_{w['noun']}(items: &[{typ}], {w['adj']}: bool) -> Result<Vec<{typ}>, Error> {{",
             f"    // {w['verb']} every {w['noun']}; {w['adj']} items first",
             "    let mut out = Vec::with_capacity(items.len());"]
    for _ in range(r.randint(3, 7)):
        v = _words(r)
        lines.append(r.choice([
            f"    for {v['noun']} in items {{\n        if {v['noun']}.{v['other']}.is_none() {{\n"
            f"            return Err(Error::Missing {{ id: {v['noun']}.id, field: \"{v['other']}\" }});\n        }}\n    }}",
            f"    let {v['adj']}_{v['noun']}: Vec<_> = items.iter().filter(|x| x.{v['adj']} == {w['adj']}).collect();",
            f"    out.extend(items.iter().cloned());\n    out.sort_by_key(|x| (x.{v['other']}.unwrap_or(0), x.id));",
            f"    let total: i64 = items.iter().map(|x| x.{v['noun']}).sum();\n"
            f"    if total < 0 {{\n        return Err(Error::Negative(\"{v['noun']}\"));\n    }}",
        ]))
    lines.append("    Ok(out)\n}")
    return "\n".join(lines)


FN = {"py": _fn_py, "ts": _fn_ts, "rs": _fn_rs}
HEADER = {"py": "from __future__ import annotations\n\nimport json\nfrom pathlib import Path\n",
          "ts": "import type { Config } from \"./types\";\n",
          "rs": "use crate::error::Error;\nuse serde::{Deserialize, Serialize};\n"}


def _file(r: random.Random, lang: str, chars: int) -> str:
    """A source file of about `chars` characters (whole functions; the last one may be cut at a line boundary)."""
    parts, size = [HEADER[lang]], len(HEADER[lang])
    while size < chars:
        f = FN[lang](r)
        parts.append(f)
        size += len(f) + 2
    text = "\n\n".join(parts) + "\n"
    if len(text) > chars:
        cut = text.rfind("\n", 0, max(chars, len(HEADER[lang])))
        text = text[:cut + 1] if cut > 0 else text[:chars]
    return text


def _prose(r: random.Random, sentences: int) -> str:
    out = []
    for i in range(sentences):
        out.append(r.choice(PLAN).format(**_words(r)))
        if i % 4 == 3:
            out.append("\n\n")
        else:
            out.append(" ")
    return "".join(out).strip()


def size(messages: list[dict[str, Any]]) -> float:
    """Proxy token count of messages: characters / the kind's CPT_* ratio, plus MESSAGE_OVERHEAD per message."""
    total = 0.0
    for m in messages:
        total += MESSAGE_OVERHEAD + len(m.get("reasoning_content") or "") / CPT_REASONING
        total += len(m.get("content") or "") / (CPT_TOOL if m["role"] == "tool" else CPT_CONTENT)
        for c in m.get("tool_calls") or []:
            fn = c["function"]
            ratio = CPT_RUN if fn["name"] == "run" else CPT_ARGS.get(_ext(fn["arguments"]), CHARS_PER_TOKEN)
            total += (len(fn["name"]) + len(fn["arguments"])) / ratio
    return total


def _ext(arguments: str) -> str:
    try:
        return os.path.splitext(json.loads(arguments).get("path") or "")[1]
    except (ValueError, AttributeError):
        return ""


def message_text(m: dict[str, Any]) -> str:
    """The text of one message that the template renders (reasoning, content, tool-call names and arguments)."""
    parts = [m.get("reasoning_content") or "", m.get("content") or ""]
    for c in m.get("tool_calls") or []:
        parts += [c["function"]["name"], c["function"]["arguments"]]
    return "".join(parts)


def _round(r: random.Random, ids: list[int], project: str, lang: str, files: int, file_chars: int,
           user: str | None, prose: tuple[int, int] | None = None) -> list[dict[str, Any]]:
    """One request/response round: [user], assistant (planning + write_file calls + run), tool results, answer."""
    msgs: list[dict[str, Any]] = []
    if user is not None:
        msgs.append({"role": "user", "content": user})
    calls, results = [], []
    for i in range(files):
        path = f"src/{r.choice(VERBS)}_{r.choice(NOUNS)}{EXT[lang]}"
        content = _file(r, lang, file_chars)
        cid = f"call_hist_{ids[0]}"
        ids[0] += 1
        calls.append({"id": cid, "type": "function", "function": {
            "name": "write_file", "arguments": json.dumps({"path": path, "content": content}, ensure_ascii=False)}})
        results.append({"role": "tool", "tool_call_id": cid,
                        "content": f"ok: wrote {len(content)} bytes to {path}"})
    cmd, out = TESTS[lang]
    cid = f"call_hist_{ids[0]}"
    ids[0] += 1
    calls.append({"id": cid, "type": "function", "function": {
        "name": "run", "arguments": json.dumps({"command": cmd})}})
    n = r.randint(6, 40)
    results.append({"role": "tool", "tool_call_id": cid, "content": out.format(
        n=n, ms=r.randint(10, 99), m=r.randint(12, 60), f=r.randint(2, 6))})
    msgs.append({"role": "assistant", "content": f"Writing {files} file(s) for {project}, then running the tests.",
                 "reasoning_content": _prose(r, prose[0] if prose else r.randint(6, 18)), "tool_calls": calls})
    msgs += results
    msgs.append({"role": "assistant", "content": r.choice(DONE).format(**_words(r)),
                 "reasoning_content": _prose(r, prose[1] if prose else r.randint(1, 3))})
    return msgs


def _fill(seed: int, ids: list[int], project: str, lang: str, gap: float,
          user: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The last round: one file sized so the round fills `gap` proxy tokens (nothing when the gap is too small)."""
    def build(chars: int) -> list[dict[str, Any]]:
        return _round(random.Random(f"app-history/{VERSION}/{seed}/fill/{ids[0]}"), [ids[0]], project, lang, 1, chars,
                      user["content"] if user else None, prose=(2, 1))
    empty = size(build(0))
    if gap < empty + 50:
        return []
    chars = len(HEADER[lang]) + int((gap - empty) * CHARS_PER_TOKEN)
    first = size(build(chars)) - empty  # JSON escaping makes the arguments longer than the file: one correction
    return build(int(chars * (gap - empty) / first)) if first > 0 else build(chars)


def generate(tokens: int, seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """~`tokens` tokens of frozen agent history (OpenAI chat messages, no system message), deterministic in
    (tokens, seed). Starts with a user message, ends with an assistant text message; [] for tokens <= 0."""
    if tokens <= 0:
        return []
    r = random.Random(f"app-history/{VERSION}/{seed}")
    ids = [0]
    rounds: list[list[dict[str, Any]]] = []
    total = 0.0
    order = list(PROJECTS)
    r.shuffle(order)
    p = 0
    while True:
        project, lang, ask = order[p % len(order)]
        p += 1
        user: str | None = f"New project in /work/projects/{project}: build {ask}. Plan it first, then write the files."
        for turn in range(r.randint(2, 4)):
            if turn:
                user = r.choice(ASK).format(**_words(r))
            for _ in range(r.randint(1, 2)):
                rnd = _round(r, ids, project, lang, r.randint(1, 3), r.randint(1200, 4200), user)
                user = None
                s = size(rnd)
                if total + s <= tokens:
                    rounds.append(rnd)
                    total += s
                    continue
                # the last round: one file sized to the remaining budget; when the gap is too small for a round,
                # the previous round is replaced by a larger fill (keeping its user message)
                head = rnd[0] if rnd[0]["role"] == "user" else None
                fill = _fill(seed, ids, project, lang, tokens - total, head)
                if not fill and rounds:
                    prev = rounds.pop()
                    total -= size(prev)
                    fill = _fill(seed, ids, project, lang, tokens - total, prev[0] if prev[0]["role"] == "user" else None)
                    if not fill:
                        fill = prev
                return [m for x in rounds + [fill] for m in x]


def digest(messages: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def count_tokens(messages: list[dict[str, Any]], encode) -> int:
    """Real count with a tokenizer `encode(text) -> int`: message text plus MESSAGE_OVERHEAD per message."""
    return sum(encode(message_text(m)) + MESSAGE_OVERHEAD for m in messages)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--count", action="store_true", help="print sizes (needs `tokenizers` for the real count)")
    ap.add_argument("--tokenizer", default=None, help="checkpoint tokenizer.json (default: ww_env model dir)")
    args = ap.parse_args(argv)
    msgs = generate(args.tokens, args.seed)
    if not args.count:
        json.dump(msgs, sys.stdout, ensure_ascii=False)
        return 0
    out: dict[str, Any] = dict(target=args.tokens, seed=args.seed, messages=len(msgs), proxy=round(size(msgs)),
                               bytes=len(json.dumps(msgs, ensure_ascii=False).encode()), sha256=digest(msgs))
    try:
        import ww_env
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
        tok = Tokenizer.from_file(args.tokenizer or ww_env.model_file("tokenizer.json"))
        out["tokens"] = count_tokens(msgs, lambda t: len(tok.encode(t, add_special_tokens=False).ids) if t else 0)
        out["error_pct"] = round(100 * (out["tokens"] - args.tokens) / args.tokens, 2)
    except Exception as e:  # noqa: BLE001  (no tokenizers module / no checkpoint: proxy only)
        out["tokens"] = None
        out["why"] = f"{type(e).__name__}: {e}"
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
