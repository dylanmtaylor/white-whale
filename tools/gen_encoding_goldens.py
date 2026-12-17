#!/usr/bin/env python3
"""Write the 1214 prompt-encoding goldens (tests/fixtures/encoding/pack-1214-grounding.json) from the pack's own
reference encoder.

usage: gen_encoding_goldens.py [--pack DIR] [--out FILE]

The DeepSeek V4.1 Flash 1214 reference encoder (`<pack>/encoding/encoding.py`) returns the prompt text together with
its control-token spans: template markers, plus the eight grounding markers (`<｜ref｜>`, `<｜/ref｜>`, `<｜box｜>`,
`<｜/box｜>`, `<｜point｜>`, `<｜/point｜>`, `<｜polygon｜>`, `<｜/polygon｜>`) inside assistant content, reasoning and
tool-call argument names and values. The same spellings in user text and tool results stay ordinary text.
Further cases cover parallel tool calls: one assistant turn with three calls, their results re-sent in another order
(the encoder sorts them into call order). The `forced_*` cases are a forced `tool_choice` (API.md "Forced tool
choice"): the engine seeds the assistant turn with the start of a calls block, so their golden is the reference
rendering of an assistant turn (no end token) with an empty reasoning and one call, cut right after the calls opener
(`required` / `any`) or after the named invoke's opener.

For every case below the fixture records:

- `request`: the engine request (`src/chat.rs` `render`) that renders the same conversation;
- `segments`: the reference prompt as `[text, control]` pairs (what `chat::Prompt` holds);
- `ids`: the reference token ids (`encoding.tokenize_prompt` with the pack's `tokenizer.json`).

CPU only. Needs the `tokenizers` Python package (`uv venv` + `uv pip install tokenizers`); run with `python -I` so
nothing is imported from the current directory. The pack's encoder is loaded from its file path, never from sys.path.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

DEFAULT_PACK = "/mnt/models/dsv41-flash-1214-exl3"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "encoding" / "pack-1214-grounding.json"

GROUND = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜"
ALL8 = "<｜ref｜>a<｜/ref｜><｜box｜>(1,2),(3,4)<｜/box｜><｜point｜>[5,6]<｜/point｜><｜polygon｜>[[0,0],[1,1]]<｜/polygon｜>"

LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up a value",
        "parameters": {"type": "object", "properties": {"target": {"type": "string"}, "limit": {"type": "integer"}}},
    },
}
LOCATE = {
    "type": "function",
    "function": {
        "name": "locate",
        "description": "Locate objects in an image",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "boxes": {"type": "array"}, "meta": {"type": "object"}},
        },
    },
}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


CASES = [
    # DeepSeek's own 1214 case (encoding/test_encoding.py, test_grounding_tokens_are_preserved_only_in_assistant_content).
    {
        "name": "reference_grounding_case",
        "thinking_mode": "chat",
        "messages": [
            {"role": "user", "content": GROUND},
            {"role": "assistant", "content": "<｜box｜>1,2<｜/box｜>", "tool_calls": [call("call_1", "lookup", {"target": GROUND})]},
            {"role": "tool", "tool_call_id": "call_1", "content": GROUND},
        ],
    },
    {
        "name": "thinking_tools_all_markers",
        "thinking_mode": "thinking",
        "tools": [LOOKUP, LOCATE],
        "messages": [
            {"role": "system", "content": "You ground answers. <｜ref｜>system<｜/ref｜> stays text."},
            {"role": "user", "content": "Find the cat. " + ALL8},
            {
                "role": "assistant",
                "reasoning_content": "The <｜ref｜>cat<｜/ref｜> is at <｜box｜>(10,20),(30,40)<｜/box｜>.",
                "content": "Looking: <｜point｜>[1,2]<｜/point｜>",
                "tool_calls": [
                    call("call_a", "locate", {"query": ALL8, "boxes": ["<｜box｜>(1,1),(2,2)<｜/box｜>", 3],
                                             "meta": {"<｜ref｜>k<｜/ref｜>": "<｜polygon｜>[[1,2]]<｜/polygon｜>"}}),
                    call("call_b", "lookup", {"target": "<｜ref｜>dog<｜/ref｜>", "limit": 2}),
                ],
            },
            {"role": "tool", "tool_call_id": "call_b", "content": "dog: <｜box｜>(5,5),(6,6)<｜/box｜>"},
            {"role": "tool", "tool_call_id": "call_a", "content": ALL8},
            {"role": "assistant", "reasoning_content": "Done <｜/ref｜>", "content": "The cat <｜ref｜>cat<｜/ref｜>."},
            {"role": "user", "content": "And now <｜point｜>?"},
        ],
    },
    {
        "name": "grounding_marker_as_argument_name",
        "thinking_mode": "chat",
        "tools": [LOOKUP],
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                call("c1", "lookup", {"<｜box｜>": "<｜/box｜>", "target": "x<｜ref｜>"})]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "user", "content": "next"},
        ],
    },
    {
        "name": "other_specials_in_arguments_stay_text",
        "thinking_mode": "chat",
        "tools": [LOOKUP],
        "messages": [
            {"role": "system", "content": "Tools follow."},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "<think>not a marker</think> <｜User｜>",
             "tool_calls": [call("c1", "lookup", {"target": "<｜Assistant｜><think>｜DSML｜<｜end▁of▁sentence｜><｜ref"})]},
            {"role": "tool", "tool_call_id": "c1", "content": "<｜ref｜>"},
        ],
    },
    {
        "name": "plain_conversation_without_markers",
        "thinking_mode": "thinking",
        "tools": [LOOKUP],
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "reasoning_content": "Simple.", "content": "",
             "tool_calls": [call("c1", "lookup", {"target": "2+2", "limit": 1})]},
            {"role": "tool", "tool_call_id": "c1", "content": "4"},
        ],
    },
    # Parallel tool calls (API.md "Tools"): one assistant turn with three calls, the three results
    # re-sent in another order (the encoder sorts them by call order), then the generation prompt.
    {
        "name": "three_parallel_calls_and_results",
        "thinking_mode": "thinking",
        "tools": [LOOKUP, LOCATE],
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Find a, b and the cat."},
            {
                "role": "assistant",
                "reasoning_content": "Three independent lookups.",
                "content": "Looking all three up.",
                "tool_calls": [
                    call("p1", "lookup", {"target": "a", "limit": 1}),
                    call("p2", "locate", {"query": "cat", "boxes": [1, 2], "meta": {"k": True}}),
                    call("p3", "lookup", {"target": "b"}),
                ],
            },
            {"role": "tool", "tool_call_id": "p3", "content": "b = 2"},
            {"role": "tool", "tool_call_id": "p1", "content": "a = 1"},
            {"role": "tool", "tool_call_id": "p2", "content": "cat at (3,4)"},
        ],
    },
    # The same turn in chat mode, followed by an answer and a new user message.
    {
        "name": "three_parallel_calls_then_user_chat",
        "thinking_mode": "chat",
        "tools": [LOOKUP],
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [call("p1", "lookup", {"target": "x"}), call("p2", "lookup", {"target": "y", "limit": 3}),
                               call("p3", "lookup", {"limit": 0})],
            },
            {"role": "tool", "tool_call_id": "p2", "content": "y"},
            {"role": "tool", "tool_call_id": "p3", "content": ""},
            {"role": "tool", "tool_call_id": "p1", "content": "x"},
            {"role": "assistant", "content": "x, y and nothing."},
            {"role": "user", "content": "thanks"},
        ],
    },
    # Forced tool choice: `seed` is the tool the seeded invoke names, or None for required / any.
    {
        "name": "forced_required_thinking",
        "thinking_mode": "thinking",
        "tools": [LOOKUP, LOCATE],
        "tool_choice": "required",
        "seed": None,
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Find a."},
        ],
    },
    {
        "name": "forced_named_thinking_after_a_tool_turn",
        "thinking_mode": "thinking",
        "tools": [LOOKUP, LOCATE],
        "tool_choice": {"type": "tool", "name": "locate"},
        "seed": "locate",
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "Find a, then the cat."},
            {"role": "assistant", "reasoning_content": "First a.", "content": "",
             "tool_calls": [call("c1", "lookup", {"target": "a"})]},
            {"role": "tool", "tool_call_id": "c1", "content": "a = 1"},
        ],
    },
    {
        "name": "forced_named_chat",
        "thinking_mode": "chat",
        "tools": [LOOKUP],
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
        "seed": "lookup",
        "messages": [
            {"role": "system", "content": "Answer with the lookup tool."},
            {"role": "user", "content": "What is x?"},
        ],
    },
    {
        "name": "forced_any_chat",
        "thinking_mode": "chat",
        "tools": [LOOKUP, LOCATE],
        "tool_choice": {"type": "any"},
        "seed": None,
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "q"},
        ],
    },
    {
        "name": "forced_named_responses_shape_thinking",
        "thinking_mode": "thinking",
        "tools": [LOOKUP],
        "tool_choice": {"type": "function", "name": "lookup"},
        "seed": "lookup",
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "q"},
        ],
    },
]


def load_encoder(pack):
    path = Path(pack) / "encoding" / "encoding.py"
    spec = importlib.util.spec_from_file_location("ww_pack_encoding", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def segments(prompt):
    out, cursor = [], 0
    for start, end in prompt.special_spans:
        if start > cursor:
            out.append([str(prompt[cursor:start]), False])
        out.append([str(prompt[start:end]), True])
        cursor = end
    if cursor < len(prompt):
        out.append([str(prompt[cursor:]), False])
    return out


def engine_request(case):
    req = {"messages": case["messages"]}
    if case.get("tools"):
        req["tools"] = case["tools"]
    if "tool_choice" in case:
        req["tool_choice"] = case["tool_choice"]
    if case["thinking_mode"] != "thinking":
        req["thinking"] = {"type": "disabled"}
    return req


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    from tokenizers import Tokenizer  # the pack's own tokenizer.json through the fast-tokenizer backend

    enc, enc_path = load_encoder(args.pack)
    tok_path = Path(args.pack) / "tokenizer.json"
    tokenizer = SimpleNamespace(backend_tokenizer=Tokenizer.from_file(str(tok_path)))
    cases = []
    for case in CASES:
        messages = json.loads(json.dumps(case["messages"]))
        if case.get("tools"):
            # The reference renders tools on a leading system message only; the engine adds an empty one.
            assert messages[0]["role"] == "system", case["name"]
            messages[0]["tools"] = case["tools"]
        if "seed" in case:
            # The assistant turn the engine seeds: empty reasoning, no content, one call, no end token.
            name = case["seed"] or case["tools"][0]["function"]["name"]
            messages.append({"role": "assistant", "reasoning_content": "", "content": "",
                             "tool_calls": [call("seed", name, {})], "wo_eos": True})
        prompt = enc.encode_messages(messages, thinking_mode=case["thinking_mode"])
        if "seed" in case:
            text = str(prompt)
            opener = f'<｜DSML｜ invoke name="{case["seed"]}">\n' if case["seed"] else "<｜DSML｜ calls>\n"
            cut = text.rindex(opener) + len(opener)
            assert all(end <= cut or start >= cut for start, end in prompt.special_spans), case["name"]
            prompt = enc._Prompt(text[:cut], tuple(sp for sp in prompt.special_spans if sp[1] <= cut))
        ids = enc.tokenize_prompt(prompt, tokenizer)
        segs = segments(prompt)
        assert "".join(s for s, _ in segs) == str(prompt)
        cases.append({"name": case["name"], "request": engine_request(case), "segments": segs, "ids": ids})
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    out = {
        "source": "python -I tools/gen_encoding_goldens.py --pack <1214 pack> (the pack's encoding/encoding.py "
                  "encode_messages + tokenize_prompt, tokenizers " + __import__("tokenizers").__version__ + ")",
        "encoding_sha256": sha(enc_path),
        "tokenizer_sha256": sha(tok_path),
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"{args.out}: {len(cases)} cases", file=sys.stderr)


if __name__ == "__main__":
    main()
