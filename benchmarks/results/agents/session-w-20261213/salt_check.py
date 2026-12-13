"""Pick fresh preambles for the six-edit fixture that keep its token geometry (session W, B1).

Each candidate replaces the fixture's first line "Here is a Python module:" so the prompt is new to the prefix tier
(a cold fan-out on a held engine) while every token after the preamble is unchanged: same length (25,625 with the
chat template) and the same first differing token between the six prompts (25,603)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../tools"))
import edit_scaling, ww_env
from tokenizers import Tokenizer
tok = Tokenizer.from_file(ww_env.model_file("tokenizer.json"))
HEAD = "Here is a Python module:"
CANDS = ["Here is a Python file:", "Below is a Python module:", "This is a Python module:", "Here is the Python module:",
         "Here is one Python module:", "Here is a Python script:", "Consider this Python module:", "Here is my Python module:",
         "Here is our Python module:", "Read this Python module:", "Here is some Python code:", "See this Python module:"]
starts = [50 + 60 * i for i in range(6)]
def ids(text): return tok.encode(text, add_special_tokens=False).ids
base = [ids(edit_scaling.prompt(s)) for s in starts]
L = len(base[0]); hl = len(ids(HEAD))
diff = next(j for j in range(L) if base[0][j] != base[1][j])
print("base len", L, "head tokens", hl, "first diff (content)", diff)
ok = []
for c in CANDS:
    p = [ids(edit_scaling.prompt(s).replace(HEAD, c, 1)) for s in starts]
    good = all(len(x) == L and x[hl + 1:] == b[hl + 1:] for x, b in zip(p, base))
    print(f"{good!s:5} {c!r} lens={sorted(set(len(x) for x in p))}")
    if good: ok.append(c)
print("OK:", ok)
