"""Decode token ids with the pack's tokenizer.json (byte-level BPE), no dependencies.
Usage: decode.py '[1, 2, 3]' ...  or  decode.py --log ENGINE_LOG (expands every `own-output check` line)."""
import json, re, sys

tok = json.load(open("/mnt/models/dsv41-flash-exl3/tokenizer.json"))
inv = {v: k for k, v in tok["model"]["vocab"].items()}
for a in tok.get("added_tokens", []):
    inv[a["id"]] = a["content"]
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
u2b = {chr(c): b for b, c in zip(bs, cs)}


def piece(i):
    t = inv.get(i, f"<{i}?>")
    try:
        return bytes(u2b[ch] for ch in t).decode("utf-8", "replace")
    except KeyError:
        return t


def show(ids):
    return " | ".join(f"{i}:{piece(i)!r}" for i in ids)


if __name__ != "__main__":
    pass
elif sys.argv[1] == "--log":
    for line in open(sys.argv[2], errors="replace"):
        if "own-output check" in line:
            m = re.search(r"own-output check (.*?) want=(\[.*?\]) got=(\[.*?\])", line)
            print(m.group(1)); print("  want:", show(json.loads(m.group(2)))); print("  got: ", show(json.loads(m.group(3))))
else:
    for a in sys.argv[1:]:
        print(show(json.loads(a)))
