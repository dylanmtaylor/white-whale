import re, subprocess, sys
obj = sys.argv[1]
text = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", obj], capture_output=True, text=True).stdout
name, counts = None, {}
for line in text.splitlines():
    m = re.match(r"^\s*Function : (\S+)\s*$", line)
    if m:
        name = m.group(1); counts[name] = {"n": 0, "ldg": 0, "stg": 0, "membar": 0}
        continue
    if name and re.search(r"/\*[0-9a-f]{4}\*/", line):
        ins = line.split("*/", 1)[1].strip()
        counts[name]["n"] += 1
        if "LDG" in ins: counts[name]["ldg"] += 1
        if "STG" in ins or "ST.E" in ins: counts[name]["stg"] += 1
        if "MEMBAR" in ins: counts[name]["membar"] += 1
for k, v in counts.items():
    if "build_decode_descriptors" in k or "gather_peer" in k:
        d = subprocess.run(["/usr/local/cuda/bin/cu++filt", k], capture_output=True, text=True).stdout.strip()
        print(d.split("(")[0], v)
