import re, sys, collections, subprocess
path, pattern = sys.argv[1], re.compile(sys.argv[2])
want = sys.argv[3].split(",") if len(sys.argv) > 3 else None
names, body, cur = {}, [], None
for line in open(path):
    m = re.match(r"\s*Function : (\S+)", line)
    if m:
        cur = m.group(1); names[cur] = []
        continue
    if cur and re.match(r"\s*/\*[0-9a-f]{4}\*/", line):
        s = re.sub(r"^\s*/\*[0-9a-f]{4,}\*/\s*", "", line)
        s = re.sub(r"\s*/\* 0x[0-9a-f]+ \*/\s*$", "", s).strip()
        s = re.sub(r"^@!?U?P\w+\s+", "", s)
        names[cur].append(s.split()[0].rstrip(";"))
dem = subprocess.run(["/usr/local/cuda/bin/cu++filt"], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
for (n, ops), d in zip(names.items(), dem):
    if pattern.search(d):
        c = collections.Counter(ops)
        sel = {k: v for k, v in sorted(c.items()) if (want is None or any(k.startswith(w) for w in want))}
        print(f"{d[:150]}\n   n={len(ops)} {sel}")
