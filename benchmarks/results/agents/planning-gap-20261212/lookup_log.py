import gzip, json, re, sys, datetime, os
# Per run (app_build jsonl time windows): learned and lookup rounds from the engine's speculative lines.
d = sys.argv[1]
runs = []
for f in sorted(os.listdir(d)):
    if f.endswith('.jsonl') and not f.startswith('poll'):
        t0 = 1e20; t1 = 0
        for line in open(os.path.join(d, f)):
            r = json.loads(line)
            if 't0' in r:
                t0 = min(t0, r['t0']); t1 = max(t1, r['t1'])
        if t1:
            runs.append((f, t0, t1))
pat = re.compile(r'^(\S+) speculative source=(\w+) rounds=(\d+) proposed=(\d+) accepted=(\d+)')
acc = {}
for line in gzip.open(os.path.join(d, 'server.log.gz'), 'rt', errors='replace'):
    m = pat.match(line)
    if not m:
        continue
    ts = datetime.datetime.fromisoformat(m.group(1)[:26].replace('Z', '')).replace(tzinfo=datetime.timezone.utc).timestamp()
    for f, t0, t1 in runs:
        if t0 - 1 <= ts <= t1 + 2:
            k = (f, m.group(2)); a = acc.setdefault(k, [0, 0, 0])
            a[0] += int(m.group(3)); a[1] += int(m.group(4)); a[2] += int(m.group(5))
for f, _, _ in runs:
    L = acc.get((f, 'learned'), [0, 0, 0]); K = acc.get((f, 'lookup'), [0, 0, 0])
    print(f"{f:22s} learned rounds={L[0]} prop={L[1]} acc={L[2]} acc/round={L[2]/max(1,L[0]):.3f} | lookup rounds={K[0]} prop={K[1]} acc={K[2]} acc/round={K[2]/max(1,K[0]):.3f} prop/round={K[1]/max(1,K[0]):.1f} share_of_rounds={K[0]/max(1,K[0]+L[0]):.3f}")
