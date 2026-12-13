#!/usr/bin/env python3
"""Entry-level replay of the RAM prefix tier through a session W burst boot (prime + C6 wave 0 + wave 1).

Reads one arm's raw data (docs/notes/burst-ttft-and-share-extents-2026-12-13.md section 9):

- `runs/flags-boot.json`: `WW_PROMPT_ORDER` (rr or arrival) and `WW_PREFIX_EVICT` (oldest or burst);
- `runs/server.log.gz`: the prime's and C6 wave 0's prefill completion order and seconds, and the wave-1
  restores (`prefix tier=` + `prefix grid restore=` lines);
- `runs/metrics-{prime,c6}-after.json`: the measured RAM bytes and `prefix_evict.bursts[]` to compare with;
- `prefix.ls`: the snapshot sizes (every size below must occur in it).

Store schedule (`checkpoints()` in src/model.rs, chunk 12,288): 12,288 / 24,576 / 49,152 / 98,304 / 196,608 /
393,216 (`last_compute`) / `last_prefix`, each a target plus a DSpark sidecar. Arrival order stores prompt by
prompt in completion order; round robin stores by chunk step, a prompt that finished its prefill more than 1.5 s
before the wave's median one step early. The last checkpoints of a wave land after the wave's burst closed, as
the asynchronous images did: `/metrics` counts 84 stores per wave (6 prompts x 7 checkpoints x target and
sidecar), and `(84 - the burst's stores) / 2` checkpoints (2 = the last prompt's `last_compute` and
`last_prefix`, 1 in X1's C6 wave) are landed after it; `--late N` fixes the count instead. The rules mirror `PrefixCache::remember` (src/prefix.rs): `oldest`,
`burst` (session W) and `chain` (+ `--protect`).

Supersession covers every 64-token key block of a chain (`last_prefix`, clips, images), as the engine keys them.
`--fixed` models branch fix/chain-store-supersede: a restore keeps its key's protection (`PrefixCache::read_chain`);
without it a restore releases the protection, as the engine session X measured did.

`--essays` (session X, report section 4): the C6 phase above, the probes' cold ~401k prompts, then the 400k essays
(two passes of a cold six-context prime and two warm waves) from the log; it prints, per arm and phase, the
replayed and measured RAM restores and how many restore tiers match. `--chunk-only` replays session X's §3
hypothesis (only chunk-multiple entries superseded) for comparison.

Usage: prefix_tier_replay.py RESULTS_DIR [ARM ...] [--rule measured|chain] [--protect] [--fixed] [--late N] [--json]
       [--no-size-check]
       prefix_tier_replay.py --essays RESULTS_DIR [ARM ...] [--fixed] [--chunk-only]
       prefix_tier_replay.py --scenarios [--fixed]
"""
import argparse
import gzip
import json
import os
import re
import statistics
import sys

HEADER = 72  # MAGIC + key + sha256 (src/prefix.rs)
RAM_LIMIT = 6144 << 20
CHUNK = 12_288
# File sizes in the disk tier (`prefix.ls`) by snapshot position; sidecars are 393,304 bytes.
FILE_SIZE = {12_288: 27_197_528, 24_576: 49_193_048, 49_152: 93_184_088, 98_304: 181_166_168,
             196_608: 357_130_328, 393_216: 709_058_648, 403_968: 728_304_728, 404_096: 728_533_848,
             404_160: 728_648_408}
SIDECAR = 393_304
ARMS = ['C1', 'C2', 'X1a', 'X1b', 'X2a', 'X2b']
ESSAY_ARMS = ['C1', 'C2', 'R1', 'R2', 'R3', 'Y1', 'Y2', 'P1', 'P2']  # session X


def file_size(pos):
    """Measured sizes; other positions (the synthetic scenarios) at the 393,216 file's 1,803.2 bytes per token."""
    return FILE_SIZE.get(pos) or round(pos * FILE_SIZE[393_216] / 393_216) + HEADER


def checkpoints(prompt):
    last_compute = (prompt - 1) // CHUNK * CHUNK
    last_prefix = (prompt - 1) // 64 * 64
    points, b = [], CHUNK
    while b < min(last_compute, last_prefix):
        points.append(b)
        b *= 2
    return sorted(set(points + [last_compute, last_prefix]))


def owner(prompt, pos):
    """The chain a prompt's key at `pos` belongs to: the prompt itself, or (`EssayRequest`) a prefix it shares."""
    return prompt.owner(pos) if hasattr(prompt, 'owner') else prompt


def on_path(prompt, key_owner, pos):
    """The key (`key_owner`, `pos`) is `prompt`'s own key at `pos` (a store deeper than `pos` supersedes it)."""
    return prompt.on_path(key_owner, pos) if hasattr(prompt, 'on_path') else key_owner == prompt


class Tier:
    """The RAM tier: entries oldest first, tags (burst, pos), chain marks.

    `keep_on_read`: a restore keeps a key's protection (the fix of branch fix/chain-store-supersede,
    `PrefixCache::read_chain`); False is the engine session X measured (`forget_chain` on every restore)."""

    def __init__(self, rule, protect=False, limit=RAM_LIMIT, keep_on_read=False):
        self.rule, self.protect, self.limit, self.keep_on_read = rule, protect, limit, keep_on_read
        # Session X report §3 hypothesis (refuted by `--essays`): only chunk-multiple entries are superseded.
        self.chunk_only = False
        self.ram, self.bytes, self.tags = [], 0, {}
        self.burst, self.bursts = None, 0
        self.superseded, self.protected, self.known = set(), [], set()
        self.counts = {}

    def bump(self, what, n=1):
        key = (self.burst, what)
        self.counts[key] = self.counts.get(key, 0) + n

    def open(self):
        if self.burst is None:
            self.bursts += 1
            self.burst = self.bursts

    def close(self):
        self.burst = None

    def forget(self, key):
        self.superseded.discard(key)
        if key in self.protected:
            self.protected.remove(key)

    def victim(self):
        if self.rule == 'oldest':
            return (0, 'oldest') if self.ram else None
        if self.rule == 'burst':
            best = None
            for i, (k, _) in enumerate(self.ram):
                b, pos = self.tags.get(k, (None, 0))
                if self.burst is not None and b == self.burst:
                    if best is None or pos < best[0]:
                        best = (pos, i)
                else:
                    return i, 'earlier'
            return (best[1], 'current') if best else None
        if self.rule == 'depth':
            # Ledger candidate (not built): `burst` with earlier-burst entries by depth too.
            earlier, current = None, None
            for i, (k, _) in enumerate(self.ram):
                b, pos = self.tags.get(k, (None, 0))
                if self.burst is not None and b == self.burst:
                    current = current if current is not None and current[0] <= pos else (pos, i)
                else:
                    earlier = earlier if earlier is not None and earlier[0] <= pos else (pos, i)
            if earlier:
                return earlier[1], 'earlier'
            return (current[1], 'current') if current else None
        sup =[(self.tags[k][1], i) for i, (k, _) in enumerate(self.ram) if k in self.superseded]
        if sup:
            return min(sup)[1], 'superseded'
        for i, (k, _) in enumerate(self.ram):
            if not (self.protect and k in self.protected):
                return i, 'final'
        return (0, 'protected') if self.ram else None

    def remember(self, key, size, durable=True):
        while self.bytes + size > self.limit:
            v = self.victim()
            if v is None:
                return
            i, cls = v
            new_tag, old_tag = self.tags.get(key), self.tags.get(self.ram[i][0])
            keep_out = durable and (
                (cls == 'current' and new_tag and old_tag and new_tag[0] == self.burst and new_tag[1] < old_tag[1])
                or (cls == 'final' and key in self.superseded)
                or (cls == 'protected' and (key in self.superseded or not (self.protect and key in self.protected))))
            if keep_out:
                self.bump('kept_out')
                return
            old, n = self.ram.pop(i)
            self.bytes -= n
            self.bump('victims_' + cls)
            self.forget(old)
        self.ram.append((key, size))
        self.bytes += size

    def issue(self, prompt, pos):
        """A store point: tag both keys; under chain mark the prompt's shallower keys superseded."""
        o = owner(prompt, pos)
        keys = [(o, pos, 't'), (o, pos, 'd')]
        for k in keys:
            self.tags[k] = (self.burst, pos)
        if self.rule == 'chain':
            for k in list(self.known):
                if k[1] < pos and on_path(prompt, k[0], k[1]) and not (self.chunk_only and k[1] % CHUNK):
                    self.superseded.add(k)
                    if k in self.protected:
                        self.protected.remove(k)
            if self.protect:
                self.protected += [k for k in keys if k not in self.protected]
                del self.protected[:-64]
        self.known.update(keys)
        return keys

    def land(self, keys):
        for k in keys:
            if any(e == k for e, _ in self.ram):
                continue
            self.bump('stores')
            self.remember(k, SIDECAR - HEADER if k[2] == "d" else file_size(k[1]) - HEADER)

    def restore(self, prompt, pos):
        hit = None
        for kind in 'td':
            k = (owner(prompt, pos), pos, kind)
            self.tags[k] = (self.burst, pos)
            if self.keep_on_read:
                self.superseded.discard(k)
            else:
                self.forget(k)
            i = next((i for i, (e, _) in enumerate(self.ram) if e == k), None)
            if i is not None:
                self.ram.append(self.ram.pop(i))
            else:
                self.remember(k, SIDECAR - HEADER if kind == "d" else file_size(pos) - HEADER)
            if kind == 't':
                hit = i is not None
                self.bump('restores_ram' if hit else 'restores_disk')
        return hit


def wave(tier, prompts, ahead, round_robin, late):
    """One cold wave; `prompts` in completion order (arrival) or any order (rr, by step)."""
    events = []
    for j, p in enumerate(prompts):
        for n, pos in enumerate(checkpoints(p.n if hasattr(p, 'n') else p[0])):
            step = (-(-pos // CHUNK) - (1 if p in ahead else 0)) if round_robin else j * 100 + n
            events.append((step, j, pos, p))
    events.sort()
    tier.open()
    pending = []
    for i, (_, _, pos, p) in enumerate(events):
        keys = tier.issue(p, pos)
        if i >= len(events) - late:
            pending.append(keys)
        else:
            tier.land(keys)
    tier.close()
    for keys in pending:
        tier.land(keys)


def read_arm(path):
    flags = json.load(open(os.path.join(path, 'runs', 'flags-boot.json')))['flags']
    order = flags.get('WW_PROMPT_ORDER') or 'rr'
    evict = flags.get('WW_PREFIX_EVICT') or 'oldest'
    protect = flags.get('WW_PREFIX_PROTECT_LAST') == '1'
    log = gzip.open(os.path.join(path, 'runs', 'server.log.gz'), 'rt').read().splitlines()
    prime, c6, warm, tier = [], [], [], None
    for line in log:
        m = re.search(r'prefill tokens=(\d+) reused=(\d+) seconds=([\d.]+)', line)
        if m and m.group(2) == '0':
            tokens, secs = int(m.group(1)), float(m.group(3))
            if tokens == 404_000 and len(prime) < 6:
                prime.append((tokens, len(prime), secs))
            elif 404_100 < tokens < 404_200 and len(c6) < 6:
                c6.append((tokens, len(c6), secs))
        m = re.search(r'prefix tier=(\w+) tokens=(\d+)', line)
        if m:
            tier = m.group(1)
        m = re.search(r'restore=last_prefix tokens=(\d+) prompt=(\d+)', line)
        if m and len(c6) == 6 and len(warm) < 6 and int(m.group(2)) > 404_100:
            warm.append((int(m.group(2)), tier))
    metrics = {ph: json.load(open(os.path.join(path, 'runs', f'metrics-{ph}-after.json'))) for ph in ('prime', 'c6')}
    sizes = {int(f.split()[4]) for f in open(os.path.join(path, 'prefix.ls')) if f.rstrip().endswith('.kv')}
    missing = [s for s in list(FILE_SIZE.values()) + [SIDECAR] if s not in sizes]
    return dict(order=order, evict=evict, protect=protect, prime=prime, c6=c6, warm=warm, metrics=metrics,
                missing_sizes=missing)


def early(wave_rows):
    """Prompts that finished their prefill more than 1.5 s before the wave's median (round robin)."""
    med = statistics.median(s for _, _, s in wave_rows)
    return {(t, j) for t, j, s in wave_rows if s < med - 1.5}


def late_stores(arm):
    """Checkpoints per wave that landed after the wave's burst closed: (84 stores - the burst's) / 2."""
    bursts = {b['id']: b for b in (arm['metrics']['c6'].get('prefix_evict') or {}).get('bursts', [])}
    return [(84 - bursts[i]['stores']) // 2 if i in bursts else 2 for i in (2, 3)]


def replay(arm, rule='measured', protect=False, late=None, keep_on_read=False, chunk_only=False):
    """`late`: checkpoints per wave landing after the burst; None = from the measured burst records."""
    late_prime, late_c6 = late_stores(arm) if late is None else (late, late)
    rr = arm['order'] == 'rr'
    tier = Tier(arm['evict'] if rule == 'measured' else rule, protect, keep_on_read=keep_on_read)
    tier.chunk_only = chunk_only
    tier.open()
    tier.close()  # the warm-up request's burst
    prime = [(t, ('prime', j)) for t, j, _ in arm['prime']]
    prime_early = {(t, ('prime', j)) for t, j in early(arm['prime'])} if rr else set()
    wave(tier, prime, prime_early, rr, late_prime)
    prime_bytes = tier.bytes
    c6 = [(t, j) for t, j, _ in arm['c6']]
    wave(tier, c6, early(arm["c6"]) if rr else set(), rr, late_c6)
    resident = {k for k, _ in tier.ram}
    lp = {t: (t - 1) // 64 * 64 for t, _ in c6}
    lost = [t for t, j in c6 if ((t, j), lp[t], 't') not in resident]
    by_tokens = {t: (t, j) for t, j in c6}
    hits = []
    for n, (t, _) in enumerate(arm['warm']):
        if n < 2:
            tier.close()
            tier.open()
        hits.append((t, 'ram' if tier.restore(by_tokens[t], lp[t]) else 'disk'))
    tier.close()
    return dict(prime_bytes=prime_bytes, c6_bytes=tier.bytes, lost=lost, warm=hits, counts=tier.counts,
                resident=[(k[0][0], k[1]) for k, _ in tier.ram if k[2] == 't'], tier=tier, by_tokens=by_tokens,
                lp=lp)


# ---- Session X's 400k essays (`long_ctx.sh WORDS=127000 WAVES=2`, run twice; report section 4) ------------------
#
# Pass 1 primes six distinct ~401k contexts (`c + "Reply with OK."`, cold), then two waves re-send each context with
# an essay question (`c + "Ignore the codes. ... on <topic>."`, topics rotating by wave); pass 2 repeats pass 1
# verbatim, so its prime restores the pass-1 prime's `last_prefix` (the measured 1-6 of 6 from RAM).
#
# Key identity (the engine keys every 64-token block by its token prefix): a wave prompt shares its context's
# tokens up to the prime's `last_prefix` (every wave of every arm that restored there did), and the waves of one
# context share up to their topic word, about 7 tokens before the prompt's end (a wave-2 prompt restored a wave-1
# `last_prefix` at N - 7 and never one at N - 2 or N - 3). Deeper blocks are the wave's own.
ESSAY_TOPIC_TAIL = 7


class EssayRequest:
    """One essay request: its context (the prime's prompt length), the wave index (None: the prime) and length."""

    def __init__(self, ctx, plp, wave_index, tokens):
        self.ctx, self.plp, self.w, self.n = ctx, plp, wave_index, tokens

    def owner(self, pos):
        if pos <= self.plp or self.w is None:
            return ('essay', self.ctx)
        if pos <= self.n - ESSAY_TOPIC_TAIL:
            return ('essay-waves', self.ctx)
        return ('essay-wave', self.ctx, self.w)

    def on_path(self, key_owner, pos):
        return key_owner == self.owner(pos)


def read_essays(path):
    """Essay pass 1's prime (tokens, index, seconds), the probes' cold ~401k prompts before it, and every essay
    request after it in log order: ('restore', tokens, position, tier) and ('prefill', tokens, reused)."""
    log = gzip.open(os.path.join(path, 'runs', 'server.log.gz'), 'rt').read().splitlines()
    # The prime's prompts are the cold ~401k prompts pass 2 re-sends; the probes' are never re-sent.
    resent = {int(m.group(1)) for m in re.finditer(r'restore=\w+ tokens=\d+ prompt=(\d+)', '\n'.join(log))}
    prime, probes, events, tier, started = [], [], [], None, False
    for line in log:
        m = re.search(r'prefill tokens=(\d+) reused=(\d+) seconds=([\d.]+)', line)
        if m:
            n, reused, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
            if 400_000 < n < 402_000 and reused == 0:
                if n in resent and len(prime) < 6:
                    prime.append((n, len(prime), secs))
                    started = len(prime) == 6
                elif not prime:
                    probes.append(n)
            elif started and 400_000 < n < 402_000:
                events.append(('prefill', n, reused))
        m = re.search(r'prefix tier=(\w+) tokens=(\d+)', line)
        if m:
            tier = m.group(1)
        m = re.search(r'prefix grid restore=\w+ tokens=(\d+) prompt=(\d+)', line)
        if m and started and 400_000 < int(m.group(2)) < 402_000:
            events.append(('restore', int(m.group(2)), int(m.group(1)), tier))
    return dict(prime=prime, probes=probes, events=events)


def essay_requests(essays):
    """Name every essay event's request: (pass, role, EssayRequest); role 'prime' or 'wave'."""
    plp = {n: (n - 1) // 64 * 64 for n, _, _ in essays['prime']}
    seen, out, npass = {}, [], 1
    for ev in essays['events']:
        n = ev[1]
        if n in plp:
            if ev[0] == 'restore' and npass == 1:
                npass, seen = 2, {}
            out.append((npass, 'prime', EssayRequest(n, plp[n], None, n)))
            continue
        ctx = min((c for c in plp if 0 < n - c < 25), key=lambda c: n - c)
        if ev[0] == 'restore':
            seen[ctx] = seen.get(ctx, -1) + 1
        out.append((npass, 'wave', EssayRequest(ctx, plp[ctx], seen[ctx], n)))
    return out


def replay_essays(path, rule='measured', protect=None, keep_on_read=False, chunk_only=False):
    """The C6 phase (`replay`), its waves 1-2, the probes' two cold ~401k prompts (their short agent turns are not
    modelled), then the essays from the log. Returns, per pass and role, the replayed and measured restore tiers."""
    arm = read_arm(path)
    protect = arm['protect'] if protect is None else protect
    base = replay(arm, rule, protect, keep_on_read=keep_on_read, chunk_only=chunk_only)
    tier = base['tier']
    for t, _ in arm['warm']:  # C6 wave 2: the same re-sends (RAM hits on every measured boot)
        tier.restore(base['by_tokens'][t], base['lp'][t])
    for i, n in enumerate(read_essays(path)['probes']):
        wave(tier, [(n, ('probe', i))], set(), False, 0)
    essays = read_essays(path)
    rr = arm['order'] == 'rr'
    prime = {n: EssayRequest(n, (n - 1) // 64 * 64, None, n) for n, _, _ in essays['prime']}
    ahead = {prime[t] for t, _ in early(essays['prime'])} if rr else set()
    wave(tier, [prime[n] for n, _, _ in essays['prime']], ahead, rr, 2)
    out = {}
    tier.open()
    for (npass, role, req), ev in zip(essay_requests(essays), essays['events']):
        if ev[0] == 'restore':
            hit = tier.restore(req, ev[2])
            out.setdefault((npass, role), []).append((ev[1], 'ram' if hit else 'disk', ev[3]))
        else:
            for pos in checkpoints(ev[1]):
                if pos > ev[2]:
                    tier.land(tier.issue(req, pos))
    tier.close()
    return out, tier


def measured_bursts(metrics):
    out = {}
    for b in (metrics.get('prefix_evict') or {}).get('bursts', []):
        for k in ('stores', 'victims_oldest', 'victims_earlier', 'victims_current', 'victims_superseded',
                  'victims_final', 'victims_protected', 'kept_out', 'restores_ram', 'restores_disk'):
            if b.get(k):
                out[(b['id'], k)] = b[k]
    return out


def replayed_bursts(counts):
    names = {'victims_earlier': 'victims_earlier', 'victims_current': 'victims_current',
             'victims_oldest': 'victims_oldest'}
    return {(b, names.get(k, k)): v for (b, k), v in counts.items() if b is not None}


def warm(tier, prompts):
    """Identical re-sends of `prompts` in order, the first alone; the number restored from disk."""
    disk = 0
    for n, p in enumerate(prompts):
        if n < 2:
            tier.close()
            tier.open()
        disk += not tier.restore(p, checkpoints(p[0])[-1])
    tier.close()
    return disk


def oversubscribed(rule, protect, n, order, keep_on_read=False):
    """`n` cold 404k prompts in arrival order (room for eight `last_prefix`), then the warm wave in `order`.
    Returns (lost at the end of the wave, wave-1 disk restores)."""
    tier = Tier(rule, protect, keep_on_read=keep_on_read)
    prompts = [(404_101 + (i % 2) * 64, i) for i in range(n)]
    wave(tier, prompts, set(), False, 2)
    resident = {k for k, _ in tier.ram}
    lost = sum((p, checkpoints(p[0])[-1], 't') not in resident for p in prompts)
    return lost, warm(tier, [prompts[i] for i in order])


def stale(rule, protect=False, keep_on_read=False):
    """Six 404k sessions + their warm wave; six 100k sessions (burst B) + theirs; two new 404k prompts (burst C);
    then B's next turns (re-sends). Returns B's disk restores and the idle 404k `last_prefix` still in RAM."""
    tier = Tier(rule, protect, keep_on_read=keep_on_read)
    old = [(404_156, i) for i in range(6)]
    b = [(100_101, 100 + i) for i in range(6)]
    for group in (old, b):
        wave(tier, group, set(), False, 2)
        warm(tier, group)
    wave(tier, [(404_156, 200), (404_156, 201)], set(), False, 2)
    disk = warm(tier, b)
    idle = sum(1 for k, _ in tier.ram if k[2] == 't' and k[0] in old and k[1] == checkpoints(k[0][0])[-1])
    return disk, idle


def scenarios(keep_on_read=False):
    import random
    rng = random.Random(1)
    rules = [('oldest', False), ('burst', False), ('depth', False), ('chain', False), ('chain', True)]
    print('over-subscribed (n prompts; lost at wave end / wave-1 disk mean / max over 22 orders):')
    for n in (6, 8, 9, 10):
        orders = [list(range(n)), list(reversed(range(n)))] + [rng.sample(range(n), n) for _ in range(20)]
        cells = []
        for rule, protect in rules:
            runs = [oversubscribed(rule, protect, n, o, keep_on_read) for o in orders]
            disks = [d for _, d in runs]
            cells.append(f"{rule}{'+protect' if protect else ''} {runs[0][0]} / {sum(disks) / len(disks):.2f} / "
                         f"{max(disks)}")
        print(f'  n={n}: ' + ' | '.join(cells))
    print('stale deep snapshots (B disk restores after burst C, idle 404k last_prefix left):')
    for rule, protect in rules:
        print(f"  {rule}{'+protect' if protect else ''}: {stale(rule, protect, keep_on_read)}")


def essays_table(results, arms, keep_on_read=False, chunk_only=False):
    """Per arm and phase: replayed RAM restores, measured RAM restores, restores whose tier matches."""
    rows = []
    for name in arms:
        out, _ = replay_essays(os.path.join(results, name), keep_on_read=keep_on_read, chunk_only=chunk_only)
        for (npass, role), got in sorted(out.items()):
            rows.append(dict(arm=name, phase=f'pass {npass} {role}', n=len(got),
                             ram=sum(r == 'ram' for _, r, _ in got), ram_measured=sum(m == 'ram' for _, _, m in got),
                             match=sum(r == m for _, r, m in got)))
    return rows


def main():
    if '--scenarios' in sys.argv:
        scenarios('--fixed' in sys.argv)
        return 0
    if '--essays' in sys.argv:
        argv = [a for a in sys.argv[1:] if not a.startswith('--')]
        arms = argv[1:] or ESSAY_ARMS
        rows = essays_table(argv[0], arms, '--fixed' in sys.argv, '--chunk-only' in sys.argv)
        for r in rows:
            print(f"{r['arm']:3} {r['phase']:13} RAM {r['ram']}/{r['n']} (measured {r['ram_measured']}) "
                  f"tier match {r['match']}/{r['n']}")
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results')
    ap.add_argument('arms', nargs='*', default=ARMS)
    ap.add_argument('--rule', default='measured', choices=['measured', 'oldest', 'burst', 'depth', 'chain'])
    ap.add_argument('--protect', action='store_true')
    ap.add_argument('--fixed', action='store_true', help='a restore keeps its protection (fix/chain-store-supersede)')
    ap.add_argument("--late", type=int, default=None)
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--no-size-check', action='store_true',
                    help='skip the prefix.ls size check (a listing taken after later runs pushed files out of the '
                         'disk tier, as in session X)')
    a = ap.parse_args()
    rows, ok = [], True
    for name in a.arms:
        arm = read_arm(os.path.join(a.results, name))
        r = replay(arm, a.rule, a.protect, a.late, keep_on_read=a.fixed)
        row = dict(arm=name, order=arm['order'], evict=arm['evict'] if a.rule == 'measured' else a.rule,
                   lost=r['lost'], warm_replay=r['warm'], resident=r['resident'],
                   prime_bytes=r['prime_bytes'], c6_bytes=r['c6_bytes'])
        if a.rule == 'measured':
            # Bursts 1-5: warm-up, prime, C6 wave 0, wave 1 (its first re-send alone, then the other five).
            mb = {k: v for k, v in measured_bursts(arm['metrics']['c6']).items() if k[0] <= 5}
            rb = replayed_bursts(r['counts'])
            row.update(
                warm_measured=arm['warm'],
                prime_bytes_measured=arm['metrics']['prime']['prefix_tier']['ram_bytes'],
                c6_bytes_measured=arm['metrics']['c6']['prefix_tier']['ram_bytes'],
                bursts_equal=mb == rb,
                missing_sizes=arm['missing_sizes'])
            checks = dict(bursts=row['bursts_equal'], warm=row['warm_measured'] == row['warm_replay'],
                          prime_bytes=row['prime_bytes'] == row['prime_bytes_measured'],
                          c6_bytes=row['c6_bytes'] == row['c6_bytes_measured'],
                          sizes=a.no_size_check or not arm['missing_sizes'])
            row['failed'] = [k for k, v in checks.items() if not v]
            row['match'] = not row['failed']
            ok &= row['match']
        rows.append(row)
    if a.json:
        print(json.dumps(rows, indent=1))
    else:
        for row in rows:
            disk = [t for t, s in row['warm_replay'] if s == 'disk']
            extra = f" match={row['match']}" + (f" failed={row['failed']}" if row.get('failed') else '') if 'match' in row else ''
            print(f"{row['arm']:4} {row['order']:24} {row['evict']:7} lost at wave-0 end {row['lost']} "
                  f"wave-1 disk {disk} RAM {row['c6_bytes']}{extra}")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
