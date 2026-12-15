#!/usr/bin/env python3
"""CPU replay of blended draft proposals (learned DSpark head + prompt/output lookup), `WW_DRAFT_BLEND`.

Question: per round, the engine proposes EITHER the lookup continuation OR the learned (MTP/DSpark) draft
(`src/model.rs` `step_batch`: lookup if it proposes anything, else learned). Would a proposal built from both sources
commit more tokens per verify row? This tool replays recorded token streams through an exact Python port of
`PromptLookup::propose` (`src/prompt_lookup.rs`) and a learned-round model taken from a `WW_CONFIDENCE_TRACE=1`
boot, under several proposal rules, and turns tokens and rows into tok/s with the speculation study's row-cost model
(docs/notes/speculation-acceptance-study-2026-12-07.md section 1.4).

Corpus (`corpus` subcommands; token ids rendered by the serving template, `chat::tests::render_requests_for_replay`):
  * `25k`  : the r74 trace boot's 25k edit sessions (`edit_scaling.py --vary 7`, 12 sessions): prompts re-rendered,
             outputs = the traced committed ids, learned rounds = the traced ones (threshold 0: full-width curves and
             true accepted lengths).
  * `c6`, `c1`: the r74 trace's 404k coding sessions (prompts from the frozen `histories.json` + code asks). Local only
             (the 404k prompts are not committed; `corpus requests --histories` re-renders them).
  * `pi`   : eight real Pi agent sessions (round 45 captures: inspect / test / edit / test with tool calls, 56 turns).
             Prompts and outputs come from the saved requests (request N+1 starts with request N's prompt, then the
             model's turn up to its end-of-sentence token). No learned trace exists for them, so learned rounds are
             drawn from a trace fixture's rounds (`--pi-model`), bucketed by the lookup match length at the position.

Rules (`--variants`; default all; every rule commits the same recorded stream, so a rule gains by needing fewer
rounds and loses by verifying more rows):
  today          production: lookup if it proposes, else learned (gated), else target only
  learned_only   no lookup (WW_PROMPT_LOOKUP=0)
  lookup_only    no learned drafter (learned_ready = false: lookup also proposes on short matches)
  tailM{o,p}     blend (a): the learned round's gated draft, appended to the history, re-enters a prompt source with a
                 suffix match >= M; that source's continuation is appended after the learned tokens (lookup widths:
                 16 below a 32-token match, 64 below 64, else up to WW_LOOKUP_K in total). `o` (optimistic): no tail
                 when the learned draft holds a wrong token; `p` (pessimistic): the wrong token copied the source, the
                 tail fired anyway and all its rows were wasted. M = 16 is the engine's adaptive threshold.
  oracle_tail    bound for any tail rule: after a fully accepted learned draft, the best prompt source's correct
                 continuation, no wasted rows
  oracle_trim    bound for any rule that shortens lookup proposals: each lookup proposal cut at its accepted length
  oracle_trimk   bound for blends (b)/(c) (a learned draft beside the lookup, cut or branch at the first divergence):
                 oracle_trim restricted to divergences inside the learned width, plus a drafter run per lookup round
  oracle_both    oracle_tail + oracle_trim
  capN           not a blend: lookup proposals capped at N tokens (a lookup-length policy, for comparison)
The `short lookup` count (lookup rounds shorter than the learned width) is the opportunity of blend (a) in the other
direction (learned positions filling after a short lookup).

Exactness of the replay. `today` on a traced fixture walks exactly the traced round boundaries (checked: `boundary
mismatches` must be 0; lookup kept lengths must equal the trace's). When a rule moves a boundary to a position the trace
never drafted from, the learned round there is drawn from the fixture's traced rounds with the same match-length bucket
(`modelled` counts those rounds; averaged over `--seeds`). Tails never change the learned tokens a round proposes, so the
learned part keeps its exact acceptance at traced starts; a tail lands exactly its agreement with the recorded stream.

Cost: time = rounds/sessions * S_fixed + row_ms * rows + draft_ms * learned_rounds, with S_fixed calibrated so the
`today` rule reproduces the fixture's measured step S_ref (study section 1.1/1.4; `--cost NAME=S:ROW:DRAFT:SESSIONS`).

  draft_blend_replay.py corpus requests --pi-dir DIR [--histories FILE] --out DIR
  draft_blend_replay.py corpus assemble --dir DIR --trace LOG --phases META --out CORPUS.json.xz
  draft_blend_replay.py replay CORPUS.json.xz [...] [--variants today,tail16o,...] [--json]
  draft_blend_replay.py --self-test
"""
from __future__ import annotations

import argparse
import json
import lzma
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confidence_replay as cr  # noqa: E402

EOS = 1
VOCAB = 129280
PRODUCTION_POLICY = "fixed:0.4+survival:0.2/fixed:0.5+survival:0.2"  # production.env WW_CONFIDENCE_POLICY (r76)
SPEC_K, SPEC_K_SOLO, LOOKUP_K = 7, 9, 128  # production.env: WW_SPEC_K default 7, WW_SPEC_K_SOLO=9, WW_LOOKUP_K=128
# Fixture -> (S_ref ms per step, ms per verify row, ms per learned round (drafter), sessions per step).
DEFAULT_COSTS = {
    "c1": (23.03, 1.0, 2.5, 1.0),  # r71 X1: 23.03 ms at 8.29 rows; drafter ~1.9 ms kernels + ~0.6 ms host tail
    "pi": (23.03, 1.0, 2.5, 1.0),  # solo like C1 (shorter 55-67k contexts: see --cost pi=17:0.65:2.5:1)
    "c6": (62.7, 0.9, 1.3, 5.45),  # r72 C/D: draft 7.2 / forward 53.6 / finish 1.9 ms, 5.45 sessions
    "25k": (59.7, 0.9, 1.05, 5.33),  # draft 5.6 ms, 5.33 sessions
}


# ------------------------------------------------------------------------------------------------ lookup (exact port)

class Decimals:
    """`DecimalTokens`: canonical single-token decimals 0..999 (other tokens match exactly)."""

    def __init__(self, id_for):
        self.ids = []
        for n in range(1000):
            i = id_for(str(n))
            self.ids.append(i if i is not None and i < VOCAB else None)
        self.values = {}
        for n, i in enumerate(self.ids):
            if i is not None:
                self.values[i] = n

    def predict(self, older, newer):
        if older == newer:
            return newer
        a, b = self.values.get(newer), self.values.get(older)
        if a is None or b is None:
            return None
        nxt = 2 * a - b
        if nxt < 0 or nxt >= len(self.ids):
            return None
        return self.ids[nxt]


@dataclass
class LookupConfig:
    max_width: int = LOOKUP_K
    adaptive: bool = True
    prior_output: str = "repeated"  # disabled | single | always | repeated
    single_consensus: bool = True
    consensus: Decimals | None = None
    extend_repetition: bool = True


def _pack(tokens) -> bytes:
    return b"".join(t.to_bytes(4, "big", signed=True) for t in tokens)


def prior_output_proposal(recent: list[int], width: int) -> tuple[list[int], int]:
    """`prior_output_proposal`: an 8-token suffix seen before in the recent output (newest 16 occurrences)."""
    match = 8
    n = len(recent)
    if n <= match or width == 0:
        return [], 0
    hay = _pack(recent[:-1])
    needle = _pack(recent[-match:])
    best, source, seen = (0, 0), 0, 0
    hi = len(hay)
    while seen < 16:
        at = hay.rfind(needle, 0, hi)
        if at < 0:
            break
        hi = at + len(needle) - 1
        if at % 4:
            continue
        seen += 1
        start = at // 4
        end = start + match
        matched = match
        while matched < min(end, 64) and recent[end - matched - 1] == recent[n - matched - 1]:
            matched += 1
        available = min(width, n - end)
        if available >= 4 and (matched, available) > best:
            best, source = (matched, available), end
    m = best[0]
    cap = 0 if m < 8 else 12 if m < 16 else 24 if m < 32 else 48
    return recent[source:source + min(best[1], cap)], m


def repeating_output(recent: list[int], width: int, dec: Decimals, extend: bool) -> list[int]:
    """`repeating_output`: continue a period confirmed by two (three for numeric steps) earlier repetitions."""
    limit = 96
    n = len(recent)
    best: list[int] = []
    rank = (0, 0)
    top = min(256, max(n - 4, 0) // 2)
    for period in range(8, top + 1):
        suffix = 0
        for offset in range(1, min(period, 32, n - 2 * period) + 1):
            i = n - offset
            if dec.predict(recent[i - 2 * period], recent[i - period]) != recent[i]:
                break
            suffix += 1
        if suffix < 4:
            continue
        if extend and suffix >= 12 and n >= 3 * period:
            cap = min(limit, 2 * period)
        else:
            cap = min(period, 12 if suffix < 8 else 48)
        tokens = []
        for offset in range(min(width, cap)):
            second = offset >= period
            phase = offset - period if second else offset
            i = n + phase
            older, newer = recent[i - 2 * period], recent[i - period]
            witness = dec.predict(recent[i - 3 * period], older) if i >= 3 * period else None
            if (second or older != newer) and witness != newer:
                break
            token = dec.predict(older, newer)
            if token is None:
                break
            if second:
                advanced = dec.predict(newer, token)
                if advanced is None:
                    break
                tokens.append(advanced)
            else:
                tokens.append(token)
        score = (min(suffix, 12), len(tokens))
        if len(tokens) >= 6 and score > rank:
            rank, best = score, tokens
    return best


class PromptLookup:
    """`PromptLookup`: 4-gram index of the prompt, newest occurrence first, up to 32 chained candidates."""

    def __init__(self, prompt: list[int], cfg: LookupConfig):
        self.prompt = prompt
        self.prompt_len = len(prompt)
        self.cfg = cfg
        self.latest: dict[tuple, int] = {}
        self.previous: list[int] = []
        if cfg.max_width > 0:
            for end in range(4, len(prompt)):
                key = tuple(prompt[end - 4:end])
                self.previous.append(self.latest.get(key, 0))
                self.latest[key] = end

    def source(self, ids, n: int, width: int) -> tuple[int, int, int]:
        """-> (matched, available, source end) of the best prompt source for ids[:n]."""
        prompt = self.prompt
        end = self.latest.get(tuple(ids[n - 4:n]), 0)
        best, source = (0, 0), 0
        for _ in range(32):
            if end == 0:
                break
            matched = 4
            bound = min(end, n, 128)
            while matched < bound and prompt[end - matched - 1] == ids[n - matched - 1]:
                matched += 1
            score = (matched, min(width, len(prompt) - end))
            if score > best:
                best, source = score, end
            end = self.previous[end - 4]
        return best[0], best[1], source

    def propose(self, ids, n: int, remaining: int, learned_ready: bool, single_client: bool,
                min_match: int = 16) -> list[int]:
        """`PromptLookup::propose` on ids[:n]. `min_match` is the adaptive threshold for learned-ready sessions
        (16 in the engine; the replay's tail rules may lower it)."""
        cfg = self.cfg
        width = min(cfg.max_width, remaining)
        if n < 4 or width == 0:
            return []
        matched, available, source = self.source(ids, n, width)
        if cfg.adaptive:
            if matched < min_match and learned_ready:
                length = 0
            elif matched < 32:
                length = min(available, 16)
            elif matched < 64:
                length = min(available, 64)
            else:
                length = available
        else:
            length = available
        use_output = {"disabled": False, "single": single_client}.get(cfg.prior_output, True)
        if length == 0 and use_output:
            out_len = n - self.prompt_len
            recent = list(ids[n - min(out_len, 2048):n]) if out_len > 0 else []
            prior, pm = prior_output_proposal(recent, width)
            repeated = cfg.single_consensus if single_client else cfg.prior_output == "repeated"
            if repeated and cfg.consensus is not None:
                proposed = repeating_output(recent, width, cfg.consensus, cfg.extend_repetition)
                if proposed and (pm < 16 or len(proposed) >= len(prior)):
                    return proposed
                if learned_ready and pm < 16:
                    return []
            return list(prior)
        return self.prompt[source:source + length]


def decimals_from_tokenizer(path: Path) -> Decimals:
    vocab = json.loads(Path(path).read_text())["model"]["vocab"]
    return Decimals(vocab.get)


# ------------------------------------------------------------------------------------------------ corpus

@dataclass
class LearnedRound:
    scores: list[float]
    accepted: int
    width: int
    solo: bool


@dataclass
class Session:
    fixture: str
    name: str
    prompt: list[int]
    output: list[int]  # output[0] = the prefill's sampled token (-1 when unknown), then every committed id
    limit: int
    # Traced decode rounds: output index of the anchor -> (source, kept, accepted, sessions, learned round or None)
    rounds: dict = field(default_factory=dict)


def load_corpus(paths) -> list[Session]:
    out = []
    for p in paths:
        with lzma.open(p, "rt") as f:
            data = json.load(f)
        for s in data["sessions"]:
            rounds = {}
            for r in s.get("rounds", []):
                lr = LearnedRound(r["scores"], r["accepted"], r["width"], r["sessions"] == 1) \
                    if r["source"] == "learned" else None
                rounds[r["j"]] = (r["source"], r["kept"], r["accepted"], r["sessions"], lr)
            out.append(Session(s["fixture"], s["name"], s["prompt"], s["output"], s["limit"], rounds))
    return out


# ------------------------------------------------------------------------------------------------ learned model

def bucket(matched: int) -> int:
    return 0 if matched < 4 else 1 if matched < 8 else 2 if matched < 16 else 3


class LearnedModel:
    """Learned rounds by match-length bucket, drawn where a rule starts a round the trace never drafted from."""

    def __init__(self, sessions: list[Session], lookups: dict):
        self.pool: dict[int, list[LearnedRound]] = {}
        for s in sessions:
            lk = lookups[s.name]
            ids = s.prompt + s.output
            for j, (src, _, _, _, lr) in s.rounds.items():
                if src != "learned" or lr is None:
                    continue
                n = len(s.prompt) + j + 1
                m = lk.source(ids, n, LOOKUP_K)[0] if n >= 4 else 0
                self.pool.setdefault(bucket(m), []).append(lr)

    def draw(self, matched: int, rng: random.Random) -> LearnedRound:
        b = bucket(matched)
        while b not in self.pool and b > 0:
            b -= 1
        pool = self.pool.get(b) or [r for v in self.pool.values() for r in v]
        return rng.choice(pool)

    @staticmethod
    def merged(models: list["LearnedModel"]) -> "LearnedModel":
        """Bucket by bucket, the first model that has rounds there (e.g. `c1,25k`: fresh-code rounds from C1,
        rounds near a prompt source from 25k)."""
        out = LearnedModel([], {})
        for m in models:
            for b, rounds in m.pool.items():
                out.pool.setdefault(b, rounds)
        return out


# ------------------------------------------------------------------------------------------------ simulation

@dataclass
class Stats:
    rounds: dict = field(default_factory=lambda: {"learned": 0, "lookup": 0, "target": 0})
    tokens: int = 0
    rows: int = 0
    learned_proposed: int = 0
    learned_accepted: int = 0
    lookup_proposed: int = 0
    lookup_accepted: int = 0
    tail_rounds: int = 0
    tail_proposed: int = 0
    tail_accepted: int = 0
    modelled: int = 0
    boundary_mismatch: int = 0
    lookup_mismatch: int = 0
    short_lookup: int = 0  # lookup rounds shorter than the learned width (variants a/b opportunity)
    drafted_lookup: int = 0  # oracle_trimk: lookup rounds that also ran the drafter (charged at draft_ms)

    def add(self, o: "Stats"):
        for k, v in o.rounds.items():
            self.rounds[k] = self.rounds.get(k, 0) + v
        for k in ("tokens", "rows", "learned_proposed", "learned_accepted", "lookup_proposed", "lookup_accepted",
                  "tail_rounds", "tail_proposed", "tail_accepted", "modelled", "boundary_mismatch", "lookup_mismatch",
                  "short_lookup", "drafted_lookup"):
            setattr(self, k, getattr(self, k) + getattr(o, k))

    @property
    def n_rounds(self):
        return sum(self.rounds.values())


def agree(proposal, out, start) -> int:
    """Greedy verification against the recorded stream: proposals land up to the first mismatch; EOS is never
    accepted as a proposal (`verify_proposals`: the target always emits it)."""
    a = 0
    for i, t in enumerate(proposal):
        k = start + i
        if k >= len(out) or out[k] != t or t == EOS:
            break
        a += 1
    return a


def parse_variant(v: str):
    if v in ("today", "learned_only", "lookup_only"):
        return v, None, None
    if v in ("oracle_tail", "oracle_trim", "oracle_both", "oracle_trimk"):
        return v, None, None
    if v.startswith("cap") and v[3:].isdigit():
        return "cap", int(v[3:]), None
    if v.startswith("tail") and v[-1] in "op":
        return "tail", int(v[4:-1]), v[-1]
    raise ValueError(f"unknown variant {v!r}")


def simulate(s: Session, variant: str, lookup: PromptLookup, model: LearnedModel | None, policy, seed: int,
             solo_default: bool) -> Stats:
    kind, min_match, bound = parse_variant(variant)
    st = Stats()
    out = s.output
    ids = s.prompt + out
    p_len = len(s.prompt)
    j, emitted = 0, 1
    traced = s.rounds
    last_sessions = 1 if solo_default else 6
    while j + 1 < len(out) and emitted < s.limit and out[j] != EOS:
        tr = traced.get(j)
        if traced and tr is None and kind == "today" and j > 0:
            st.boundary_mismatch += 1
        if tr is not None:
            last_sessions = tr[3]
        sessions = last_sessions
        single = sessions == 1
        remaining = s.limit - emitted - 1
        width = min(SPEC_K_SOLO if single else SPEC_K, remaining)
        learned_ready = width > 0 and kind != "lookup_only"
        n = p_len + j + 1
        proposal: list[int] = []
        if kind != "learned_only":
            proposal = lookup.propose(ids, n, remaining, learned_ready, single)
            if kind == "cap":  # not a blend: a shorter lookup budget (WW_LOOKUP_K = M), for comparison
                proposal = proposal[:min_match]
        if proposal:
            acc = agree(proposal, out, j + 1)
            st.rounds["lookup"] += 1
            st.lookup_proposed += len(proposal)
            st.lookup_accepted += acc
            st.short_lookup += len(proposal) < width
            if kind in ("oracle_trim", "oracle_both"):
                proposal = proposal[:acc]  # bound for any rule that trims lookup proposals (no wasted lookup rows)
            elif kind == "oracle_trimk":
                # Bound for variants (a)-(c): a learned draft run beside the lookup (charged as a learned round) can
                # only see the first `width` positions, so only divergences there can be trimmed.
                if acc < width:
                    proposal = proposal[:acc]
                st.drafted_lookup += 1
            if tr is not None and kind == "today" and (tr[0] != "lookup" or tr[1] != len(proposal)) and j > 0:
                st.lookup_mismatch += 1
            rows = len(proposal) + 1
        elif learned_ready:
            if tr is not None and tr[4] is not None:
                lr = tr[4]
            else:
                st.modelled += 1
                m = lookup.source(ids, n, LOOKUP_K)[0] if n >= 4 else 0
                # Common random numbers: every rule draws the same round at the same position.
                lr = model.draw(m, random.Random(f"{seed}/{s.name}/{j}"))
            if tr is not None and kind == "today" and tr[0] != "learned" and j > 0:
                st.lookup_mismatch += 1
            k = min(policy.keep(lr.scores, single), width) if lr.scores else min(lr.accepted, width)
            a_true = min(lr.accepted, agree(out[j + 1:j + 1 + lr.accepted], out, j + 1))
            acc = min(a_true, k)
            st.rounds["learned"] += 1
            st.learned_proposed += k
            st.learned_accepted += acc
            rows = k + 1
            if kind in ("oracle_tail", "oracle_both") and acc == k and remaining - k > 0:
                # Bound for any tail drawn from a prompt source: the best source's correct continuation, no waste.
                matched, _, src = lookup.source(ids, n + k, LOOKUP_K)
                if matched >= 4:
                    t_acc = agree(s.prompt[src:src + min(LOOKUP_K - k, remaining - k)], out, j + 1 + k)
                    if t_acc:
                        st.tail_rounds += 1
                        st.tail_proposed += t_acc
                        st.tail_accepted += t_acc
                        acc += t_acc
                        rows += t_acc
            if kind == "tail" and k > 0 and remaining - k > 0:
                tail: list[int] = []
                if acc == k:
                    tail = lookup.propose(ids, n + k, remaining - k, True, single, min_match=min_match)
                elif bound == "p":
                    # The draft is wrong at position acc. Worst case: from there on it copied the source its landed
                    # part follows (the edit the target makes is not in the source), so the tail still fires.
                    matched, _, src = lookup.source(ids, n + acc, LOOKUP_K)
                    if matched >= 4 and src + k - acc <= len(s.prompt) and s.prompt[src] != out[j + 1 + acc]:
                        seq = ids[:n + acc] + s.prompt[src:src + k - acc]
                        tail = lookup.propose(seq, n + k, remaining - k, True, single, min_match=min_match)
                tail = tail[:LOOKUP_K - k]
                if tail:
                    t_acc = agree(tail, out, j + 1 + k) if acc == k else 0
                    st.tail_rounds += 1
                    st.tail_proposed += len(tail)
                    st.tail_accepted += t_acc
                    acc += t_acc
                    rows += len(tail)
        else:
            acc = 0
            rows = 1
            st.rounds["target"] += 1
        st.tokens += acc + 1
        st.rows += rows
        j += acc + 1
        emitted += acc + 1
    return st


# ------------------------------------------------------------------------------------------------ cost and report

@dataclass
class Cost:
    step_ms: float
    row_ms: float
    draft_ms: float
    sessions: float


def predict(st: Stats, ref: Stats, c: Cost) -> dict:
    # Calibrate the fixed part of a step on the reference rule: S_ref = S_fixed + sessions * per-round variable cost.
    def variable(x: Stats) -> float:
        return c.row_ms * x.rows + c.draft_ms * (x.rounds["learned"] + x.drafted_lookup)

    fixed = c.step_ms - c.sessions * variable(ref) / max(ref.n_rounds, 1)

    def time(x: Stats) -> float:
        return x.n_rounds / c.sessions * fixed + variable(x)

    tok_s, ref_tok_s = 1000 * st.tokens / time(st), 1000 * ref.tokens / time(ref)
    return {"tok_s": tok_s, "delta_pct": 100 * (tok_s / ref_tok_s - 1), "step_ms": time(st) / st.n_rounds * c.sessions,
            "tokens_per_step": st.tokens / st.n_rounds * c.sessions, "rows_per_step": st.rows / st.n_rounds * c.sessions,
            "fixed_ms": fixed}


def run(sessions: list[Session], variants: list[str], seeds: int, pi_model: str, policy_spec: str,
        costs: dict, decimals: Decimals | None, only: set | None = None) -> dict:
    policy = cr.Policy.parse(policy_spec)
    cfg = LookupConfig(consensus=decimals)
    lookups = {s.name: PromptLookup(s.prompt, cfg) for s in sessions}
    by_fixture: dict[str, list[Session]] = {}
    for s in sessions:
        by_fixture.setdefault(s.fixture, []).append(s)
    models = {f: LearnedModel(ss, lookups) for f, ss in by_fixture.items() if any(x.rounds for x in ss)}
    report = {}
    for fixture, ss in by_fixture.items():
        if only is not None and fixture not in only:
            continue
        traced = any(x.rounds for x in ss)
        if traced:
            model = models[fixture]
        else:
            picked = [models[n] for n in pi_model.split(",") if n in models]
            if not picked:
                continue
            model = LearnedModel.merged(picked)
        res = {}
        for v in variants:
            total = Stats()
            for seed in range(seeds):
                for s in ss:
                    total.add(simulate(s, v, lookups[s.name], model, policy, seed, solo_default=not traced))
            res[v] = total
        c = Cost(*costs.get(fixture, DEFAULT_COSTS.get(fixture, DEFAULT_COSTS["c1"])))
        ref = res.get("today")
        rows = {}
        for v, st in res.items():
            r = {"rounds": st.rounds, "tokens_per_round": st.tokens / st.n_rounds, "rows_per_round": st.rows / st.n_rounds,
                 "tokens_per_row": st.tokens / st.rows,
                 "learned_prop_acc": [st.learned_proposed / max(st.rounds["learned"], 1),
                                      st.learned_accepted / max(st.rounds["learned"], 1)],
                 "lookup_prop_acc": [st.lookup_proposed / max(st.rounds["lookup"], 1),
                                     st.lookup_accepted / max(st.rounds["lookup"], 1)],
                 "tail": {"rounds": st.tail_rounds, "proposed": st.tail_proposed, "accepted": st.tail_accepted},
                 "modelled_rounds": st.modelled, "boundary_mismatch": st.boundary_mismatch,
                 "lookup_mismatch": st.lookup_mismatch, "short_lookup_rounds": st.short_lookup, "seeds": seeds}
            if ref is not None:
                r["prediction"] = predict(st, ref, c)
                # Every rule commits the same recorded stream: gains are fewer rounds, costs are more rows.
                r["rounds_vs_today_pct"] = 100 * (st.n_rounds / ref.n_rounds - 1)
                r["rows_vs_today_pct"] = 100 * (st.rows / ref.rows - 1)
            rows[v] = r
        report[fixture] = {"traced": traced, "learned_model": fixture if traced else pi_model, "cost": c.__dict__,
                           "sessions": len(ss), "variants": rows}
    return report


def print_report(rep: dict):
    for fixture, f in rep.items():
        c = f["cost"]
        print(f"\n{fixture}: {f['sessions']} sessions, learned rounds from {'the trace' if f['traced'] else f['learned_model'] + ' buckets'}; "
              f"cost S_ref {c['step_ms']} ms, row {c['row_ms']} ms, drafter {c['draft_ms']} ms/learned round, {c['sessions']} sessions/step")
        print(f"  {'variant':<13} {'learned':>7} {'lookup':>6} {'target':>6} {'learned p/a':>11} {'lookup p/a':>12} "
              f"{'tail rd/prop/acc':>18} {'tok/rd':>6} {'rows/rd':>7} {'tok/row':>7} {'rounds':>7} {'rows':>7} "
              f"{'tok/s':>7} {'vs today':>8} {'model':>6}")
        for v, r in f["variants"].items():
            p = r.get("prediction", {})
            t = r["tail"]
            print(f"  {v:<13} {r['rounds']['learned']:>7} {r['rounds']['lookup']:>6} {r['rounds']['target']:>6} "
                  f"{r['learned_prop_acc'][0]:>5.2f}/{r['learned_prop_acc'][1]:<5.2f} "
                  f"{r['lookup_prop_acc'][0]:>6.1f}/{r['lookup_prop_acc'][1]:<5.1f} "
                  f"{t['rounds']:>6}/{t['proposed']:>5}/{t['accepted']:<5} {r['tokens_per_round']:>6.2f} "
                  f"{r['rows_per_round']:>7.2f} {r['tokens_per_row']:>7.3f} {r.get('rounds_vs_today_pct', 0):>+6.1f}% "
                  f"{r.get('rows_vs_today_pct', 0):>+6.1f}% {p.get('tok_s', 0):>7.1f} "
                  f"{p.get('delta_pct', 0):>+7.2f}% {r['modelled_rounds']:>6}")
        today = f["variants"].get("today")
        if today and f["traced"]:
            print(f"  today vs trace: boundary mismatches {today['boundary_mismatch']}, source/length mismatches "
                  f"{today['lookup_mismatch']} (both 0 = the port reproduces the traced rounds)")


# ------------------------------------------------------------------------------------------------ corpus building

def corpus_requests(a) -> int:
    """Write the chat requests to render (`requests.json`) and their index (`index.json`)."""
    sys.path.insert(0, str(HERE.parents[2] / "tools"))
    import edit_scaling  # noqa: E402
    reqs, index = [], []
    if a.pi_dir:
        for sess in sorted(p for p in Path(a.pi_dir).iterdir() if p.is_dir()):
            for f in sorted(sess.glob("*.json"), key=lambda p: int(p.stem)):
                reqs.append(json.loads(f.read_text()))
                index.append(["pi", sess.name, int(f.stem)])
    for wave in (0, 1):  # the trace's 25k phase: edit_scaling.py --clients 6 --waves 2 --vary 7
        for i in range(6):
            start = 50 + 60 * i + 7 * wave
            reqs.append({"model": "DeepSeek V4.1 Flash", "max_tokens": 1500, "temperature": 0,
                         "messages": [{"role": "user", "content": edit_scaling.prompt(start)}]})
            index.append(["25k", f"w{wave}-f{start}", start])
    if a.histories:
        import six_streams  # noqa: E402
        frozen = json.loads(Path(a.histories).read_text())
        programs = list(six_streams.PROMPTS.values())
        for agent, h in enumerate(frozen["sessions"]):  # long_decode.py prepare(): workload "code"
            ask = programs[agent % len(programs)]
            if agent >= len(programs):
                ask += " Include explanatory code comments."
            reqs.append(six_streams.payload(h["messages"] + [{"role": "user", "content": ask}], 768))
            index.append(["404k", f"agent{agent}", agent])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "requests.json").write_text(json.dumps(reqs))
    (out / "index.json").write_text(json.dumps(index))
    print(f"{len(reqs)} requests -> {out}/requests.json; render with:\n"
          f"  CUDA_VISIBLE_DEVICES= WW_TEST_PACK=/mnt/models/dsv41-flash-1214-exl3 WW_RENDER_IN={out}/requests.json "
          f"WW_RENDER_OUT={out}/ids.json cargo test --release --locked --features recipe-prefill,flashinfer-prefill "
          f"--bin white-whale render_requests_for_replay -- --ignored")
    return 0


def corpus_assemble(a) -> int:
    d = Path(a.dir)
    ids = json.loads((d / "ids.json").read_text())
    index = json.loads((d / "index.json").read_text())
    groups: dict = {}
    for (kind, name, n), x in zip(index, ids):
        groups.setdefault((kind, name), []).append((n, x))
    sessions = []
    # Pi: request N+1 = request N's prompt + the model's turn N (through EOS) + tool results.
    for (kind, name), items in sorted(groups.items()):
        if kind != "pi":
            continue
        items.sort()
        for (n1, p1), (_, p2) in zip(items, items[1:]):
            if p2[:len(p1)] != p1:
                raise ValueError(f"{name}: request {n1 + 1} does not extend request {n1}")
            rest = p2[len(p1):]
            if EOS not in rest:
                raise ValueError(f"{name}: no end of turn after request {n1}")
            turn = rest[:rest.index(EOS) + 1]
            sessions.append({"fixture": "pi", "name": f"{name}/{n1}", "prompt": p1, "output": turn,
                             "limit": 1 << 20, "rounds": []})
    if a.trace:
        rounds, _ = cr.read_log(a.trace)
        cr.assign_phases(rounds, cr.read_phases(a.phases))
        traced: dict = {}
        for r in rounds:
            if r.phase in ("25k", "c6", "c1") and r.session is not None:
                traced.setdefault((r.phase, r.session), []).append(r)
        prompts25 = {name: x[0][1] for (kind, name), x in groups.items() if kind == "25k"}
        prompts404 = {name: x[0][1] for (kind, name), x in groups.items() if kind == "404k"}
        decimals = decimals_from_tokenizer(a.tokenizer)
        for (phase, sid), rs in sorted(traced.items()):
            rs.sort(key=lambda r: r.pos)
            p_len = rs[0].prompt
            output = [-1]  # the prefill's sampled token is not traced
            recs = []
            for r in rs:
                recs.append({"j": r.pos - p_len, "source": r.source, "kept": r.kept, "accepted": r.accepted,
                             "sessions": r.sessions, "scores": r.scores, "width": r.width})
                output.extend(r.committed)
            pool = prompts25 if phase == "25k" else prompts404
            cands = {k: v for k, v in pool.items() if len(v) == p_len}
            if not cands:
                print(f"skip {phase} session {sid}: no rendered prompt of length {p_len}", file=sys.stderr)
                continue
            best = max(cands, key=lambda k: _score_prompt(cands[k], output, recs, decimals))
            limit = 1500 if phase == "25k" else 768
            sessions.append({"fixture": phase, "name": f"{phase}/s{sid}", "prompt": cands[best], "output": output,
                             "limit": limit, "rounds": recs, "prompt_name": best})
    keep = [s for s in sessions if s["fixture"] in ("pi", "25k") or a.include_404k]
    with lzma.open(a.out, "wt", preset=9 | lzma.PRESET_EXTREME) as f:
        json.dump({"version": 1, "sessions": keep}, f, separators=(",", ":"))
    print(f"wrote {len(keep)} sessions to {a.out}")
    return 0


def _score_prompt(prompt, output, recs, decimals) -> int:
    """How many traced lookup rounds this prompt reproduces (identifies which edit_scaling prompt a session had)."""
    s = Session("x", "x", prompt, output, 1 << 20, {})
    lk = PromptLookup(prompt, LookupConfig(consensus=decimals))
    ids = prompt + output
    hits = 0
    for r in recs:
        if r["source"] != "lookup" or r["j"] == 0:
            continue
        n = len(prompt) + r["j"] + 1
        hits += len(lk.propose(ids, n, s.limit, True, r["sessions"] == 1)) == r["kept"]
    return hits


# ------------------------------------------------------------------------------------------------ main

def self_test() -> int:
    import unittest
    tests = HERE.parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_draft_blend_replay.py")
    return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1


ALL_VARIANTS = ["today", "learned_only", "lookup_only", "tail16o", "tail16p", "tail12o", "tail12p", "tail8o", "tail8p",
                "oracle_tail", "oracle_trim", "oracle_trimk", "oracle_both"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("corpus")
    csub = c.add_subparsers(dest="step", required=True)
    rq = csub.add_parser("requests")
    rq.add_argument("--pi-dir", help="saved Pi requests (one directory per session, N.json per turn)")
    rq.add_argument("--histories", help="frozen 404k histories.json (adds the C6/C1 prompts; local only)")
    rq.add_argument("--out", required=True)
    asm = csub.add_parser("assemble")
    asm.add_argument("--dir", required=True, help="directory with requests.json, index.json and rendered ids.json")
    asm.add_argument("--trace", help="WW_CONFIDENCE_TRACE=1 server log (.gz)")
    asm.add_argument("--phases", help="the trace boot's .meta")
    asm.add_argument("--tokenizer", default="/mnt/models/dsv41-flash-1214-exl3/tokenizer.json")
    asm.add_argument("--include-404k", action="store_true", help="keep the C6/C1 sessions (large; not committed)")
    asm.add_argument("--out", required=True)
    rp = sub.add_parser("replay")
    rp.add_argument("corpus", nargs="+")
    rp.add_argument("--variants", default=",".join(ALL_VARIANTS))
    rp.add_argument("--seeds", type=int, default=5)
    rp.add_argument("--pi-model", default="25k", help="trace fixture whose learned rounds model the Pi sessions")
    rp.add_argument("--policy", default=PRODUCTION_POLICY)
    rp.add_argument("--cost", action="append", default=[], metavar="NAME=S:ROW:DRAFT:SESSIONS")
    rp.add_argument("--tokenizer", default="/mnt/models/dsv41-flash-1214-exl3/tokenizer.json")
    rp.add_argument("--fixtures", help="comma list to keep")
    rp.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.cmd == "corpus":
        return corpus_requests(a) if a.step == "requests" else corpus_assemble(a)
    if a.cmd != "replay":
        ap.error("command required")
    sessions = load_corpus(a.corpus)
    if a.fixtures:
        keep = set(a.fixtures.split(","))
        keep |= set(a.pi_model.split(","))
        sessions = [s for s in sessions if s.fixture in keep]
    costs = {}
    for spec in a.cost:
        name, _, v = spec.partition("=")
        costs[name] = tuple(float(x) for x in v.split(":"))
    decimals = decimals_from_tokenizer(a.tokenizer) if Path(a.tokenizer).exists() else None
    rep = run(sessions, a.variants.split(","), a.seeds, a.pi_model, a.policy, costs, decimals,
              set(a.fixtures.split(",")) if a.fixtures else None)
    if a.json:
        print(json.dumps(rep, indent=1))
    else:
        print_report(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
