<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/burst-evict-r2 (44d92d78 on main 21b87d5d; main f1afb506 adds only ww-top/notes commits, no overlap). (a) Flag-off: oldest makes byte-for-byte the same decisions (chain_store runs only under chain; forget_chain on empty sets is a no-op); prune_tags now keeps in-flight tags (decision change under burst only, metrics depth class under oldest). (b) Supersession is by token-prefix key, not by prompt: common prefixes (system prompt, fan-out chunk multiples) are superseded by any conversation's deeper store (documented in note 9.5); turn clips are not store points; RAM-only stores never supersede. (c) Protection is bounded by a 64-key FIFO, no time bound, no deadlock (all protected: protected or RAM-only newcomers evict the oldest protected, unprotected durable ones are kept out). HIGH for promoting PROTECT_LAST: RAM-only idle own-output / tool-replay images (production WW_IDLE_OWN_OUTPUT=1; the snapshot the next turn restores, no disk copy) rank below every protected last_prefix, inverting the LRU; the C6 identical-resend fixture cannot see it. Fixes fbdbe60c on review/burst-evict-r2-fixes (not compiled: production container running): superseded sidecar keys dropped from protection unconditionally (no-drafter boots filled the 64-key cap at 8 prompts), stale superseded marks cleared at the deepest store with protection off, forget_share_point clears chain marks. (d) Replay reproduced (exit 0, all six arms match); consistent-with, two inputs fitted (1.5 s early threshold, late-landing count derived from the measured burst store counter). (e) Plan 8 must run rr + chain arms first and must not gate on the FCFS worst-turn item.
link: burst-ttft-and-share-extents-2026-12-13.md
-->
# Review: burst eviction round 2 (`WW_PREFIX_EVICT=chain`, `WW_PREFIX_PROTECT_LAST`) (2026-12-13)

Independent review of `origin/feature/burst-evict-r2` (`44d92d78`, base `21b87d5d`) against `origin/main`
(`f1afb506`; the commits after the base are ww-top and notes-index only, no file overlap). Design:
[note §9](burst-ttft-and-share-extents-2026-12-13.md#9-round-2-what-the-ram-tier-held-and-the-chain-rule-2026-12-13-cpu),
plan [burst-order-bracket.md §8](../../benchmarks/harness/plans/burst-order-bracket.md#8-round-2-chain-eviction-plan-2026-12-13).
CPU review only; cargo was not run (the production `white-whale` container was up).

**Verdict: MERGE-with-fixes.**

- Merge with `review/burst-evict-r2-fixes` (`fbdbe60c`: three small fixes and one test, **not compiled**; build and run
  `cargo test --release --locked --features recipe-prefill,flashinfer-prefill prefix::` first).
- Both flags stay default off. Promote `chain` alone first; do **not** promote `WW_PREFIX_PROTECT_LAST=1` until
  finding C1 is fixed or measured.
- Revise plan §8 as in section 5 before GPU time.

## 1. Flag-off invariance (a)

| Item | Result |
|---|---|
| `oldest` decisions | Identical. `chain_store` runs only when the mode is `chain` (`src/prefix.rs:1538`); the `oldest` fast path and the pinned path pick the same victims; the `keep_out` classes `Final` / `Protected` come only from `chain_victim`. |
| New calls on the default path | `forget_chain` (restore, `read_draft`, eviction) on empty sets: no-op. |
| `prune_tags` (`src/prefix.rs:1134`) | Now keeps the tags of in-flight stores (`live_keys`). Under `oldest` this only changes the depth class in the `prefix_evict` metrics of a late-landing victim (before: possibly "untagged"). Under `burst` (not the default) it is a decision change, a correct one: an async store's burst tag can no longer be pruned before it lands. Say so in the CHANGELOG. |
| `protect` off | No protections are taken (`chain_store` pushes only when on), and earlier ones count as ordinary entries (`is_protected`). No effect under `oldest` / `burst`. |
| Runtime flags | `WW_PREFIX_PROTECT_LAST` registered (81 flags), encode 0/1, reset to the boot value tested. |

## 2. Supersession (b)

- **Keyed by token prefix, not by prompt** (`chain_store`, `src/prefix.rs:1072`): at a durable store at P, every
  tagged position below P is re-keyed with *this* prompt's tokens; a match marks that entry superseded. Another
  conversation's entry is hit only when its tokens are a prefix of this prompt (the key is a SHA chain over the
  tokens, so distinct prompts never collide).
- **Consequence (documented in note §9.5, not measured):** a common prefix (a shared system prompt's chunk-multiple
  grid store, a fan-out leader's chunk multiples) is superseded by the first conversation that stores deeper and
  becomes a first victim. Under `oldest` every new session's restore re-touches it. Cost: a new session restores its
  common prefix from disk (small at 12-25k tokens). The module comment (`src/prefix_evict.rs:36-41`, "the prompt
  that stored it now has a deeper one") should say "a prompt with this prefix".
- **Forks** (two conversations sharing history up to P): the branch that stores deeper strips the other's
  protection. Acceptable; rare.
- **Turn clips** (`WW_PREFIX_TURN_STEPS`) are step ends, not store points: the only store inside a turn's last chunk
  is `last_prefix`, so a clip is never "deeper in the same chain" than a grid store. Turn N's `last_prefix` is
  superseded by turn N+1's first deeper store, after N+1 read it: intended.
- **Own-output end clips** (cold end clips with `WW_IDLE_OWN_OUTPUT`) are durable, block-aligned stores of the same
  prompt: correctly superseded by its later stores. Idle replay images are RAM-only and never supersede (C1).
- **RAM-only share points** never supersede and are never protected, but they *can be* superseded (they are tagged
  and live). Note §9.5 lists share points in class 2; once a follower stores deeper they are class 1. Harmless (pins
  hold them while needed); fix the table.
- **Minor:** a superseded durable newcomer is kept out when the victim is `Final`, but evicts a `Superseded` victim
  even when the newcomer is shallower (`src/prefix.rs:974-981`, `_ => false`), then is the next victim itself. One
  wasted copy; could compare positions.

## 3. Protection (c), ranked

| # | Severity | Finding |
|---|---|---|
| C1 | **HIGH (fixed on `review/burst-evict-r2-fixes`, note §9.7; GPU run still required before promoting protect)** | Idle own-output and idle tool-replay stores are RAM-only (`store_prefill(&warm, true)`, `src/model.rs:2578`, `:2602`): never protected, never superseding, so class 2. Production runs `WW_IDLE_OWN_OUTPUT=1`: the image at E is exactly what the next turn restores (session S: matched user turn 1.04 -> 0.24 s median) and has **no disk copy**. Under pressure `chain` + protect evicts every such image before any protected `last_prefix`, including the same conversation's shallower `last_prefix` (on disk anyway) and stale one-shot protections; `oldest` keeps the image (it is newer). Failing scenario: six 404k sessions, each with a protected `last_prefix` (~730 MB) and an idle image (~730 MB), in 6 GiB: the images go, every next turn falls back to `last_prefix` and recomputes the output. The C6 fixture re-sends identical prompts, so plan §8 cannot see it. Fix (not done here; it changes a test's semantics): under `chain`, a RAM-only store also runs the supersede pass and inherits protection when it superseded a protected key (the conversation's last checkpoint moves to E). |
| C2 | Medium (fixed, `fbdbe60c`) | Phantom protections: a superseded store's sidecar key left `protected` only if it was live or tagged (`src/prefix.rs:1091`). Without a drafter (sidecars never written; also every unit test) each 404k prompt kept 7 phantom sidecar keys plus its last target: the 64-key cap covered **8 prompts, not the documented 32**, and a 9th prompt's stores popped prompt 0's real protection (this happens inside `protect_last_stops_a_warm_wave_cascade`; the outcome is unchanged there because prompt 0 is the lost one anyway). With DSpark on (production) sidecars are live or tagged: no effect. |
| C3 | Low (fixed, `fbdbe60c`) | With protect off, `chain_store` never cleared a stale `superseded` mark on the new key, and `forget_share_point` (`src/prefix.rs:747`) drops entries without `forget_chain`. A share point dropped while superseded and later stored durably under the same key would rank as first victim / be kept out. Now cleared in both places. |
| C4 | Info | Bound: a 64-key FIFO (`PROTECT_MAX_KEYS`, `src/prefix_evict.rs:112`), no time bound. A one-shot request's checkpoint stays protected until 32 newer checkpoints (after C2) or its eviction. Protection is only an ordering, never a refusal. |
| C5 | Info | All entries protected: `chain_victim` returns the oldest protected; a protected durable newcomer or any RAM-only newcomer evicts it; an unprotected durable newcomer (a disk restore) is kept out (counted; the bytes stay on disk). No failed store, no loop (each iteration evicts or returns), no unbounded growth. Pinned entries are skipped before classing, so pins (pending, share) outrank every class. |
| C6 | Info | Any restore of a key releases its protection, also a different conversation reading a shared prefix: fine. |

## 4. Replay fidelity (d)

Reproduced on this checkout: `prefix_tier_replay.py benchmarks/results/agents/session-w-20261213` exits 0 (all six
arms `match=True`), `--rule chain --protect` loses nothing, `tests/test_prefix_tier_replay.py` 3 passed,
`--scenarios` prints the §9.4 table (n = 9: chain + protect 1.00 / 1, chain 3.14 / 9).

- **Inputs:** `prefill tokens=… reused=0 seconds=…` lines (completion order and seconds of the prime and C6 wave 0),
  `prefix tier=` + `restore=last_prefix` lines (wave-1 order and tier), `prefix.ls` sizes, `metrics-*-after.json`.
  No per-store log line exists: the store schedule is synthesized from `checkpoints()` (chunk 12,288).
- **Fitted, not observed:** (1) the round-robin "one step early" set is a 1.5 s-before-median threshold on prefill
  seconds; (2) the number of late landings is `(84 - burst stores) / 2`, taken from the measured burst record itself,
  so the `stores` counter matches by construction. With `--late 0` X2a/X2b no longer match: the X2 explanation rests
  on this inferred count. Async landing *times* are not modelled: the late stores are the last N events in schedule
  order, all others land at issue.
- **Checks that do bind:** RAM bytes after the prime and after C6 to the byte, victims by class per burst, wave-1
  restore tiers. "Matches W to the byte" is fair for those; call the method "consistent with W given two fitted
  inputs".
- **Model gaps:** supersession is per prompt id (Rust: per prefix key); pins and RAM-only stores are not modelled,
  so the replay cannot show C1 or the shared-prefix cost.

## 5. Plan §8 (e)

As written: arms C1 Y1 C2 Y2 with Y = FCFS + `chain` + protect; rr + `chain` only as an informational runtime check;
promotion requires "the agents-probe item has an answer". Changes:

1. **rr arms first:** C1 R1 C2 R2 (R = rr + `WW_PREFIX_EVICT=chain`; protect on only once C1 is fixed, else
   `chain` alone). R is promotable on its own when wave-1 RAM restores go from rr's 5/1 (4/2) to 6/0 on both samples,
   hashes equal the r82 digests (`PRIME_REF`, `A1`), the first warm C6 wave is within ±3 % of the C mean, and Xid /
   fatal lines are unchanged. Four boots fit the ~65 min GPU slot; total ~1.5 h.
2. **FCFS arms (Y1, Y2) after**, only if time remains (~+30 min) or in the next session. The worst short turn
   (session W: 1.34x rr) is **reported, not gated**: drop "and the agents-probe item has an answer" from the
   promotion line.
3. Record `victims_protected`, `kept_out` and the own-output restore counters; before any protect promotion, one
   multi-turn run with `WW_IDLE_OWN_OUTPUT=1` at six 404k sessions (C1).

## 6. First GPU check

With no model container running: build `review/burst-evict-r2-fixes` and run `cargo test --release --locked
--features recipe-prefill,flashinfer-prefill prefix::` (the four `chain` / protect tests plus the new
`protect_last_keeps_one_checkpoint_per_prompt_without_sidecars`); then the R1 boot: wave-1 restores 6/0 from RAM and
`victims_superseded` > 0.
