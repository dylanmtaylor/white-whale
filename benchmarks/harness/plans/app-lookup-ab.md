# App fixture: lookup-drafter A/B (plan, 2026-12-09)

Step 3 of the app-building optimisation round (BENCHMARKS.md, "Throughput by content class"). Nothing here has run on a
GPU yet. Baseline fixture: `tools/app_build.py` (the warm-bracket `app` phase, harness README "App phase").

## 1. What the lookup can change today

Sources: `src/prompt_lookup.rs`, `src/model.rs` (proposal choice in `step_batch`), [CONFIGURATION.md, Drafter and
speculation](../../../CONFIGURATION.md#drafter-and-speculation).

How a round is drafted (per session, per step):

- Prompt lookup runs first. It hashes the **prompt** only (the request's input ids; earlier turns' thinking is part of
  the prompt when the client sends it back), on a fixed 4-gram key, following up to 32 chained candidates and
  extending each match backwards up to 128 tokens.
- `WW_ADAPTIVE_LOOKUP=1` sizes the proposal by the match length: < 16 tokens proposes **nothing** once the learned
  drafter is ready, 16–31 up to 16, 32–63 up to 64, longer up to `WW_LOOKUP_K`.
- On no prompt proposal, output lookup (`WW_OUTPUT_LOOKUP`) searches the **current request's own output** (its
  thinking and answer so far): the last 2,048 output tokens, an 8-token suffix match, up to 16 candidates, proposal
  capped by match length (8–15 → 12, 16–31 → 24, ≥ 32 → 48). `repeated` / `WW_C1_OUTPUT_CONSENSUS=1` add the
  repetition-consensus proposal (periods 8–256, numeric extrapolation).
- Only when both propose nothing does the learned (DSpark) drafter draft the round. A round never mixes sources.

Every knob is **boot-only**. None of them is in the 26-flag runtime set (`FLAGS` in `src/runtime_flags.rs`,
CONFIGURATION.md "Runtime flags endpoint"). `WW_LOOKUP_HYBRID` does not exist. The nearest design, a learned/lookup
blend (`WW_DRAFT_BLEND`), was replayed on the CPU and not built: +0.86 % on Pi transcripts, −1.10 % on 25k edits
([draft blend note](../../../docs/notes/draft-blend-2026-12-08.md)).

| Knob | Production | Kind | Runtime-switchable |
|---|---|---|---|
| `WW_PROMPT_LOOKUP` | `1` | env | no |
| `WW_LOOKUP_K` (widest lookup proposal) | `128` | env | no |
| `WW_ADAPTIVE_LOOKUP` (match-length sizing, the 16-token floor) | `1` | env | no |
| `WW_OUTPUT_LOOKUP` | `repeated` | env | no |
| `WW_C1_OUTPUT_CONSENSUS` | `1` | env | no |
| `WW_EXTEND_REPETITION` | `1` | env | no |
| Prompt n-gram length (4) | — | constant (`[u32; 4]` key) | no (code change) |
| Adaptive floor (16), steps (32, 64) | — | constants in `propose` | no (code change) |
| Output-lookup match (8), window (2,048), caps (12/24/48) | — | constants in `prior_output_proposal` | no (code change) |

## 2. Expectation, before any GPU time

- The draft-blend replay found that **real agent transcripts barely use lookup**: turning prompt lookup off cost only
  0.34 % on eight Pi sessions (about 75 % of their assistant text was reasoning), against 17 % on the 25k edit
  fixture. The ceiling for any blend on Pi was +5.8 %.
- The live probes (BENCHMARKS.md, "Throughput by content class") put planning text at 1.3–1.7 accepted drafts per
  step and prose at ~0.6, against 5.7 on code. That gap is the learned drafter's, not the lookup's.
- So expect small effects here: lookup arms mostly decide whether the lookup *wastes* rows on reasoning text, and
  whether a shorter match floor finds the model re-stating its own plan. The tree plan
  ([tree-speculation-lowconf](../../../docs/notes/tree-speculation-lowconf-2026-12-09.md)) targets the learned drafter.

## 3. Arms

Control and four variants. L1–L3 use existing env knobs (boot-only); L4 needs a small code change (proposed flags,
not added on this branch).

| Arm | Setting | Hypothesis | Risk on the guards |
|---|---|---|---|
| **C** | production (`production.env`) | — | — |
| **L1** short matches | `WW_ADAPTIVE_LOOKUP=0` | Any ≥ 4-gram prompt match proposes; lets the model's earlier plan/thinking (in the prompt) feed drafts | 25k: adaptive sizing exists because long lookup proposals waste rows (11.5 % of 25k verify rows are rejected lookup tokens, draft-blend note §0) |
| **L2** narrower lookup | `WW_LOOKUP_K=32` | Caps wasted rows on long matches that break early; reasoning text rarely has 32+ token matches | 25k: shorter copies per round; expected loss there |
| **L3** learned only | `WW_PROMPT_LOOKUP=0` | Diagnostic: the lookup's contribution on the app fixture (Pi: −0.34 %) | 25k −17 % (known); never a candidate |
| **L4** short floor + wide output window | proposed `WW_LOOKUP_MIN_MATCH=8` (adaptive floor 16 → 8) and `WW_OUTPUT_LOOKUP_WINDOW=8192` (2,048 → 8,192), `WW_OUTPUT_LOOKUP_MATCH=6` | Long thinking re-states earlier sentences beyond the last 2,048 tokens; shorter matches catch phrase repeats | Code change; screen on the CPU first (§5) |

Not proposed: lowering the confidence gate globally (essays −8 % / −33 %, ledger "Draft confidence gate at ~400k ×6
essays"), the released drafter (+0.01–0.02 tokens on essays), `WW_DRAFT_BLEND` (no-go above).

## 4. Phases and the decision rule

Phases per arm: `app` (the fixture, C1) plus the regression guards `c1` (404k coding, C1) and `25k` (C6 edits).
`c6` (404k coding, C6) is optional; add it when an arm changes multi-session behaviour (`WW_OUTPUT_LOOKUP`,
`WW_LOOKUP_K` do).

Go (promote the arm to the production profile) only if all hold:

- **app tok/s up** against both neighbouring controls, by more than the controls' own spread;
- **c1 404k and 25k flat**: within the noise band (±8 % per measurement per the two-sample rule; the warm-bracket
  control spread is the working band, typically 1–3 %), and not "worse than both";
- **hashes identical**: every app task equals the session's prime-app pass, c1 rows equal A1, 25k signatures equal the
  e0–e2 reference. Lookup changes only which tokens are proposed; greedy verification commits the target's argmax, so
  any hash change is a defect, not noise.
- A gain on app with a loss on a guard is a no-go ("a rule that trades one workload for another is not a win",
  FINDINGS §7).

## 5. Order and cost

1. **Baseline session (GPU, control only, ~15 min).** `PHASES=c1,25k,app`, one `C` arm, plus a standalone
   `app_build.py --transcripts DIR` pass for the transcripts. Gives the app baseline, its per-task accepted/proposed
   per step, and the text for step 2.
2. **CPU screen of L1, L2, L4.** `benchmarks/harness/analysis/draft_blend_replay.py` already ports
   `PromptLookup::propose` exactly (0 mismatches over 2,104 + 2,476 + 357 traced rounds). Feed it the app transcripts
   (render them with `chat::tests::render_requests_for_replay`, as the draft-blend note §1 does) and the new floor and
   window values. Drop any arm the replay predicts below +2 % on app or below −0.5 % on 25k.
3. **GPU A/B of the survivors (cold, because every knob is boot-only).** One `warm_bracket.sh` session per arm with the
   arm in `BOOT_ENV` and a single `C` arm inside it, run as A/B/A sessions (C, L1, L2, C, L4, C). The warm prefix tier
   still restores the prompts across these boots: its key covers prefill flags, and the lookup flags are decode-only.

| Mode | Per arm | 4 variants + 3 controls |
|---|---|---|
| Cold (today): boot ~1.5 min + warm prime ~4 min (prime, prime-coding, prime-25k, prime-app) + phases ~3.6 min | ~9–10 min | ~65–70 min |
| Warm, if the lookup knobs were made runtime-switchable: flip ~20 s + c1 ~12 s + 25k ~45 s + app ~120 s | ~3.3 min | ~6 min boot/prime + 7 × 3.3 ≈ 30 min |

The existing phases take ~95 s per arm warm (c6 40 + c1 12 + 25k 45 s, `EST` in `warm_bracket.py`); the app phase is
budgeted at ~120 s (about 20k output tokens at 150–250 tok/s) and must be re-estimated from the baseline session.
Making the lookup knobs switchable is a separate engine branch: `Config` is cloned into each session's
`PromptLookup` at admission (`src/model.rs`), so a runtime value would apply to requests admitted after the flip, which
is what a warm arm needs.

## 6. Unknowns

- How much of an omp/Claude Code session's reasoning the client sends back. The fixture sends every `reasoning_content`
  back (with tools present the engine keeps all of it, API.md "Thinking and effort"), which maximises what prompt
  lookup can match; a client that drops it leaves only output lookup.
- The app phase's own noise band: measure it from the controls of the baseline session before judging any arm.
- Whether the fixture's thinking share matches live sessions (the live omp session in the background notes was in a
  planning phase); the per-task `thinking_share` makes this visible.
