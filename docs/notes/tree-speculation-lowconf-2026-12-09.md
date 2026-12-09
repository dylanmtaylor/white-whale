<!-- status: rejected
conclusion: Measured on the app fixture (session B, 2026-12-09): the confidence gate empties only 0.74 % of solo steps (0.53 % of decode time), p 0.333, q 0.233; modelled tree (2) +0.13 % parity-free, +0.10 % parity-limited against the +15 % bar (needs 52-70 % of decode time in gated steps). Implementation stays default-off; the even-position extension is not worth building. Measured on the planning set too (session B2): in the live low-acceptance regime (prose at T = 1: 1.26 accepted/step, live ~1.07) the gate empties only 2.7-2.8 % of solo steps (2.1-2.2 % of time); tree (2) +0.32 % parity-limited at T = 0, +0.18 % at T = 1 (+8 % needs f >= 44-64 %). Reopen only if a live probe boot shows f >= 30 %.
link: ../../benchmarks/reports/app-baseline-20261209.md
-->
# Tree speculation for low-confidence steps: plan (2026-12-09)

CPU-only plan. No GPU or container was used. Branch `perf/app-fixture` from `main` `efaf4ca`; the measurement flag
`WW_SPEC_PROBE` (§7) was added afterwards on `perf/spec-probe`.
Step 4 of the app-building round: the drafter is the limiter on reasoning text (BENCHMARKS.md, "Throughput by content
class"), and the [speculation study](speculation-acceptance-study-2026-12-07.md) §3a rejected tree speculation **for
code**. This note asks whether a narrow tree, used only where the gate gives up, pays on reasoning text.

All gain figures below are **estimates** from a stated model, not measurements.

## 0. Summary

- **Where:** solo decode steps (one verifying session) where the confidence gate keeps **zero** drafts, i.e. the
  first position's score is below the solo threshold (production `fixed:0.4+survival:0.2`). Code steps rarely end
  there, so the code fixtures keep their chains and their kernels.
- **What:** verify the drafter's top-2 candidates for position 1 as siblings (tree shape **(2)**: 2 draft rows),
  optionally with one child each (**(2,1)**: 4 draft rows, exactly what `ds4_markov_tree` drafts).
- **Why it could pay where §3a did not:** a gated-out step today commits 1 token. Adding a row to a 1-token step
  only has to land ~0.05–0.1 tokens (row cost ÷ step), against ~0.28 per row on a 6.35-token code step.
- **Estimated gain:** +17 to +48 % on the affected steps for shape (2) (table §3). If such steps are half of the
  decode time of a thinking phase, that is **+8 to +19 % on the phase before fixed costs** (each 0.5 ms of fixed
  cost per affected step takes ~3 points off the step gain). Around the +15 % go bar: it needs the unknowns to come
  out on the favourable side.
- **Biggest unknowns:** the true acceptance p of position 1 on gated-out steps (the gate says < 0.4; the essay
  gate data suggest ~0.15–0.25), the runner-up hit rate q on *those* steps (measured 0.48–0.50 only on proposed
  rounds), the share of decode time in such steps on app text, and the cost of a sibling row at ~50k context.
- **First step:** one trace + probe boot on the app fixture (stage 0). It measures all four unknowns before any
  code is written beyond a probe line.

## 1. What exists (read 2026-12-09)

| Piece | Where | State |
|---|---|---|
| Tree verification attention: node-indexed tentative rows, per-node depth (RoPE position), ancestor bitmasks (≤ 32 nodes) | `ds4_attn_sparse_fast_tree`, `native/attention.cu` + `native/attention_fast.cuh`; FFI `src/attention.rs` (`#[cfg(test)]` only); commit `9b95daf` (2026-11-30) | Verified against the host mean oracle (`cuda_sparse_fast_tree_matches_host_mean`, `src/attention_flash_tests.rs`, tolerance-based: worst diff ≤ 2 % of scale) at pos 90 / 313 / 5000. **Still compiles**: `cargo check --tests` on this branch built `attention.o` with nvcc and type-checked the FFI (2026-12-09). Never timed. Never called outside the test. |
| Branching Markov draft: chain A plus chain B started from the runner-up at a chosen step, continued greedily | `ds4_markov_tree`, `native/sample.cu`; `Runtime::markov_probe` (`src/runtime.rs`); commit `2256b4b` | Test `cuda_markov_tree_matches_host_chain_and_runner_up`. Used in production code only by `WW_TREE_PROBE=1` (runner-up at position 1). |
| Probe counter | `tree_probe` in `src/model.rs`, `WW_TREE_PROBE` | Counts rounds with `proposed > 0 && accepted == 0` and whether the runner-up was the target's token. Gated-out rounds (`proposed == 0`) are **not** counted. |
| Gated-step probe | `src/spec_probe.rs`, `WW_SPEC_PROBE=1` (added on `perf/spec-probe`, §7) | Counts exactly the rounds `WW_TREE_PROBE` misses: solo rounds the gate emptied, with top-1 / runner-up / top-4 hits, the gate score histogram and the decode time per step class. Boot-only, measurement sessions only. |
| Confidence gate and policy | `src/confidence.rs` (`Gate::evaluate`, `select`), `src/confidence_policy.rs` (`fixed`, `depth`, `ramp`, `survival`, `cap`) | Truncates the drafted chain after the Markov head; boot-only policy, production `fixed:0.4+survival:0.2/fixed:0.5+survival:0.2`. |
| Verify path | `step_batch` → `verify_proposals` (`src/model.rs`): longest matching prefix of the chain, target argmax commits | Chain only. Tentative rows are positions `pos..pos+batch` in the window ring; CSA2 compression pairs them by position (`finish_verify`). |
| Adaptive budget | `WW_ADAPTIVE_DRAFT_BUDGET` (`src/confidence.rs` cost curves) | Multi-session only, rejected (−3.2 % at C6); not used here. |

Measured context for the costs (study §1.4, C1 404k, r71): one verify row ~1.0 ms of a 23.03 ms step; a drafter
position ~0.1–0.15 ms; 8 consecutive draft rows touch 27.1 distinct experts per layer against 37.6 for 8 independent
tokens; owner attention + indexer 0.433 ms per row at 404k. No measurement exists at ~50k context; the live omp
observation was a 15 ms step at ~50k (BENCHMARKS.md, labelled as an observation).

What the design note listed as remaining, and still remains:

- CSA2 pair compression per path (tree nodes at one depth are not consecutive positions);
- per-node Engram n-gram gathers (each node's context is the committed tail plus its own ancestors);
- ancestor masks in the indexer and window;
- compaction of the accepted path's ring slots on commit;
- the acceptance walk over a tree.

One more, found now: production decode attention runs the grouped v2/v3 kernels (`WW_FAST_ATTN_V2` / `_V3`,
runtime flags, both `1` in production), not the per-session pipeline the tree variant was cut from in November.

## 2. Minimal integration

Scope: **solo steps only, depth ≤ 2, learned source only.** Everything else keeps today's chain.

1. **Trigger.** In `step_batch`, for a session whose round is `ProposalSource::Learned` on a step with one verifying
   session: draft the chain as today; if the gate keeps 0 positions and `WW_TREE_LOWCONF=1` and
   `score[0] < WW_TREE_LOWCONF_THRESHOLD`, switch this round to tree mode. Lookup rounds and multi-session steps are
   never trees (rows cost more there: study §3a, −6 to −8 % at C6).
2. **Draft.** Use `markov_probe` (already wired) for shape (2): the chain's position-1 token `a1` and the runner-up
   `b1`. Shape (2,1): `ds4_markov_tree` with the branch at step 0 gives `a1 a2` and `b1 b2`. Shape (2,2) needs a top-2
   finisher at depth 2 that does not exist; out of scope.
3. **Verify rows.** Anchor row `x0` plus the nodes, with ancestor masks over the tentative rows (siblings never see
   each other) and per-node positions (`a1`, `b1` both at `pos+1`). Committed history is visible to every node; the
   sparse indexer only sees committed keys, so it is unchanged.
4. **Accept.** `t1` = target argmax at `x0`. If `t1 == a1` (or `b1`), follow that node; at depth 2 compare its child
   with the target argmax at the node's row. Commit the path plus the target's token at its last node (the bonus).
5. **Commit.** Write the accepted node's KV into position `pos+1` (and `pos+2`) of the window ring; recompute the
   CSA2 pair and the Engram rows for the accepted path only (defer tentative-row compression to commit, as the
   design note suggests: the 128-row window already covers the tentative rows for attention); feed the drafter
   (`DraftState::observe`) the accepted rows' features only.
6. **Bookkeeping.** `DraftStats` gets a `tree` source line (`speculative source=tree rounds= proposed= accepted=`), so
   the app fixture's log parser and the bracket see it separately.

### Proposed flags (not added on this branch)

Implemented on `perf/tree-lowconf` as `WW_TREE_LOWCONF`, `WW_TREE_LOWCONF_WIDTH` (2–4), `WW_TREE_LOWCONF_DEPTH`
(1–2) and `WW_TREE_LOWCONF_MAX_CONF` (§8); the table below is the original proposal.

| Flag | Values | Runtime | Purpose |
|---|---|---|---|
| `WW_TREE_LOWCONF` | `0` (default) / `1` | yes (host policy, decided per step) | Turns the low-confidence tree on |
| `WW_TREE_LOWCONF_THRESHOLD` | number in [0, 1], default `0.4` | yes | Position-1 score below which a gated-out round becomes a tree |
| `WW_TREE_LOWCONF_SHAPE` | `2` (default) / `2,1` | yes | Tree shape |

Runtime-switchable so the whole A/B runs in warm bracket mode (`C T1:WW_TREE_LOWCONF=1 T2:...SHAPE=2,1 C`). The
tree kernels must be compiled in unconditionally (no capture-time choice), and `WW_DECODE_GRAPH` stays off as today.

## 3. Expected gain (estimate)

Model, per affected step (the gate kept 0 drafts, so today the step commits exactly 1 token):

- `p` = probability the drafter's top-1 at position 1 is the target token; `q` = probability the runner-up is,
  given the top-1 is not; the same `p` for a depth-2 child given its parent was right. Positions independent.
- `S` = step time, `r` = cost per extra verify row. Tokens per step = 1 + E[accepted].
- Chain k=1: E = p. Chain k=2: E = p + p². Tree (2): E = h with h = p + (1 − p) q. Tree (2,1): E = h (1 + p).
  Tree (2,2): E = h (1 + p + (1 − p) q).
- Speedup of the step = (1 + E) · S / (S + n r) − 1, with n draft rows (1, 2, 2, 4, 6).

Worked example, p = 0.25, q = 0.5: h = 0.25 + 0.75 × 0.5 = 0.625. Chain k=2: 0.25 + 0.0625 = 0.3125. Tree (2,1):
0.625 × 1.25 = 0.781. Tree (2,2): 0.625 × (1 + 0.25 + 0.375) = 1.016.

Step speedup at S = 15 ms (the ~50k observation) for row costs r = 0.75 / 1.5 ms (r unknown at 50k: the 404k value
is ~1.0 ms, sibling rows share fewer experts than chain rows, so the upper value is a pessimistic bound):

| p (gated-out position 1) | q | Chain k=1 | Chain k=2 | Tree (2) | Tree (2,1) | Tree (2,2) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.15 | 0.3 | +10 / +5 % | +7 / −2 % | +28 / +17 % | +22 / +5 % | +21 / −2 % |
| 0.15 | 0.5 | +10 / +5 % | +7 / −2 % | +43 / +31 % | +38 / +19 % | +47 / +19 % |
| 0.25 | 0.5 | +19 / +14 % | +19 / +9 % | +48 / +35 % | +48 / +27 % | +55 / +26 % |
| 0.4 | 0.5 | +33 / +27 % | +42 / +30 % | +55 / +42 % | +65 / +41 % | +68 / +37 % |
| 0.5 | 0.5 | +43 / +36 % | +59 / +46 % | +59 / +46 % | +77 / +52 % | +78 / +45 % |

Reading it:

- At the p the brief assumed (0.4–0.6) every option wins and the chain alone gets most of it. At the p the data
  suggest for gated-out positions (essay gate 0.5 → 0.3 at C6 landed ~0.25 per added proposal, ledger "Draft
  confidence gate at ~400k ×6 essays"; C1 code band 0.3–0.4 landed 0.16, study §3e), **the runner-up term `(1 − p) q`
  carries the gain**, and shape (2) is the most robust: 2 rows, no depth-2 bookkeeping.
- Per phase: gain = 1 / ((1 − f) + f / (1 + g)) − 1, with f the share of decode time in affected steps and g the step
  speedup. f = 0.5: g = 0.1 / 0.2 / 0.35 / 0.48 → **+4.8 / +9.1 / +14.9 / +19.4 %** (shape (2) at p = 0.15–0.25
  spans g = 0.17–0.48 in the table: +8 to +19 %). f is unknown (stage 0 measures it).
- Fixed costs are not in the model: the ancestor-masked attention variant (never timed), two extra `markov_parts`
  launches, the host walk and the commit compaction (tens of launches across 40 layers at C1, where host time is
  already ~0.6 ms per step, study §1.4). Each 0.5 ms of fixed cost is −3 % of a 15 ms step.
- **Compare with the free alternative first:** "chain k=1 forced" on the same steps (a `min:1` gate rule, §5 stage
  0b) needs no tree. It captures the `p` term; the tree adds only `(1 − p) q`. If p turns out ≥ 0.4, the chain may be
  enough.

### 3.1 The parity limit of the implementation (added with §8)

The implementation fires only when the anchor sits at an **odd** position (§8.1: a ratio-2 compressed pair must be
pooled from one branch's nodes), so only a share φ of the gated rounds become trees:

- **Fired share.** On a run of consecutive gated rounds the parity is not random: a fired round commits 1 + a tokens
  (a = 1 with probability h = p + (1 − p) q at depth 1), so the next anchor stays odd with probability h, and a
  skipped (even) round commits 1 token and makes the next anchor odd. The stationary share of odd anchors is
  **φ = 1 / (2 − h)** (h = 0.625 → φ = 0.727). Gated rounds scattered among drafted ones see random parity, φ = 0.5;
  the truth lies between and the bracket measures it (`fired_share`).
- **Model with the limit.** Per gated round 1 + φ h tokens for S + φ (n r + F), F = the fixed cost per tree round:
  g = (1 + φ h) S / (S + φ (n r + F)) − 1, phase gain G = 1 / ((1 − f) + f / (1 + g)) − 1.
- **Numbers, shape (2), p = 0.25, q = 0.5, S = 15 ms, f = 0.5:**

| r (ms/row) | F (ms) | φ = 1/(2 − h) | φ = 0.5 (random) | parity-free (φ = 1) |
|---:|---:|---:|---:|---:|
| 0.75 | 0.65 | +13.7 % | +10.1 % | +17.4 % |
| 0.75 | 1.25 | +12.4 % | +9.2 % | +15.7 % |
| 1.5 | 0.65 | +10.5 % | +7.8 % | +13.3 % |
| 1.5 | 1.25 | +9.3 % | +7.0 % | +11.7 % |

- **What +15 % needs** (φ = 1/(2 − h)): q ≥ 0.56 at p = 0.25 with the cheap row and fixed costs, q ≥ 0.75 with the
  expensive ones (p = 0.15: q ≥ 0.61 / 0.78; p = 0.4: q ≥ 0.45 / 0.68). The review's estimate with the c1-404k costs
  (§8.3) is +6–8 % at random parity and +9–12 % at the 73 % fired share, i.e. +15 % only if q ≥ 0.68 (p = 0.25) or
  p ≥ 0.52. **+15 % is therefore not a realistic bar for this implementation**; the bracket is a measurement bracket
  with a +8 % promotion bar (plan §3), and the even-position extension (§8.6) is valued from the measured p and q.

### 3.2 Measured (app baseline session B, 2026-12-09)

[Report](../../benchmarks/reports/app-baseline-20261209.md#p-q-and-gated-share-probe). App fixture v2, three tasks, C1,
`WW_SPEC_PROBE=1` on `white-whale:da0c298`, two repeat passes (identical counters) plus a first pass:

| | Measured | Assumed above |
|---|---|---|
| f (gated share of decode time) | **0.53 %** (0.74 % of solo steps; effort low 0.36 %, max 0.59 %) | ~50 % |
| p | 0.333 (per task 0.32–0.35; effort low 0.23, max 0.25) | 0.15–0.25 |
| q | 0.233 (0.18–0.38) | 0.48–0.50 |
| top-4 | 0.62 | — |
| S (gated step, probe removed) | 12.9 ms (all steps: 17.85 ms) | 15 ms |
| step gain g, tree (2) | +33 % @0.75 ms, +21 % @1.5 ms | +17–48 % |
| **phase gain G** | **+0.13 / +0.09 %** parity-free, **+0.10 / +0.07 %** parity-limited (§3.1, F = 0) | +8–19 % |

The per-step model holds (a gated step would gain ~+33 %), but on this fixture such steps are rare. The "thinking" is
mostly code drafted inside the reasoning, at 2.5 accepted drafts per drafted step. All gated steps score 0.1–0.4. A
+15 % phase gain needs f ≥ 52 % (70 % parity-limited) at the measured h, and f ≥ 29.5 % even for a perfect tree.
**Verdict: rejected on the app fixture.** The default-off implementation (§8) stays in the tree but needs no GPU
bracket. Do not build the even-position extension (§8.6). Caveat: the fixture's planning prose drafts at ~2.6 accepted
per step, against ~1.07 in the live omp session (BENCHMARKS.md, live probes), so it does not reproduce the live
low-acceptance regime. Reopen only if a production probe boot (`WW_SPEC_PROBE=1`) during a real agent session shows
f ≥ 30 %.

### 3.3 Measured on the planning set (session B2, 2026-12-10)

[Report](../../benchmarks/reports/app-planning-20261210.md#step-4-speed-acceptance-and-probe-c1). `--tasks planning`
(four design-reasoning tasks), C1, `WW_SPEC_PROBE=1` on `white-whale:da0c298`, greedy (two passes, identical counters)
and T = 1. Its prose requests reproduce the live regime (T = 1: 1.26 accepted per step at 136 tok/s; live ~1.07 at
~130).

| | T = 0 | T = 1 | Session B (default set, T = 0) |
|---|---|---|---|
| f (gated share of decode time) | **2.10 %** (2.72 % of solo steps; prose requests 1.97 %) | **2.17 %** (2.80 %; prose 2.40 %) | 0.53 % |
| p / q / top-4 | 0.311 / 0.206 / 0.60 | 0.219 / 0.165 / 0.47 | 0.333 / 0.233 / 0.62 |
| S (gated step, probe removed) | 12.98 ms (all steps 16.64 ms) | 12.87 ms | 12.9 ms |
| **G parity-free / parity-limited** @0.75 ms | +0.49 / **+0.32 %** | +0.37 / **+0.18 %** | +0.13 / +0.10 % |
| G @1.5 ms | +0.36 / +0.23 % | +0.25 / +0.12 % | +0.09 / +0.07 % |
| f needed for +8 % (parity-limited, 0.75 ms) | 44 % | 64 % | — |

The gated share is about 4× the default set's, but in the low-acceptance regime too, 97 % of solo steps still draft.
The loss is in drafted rounds with short accepted chains: at T = 1 they propose 2.55 and accept 1.26 on prose. Gated
rounds are not where it happens. **Verdict: rejected on the planning set as well.** The gate-lever replay on the same
set gives M +0.08 %, S −0.44 % and B −0.32 %, all killed. Neither bracket ran.

## 4. Identity

Claim: with a greedy target, tree verification commits **the same tokens** as chain verification.

- The target's token at every committed position is its argmax given the committed prefix. A draft only decides how
  many of those argmaxes are obtained in one step; the walk accepts a node only if it equals the target argmax at its
  parent, and the bonus is the target argmax at the last accepted node. Which candidates were verified changes the
  number of steps, never the committed sequence. This is the same argument that makes the gate, K and lookup arms
  exact (study §3: `verify_proposals` commits the target's argmax whatever was proposed).
- That holds **if the target's logits for a committed position do not depend on which other rows were in the batch**.
  Chain changes (gate, K) have been hash-identical in every bracket, which is evidence that today's verify kernels are
  row-count invariant. The tree adds three new ways to break it:
  1. the accepted node's attention runs through an ancestor-masked kernel, a different arithmetic from the chain's
     grouped v2/v3 kernels (the November kernel matches the oracle to a tolerance, not bit-exactly);
  2. the node sits in a different ring slot / row index until compaction;
  3. CSA2 pairs and Engram rows built per path instead of per position.
- So the gate is the hashes themselves: **app, c1 404k and 25k hashes identical with `WW_TREE_LOWCONF=1`**, plus a
  CPU/GPU unit test that a chain expressed as a tree (single path, chain mask) is bit-identical to the chain kernel.
  The path to that: express the mask inside the production v2/v3 kernels (a chain mask must reduce to today's
  causal rule) rather than calling the November variant.

## 5. Staged plan

| Stage | Work | Where | Exit |
|---|---|---|---|
| **0a. Measure** | One boot: production + `WW_CONFIDENCE_POLICY=none WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1 WW_TREE_PROBE=1`, run `app_build.py` (and the c1 404k phase for scale). With the gate off every round proposes, so the trace gives the true accepted length per round and its score curve, and the probe counts runner-up hits on every first-position miss. Timing is ignored (trace logging distorts it). Superseded for p, q and f by the `WW_SPEC_PROBE=1` boot (§7), which measures them on the production gate directly. | GPU, ~20 min, scheduled by whoever owns the GPUs | p and q for score[0] < 0.4, f for the app fixture |
| **0b. Free alternative** | `min:N` component for the policy grammar (keep at least N positions, then the other rules) and its replay in `confidence_replay.py`; replay "min:1" and "min:2" on the stage-0 trace | CPU (policy tests + `tests/confidence_policy_cases.json`) | Predicted app gain of a forced short chain |
| **1. Model** | Plug p, q, f and the measured 50k row cost (from the trace boot's step timing at C1, if usable) into §3; decide shape (2) vs (2,1) or stop | CPU | Predicted ≥ +15 % on app, else stop here |
| **2. Host side** | Tree layout, ancestor masks, acceptance walk and commit bookkeeping as pure functions; tests with a fake drafter (scripted top-2) and a fake target (scripted argmax): committed sequence equals the chain's for every scripted case; mask bits; ring compaction indices; `DraftStats` tree line | CPU unit tests (`src/model.rs` tests, no GPU) | All pass |
| **3. Kernels** | Ancestor mask inside the production grouped attention (chain mask ≡ today, bit-exact), per-node Engram gather, CSA2 commit-time compression; GPU unit tests incl. chain-as-tree bit-exactness | GPU unit tests (`WW_TEST_DEVICE`) | Bit-exact chain-as-tree; oracle match for trees |
| **4. A/B** | Warm bracket `C T2:WW_TREE_LOWCONF=1 T21:WW_TREE_LOWCONF=1,WW_TREE_LOWCONF_SHAPE=2,1 C` (`SHAPE` value `2,1` continues the previous flag in the arm grammar), `PHASES=c1,25k,app` (+`c6` once) | GPU, warm, ~30 min | Go/no-go below |

**GPU go/no-go:** app fixture **+15 % or better** against both neighbouring controls, with identical hashes on app,
c1 404k and 25k, and c1 404k / 25k flat within the control spread. Anything less stays default-off with its record.

## 6. Unknowns, explicitly

- p and q on gated-out steps (stage 0a); the probe's 48–50 % runner-up rate was measured on proposed rounds (ledger
  "Tree speculation, upside probe"), and the essay first-rejection rate there (18.8 %) is for proposed rounds too.
- f, the share of decode time on such steps in app-building text (stage 0a, via the trace on the fixture).
- The row cost at ~50k context, for sibling rows (different tokens at the same position route to more distinct
  experts than chain rows).
- The fixed cost of an ancestor-masked grouped kernel and of commit compaction; the November kernel was never timed.
- Whether the drafter's 128-position window, not its ranking, is what loses reasoning text; if so, both p and q stay
  low and the tree cannot help (then the remaining lever is a drafter tuned on reasoning text, round item 5).
- Interaction with lookup rounds: none by design (trees only replace gated-out learned rounds).

## 7. How to measure p and q (`WW_SPEC_PROBE=1`)

Added on branch `perf/spec-probe` (CPU only; nothing was run on a GPU). The probe replaces the stage 0a trace boot
for p, q and f; it reads only, so the app hashes must stay identical.

**What it does.** On a decode step with exactly one verifying session whose learned round the confidence gate cut
to zero drafts (the step commits exactly the target's token), the drafter's first-position Markov-biased logits are
computed once more by `Runtime::markov_row` (`ds4_markov_row`, `native/sample.cu`: the same table reads, `fmaf` order
and warp reduction as `markov_parts`, so its argmax is the chain's first token; GPU test
`cuda_markov_row_top1_is_the_chain_head`). The row is read back and the host takes the top-4 (ties to the smaller
id, as the Markov selection) and the log-sum-exp. After verification the step is classified against the committed
token. Every solo step is also classed `drafted` (at least one learned or lookup draft verified) or `other` (no
draft attempted), and its decode wall time (draft through commit, `step_batch`) is added to its class.

**Cost (not measured; the probe is for measurement sessions only).** Per gated step: one extra kernel (one pass
over the 129,280 × 256 BF16 Markov head, the same work as one `markov` position, tens of µs), a synchronous
517 KB device-to-host copy and a host scan of 129,280 floats with `exp` (together ~0.1–0.3 ms expected). Drafted and
other steps pay nothing; multi-session steps are untouched. The confidence curve of solo rounds is kept for the
first score (`WW_CONFIDENCE_TRACE`'s read-back, no extra copy). The probe's own time (kernel, copy and host scan) is
counted in `probe_ms` and is inside `gated_time_ms`; the tools subtract it from the gated time and the gated step time. Decode tok/s of a probe
session is therefore not a production number. Non-finite entries of the row (a NaN logit, which the device
`markov_parts` selection maps to block id −1) are skipped by the host scan: such a step ranks only the finite
candidates.

**Counters.** `/metrics` `spec_probe` (cumulative, warm-up dropped): `steps_gated`, `steps_drafted`, `steps_other`,
`drafted_proposed`, `drafted_accepted`, `gated_top1_hit`, `gated_top2_hit` (the runner-up exactly),
`gated_top4_hit` (any of the top 4, includes the two before), `gated_time_ms`, `drafted_time_ms`, `other_time_ms`,
`probe_ms`, `confidence_hist[10]` (gated steps by the gate's first-position score, buckets of 0.1),
`confidence_top1_hit[10]` (top-1 hits per bucket, for the trigger threshold) and `committed_prob_sum` (the
drafter's probability of the committed token). Per request: the `speculative source=learned` line ends in
` probe gated=G top1=A top2=B top4=C`, and a `spec-probe steps=… p=… q=… gated_step_share=… gated_time_share=…`
line follows.

**Session.** The flag is boot-only (not in the `/admin/flags` switchable list), so it goes into the session boot
env; the warm bracket's single control arm then runs with the probe on:

```bash
BOOT_ENV="WW_SPEC_PROBE=1" PHASES=app,c1 WW_IMAGE=white-whale:<sha of a main with the probe> STOP_PRODUCTION=1 \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C
# standalone on a probe boot (C1, per task numbers from /metrics deltas):
python3 tools/app_build.py --log-cmd 'docker logs -t --since {since} white-whale-bench' > app-probe.jsonl
```

`bracket.txt` then has a `spec probe C` block: overall and per task, the gated share of solo steps and of decode
time, p, q, top-4, the gated step ms (probe removed) and the modelled phase gain below; `summary.json` has the raw
counters under `phases.app.probe` / `probe_rates` / `probe_tasks`. Identity: the app hashes must match the
session's own prime-app pass (the fixture has no frozen reference yet; the probe never changes outputs). Before the
session, check that the image has the probe: `/metrics` must carry a `spec_probe` block (an older image ignores the
unknown flag silently); `app_build.py --require-probe` fails with "engine has no spec_probe counters" otherwise.

**Formulas** (`tools/app_build.py` `probe_rates`, `tree_gain`):

- p = `gated_top1_hit / steps_gated`; q = `gated_top2_hit / (steps_gated − gated_top1_hit)`;
- f = (`gated_time_ms` − `probe_ms`) / (`gated_time_ms` + `drafted_time_ms` + `other_time_ms` − `probe_ms`);
- S = (`gated_time_ms` − `probe_ms`) / `steps_gated` (the gated step time without the probe);
- tree (2): h = p + (1 − p) q, step gain g = (1 + h) S / (S + 2 r) − 1, phase gain
  G = 1 / ((1 − f) + f / (1 + g)) − 1, evaluated at r = 0.75 and 1.5 ms per extra row (§3; r at ~50k context is
  still unknown, so both are printed).

**Decision rule (unchanged from §3/§5).** Go to stage 2 only if the modelled phase gain G is at least **+15 %** at the
measured p, q, f and S (the report prints `GO` when the more favourable row cost reaches it; quote both, and subtract
~3 points per 0.5 ms of expected fixed cost per gated step). Worked example: p = 0.2, q = 0.5, f = 0.5, S = 15 ms,
r = 0.75 ms: h = 0.6, g = 1.6 × 15 / 16.5 − 1 = +45.5 %, G = 1 / (0.5 + 0.5 / 1.455) − 1 = +18.5 % (go before fixed
costs); at r = 1.5 ms, g = +33.3 %, G = +14.3 % (no-go). If p alone is high (≥ 0.4), check the free `min:1` chain
(stage 0b) first.

**Measured (2026-12-09, session B).** The probe ran as designed (0.47 ms per gated step). Results were: p = 0.333, q = 0.233,
f = 0.53 %, S = 12.9 ms, and a modelled G of +0.13 % (parity-free) or +0.10 % (parity-limited). The verdict is no-go
(§3.2). Note: before this session the harness did not pass `WW_SPEC_PROBE` / `WW_CONFIDENCE_TRACE` to the container
(`gen_override.py` `EXTRA`). That is fixed now, and `--require-probe` caught it.

## 8. Implementation (`WW_TREE_LOWCONF`, branch `perf/tree-lowconf`)

CPU only (no GPU, container or `:8001` was touched): both feature sets build and pass, the GPU tests are written
and ignored. Status stays **open** until the GPU identity tests and the bracket
([plan](../../benchmarks/harness/plans/tree-lowconf-bracket.md)) have run.

### 8.1 Design assumptions (read these first)

- **Trigger.** A decode step with exactly one decoding session, a learned round, and an empty proposal after the
  confidence gate (`propose_many`'s single-request paths, `tree_lowconf` in `src/draft.rs`). Optional
  `WW_TREE_LOWCONF_MAX_CONF`: the gate's first score must be below it (unset = the gate's own decision; the gate's curve
  is kept on solo rounds while the tree is on, as the probe does, `src/confidence.rs`).
- **Decided before the gate, shared with the min chain** (`WW_GATE_MIN_CHAIN`, merged from `perf/gate-levers`).
  Everything but the gate's own outcome is decided first (`spec_tree::plan`: tree on, solo, the session's attention
  state ready, `width × depth` fits, `tree_decode_eligible` at the anchor position incl. parity) and handed to the gate
  (`Gate::with_tree`); the gate's lever hook (`gated_action`) gives an emptied round to the tree exactly when the tree
  takes it (eligible and the first score passes the bound) and the min chain to every other emptied round (an even
  position, a busy state, a score above the bound). If drafting the tree then fails (no runner-up, a CUDA error), the
  round falls back to the min chain. Tree rounds go through the same post-verify bookkeeping as chain rounds
  (`levers.verified` with the walk's accepted count, `take_forced`, the trace's lever fields), so `WW_DRAFT_SKIP`'s
  state sees them. `width × depth` must fit the
  round's learned draft width (`WW_SPEC_K_SOLO` = 9 in production), so every row bound sized at boot from the draft
  width (hop-fusion landings, warm-up shapes) covers the tree. Lookup rounds and multi-session steps are never trees.
- **Candidates** (same drafter logits, no extra drafter forward): width 2 = `ds4_markov_tree` branching at step 0 (chain
  A = the Markov chain the gate cut, chain B = the runner-up continued greedily; `Runtime::markov_branches`,
  `src/runtime.rs:3121`); width 3–4 = the top-k of `markov_row` (the probe's row, `spec_probe::Candidates`, same tie
  rule), children by `markov_into` on logits row 1 with the candidate as the previous token (`markov_children`,
  `src/runtime.rs:3160`). Branch 0 is therefore the chain's own first draft.
- **Row layout and mask representation.** `[anchor x0, branch 0 nodes, branch 1 nodes, ...]`, each branch a chain of
  `depth` rows (`spec_tree::Layout`, `src/spec_tree.rs`). Every row is described by two integers: its **level** (offset
  of its position from `pos`; the anchor 0, a node 1..depth) and its **shift** (physical row − level = `k × depth` for
  branch k). The row's tentative ancestors at levels `1..=level` are the rows `level' + shift`; the ancestor bitmask
  (`Layout::ancestor_mask`) is implied and only used by the tests. Branch 0 and the anchor have shift 0, i.e. they are
  exactly today's chain rows (`chain_mask(r)` = the one-branch tree's mask = the old implicit causal rule, CPU test).
  Hence the minimal kernel change: the window gather takes the shift from the unused `FastTok::pad` field.
- **Which kernels changed.**
  - `native/attention.cu:295` `window_row_tree`: for a window position after the anchor, read `current` at
    `position − pos + shift`; shift 0 returns `window_row`'s pointer, so a chain reads the same bytes as before.
  - `native/attention_fast.cuh:260` (`fast_keys_g`, grouped v1) and `native/attention_fast_v2.cuh:115`, `:172`
    (`fast_keys_g2`, used by v2 and v3): the window-row address goes through `window_row_tree(.., d.pad)`. Nothing else
    in qk / softmax / pv changes: the row's columns are its level's (`tile` = level), validity is the chain rule at
    that level. These two kernels' SASS changes (one extra select on an address); the arithmetic does not.
  - New, tree-only: `ds4_attn_tree_copy` (`native/attention.cu:578`, a stream-ordered D2D copy) and
    `tree_remap_picks` / `ds4_attn_tree_remap_picks` (`:586`, `:593`).
  - Unchanged and still reused as they are: the index scorers and top-k (`device_select`, split into a raw-pointer
    `device_select_ptr`, `src/attention.rs:2939`, same launches), the compressor pooling, the window ring writes,
    every dense/MoE kernel. The November tree kernel (`ds4_attn_sparse_fast_tree`, tolerance-only) is **not** used.
- **Positions.** RoPE at the row's level everywhere a block's rows are rotated: the grouped rotation table
  (`forward_group`, `src/attention.rs:3620`, `row_position`), the per-span table (`device_freqs`, `:1674`, cached under
  a marker no chain block can hit), and the compressed rows a node completes (`append_resident_at`, `:2051`; ratio 1 at
  `:1857`, ratio-2 pairs at `:2010`).
- **Index selection (the sparse top-k).** `select_tree` (`src/attention.rs:2486`) selects group by group with today's
  kernels: group 0 = anchor + branch 0 (`pos`, 1 + depth rows: physically a chain), group k = branch k's nodes at
  `pos + 1` (depth rows: the shape of a step anchored at that candidate). Compressed indices are logical in the kernels,
  so while branch k is selected the logical indices its nodes complete (`Layout::compressed_rows`) hold branch k's index
  keys (copied from their physical rows; branch 0's saved once per layer and restored after the last group), and
  branch k's picks of those indices are rewritten to the physical rows (`tree_remap_picks`) so the attention gather
  reads the branch's own compressed values. Order of picks is kept (tentative rows sort after all committed rows in both
  numberings), the candidate blocks of layer 20 are written per group, and the batched selection
  (`WW_INDEX_SELECT_BATCH`) is bypassed for tree steps (one immediate `device_select` per group).
- **Compressed pairs (ratio 2, layers 2–19).** A pair must be pooled from one branch's nodes. With the anchor at an
  **odd** position, a depth-1 node starts a pair (nothing completes) and depth-2 nodes complete the pair of their own
  branch (the layout keeps parity: shift `2k`); at an even position the first node would pair with the anchor, so the
  round is not a tree (`Skip::Parity`, counted). Physical pairs that straddle two branches (depth 1, odd shift) are
  never visible to any row (they complete at a physical position past every row's level) and are truncated on commit.
- **Engram.** Each row's n-gram is its own path (`Engram::gather_tree`, `src/engram.rs:284`, called at
  `src/batch.rs:352`, `:957`): levels above the anchor come from the row's branch, the anchor and earlier from history.
- **Where trees run.** `tree_decode_eligible` (`src/attention.rs:2812`): grouped attention + rotations + window writes,
  tensor-core cores, GPU index selection, GPU compression with device pairs; never with `WW_DECODE_TP`, `WW_CP_INDEX` or
  `WW_DECODE_GRAPH` (tree states are also excluded from `graph_eligible` and the TP path); anchor position ≥ 1,057 (more
  than `TOP` + 16 rows in every source, so every group is in the long-context selection regime) and odd. Otherwise the
  round stays single-row (`skipped_*`).

### 8.2 Commit, and the discard of the losing branches

`spec_tree::walk` (`src/spec_tree.rs`): the target's token at the anchor is always committed; if it equals candidate k,
branch k is verified exactly as `verify_proposals` verifies a chain (its child against the target's token at the
candidate's row; an EOS target token is never accepted); the bonus is the target's token at the last accepted node.
`finish_verify_tree` (`src/attention.rs:1329`):

- root miss, or branch 0: the committed rows are already at the chain's rows: plain `finish_verify(committed)`;
- branch k ≥ 1 with `a` accepted nodes: first `compact_tree_branch` (`:1358`) moves branch k's rows to positions
  `pos + 1 .. pos + a`: the window-ring slots of all 40 layers (one `window_rows` launch per device with (dst, src)
  slot pairs; ring epochs bumped for the TP mirror), the compressed rows its nodes completed (index keys and values on
  the writer device, `Rows::move_row`, `:798`, which invalidates the TP mirror / CP rows / other devices' copies from the
  rewritten row), and the unpaired compressor row is picked through the layout (`PendingRow.row` = the branch's node);
  then the ordinary rollback discards **every** other tentative row: window `next_pos = pos + committed`, compressed
  sources truncated to `next / ratio` rows, picks / blocks / width cleared. Stale ring slots past `next` are never read
  (positions ≥ the next anchor come from the next block's `current`, and those slots are rewritten when their position
  is committed).
- The drafter observes only the committed rows (anchor + the accepted nodes, compacted into one feature buffer when
  the branch is not branch 0); the session's ids get the accepted path's tokens.

### 8.3 Host bookkeeping cost (estimate) and the interaction with the other schedulers

Per tree round, beyond the extra verify rows (`width × depth`): candidates ≈ 0.03–0.05 ms at width 2 (≈ 0.1–0.3 ms at
width 3–4: the 517 KB row read-back), one extra index-selection pass per extra branch at each of the 8 index layers
(≈ 0.4–0.6 ms of GPU time at width 2 at ~50k), ≈ 20–30 small copy / remap launches (≈ 0.1 ms), and on a later-branch
win ≈ 0.05 ms of commit moves; rotary tables, the per-path Engram n-grams and the walk are < 0.03 ms. Two selection
costs grow with the context and were missing from the first estimate:

- the **anchor group** (anchor + branch 0) leaves the batched radix selection (`WW_INDEX_SELECT_BATCH` /
  `_RADIX`, which a gated step's single row uses) for the unbatched `device_select` (sampled multi-row path);
- a **depth-1 branch** is a 1-row selection, so it loses the multi-row score mode 5's shared key tiles (one pass over
  the keys for all rows of a call, widths ≥ 16,384): every extra branch re-reads the keys, **≈ 0.6 ms per extra branch
  at c1 404k**.

Total ≈ **0.5–0.8 ms** for (2) at ~50k, but ≈ 1.2–1.5 ms at 404k; 0.7–1.0 / ~1.5 for (2,1); 1.0–1.7 / ~2.5 for width 3:
−3 to −5 points of the affected step's gain at ~15 ms (§3: −3 % per 0.5 ms), more at 404k. **The "c1 404k flat" guard
is at risk**: c1 has gated rounds too, and there a tree round pays the 404k selection cost for the same hit rates. The
bracket plan's §5 has the table.

- **`WW_SPEC_K_SOLO`**: unchanged; the drafter drafts its solo width as before, the tree only reads logits rows 0–1 of
  that forward, and fires only when `width × depth ≤` that width.
- **Adaptive budget** (`WW_ADAPTIVE_DRAFT_BUDGET`, multi-session only): untouched; a tree never fires with two or more
  decoding sessions, and solo steps are not observed by its cost profile.
- **Confidence gate**: decides as before; a tree round counts as a learned round with 0 proposed / 0 accepted in the
  `speculative source=learned` line (what the gated round it replaces counted), plus the tree suffix.
- **`WW_SPEC_PROBE`** (if both are on): the gated step is classified against the root token (the one a gated step
  commits), so p and q stay comparable.

### 8.4 Identity argument, and where it could break

The committed sequence is greedy decoding's if every row's logits are independent of the other rows of its batch:
the root's argmax is the gated step's, and every accepted node's row computes what the same token would compute as a
chain row / the next anchor (same window columns and keys via the shift, same positions, same per-path n-grams, the
branch's own compressed keys and values). This is the same assumption chain speculation rests on (chain gate / K
changes have been hash-identical in every bracket), plus three new places:

1. **The window gather with a shift**: exact by construction (an address), and tested bit for bit against the
   untouched per-session kernel on per-path chain buffers, for v1, v2 and v3 (GPU test below).
2. **Group-wise index selection**: the branch's rows are selected in a separate `device_select` call with 1–2 rows
   (depth 1–2) instead of inside one call of 1 + width × depth rows, and outside the batched selection. Exact only if
   the selection is row-count and path invariant: `index_score_mode(.., rows, ..)` picks the scorer by row count, and
   in production (`WW_INDEX_SELECT_BATCH=1`, `_RADIX=1`) every chain row is selected by the batched radix select
   (`index_batch`) while the tree's groups take the unbatched `device_select` (the sampled path for 2+ rows,
   `rank_positions` + `DeviceTopK` for 1 row). All are exact top-k (ties to the earlier position) over the same scores,
   so they agree **if the scores are bit-equal across modes and the batched / unbatched selections agree** (exact by the
   index-select-batch note; its GPU identity tests are the evidence). The chain relies on the score-mode part already
   (a gated step scores 1 row, a drafted one 2–10); the unbatched path is new for production decode rows.
3. **Row-count-dependent dense / MoE arithmetic**: the tree adds rows to a step (3–9 instead of 1), the same range
   chain verification uses at C1 (2–10 rows). The r76 lesson (an 8 MiB cuBLAS workspace changed outputs through
   algorithm selection by row count) is the risk class: anything whose algorithm, tiling or split-K depends on the
   batch's M changes a row's bits. The tree stays inside the row counts and paths the chain exercises (verification
   MX tiles up to 48 rows, v3 below 16 rows falls back to v2, both bit-identical by their notes), so it opens no new
   path; it does not make an existing row-count dependence safe. The gate is therefore the hashes: the end-to-end GPU
   test (control / 2×1 / 2×2 / 3×1 / control on one model must commit the same tokens) and the bracket's identity gate
   on app, c1 404k, 25k and needle.

Not exact, by design and harmless for identity: the drafter observes the committed rows in one call instead of two
(drafter state only changes proposals, never commits).

### 8.5 Tests

CPU (`cargo test --release`, both feature sets): `spec_tree` 9 tests (layout rows / levels / shifts for every width ×
depth; bad shapes; **chain mask = one-branch tree = the old implicit mask**; sibling isolation of every ancestor mask;
compressed-row maps and the parity rule; every walk outcome: root miss, root hit candidate 1 / 2 / 3, child hit / miss,
EOS at the root and at a child, draw order; **identity on a fake engine: tree on vs off commit the same tokens over
1,000 random steps** (gated, drafted and ineligible steps mixed, the committed text equals the greedy reference);
counters, suffix and merge; parsers and runtime-cell precedence); runtime flags (accepted values, encodings, a test that
the process store's adoption reaches `spec_tree::config` flag by flag and a reset restores it, the registry tests);
`model` (the speculative-line tree suffix); `attention` (the commit plan applied to host models of the ring and both
compressed sources for every shape, winning branch and accepted count: winner moved, losers truncated, the unpaired
ratio-2 row picked through the layout; `move_row`'s bounds; the position predicate's floor and parity; `SOURCE_RATIOS`
= the ratios of `source`); composition with the gate levers (`spec_tree::plan`; the min chain yields only to a tree
that fires and keeps parity-skipped / above-bound rounds; tree rounds drive `WW_DRAFT_SKIP`'s state and never count as
forced); Python (`tests/test_app_build.py`: tree deltas, flat form, sums, rates, bracket lines, app phase).

GPU, `#[ignore]` with a reason (commands in the header of `tools/test_gpu.sh`, docs/testing.md):
`cuda_tree_attention_matches_the_chain_layout_and_the_masked_mean` (expectation: **bit-identical** to the per-path
chain kernel for every row and version; head 0 within 0.004 of the host mean over the explicitly masked keys),
`cuda_tree_copy_and_pick_remap` (exact), `cuda_tree_lowconf_candidates_follow_the_markov_chain` (exact ids),
`cuda_e2e_tree_lowconf_identity` (a ~2k and a ~34k-token request, the long one through score mode 5 and the layer
24–36 filtered selection: identical tokens, identical target attention snapshot and drafter snapshot after the last
token, every tree arm fires with a later branch winning, i.e. the commit moves and the key swap ran, 2×2 with child
hits).

### 8.6 Limits and what remains

- **Odd positions only** (§3.1): 27–50 % of the gated solo rounds are skipped (`skipped_parity`; such a round takes the
  min chain when `WW_GATE_MIN_CHAIN` is on).
- **Follow-up design: even positions.** At an even anchor a depth-1 node completes the ratio-2 pair (anchor, node).
  Per extra branch k ≥ 1 and ratio-2 source (owners 2, 8, 14): pool one more pair with the existing device pooling
  kernel (`ds4_attn_pool_pairs_split`, the anchor's compressor row as the carry, branch k's first node as the row) and
  append it as an extra compressed row past the block's rows; `Layout::compressed_rows` maps branch k's logical index
  `pos / 2` to it; `select_tree`'s key swap, the pick remap and `compact_tree_branch` then work unchanged (they move
  through the map). Cost: W − 1 extra pool + norm + `indexer.wk` launches at three layers (≈ 0.1 ms). Value: φ → 1,
  i.e. the parity-free column of §3.1 at the measured p, q, r and F; build it only if that column clears the bar.
- **GPU session**: run the GPU tests (identity first), then the measurement bracket
  ([plan](../../benchmarks/harness/plans/tree-lowconf-bracket.md): C / T21 / T22 / T31 / C on app + c1 + 25k + needle,
  two reversed sessions; promote at app ≥ +8 % against both neighbouring controls with c1 / 25k / needle flat and every
  hash identical). Record the fired share, the cost per tree round (tree vs gated step time at equal context), the hit
  rates and the realised and parity-free modelled gains next to §3.1 and §8.3.
