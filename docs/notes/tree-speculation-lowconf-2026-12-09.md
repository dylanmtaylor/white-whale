<!-- status: open
conclusion: Plan: branch the first draft position (top-2) only on solo steps the confidence gate empties; estimated +8–19 % on reasoning-heavy C1 text before fixed costs, if the unknowns hold; stage 0 is a trace + probe boot on the app fixture.
link: ../../benchmarks/experiment-ledger.md#open-items-2026-12-09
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

