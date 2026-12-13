<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/burst-order (f0fbc826, on main ed7ccbd6). (a) The step-extent rule (WW_PREFIX_SHARE_EXTENT=step) is sufficient for restored = cold under every current schedule modifier: the steps below a non-chunk step end X are a function of X and the tokens below X, so no HIGH gap. Coverage gap: the split-sensitive simulation never runs a turn clip. M1, fixed on review/burst-order-fixes (a7b51859, not compiled): under WW_PREFIX_EVICT=burst a leader's own checkpoint at a follower's extent can be kept out of RAM, and the follower then loses the dedup. Other findings are policy trade-offs and plan additions. First GPU check: plan §1 plus a cold reference for a follower prompt.
link: burst-ttft-and-share-extents-2026-12-13.md
-->
# Review: burst order, burst-aware eviction, share extents (2026-12-13)

Independent review of `origin/feature/burst-order` (`f0fbc826`, one commit on `origin/main` `ed7ccbd6`). Design: the
[note](burst-ttft-and-share-extents-2026-12-13.md) §1–7. Plan:
[burst-order-bracket.md](../../benchmarks/harness/plans/burst-order-bracket.md). CPU only. No build was possible:
a vLLM container held both GPUs for the whole review.

**Verdict: MERGE-with-fixes.**

- Merge `review/burst-order-fixes` (`a7b51859`: M1 plus a test, 22 code lines). It is **not compiled**. Run the
  plan's §0 `cargo test` on it first.
- Before any `WW_PREFIX_SHARE_EXTENT=step` promotion, add a clip-aware simulation (finding A2).
- Add the plan items in §5.

## Findings, ranked

| # | Sev | Where | Finding |
|---|---|---|---|
| M1 | Medium (fixed) | `src/prefix.rs` `remember` (kept-out branch); `Model::share_pass` | Under `burst`, a durable newcomer shallower than every evictable entry of the open burst stays out of RAM. A leader's **own** checkpoint at a follower's shared extent (`last_compute`, a pow2 point, `last_prefix`) is a durable store (only inserted share points are RAM-only). Followers restore only what RAM publishes. Failing scenario: main agents' deep entries fill the 6 GiB tier inside one burst, then two sub-agents with the same ~30k prefix arrive. The leader's 12k/24k stores are kept out, the followers wait for 24,576, and they then restore nothing. With `WW_PREFIX_STORE_ASYNC=1` they can also plan `Restore` on the in-flight key, read neither RAM nor the not-yet-written file, and prefill from 0 (`Ok(false)`). Fix: `share_pass` records the keys followers wait for or restore this step (`evict::set_awaited`), and `remember` never keeps those out. |
| A2 | Low (coverage) | `src/prefix_share_tests.rs` `Engine` | The split-sensitive simulation runs no clips: `admit` uses `share_step_ends(len, chunk, &[])`, `compute` stops only at `points`, and `valid` passes `&[]`. The clip half of the rule (and a leader **storing at its own clip**, a new kind of tier entry) is only covered by the synthetic `shared_extent` / `share_valid_at` tests. Add `clips` to `Sim` (`next_stop` in `compute`) and two runs: a common clip with diverging `last_prefix` keys (expect a restore at the clip, `assert_cold`), and a clip only the leader has (expect 24,576). |
| B1 | Low (doc) | `prefix_evict.rs` header, note §7 | "A copy elsewhere": `save()` passes `durable=true` even without a disk tier (`dir` None, `WW_PREFIX_DISK_MIB=0`), for an entry over `disk_limit`, and while the background persist is still running. Without a disk tier the entry is simply dropped. That is consistent with "shallowest first" (the newcomer is the shallowest), but the text is wrong. The existing test `burst_eviction_orders_earlier_bursts_newcomers_and_pins` asserts a kept-out entry on a disk-less tier. Reword to "the newcomer is the shallowest: it is the victim". |
| B2 | Low (policy) | `burst_victim` | Inside one open burst the order is depth only, never age. A burst lasts until no prompt prefills (at most 300 s), so under continuous six-agent load it spans several turns. Agent A's superseded deep `last_prefix` from its previous turn then outlives agent B's fresh, shallower `last_prefix`, which is kept out (B's next turn restores from disk). The agents probe is the guard (plan gate: max ≤ 1.3 × C). |
| B3 | Low (policy) | `tag`, `store_own` | Own-output KV images (off in production) and idle replay stores (`WW_IDLE_OWN_OUTPUT=1`, RAM-only, tagged outside any burst) are in the "earlier" class. In the next burst they go before **any** current-burst entry, even a 12k pow2 point that has a disk copy. LRU drops them in the same order (they are older), so this is no regression. It is a missed protection, though: replay snapshots exist only in RAM. |
| D1 | Low (policy) | `prefix_share::plan` masked restart | The restart applies whatever the follower is. A follower with few tokens left (`arrival:short=T`) whose long leader is masked by an earlier long arrival now waits for that arrival's whole prefill. Before the change it fell back after 2 s and took the short bypass. This needs a follower shorter than T, positioned behind a longer leader with a deeper prefix, so it is rare. Refinement: restart only when the follower would itself have been passed over by the step's selection. |
| C1 | Info | `runtime_flags::prompt_order_refusal` | The refusal set is complete for today's readers. The defaults that follow the boot order are `WW_HEAD_PARALLEL_MIXED` (merged view) and `WW_PREFIX_PENDING_PIN` (boot-only). `short=` with `WW_PROMPT_LANES=2` is the boot's `check_lanes`. `prompt_lanes::refusals` does not involve the order. The rule is conservative: it also refuses `arrival:short=A` → `arrival:short=B` unless both flags are set explicitly, which is harmless. |

## (a) Identity of `WW_PREFIX_SHARE_EXTENT=step`

The claim is that the rule gives restored = cold. It holds under every current modifier. The argument does **not**
reuse the turn-steps plan-equality comparison. It compares step-end positions and keys only, and that is enough,
because:

- **The schedule below a non-chunk step end X is a function of X and `ids[..X]`.** X is a clip or a `last_prefix`.
  Both are at or above the prompt's `last_compute`, and `last_prefix ≥ last_compute` because `chunk` is a multiple
  of 64. So every prompt with a step end at X has `last_compute = floor(X / chunk) · chunk`, and therefore the same
  pow2 checkpoints and chunk steps below it.
- **Clips are prefix-stable.** A clip c below X depends on a token `j ≤ c + 62 < X`, and the greedy gap starts at
  `last_compute`. The only other store points above `last_compute` are `last_prefix` and the end-clip stores, which
  are clips. Condition 3 (equal step ends in order) is therefore implied for any producer of key X. The planner
  checks it explicitly anyway.
- **The `plan_step` fields for each step below X are equal.**
  - `n` and `horizon` (the next stop) follow from the step ends.
  - `last` is false on both sides.
  - `observe` depends on `horizon` and `rule.draft`.
  - `skip_decoder` and `skip_replay` depend on `horizon` and `decoder_restore_pending`. Both are state-neutral by
    design (`can_defer_decoder`: the decoder ring at the next stop is complete either way). The same holds when the
    leader itself was restored or has no drafter (`limit ≤ 2`).
  - `clip` is a timing label.
- **Head-parallel spans are bit-exact with the gathered path** (`prompt_order.rs` header, `attention.rs` gate), in
  any interleaving.
- **Inserting X into the leader's points changes no step.** X is already a step end (its own checkpoint or clip), so
  `next_stop` is unchanged.
- **New tier entry.** A leader that stores at its own clip X writes, under key X, the canonical state for that key,
  by the first bullet. An identical re-send whose `last_prefix` is X may later read it.
- **Pre-existing caveats, not new.**
  - The DSpark window after the restore comes from the leader's sidecar at X (a short tail observes fewer than 128
    rows). A missing sidecar means a fresh window. That changes only speed under `WW_SPEC_ACCEPT=exact`, as at
    admission.
  - `set_prompt_full_path(prompt_len − reused)` is the leader's path. It is production-inert because
    `WW_FULL_TAIL_ROWS` is the maximum context.

## (b) Burst eviction

- **Membership.** An entry restored or read in a later burst is re-tagged into that burst at its position, so a hot
  entry joins the burst that uses it (intended). Entries of earlier bursts go first, in LRU order, before any
  current-burst entry. That is the LRU order for them too, so there is no regression against `oldest`. The
  trade-offs are B2 and B3.
- **Kept out vs restore latency.** A kept-out entry costs a disk restore when it is needed: about 1 s at 400k and
  less at shallower depths, since by construction it is the burst's shallowest. The plan's gate "wave 1 restores
  RAM/disk, X2 disk ≤ C" catches this. M1 was the case where being kept out lost the share, not just time.
- **Pins and own output.**
  - Share pins and pending pins are never victims (`pinned`).
  - Share points are RAM-only and always inserted.
  - Idle replays run with no burst open, so they cannot evict a burst's checkpoints (LRU there).
  - A replay store that lands after a new burst opened keeps its earlier tag (class "earlier").
- **Timer.** A burst closes at the end of the first step with no prompt prefilling, so an idle gap holds no open
  burst. The 300 s limit is checked only at steps and admissions. One edge: an admission that errors after
  `burst_admit`, with no other session, leaves the burst open until the next admission. It is harmless (the next
  admission reuses or rolls it).
- **Cost.**
  - `burst_victim` is O(RAM entries) per eviction (tens of entries).
  - `bump` takes an uncontended mutex per store, lookup and eviction.
  - `prune_tags` is amortised.
  - A tag set at `needs_encode` can be pruned before an async store lands. The entry then counts as "earlier",
    which is harmless.

## (c) Runtime `WW_PROMPT_ORDER`

- `plan_step` depends only on per-session state (`pos`, `prompt_len`, next stop, the drafter, the restore flag) and
  boot-global rules. The order changes which sessions run in a step, never the steps of a prompt. A flip is
  therefore output-neutral, as the r81/r82 identity gate and the new CPU test assert.
- `sync` resets the whole `Scheduler` (order, last, streak, `short_run`), and `/metrics` `mode` follows `current()`.
- The refusal set is in C1.

## (d) Masked-leader window

- `masked = prefilling[i].is_some() && !mask[i]`. Waiting followers are not candidates, so under FCFS a queued
  leader that was not scheduled is exactly a masked candidate. Under rr the mask is `None`, so the flag is false
  everywhere.
- A leader that is suspended, finished or not ready is not a candidate, so it is never masked and its window ages.
  A leader that was offered a chunk and did not move also ages; `a_masked_leader_…` checks that it still falls
  back.
- The flag is one step late (it is set in step N and planned in step N+1), as documented.
- See D1.

## (e) Plan

Sound: arms C1 X1 X2a C2 X2b R and L1 S1 S2 L2, two samples per candidate, every command < 10 min, about 2 h.
Additions:

1. **A cold reference for a follower (B1).** In S, followers restore at 25,600. In L, they restore at 24,576. Neither
   arm is cold for a follower, and `edit_scaling --clients 1` sends only the leader's prompt. Add one boot N with
   `WW_PREFIX_SHARE=0` and an emptied tier, run C6 wave 0, and require per-client hashes S = L = N. This is the
   "restored = cold at 25,600" gate (+5 min).
2. **TTFT gates.** Add a first-client TTFT row to the A1 table (X2 vs C). Put the vLLM reference 49 / 159 / 269 s
   (first / mean / last) beside the prime row. Compare the C1 prime hashes with the r82 digests for seed
   26611502719397.
3. **M1 check.** On X2a/X2b, require `prefix_share` `fallbacks` = C's, and `kept_out` > 0 only with no share
   fallback.
4. **Clips on GPU (optional, about 5 min).** A shared fan-out with a common multi-turn history (a common clip above
   `last_compute`) on S2, with hashes against N's method. The six-edit fixture has no clip.

**First GPU check:** plan §1 (runtime flips and `plan1` hash `2bb91304ddcd` on C and A) on the image built from
`review/burst-order-fixes`, after its `cargo test` is green. Then B1 with the N boot, because B1 is the identity
risk. A1 follows.
