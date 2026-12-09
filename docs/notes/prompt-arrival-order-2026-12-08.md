<!-- status: rejected
conclusion: Prompt arrival order v1 (`WW_PROMPT_ORDER`); not promoted in r80.
link: ../../benchmarks/reports/r80-prefill-round-20261208.md
-->
# Prompt arrival order (`WW_PROMPT_ORDER`) and head-parallel attention in mixed steps (2026-12-08)

> **v2 (CPU only):** `arrival:short=T[:burst=K]` and pending prefix pins address both r80 findings: [prompt-order-v2-2026-12-08.md](prompt-order-v2-2026-12-08.md).
>
> **r80 GPU result (2026-12-08):** hashes identical, poison boot clean; mean first token 203.5 → 121.5 s, first client 34.7 s, prime +2.0 %. A short request behind a cold 196k prompt: TTFT 2.5 → 12.6 s (the starvation doubt, measured). Not promoted; [r80 report](../../benchmarks/reports/r80-prefill-round-20261208.md) §5.2.

Branch `experiment/prompt-arrival-order` (from `main` `66b49bd` + `experiment/prefill-interleave`). Lever 6 of
[prefill-interleave-2026-12-08.md](prefill-interleave-2026-12-08.md). **CPU work only: built and unit-tested, not run
on a GPU.** Prompt-path copies and stream placement (`experiment/prefill-copy-hiding`) are not touched.

## Summary

- New boot flag `WW_PROMPT_ORDER=rr|arrival|arrival:N` (default `rr` = today's behaviour; with `rr` none of the
  new code makes a scheduling decision). `arrival` runs, in each scheduler step, one prompt chunk of the
  earliest-admitted session that still has prompt tokens. Sessions whose prompt is done decode in every step, as
  before, so they decode while later arrivals prefill. `arrival:N` adds a fairness guard.
- New boot flag `WW_HEAD_PARALLEL_MIXED=0|1`. When unset it is on with `arrival` and off with `rr`. It keeps
  head-parallel prompt attention on for a prompt chunk whose step also decodes. Round 7 turned it off in such steps
  for performance, on one mixed-traffic run. It was never turned off for correctness, and the split is bit-exact
  with the gathered path.
- Outputs per session do not depend on the order (section 4). Expected effect on the six-client 404k prime
  (simulator, lever 6 with head-parallel kept on): wall 203 → 206–208 s, **mean first token 201.8 → 120–121 s**,
  first stream at ~34 s. Not measured yet; section 6 has the A/B.
- `/metrics` `prompt_order` block (present whenever `WW_PROMPT_ORDER` is set, `rr` included). `six_streams.py`
  no longer fails an `arrival` prime for not decoding all six together, and it prints `ttft_mean/min/max_s`. The
  essays prime (`long_ctx_decode.py`) now prints per-client `ttft_s` and `end_s`.

## 1. Today's scheduler rule

`Model::step_batch` (`src/model.rs:1261` on `main`) is called once per API scheduler turn with every ready
resident session (`src/api/scheduler.rs`, `engine.step(&mut states)`). For each session in slot order it either:

- calls `prefill_step` (`main` `src/model.rs:1353`): **one chunk** (`WW_PREFILL_CHUNK`, 12,288 rows in production),
  for **every** prefilling session, one after another on the engine thread; or
- queues the session for decoding. All decoders then run together in `decode_group` after the prompt chunks of the
  step (groups of ≤ 512 rows).

So the prompts advance in strict round robin: six 404k prompts finish together at ~203 s. The first one to finish
waits 6.1 s for its first token, because that step also runs the other five sessions' last chunks
([profile §1](prefill-profile-2026-12-08.md)).

`set_decoders_active` (`main` `src/model.rs:1286`) marks a step that has any decoding session. Two places read
it. The head-parallel gate `!rt.moe_cache.decoders_active()` (`main` `src/attention.rs:2925`) switches the split
off for every prompt chunk of such a step. The expert cache's rank-shard displacement (`src/moe.rs:1992`) stops
prompts from evicting decode-hot full slots in such a step. In the six-client prime under round robin there is no
mixed step: a session decodes only once every prompt in the batch has finished. Mixed steps do occur under round
robin whenever a request arrives while others decode (agent traffic, the round 7 "mixed traffic" run), with the
gathered path. Under arrival order almost every chunk after the first prompt is in a mixed step.

## 2. What changed

| File | Change |
|---|---|
| `src/prompt_order.rs` (new, `model::prompt_order`) | `Order::parse`, `parse_mixed`, `configured()` (parsed once, a bad value fails `Model::open`), `head_parallel_mixed()` (cached), `Scheduler::select`, `stats`, tests |
| `src/model.rs` | `Session::arrival` (admission counter `Model::arrivals`, assigned in `start_request`); `Model::prompt_order`; boot line + `stats::enable` when the variable is set; in `step_batch` (`:1371`) the mask, the deferred branch (`:1395`: `Ok(Step::default())`, no work, no tokens), chunk counting, the first-token sample at the end of the step (`:1558`) |
| `src/attention.rs:2930` | gate: `(!decoders_active() \|\| prompt_order::head_parallel_mixed())` |
| `src/api.rs` | `/metrics` `prompt_order` |
| `tools/six_streams.py` | reads `prompt_order.mode` from `/metrics` before the round. With `arrival*` it waives only the joint-decode requirement (`concurrent`; residency is still polled); prints `prompt_order`, `ttft_mean_s`, `ttft_min_s`, `ttft_max_s` |
| `tools/long_ctx_decode.py` | prime record: per-client `ttft_s`, `end_s` |
| `benchmarks/harness/gen_override.py` / `override.yml` | `WW_PROMPT_ORDER`, `WW_HEAD_PARALLEL_MIXED` in `EXTRA` (bare keys), regenerated |
| `docs/engine.md` | rows for both flags; the `WW_HEAD_PARALLEL_PREFILL` row mentions the mixed gate |

Semantics of `arrival`:

- **Arrival key** = admission order (`start_request`, a per-boot counter, so there are no ties). A session that is
  swapped out (`suspend`) and resumed keeps its key, so it returns at its original place. An idle tool prompt
  (`idle_tool_step`) is outside `step_batch` and unaffected.
- **Which sessions are candidates:** the ready sessions passed to the step that are not suspended, not finished, and
  mid-prompt. A session whose stream reader is backed up (`a.ready == false`) is not in the step at all, so the
  next arrival runs. That is the same eligibility as round robin.
- **One chunk per step**, the chunk round robin would have run for that session: the same `prefill_rows`, prefix
  stores at the same checkpoints, the same bounded replay and decoder pruning, the same `WW_PIPELINE_PREFILL`
  pairing. Only the step it runs in changes.
- **Decode** is untouched. Every decoding session decodes in every step, after the step's one prompt chunk.
- **`arrival:N`**: if the session picked now has already run `N` consecutive chunks and another session is
  prefilling, the second-earliest arrival runs one chunk instead (counted in `guard_yields`). The next step goes
  back to the earliest. `N` is at least 1. Plain `arrival` has no guard, meaning N is unlimited.
- **Boot warm-up keeps round robin** (`self.warming`): its concurrent wave relies on one joint prompt step (six
  short prompts, then the 6- and 4-session decode shapes). Under arrival it would decode one session alone first.
- **`rr` path:** `prompt_mask` is `None`, so the step loop is the old loop. The only additions are one boolean
  check per session and two counter calls, which return at once when the variable is unset.

## 3. Head-parallel attention in mixed steps: the decision

**Why it is off today.** Round 7 (2026-11-28, commit `6ddb8b3`, ledger "Head-parallel prompt attention") shipped the
split without a gate. One mixed-traffic run measured "cold TTFT 7.81 vs 7.44 / 7.31 s, TTFT +5–7 %: the peer is busy
with decoders' layers". The gate followed: "Gated off when a request decodes in the same step", with "Mixed A/B 185.3
vs 238.1 / 212.0 tok/s is run noise". The comment at the gate says the same thing ("splitting the heads then only adds
contention"). That is a **performance choice on one sample**. It is not a correctness reason: the gated-off path is
the gathered path, and the ledger and `engine.md` both state the split is bit-exact with it.

**Why the contention argument is weak today.** In the current `step_batch` the step's prompt chunk is issued
completely before `decode_group` is issued, on the same host thread and on the same per-device legacy streams. The
previous step ended with the host waiting for sampled tokens. So the peer has no decode layers of its own to
interleave with the chunk's head-parallel work. Whatever round 7 saw (other timing paths, one sample, noise that
the same entry also reports) does not make the gate necessary.

**Why it matters for arrival order.** Disabling the split costs 17–23 % per chunk (ledger round 21:
`WW_HEAD_PARALLEL_PREFILL=0` → 60k / 196k 7.49 / 20.95 → 8.73 / 25.85 s). Under arrival order every chunk after
the first prompt's last chunk is mixed as long as any earlier session is still decoding. The simulator puts the
prime at **220–223 s** with 128-token outputs or **242 s** with long outputs if the gate stays, against
**206–208 s** with the split kept on (+2.7 to +5.1 s over round robin's 203 s, for the ~30 ms of decode per step).
The gate also costs memory: after a mixed 12,288-row chunk on the gathered path the TP staging grows to 3.81 GiB
instead of 1.54 GiB ([prompt-buffer-release](prompt-buffer-release-2026-12-06.md) inventory, class 2).

**Is it safe to enable?** Audit (CPU reading, not GPU-verified):

- The split's work runs on each device's `ds_stream()` plus events (`native/attention.cu`, `ds4_attn_flash_peer` and
  the page/index copy into the peer workspace). Its output comes back on the owner through `linear_dev_halves`, and
  the owner's stream waits for the peer's half before that returns (`src/attention.rs:4051`
  `forward_head_parallel`).
- The peer workspace is the peer device's ordinary attention scratch (`attention_scratch`, `scratch()` in
  `src/attention.rs`), shared with any attention that runs on that device; the persistent per-session peer pages
  (`AttentionState::peer_pages`) and the `flash_dst_ready` / `flash_copied` events are head-parallel only. In
  production no decode attention runs on the peer (one home, `WW_DECODE_TP` off, which arena v2's allow-list
  requires). Every access is ordered anyway: the owner-stream page/index copies wait on `flash_dst_ready` (recorded
  on the peer's stream), the peer heads wait on `flash_copied`, and later peer work follows on the peer's stream.
- **Drained before decode is issued (review 2026-12-08).** Each head-parallel layer ends in `wo_b`
  (`ds_tp_project_halves`), whose owner stream waits for the peer's last attention work of the layer (`peer.done` →
  `output_ready`, or `pd`/`ps`/`od` with `WW_HALVES_CONCURRENT=1`). The MoE of the same layer then reads the
  routes back on the host (`router.scores`, `ROUTER_WAIT`), which waits on the owner stream. So by the time the
  host issues the step's decode, all head-parallel attention work of the chunk, on both GPUs, has completed; what
  is still in flight is the last layer's MoE tail and the final norm, the same tail a gathered chunk leaves in
  today's round-robin mixed steps.
- The TP-dense `Link` staging (`src/parallel_dense.rs:285`, one link per matrix and device) is shared by the
  split's `project_split` / `project_halves`, by decode's gathered `wq_b` / `wo_b`, and by the split-argmax head.
  Each call joins the peer before it returns. A prompt chunk followed by decode in the same step uses this staging
  in today's mixed steps already, with the gathered `wq_b` (`project`) and a 12,288-row chunk. So no new sharing
  class appears; only the head-parallel entry points now precede a decode group.
- Arena v2: prompt chunks run with the decode-arena scope off (`step_batch` sets it after the prompt loop), and the
  split's peer buffers come from `buffer_on` (pooled, arena bypass). No arena slice is involved, so the allow-list
  needs no entry. Hop fusion: `tp_input_target` is null under `target_prefill`.
- **New interleaving:** a *non-last* head-parallel chunk immediately followed by a decode group in the same step.
  Today a decode group only follows a head-parallel chunk when that chunk was a prompt's last. Its sampled first
  token makes the host wait on the owner first, and with two or more prefilling sessions round robin never mixes.
  Stream order covers this, but it has not run on a GPU. The GPU gate (section 6) checks hashes and Xid. An extra
  `WW_DECODE_ARENA_POISON=1` arm is cheap insurance.

**Decision:** enabled (`WW_HEAD_PARALLEL_MIXED` defaults to on with `arrival`), behind its own flag so that the A/B
can isolate it (arm XM below). The cache displacement policy keeps reading the real `decoders_active`. It is
unchanged: with decoders active a prompt may not evict decode-hot full slots for rank shards, so prompt chunks in
mixed steps may upload more (watch `uploads_x1000` in `WW_PREFILL_TIMING`).

## 4. Exactness: outputs do not depend on the order

A session's tokens are a function of its own ids, its own `AttentionState` (KV, compressed sources, index), its
draft state and the weights:

- **Per-session state** lives in `Session`, and `prefill_step` / `decode_group` read and write only the sessions
  they are given. KV and prefix checkpoints are per session. The prefix tier is keyed by content (tokens and span).
  Order changes *when* a checkpoint is stored, relative to other admissions, and (with more requests than
  resident slots) when later requests are admitted. Restores happen only at admission. A later admission can then
  restore a shared prefix it would otherwise have computed cold. The restored KV is exactly what was stored, but a
  restore is **not** guaranteed bit-identical to computing the prefix: the rest of the prompt can take another
  prompt kernel family (`set_prompt_full_path` uses `prompt.len() - reused`, so a short tail after a restore runs
  on full slots instead of TP2 rank shards; ledger "Residency question resolved"). So "outputs do not depend on the
  order" holds for a fixed set of prefix hits. The six prime prompts share no prefix and the arms empty the tier,
  so for the A/B nothing changes.
- **Cross-session state that a chunk changes:** expert-cache contents and formats, pool and arena placement, the
  TP staging contents, cuBLAS workspaces. These are speed and placement only. They hold the same weights or are
  overwritten before use. Round robin already reorders all of this with every arrival and departure.
- **Decode batch composition:** which sessions decode together changes under arrival. Per-session decode tokens
  are already independent of the group. The harness checks this on every arm: `check.py` requires the C1 row to
  equal C6 agent 0 (`A1[0]`), and the `/admin/flags` warm brackets reproduce hashes across arms with different
  join times.
- **Head-parallel on or off for a chunk:** bit-exact (round 7). Under round robin today, the same prompt already
  runs either path depending on whether another session decodes.
- **Sampling with temperature > 0** uses a per-session `StdRng::from_entropy`, so it is not reproducible under any
  order. All benchmark hashes are greedy.

The CPU test `outputs_do_not_depend_on_order_slots_or_guard` (`src/prompt_order.rs`) models `step_batch` on a mocked
engine. Per-session state is a hash chain over (position, token). A shared "expert cache" is mutated by every chunk
and decode row in step order and feeds only a speed counter. The test asserts identical per-session outputs for
`rr`, `arrival`, `arrival:1`, `arrival:3` × three slot layouts × staggered arrivals, and FIFO service. It is a test
of the scheduling state machine. The GPU-side exactness is the hash gate in section 6.

## 5. Tests (CPU)

- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` with `CUDA_VISIBLE_DEVICES=`:
  **361 passed, 0 failed, 96 ignored** (bin) and 10 passed (lib). New tests in `model::prompt_order::tests`:
  `parses_orders_and_the_mixed_gate`, `round_robin_selects_nothing_and_keeps_no_state`,
  `arrival_runs_the_earliest_prefilling_session_whatever_its_slot`, `guard_yields_one_chunk_after_n_consecutive`,
  `arrival_order_serves_fifo_decodes_early_and_keeps_every_output` (six 34-chunk prompts plus one short request: rr
  first tokens all at chunk 206, arrival at 34 / 68 / 102 / 136 / 170 / 204 / 206, the same last one, and a
  finished session decodes in steps with a prompt chunk), `outputs_do_not_depend_on_order_slots_or_guard`.
  Negative control: inverting the comparison in `select` fails 4 of the 6.
- `env -u SHELLOPTS bash tests/run_moe_pressure.sh <target>/release/build/ds4-flash-rs/*/out/libds4.a`: exit 0.
- `python3 -m unittest test_six_streams_proxy` (in `tests/`): 4 passed. New test
  `test_arrival_order_waives_only_joint_decode`: an `arrival:4` round without a six-session pass exits 0, but an
  invalid stream still fails, and an `rr` round without the joint pass still fails.

## 6. A/B plan (GPU, not run)

Image: build this branch (`cargo build --release --locked --features recipe-prefill,flashinfer-prefill`, then
`docker build`, e.g. `ds4-flash-rs:prompt-order-<sha>`). Use **cold arms**, with a fresh boot and an emptied prefix
tier per arm, through the r78 drivers (`benchmarks/results/agents/r78-20261208/arm.sh` / `session.sh`, run with
`env -u SHELLOPTS bash`). Order: **C / X / C** (two samples per arm if time allows, as A/B/A; quote the ±8 %
band):

```sh
R=benchmarks/results/agents/r78-20261208
W="WT=/tmp/ds4-arrival-order WW_IMAGE=ds4-flash-rs:prompt-order-<sha>"
env -u SHELLOPTS bash $R/arm.sh C1 abx  $W WW_PROMPT_ORDER=rr WW_PREFILL_TIMING=1
env -u SHELLOPTS bash $R/arm.sh X1 abx  $W WW_PROMPT_ORDER=arrival WW_PREFILL_TIMING=1
env -u SHELLOPTS bash $R/arm.sh C2 abx  $W WW_PROMPT_ORDER=rr WW_PREFILL_TIMING=1
# essays fixture (6 x ~400k, per-client prime TTFT now in the prime record)
env -u SHELLOPTS bash $R/arm.sh CE essay $W WW_PROMPT_ORDER=rr
env -u SHELLOPTS bash $R/arm.sh XE essay $W WW_PROMPT_ORDER=arrival
# optional diagnostics
env -u SHELLOPTS bash $R/arm.sh XM primet $W WW_PROMPT_ORDER=arrival WW_HEAD_PARALLEL_MIXED=0 WW_PREFILL_TIMING=1
env -u SHELLOPTS bash $R/arm.sh C0 primet $W          # flags unset: must equal C (off path untouched)
```

Coverage of the new interleaving: the essays prime (`long_ctx_decode.py`) asks for one token, so its sessions finish
at their last chunk and never decode: it has **no** mixed steps. The non-last head-parallel chunk → decode case is
exercised by the six-stream prime (prompts 2–6 while earlier sessions decode their outputs) and by the staggered
starts of the C6 / 25k waves. The poison boot (`WW_DECODE_ARENA_POISON=1`, `--arena2` in `check.py`) must
therefore run the six-stream prime, and `prompt_order.mixed_chunks` must be > 0 in it.

`WW_PROMPT_ORDER=rr` in C turns on the `/metrics` block (server-side first-token sums) and schedules exactly like
unset. `C0` without the variable proves the unset path. `WW_PREFILL_TIMING=1` logs each chunk's head-parallel layer
count (`HEAD_PARALLEL_LAYERS`) and uploads, which show directly that mixed chunks stay head-parallel in X.

Gates:

- **Prime wall** (six_streams `seconds`): X ≤ C + 2 % (≈ +4 s), ideally flat. Simulated +2.7 to +5.1 s.
- **First tokens:** per-client `ttft_s` and `ttft_mean_s`. Expect a first client at ~34 s, a last one at ≈ C's
  ~204 s, and a mean ~40 % below C (~120 s). Server side: `prompt_order.first_token_ms_sum / first_tokens`.
- **Prime hashes 6/6 identical** to C and to the reference (`check.py`). C6 / C1 / 25k hashes identical. Decode
  phases (C1 step ms, C6 forward ms, 25k tok/s) within noise. The C6 and 25k waves start staggered under arrival
  (their new suffixes prefill one per step), so check that the measured windows still cover all six decoding
  (`six_target_passes` delta > 0 in those phases).
- **Essays:** prime per-client `ttft_s` (expect the same spread pattern), wave hashes identical, wave aggregate
  tok/s within noise.
- **No Xid, no core / fatal / hang.** Recovered OOM retries not above C. VRAM floor per phase recorded: X should
  have *less* TP staging after mixed chunks (1.54 vs up to 3.81 GiB).
- `prompt_order` counters in X: `chunks` ≈ 204, `mixed_chunks` > 0 (most chunks after the first prompt's last
  chunk), `deferred` large, `guard_yields` 0.

## 7. REVIEW-CHECKLIST

- [ ] With the variable unset, `step_batch` makes the same calls in the same order as `main`. `prompt_mask` is
      `None`; `stats::chunk` / `first_token_watch` do nothing when disabled; the attention gate's extra term is
      `false` (`head_parallel_mixed()` = `parse_mixed(None, RoundRobin)` = false).
- [ ] An invalid `WW_PROMPT_ORDER` / `WW_HEAD_PARALLEL_MIXED` fails the boot (`Model::open` → `configured()?`).
      `head_parallel_mixed()` treats an invalid configuration as off; it never serves.
- [ ] A deferred session returns `Ok(Step::default())`: `Active::consume` returns `Ok(None)`, and the API counts
      a slice step (see doubts).
- [ ] The housekeeping that checks "a prompt is in progress" still sees deferred prompts: `pool_trim`,
      `rank_drop`, `prompt_release::due` all test `is_prefill()` over every session in the step, deferred
      included, so prompt buffers are never released between two sessions' prompts.
- [ ] `decoders_active` is read after `set_decoders_active` for the step (`:1312` before `:1380`).
- [ ] Warm-up stays round robin (`self.warming`), and its chunks and first tokens are not counted.
- [ ] The head-parallel audit points in section 3 hold on the reviewer's reading of `native/attention.cu` and
      `src/parallel_dense.rs`, especially the non-last head-parallel chunk → decode group transition.
- [ ] `six_streams.py` waives only `concurrent` for `arrival*`, not `valid`.

## 8. Doubts and open points

- **Slice quantum / rotation.** `src/api/scheduler.rs` charges `slice_steps` to every ready session per step,
  deferred ones included. With more live requests than `WW_MAX_SEQS`, `Rotation` may suspend a waiting prompt (cheap)
  or the one being prefilled (it keeps its arrival key and resumes in place). Under round robin every prompt was
  charged per chunk too. Not changed. An "idle" flag on `Step` could exempt deferred sessions if this shows up.
- **Prefix wait (`WW_PREFIX_WAIT_MS`)** releases holds once a non-donor slot decodes. Under arrival, sessions
  start decoding earlier, so holds end earlier. Off in production.
- **Starvation.** A short request arriving behind six 400k prompts waits for all of them (up to ~200 s); round robin
  served it in a few steps. That is the reason for `arrival:N`. A prompt-length-aware rule (shortest remaining
  first) was not asked for and is not implemented.
- **Decode-phase measurement.** The C6 / 25k waves start staggered under arrival, which changes the first measured
  steps' batch shapes. Hashes must not change, but step-ms comparisons should use the steady part. The prime's
  `aggregate_decode_tok_s` in `six_streams.py` is meaningless under arrival (the span covers ~170 s of prefill).
- **The round 7 contention claim** was not re-measured on CPU. If XM (gate on) and X (gate off) differ by less than
  the simulated 14–34 s, the prime wall is not where the gate's cost goes. Either way X keeps it on.
- **Expert-cache displacement** stays off in mixed steps (the real `decoders_active`), so under arrival most prompt
  chunks run with that policy. If X's uploads per chunk rise >10 % against C, a follow-up could let a mixed step's
  prompt displace when its decoders are few. That changes speed only.
- **Not runtime-switchable.** Both flags are boot-only (`/admin/flags` refuses them by name). The scheduler keeps a
  streak, which is cheap to reset, so it could become class A later if warm brackets need it.
- **Combination with two lanes (lever 1).** `fcfs-pairs2` would select the two earliest arrivals. `select` returns
  a mask, so it extends to two.
