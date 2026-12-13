# Session AB: decode-fuse `hop` promoted, `prep` rejected, `entry` flat; O_DIRECT restores killed (2026-12-13 08:35 – 12:45 PST host clock)

GPU session for two plans:

- the [exact decode launch-fusion groups](../harness/plans/decode-fuse.md) (`WW_DECODE_FUSE`, round-2 step 4), with
  the [review](../../docs/notes/decode-fuse-2026-12-13-review.md)'s gates in its order;
- the [context-restore bracket, round 3](../harness/plans/context-restore-bracket.md#round-3-o_direct-reads-and-queue-pins-featurerestore-direct-2026-12-13)
  (`WW_PREFIX_RESTORE_DIRECT`, `WW_PREFIX_QUEUE_PIN`), after `feature/restore-direct` was merged into main during
  the session.

Images: `white-whale:6d2b492` (origin/main `6d2b4923`, decode-fuse groups default off) for the fusion work;
`white-whale:bccab1e8` (built from origin/main `8b98898c` = `bccab1e8` + docs and trace-analysis files only, engine
sources identical) for round 3. Raw data: [results/agents/session-ab-20261213/](../results/agents/session-ab-20261213/).

**Verdict:**

- **Promoted: `WW_DECODE_FUSE=hop`.**
  - Planning C1 T = 1 step **−0.24 ms** (seed 1000) and **−0.17 ms** (seed 20261210) against the control average;
    texts, `spec_sampling` counters and every greedy hash unchanged.
  - Against controls interpolated linearly by run position (both seeds drift downward through the session):
    −0.28 / −0.15 ms.
  - Code-edit fixture (C1, 25.6k edits): 467.9 tok/s against controls 447.1 / 466.8, outputs identical.
  - Confirmation (C6 404k, 10 waves; 25k six-edit burst): C6 +0.25 % and 25k +1.0 % against the control average
    (gate ±3 %).
  - The review's worry (F3: every spinning CTA polls a system-scope flag) did not show: `hop` is the best group, also
    at C6 (+3.3 % in the per-group probe, inside that probe's drift).
- **Rejected: `prep`** (+0.89 / +0.94 ms per planning step, −5.4 % tok/s; C6 −4.6 % in the probe). The joined
  `prepare -> mx_project` is slower than the two launches it replaces.
- **Kept off: `entry`** (−0.04 / +0.05 ms: flat, inside ±0.05).
- **All three together:** +0.85 / +0.97 ms (the `prep` cost), C1 404k step +5.9 %, `plan1` −6.0 %.
- **Gates:**
  - every GPU identity test passes (kernels with the review's special inputs, both TP-wire modes, collect, end to
    end);
  - the forward-progress stress passes (S1–S5): 0 hop timeouts, 0 order violations, prime / C6 hashes = r82
    digests, C6 window p95 +2.9 % (gate +5 %), Xid unchanged.
- **G-0 on `white-whale:6d2b492`:** prime = `PRIME_REF` (twice), coding prime = `A1` / `A1_TURN1`, C1 3/3, `plan1`,
  planning `c72046787758` (turn steps on) and `2bb91304ddcd` (harness pins), C6 = r82 digests.
- **Context-restore round 3: `WW_PREFIX_RESTORE_DIRECT` killed** (one sample each of C, D, Q, plus D with 2 hash
  threads):
  - O_DIRECT disk reads take 0.22–58 s in the engine against 0.15–0.17 s buffered (the CPU bench's cold-file
    53.5 ms does not reach the engine); the essays' pass-2 last TTFT is 0.83 / 58.6 / 47.6 s (D / Q / D with 2 hash
    threads) against 0.81 s;
  - hashes, prompt tokens, C6 (r82 digests, +0.4 to +0.7 %) and the fallback / failure counters (0) are fine;
  - `WW_PREFIX_QUEUE_PIN` works where the review asked to see it (C and D had one synchronous fallback each, Q none,
    4 evictions refused), but only beside the direct reads, so it is not judged; the second samples were dropped.
- **G-0 on `white-whale:bccab1e8`:** prime `PRIME_REF`, coding prime `A1`, C1 3/3, `plan1` 1/1, the same with
  direct + pin flipped on.
- **Production rolled to `white-whale:bccab1e8` with sixteen flags** (`WW_DECODE_FUSE=hop` added), verified. Xid
  519 → 519; no fatal lines.

## Setup

| Item | Value |
|---|---|
| Code | `session/ab-20261213` from origin/main `6d2b4923`; origin/main (`8b98898c`) merged in before round 3 |
| Images | `white-whale:6d2b492` (`sha256:ccb37c2256bb`), `white-whale:bccab1e8` (`sha256:06190a15f327`); `deploy/build-image.sh host <tag>` (`CARGO_BUILD_JOBS=8 nice -n 10`, explicit tag, `latest` untouched until the roll); test binaries `cargo test --no-run` after the first |
| Host lock | The whole session ran inside one `flock /tmp/ww-cargo.lock` ([`session.sh`](../results/agents/session-ab-20261213/session.sh)): builds, GPU tests, every boot and the restores |
| Production before | `white-whale:3e03ef8`, fifteen flags |
| Drivers | [`session.sh`](../results/agents/session-ab-20261213/session.sh) (stage queue; part 2 appended while running), [`stage.sh`](../results/agents/session-ab-20261213/stage.sh), [`hold_s.sh`](../results/agents/session-ab-20261213/hold_s.sh), [`hold_v.sh`](../results/agents/session-ab-20261213/hold_v.sh), [`hold_arm.sh`](../results/agents/session-ab-20261213/hold_arm.sh) (session Y's), [`common.sh`](../results/agents/session-ab-20261213/common.sh); analysis [`f_table.py`](../results/agents/session-ab-20261213/f_table.py) ([`f_table.txt`](../results/agents/session-ab-20261213/f_table.txt)), [`h_table.py`](../results/agents/session-ab-20261213/h_table.py) ([`h_table.txt`](../results/agents/session-ab-20261213/h_table.txt)), [`s_table.py`](../results/agents/session-ab-20261213/s_table.py) ([`s_table.txt`](../results/agents/session-ab-20261213/s_table.txt)), [`c6_probe.txt`](../results/agents/session-ab-20261213/c6_probe.txt) |
| Xid / `/home` | 519 at the start and the end; 169 GiB free at the start, 144 GiB lowest (boot S), 164 GiB at the end; every private tier deleted |
| Production downtime | 08:39 – 12:43 (tests, boots S, V, G2 and the round-3 boots), then the roll (~1.5 min) |

| Time | Stage |
|---|---|
| 08:35 – 08:40 | image `6d2b492` + test binaries (CPU) |
| 08:40 – 08:43 | GPU identity tests (production stopped) |
| 08:43 – 08:45 | first stress boot refused by the harness (no `C` arm), no GPU time; re-queued with arms `C F2` |
| 08:46 – 09:13 | boot S: forward-progress stress, planning greedy digest with fusion off |
| 09:13 – 11:44 | boot V: harness arms `C A C` (G-0, G1), planning greedy digest, T = 1 bracket, code-edit arms, C6 probe, confirmation |
| 11:44 – 11:46 | merge origin/main, image `bccab1e8` |
| 11:46 – 12:02 | G2: G-0 on `bccab1e8` |
| 12:02 – 12:43 | round 3: RC1, RD1, RQ1, RDH (RC2 / RD2 / RQ2 dropped) |
| 12:43 – 12:45 | production roll |

## 1. GPU identity tests (plan step 1)

| Test | Result |
|---|---|
| `cuda_decode_fuse_kernels` (special inputs included) ([log](../results/agents/session-ab-20261213/T-kernels.log)) | passed: prep 72, entry 60 launches saved; declined capture 0, grid 0, path 52 (the other-shape tails, by design) |
| `cuda_hop_fusion_tp_wire_matches_copy`, push return ([log](../results/agents/session-ab-20261213/T-tp-push.log)) | passed (9.0 s) |
| same, `WW_HOP_FUSION_TP_RETURN=direct` ([log](../results/agents/session-ab-20261213/T-tp-direct.log)) | passed (8.8 s) |
| `cuda_hop_fusion_collect_matches_copy` ([log](../results/agents/session-ab-20261213/T-collect.log)) | passed (1.5 s) |
| `cuda_decode_fuse_identity`, production.env exported ([log](../results/agents/session-ab-20261213/T-identity.log)) | passed (144.6 s): 2k and 34k prompts, every arm's tokens equal; saved per step 414.0 / 283.5 / 154.4 (2k) and 414.0 / 274.4 / 148.8 (34k) exactly for the armed groups, 0 for the others |

No group was killed by a gate.

## 2. Forward-progress stress (plan step 1b)

Boot S: `BOOT_ENV=WW_DECODE_FUSE=prep,hop,entry`, harness pins (turn steps 0), cold prime, harness arms `C F2`
(both fused; the harness needs a `C` arm), phase `c6`; then on the held engine C6 404k `long_decode.py` runs: F (20
waves), X = fusion off (12 waves), F (20 waves), with `/metrics` sampled every 2 s; then planning greedy with fusion
off. Fused C6 decode in total: ~7 min (2 × 34 s harness arms + 2 × ~3.2 min).

| Gate | Result | Pass |
|---|---|---|
| S1 progress | cold prime (fused) 183.9 s, hashes = `PRIME_REF`; coding prime 217.2 s = `A1`; harness C6 18/18 per arm; every wave of the three held runs = `A1` | yes |
| S2 no stalled spin | `hop_fusion_timeouts` 0, `hop_fusion_order_violations` 0 at the hold start (after prime and arms) and at the end; no timeout or fatal line | yes |
| S3 no slow spin | step-time window p95 (median over 2-s samples of the last-256-step ring): F 55.20 / 55.15 ms against X 53.66 (+2.9 %); `/metrics` has no p99 (ring p50 / p95 / max only) | yes (gate +5 %) |
| S4 the groups ran | per fused step 442.3 prep / 177.4 hop / 64.0 entry launches saved; capture declines 0; grid declines ~105 and path declines ~92 per step at C6 (spin consumers above the residency bound, entry tails not claimed) | yes |
| S5 faults | Xid 519 → 519; fatal-line grep empty | yes |

| Run | Waves | Aggregate tok/s | Window p50 | Window p95 | Mean step |
|---|---:|---:|---:|---:|---:|
| F (all three) | 21 | 562.4 | 45.48 | 55.20 | 44.70 |
| X (off) | 13 | 584.4 | 44.46 | 53.66 | 43.27 |
| F (all three) | 21 | 564.0 | 45.14 | 55.15 | 44.59 |

The stress passes, but all three groups together cost 3.5 % C6 throughput here: the first sign of `prep` (section 4).

## 3. G-0 and G1 (boots S and V)

| Check | Result |
|---|---|
| Prime (six 404k) | boot S (fused from boot) 183.9 s, boot V 184.6 s: both `PRIME_REF` |
| Coding prime | boot S `A1` (2,424,704 reused tokens); boot V `A1_TURN1` |
| C1 404k, harness arms `C` / `A` (all three) / `C` (boot V) | 3/3 hashes each; 19.49 / **20.78** / 19.76 ms |
| `plan1`, `C` / `A` / `C` | 1/1 hash each; 190.7 / **179.4** / 191.3 tok/s (G1 passes; the arm is −6.0 %) |
| Planning greedy, turn steps on (boot V) | `d270793ab7a6` / `0599cd31d267` / `458c6f3c5ae2` / `ff26ebf2dfeb` = **`c72046787758`** |
| Planning greedy, harness pins, fusion off (boot S) | `bd69ad3e1899` / `f2c88bd52bba` / `2c10e19dcca4` / `276dd8351570` = **`2bb91304ddcd`** |

## 4. Held bracket (plan steps 2–3, boot V)

Planning C1 T = 1, halves A + B per arm, runtime flips on one held engine. Arm order: seed 1000
`W C prep hop entry all C`, seed 20261210 `W C all entry hop prep C` (W discarded). Step ms = decode s / batch
steps, Δ against the average of the seed's two controls.

| Arm | Seed 1000: step ms | Δ ms | Δ tok/s | Seed 20261210: step ms | Δ ms | Δ tok/s | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| C (first) | 15.979 | +0.193 | −1.22 % | 16.404 | +0.104 | −0.64 % | |
| prep | 16.680 | **+0.893** | −5.37 % | 17.236 | **+0.936** | −5.43 % | reject |
| hop | 15.546 | **−0.241** | +1.53 % | 16.130 | **−0.171** | +1.05 % | promote |
| entry | 15.750 | −0.037 | +0.22 % | 16.349 | +0.049 | −0.30 % | keep off (flat) |
| all | 16.632 | +0.846 | −5.10 % | 17.273 | +0.972 | −5.63 % | – |
| C (last) | 15.594 | −0.193 | +1.22 % | 16.197 | −0.104 | +0.64 % | |
| Control average | 15.786 (168.63 tok/s) | | | 16.300 (167.19 tok/s) | | | |

- **G2 (T = 1 identity):** per seed every arm's four task hashes are equal and equal to session AA's (seed 1000
  `a00d51ba1188` / `ad56ecebb841` / `583255b1e98f` / `23101452df48`; seed 20261210 `d7830b52e464` / `b5664005cd11`
  / `c4a358ce880c` / `d8386ce87f1e`). Tokens per step 2.662 / 2.725 in every arm; `spec_sampling` steps / proposed /
  accepted equal (21,001 / 59,482 / 35,791 and 31,362 / 91,223 / 55,531).
- **G3 (the arm ran):** launches saved per fused step: prep 414.0, hop 284.0, entry 154.7–154.8 (plan table 413 /
  286 / 156: within 10 %), 0 on the controls; `decode_fuse_declined_capture` 0; grid declines 1.96 per hop step,
  path declines 1.27 per entry step.
- **G4:** `hop_fusion_timeouts` 0 in every arm; Xid 519; fatal-line grep empty.
- **Per half** ([`h_table.txt`](../results/agents/session-ab-20261213/h_table.txt)): the same picture in all four
  halves (prep +0.80 to +1.02, hop −0.08 to −0.31, entry −0.08 to +0.14 ms).
- **Drift:** the controls fall through the session in both orders (seed 1000 15.979 → 15.594, seed 20261210 16.404
  → 16.197). Against controls interpolated by run position, hop is −0.279 (seed 1000) and −0.150 ms (seed
  20261210): still past the −0.10 bar at both seeds.
- **Why `prep` loses (hypothesis, not traced):** the fused projection reads the FP32 activation and rounds it in
  every CTA instead of once in `prepare`; with hundreds of CTAs per projection that is more load and convert work
  than the launch it saves. The model kept GPU work unchanged, so it could not see this.

**Code-edit fixture** (`edit_scaling.py --clients 1 --waves 3 --vary 7`, arms C / hop / C; the candidate set, `all`
had already failed):

| Arm | Measured waves upstream tok/s | Mean | Outputs |
|---|---|---:|---|
| C | 466.78, 427.50 | 447.14 | reference |
| hop | 485.45, 450.42 | **467.94** | identical (content and reasoning, 3 waves) |
| C | 483.89, 449.75 | 466.82 | identical |

Gate (not below the lower control by more than 2 %): passes (+4.7 % / +0.2 %).

**C6 per-group probe** (added after boot S; C6 404k, 6 measured waves per arm, A1_TURN1 hashes in every arm):
C 512.8, prep 489.4, hop 529.6, entry 541.2, C 548.3 tok/s. The controls drift +6.9 % (the first C6 after two hours
of planning work refills the coding experts), so only the order is usable: `prep` is below even the first control.

**Confirmation of `hop`** (plan step 4; C6 404k 10 measured waves, then the 25k six-edit burst):

| Arm | C6 tok/s (mean of waves) | 25k six-edit tok/s |
|---|---:|---:|
| C | 548.7 | 725.2 |
| hop | 550.8 (+0.25 %) | 746.5 (+1.0 %) |
| C | 550.2 | 745.0 |

Hashes equal in every arm (C6 `A1_TURN1`; 25k content and reasoning per wave), 0 timeouts. Within ±3 %: passes.

**Decision (plan step 4):** `hop` −0.10 ms or better at both seeds, G1–G4 pass, the code-edit arm and the
confirmation pass: **promote `WW_DECODE_FUSE=hop`.** `prep` worse than +0.05 ms at both seeds: rejected (reopen: a
fused projection that rounds the activation once per tile column, not per CTA, and a trace showing the `prepare`
launches on the critical path). `entry` between −0.05 and +0.05: kept off (reopen with step 9, optimistic dispatch,
as the plan says).

## 5. Context-restore round 3 (`white-whale:bccab1e8`)

**G2 (G-0 on the image, harness pins):** cold prime 181.9 s = `PRIME_REF`, coding prime 205.6 s = `A1`; arms `C` /
`P:WW_PREFIX_RESTORE_DIRECT=1,WW_PREFIX_QUEUE_PIN=1` / `C`: C1 3/3 each (18.65 / 19.54 / 19.58 ms), `plan1` 1/1 each
(185.8 / 185.9 / 186.7 tok/s). The flags change no hash.

**Arms** (held cold boots, `PRIME=none`, emptied private tier, `WW_TIMING_RESTORES=1`, session Y's `hold_arm.sh`;
analysis [`analyze.py`](../results/agents/session-ab-20261213/analyze.py), `R*.analyze.json`):

| Arm | Flags | Pass-2 last TTFT (s) | Pass-2 disk reads (ms) | Wave max TTFT pass 1 / pass 2 (s) | P3b (s) | `sync_reads` | C6 tok/s (median) |
|---|---|---:|---|---|---:|---:|---:|
| RC1 | control (production) | **0.81** | 156–169 (5 of 6) | 3.63, 2.54 / 0.69, 0.71 | 0.69 | 1 | 562.9 |
| RD1 | `WW_PREFIX_RESTORE_DIRECT=1` | 0.83 | 221, 230, 245, 12,232 (4 of 6) | 8.82, 5.89 / **13.02**, 7.50 | 0.69 | 1 | 565.7 |
| RQ1 | direct + `WW_PREFIX_QUEUE_PIN=1` | **58.59** | 6,734–58,097 (5 of 6) | 3.34, 2.40 / 16.32, 0.75 | 0.75 | 0 | 566.9 |
| RDH | direct + `WW_PREFIX_RESTORE_HASH_THREADS=2` | **47.59** | 732–47,132 (5 of 6) | 3.26, 2.36 / 1.04, 0.70 | 0.74 | 0 | 565.2 |

- **Identity:** in every arm pass 2 (prime and both waves) = pass 1 per client, prompt tokens equal (400,949 …
  401,064), C6 rows = the r82 digests (`A1`).
- **Counters:** `prefix_restore_direct` `failed` 0 and `fallbacks` 0 in every direct arm (15–16 reads; summed read
  time 69 s in RD1, 203 s in RQ1, 147 s in RDH); `prefix_restore_async` `failed` 0, `unused` 0; queue pin `held` 0
  at the end, `capped` 0, `taken` 39, `evictions_refused` 4.
- **Pin exercised (review row):** C and D each had one synchronous fallback, Q had none, so the pin did what it is
  for. Q's TTFT is the direct reads', so the pin cannot be judged from this bracket.
- **Host RAM:** `MemAvailable` 162 GiB after pass 1 (gate ≥ 34).
- **Where the time goes (hypothesis, not traced):** every slow read is of a snapshot written minutes earlier in the
  same boot, while other requests decode or store. An `O_DIRECT` read of a range with dirty page-cache pages makes
  the kernel write them back first, and it bypasses the copies the buffered path finds in the page cache (the
  control's 0.15–0.17 s reads are page-cache reads plus the XXH3 digest). The CPU bench (cold files; the review also
  measured page-cache-resident and just-written files) ran without the engine's concurrent decode, stores and
  CPU-expert pools, so it does not show this. Two hash threads instead of four do not help (RDH).
- **Decision (plan kill rule):** D's disk reads are not below 0.10 s (0.22–12.2 s), and the essays' TTFTs are worse
  by up to 72×: **`WW_PREFIX_RESTORE_DIRECT` killed** after one pair; the second samples (RC2, RD2, RQ2) were dropped
  (one failing pair decides, as in session AA). Reopen only with a read path that uses the page cache when the file
  is resident (e.g. `O_DIRECT` only for files not written since boot, decided by `mincore`/`fincore` or the tier's own
  store record). `WW_PREFIX_QUEUE_PIN` stays off; reopen as its own arm on the control (`WW_PREFIX_QUEUE_PIN=1`
  without direct reads), gated on a control boot with ≥ 1 synchronous fallback.

## 6. Production roll

- **Image:** `white-whale:latest` and `ds4-flash-rs:ww-env-latest` moved to `white-whale:bccab1e8`
  (`sha256:06190a15f327`; engine sources = origin/main `bccab1e8`).
- **Settings (sixteen flags):**
  - `WW_DECODE_FUSE=hop` in `deploy/profiles/tp2-prefill.yml` (default `hop`);
  - `benchmarks/harness/production.env` (+1 line; `override.yml` regenerated);
  - the `ADDED_AFTER_RENAME` lists (`src/env_registry/tests.rs`, `tests/test_ww_env.py`; `tests.test_ww_env` OK);
  - `tools/configuration.toml` (status active, note) + CONFIGURATION.md;
  - the workstation's rotation template plus its sync (committed in that repository).
- **Restart:** `model-cli stop`, then `model-cli switch white-whale` (stage `ROLL` of
  [`stage.sh`](../results/agents/session-ab-20261213/stage.sh), [`roll.log`](../results/agents/session-ab-20261213/roll.log)).
- **Verified:**
  - container healthy, image `sha256:06190a15f327`, `/health` 200, `tools/ww status` ok;
  - `/admin/flags`: `WW_DECODE_FUSE=hop`, `WW_SPEC_VERIFY_PREFETCH=8`, `WW_SPEC_VERIFY_SPLIT=64`, `WW_PDL=1`,
    `WW_PREFIX_EVICT=chain`, `WW_PREFIX_RESTORE_ASYNC=1`, `WW_TOKENIZER=fast`; `WW_PREFIX_RESTORE_DIRECT` and
    `WW_PREFIX_QUEUE_PIN` unset;
  - a T = 1 chat request answers, with `decode_fuse_mode` `hop`, 41 fused steps, 0 hop timeouts in `/metrics`.
- **Rollback:** `WW_DECODE_FUSE=` through `/admin/flags`, or `white-whale:3e03ef8` with the profile line reverted.
  No prefix-tier wipe: the prompt path is unchanged.

## 7. What is next

- Round 2 after this session: step 3 (g1 boot B, [plan](../harness/plans/planning-cold-plan.md) step 3, dropped
  here for time), step 9 (optimistic dispatch; also reopens `entry`), step 8, then `prep` only with a projection that
  rounds the activation once per tile column.
- Context restore: the queue pin as its own arm on the control; direct reads only for files that are not resident.
- Dropped from this session: planning-cold-plan boot B (optional step, no budget left), the second samples of round 3
  (the first pair decided).

## Files

| File | What |
|---|---|
| `T-*.log`, `T-results.txt` | GPU identity tests |
| `S-refused*` | the first stress boot (refused by the harness, no GPU time) |
| `S/` | stress boot: harness arms (`bracket.txt`), `runs/` (C6 runs, `samples-*.jsonl` `/metrics` samples, planning greedy, metrics) |
| `V/` | bracket boot: harness arms, `runs/` (planning greedy, T = 1 halves, `ed-*` code-edit, `p6-*` C6 probe, `cf-*` confirmation, flips, metrics) |
| `G2/` | G-0 on `bccab1e8` (harness arms) |
| `RC1/`, `RD1/`, `RQ1/`, `RDH/`, `R*.analyze.json` | round 3 arms (`runs/`: essays, C6, `/metrics`, `restores.log`, `server.log.gz`) |
| `production-flags.json`, `production-chat.json`, `roll.log` | the roll's checks |
