# Restoring six cached ~401k contexts: GPU bracket (plan, 2026-12-13)

**Status: the queue-pin-only arm run in [session AC](../../reports/session-ac-20261213.md) (2026-12-13, two pairs): synchronous fallbacks 1 / 0 → 0 / 0, pass 2 flat (0.80 against 0.81 s), hashes and C6 unchanged; `WW_PREFIX_QUEUE_PIN=1` promoted.** Earlier: round 3 run in [session AB](../../reports/session-ab-20261213.md) (2026-12-13, one sample per arm): `WW_PREFIX_RESTORE_DIRECT` killed (engine disk reads 0.22–58 s against 0.15–0.17 s buffered), `WW_PREFIX_QUEUE_PIN` exercised but not judged.** Round 3 written 2026-12-13 for `feature/restore-direct` ([Round 3](#round-3-o_direct-reads-and-queue-pins-featurerestore-direct-2026-12-13): `O_DIRECT` reads, queue pins), not run. Round 2 run in [session Y](../../reports/session-y-20261213.md) (2026-12-13): `WW_PREFIX_RESTORE_ASYNC=1` and `WW_TOKENIZER=fast` promoted (pass 2 0.82 s), `WW_AGENT_TEXT_CACHE_MIB=128` not promoted; the round-1 C/M arms (E3 ceiling, `WW_PREFIX_RAM_MIB=16384`) were not run.**

- **Design and predictions:** [context-restore note](../../../docs/notes/context-restore-400k-2026-12-13.md).
- **Purpose:** measure what the note models, on today's production image, with **no new code**:
  - the read / hash / install split of each restore;
  - whether request preparation is tokenization;
  - the all-in-RAM time (E3's ceiling);
  - the all-warm time (E1 + E2 + E3's floor).
- **Decides:** which of E1, E2, E3 and rank 4 to build, by the kill rules in the note §4.

## Constraints

- One GPU job at a time (`WW_GPU_LOCK`), never beside a CPU build. Run every script with `env -u SHELLOPTS bash`.
- Every command takes < 10 min. Long ones run in the background (`nohup`) and are polled every ≤ 60 s by one waiter.
- Two samples per arm, in A/B/A/B order: C1 M1 C2 M2.
- **Every arm is a cold boot with an emptied private tier** (`PRIME=none`).
  - Pass 2 depends on what pass 1 left in the RAM tier, and no endpoint flushes the tier.
  - `WW_PREFIX_RAM_MIB` and `WW_TIMING_RESTORES` are boot-only.
- **Host RAM guard for the M arms:**
  - `free -g` before the boot and after pass 1;
  - stop the arm if `MemAvailable` < 34 GiB (the 32 GB OS reserve rule);
  - the live tier stays empty on this fixture (`swap.ram_bytes` 0), so the 10 GiB extra comes out of the page cache.
- Export `API_KEY` for the C6 client (`long_decode.py`); `long_ctx.sh` finds the key itself (`load_key`).
- Production is restored by the exit trap after the last arm.
- ~1.5 h in total: 4 boots × ~12 min, plus setup, the optional H arm and the report.

## Arms

| Arm | `BOOT_ENV` (on top of production.env) | Prediction (note §2, §4) |
|---|---|---|
| C1, C2 | `WW_TIMING_RESTORES=1` | pass-2 last TTFT 2.5–3.5 s; 1–3 of 6 from RAM; disk restores 0.42–0.51 s each, serial |
| M1, M2 | `WW_TIMING_RESTORES=1 WW_PREFIX_RAM_MIB=16384` | 6 / 6 from RAM; ~1.2 s (E3's ceiling) |
| H (optional, one sample) | `WW_TIMING_RESTORES=1`, image with `feature/burst-evict-r2` merged; runtime flip `WW_PREFIX_EVICT=chain,WW_PREFIX_PROTECT_LAST=1` before pass 1 | 0 / 6 from RAM; ~3.9 s (the `chain` hazard, note §5). Only if that branch is merged before this session |

**Tokeniser flip (added 2026-12-13; only with an image that contains `feature/tokenizer-fast`):** in C2 and M2, right
after the warm-up (step 2), `POST /admin/flags {"set": {"WW_TOKENIZER": "fast"}}`; C1 and M1 stay `hf`. Ids are
identical by construction ([tokenizer note](../../../docs/notes/tokenizer-fast-2026-12-13.md)), so the RAM-tier
state and the restores do not change.

- Read-out: pass-2 prime `prepare_ms` (`/metrics` `requests[]`): `hf` 0.49–0.52 s, `fast` ~0.09–0.18 s (estimate,
  note §5.1); and the pass-2 last TTFT, C2 against C1 and M2 against M1.
- Gate: every request's `usage.prompt_tokens` equal between the `hf` and `fast` arms; wave hashes equal within each
  boot as for every arm.
- Without such an image, skip the flip (the flag is unknown there: `/admin/flags` answers 400).

`WW_TIMING_RESTORES=1` is observability only:

- it adds no fence (`src/restore_timing.rs`);
- it prints one `kv_restore` JSON line per completed restore: `target_lookup_read_ms`, `target_deserialize_ms`,
  `target_gpu_install_ms` and the per-GPU split.

## Per arm (each line one command)

1. **Boot held, emptied tier** (background):
   `STOP_PRODUCTION=1 HOLD=1 PRIME=none BOOT_ENV="..." WW_IMAGE=<production tag> env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh`.
   Wait for `<out>/HOLDING`. Then `free -g > <out>/<arm>.free-boot`.
2. **Warm-up:** one 64-token chat request, so the first-request penalty stays out of the prime.
3. **Pass 1** (~3.8 min):
   `SERVER=external WORDS=127000 WAVES=2 env -u SHELLOPTS bash benchmarks/harness/long_ctx.sh <arm>-400k`.
   Then a `/metrics` snapshot → `<arm>.metrics-p1.json`.
4. **Page-cache residency** of the snapshot files:
   - `fincore --bytes $(find <out>/prefix-scratch -name '*.kv' -size +700M) > <arm>.fincore`;
   - `free -g > <arm>.free-p1`.
5. **Pass 2** (~0.7 min, the measured row):
   `SERVER=external WORDS=127000 WAVES=2 env -u SHELLOPTS bash benchmarks/harness/long_ctx.sh <arm>-400k2`.
   Then `/metrics` → `<arm>.metrics-p2.json`.
6. **P3a, prime only** (~5 s):
   `SERVER=external WORDS=127000 WAVES=0 env -u SHELLOPTS bash benchmarks/harness/long_ctx.sh <arm>-p3a`.
   - Mixed tiers again, since pass 2's waves refreshed the wave entries.
   - It re-inserts all six into RAM and puts the six prime texts into the text cache.
7. **P3b, prime only** (~2 s): the same command, label `<arm>-p3b`.
   - Prediction: 6 / 6 RAM, `prepare_ms` ≤ 0.15 s, last TTFT ~0.65–0.75 s.
   - This is today's all-warm floor and the target of E1 + E2 + E3.
   - Then `/metrics` → `<arm>.metrics-p3.json`.
8. **C6 decode guard** (~2 min):
   `PHASES=c6` is a warm-bracket phase, so run its client directly from `tools/`:
   `uv run -q --with tokenizers==0.22.2 python long_decode.py --histories ../benchmarks/results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2 --base $WW_BASE`.
9. **Engine log:**
   `docker logs white-whale-bench 2>&1 | grep -E 'prefix tier=|prefix grid restore=|"event":"kv_restore"|prefill tokens=4' > <arm>.restores.log`.
   Then `touch <out>/RELEASE`.

## Read-outs and gates

| Metric | Source | C prediction | M prediction | Gate / use |
|---|---|---|---|---|
| Pass-2 last TTFT, per-client TTFT | `<arm>-400k2.jsonl` `ttft_s` | 2.5–3.5 s | ~1.2 s (≤ 1.3) | M > 1.6 s with 6 / 6 RAM: the tails are not as modelled; re-profile before E3 / rank 4 |
| RAM / disk per pass-2 restore | `prefix tier=` lines | 1–3 / 3–5 | 6 / 0 | M not 6 / 6: the 12.2 GiB capacity model is wrong (note §2.1) |
| `target_lookup_read_ms` (disk) vs `fincore` residency | `kv_restore` events, `<arm>.fincore` | 0.42–0.51 s at full residency | (none on disk) | < 0.15 s: the read is not the cost, so drop E1 (kill rule) |
| `target_gpu_install_ms` per context, per GPU | `kv_restore` events | 28–65 ms per 723 MB | same | ≥ 25 ms: build rank 4; below: skip it |
| `prepare_ms` of the pass-2 primes, and of P3b | `/metrics` `requests[]` | 0.52 s; P3b ≤ 0.15 s | same | P3b > 0.15 s: preparation is not tokenization, so drop E2 |
| P3b last TTFT | `<arm>-p3b.jsonl` | ~0.65–0.75 s | same | the floor E1 + E2 + E3 can reach without kernel work |
| **Hashes:** pass-2 wave outputs vs pass-1 wave outputs, per client | `content_sha256` / `reasoning_sha256` in `*-400k.jsonl` / `*-400k2.jsonl` | equal within a boot (BENCHMARKS.md: the essays are bit-stable within a boot) | equal within a boot | any difference stops the session |
| Prime outputs (pass 1, pass 2, P3a, P3b) | same fields | equal | equal | same |
| **Decode guard:** essays waves (pass 1 and 2) and C6 tok/s | `*.jsonl` `aggregate_tok_s`, `long_decode.py` | control | within ±3 % of the bracketing C | M below −3 %: page-cache pressure (Engram); E3 needs a smaller borrow cap |
| Host RAM | `<arm>.free-*` | — | `MemAvailable` ≥ 34 GiB | stop the arm below |

Across boots the essay hashes are not comparable: 400k cold prefill is not bit-stable across boots, per
BENCHMARKS.md. Compare within a boot only.

## Round 2: the built levers (`feature/restore-offthread`, 2026-12-13)

Built after this plan was written ([note, "Built"](../../../docs/notes/context-restore-400k-2026-12-13.md#8-built-2026-12-13)).
Run it on an image of that branch (`deploy/build-image.sh host`, then `WW_IMAGE=white-whale:<sha>`). It replaces the
C/M arms above only if the bracket above has not run yet; then the control arms below supply the C read-outs.

**Flags** (all runtime-switchable, all default off / unchanged; set here at boot because pass 2 depends on what
pass 1 left in the tier, and no endpoint flushes it):

| Flag | Values | What it does |
|---|---|---|
| `WW_PREFIX_RESTORE_ASYNC` | 0 / 1 | E1: disk restores read and verified by reader threads from queue time; a request is not admitted before its read lands |
| `WW_PREFIX_RESTORE_READERS` | 1..=16 (6) | Reader slots; staging <= that many images (6 x 0.72 GB = 4.3 GB) |
| `WW_AGENT_TEXT_CACHE_MIB` | 1..=1024 (32) | E2: text cache budget |
| `WW_PREFIX_CHECKSUM` | xxh3 (default since 2026-12-13) / sha256 / blake3 | The checksum new snapshot files carry (files name it; reads accept every kind). Set at boot of the arm, so that pass 1 writes the files pass 2 reads |

**Arms** (every arm a cold boot with `PRIME=none` and `WW_TIMING_RESTORES=1`; two samples each, interleaved
C1 A1 T1 C2 A2 T2, ~12 min per boot, ~75 min plus the optional X arm):

| Arm | `BOOT_ENV` on top of production.env | Prediction (note §4, "Built") |
|---|---|---|
| C (control: today's restore path) | `WW_TIMING_RESTORES=1 WW_PREFIX_CHECKSUM=sha256` | pass-2 last TTFT 2.5–3.5 s; disk restores serial, 0.42–0.51 s each |
| A (async, xxh3 files) | `WW_TIMING_RESTORES=1 WW_PREFIX_RESTORE_ASYNC=1` | ~1.3–1.6 s modelled for E1 with SHA-256 reads, lower with XXH3 (each read ~0.15 s instead of ~0.47 s); `restore_wait_ms` <= ~0.6 s for every client; `sync_reads` 0 |
| T (async + text cache) | `... WW_PREFIX_RESTORE_ASYNC=1 WW_AGENT_TEXT_CACHE_MIB=128` | ~0.85–1.1 s (E1 + E2); pass-2 `prepare_ms` <= 0.15 s |
| X (optional, one sample) | `WW_TIMING_RESTORES=1` (xxh3 files, synchronous restores) | C minus the hash share of each serial read: separates the checksum from E1 |

Per arm, steps 1–5 and 8–9 of "Per arm" above (P3a/P3b are optional here). Read-outs added to the table above:

| Metric | Source | Gate / use |
|---|---|---|
| Pass-2 last TTFT and every client's TTFT | `<arm>-400k2.jsonl` | A and T against the bracketing C |
| Per client: restore tier, `restore_disk_ms`, `restore_wait_ms`, `prepare_ms` | `prefix tier=` lines (`async read_ms=` on staged hits), `/metrics` `requests[]` | E1 works when every disk restore is `async` and the last client's wait is about one read, not the sum |
| `prefix_restore_async` block | `/metrics` after pass 2 | `failed` 0, `sync_reads` 0, `peak_staging_bytes` <= readers x 0.73 GB, `unused` explained |
| RAM / disk per pass-2 restore | `prefix tier=` lines | the same split as C within the noise (the flag does not change which tier holds what) |
| **Hashes:** pass-2 wave and prime outputs vs pass 1, per client | `content_sha256` / `reasoning_sha256` | equal within a boot; any difference stops the session |
| **C6 decode guard** | `long_decode.py` (step 8) | A and T within ±3 % of the bracketing C (the readers hash beside decode) |
| Essays decode waves | `*.jsonl` `aggregate_tok_s` | within ±3 % of C |
| Host RAM | `free -g` after pass 1 and pass 2 | `MemAvailable` >= 34 GiB (staging adds <= 4.3 GB transiently) |

Decision: promote `WW_PREFIX_RESTORE_ASYNC=1` (and `WW_AGENT_TEXT_CACHE_MIB=128` if T beats A by more than the noise)
into `deploy/profiles/tp2-prefill.yml` when the hashes hold and the guards are within ±3 %. `WW_PREFIX_CHECKSUM` is
already `xxh3` by default on this image (user decision 2026-12-13; CHANGELOG "Next image" lists the rollback effect).

## Round 3: O_DIRECT reads and queue pins (`feature/restore-direct`, 2026-12-13)

Built after session Y ([note §10](../../../docs/notes/context-restore-400k-2026-12-13.md#10-built-o_direct-reads-and-queue-time-pins-2026-12-13);
CPU bench only, not measured on the GPU). Run it on an image of that branch (`deploy/build-image.sh host`, then
`WW_IMAGE=white-whale:<sha>`). Production is session Y's: `WW_PREFIX_RESTORE_ASYNC=1`, `WW_TOKENIZER=fast`, XXH3 files.

**Flags** (all runtime-switchable, default off; set at boot of the arm, because pass 2 reads what pass 1 wrote and no
endpoint flushes the tier):

| Flag | Values | What it does |
|---|---|---|
| `WW_PREFIX_RESTORE_DIRECT` | 0 / 1 | Target snapshot reads with `O_DIRECT` (synchronous and asynchronous); same checks, same bytes |
| `WW_PREFIX_RESTORE_CHUNK_MIB` | 1..=1024 (64) | Size of one direct read request |
| `WW_PREFIX_RESTORE_HASH_THREADS` | 1..=16 (4) | Read workers per snapshot; the digest runs in file order on the reading thread |
| `WW_PREFIX_QUEUE_PIN` | 0 / 1 | A queued request's RAM hit is pinned until its admission |

**Arms** (every arm a held cold boot with `PRIME=none`, `WW_TIMING_RESTORES=1`, an emptied private tier; session Y's
`hold_arm.sh` with `TOKFAST` unset, since `fast` is production now; two samples each, interleaved C D Q C D Q,
~9.5 min per boot, ~60 min):

| Arm | `BOOT_ENV` on top of production.env | Prediction (note §10, estimate) |
|---|---|---|
| C (control = production) | `WW_TIMING_RESTORES=1` | pass-2 last TTFT ~0.82 s (session Y A2f); disk reads 149–167 ms each |
| D (direct) | `WW_TIMING_RESTORES=1 WW_PREFIX_RESTORE_DIRECT=1` | disk reads ~55–90 ms each (`restore_disk_ms`); last TTFT ~0.72–0.78 s |
| Q (direct + queue pin) | `WW_TIMING_RESTORES=1 WW_PREFIX_RESTORE_DIRECT=1 WW_PREFIX_QUEUE_PIN=1` | as D, and `sync_reads` 0 on every boot; the RAM / disk split no worse than D |

Per arm: steps 1–9 of "Per arm" above, as in session Y. Read-outs and gates:

| Metric | Source | Gate / use |
|---|---|---|
| **Essays pass-2 last TTFT** and every client's TTFT | `<arm>-400k2.jsonl` | D and Q against the bracketing C; promote on a gain outside the noise |
| **RAM / disk counts** of the six pass-2 restores | `prefix tier=` lines (`async read_ms=` on staged hits) | Q: no RAM hit at queue time turned into a disk read (`prefix_restore_async.sync_reads` 0) |
| Per client `restore_disk_ms`, `restore_wait_ms` | `/metrics` `requests[]` | D, Q: ~55–90 ms against C's ~150–170 ms |
| **Hashes vs pass 1** (prime and both waves, per client) | `content_sha256` / `reasoning_sha256` | equal within a boot; any difference stops the session |
| **C6 decode guard** | `long_decode.py` (step 8) | D and Q within ±3 % of the bracketing C (24 short-lived read workers beside the CPU-expert pools) |
| Essays decode waves | `*.jsonl` `aggregate_tok_s` | within ±3 % of C |
| **`/metrics` fallback counters** | `prefix_restore_direct` after pass 2 and at the end | `fallbacks` 0, `failed` 0; `reads` = the disk restores of the arm |
| `prefix_queue_pin` (Q) | `/metrics` at the end | `held` 0 after the run, `capped` reported; `taken` ≥ the RAM hits at queue time |
| Pin exercised (review 2026-12-13) | C's and D's `prefix_restore_async.sync_reads` | Q's "no synchronous fallback" means something only if C or D had one; with 0 in both, report Q as "not exercised", not as a gain |
| `prefix_restore_async` | `/metrics` after pass 2 | `failed` 0, `unused` explained, as in round 2 |
| Host RAM | `free -g` | `MemAvailable` ≥ 34 GiB |

**Identity across arms:** `prompt_tokens` and wave-1 content hashes equal across all boots (as in session Y); C6
digests equal the r82 digests. G-0 on the image with and without the two flags: cold prime, then
`C`, `P:WW_PREFIX_RESTORE_DIRECT=1,WW_PREFIX_QUEUE_PIN=1`, `C` (phases c1, `plan1`).

**Decision:** promote `WW_PREFIX_RESTORE_DIRECT=1` (and `WW_PREFIX_QUEUE_PIN=1` if Q removes a synchronous fallback or
is flat) into `deploy/profiles/tp2-prefill.yml` when the hashes hold, the fallback counters are 0 and the guards are
within ±3 %. Kill: D's disk reads not below 0.10 s (the bench's gain does not reach the engine), or C6 below −3 % on
both samples (lower `WW_PREFIX_RESTORE_HASH_THREADS` to 2 and re-run D once).

## Report

`benchmarks/reports/context-restore-<date>.md` (the session's own report):

- the §2 decomposition table of the note, refilled with these runs: A / B / C segments, n_disk, per-item costs;
- the read / hash / install split;
- P3b, M and C side by side;
- per arm, a one-line verdict on E1 / E2 / E3 / rank 4 by the note's kill rules.

Then:

- ledger open item updated;
- the note's status line;
- BENCHMARKS.md unchanged, since no production change is part of this bracket.
