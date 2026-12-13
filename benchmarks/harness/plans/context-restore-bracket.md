# Restoring six cached ~401k contexts: GPU bracket (plan, 2026-12-13)

**Status: not run.**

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
