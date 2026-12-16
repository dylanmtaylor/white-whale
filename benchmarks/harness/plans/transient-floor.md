# Plan: session transient-headroom (2026-12-15)

Bracket of `WW_TRANSIENT_FLOOR_MIB` (design: [transient headroom note](../../../docs/notes/transient-headroom-2026-12-15.md)):
does a transient floor keep ≥ 1.4 GiB free in every phase, and at what cost in misses, tok/s, prime wall time and
TTFT. Branch `feature/transient-margin`.

## Arms

The flag is runtime-switchable, but the phases that dip are the cold primes, which need a fresh tier: arms are boots
with the flag set at boot (`BOOT_ENV`).

| Boot | `WW_TRANSIENT_FLOOR_MIB` | Order |
|---|---|---|
| A1 | 0 (control = production settings) | 1 |
| B1 | 1536 | 2 |
| A2 | 0 | 3 |
| C1 | 768 (only if B1 costs outside the bands below), else B2 = 1536 | 4 |

Each boot (as session pack-1214-inv's VRAM boots, plus the 25k phase):

- image `white-whale:<sha>` of this branch (`LATEST=0`), production settings + harness pins, `WW_PREFIX_TURN_STEPS=1`
  at boot (production's schedule), `PRIME=cold` (six cold ~404k, coding prime, 25k six-edit prime), arm `C` phases
  `c6,c1,25k`;
- held: planning greedy (four tasks), planning C1 T = 1 halves A + B (seed 1000 discarded warm pass, then seed bases
  1000 and 20261210), coding guard C6 404k `--rounds 4`;
- `nvidia-smi --query-gpu=timestamp,index,memory.free,... -lms 1000 -i 1,2` from boot to release (the `nvidia-smi`
  process itself is killed at the end); min free per GPU per phase.

## Measurements and gates

| Item | Source |
|---|---|
| Min free VRAM per phase and GPU | sampler + phase windows (`vram_phases.py`) |
| Expert misses per step, tok/s (planning T = 1 both seeds, C1 404k, C6 404k, coding guard) | `/metrics` deltas (`summ.py`), harness `bracket.txt` |
| Prime wall time (six cold 404k, coding, 25k) | harness `prime <name>: <s> s` lines |
| First-token time of the 25k six-edit wave | `prime-25k.jsonl` and the arm's `25k` rows (`first_s`) |
| Recovered retries, floor pressure passes | server log (`recovery=retry`, `resource=prompt-chunk` / floor lines) |
| Identity | prime = `PRIME_REF`, coding / C6 / C1 = `A1_TURN1`, 25k = `REF25`, planning greedy `04b240a7b7a0`, T = 1 task hashes equal across arms |
| Xid | before / after every boot; a change stops the session |

Decision: promote the smallest floor that keeps ≥ 1.4 GiB free in every phase when decode tok/s stays inside ±8 % and
misses per step, prime wall time and 25k TTFT changes are stated; else report the trade-off curve.

## Rules and budget

- One session driver holds the GPU job lock (fd 9) for the whole session; every harness boot inherits it.
- GPUs 1, 2 only; `/home` ≥ 80 GiB; scratch tiers deleted after each boot.
- Image built before production stops; no build inside a timed window.
- Production restored at the end by the workstation's rotation tool (driver EXIT trap), health 200 and a chat answer.
- Budget: ~45 min per boot, 4 boots.
