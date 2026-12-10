# Head-parallel prompt attention in mixed steps: `WW_HEAD_PARALLEL_MIXED=1` (2026-12-10 08:01–10:29 PST host clock)

Acts on the [identity investigation](identity-concurrency-20261211.md): a prompt chunk that shares a scheduler step with
a decoding session takes the gathered attention path instead of the head-parallel split (`src/attention.rs:3580`), the
two paths are not bit-identical, so a request's greedy text depended on concurrent decode.

**Verdict: promoted.** `WW_HEAD_PARALLEL_MIXED=1` is in `benchmarks/harness/production.env`,
`deploy/profiles/tp2-prefill.yml` and the model-cli template; production restarted on `white-whale:28ff1bc`.

- **Identity holds:** fresh planning C3 = solo per client, 12/12 task hashes. Fresh prompts sent during a 6-client
  decode wave = their solo text, 12/12. Every r82 digest, all 36 decoder hashes and `agent_tail.sh` are unchanged.
- **Faster:** fresh prompts arriving during a 6-client decode wave reach their first token 18 % sooner in total
  (Σ TTFT 12.97 s against 15.81 / 16.13 s). Planning TTFT of requests computing > 2k rows: −18 % at C3, −27 % at C2.
- **Decode flat:** decoders' rate unchanged, C1 404k, C6 forward, 25k and the prime inside the control spread.
- **Xid 519 → 519**, no fatal lines on any boot.

## Why the gate existed

| Source | What it says |
|---|---|
| Ledger, round 7 (2026-11-28), "Head-parallel prompt attention" | One mixed-traffic run: decode 246.1 vs 260.7 / 244.2 tok/s (in the spread), cold TTFT 7.81 vs 7.44 / 7.31 s (+5–7 %), "the peer is busy with decoders' layers". The gate followed; its own A/B (185.3 vs 238.1 / 212.0 tok/s) was called run noise |
| [prompt-arrival-order note](../../docs/notes/prompt-arrival-order-2026-12-08.md) §3 | A performance choice on one sample, not a correctness one. The step issues its prompt chunk completely before the decode group, on the same streams, so the peer has no decode work to contend with. Audit of stream ordering, peer workspace, TP staging and arena: safe. The gated path also costs memory (TP staging 3.81 GiB vs 1.54 GiB after a mixed 12,288-row chunk) |
| [r80](r80-prefill-round-20261208.md) §5.2 | The mixed path already ran on the GPU under arrival order (52 mixed chunks per prime, a `WW_DECODE_ARENA_POISON=1` boot): hashes identical, poison checks clean, no Xid |
| Xid 31 | Caused by `WW_TP2_ASYNC_PEER=1` (event-ordered TP2 peer copies, ledger round 6/7: "Xid 31 in 1 of 6"). Unrelated to this flag. It stays 0: every boot's env showed `WW_HEAD_PARALLEL_MIXED=1` / `WW_HEAD_PARALLEL_PREFILL=1` / `WW_TP2_ASYNC_PEER=0` (X) and `WW_TP2_ASYNC_PEER=0` (controls) |
| Request-level OOM `split project layers.0.attn.wq_b.weight` (r80 §7) | Pre-existing in the controls too, fixed in r81 |

`WW_HEAD_PARALLEL_MIXED` is boot-only (CONFIGURATION.md "Runtime: no"), so the bracket used cold boots.

## Arms

Image `white-whale:28ff1bc`, `production.env` + `WW_STEP_TIMING=1`, cold boot, fresh private tier each. Full boots:
`warm_bracket.sh C C` (`PRIME=cold`, phases c6/c1/25k/needle: two samples), then on the held engine planning C3
(fresh), `tail_decode.py` twice (seeds 20261211 / 20261311), `agent_tail.sh` (`SERVER=external`, `SEED=777001`),
planning C2 with `--history-seed 20261309` (fresh prompts, so not a replay of C3). The light boot XL ran planning C1,
`--solo-client 1`, `--solo-client 2` (new `app_build.py` option) and the tail prompts alone (`--decoders 0`).

| Arm | Boot env | Window | Runs |
|---|---|---|---|
| Ca | (production) | 08:01–08:42 | full |
| X | `WW_HEAD_PARALLEL_MIXED=1` | 08:42–09:22 | full |
| XL | `WW_HEAD_PARALLEL_MIXED=1` | 09:22–09:47 | C1, solo client 1, solo client 2, solo tails |
| Cb | (production) | 09:47–10:29 | full |

New fixture `results/agents/head-parallel-mixed-20261211/scripts/tail_decode.py`:

- Six 25.6k code-edit decoders (`edit_scaling.py` prompts, 3,000 tokens, greedy) stream with per-event timestamps.
- Once all six decode (+2 s), three fresh random-code prompts are sent one after another (1.5 s apart, 64 tokens,
  fixed seeds, identical on every boot).
- Per prompt it records TTFT and the decoders' aggregate rate inside [send, first token]. That rate is compared with
  the same wave's rate outside every prompt window.
- A warm-up wave comes first; the two tail waves carry 1k/8k/16k and 2k/4k/12k tokens.

`agent_tail.sh` sends its tails after the wave on an idle engine, so it has no mixed steps; it is a no-change check
here.

## Identity

Planning set, greedy, per-task hash prefixes. Order: configurator, fastapi-review, rust-async, dashboard-spec.

| Run | Session sha | Client 0 | Client 1 | Client 2 |
|---|---|---|---|---|
| Solo references (XL) | C1 **`2bb91304ddcd`**, s1 `0be79b2cd3c5`, s2 `0869ebd52269` | bd69ad f2c88b 2c10e1 276dd8 | 7623a9 dfb200 d087c3 2be273 | 0e0f7a 8f64b9 18df8b 4ca57e |
| X fresh C3 | `6f0b8546ab3a` (= H1 of the identity report) | **= solo 4/4** | **= solo 4/4** | **= solo 4/4** |
| Ca fresh C3 | `8fc8cd67219c` | 7ccaf9 7acbe6 fc6f30 ab8f60 (0/4) | 48bd8e 8f699a 3c75fa 139dd6 (0/4) | 0e0f7a e2d3b3 2f6a60 5156d9 (1/4) |
| Cb fresh C3 | `8fc8cd67219c` | = Ca | = Ca | = Ca |

- The C1 reference under X is unchanged (`2bb91304ddcd`, the same as every split-on C1 since session D).
- Solo runs have no mixed steps, so their path is the same with the flag on or off; the solo references hold for both.
- C2 (history seed 20261309): X `4e6801f1c0ac`, Ca = Cb `9824c47f2503`. No solo reference for that seed; speed only.
- Tail prompts during decode (12 per arm):
  - X equals the solo text 12/12.
  - Ca and Cb equal it 11/12; the 2k prompt of seed 20262211 differs, reasoning `244ce75e` against solo `f39db827`,
    in both control boots.
- Unchanged in all three arms:
  - r82 digests: prime 6/6, C6 18/18, C1 3/3, 25k 2/2, needle 2/2, both samples;
  - the decoders' hashes in `tail_decode` (6 waves × 6);
  - `agent_tail.sh`: 6 tails and 18 wave rows.

## Speed

Fresh prompts during a 6-client decode wave (two samples per arm). "Decoder share" = the decoders' aggregate rate while
the prompt prefills, as a share of the same wave's rate outside prompt windows.

| Prompt tokens | Solo TTFT (XL) | Ca TTFT | X TTFT | Cb TTFT | Ca decoder share | X decoder share | Cb decoder share |
|---|---|---|---|---|---|---|---|
| 1,101 | 0.23 / 0.24 | 0.41 / 0.39 | 0.35 / 0.38 | 0.39 / 0.37 | 0.16 / 0.11 | 0.15 / 0.10 | 0.11 / 0.09 |
| 2,136 | 0.30 / 0.30 | 0.52 / 0.51 | 0.45 / 0.45 | 0.54 / 0.52 | 0.11 / 0.07 | 0.07 / 0.09 | 0.11 / 0.08 |
| 4,166 | 0.43 / 0.45 | 0.72 / 0.73 | 0.70 / 0.66 | 0.80 / 0.79 | 0.13 / 0.16 | 0.24 / 0.23 | 0.09 / 0.19 |
| 8,266 | 0.80 / 0.82 | 1.31 / 1.40 | **1.01 / 1.00** | 1.39 / 1.42 | 0.04 / 0.06 | 0.05 / 0.06 | 0.04 / 0.04 |
| 12,722 | 1.24 / 1.24 | 2.20 / 2.43 | **1.68 / 1.97** | 2.43 / 2.40 | 0.17 / 0.22 | 0.22 / 0.20 | 0.19 / 0.24 |
| 16,472 | 1.57 / 1.40 | 2.71 / 2.48 | **2.43 / 1.89** | 2.61 / 2.47 | 0.18 / 0.16 | 0.43 / 0.17 | 0.14 / 0.13 |
| Σ (12 prompts) | | 15.81 | **12.97** | 16.13 | | | |

- The decoders nearly stop while a prompt chunk runs in either mode: the step runs the chunk first, then the decode
  group. The split does not stall them more (shares equal or higher); it shortens the stall.
- Reference decode rate in the tail waves: 769.5 (Ca), 779.0 (X), 786.1 (Cb) tok/s. Whole-wave rate in the tail waves:
  799.8, 831.1, 804.5 tok/s. Tail-free warm-up waves: 1,034.9, 1,038.5, 1,042.3 tok/s.

Planning, fresh runs (one each; text differs between X and the controls, so these are not same-text):

| Run | Arm | Sha | Per-client decode tok/s | Aggregate tok/s | Wall s | TTFT > 2k rows computed: n, mean / median s | Σ TTFT s |
|---|---|---|---|---|---|---|---|
| C3 | Ca | 8fc8cd67219c | 106.2 109.4 101.8 | 265.9 | 898 | 65: 2.30 / 1.78 | 159.9 |
| C3 | X | 6f0b8546ab3a | 116.0 109.4 101.3 | 277.9 | 846 | 68: **1.88 / 1.42** | 136.6 |
| C3 | Cb | 8fc8cd67219c | 106.2 109.4 101.8 | 265.9 | 898 | 65: 2.30 / 1.76 | 159.7 |
| C2 | Ca | 9824c47f2503 | 134.3 134.6 | 246.6 | 687 | 30: 2.39 / 1.82 | 77.6 |
| C2 | X | 4e6801f1c0ac | 135.9 134.2 | 248.6 | 696 | 36: **1.74 / 1.41** | 69.4 |
| C2 | Cb | 9824c47f2503 | 135.5 135.8 | 248.7 | 681 | 30: 2.37 / 1.79 | 77.1 |

- X's C3 client 0 now writes C1's text, which has different lengths. Its higher rate (116.0) is not a same-text
  comparison. Clients 1 and 2 (101–109 tok/s) are flat.
- C2 per-client decode is flat (within the two controls' spread).

Guards (warm bracket, two samples per boot):

| Arm | C1 404k step ms | C6 forward ms | C6 step ms | 25k tok/s | Prime s | First C6 wave after the prime s |
|---|---|---|---|---|---|---|
| Ca | 18.72 / 18.70 | 37.23 / 37.77 | 42.27 / 42.75 | 749.3 / 751.3 | 188.1 | 207.8 |
| X | 18.68 / 18.67 | 37.39 / 37.58 | 42.71 / 42.65 | 749.2 / 751.4 | 186.9 | 207.4 |
| Cb | 18.74 / 18.70 | 37.37 / 37.66 | 42.34 / 42.51 | 750.9 / 749.5 | 187.9 | 207.3 |

All within the controls' spread. The six-stream prime has no mixed step under round-robin order (all six prompts
finish together, [arrival note](../../docs/notes/prompt-arrival-order-2026-12-08.md) §1), so it is not expected to move.

## Stability

Xid 519 before and after every boot (519 → 519). No `panic` / `error 700` / `illegal` / `CUDA error` / `FATAL` line in
any held-engine step; every warm-bracket phase passed its fault checks. The engine never died.

## Still open

The gathered path is still not bit-identical to the split. It now only serves chunks the split cannot take (≤ 128 rows,
several spans in one forward, a replay window, `head_parallel_ready` false), in solo and concurrent runs alike. A
model-free GPU layer test at the production flags (`WW_O_BF16`, split `wq_b`, grouped `wo_a`) would locate the
difference. The split path is the reference: every C1, solo and r82 reference was made on it. Session F's interleave
hash difference (`WW_PREFILL_INTERLEAVE`) is probably the same gate and should be re-measured with this flag on.

## Production

`white-whale:28ff1bc` (= `white-whale:latest`), container `white-whale`, restarted with `WW_HEAD_PARALLEL_MIXED=1`
(`model-cli stop` + `switch white-whale` after `sync`). Healthy; env `WW_HEAD_PARALLEL_MIXED=1`,
`WW_TP2_ASYNC_PEER=0`; LiteLLM `DeepSeek V4.1 Flash (Rust TP2)` answered `pong`. No `white-whale-bench` left, scratch
tiers deleted, `/home` 271G free. Rollback: drop the variable (or set 0) and restart.

Raw: [results/agents/head-parallel-mixed-20261211/](../results/agents/head-parallel-mixed-20261211/) (per arm:
`run.log`, `env`, `wb/` warm-bracket session, `c3`/`c2` (`c1`/`s1`/`s2` in XL) JSONL + transcripts + metrics + engine
logs, `td1`/`td2` (`ts1`/`ts2`) tail fixture, `at/` agent tail; `scripts/`: `full.sh`, `light.sh`, `chain.sh`,
`tail_decode.py`, `summ.py`, `table.py`).
