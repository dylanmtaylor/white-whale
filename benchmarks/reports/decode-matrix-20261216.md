# Decode by concurrency and context, session decode-matrix (2026-12-16)

One GPU session on the benchmark workstation, 2026-12-16 12:10 – 14:14 PST (host clock): aggregate and per-client
decode throughput of White Whale and the author's vLLM stack at concurrency C1–C6 and five context sizes, two fresh-boot
runs per engine. For readers of the README's first table and of [BENCHMARKS.md](../../BENCHMARKS.md#decode-by-concurrency-and-context),
which carry the summary, and of the [ledger](../experiment-ledger.md).

Code: branch `session/decode-matrix-20261216` from `origin/main` `413f8512` (worktree `/tmp/ww-dm`). Plan:
[decode-matrix](../harness/plans/decode-matrix.md). Raw data:
[results/agents/session-decode-matrix-20261216/](../results/agents/session-decode-matrix-20261216/).

**Verdict:**

- **White Whale decodes faster in every one of the 30 cells**, by +25 to +118 % on the aggregate (mean of two runs per
  engine): C1 +51 to +118 %, C6 +25 to +35 %.
- **C5 on vLLM is slower than its C4 in every context and run** (331–426 against 460–606 tok/s); its C5 cells give the
  largest gaps (+99 to +116 %). The likely cause is the stack's CUDA graph sizes (untested,
  [below](#vllm-at-c5)).
- **White Whale's aggregate stops growing at C5:** C6 is within −4 to +1 % of C5 at ~25k, ~32k, ~128k and ~400k
  (~4k: +6 %).
- **Per client:** White Whale 156–602 tok/s, vLLM 73–278 tok/s across the matrix.
- **Warm first token** (free, not the goal): median 0.14–0.31 s on White Whale, 0.31–1.35 s on vLLM.
- **Run to run:** White Whale within 2.3 % on every cell (outputs bit-identical across N1 and N2); vLLM within 11.2 %
  (mean 3.9 %).
- **No faults:** Xid 0 before and after every boot, no fatal log line, hang, preemption or request error.
- **Changed during the session:** a ~25k context was added at the user's request before the first measurement; run
  V1 was replaced by V1b because one vLLM reply in V1's ~400k C6 warm-up wave failed the fixture's content check, which
  dropped that cell ([below](#what-changed-during-the-session)).
- **Host settings unchanged** from start to end: CPU socket cap 225 W, both RTX PRO 6000 at stock (LACT: no clock
  offset, no V-F curve, 600 W power limit).
- **Production at the end:** `white-whale:latest` (`413f851`, unchanged), restored with the rotation tool at 14:14 PST;
  health 200, chat direct and through LiteLLM; its environment equals the pre-session record.

## Setup

| Item | Value |
|---|---|
| Session driver | [`session.sh`](../results/agents/session-decode-matrix-20261216/session.sh): held the GPU job lock (fd 9) for each part; waited for production to be idle, stopped it with the workstation's rotation tool, ran the runs, restored it with the same tool. Part 1: `N1 V1 N2 V2` (12:11 – 13:43); part 2: `V1b` (13:45 – 14:14) |
| Run script | [`matrix.sh`](../results/agents/session-decode-matrix-20261216/matrix.sh): session cmp-1214's `final.sh` boot, page-cache handling, fault checks and teardown, with the matrix as the only fixture |
| White Whale | `white-whale:latest` = `413f851` (`sha256:9687c3a088a4`: `v1.0.0` code plus boot progress logging), production's image; production's own 182 `WW_*` values read from the running container ([native-flags.env](../results/agents/session-decode-matrix-20261216/runs/native-flags.env)), plus session cmp-1214's pins (`WW_PREFIX_TURN_STEPS=1`, `WW_IDLE_OWN_OUTPUT=1`, `WW_DEFAULT_MAX_TOKENS=65536`: production's values; `WW_MOE_STATS=0`, `WW_STEP_TIMING=1`: observability); fresh prefix tier per run. Bench env against production: no production value differs (the same 16 explicit engine defaults as session cmp-1214) |
| vLLM | [deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000) at [`03ce658b`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/03ce658b2ff77575f25a36c8bc518739d034141c) (clean): Diffbot's vLLM recipe plus its own tuning, not stock vLLM. Image `dsv41-flash-1214-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b8a15`), `compose/docker-compose.yml` unchanged plus an override that only sets a fresh `DSV41_LMCACHE_DIR` per run (deleted after it). TP2, 512k context, `--max-num-seqs 6`, DSpark k = 5, CUDA graph sizes 1 2 4 6 8 12 16 24 32 36 |
| Pack | DeepSeek V4.1 Flash 1214, Diffbot EXL3 3bpw (`/mnt/models/dsv41-flash-1214-exl3`), the same files for both |
| GPUs | GPUs 1 and 2 (RTX PRO 6000 Blackwell), port 8001, the same key; GPU 0 ran Winnow and the desktop |
| `/home` | 984 GiB free at the start and at the end |

### Host settings

Recorded by [`host_settings.sh`](../results/agents/session-decode-matrix-20261216/host_settings.sh) at each part's start,
before every run and at each part's end; all nine snapshots are equal.

| Setting | Value |
|---|---|
| CPU socket power cap | 225 W (`/sys/class/hwmon/hwmon5/power1_cap`, `amd_hsmp_hwmon`) |
| LACT (`/etc/lact/config.yaml`, sha256 `ad4424ce96036f53`) | no clock offset, no V-F curve, no clock or voltage key; power cap 600 W on both RTX PRO 6000 |
| `nvidia-smi`, GPUs 1 and 2 | power limit 600 W (enforced 600 W), max SM clock 3,090 MHz, max memory clock 14,001 MHz |
| Measured (5 s samples) | peak power 470–475 W White Whale, 538–540 W vLLM; median SM clock while busy 2,730 MHz White Whale, 2,835 MHz vLLM |

### Fixture

The 25.6k code-edit fixture (`tools/edit_scaling.py`, the client of session cmp-1214's 25.6k edit rows) scaled to each context. New
options, driven by `benchmarks/harness/decode.sh` (`FUNCTIONS`, `DISTINCT`, `MAX_TOKENS`, `PRIME`):

| Item | Value |
|---|---|
| Prompt | a Python module of N small functions, then "Rewrite func_S through func_S+40 with type hints and a one-line docstring each. Output only code." |
| Contexts | N = 112 / 700 / 894 / 3,360 / 10,080 functions; prompt tokens per client as both engines reported them: **4,095 / 25,629 / 32,807 / 131,129 / 399,929** |
| Distinct prompts | `--distinct`: every client its own module (its own first line and argument names), so no two clients share a prefix; client c asks for functions starting at (50 + 60c + wave shift) mod (N − 40), the published fixture's starts where they fit |
| Output | greedy (temperature 0), the server's default thinking (both engines think, as on the 25.6k fixture), `max_tokens` 1,500; every request must stop on length with 1,500 tokens |
| Waves per context | one untimed cold wave of the six prompts (the prime), then per client count C1 … C6: one warm-up wave and two measured waves, `VARY=7` (each wave asks for other functions; the module prefix is warm) |
| Aggregate tok/s | per wave: (generated tokens − one first token per client) ÷ (last client's last byte − first client's first token); mean of the two measured waves |
| Per-client tok/s | (1,500 − 1) ÷ (that client's last byte − its first token); mean over clients and measured waves; the slowest client per wave is listed too |
| Contexts per run | in the order ~4k, ~25k, ~32k, ~128k, ~400k, all in one boot |
| Statistic | run 1 / run 2 and their mean; Δ % = (White Whale mean − vLLM mean) ÷ vLLM mean |

- The ~25k context (700 functions) is the published fixture's module size: 25,629 tokens against the published
  25,625 (the client-specific first line).
- A module of a larger context begins with the smaller context's module of the same client, so each prime after the
  first restores the previous context's prefix. The primes' times are therefore not cold-prefill numbers (listed
  [below](#first-tokens) only for completeness); the measured waves start from warm prefixes on both engines in any
  case.
- The requested-function check (the reply contains `def func_S(`) is recorded per row in `--distinct` mode, not
  enforced (since `d17c1578`, [below](#what-changed-during-the-session)).

### Timeline (PST)

| Time | Stage |
|---|---|
| 12:10 | session start; production idle, stopped (`model-cli stop`) |
| 12:10 – 12:11 | first start aborted while N1 booted, before any request, to add the ~25k context ([`aborted-N1-start/`](../results/agents/session-decode-matrix-20261216/aborted-N1-start/)) |
| 12:11 – 12:28 | N1 (White Whale), boot to serving 79 s |
| 12:28 – 12:56 | V1 (vLLM), 298 s; replaced by V1b |
| 12:56 – 13:14 | N2 (White Whale), 94 s |
| 13:14 – 13:41 | V2 (vLLM), 311 s |
| 13:41 – 13:45 | production restored (health 200 at 13:43), then stopped again after an idle check |
| 13:45 – 14:12 | V1b (vLLM), 303 s |
| 14:12 – 14:14 | production restored, health 200 |

## Results

Rates are tokens/s. Two measured waves per cell and run; no cell is missing.

### Aggregate decode tok/s, means

White Whale / vLLM, the mean of N1 / N2 and of V1b / V2.

| Context (prompt tokens per client) | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| ~4k (4,095) | 419 / 278 | 596 / 419 | 722 / 531 | 786 / 606 | 847 / 426 | 896 / 702 |
| ~25k (25,629) | 450 / 276 | 618 / 422 | 729 / 506 | 815 / 578 | 874 / 405 | 863 / 642 |
| ~32k (32,807) | 602 / 276 | 634 / 412 | 682 / 478 | 752 / 557 | 806 / 392 | 811 / 648 |
| ~128k (131,129) | 457 / 261 | 524 / 380 | 633 / 466 | 706 / 519 | 761 / 370 | 730 / 572 |
| ~400k (399,929) | 424 / 265 | 496 / 341 | 594 / 437 | 663 / 460 | 689 / 331 | 682 / 507 |

### Aggregate decode tok/s, per run

| Context | C | White Whale N1 / N2 | White Whale mean | vLLM V1b / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|---:|
| ~4k | 1 | 418.9 / 419.4 | **419.2** | 284.8 / 270.6 | **277.7** | +51.0 % |
| ~4k | 2 | 596.2 / 596.3 | **596.2** | 433.1 / 404.1 | **418.6** | +42.4 % |
| ~4k | 3 | 723.6 / 721.3 | **722.4** | 552.4 / 510.2 | **531.3** | +36.0 % |
| ~4k | 4 | 786.8 / 785.7 | **786.2** | 625.9 / 586.1 | **606.0** | +29.7 % |
| ~4k | 5 | 844.9 / 848.1 | **846.5** | 423.0 / 428.6 | **425.8** | +98.8 % |
| ~4k | 6 | 899.7 / 891.4 | **895.6** | 708.8 / 696.1 | **702.4** | +27.5 % |
| ~25k | 1 | 449.6 / 449.6 | **449.6** | 281.6 / 270.3 | **276.0** | +62.9 % |
| ~25k | 2 | 620.0 / 615.7 | **617.9** | 427.1 / 416.1 | **421.6** | +46.6 % |
| ~25k | 3 | 728.0 / 729.3 | **728.6** | 490.8 / 521.7 | **506.2** | +43.9 % |
| ~25k | 4 | 814.2 / 815.8 | **815.0** | 576.9 / 579.1 | **578.0** | +41.0 % |
| ~25k | 5 | 868.7 / 878.9 | **873.8** | 407.0 / 403.7 | **405.3** | +115.6 % |
| ~25k | 6 | 858.8 / 867.6 | **863.2** | 639.5 / 643.8 | **641.6** | +34.5 % |
| ~32k | 1 | 601.3 / 602.8 | **602.1** | 272.5 / 279.4 | **276.0** | +118.1 % |
| ~32k | 2 | 633.6 / 634.5 | **634.1** | 419.2 / 404.8 | **412.0** | +53.9 % |
| ~32k | 3 | 682.4 / 682.4 | **682.4** | 497.1 / 458.4 | **477.8** | +42.8 % |
| ~32k | 4 | 752.0 / 751.2 | **751.6** | 568.5 / 544.6 | **556.6** | +35.0 % |
| ~32k | 5 | 806.0 / 806.3 | **806.2** | 393.7 / 389.4 | **391.5** | +105.9 % |
| ~32k | 6 | 809.6 / 812.1 | **810.9** | 650.1 / 645.0 | **647.6** | +25.2 % |
| ~128k | 1 | 456.7 / 456.4 | **456.5** | 270.0 / 251.9 | **260.9** | +75.0 % |
| ~128k | 2 | 523.2 / 524.0 | **523.6** | 380.8 / 379.0 | **379.9** | +37.8 % |
| ~128k | 3 | 633.0 / 632.0 | **632.5** | 440.1 / 492.3 | **466.2** | +35.7 % |
| ~128k | 4 | 705.7 / 705.4 | **705.6** | 525.4 / 512.2 | **518.8** | +36.0 % |
| ~128k | 5 | 762.0 / 760.6 | **761.3** | 368.8 / 372.1 | **370.5** | +105.5 % |
| ~128k | 6 | 729.7 / 729.6 | **729.7** | 587.2 / 557.1 | **572.2** | +27.5 % |
| ~400k | 1 | 424.1 / 423.2 | **423.7** | 277.6 / 252.9 | **265.3** | +59.7 % |
| ~400k | 2 | 496.1 / 495.3 | **495.7** | 350.9 / 330.8 | **340.9** | +45.4 % |
| ~400k | 3 | 594.1 / 593.8 | **594.0** | 438.8 / 435.5 | **437.1** | +35.9 % |
| ~400k | 4 | 663.2 / 663.2 | **663.2** | 472.9 / 447.5 | **460.2** | +44.1 % |
| ~400k | 5 | 689.3 / 688.1 | **688.7** | 330.6 / 332.2 | **331.4** | +107.8 % |
| ~400k | 6 | 689.2 / 673.9 | **681.6** | 495.5 / 518.1 | **506.8** | +34.5 % |

### Per-client decode tok/s

Mean over the clients of a cell and its two measured waves.

| Context | C | White Whale N1 / N2 | White Whale mean | vLLM V1b / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|---:|
| ~4k | 1 | 418.9 / 419.4 | **419.2** | 284.8 / 270.6 | **277.7** | +51.0 % |
| ~4k | 2 | 342.7 / 342.6 | **342.6** | 222.0 / 210.1 | **216.1** | +58.6 % |
| ~4k | 3 | 328.8 / 329.2 | **329.0** | 186.9 / 178.3 | **182.6** | +80.2 % |
| ~4k | 4 | 275.8 / 277.8 | **276.8** | 159.9 / 153.2 | **156.6** | +76.8 % |
| ~4k | 5 | 238.7 / 238.9 | **238.8** | 86.1 / 87.4 | **86.7** | +175.3 % |
| ~4k | 6 | 209.5 / 209.3 | **209.4** | 121.0 / 119.9 | **120.5** | +73.8 % |
| ~25k | 1 | 449.6 / 449.6 | **449.6** | 281.6 / 270.3 | **276.0** | +62.9 % |
| ~25k | 2 | 369.9 / 369.2 | **369.6** | 216.6 / 217.0 | **216.8** | +70.4 % |
| ~25k | 3 | 296.7 / 296.1 | **296.4** | 178.1 / 178.2 | **178.2** | +66.3 % |
| ~25k | 4 | 250.4 / 251.1 | **250.8** | 150.1 / 150.7 | **150.4** | +66.7 % |
| ~25k | 5 | 217.4 / 218.6 | **218.0** | 85.9 / 83.5 | **84.7** | +157.4 % |
| ~25k | 6 | 183.9 / 184.3 | **184.1** | 113.3 / 113.5 | **113.4** | +62.4 % |
| ~32k | 1 | 601.3 / 602.8 | **602.1** | 272.5 / 279.4 | **276.0** | +118.1 % |
| ~32k | 2 | 399.6 / 400.3 | **400.0** | 218.5 / 209.3 | **213.9** | +87.0 % |
| ~32k | 3 | 314.4 / 312.0 | **313.2** | 175.3 / 164.4 | **169.8** | +84.4 % |
| ~32k | 4 | 259.9 / 259.8 | **259.8** | 147.7 / 145.8 | **146.8** | +77.0 % |
| ~32k | 5 | 224.3 / 223.9 | **224.1** | 81.9 / 80.5 | **81.2** | +176.0 % |
| ~32k | 6 | 189.6 / 189.6 | **189.6** | 114.0 / 112.6 | **113.3** | +67.4 % |
| ~128k | 1 | 456.7 / 456.4 | **456.5** | 270.0 / 251.9 | **260.9** | +75.0 % |
| ~128k | 2 | 324.8 / 325.6 | **325.2** | 197.8 / 197.6 | **197.7** | +64.5 % |
| ~128k | 3 | 263.9 / 263.8 | **263.9** | 166.0 / 170.8 | **168.4** | +56.7 % |
| ~128k | 4 | 219.7 / 219.7 | **219.7** | 138.1 / 141.5 | **139.8** | +57.1 % |
| ~128k | 5 | 191.1 / 190.6 | **190.8** | 78.3 / 78.7 | **78.5** | +143.1 % |
| ~128k | 6 | 165.0 / 164.7 | **164.8** | 105.1 / 103.9 | **104.5** | +57.7 % |
| ~400k | 1 | 424.1 / 423.2 | **423.7** | 277.6 / 252.9 | **265.3** | +59.7 % |
| ~400k | 2 | 287.2 / 286.3 | **286.7** | 192.9 / 174.5 | **183.7** | +56.1 % |
| ~400k | 3 | 243.1 / 243.3 | **243.2** | 159.9 / 152.9 | **156.4** | +55.5 % |
| ~400k | 4 | 209.6 / 209.7 | **209.7** | 124.4 / 124.0 | **124.2** | +68.8 % |
| ~400k | 5 | 179.0 / 178.9 | **178.9** | 73.1 / 72.2 | **72.7** | +146.2 % |
| ~400k | 6 | 156.5 / 154.6 | **155.6** | 91.8 / 91.5 | **91.7** | +69.7 % |

### Slowest client per wave

Per-client tok/s of the slowest client in each measured wave, mean of the two waves.

| Context | C | White Whale N1 / N2 | White Whale mean | vLLM V1b / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|---:|
| ~4k | 1 | 418.9 / 419.4 | **419.2** | 284.8 / 270.6 | **277.7** | +51.0 % |
| ~4k | 2 | 298.1 / 298.1 | **298.1** | 216.5 / 202.1 | **209.3** | +42.4 % |
| ~4k | 3 | 241.2 / 240.4 | **240.8** | 184.1 / 170.1 | **177.1** | +36.0 % |
| ~4k | 4 | 202.3 / 199.5 | **200.9** | 156.5 / 146.5 | **151.5** | +32.6 % |
| ~4k | 5 | 171.9 / 172.2 | **172.0** | 84.6 / 85.7 | **85.2** | +102.0 % |
| ~4k | 6 | 152.7 / 153.8 | **153.3** | 118.1 / 116.0 | **117.1** | +30.9 % |
| ~25k | 1 | 449.6 / 449.6 | **449.6** | 281.6 / 270.3 | **276.0** | +62.9 % |
| ~25k | 2 | 312.7 / 310.5 | **311.6** | 213.5 / 208.1 | **210.8** | +47.8 % |
| ~25k | 3 | 245.4 / 244.9 | **245.2** | 163.6 / 175.5 | **169.5** | +44.6 % |
| ~25k | 4 | 203.6 / 204.0 | **203.8** | 146.4 / 144.8 | **145.6** | +39.9 % |
| ~25k | 5 | 173.7 / 175.8 | **174.8** | 82.5 / 80.7 | **81.6** | +114.1 % |
| ~25k | 6 | 145.2 / 145.2 | **145.2** | 108.1 / 108.0 | **108.0** | +34.4 % |
| ~32k | 1 | 601.3 / 602.8 | **602.1** | 272.5 / 279.4 | **276.0** | +118.1 % |
| ~32k | 2 | 322.0 / 322.5 | **322.2** | 209.6 / 202.4 | **206.0** | +56.4 % |
| ~32k | 3 | 228.7 / 228.7 | **228.7** | 171.6 / 155.3 | **163.5** | +39.9 % |
| ~32k | 4 | 188.0 / 187.8 | **187.9** | 142.1 / 138.1 | **140.1** | +34.1 % |
| ~32k | 5 | 161.2 / 161.3 | **161.2** | 79.3 / 79.3 | **79.3** | +103.4 % |
| ~32k | 6 | 134.9 / 135.3 | **135.1** | 110.1 / 107.5 | **108.8** | +24.2 % |
| ~128k | 1 | 456.7 / 456.4 | **456.5** | 270.0 / 251.9 | **260.9** | +75.0 % |
| ~128k | 2 | 264.0 / 264.5 | **264.2** | 190.4 / 189.5 | **190.0** | +39.1 % |
| ~128k | 3 | 211.0 / 210.7 | **210.8** | 146.7 / 164.1 | **155.4** | +35.7 % |
| ~128k | 4 | 176.4 / 176.3 | **176.4** | 131.4 / 133.0 | **132.2** | +33.5 % |
| ~128k | 5 | 152.4 / 152.1 | **152.3** | 74.6 / 74.9 | **74.8** | +103.7 % |
| ~128k | 6 | 122.8 / 122.8 | **122.8** | 97.9 / 95.1 | **96.5** | +27.2 % |
| ~400k | 1 | 424.1 / 423.2 | **423.7** | 277.6 / 252.9 | **265.3** | +59.7 % |
| ~400k | 2 | 253.9 / 253.4 | **253.7** | 175.5 / 169.2 | **172.3** | +47.2 % |
| ~400k | 3 | 198.0 / 197.9 | **198.0** | 151.4 / 148.8 | **150.1** | +31.9 % |
| ~400k | 4 | 165.8 / 165.8 | **165.8** | 121.6 / 118.8 | **120.2** | +37.9 % |
| ~400k | 5 | 142.3 / 142.0 | **142.2** | 69.2 / 69.5 | **69.3** | +105.0 % |
| ~400k | 6 | 117.4 / 114.8 | **116.1** | 85.8 / 86.6 | **86.2** | +34.7 % |

### First tokens

Not the goal of the session; recorded because the clients time them anyway.

| Context | Warm first token, median over C1–C6 rows (s), White Whale | vLLM | Prime, last first token (s), N1 / N2 | V1b / V2 |
|---|---:|---:|---:|---:|
| ~4k | 0.22 | 0.31 | 2.7 / 2.7 | 3.9 / 3.7 |
| ~25k | 0.14 | 0.38 | 13.2 / 13.3 | 10.8 / 10.7 |
| ~32k | 0.15 | 0.39 | 4.6 / 4.5 | 3.9 / 3.9 |
| ~128k | 0.22 | 0.65 | 49.0 / 48.9 | 43.0 / 43.0 |
| ~400k | 0.31 | 1.35 | 136.3 / 136.8 | 126.1 / 125.7 |

- Warm first token: from the request to the first streamed token, the module prefix restored (both engines report
  it as cached) and only the new edit request (~30 tokens) prefilled; with several clients it includes waiting for
  the others' restores.
- Prime: six concurrent prompts. Only the ~4k prime is cold; each later prime restores the previous context's prefix
  ([fixture](#fixture)) and prefills the rest (~21k, ~7k, ~98k and ~269k tokens per client). vLLM finishes these
  four primes 8–19 % sooner, as in session cmp-1214's cold-prefill rows; White Whale finishes the cold ~4k prime
  first (2.7 against 3.8 s).

## Observations

### vLLM at C5

- Every vLLM run is slower at C5 than at C4 in every context: aggregate 331–426 against 460–606 tok/s, per client
  73–87 against 124–157 tok/s. Each of the 30 measured C5 waves (V1, V1b, V2; five contexts; two waves) is slower
  than both C4 waves of the same run and context.
- The stack captures CUDA graphs for 1, 2, 4, 6, 8, 12, 16, 24, 32 and 36 tokens per step
  (`--cudagraph-capture-sizes`, `cudagraph_mode` `FULL_DECODE_ONLY`). With DSpark k = 5 a decode step carries 6
  tokens per sequence: C1–C4 and C6 fill 6, 12, 18 (padded to 24), 24 and 36 rows; C5 fills 30, which pads to 32, not
  a multiple of 6.
- Likely cause (untested): C5 steps do not run as full decode graphs. A capture size of 30 in that repository would
  test it.
- The C5 cells therefore show the largest gaps (+99 to +116 %); the C4 and C6 cells are the better guide to vLLM's
  scaling.

### White Whale from C5 to C6

- The aggregate grows from C1 to C5 in every context, then stays flat: C6 against C5 −1.2 % (~25k), +0.6 % (~32k),
  −4.1 % (~128k), −1.0 % (~400k); +5.8 % at ~4k.
- Per client, C6 is 12–16 % below C5 in every context, so the sixth client costs the other five about as much as it
  adds.
- In session cmp-1214 the shared-module 25.6k edits reached 874.6 tok/s at C6; here the distinct-module ~25k C6
  cell is 863.2 (C5 873.8).

### Content and thinking

- Both engines think on this fixture (server default) and decode different texts: White Whale's greedy outputs are
  identical across N1 and N2 (315 of 315 rows, warm-up waves included), vLLM's differ from run to run (0 of 315 rows
  equal between V1b and V2) and from White Whale's.
- Reasoning tokens per request (mean of the measured rows, C1–C6): White Whale 389–623, vLLM 349–606 across the
  contexts ([summ.txt](../results/agents/session-decode-matrix-20261216/summ.txt)). Reasoning drafts worse than
  code, so part of a cell-to-cell difference within one engine is content, not context.
- White Whale's C1 rate is not monotonic in the context (419 / 450 / 602 / 457 / 424 tok/s): the five modules ask
  for different functions, and the ~32k request happens to draft well (it has the fewest reasoning tokens, 389).
- One vLLM reply (V1b, ~400k C5, second measured wave) spent all 1,500 tokens on reasoning and wrote no code; it is
  counted like the others (the length is what the cell measures).

### Page cache

Share of the two Engram shards (47 and 48, 55.5 GB each) in the page cache, from `fincore` snapshots. As in session
cmp-1214, both shards were read once (`cat` to `/dev/null`) after the engine reported serving and before its warm-up
request, for every run.

| Run | At serving | After the shard read | After ~4k | ~25k | ~32k | ~128k | ~400k | Shard read (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N1 | 99.7 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 3.1 |
| V1 (replaced) | 0.0 % | 6.5 % | 10.9 % | 17.6 % | 19.9 % | 26.9 % | 38.2 % | 15.9 |
| N2 | 87.2 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 22.8 |
| V2 | 0.0 % | 7.4 % | 11.9 % | 18.2 % | 20.7 % | 27.5 % | 38.6 % | 17.0 |
| V1b | 0.0 % | 10.3 % | 14.2 % | 20.6 % | 22.8 % | 29.4 % | 34.9 % | 14.7 |

- The read did not stay resident beside vLLM (6.5–10.3 % right after it), as in session cmp-1214; vLLM's own lookups
  brought the tables to 35–39 % by the end of a run. White Whale found them 87–100 % resident and the read completed
  them.
- So the vLLM cells ran with most Engram rows read from NVMe. Its NVMe Engram gather is part of every decode step; how
  much a warm cache would change its decode rate was not measured here.

### Run-to-run spread

Spread = |run 1 − run 2| ÷ mean, aggregate tok/s, over the 30 cells.

| Engine, runs | Largest | Mean |
|---|---|---:|
| White Whale, N1 / N2 | 2.3 % (~400k C6), then 1.2 % (~25k C5) | 0.3 % |
| vLLM, V1b / V2 | 11.2 % (~128k C3), 9.3 % (~400k C1), 8.1 % (~32k C3) | 3.9 % |
| vLLM, V1 / V2 (29 cells) | 8.5 % (~128k C3) | 3.9 % |

- The replaced run V1 lies within −6.8 to +5.0 % of the V1b / V2 mean in its 29 cells (mean −1.1 %); with V1 in
  place of V1b the matrix would read the same within the vLLM spread.

## What changed during the session

| When | Change | Why |
|---|---|---|
| 12:11, before any request | First start aborted while N1 booted; ~25k context (700 functions) added; restarted | The user asked for a ~25k context matching the published 25.6k fixture, keeping ~32k if the session stayed under ~6 h |
| 12:56 (V1's ~400k C6) | The ~400k C6 cell of V1 failed: in its warm-up wave one reply (client 1, `func_110`) did not contain the requested function, and `edit_scaling.py` then raised, so the cell's measured waves never ran | Fixture check, not an engine fault: the length check passed; V1b shows the same kind of reply (all reasoning) |
| 13:01 (`d17c1578`) | `--distinct` records the requested-function check per row (`first_function_present`) instead of failing the wave; the published fixture still enforces it | A decode-speed cell should not depend on what a reply writes; N2's ~25k–~400k and the later runs used it, no White Whale row ever missed the function |
| 13:45 – 14:12 | V1b: a fresh vLLM run with the same script replaces V1, so both vLLM runs have every cell | Every engine run has the same cells; V1's 29 cells are listed [above](#run-to-run-spread) |

The interleave is therefore N1, V1 (replaced), N2, V2, V1b.

## Faults, disk, Xid

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after every boot (both parts) |
| Fatal log lines, hangs, request errors, vLLM preemptions | none |
| White Whale MoE allocation OOM retries | 12 lines per run, all recovered (`exhausted=0`) |
| Client failures | V1: the ~400k C6 cell ([above](#what-changed-during-the-session)); none in N1, N2, V2, V1b |
| `/home` free | 984 GiB at the start and the end (prefix tiers and LMCache directories deleted after each run) |
| Production | down 12:10 – 13:43 and 13:45 – 14:14 PST (restored in between for 2 minutes) |

## Production at the end

| Item | Value |
|---|---|
| Container / image | `white-whale` on `white-whale:latest` (`sha256:9687c3a088a4`, `413f851`), unchanged; started by `model-cli switch white-whale` (`MODEL_CLI_NO_UPDATE=1`) |
| Health | `/health` 200; chat direct and through LiteLLM (`DeepSeek V4.1 Flash` and `DeepSeek V4.1 Flash (Rust TP2)`): `finish: stop` ([production-after-chat.json](../results/agents/session-decode-matrix-20261216/production-after-chat.json), [Rust route](../results/agents/session-decode-matrix-20261216/production-after-chat-rust-route.json)) |
| Settings | the container's `WW_*` / `CUDA_*` environment equals the pre-session record ([before](../results/agents/session-decode-matrix-20261216/runs/production-before.env), [after](../results/agents/session-decode-matrix-20261216/runs/production-after.env)) |
| vLLM | container `dsv41-flash-exl3` down; `~/.cache/dsv41-flash-1214-exl3` kept (its own `lmcache/` tier untouched; the per-run tiers deleted) |
| Images built | none |

## Raw data

[`results/agents/session-decode-matrix-20261216/`](../results/agents/session-decode-matrix-20261216/):

- `run.log` (the driver), `session.sh`, `matrix.sh`, `host_settings.sh` with every snapshot, `NOTES.txt`;
- `runs/`: per run `<run>.meta`, `.env` / `.envdiff`, `.ambient`, `.smi.csv`, `.server.log.gz`, `host-state-<run>-<stage>.txt`,
  `/metrics` or vLLM Prometheus snapshots, and per context `<run>-<ctx>-prime.jsonl`, `<run>-<ctx>-c1.jsonl` …
  `-c6.jsonl` (every wave, every row, with hashes and timestamps), `.summary`, `.vram`;
- tables: [`analysis/decode_matrix.py`](../harness/analysis/decode_matrix.py) → [`tables.md`](../results/agents/session-decode-matrix-20261216/tables.md),
  [`matrix.json`](../results/agents/session-decode-matrix-20261216/matrix.json); extras [`summ.py`](../results/agents/session-decode-matrix-20261216/summ.py) →
  [`summ.txt`](../results/agents/session-decode-matrix-20261216/summ.txt).
