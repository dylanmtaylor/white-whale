# Final White Whale vs vLLM comparison: raw session record (2026-12-08/09)

The reader version, with the side-by-side tables, per-fixture notes, correctness, "where vLLM still wins" and the full
method, is [`BENCHMARKS.md`](../../BENCHMARKS.md) at the repository root. This report is the session record: what ran,
in which order, what deviated, and the generated tables.

## Session

- **Window:** GPUs 1 and 2, 2026-12-08 20:48 – 23:38 PST. Production `dsv41-flash-rust` was stopped for the session
  (`model-cli stop`) and restored afterwards (`model-cli switch dsv41-flash-rust`). A smoke chat through LiteLLM
  (`DeepSeek V4.1 Flash (Rust TP2)` and the `(openai)` route) answered `391` to 17 × 23.
- **Interleaving:** N1, V1, N2, V2, N3, V3. One fresh boot per run: native with a fresh prefix tier, vLLM with a
  fresh LMCache disk directory (deleted after the run).
- **Drivers:** `results/agents/final-vllm-20261209/session.sh` (runs the list, stops on a fault, restores
  production) and `final.sh <run> <native|vllm>` (boot, the ten phases, teardown, key redaction). Aggregation:
  `final_tbl.py . N1 N2 N3 -- V1 V2 V3` (writes `runs.jsonl` and `tables.txt`). It reuses the r82 copies of
  `summarize.py` (native step timing and C1 steps), `prefill_tbl.py` and `needle_hash.py`.
- **Images:**
  - native `ds4-flash-rs:tp2-r82-20261208` (`sha256:715d3ba3…`, revision `19c0529`; harness `627e0f7`);
  - vLLM `dsv41-flash-1017-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b…`, vLLM nightly `5555a2d8`, recipe pack HF
    `6110453`, compose `~/llm/models/dsv41-flash-exl3.yml` sha256 `047bd9b4…`).

## Deviations from the production services

- **Native observability flags:** `DS4_STEP_TIMING=1` (host clock only) and `DS4_MOE_STATS=0`, as in every r77–r82
  bracket.
- **Native boot:** the harness container (`production.env` + `override.yml`, GPU core dumps, hang watchdog) instead of
  the model-cli container, because production keeps a persistent prefix tier.
- **Warm-up:** one 64-token chat request after boot on both engines.
- **vLLM client mode:** `--baseline` (six_streams), `--external` (long_decode) and `--no-metrics` (cold_prefill), as in
  the Dec 4 and e0 runs. `needle_hash.py` hashes `reasoning_content`, which vLLM does not return (it returns
  `reasoning`), so vLLM's needle reasoning hashes are the empty-string hash. Content hashes and hits are valid.

## Faults and incidents

None.

| Check | Result |
|---|---|
| Xid count | 519 → 519 |
| GPU cores | none |
| Fatal log lines | none |
| Hangs | none |
| `FAULT-*` files | none |
| Request errors | none |
| vLLM preemptions | 0 |

Every run ended with `rc=0`.

- **Client-check failures:** `client_failures=1` on each vLLM run. It is the prime client's exact-length check: vLLM
  renders the prompts as 403,974 tokens against the requested 404,000. Timing is unaffected.
- **Native allocation retries:** 34 / 27 / 29 `MoE allocation OOM … recovery=retry` lines, none exhausted.
- **Essays:** the native 400k essays showed two output classes across boots (N1 = N3, N2 = r82 X6's class). See
  BENCHMARKS.md, Correctness.

## Generated tables (`tables.txt`)

| Metric | Native r82 median [min–max] | vLLM median [min–max] | Native / vLLM | Winner |
|---|---:|---:|---:|---|
| Cold TTFT 60k (s, seeds a+b: 6 samples) | 4.61 [4.55–4.91] | 6.07 [4.40–8.42] | 1.32x faster | native |
| Cold prefill rate 60k (tok/s) | 13,034 [12,259–13,187] | 9,890 [7,132–13,678] | 1.32x | native |
| Cold TTFT 196k (s, seeds a+b: 6 samples) | 15.15 [14.60–15.68] | 19.60 [14.08–20.01] | 1.29x faster | native |
| Cold prefill rate 196k (tok/s) | 12,921 [12,480–13,407] | 9,987 [9,782–13,898] | 1.29x | native |
| Cold TTFT 505k (s, seeds a+b: 6 samples) | 41.45 [39.29–42.54] | 53.47 [37.72–54.45] | 1.29x faster | native |
| Cold prefill rate 505k (tok/s) | 12,192 [11,878–12,851] | 9,447 [9,274–13,396] | 1.29x | native |
| Warm exact-repeat TTFT 60k (s) | 0.052 [0.052–0.052] | 0.186 [0.185–0.189] | 3.59x faster | native |
| Warm exact-repeat TTFT 196k (s) | 0.079 [0.077–0.081] | 0.275 [0.263–0.298] | 3.50x faster | native |
| Warm exact-repeat TTFT 505k (s) | 0.103 [0.102–0.104] | 0.431 [0.400–0.521] | 4.20x faster | native |
| Six-client 404k cold prime: wall to last first token (s) | 181.2 [181.0–183.6] | 269.1 [266.5–404.6] | 1.49x faster | native |
| Prime aggregate prefill rate (tok/s) | 13,378 [13,204–13,392] | 9,007 [5,990–9,096] | 1.49x | native |
| Prime per-client TTFT mean (s) | 181.0 [180.9–183.4] | 159.1 [157.2–235.3] | 1.14x slower | vLLM |
| Prime per-client TTFT min (s) | 180.3 [180.2–182.8] | 49.1 [48.7–67.5] | 3.67x slower | vLLM |
| Prime per-client TTFT max (s) | 181.2 [181.0–183.6] | 269.1 [266.5–404.6] | 1.49x faster | native |
| Second cold 6 x 404k prefill on the same boot (C6 wave 0, s) | 181.0 [180.3–189.5] | 270.6 [267.1–414.5] | 1.50x faster | native |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 525.9 [520.7–532.2] | 392.1 [387.8–400.1] | 1.34x | native |
| C6 404k first-token delay, wave 1 after the prime (max, s) | 1.20 [1.18–1.62] | 1.85 [1.84–2.13] | 1.54x faster | native |
| C6 404k tokens per step per sequence | 4.62 [4.62–4.63] | 4.79 [4.75–4.82] | 0.96x | vLLM |
| C6 404k step from client spans (ms) | 52.8 [52.1–53.3] | 73.4 [71.8–73.6] | 1.39x faster | native |
| C6 404k native forward_ms (step timer) | 40.39 [40.01–41.99] | - | - | - |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 331.2 [330.8–331.8] | 278.5 [263.4–280.5] | 1.19x | native |
| C1 404k step (ms) | 18.68 [18.64–18.70] | 18.32 [18.15–19.16] | 1.02x slower | vLLM |
| C1 404k tokens per step | 6.19 [6.19–6.19] | 5.11 [5.05–5.12] | 1.21x | native |
| C1 404k first token, wave 1 (s) | 0.13 [0.13–0.14] | 0.43 [0.42–0.43] | 3.17x faster | native |
| 25k edits C6, measured wave (tok/s) | 733.4 [726.6–746.1] | 447.2 [439.2–457.8] | 1.64x | native |
| 25k edits C1, measured wave (tok/s) | 476.0 [470.3–476.4] | 252.3 [251.3–269.2] | 1.89x | native |
| Short decode C1, median of 6 waves (tok/s) | 430.5 [429.5–434.4] | 252.0 [251.3–258.0] | 1.71x | native |
| Short decode C4, median of 6 waves (tok/s) | 763.7 [757.7–767.8] | 450.4 [449.3–459.3] | 1.70x | native |
| Short decode C6, median of 6 waves (tok/s) | 777.7 [768.2–779.1] | 495.4 [482.5–504.4] | 1.57x | native |
| Short decode C1 first wave (tok/s) | 405.0 [402.2–410.2] | 210.9 [209.8–223.3] | 1.92x | native |
| Short decode C1 first token, median (s) | 0.06 [0.06–0.07] | 0.21 [0.21–0.22] | 3.23x faster | native |
| 400k essays pass 1: cold prime (s) | 180.6 [180.2–180.7] | 252.7 [170.6–255.0] | 1.40x faster | native |
| 400k essays pass 1: decode waves (tok/s, both waves) | 306.2 [284.2–318.0] | 132.1 [101.6–166.1] | 2.32x | native |
| 400k essays pass 2: prime (cache hit, s) | 2.6 [2.5–3.0] | 1.5 [1.4–1.5] | 1.81x slower | vLLM |
| 400k essays pass 2: decode waves (tok/s, both waves) | 325.6 [320.9–328.3] | 193.7 [186.0–204.2] | 1.68x | native |
| 400k needles: mean seconds per request | 31.5 [30.6–34.1] | 43.3 [29.2–44.1] | 1.37x faster | native |
| Boot to serving (s) | 94 [79–99] | 323 [319–334] | 3.44x faster | native |

Per-run values:
| key | N1 | N2 | N3 | V1 | V2 | V3 |
|---|---|---|---|---|---|---|
| boot_s | 79.00 | 99.00 | 94.00 | 323.00 | 319.00 | 334.00 |
| prime_last_ttft | 181.01 | 183.57 | 181.19 | 269.10 | 404.62 | 266.48 |
| prime_ttft_mean | 180.86 | 183.43 | 181.04 | 159.07 | 235.31 | 157.16 |
| prime_rate | 13391.79 | 13204.50 | 13378.19 | 9007.30 | 5990.41 | 9095.93 |
| c6_w0_ttft_max | 180.95 | 180.33 | 189.49 | 270.57 | 414.45 | 267.14 |
| c6_waves | 496.33/512.14/539.68 | 486.85/489.62/551.79 | 461.72/510.60/553.75 | 19.73/373.88/401.64 | 13.03/375.14/425.05 | 20.01/375.77/408.41 |
| c6_w1_ttft_max | 1.20 | 1.62 | 1.18 | 2.13 | 1.85 | 1.84 |
| c6_forward_ms | 40.01 | 40.39 | 41.99 | None | None | None |
| c6_step_ms | 52.75 | 53.32 | 52.07 | 73.35 | 71.85 | 73.59 |
| c6_tokens_per_step | 4.63 | 4.62 | 4.62 | 4.75 | 4.79 | 4.82 |
| c1_waves | 329.93/330.47/331.06 | 323.80/331.34/332.29 | 318.78/330.85/331.52 | 267.66/273.85/283.24 | 258.18/276.41/250.49 | 272.92/274.65/286.43 |
| c1_step_ms | 18.70 | 18.64 | 18.68 | 18.32 | 19.16 | 18.15 |
| c1_tokens_per_step | 6.19 | 6.19 | 6.19 | 5.12 | 5.05 | 5.11 |
| k25c6_waves | 802.53/746.09 | 789.78/733.36 | 779.98/726.63 | 325.17/457.82 | 318.03/439.19 | 317.62/447.22 |
| k25c1_waves | 425.13/476.37 | 422.08/476.02 | 418.82/470.27 | 264.26/251.31 | 259.66/252.33 | 253.52/269.17 |
| s1_waves | 410.15/470.70/423.32/497.70/430.51/396.56/428.48 | 404.95/465.25/427.17/497.86/434.98/396.81/433.75 | 402.16/463.10/423.41/497.08/427.44/397.37/433.61 | 209.85/251.35/258.20/258.57/261.71/250.00/257.74 | 223.26/237.02/257.02/241.55/259.48/253.69/248.93 | 210.92/250.43/261.57/247.38/242.68/253.61/256.73 |
| s4_waves | 746.63/762.24/771.83/824.98/764.49/727.56/762.99 | 746.72/768.78/771.23/832.83/766.74/732.39/762.44 | 734.45/743.76/757.72/810.04/761.23/725.55/757.74 | 460.96/455.89/445.33/454.95/453.18/443.92/435.72 | 465.21/471.78/445.64/471.58/463.38/455.17/445.84 | 458.62/455.97/452.68/426.62/469.74/448.14/419.70 |
| s6_waves | 828.35/752.74/831.18/783.91/836.55/771.47/742.16 | 826.65/756.77/826.51/784.21/832.76/774.01/742.05 | 818.85/747.94/821.50/778.16/825.70/758.17/738.14 | 494.21/507.98/505.79/478.37/487.44/497.50/493.39 | 498.30/507.95/518.29/477.51/509.51/500.92/467.23 | 510.41/486.40/482.14/472.94/492.19/467.50/482.76 |
| pa_60k_ttft | 4.61 | 4.56 | 4.55 | 6.11 | 8.42 | 6.03 |
| pa_196k_ttft | 14.85 | 14.60 | 14.86 | 20.01 | 19.54 | 19.62 |
| pa_505k_ttft | 40.03 | 39.29 | 41.90 | 54.45 | 43.76 | 53.49 |
| pb_60k_ttft | 4.88 | 4.62 | 4.91 | 6.35 | 4.40 | 5.98 |
| pb_196k_ttft | 15.44 | 15.67 | 15.68 | 19.89 | 14.08 | 19.58 |
| pb_505k_ttft | 42.54 | 41.42 | 41.47 | 54.22 | 37.72 | 53.45 |
| pw_60k_ttft | 0.05 | 0.05 | 0.05 | 0.19 | 0.19 | 0.18 |
| pw_196k_ttft | 0.08 | 0.08 | 0.08 | 0.28 | 0.30 | 0.26 |
| pw_505k_ttft | 0.10 | 0.10 | 0.10 | 0.40 | 0.52 | 0.43 |
| e400k_prime_s | 180.19 | 180.58 | 180.72 | 255.00 | 170.64 | 252.71 |
| e400k_waves | 292.20/318.00 | 303.20/317.60 | 284.20/309.30 | 105.80/159.30 | 106.40/166.10 | 101.60/157.80 |
| e400k2_prime_s | 2.50 | 3.01 | 2.63 | 1.43 | 1.46 | 1.48 |
| e400k2_waves | 324.70/328.30 | 324.10/326.50 | 320.90/327.90 | 199.20/191.20 | 204.20/196.20 | 186.00/188.60 |
| n400_ok | 5 | 5 | 5 | 5 | 5 | 5 |
| n400_s | 31.90/34.10/31.50/31.30/30.60 | 31.30/31.50/31.70/31.50/31.60 | 32.10/30.80/31.10/31.10/31.50 | 44.00/43.30/43.50/43.10/43.30 | 29.50/29.40/29.80/29.20/29.40 | 44.10/43.30/43.50/43.20/43.60 |
| n100_r68c | True | True | True | False | False | False |
| c6_preemptions | None | None | None | 0.00 | 0.00 | 0.00 |
| c1_preemptions | None | None | None | 0.00 | 0.00 | 0.00 |
| c1_accept | None | None | None | 0.82 | 0.81 | 0.82 |
| c6_accept | None | None | None | 0.75 | 0.76 | 0.76 |
| client_failures | 0 | 0 | 0 | 1 | 1 | 1 |
| xid | ('519', '519') | ('519', '519') | ('519', '519') | ('519', '519') | ('519', '519') | ('519', '519') |

Hash stability (identical across the engine's runs?):
  prime_hash         native: identical
  prime_hash         vLLM  : identical
  c6_hash            native: identical
  c6_hash            vLLM  : DIFFER (3 classes)
  c1_hash            native: identical
  c1_hash            vLLM  : DIFFER (3 classes)
  k25c6_sig          native: identical
  k25c6_sig          vLLM  : DIFFER (3 classes)
  k25c1_sig          native: identical
  k25c1_sig          vLLM  : DIFFER (3 classes)
  s1_sig             native: identical
  s1_sig             vLLM  : DIFFER (3 classes)
  s4_sig             native: identical
  s4_sig             vLLM  : DIFFER (3 classes)
  s6_sig             native: identical
  s6_sig             vLLM  : DIFFER (3 classes)
  n100_hash          native: identical
  n100_hash          vLLM  : DIFFER (2 classes)
  n400_hash          native: identical
  n400_hash          vLLM  : identical
  e400k_prime_hash   native: identical
  e400k_prime_hash   vLLM  : identical
  e400k_wave_hash    native: DIFFER (2 classes)
  e400k_wave_hash    vLLM  : DIFFER (3 classes)
  e400k2_wave_hash   native: DIFFER (2 classes)
  e400k2_wave_hash   vLLM  : DIFFER (3 classes)
  pa_60k_hash        native: identical
  pa_60k_hash        vLLM  : identical
  pa_196k_hash       native: identical
  pa_196k_hash       vLLM  : identical
  pa_505k_hash       native: identical
  pa_505k_hash       vLLM  : DIFFER (2 classes)
  pw_60k_hash        native: identical
  pw_60k_hash        vLLM  : DIFFER (2 classes)
  pw_196k_hash       native: identical
  pw_196k_hash       vLLM  : DIFFER (2 classes)
  pw_505k_hash       native: identical
  pw_505k_hash       vLLM  : DIFFER (2 classes)
  pb_60k_hash        native: identical
  pb_60k_hash        vLLM  : identical
  pb_196k_hash       native: identical
  pb_196k_hash       vLLM  : DIFFER (3 classes)
  pb_505k_hash       native: identical
  pb_505k_hash       vLLM  : identical
  N1: prime==ref True; C6 A1 rows 18/18; C1 A1 3/3; 100k needle r68c True
  N2: prime==ref True; C6 A1 rows 18/18; C1 A1 3/3; 100k needle r68c True
  N3: prime==ref True; C6 A1 rows 18/18; C1 A1 3/3; 100k needle r68c True
  N1: 25k C6 waves = e0-e2 reference 2/2
  N2: 25k C6 waves = e0-e2 reference 2/2
  N3: 25k C6 waves = e0-e2 reference 2/2
  N1: needles 400k 5/5 answers=['orchid-orchid-indigo-fjord-554', 'orchid-pepper-amber-saffron-318', 'garnet-saffron-garnet-raven-249', 'amber-cedar-kestrel-nectar-166', 'saffron-kestrel-amber-harbor-487']
  N2: needles 400k 5/5 answers=['orchid-orchid-indigo-fjord-554', 'orchid-pepper-amber-saffron-318', 'garnet-saffron-garnet-raven-249', 'amber-cedar-kestrel-nectar-166', 'saffron-kestrel-amber-harbor-487']
  N3: needles 400k 5/5 answers=['orchid-orchid-indigo-fjord-554', 'orchid-pepper-amber-saffron-318', 'garnet-saffron-garnet-raven-249', 'amber-cedar-kestrel-nectar-166', 'saffron-kestrel-amber-harbor-487']
  V1: needles 400k 5/5 answers=['orchid-orchid-indigo-fjord-554', 'orchid-pepper-amber-saffron-318', 'garnet-saffron-garnet-raven-249', 'amber-cedar-kestrel-nectar-166', 'saffron-kestrel-amber-harbor-487']
  V2: needles 400k 5/5 answers=['orchid-orchid-indigo-fjord-554', 'orchid-pepper-amber-saffron-318', 'garnet-saffron-garnet-raven-249', 'amber-cedar-kestrel-nectar-166', 'saffron-kestrel-amber-harbor-487']
  V3: needles 400k 5/5 answers=['orchid-orchid-indigo-fjord-554', 'orchid-pepper-amber-saffron-318', 'garnet-saffron-garnet-raven-249', 'amber-cedar-kestrel-nectar-166', 'saffron-kestrel-amber-harbor-487']

## Raw files

Per run `<L>` (N1–N3, V1–V3) in `results/agents/final-vllm-20261209/`:

| File | Contents |
|---|---|
| `.meta` | Phase stamps, rc per phase, Xid, fault counters |
| `.ambient` | `nvidia-smi` state before the boot |
| `.smi.csv` | Power, clocks and temperature every 5 s |
| `.vram` | Free VRAM every 2 s |
| `.env` | The container environment (no key) |
| `.prime.jsonl` | Prime |
| `.jsonl` / `-c1.jsonl` | C6 / C1 404k |
| `-c6-25k-c6.jsonl` / `-c6-25k-c1.jsonl` | 25k edits |
| `-nhash.jsonl` | 100k needles |
| `-a.jsonl` / `-w.jsonl` / `-b.jsonl` | Single prompts: seed set a, warm repeats, seed set b |
| `-short-c{1,4,6}.jsonl` | Short decode |
| `-400k.jsonl` / `-400k2.jsonl` | Essays, passes 1 and 2 |
| `-needles.jsonl` | 400k needles |
| `.metrics-<phase>.json` (native) / `.prom-<phase>.txt` (vLLM) | Engine counters per phase |
| `.server.log.gz` | Server log |
| `.lmcache-server.log` | LMCache server log (vLLM) |

`runner.log` holds the session order.
