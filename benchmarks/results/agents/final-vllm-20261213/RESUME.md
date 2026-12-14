# Session V (full vLLM re-comparison): paused 2026-12-13 19:20 PST

**Superseded 2026-12-14:** session V was re-run from scratch as six fresh arms (N1 V1 N2 V2 N3 V3) on `white-whale:4c1fe9e` in [final-vllm-20261214](../final-vllm-20261214/); its report is [final-native-vs-vllm-20261214](../../../reports/final-native-vs-vllm-20261214.md). The resume command and the provisional numbers below are kept as the record of the paused attempt; do not resume it.

Paused by the user after N1 and V1 so that session W (burst ordering + share extents) runs first; resume afterwards on the final production configuration.

| Arm | State |
|---|---|
| N1 (White Whale `white-whale:e2b992d`, sha256 4d332a96…) | complete |
| V1 (vLLM recipe image sha256 3689a42b…, compose `~/llm/models/dsv41-flash-exl3.yml` sha 047bd9b4…) | complete |
| N2 | partial: standard suite, agent turns (ud1, ud2), planning T=0 done; `N2-app-plan-t1-s1000.partial.jsonl` stopped ~1 min in |
| V2, N3, V3 | not started |

Resume (from this directory, after W; if W changed production, N1 must be re-run too):

    setsid nohup bash session.sh N2:native V2:vllm N3:native:lite V3:vllm > resume.out 2>&1 &

N2 boots fresh and overwrites its partial files. Then the table scripts, the session record, BENCHMARKS/README/FINDINGS §6, the ledger and docs/notes/benchmark-history.md.

Provisional single-run numbers (N1 vs V1; not the median of three):

| Measure | White Whale | vLLM |
|---|---:|---:|
| Cold 60k / 196k / 505k (s) | 4.68 / 15.11 / 41.30 | 3.98 / 13.17 / 36.73 (vLLM fast mode in V1) |
| Six-client 404k prime, last first token (s) | 181.5 | 362.1 |
| Warm exact-repeat 60k / 196k / 505k (s) | 0.052 / 0.082 / 0.108 | 0.175 / 0.263 / 0.417 |
| C1 / C6 404k decode (tok/s) | 331 / 547 | 273 / 394 |
| 25.6k edits C1 / C6 (tok/s) | 478 / 736 | 249 / 453 |
| Planning T=0 / T=1 (tok/s) | 186 / 171–174 | 205 / 193–195 |
| Planning C3 aggregate (tok/s) | 255 | 322 |
| Agent turns, median (s): tool / user | 0.247 / 0.245 | 0.186 / 0.254 |

Faults: none (Xid 519). Deleted during the run to keep disk free: scratch tiers `lazy-gates-20261205`, `arena-ab-20261205` (35 GiB, .kv only).
