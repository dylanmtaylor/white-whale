# Glossary

Short definitions of the terms the White Whale docs, reports and ledger use. Read it when a benchmark row or a
flag description uses a term you do not know. Each entry links to the place that explains it in full.

## Workloads and measurements

| Term | Meaning | More |
|---|---|---|
| <a id="c1-c6"></a>C1 / C4 / C6 | One, four or six concurrent decoding sessions | [FINDINGS](../FINDINGS.md) |
| <a id="ttft"></a>TTFT | Time to first token: from sending a request to receiving its first output token | [BENCHMARKS](../BENCHMARKS.md) |
| <a id="prime"></a>Prime | Six cold ~404k-token prompts prefilled concurrently (`tools/six_streams.py`); a benchmark session starts with it | [FINDINGS](../FINDINGS.md) |
| <a id="wave"></a>Wave | One batch of concurrent requests sent together, for example six coding sessions; the first (warm-up) wave is often cold, the next ones are measured | [harness](../benchmarks/harness/README.md) |
| <a id="404k-coding"></a>404k coding | `tools/long_decode.py` on six (or one) ~404k-token coding histories, 768 output tokens | [FINDINGS](../FINDINGS.md) |
| <a id="25k-edits"></a>25k edits | `tools/edit_scaling.py`: six (or one) 25,625-token code-edit prompts | [FINDINGS](../FINDINGS.md) |
| <a id="step"></a>Step / `forward_ms` | One speculative decode step (draft, verify, finish) / the target-forward part of it, from the engine's step timer | [FINDINGS](../FINDINGS.md) |
| <a id="round"></a>Round (`rNN`) | One numbered experiment session in the ledger, for example r75; older production image tags carry it (`tp2-r82-20261208`) | [ledger](../benchmarks/experiment-ledger.md) |
| <a id="arm"></a>Arm / control | One configuration under test / the unchanged production configuration it is compared with | [harness](../benchmarks/harness/README.md) |
| <a id="bracket"></a>Bracket | A benchmark session that runs arms between controls (A/B/A) so drift shows up; a *warm bracket* boots and primes once and flips flags at runtime | [warm bracket](../benchmarks/harness/README.md#warm-bracket-mode-warm_bracketsh) |
| <a id="identity-test"></a>Identity test | A check that an arm's outputs (greedy text hashes or output floats) are bit-identical to the control or a frozen reference | [testing](testing.md) |
| <a id="xid"></a>Xid | An NVIDIA driver error code logged by the kernel; the harness counts Xid lines before and after each session | [harness](../benchmarks/harness/README.md) |

## Engine

| Term | Meaning | More |
|---|---|---|
| <a id="tp2"></a>TP2 | The two-GPU layout: each layer's work is split across both RTX PRO 6000 Blackwell cards | [engine](engine.md#native-tp2-target) |
| <a id="owner-peer"></a>Owner / peer | The GPU that owns a layer's attention and dense weights / the other GPU | [FINDINGS](../FINDINGS.md) |
| <a id="hop"></a>Hop | A cross-GPU dependency inside a layer (a copy plus an event, later a P2P store plus a flag) | [FINDINGS](../FINDINGS.md) |
| <a id="head-parallel"></a>Head-parallel | Prompt attention with its heads split across both GPUs (`WW_HEAD_PARALLEL_PREFILL`) | [CONFIGURATION](../CONFIGURATION.md) |
| <a id="expert-cache"></a>Expert cache | Per-GPU VRAM slots that hold routed experts (`WW_MOE_CACHE_GIB`); slots grow on demand; `WW_EXPERT_EVICTION` picks the eviction order (production: `lfu`) | [engine](engine.md) |
| <a id="engram"></a>Engram tables | The model's int4 n-gram lookup tables (103 GiB), memory-mapped from the pack and read randomly; they live in the host page cache | [engine](engine.md) |
| <a id="hot-set"></a>Hot set | Experts loaded into VRAM at startup and pinned there (`WW_HOT_PIN`) | [static placement](notes/static-expert-placement.md) |
| <a id="cold-plan"></a>Cold plan | The list of experts (`WW_COLD_PLAN`, built by `tools/make_plan.py`) kept in pinned host memory instead of VRAM | [static placement](notes/static-expert-placement.md) |
| <a id="prefix-tier"></a>Prefix tier | The RAM and disk store of prompt-prefix KV snapshots; a later prompt with the same prefix restores it instead of prefilling it again | [operate](operate.md#prefix-tier-and-live-swap) |
| <a id="grid"></a>Prefix grid | Extra restore points at chunk multiples below a prompt's last full chunk (`WW_PREFIX_GRID`) | [CONFIGURATION](../CONFIGURATION.md) |
| <a id="clip"></a>Clip | A position where cold prefill ends a step; agent-turn notes add clips at assistant-turn starts (`WW_PREFIX_TURN_STEPS`) | [turn-TTFT note](notes/turn-ttft-sub-grid-2026-12-11.md) |

## Speculative decoding

| Term | Meaning | More |
|---|---|---|
| <a id="drafter"></a>Drafter | The small model that proposes tokens for the target to verify (`WW_DRAFTER`: `code`, `released` or `none`) | [engine](engine.md) |
| <a id="dspark"></a>DSpark | The checkpoint's 3-layer MTP drafter; White Whale runs it with code-tuned weights, vLLM with the released weights at k=5 | [FINDINGS](../FINDINGS.md) |
| <a id="lookup"></a>Prompt lookup | Drafting by copying the tokens that follow a matching four-gram in the request (`WW_PROMPT_LOOKUP`) | [engine](engine.md) |
| <a id="confidence-gate"></a>Confidence gate | Cuts a learned draft at the first position whose confidence is below the policy threshold (`WW_CONFIDENCE_POLICY`) | [CONFIGURATION](../CONFIGURATION.md) |
| <a id="spec-k"></a>spec-k | The learned drafter's proposal width per step (`WW_SPEC_K`) | [engine](engine.md) |
