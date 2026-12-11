# Compose profiles

Compose profiles for **White Whale**, the native Rust + CUDA DeepSeek V4.1 Flash engine: which overlay to run, and which overlay reproduces an earlier measurement.

Every profile overlays the compose service `white-whale`. New images are tagged `white-whale:*` (`deploy/build-image.sh`). The pinned older overlays name the historical `ds4-flash-rs:*` images they were measured with ([rename note](../../docs/notes/rename-white-whale-2026-12-09.md)).

- The root [compose.yml](../../compose.yml) alone is **not** the recommended configuration: it has an 88 GiB expert cache, a 4 GiB transient pool, no cold-expert plan and `WW_TP2_ASYNC_PEER=1`.
- The production settings need the TP2 profile overlay [tp2-prefill.yml](tp2-prefill.yml). It selects `${WW_TP2_IMAGE:-white-whale:latest}`, a local moving tag built from this checkout; the published benchmarks ([BENCHMARKS.md](../../BENCHMARKS.md)) used `ds4-flash-rs:tp2-r82-20261208`.
- The other overlays below reproduce earlier or experimental images/configurations.

| Profile | Overlays after the base | Build and measurements |
|---|---|---|
| **Recommended TP2 coding profile** | [tp2-prefill.yml](tp2-prefill.yml) | Enables the promoted decode/coding settings and peer-index split; 80 GiB MoE cache, 524k context. [Full profile results](../../benchmarks/reports/default-profile-headline-20261127.md) |
| Concurrent coding with deferred cold prefill | Same three concurrent coding overlays, then [cold-prefill.yml](cold-prefill.yml) | [Cold-prefill experiment and build](../../benchmarks/reports/cold-prefill-optimization.md#build-and-activate) |
| Concurrent coding release | [decode-round2.yml](decode-round2.yml), [coding.yml](coding.yml), [concurrent-coding.yml](concurrent-coding.yml) | [Concurrent decoding](../../benchmarks/reports/concurrent-repetition.md) |
| Previous coding release | [decode-round2.yml](decode-round2.yml), [coding.yml](coding.yml) | [Coding release](../../benchmarks/reports/agent-followups.md#build-and-rollback) |
| Previous coding release with idle prefill | [decode-round2.yml](decode-round2.yml), [agentic.yml](agentic.yml) | [Tool-return latency](../../benchmarks/reports/tool-return.md#capacity-and-deployment) |
| Decode round two | [decode-round2.yml](decode-round2.yml) | [Round two](../../benchmarks/reports/decode-round-2.md#build-and-rollback) |
| Single-client output drafting | [c1-optimized.yml](c1-optimized.yml) | [Single-client decode](../../benchmarks/reports/single-client-decode.md#run-reproduce-or-roll-back) |
| Tiled attention ranking | [decode-optimized.yml](decode-optimized.yml) | [Round one](../../benchmarks/reports/decode-round-1.md#run-or-roll-back) |
| Shared prefixes with LFU | [shared-prefix-lfu.yml](shared-prefix-lfu.yml) | [Shared prefixes](../../benchmarks/reports/shared-prefix.md#full-window-rotation-and-reproduction) |
| LFU expert cache | [expert-cache-lfu.yml](expert-cache-lfu.yml) | [Expert cache](../../benchmarks/reports/expert-cache.md#running-the-candidate-on-this-workstation) |

**Historical overlays** (every row except the TP2 profile) pin images built before the `WW_*` rename.

- Those images read only the legacy `DS4_` names, so they ignore the `WW_*` settings in `compose.yml` and these files and boot on engine defaults.
- To reproduce one, convert the base and overlay files first, e.g. `python3 tools/env_rename.py --reverse compose.yml > /tmp/compose.ds4.yml` (and likewise for each overlay), and pass the converted files to Compose.

For a native comparison using the workstation vLLM drafter and prefix-tier limits, append [reference-drafter.yml](reference-drafter.yml). It:

- selects the released [DSpark](../../docs/glossary.md#dspark) with five proposals;
- disables source and output lookup;
- sets the native prefix tiers to 48 GiB RAM and 128 GiB disk.

The [recipe-prefill.yml](recipe-prefill.yml) overlay selects the optional S8B build and 128-token physical prefill chunks. [Local reference, build and controls](../../benchmarks/reports/local-vllm-prefill.md)

How to pass the setup file (`--env-file deploy/.env`, plus `deploy/bundled-cuda.env` for the self-contained image) and run the recommended profile: [setup](../../docs/setup.md). What each overlay and variable sets: [CONFIGURATION.md](../../CONFIGURATION.md#compose-files-and-profiles).
