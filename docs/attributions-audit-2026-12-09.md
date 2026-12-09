<!-- status: record
conclusion: Third-party code and license audit behind THIRD_PARTY_NOTICES.md.
link: ../THIRD_PARTY_NOTICES.md
-->
# Attributions audit (2026-12-09)

Scope: every third-party or derived piece of code and data in the tree (benchmark results excluded), the Rust crates in
`Cargo.lock`, and the notices they require. The engine stays MIT. CPU-only audit (no GPU, no containers). The resulting
notices are in `THIRD_PARTY_NOTICES.md`; the README gained an "Acknowledgements" section next to "License".

## Inventory

| Item | Upstream, version | License | Where in the tree (evidence) | Notice before | After |
|---|---|---|---|---|---|
| DeepSeek tool prompt | DeepSeek-V4.1-Flash-1017 | MIT, (c) 2023 DeepSeek | `src/tool_prompt.txt` (verbatim, `include_str!` at `src/chat.rs:448`), `src/tool_prompt.LICENSE:3`, `LICENSE:4` | yes (LICENSE) | yes, plus section in notices |
| DeepSeek prompt format | checkpoint `encoding/encoding.py` | MIT | `src/chat.rs:2-3` (rendering), `src/chat.rs:828` (tested against the pack's `encoding/tests` fixtures) | no | notices section, SPDX line `src/chat.rs:1` |
| DeepSeek-V4.1-Flash-1017 weights, tokenizer, DSpark drafter and confidence/Markov heads | [HF](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) @ `08c8657f` (`license: mit`) | MIT | loaded at run time from `/mnt/models/dsv41-flash-exl3` (pack `LICENSE` = DeepSeek MIT 2023); not in the repo or image | no | notices section with MIT text |
| Model architecture | checkpoint `inference/` reference (Python) | MIT | Rust/CUDA implementation follows it; no code copied | no | stated in notices |
| Diffbot EXL3 pack (weights, Engram tables) | [HF](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000), recipe files @ `6110453b` (head `df0e545f`) | MIT (`license: mit`; pack `LICENSE` is DeepSeek's, recipe `LICENSE` is Diffbot's) | run-time data | partly (recipe MIT text only) | full section |
| Diffbot `drafter-code-k7` | same pack | MIT | `src/runtime.rs:1681`, `src/prefix.rs:230`; Diffbot's KL fine-tune of DeepSeek's released DSpark head (`drafter-code-k7/README.md`) | no | yes |
| Diffbot recipe prefill kernel `dof_gemm.cu` | same pack | MIT, (c) 2026 Diffbot | fetched at build time with `recipe-prefill`: `build.rs:34-60`, SHA-256 pinned `tools/prepare_recipe_kernel.py:8-19`, included `native/recipe_prefill.cu:16` | yes | yes, SPDX line `native/recipe_prefill.cu:1` |
| Diffbot `cpuexp` runtime | same pack, `recipe/cpuexp/` | MIT, (c) 2026 Diffbot | dlopened at run time (`native/cpuexp.cu:140`), not linked; mailbox structs and publish/combine protocol mirror `cpuexp_mbox.h` (`native/cpuexp.cu:1-12, 27-40`) | no (implicit) | yes, SPDX line `native/cpuexp.cu:1` |
| ExLlamaV3 EXL3 codebook decode | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) @ `5be88657` | MIT, (c) 2025 Turboderp | `native/moe.cu:43-76` reproduces `quant/codebook.cuh` (`0x83dcd12d` MUL1, `0xcbac1fed`/`0x8fff8fff`/`0x3b603b60` MCG, `0x1eee`/`0xc931`); `tools/check_moe.py:52,56` (NumPy reference); recipe `kernels/xmoe` headers in `recipe-prefill` builds | text present but scoped to the recipe kernel only | scope extended; SPDX lines `native/moe.cu:1`, `tools/check_moe.py:6` |
| vllm-exl3 plugin | vcruz305/vllm-exl3 | AGPL-3.0-only | **not used**: no engine file references `vllm-exl3`/`exl3_cpu_speedups` (grep over src, native, tools, tests, deploy) | n/a | stated as not used |
| FlashInfer SM120 sparse MLA prefill | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) @ `946200de` | files BSD-3-Clause (NVIDIA 2026); repository Apache-2.0 with NOTICE | not vendored: `build.rs:61-103` hash-checks `tools/flashinfer-sm120.sha256`, extracts the launchers; compiled by `native/flash_mla.cu:11,33` with `flashinfer-prefill` | BSD text yes; URL, commit, Apache NOTICE no | NOTICE verbatim + Apache-2.0 text, SPDX line `native/flash_mla.cu:1` |
| DeepGEMM `sm120_fp8_mqa_logits` | [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | MIT, (c) 2025 DeepSeek | `native/attention_mqa.cuh:1-2` (port), included at `native/attention_score.cuh:494`; reference header hash `docs/testing.md:64` | yes | URL + provenance, SPDX line `native/attention_mqa.cuh:1` |
| FlashMLA | [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) @ `98cea922` (head at audit) | MIT | **no FlashMLA code in the tree.** `benchmarks/reports/r80-prefill-round-20261208.md:43` and `benchmarks/experiment-ledger.md:649` say "vendored FlashMLA prefill kernel", but `sparse_mla_prefill_mg_dual_kernel` is FlashInfer's (BSD-3, NVIDIA), compiled from the pinned FlashInfer sources; it follows FlashMLA's KV ABI and sink convention (FlashInfer `kv_cache_traits.cuh`, `prefill_mg_kernel.cuh:1058`) | no | credit-only section with MIT text; README credit |
| CUB (CCCL 3.5.0, CUDA 13.5) | NVIDIA CUDA Toolkit | BSD-3-Clause (header SPDX) | `cub::BlockRadixSort` etc. in `native/attention_index.cuh:46,83,153,174,209,283-301`, `attention_cp_index.cuh:146`, `attention_index_batch.cuh:146-461` | no | BSD-3 notice reproduced |
| CUDA runtime, cuBLAS, cuBLASLt, NVTX | NVIDIA CUDA Toolkit | CUDA Toolkit EULA | dynamic link `build.rs:179`; `native/prefill_dense.cuh:3`; `native/moe.cu:5` (NVTX3, header-only, Apache-2.0 WITH LLVM-exception); the host-binary image ships only the binary (`Dockerfile`), but the self-contained image (`deploy/Dockerfile.source`, added later on `chore/portability`) bundles the unmodified `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13` (EULA §1.1.2 / Attachment A, still not MIT) | no | stated (no notice needed) |
| Engram int4 lookup | own CUDA (`native/engram.cu`); the vLLM Triton kernel / `~/llm/patches/dsv41-engram-nvme` are not copied | MIT (own) | `native/engram.cu:1-2` | n/a | n/a |
| vLLM | reference implementation only | Apache-2.0 | no copied code; `src/decode_graph.rs:30,114` only borrows vLLM's capture-size list (numbers, not code) | n/a | README credit |
| LMCache | used by the vLLM reference only | Apache-2.0 | no code in the engine | n/a | README credit |
| `tokenizers` crate (+ `onig_sys`/Oniguruma, `esaxx-rs`) | crates.io 0.22.2 | Apache-2.0 (Oniguruma BSD-2-Clause, esaxx/sais MIT) | `Cargo.toml:21`, `src/chat.rs:10` | no | Rust section; Oniguruma text reproduced |
| Datasets (GSM8K, HumanEval) | openai/grade-school-math, openai/human-eval | MIT | **not committed**: `benchmarks/harness/quality.sh:11-14` runs an external probe with `EVALDATA` outside the repo | n/a | n/a |
| Needle fixtures | synthetic (`tools/needles.py:1-12`, random words/codes) | own | `tools/needles.py`, `tools/needle_hash.py` | n/a | n/a |
| nsys/ncu/perf analysis scripts, micro-benchmarks | original | own | `benchmarks/harness/analysis/*.py`, `benchmarks/micro/*.cu` (no third-party headers or markers found) | n/a | n/a |

## Rust crates

`cargo metadata --format-version 1 --locked --filter-platform x86_64-unknown-linux-gnu`: 152 registry crates (170 without
the platform filter; the extra Windows/WASI/UEFI crates are not built, among them two with `LGPL-2.1-or-later` as one
option). Counts by declared expression (equivalent spellings merged):

| License expression | Crates |
|---|---:|
| MIT OR Apache-2.0 | 105 |
| MIT | 31 |
| Apache-2.0 | 4 (`tokenizers`, `esaxx-rs`, `spm_precompiled`, `sync_wrapper`) |
| Apache-2.0 OR MIT OR Zlib | 2 |
| Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | 2 |
| BSD-2-Clause OR Apache-2.0 OR MIT | 2 |
| Unlicense OR MIT | 2 |
| (MIT OR Apache-2.0) AND Unicode-3.0 | 1 (`unicode-ident`) |
| Apache-2.0 OR BSL-1.0 | 1 (`ryu`) |
| MIT AND BSD-3-Clause | 1 (`matchit`) |
| Zlib | 1 (`foldhash`) |

Flagged: none (no GPL/LGPL/MPL/SSPL/custom terms in the built set; every choice includes a permissive option). Needing a
reproduced text beyond the list: `matchit` (httprouter BSD-3), `unicode-ident` (Unicode-3.0), and `onig_sys`, whose
declared license is MIT but which compiles the bundled Oniguruma C library (BSD-2-Clause) unless `RUSTONIG_SYSTEM_LIBONIG`
is set. No crate source under `~/.cargo/registry` has a NOTICE file. The MIT and Apache-2.0 crates are listed by name and
version; their texts are in the crates' sources. If binaries are ever distributed outside this workstation, a generated
bundle of every crate's MIT copyright line (e.g. `cargo about`) would be the complete form.

## What was added

- `THIRD_PARTY_NOTICES.md`: rewritten as a summary table plus sections for DeepSeek (tool prompt, prompt format, model,
  MIT text), the Diffbot pack (weights, drafter, recipe kernel, cpuexp protocol, the AGPL plugin not used), ExLlamaV3 (scope
  extended to `native/moe.cu` and `tools/check_moe.py`, commit), FlashInfer (commit, not vendored, repository NOTICE
  verbatim), DeepGEMM (URL, provenance), FlashMLA (credit only, MIT text), CUB (BSD-3), CUDA libraries (EULA), the Rust
  crate list grouped by license, the Oniguruma, httprouter and Unicode texts, and the Apache-2.0 text. The four license
  texts that were already there are kept verbatim.
- Header comments (comment-only, on the existing first line so no `__LINE__` call site moves): `native/attention_mqa.cuh`,
  `native/flash_mla.cu`, `native/moe.cu`, `native/cpuexp.cu`, `native/recipe_prefill.cu`; one comment line in
  `tools/check_moe.py` and `src/chat.rs`.
- README: "Acknowledgements" section before "License" (License wording unchanged).

## Verification

- `cargo check --locked --features recipe-prefill,flashinfer-prefill` (`CUDA_VISIBLE_DEVICES=`, `CUDA_HOME=/usr/local/cuda`,
  `WW_FLASHINFER_DIR=~/.cache/flashinfer-946200de-handoff`, `CARGO_TARGET_DIR=/tmp/ds4-attrib-target`) passes; build.rs
  compiled all 18 native objects before and after the edits. `cuobjdump -sass` of every object is identical before and after,
  and so is the host disassembly of the edited objects (the raw `.o` files differ in every object, edited or not, only by
  nvcc's per-compile module identifiers).
- `python3 -m unittest discover -s tests` passes.
- Follow-up done 2026-12-09 (commit 6b51707): the r80 report and ledger wording "vendored FlashMLA" now reads
  "adapted FlashInfer sparse-MLA (FlashMLA layout)".
