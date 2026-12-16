# Third-party notices

White Whale (crate and binary `white-whale`) is MIT licensed (see `LICENSE`). This file lists the third-party code that is compiled into
the engine or that engine source files are derived from, the model data the engine loads at run time, and the Rust crates
in `Cargo.lock`, with the license texts that those licenses require to accompany source or binary copies. The audit behind
this file, with file and line evidence for every item, is `docs/attributions-audit-2026-12-09.md`.

| Component | Upstream, version | License | Where it is used |
|---|---|---|---|
| DeepSeek tool prompt and prompt format | DeepSeek-V4.1-Flash-1017 and -1214 `encoding/encoding.py` | MIT | `src/tool_prompt.txt` (verbatim from 1017, `src/tool_prompt.LICENSE`); `src/chat.rs` follows the 1214 `encoding.py`, tested against golden outputs generated from it (`tools/gen_encoding_goldens.py`) |
| DeepSeek-V4.1-Flash-1214 model | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) @ `1589ebaa` | MIT | Loaded at run time, not distributed (served since `v0.2.0`) |
| DeepSeek-V4.1-Flash-1017 model | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) @ `08c8657f` | MIT | Loaded at run time, not distributed |
| Diffbot 1214 EXL3 pack and recipe | [diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000) @ `aae4c056` | MIT | Weights and the released DSpark head loaded at run time (since `v0.2.0`); `recipe-prefill` compiles the same `recipe/kernels/xmoe_do_i8/dof_gemm.cu` (byte-identical to 1017's); `native/cpuexp.cu` speaks its `cpuexp` mailbox protocol |
| Diffbot EXL3 pack and recipe (1017) | [diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000) @ `6110453b` | MIT | Weights and `drafter-code-k7` loaded at run time; `recipe-prefill` compiles `recipe/kernels/xmoe_do_i8/dof_gemm.cu`; `native/cpuexp.cu` speaks the recipe's `cpuexp` mailbox protocol and dlopens its runtime |
| ExLlamaV3 | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) @ `5be88657` | MIT | EXL3 codebook decode in `native/moe.cu` and `tools/check_moe.py`; the recipe kernel's `kernels/xmoe` headers (`recipe-prefill`) |
| FlashInfer SM120 sparse MLA | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) @ `946200de` | BSD-3-Clause (files), Apache-2.0 (repository, NOTICE below) | `flashinfer-prefill` compiles the hash-pinned sources through `native/flash_mla.cu` |
| DeepGEMM | [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | MIT | `native/attention_mqa.cuh` ports `sm120_fp8_mqa_logits` scheduling |
| FlashMLA | [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) | MIT | No FlashMLA source is included; credited for the sparse-MLA KV layout and sink conventions FlashInfer's kernel follows |
| CUB (CUDA Toolkit / CCCL 3.5.0) | NVIDIA CUDA Toolkit 13.5 | BSD-3-Clause; the `cub::DeviceTopK` headers are Apache-2.0 WITH LLVM-exception | Header templates (`cub::BlockRadixSort`, `DeviceTopK`, ...) compiled into `native/attention*.cu*` |
| NVTX3 | NVIDIA CUDA Toolkit 13.5 (`nvtx3/`) | Apache-2.0 WITH LLVM-exception | Header-only, compiled into `native/moe.cu` (NVTX ranges) |
| CUDA runtime, cuBLAS, cuBLASLt | NVIDIA CUDA Toolkit 13.5 | NVIDIA CUDA Toolkit EULA (not MIT) | Dynamically linked. The host-binary image (`Dockerfile`) mounts the host toolkit and ships none of them; the self-contained image (`deploy/Dockerfile.source`) bundles unmodified `libcudart.so.13`, `libcublas.so.13` and `libcublasLt.so.13`, redistributable under the EULA (§1.1.2 Distribution Requirements, Attachment A §2.6) |
| LiteLLM (optional integration) | [BerriAI/litellm](https://github.com/BerriAI/litellm) v1.109.0 | MIT (outside its `enterprise/` directory) | `integrations/litellm-context-errors/apply.py` quotes short excerpts of `litellm/proxy/common_request_processing.py` and `litellm/proxy/_types.py` to patch them |
| Rust crates | crates.io, `Cargo.lock` | see "Rust dependencies" | Statically linked |

## DeepSeek (tool prompt, prompt format, model)

`src/tool_prompt.txt` is DeepSeek's tool prompt, reproduced verbatim (license copy in `src/tool_prompt.LICENSE`). The prompt
rendering in `src/chat.rs` follows the checkpoint's reference `encoding/encoding.py` and is tested against its fixtures. The
model architecture follows DeepSeek's reference `inference/` code in the checkpoint (no code copied). The DeepSeek-V4.1-Flash-1017
weights, tokenizer and DSpark drafter are DeepSeek's (Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision
`08c8657f02291e11b6f6b63e0e16014f8e748518`, `license: mit`). The weights are not part of this repository or its image.

Since `v0.2.0` the engine serves DeepSeek-V4.1-Flash-1214 (Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash-1214`, revision
`1589ebaad349c28fa53ee02584ff0b48c1728522`, `license: mit`, the same MIT license and copyright notice below). Its prompt
rendering follows the 1214 checkpoint's `encoding/encoding.py` (grounding markers as control tokens in assistant text and
tool-call arguments), checked against golden outputs that `tools/gen_encoding_goldens.py` generates from that file.

MIT License

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Diffbot EXL3 pack and recipe

Hugging Face `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` (`license: mit`; recipe files at revision
`6110453b901e4b51da66f539f3802b5c7f18e8e8`, repository head `df0e545f` at the time of the audit). The engine loads its EXL3
3-bit routed experts, Engram tables and the optional `drafter-code-k7` DSpark head (Diffbot's fine-tune of DeepSeek's
released head) at run time; none of them are distributed here. Builds with the Cargo feature `recipe-prefill` compile the
pack's `recipe/kernels/xmoe_do_i8/dof_gemm.cu` (SHA-256 pinned in `tools/prepare_recipe_kernel.py`), which includes
ExLlamaV3 device headers. `WW_CPU_EXPERTS=1` dlopens the recipe's `cpuexp` runtime (built by the user from the pack), and
`native/cpuexp.cu` reproduces its mailbox layout (`recipe/cpuexp/cpuexp_mbox.h`) and publish/combine protocol. The pack's
`recipe/patches/vllm-exl3/` (AGPL-3.0-only) is not used by the engine.

Since `v0.2.0` the engine serves Diffbot's 1214 pack, Hugging Face `diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`
(`license: mit`, revision `aae4c05689a832b9e9c2ab682c4674a1537bd6a2`; its `recipe/LICENSE` is the same MIT license and
copyright notice below). The same uses apply: EXL3 experts, Engram tables and the pack's released DSpark head are loaded at run
time and not distributed; `recipe-prefill` compiles the pack's `recipe/kernels/xmoe_do_i8/dof_gemm.cu`, byte-identical to the
1017 pack's; the 1214 pack ships no `drafter-code-k7`; its `recipe/patches/vllm-exl3/` is not used.

MIT License

Copyright (c) 2026 Diffbot

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## ExLlamaV3

https://github.com/turboderp-org/exllamav3, commit `5be886578ec80324c2c715269387be2058724b6e` (the commit the Diffbot recipe's
trimmed `kernels/xmoe` copy is based on). `native/moe.cu` reimplements the EXL3 trellis codebook decode (the MUL1 and MCG
multipliers and bit operations of `quant/codebook.cuh`) for its own tile layout, and `tools/check_moe.py` reproduces it in
NumPy as a reference; `recipe-prefill` builds compile the recipe's copies of the ExLlamaV3 headers.

MIT License

Copyright (c) 2025 Turboderp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## FlashInfer SM120 sparse MLA (optional flashinfer-prefill build)

https://github.com/flashinfer-ai/flashinfer, commit `946200de1ae94fc93fdd0926f0a13afd1fa7f0f1`. The sources are not
vendored: `build.rs` checks them against `tools/flashinfer-sm120.sha256`, extracts the launch templates of
`csrc/sparse_mla_sm120_prefill.cu` and compiles them with `native/flash_mla.cu`, so a `flashinfer-prefill` binary contains
FlashInfer code. The files carry the BSD-3-Clause notice below; the repository as a whole is Apache-2.0 (text at the end of
this file) with this NOTICE:

```
FlashInfer
Copyright 2025-2026 NVIDIA
Copyright 2023-2026 FlashInfer community (https://flashinfer.ai/)

-------------------------------------------------------------------------------------------------
Some of the code in this project are adapted from other open-source projects with different
licenses. This product also bundles some third-party components under other open source licenses.
See licenses/ for text of these licenses.
```

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## DeepGEMM SM120 MQA scheduling

https://github.com/deepseek-ai/DeepGEMM. `native/attention_mqa.cuh` is a port of `sm120_fp8_mqa_logits<32,128,false,4,128,2,3,188,128,256,float>`
(scheduling and MMA geometry) as installed in the vLLM reference image (header SHA-256
`6f6dbf1158c2e5571bb90835a673f74cfc64f4c28e22a0f3f77ce73c554d702c`, see `docs/testing.md`).

MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## FlashMLA (credit only)

https://github.com/deepseek-ai/FlashMLA (head `98cea9223f942d0dac14e19a7151da860207d169` at the time of the audit). No FlashMLA
source is compiled into the engine. FlashInfer's SM120 sparse-MLA kernel follows FlashMLA's KV-cache ABI and attention-sink
convention; the kernel itself is FlashInfer's (above).

MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## CUB (NVIDIA CUDA Toolkit)

CUB 3.5.0 headers from the CUDA Toolkit 13.5 (CCCL) are instantiated in the attention and index kernels. Most CUB headers
carry the BSD-3-Clause notice below; the `cub::DeviceTopK` headers (`cub/device/device_topk.cuh`, `cub/agent/agent_topk.cuh`)
are `Apache-2.0 WITH LLVM-exception` (Apache-2.0 text below; the LLVM exception lets portions embedded in compiled object code be
redistributed without complying with sections 4(a), 4(b) and 4(d)). NVTX3 (`nvtx3/nvToolsExt.h`, header-only, compiled into `native/moe.cu`) is also
`Apache-2.0 WITH LLVM-exception`, (c) NVIDIA CORPORATION & AFFILIATES.

The CUDA runtime, cuBLAS and cuBLASLt are used under the NVIDIA CUDA Toolkit End User License Agreement, not MIT, and are
dynamically linked. The host-binary image (`Dockerfile`) ships none of them; it mounts the host toolkit. The self-contained
image (`deploy/Dockerfile.source`) bundles the unmodified `libcudart.so.13`, `libcublas.so.13` and `libcublasLt.so.13` in
`/usr/local/cuda/lib64`; they remain under the EULA and are redistributed under its section 1.1.2 (Distribution
Requirements) as files listed in Attachment A (section 2.6).

Copyright (c) 2011, Duane Merrill. All rights reserved.
Copyright (c) 2011-2022, NVIDIA CORPORATION. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## Rust dependencies

The 199 crates of `Cargo.lock` that the engine (`white-whale`) builds for `x86_64-unknown-linux-gnu` (`cargo metadata --filter-platform
x86_64-unknown-linux-gnu`), grouped by the license expression they declare: 152 below, and the 47 that the dashboard
library adds under "ww-top (dashboard)". Where an expression offers a choice, the engine
uses the crate under MIT or Apache-2.0. The full license texts are in each crate's source and repository. None of the crates'
registry sources contains a NOTICE file. Texts that must accompany binary copies and are not MIT or Apache-2.0 are
reproduced below: Oniguruma (compiled from source by `onig_sys`, a `tokenizers` dependency), httprouter (part of `matchit`)
and the Unicode license (`unicode-ident`). `esaxx-rs` also compiles bundled MIT C++ code (`esa.hxx` (c) 2010 Daisuke
Okanohara, `sais.hxx` (c) 2008-2009 Yuta Mori).

**MIT OR Apache-2.0** (105): ahash 0.8.14, anstream 1.0.0, anstyle 1.0.14, anstyle-parse 1.0.0, anstyle-query 1.1.5, anyhow 1.0.105, atomic-waker 1.1.2, base64 0.13.1, bitflags 2.13.2, block-buffer 0.10.4, cc 1.11.3, cfg-if 1.0.5, clap 4.6.10, clap_builder 4.6.10, clap_derive 4.6.9, clap_lex 1.1.2, colorchoice 1.0.5, cpufeatures 0.2.17, crossbeam-deque 0.8.8, crossbeam-epoch 0.9.21, crossbeam-utils 0.8.23, crypto-common 0.1.7, dary_heap 0.3.9, derive_builder 0.20.2, derive_builder_core 0.20.2, derive_builder_macro 0.20.2, digest 0.10.7, either 1.19.0, equivalent 1.0.3, errno 0.3.15, fastrand 2.5.0, find-msvc-tools 0.1.15, fnv 1.0.7, form_urlencoded 1.2.3, futures-core 0.3.34, futures-task 0.3.34, futures-util 0.3.34, getrandom 0.2.17, getrandom 0.3.4, getrandom 0.4.3, half 2.7.1, hashbrown 0.17.2, heck 0.5.0, http 1.5.0, httparse 1.10.1, httpdate 1.0.3, ident_case 1.0.1, indexmap 2.14.2, is_terminal_polyfill 1.70.2, itertools 0.14.0, itoa 1.0.19, libc 0.2.191, log 0.4.35, memmap2 0.9.12, mime 0.3.18, minimal-lexical 0.2.1, monostate 0.1.18, monostate-impl 0.1.18, once_cell 1.21.4, paste 1.0.15, pastey 0.2.3, percent-encoding 2.3.2, pin-project-lite 0.2.18, pkg-config 0.3.34, portable-atomic 1.15.0, ppv-lite86 0.2.21, proc-macro2 1.0.107, quote 1.0.47, rand 0.8.8, rand 0.9.5, rand_chacha 0.3.1, rand_chacha 0.9.0, rand_core 0.6.4, rand_core 0.9.5, rayon 1.12.0, rayon-cond 0.4.0, rayon-core 1.13.0, regex 1.13.2, regex-automata 0.4.19, regex-syntax 0.8.12, rustversion 1.0.23, serde 1.0.229, serde_core 1.0.229, serde_derive 1.0.229, serde_json 1.0.154, serde_path_to_error 0.1.20, serde_urlencoded 0.7.1, sha2 0.10.9, shlex 2.0.1, signal-hook-registry 1.4.8, smallvec 1.16.6, socket2 0.6.5, static_assertions 1.1.0, syn 2.0.119, syn 3.0.10, tempfile 3.27.0, thiserror 2.0.21, thiserror-impl 2.0.21, typenum 1.20.1, unicode-normalization-alignments 0.1.12, unicode-segmentation 1.13.3, unicode-width 0.2.3, unicode_categories 0.1.1, utf8parse 0.2.2, version_check 0.9.5

**MIT** (31): axum 0.8.9, axum-core 0.5.6, bytes 1.12.2, castaway 0.2.4, compact_str 0.9.1, console 0.16.6, darling 0.20.11, darling_core 0.20.11, darling_macro 0.20.11, generic-array 0.14.7, http-body 1.1.0, http-body-util 0.1.5, hyper 1.13.0, hyper-util 0.1.21, indicatif 0.18.6, mio 1.2.5, nom 7.1.3, onig 6.5.3, onig_sys 69.9.3, slab 0.4.12, strsim 0.11.1, tokio 1.54.1, tokio-macros 2.7.2, tokio-stream 0.1.19, tower 0.5.3, tower-layer 0.3.3, tower-service 0.3.3, tracing 0.1.44, tracing-core 0.1.36, unit-prefix 0.5.2, zmij 1.0.23

**Apache-2.0** (4): esaxx-rs 0.1.10, spm_precompiled 0.1.4, sync_wrapper 1.0.2, tokenizers 0.22.2

**Apache-2.0 OR MIT OR Zlib** (2): macro_rules_attribute 0.2.3, macro_rules_attribute-proc_macro 0.2.3

**Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT** (2): linux-raw-sys 0.12.1, rustix 1.1.6

**BSD-2-Clause OR Apache-2.0 OR MIT** (2): zerocopy 0.8.66, zerocopy-derive 0.8.66

**Unlicense OR MIT** (2): aho-corasick 1.1.5, memchr 2.8.3

**(MIT OR Apache-2.0) AND Unicode-3.0** (1): unicode-ident 1.0.27

**Apache-2.0 OR BSL-1.0** (1): ryu 1.0.23

**MIT AND BSD-3-Clause** (1): matchit 0.8.4

**Zlib** (1): foldhash 0.2.0

### ww-top (dashboard)

`ww-top/` is the terminal dashboard (docs/dashboard.md): a workspace member with its own `ww-top` binary, and a library
the engine links for `white-whale top`, so it is part of the engine binary and the image. Besides crates already listed above
(`clap`, `serde_json` and others), it builds these 47, all MIT or Apache-2.0 (ureq is built without TLS, so no `ring`/`rustls`/`webpki-roots`):

**MIT OR Apache-2.0** (28): base64 0.23.1, by_address 1.2.1, deranged 0.5.9, document-features 0.2.12, indoc 2.0.8, kasuari 0.4.13, line-clipping 0.3.8, litrs 1.1.0, lock_api 0.4.14, num-conv 0.2.2, num-traits 0.2.19, num_threads 0.1.8, palette 0.7.7, palette_derive 0.7.7, palette_math 0.7.7, parking_lot 0.12.5, parking_lot_core 0.9.12, powerfmt 0.2.1, rustc_version 0.4.1, scopeguard 1.2.0, semver 1.0.28, signal-hook-mio 0.2.5, time 0.3.55, time-core 0.1.9, unicode-truncate 2.0.1, ureq 3.6.0, ureq-proto 0.7.2, utf8-zero 0.8.1

**MIT** (16): convert_case 0.10.0, crossterm 0.29.0, darling 0.24.1, darling_core 0.24.1, darling_macro 0.24.1, derive_more 2.1.1, derive_more-impl 2.1.1, instability 0.3.14, libm 0.2.16, lru 0.18.5, ratatui 0.30.2, ratatui-core 0.1.2, ratatui-crossterm 0.1.2, ratatui-widgets 0.3.2, strum 0.28.0, strum_macros 0.28.0

**Apache-2.0 OR MIT** (2): autocfg 1.5.1, signal-hook 0.3.18 (declared as `Apache-2.0/MIT`)

**Apache-2.0** (1): approx 0.5.1

### Oniguruma (onig_sys 69.9.3)

```
Oniguruma LICENSE
-----------------

Copyright (c) 2002-2021  K.Kosako  <kkosako0@gmail.com>
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
SUCH DAMAGE.
```

### httprouter (matchit 0.8.4)

```
BSD 3-Clause License

Copyright (c) 2013, Julien Schmidt
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Unicode License v3 (unicode-ident 1.0.27)

```
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2023 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

## LiteLLM (optional `integrations/litellm-context-errors`)

`integrations/litellm-context-errors/apply.py` patches an installed LiteLLM (`litellm/litellm:v1.109.0`) and quotes short
excerpts of two of its proxy source files to find the lines it replaces. Those files are outside LiteLLM's `enterprise/`
directory, so they are MIT licensed (LiteLLM's `LICENSE`: content under `enterprise/` has its own license; everything else
is MIT):

MIT License

Copyright (c) 2023 Berri AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Apache License 2.0

Applies to FlashInfer (repository license), the CUB `DeviceTopK` and NVTX3 headers (with the LLVM exception) and the
Apache-2.0 crates above (`tokenizers`, `esaxx-rs`, `spm_precompiled`, `sync_wrapper`).

```
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
