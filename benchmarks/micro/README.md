# Historical CUDA microbenchmarks

Each driver selects the same kernel revision used for its experiment. The two early MoE trials also require the included patch against the pre-experiment tree. The build helper extracts sources into a temporary directory. It accepts a local experiment branch or its remote-tracking branch after a standard clone. Use Rust engine sources from this repository and CUDA 13.5 with sm_120f support.

```sh
python3 benchmarks/micro/build.py --help
python3 benchmarks/micro/build.py decode-round2-20261126-head-micro --output /tmp/ds4-head-micro
```

The executable runs on the first visible CUDA device. On the measured workstation, run during a dedicated profiling window and select an inference GPU explicitly.

```sh
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader) /tmp/ds4-head-micro
```

## PCIe / NVMe audit (2026-12-13)

Two standalone, model-free benchmarks for the transfer paths of the
[PCIe / NVMe audit](../../docs/notes/pcie-nvme-bandwidth-audit-2026-12-13.md) (§4 lists every case and what it decides).
They need no engine revision and no `build.py`. Run them with production stopped; each takes ≤ 10 min.

```sh
nvcc -O2 -std=c++17 -arch=sm_120 -o /tmp/pcie-bw benchmarks/micro/pcie-bandwidth-20261213.cu
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1,2 --query-gpu=uuid --format=csv,noheader | paste -sd,) /tmp/pcie-bw | tee pcie-bw.txt
python3 -I benchmarks/micro/nvme-tier-io-20261213.py all | tee nvme-io.txt
```

## Tokenizer (2026-12-13)

CPU-only Rust crate for the [exact fast tokenisation note](../../docs/notes/tokenizer-fast-2026-12-13.md): where HF
`tokenizers` spends its time, the candidates against it, and the exactness suite. It compiles the engine's
`src/tokenizer_fast.rs` directly; no CUDA, no engine build, safe beside a GPU session. Needs the pack's
`tokenizer.json` (`WW_PACK`, default `/mnt/models/dsv41-flash-exl3`).

| Command (binary `ww-tokenizer-bench`) | What |
|---|---|
| `fixtures.py [DIR]` | write the fixtures (segments as JSON) to DIR, default `/tmp/ww-tok-fixtures` |
| `segments F...`, `breakdown F...` | segment sizes; HF encode vs pre-tokenizer vs BPE vs the stage-3 regex |
| `compare F...` | HF, HF over segments on 8 threads, `fast` cold / warm, `parallel`: ms and exactness |
| `exhaustive [N]`, `corpus [SEED] [N]` | ids and split pieces against HF: all strings up to N characters; N random samples |
| `classes` | the class table against Oniguruma for every scalar value |
| `alternatives F...` | tiktoken-rs, bpe, kitoken (build with `--features alternatives`) |
| `check-ids OUT.json` | ids written by `hf-fancy/` (HF on `fancy-regex`) against the Oniguruma build |

```sh
python3 benchmarks/micro/tokenizer-20261213/fixtures.py
CARGO_TARGET_DIR=/tmp/ww-tok-target cargo build --release --manifest-path benchmarks/micro/tokenizer-20261213/Cargo.toml
cd /tmp/ww-tok-fixtures && /tmp/ww-tok-target/release/ww-tokenizer-bench compare *.json
/tmp/ww-tok-target/release/ww-tokenizer-bench corpus 1 100000
```
