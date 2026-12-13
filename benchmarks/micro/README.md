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

## Prefix snapshot checksum (CPU)

`checksum/` is a standalone Rust crate (its own workspace, not part of the engine build): SHA-256, BLAKE3, XXH3-128
(run-time and compile-time dispatch), CRC32C and, in a native build, gxhash over a 722.8 MB payload, in memory and
end to end from a cold file (sequential and pipelined read + hash). Usage in `checksum/Cargo.toml`; results in
[the context-restore note, section 8.3](../../docs/notes/context-restore-400k-2026-12-13.md#83-snapshot-checksum-ww_prefix_checksum).
