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

## Prefix snapshot checksum (CPU)

`checksum/` is a standalone Rust crate (its own workspace, not part of the engine build): SHA-256, BLAKE3, XXH3-128
(run-time and compile-time dispatch), CRC32C and, in a native build, gxhash over a 722.8 MB payload, in memory and
end to end from a cold file (sequential and pipelined read + hash). Usage in `checksum/Cargo.toml`; results in
[the context-restore note, section 8.3](../../docs/notes/context-restore-400k-2026-12-13.md#83-snapshot-checksum-ww_prefix_checksum).
