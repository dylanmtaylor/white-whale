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

## O_DIRECT snapshot restore (CPU + disk, 2026-12-13)

`restore-direct/` is a standalone Rust crate for `WW_PREFIX_RESTORE_DIRECT`. It compiles the engine's
`src/prefix_direct_io.rs` and mirrors the two buffered read paths of `src/prefix.rs`. No GPU; run it with no bench
container running (it reads and writes ~6–7 GB on the prefix tier's drive).

- Input: a real prefix snapshot and a new scratch directory on the same drive (removed at the end).
- Default: cold reads (`posix_fadvise(DONTNEED)` before each run), one file and six at once.
- `REGIMES=1` adds a page-cache-resident (`warm`) and a just-written, not yet synced (`dirty`) XXH3 file.

```sh
CARGO_TARGET_DIR=/tmp/ww-rd-target cargo build --release --manifest-path benchmarks/micro/restore-direct/Cargo.toml
RUNS=3 REGIMES=1 /tmp/ww-rd-target/release/restore-direct-bench SNAPSHOT.kv NEW_SCRATCH_DIR
```

Results: [the context-restore note, section 10.1](../../docs/notes/context-restore-400k-2026-12-13.md#101-ww_prefix_restore_direct-ww_prefix_restore_chunk_mib-ww_prefix_restore_hash_threads)
(cold) and [its review](../../docs/notes/restore-direct-2026-12-13-review.md) (warm and dirty).

## Tokenizer (2026-12-13)

CPU-only Rust crate for the [exact fast tokenisation note](../../docs/notes/tokenizer-fast-2026-12-13.md): where HF
`tokenizers` spends its time, the candidates against it, and the exactness suite. It compiles the engine's
`src/tokenizer_fast.rs` directly; no CUDA, no engine build, safe beside a GPU session. Needs the pack's
`tokenizer.json` (`WW_PACK`, default `/mnt/models/dsv41-flash-1214-exl3`).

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

## Tokenizer fuzzer (review, 2026-12-13)

Independent differential fuzzer of `src/tokenizer_fast.rs` for the
[review note](../../docs/notes/tokenizer-fast-2026-12-13-review.md). CPU only, no engine build. Reference: HF
`tokenizers` 0.22.2 on Oniguruma with the added vocabulary removed (the engine's `plain`). Every case compares the
pre-tokenizer pieces (byte offsets) and the ids of `encode` and `encode_parallel_min` (1- and 7-byte chunks).

| Command (binary `ww-tokenizer-fuzz`) | What |
|---|---|
| `classes` | the class table against Oniguruma per scalar value, also inside stage 3's negated and union classes |
| `scalars` | every scalar value in 24 contexts, plus runs of 3 and 7 (28.9M cases) |
| `random SEED N` | 1–24 characters: 3/4 over one to six members of every class signature, 1/4 any scalar value |
| `long SEED N` | 2–62 kB documents, then `encode_parallel` at 256 KiB or more; needs `RUST_MIN_STACK=67108864` (nested rayon steals exhaust 2 MiB worker stacks inside Oniguruma) |
| `added` | every added-token literal inside text |
| `stack F...` | HF and fast on a 2 MiB thread (tokio's `spawn_blocking` default) |
| `bench F...`, `boot` | HF / fast / parallel wall time on the fixtures; class-table and build time |

```sh
CARGO_TARGET_DIR=/tmp/ww-tokfuzz-target cargo build --release --manifest-path benchmarks/micro/tokenizer-fuzz-20261213/Cargo.toml
F=/tmp/ww-tokfuzz-target/release/ww-tokenizer-fuzz
$F classes && $F scalars && $F random 4242 20000000 && $F added
RUST_MIN_STACK=67108864 $F long 31337 20000
cd /tmp/ww-tok-fixtures && $F bench *.json
```

## Environment reads (CPU, 2026-12-13)

`env-read-cost-20261213.rs` measures one `crate::env::var` read before and after the strict-env change, a cached
`OnceLock` switch and an eager stage `format!`, for [code review M14](../../docs/notes/code-review-ops-2026-12-13.md#m14-environment-lookups-on-the-decode-hot-path).
It compiles the engine's `src/env.rs` by path: no CUDA, safe beside a GPU session.

```sh
rustc -O --edition 2021 benchmarks/micro/env-read-cost-20261213.rs -o /tmp/env-read-cost
/tmp/env-read-cost benchmarks/harness/production.env
```

Results: [`benchmarks/results/agents/env-parsing-20261213/env-read-cost.txt`](../results/agents/env-parsing-20261213/env-read-cost.txt).

2026-12-15: the env-prefix alias it measures was retired ([names](../../docs/names.md)), so the file no longer compiles
against HEAD's `src/env.rs`. To rerun it, put `git show 443c3ecc:src/env.rs` at the `#[path]` it names (a scratch
worktree at that commit).
