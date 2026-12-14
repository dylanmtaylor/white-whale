<!-- status: promoted
conclusion: build.rs compiles the 20 CUDA units in parallel (WW_NVCC_JOBS, default min(cargo jobs, 8)) and copies unchanged ones from a content-addressed object cache shared by every checkout (WW_NVCC_CACHE, default ~/.cache/white-whale-nvcc). Full-feature release build on the workstation: nvcc stage 89 s serial, 17.5–19.2 s parallel with a cold cache, 0.8–1.0 s from a warm cache in another checkout; the wrapper's clean -p rebuild 34.5 s without the cache, 16.9 s with it. libwhitewhale.a is byte-identical in every arm (nvcc's tmpxft_<pid> names are zeroed), the binary of the serial and parallel builds too; 518 kernels, 0 SASS differences.
link: ../setup.md#native-build
-->
# Parallel nvcc and a shared object cache (2026-12-13)

Build-time record for anyone changing `build.rs`: what changed, the measured build times and the identity evidence.
Branch `tooling/build-nvcc-cache` (base `main` `858f94e8`). How to use it: [Native build](../setup.md#native-build);
rules for later changes: [CONTRIBUTING.md, Build script](../../CONTRIBUTING.md#build-script-buildrs).

## 1. Change

| Part | Before | After |
|---|---|---|
| nvcc scheduling | one unit at a time, `read_dir` order | `WW_NVCC_JOBS` workers (default `min(cargo jobs, 8)`); units sorted by file name |
| Per-unit flags | as listed in `build.rs` | unchanged: the same argument list, built once per unit |
| Archive | `ar crs`, directory order | `ar crsD`, sorted member order |
| Objects | contain `tmpxft_<pid>_...` (nvcc's temporary file name, a local file symbol) | the eight pid digits zeroed: objects reproducible |
| Cache | none | `<WW_NVCC_CACHE>/<sha256>.o`, LRU-trimmed to `WW_NVCC_CACHE_MIB` |

The process id was the only difference between two compiles of the same unit (2 bytes in `.strtab` of a 2026-12-13
test object). Zeroing it is what makes a cache hit, the archive and the binary byte-identical to a fresh build.

## 2. Build times

Host: the workstation (Threadripper PRO 9965WX), CUDA 13.5, `cargo build --release --locked --features
recipe-prefill,flashinfer-prefill`, `CARGO_BUILD_JOBS=8`, through `tools/ww_build.sh` (CPUs 12–23, 36–47) with
`WW_BUILD_TARGET=/tmp/ww-nvcc-target`. Times from `cargo --timings`: "nvcc" is the build-script run, "total" the
whole cargo invocation. The serial runs through the wrapper were each frozen once for 12 s by a benchmark window
(the wrapper's log); the run under the old host lock was not.

| Arm | nvcc | total | Units compiled / hit |
|---|---|---|---|
| (a) serial, fresh target, cache off (`WW_NVCC_JOBS=1 WW_NVCC_CACHE=`), old host lock | 89.0 s | 112.7 s | 20 / 0 |
| (a) the same through the wrapper, two runs (each includes a 12 s freeze) | 102.9 s, 103.6 s | 128.5 s, 129.3 s | 20 / 0 |
| (b) parallel (8 jobs), fresh target, empty cache | 19.2 s | 44.2 s | 20 / 0, 20 stored |
| (b) the same under the old host lock | 17.5 s | 40.9 s | 20 / 0 |
| (c) other checkout path, shared target (wrapper ran `clean -p`), warm cache | 0.8 s | 16.9 s | 0 / 20 |
| (c) other checkout path, fresh target, warm cache | 1.0 s | 32.8 s | 0 / 20 |
| (d) shared target after another checkout (`clean -p`), cache off | 19.8 s | 34.5 s | 20 / 0 |

- Parallel compile: the nvcc stage falls from 89 s to 17.5–19.2 s (4.6–5.1x). The rest of a fresh build is the dependencies and the 14 s engine compile, which this change does not touch.
- Warm cache: the nvcc stage is under 1 s (one `nvcc -M` per unit plus the copies). For the case agent worktrees hit
  most, the wrapper's `clean -p` after another checkout, the build takes 16.9 s instead of 34.5 s.
- The cold-cache parallel run pays one `nvcc -M` per unit for the key; it is included in (b).
- Cache size after one full-feature build: 20 objects, 16 MiB.

## 3. Identity

| Comparison | Result |
|---|---|
| `libwhitewhale.a` sha256, every arm in section 2 (serial, parallel, warm cache from another checkout, cache off) | identical: `b8548b82221f5ead2465c910b034a42e79a1abcf8bb0318bb4e11aa414ddf44d` |
| Each of the 20 objects, serial vs parallel vs cache hit in another checkout | byte-identical (`cmp`) |
| `white-whale` binary sha256, serial (a) vs parallel (b), same target directory | identical: `31037db91458051b463b1b7e647e71d26343268fc3badb00969aa405447f1cab` (`2d592e26...` before the rebase onto `858f94e8`, also identical) |
| Binary built from the other checkout (c) | differs from (a) / (b): it embeds another git revision (`unknown`, a `git archive` export) and other debug-info paths; its archive and SASS are identical |
| SASS per kernel (`tools/sass_diff.py`'s `sass_functions`: instructions, encodings, resource usage), (a) vs (b) and (b) vs (c) binaries | 518 kernels each, 0 differences |
| `python3 tools/sass_diff.py --base origin/main` | 441 functions compared, 0 differences (`native/` is unchanged) |

## 4. Cache key

SHA-256 over tagged, length-prefixed fields (format `white-whale-nvcc-cache v1`):

- the toolchain: nvcc's resolved path, `nvcc --version`, `nvcc.profile`, the host compiler (`NVCC_CCBIN` or `gcc`:
  `--version`, `-print-prog-name=cc1plus`), `NVCC_PREPEND_FLAGS`, `NVCC_APPEND_FLAGS`, `NVCC_CCBIN`;
- every nvcc argument in order (the source path included, the `-o` path not);
- every file `nvcc -M` lists for the unit, with its path and the SHA-256 of its bytes (device-only includes too:
  checked with a header behind `#ifdef __CUDA_ARCH__`).

`OUT_DIR` is replaced by `$OUT_DIR` in arguments and paths unless a flag could embed paths (`-g`, `-G`,
`-lineinfo`, ...) or a file under `OUT_DIR` uses `__FILE__`. The objects do not contain the include paths: the arms
with another checkout path give the same objects (section 3).

`tests/nvcc_cache.rs` checks the key against flag, define, ISA, argument-boundary, toolchain, header-byte and
dependency changes, and compiles a small unit through `run`: fresh = stored = hit, touched source = hit, changed
header byte or define = miss.
