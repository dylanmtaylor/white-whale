# White Whale env rename + portability: GPU validation (2026-12-09)

Deferred GPU session for Stage 1b of `docs/notes/rename-white-whale-2026-12-09.md` (`DS4_*` -> `WW_*` with aliases) and
the GPU plan of `docs/notes/portability-2026-12-09.md` (`WW_GPUS`, `WW_MODEL_DIR`, bundled CUDA, ...), run on `main`
6c3a5e2 (00:03-00:50 PST). Raw data, scripts and logs: `benchmarks/results/agents/ww-env-validation-20261209/`.

**Verdict: every check passed.** Hashes identical in every boot (and to the r82 references); both refusal tests
behave as documented; Xid 519 -> 519. Production now runs `ds4-flash-rs:ww-env-latest` (= `ww-env-6c3a5e2`) from
the merged ~/llm template.

## Images

| Tag | Image id | Build | Time |
|---|---|---|---|
| `ds4-flash-rs:ww-env-6c3a5e2`, `ww-env-latest`, `white-whale:ww-env-6c3a5e2`, `white-whale:latest` | `sha256:76a59a15c861...3c29` | `deploy/build-image.sh host` (main checkout, `WW_FLASHINFER_DIR=~/.cache/flashinfer-946200de-handoff`, incremental cargo) | 78 s (cargo 75 s) |
| `ds4-flash-rs:ww-env-src-6c3a5e2` | `sha256:45641b2ccf94...` | `deploy/build-image.sh source` from a clean `git worktree add /tmp/ww-clean main`, FlashInfer fetched from GitHub, recipe context `/mnt/models/dsv41-flash-exl3/recipe` | 320 s (apt + rustup ~4 min, clean cargo build 74 s) |

Both carry `io.whitewhale.env-prefix=WW_` and revision `6c3a5e28c1b3...`; the source image also
`io.whitewhale.cuda=bundled-13.5`. Local images only (no registry digest). `latest` / `tp2-r82-20261208` not retagged.

## Boots and checks

All boots on host GPUs 1,2 through `lib.sh server_up` (or the doc's hand-run compose for boot 2), production stopped
with `model-cli stop` and restored by an EXIT trap (`restore_production`) after each; production was healthy and
answered through LiteLLM after the restores checked.

| Boot | Setup | Checks | Result |
|---|---|---|---|
| 1 | `ww-env-6c3a5e2`, `production.env`, `WW_GPUS` unset | container env 0 `DS4_` / 171 `WW_`; `Runtime=nvidia`, `NVIDIA_VISIBLE_DEVICES=1,2`; 0 deprecation lines; `serving ... (engine: White Whale)`; `/metrics` `engine: White Whale`, 26 runtime flags all `WW_`, no `DS4_` substring; `/admin/flags` 26 `WW_`; POST `{"DS4_SPLIT_ARGMAX":"1"}` -> `applied {"WW_SPLIT_ARGMAX":"1"}`, reset; engine pid on GPUs 1 and 2 only | pass |
| 1 arms | `warm_bracket.py plan --phases c6,c1,25k,needle C C`, `run --prime cold` | prime 6/6, prime-coding 12/12, prime-25k 2/2; per arm C6 18/18, C1 3/3, 25k 2/2, needle 2/2 vs references | pass |
| 2 | same image, `env_rename.py --reverse` compose files + `tests/fixtures/production.ds4.env`, Boot 1's tier (warm) | container 0 `WW_` / 171 `DS4_`; 171 `is deprecated, use WW_` lines, same name set (comm: 0 differences), 0 duplicates, 0 `both set and differ`; `/admin/flags` 26 `WW_`; GPUs 1/2 only; one warm `C` arm (prime restored, 2.42M tokens reused) | pass, hashes = Boot 1 |
| 3a | `WW_GPUS=GPU-be8d705d-...,GPU-3779f614-...` (UUIDs of 1,2) | `NVIDIA_VISIBLE_DEVICES`=the UUIDs, healthy, `/metrics` ok, GPUs 1/2 only, no `inference GPUs` line; cold prime + 25k arm | pass, hashes = Boot 1 |
| 3b | `WW_GPUS=0,1` | refused after ~5 s, exit code 1; GPU 0 memory 12263 MiB before and in every 0.5 s sample; no new compute process on GPU 0 | pass |
| 3c | `WW_GPUS=1` | refused after ~5 s, exit code 1, no process on GPU 0 | pass |
| 4 | `ww-env-src-6c3a5e2`, `WW_CUDA_DIR=./deploy/no-host-cuda WW_HOST_CUDA_TARGET=/opt/no-host-cuda` (= `deploy/bundled-cuda.env`) | no `/usr/local/cuda` mount; `/usr/local/cuda/lib64` = libcublas.so.13, libcublasLt.so.13, libcudart.so.13; `ldd` resolves all three there; `/metrics` ok; GPUs 1/2 only; cold prime + 25k arm | pass, hashes = Boot 1 |
| prod | `model-cli switch dsv41-flash-rust` on the merged ~/llm template (`ww-env-latest`) | 0 `DS4_` / 163 `WW_`; 0 deprecation lines; `Runtime=nvidia`, `NVIDIA_VISIBLE_DEVICES=1,2`; GPUs 1/2 only; LiteLLM :4000 anthropic route answers; `edit_scaling.py --clients 6 --waves 2 --vary 7` hashes = Boot 1 25k; `model-cli switch white-whale` -> "already running", `StartedAt` unchanged | pass |

Refusal messages (verbatim):

```
Error: inference GPUs: CUDA device 0 (NVIDIA GeForce RTX 5080, sm_120) is not an RTX PRO 6000 Blackwell (sm_120). Set WW_GPUS to the host indices or UUIDs (nvidia-smi -L) of exactly two RTX PRO 6000 Blackwell GPUs (container NVIDIA_VISIBLE_DEVICES=void, CUDA_VISIBLE_DEVICES=0,1)
Error: inference GPUs: 1 CUDA device(s) visible, the engine needs exactly 2. Set WW_GPUS to the host indices or UUIDs (nvidia-smi -L) of exactly two RTX PRO 6000 Blackwell GPUs (container NVIDIA_VISIBLE_DEVICES=void, CUDA_VISIBLE_DEVICES=0,1)
```

The message prints `NVIDIA_VISIBLE_DEVICES=void`, not the configured `0,1`: in CDI mode the NVIDIA runtime injects the
devices and sets the variable to `void` in the container process (`docker inspect` / `docker exec env` show `0,1`).
Cosmetic; the portability doc now says so.

## Hashes

| | Boot 1 C1 | Boot 1 C2 | Boot 2 | Boot 3a | Boot 4 | prod |
|---|---|---|---|---|---|---|
| prime (six 404k) | `1aaacc0f 8f09b580 5d7f1662 88a83d2a 5ce94bd7 a104425f` = ref | same | same (restored) | same (cold) | same (cold) | - |
| C6 404k (18 rows) | ok, digest `998fc871fe10` | same | same | - | - | - |
| C1 404k (3 rows) | ok, `8dfdab7eb628` | same | same | - | - | - |
| 25k (2 waves x 6) | ok, `83501200f849` | same | same | same | same | same |
| 100k needle | ok (0.3: `e3b0c44298fc`/`061524684184`, 0.95: `4a6fdf5d7a52`/`c7a81ed537b4`) | same | same | - | - | - |

"ok" = the harness identity gate against the frozen references (the r82 / r68c classes). Digest = sha256 over the
per-row hash list (`scripts/hsum.py`).

## Sanity numbers (not a gate)

| | C1 step ms | C6 forward ms | C6 step ms | 25k tok/s | cold prime s | boot s |
|---|---|---|---|---|---|---|
| Boot 1 C1 / C2 | 18.57 / 18.52 | 37.10 / 37.28 | 42.08 / 41.90 | 750.6 / 753.5 | 190.0 | 79 |
| Boot 2 | 18.54 | 36.97 | 42.14 | 756.8 | (warm 9.7) | 75 |
| Boot 3a / Boot 4 | - | - | - | 751.9 / 758.4 | 186.9 / 188.1 | 79 / 79 |

Within noise of r82 (C1 18.6-18.7 ms; cold prime 182.6 s in r82's bracket). Warm C6 is not comparable with the
cold `abx` C6 figure (39.6-40.1 ms).

Xid: 519 before the session, 519 after every boot, 519 at the end (`journalctl -k`, readable without sudo).

## Doc fixes made in this session

- `docs/notes/rename-white-whale-2026-12-09.md`: step 0 builds with `deploy/build-image.sh host` from `main` (was a raw
  cargo + docker build "from chore/rename-white-whale"); the boot traps call `restore_production` instead of a bare
  `model-cli switch` (with the portability template a leaked `WW_HOST_PREFIX_DIR` / `WW_GPUS` export would override
  `models/.env` in production); `plan` gets `--phases c6,c1,25k,needle` (the default phases omit the needle the
  text compares); step 3 notes that `model-cli switch` keeps a running container even when the image changed
  (`model-cli stop` first).
- `docs/notes/portability-2026-12-09.md`: refusal messages verbatim (`void`), GPU plan marked run.

## Skipped

- Portability plan step 4b (source image with the host toolkit mounted over the bundled libraries) and step 5
  (`WW_PORT=8002`): not in this session's scope.
- Boot 2 used a warm prime from Boot 1's tier (as asked) instead of the doc's cold prime; the prefill flags are part
  of the snapshot key, so the restore itself shows the legacy env produced the same prefill configuration.
