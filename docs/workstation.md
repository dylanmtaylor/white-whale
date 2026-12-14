# This workstation

What runs on the [benchmark workstation](../README.md#benchmark-workstation): the TP2 profile, its defaults, how production starts and the model-rotation integration. It is for the operator of that host; other hosts start from [setup](setup.md). Back to the [README](../README.md).

- Current image: **`white-whale:a6c6072`** (= `latest`, since 2026-12-13 session AC, with `WW_COLD_PLAN=/plans/cold-planning.json`: the planning-weighted cold-expert plan, planning T = 1 expert misses per step −42 to −45 %, step −0.52 to −0.53 ms, outputs unchanged; and `WW_PREFIX_QUEUE_PIN=1`: queued RAM prefix hits pinned until admission; rollback `WW_PREFIX_QUEUE_PIN=` through `/admin/flags`, `WW_COLD_PLAN=/plans/cold-local.json` and a restart, or `white-whale:bccab1e8` with both profile lines reverted). Before it `white-whale:bccab1e8` (session AB, with `WW_DECODE_FUSE=hop`: the decode step's hop waits spin inside their consumer kernels instead of separate poller launches, planning T = 1 step −0.17 to −0.24 ms, outputs unchanged; the image also carries the restore-direct flags, off; rollback `WW_DECODE_FUSE=` through `/admin/flags`, or `white-whale:3e03ef8` with the profile line reverted). Before it `white-whale:3e03ef8` (session AA, with `WW_SPEC_VERIFY_PREFETCH=8`: the sampled verification's normaliser fold prefetches 8 entries per thread, planning T = 1 step −0.15 to −0.20 ms, outputs unchanged; rollback `WW_SPEC_VERIFY_PREFETCH=` through `/admin/flags`, or `white-whale:7e6a429` with the profile line reverted). Before it `white-whale:7e6a429` (session Y, with `WW_PREFIX_RESTORE_ASYNC=1` and `WW_TOKENIZER=fast`: six cached 401k contexts restored in 0.82 s instead of 2.5–2.9 s, prompt preparation ~0.5 s → ~15 ms, outputs unchanged; new prefix snapshot files use XXH3 checksums, which older images discard; rollback `WW_PREFIX_RESTORE_ASYNC=0` / `WW_TOKENIZER=hf` through `/admin/flags`, or `white-whale:c7d35c8`). Before it `white-whale:c7d35c8` (session X, with `WW_PREFIX_EVICT=chain`: the RAM prefix tier evicts superseded chunk-multiple checkpoints first, first warm C6 wave after six cold 404k prompts +6.2 % with all six snapshots restored from RAM, outputs unchanged; rollback `WW_PREFIX_EVICT=oldest` through `/admin/flags`, or `white-whale:f82531f` with the profile line reverted). Before it `white-whale:f82531f` (session W, with `WW_PREFIX_SHARE_EXTENT=step`: shared-prefix followers restore at a common cold step end, six cold 25.6k edits 3.5 → 2.6 s, outputs unchanged; rollback `WW_PREFIX_SHARE_EXTENT=chunk` through `/admin/flags`, or `white-whale:e2b992d` with the profile line reverted). Before it `white-whale:e2b992d` (session U, with `WW_PDL=1`: programmatic dependent launch on the decode chains, outputs unchanged, planning T = 1 +1.8 to +1.9 %), `white-whale:34713c6` (session S, with `WW_IDLE_OWN_OUTPUT=1`: own-output reuse, matched user turns ~0.24 s; multi-turn greedy texts change, cached conversations start cold once), `white-whale:32cd104` (session R: `/metrics` v3 and the full paged dashboard, settings unchanged), `white-whale:cc596d8` (session Q, `WW_SPEC_VERIFY_SPLIT=64`), `white-whale:70dfce5` and `white-whale:a4421c3` (session L). Container `white-whale`, settings in `deploy/profiles/tp2-prefill.yml`. Every production image and what changed: [CHANGELOG.md](../CHANGELOG.md).
- The benchmark tables were measured on `tp2-r82-20261208`; every promotion since is listed in the [ledger](../benchmarks/experiment-ledger.md).
- The prefix tier lives in `~/.cache/white-whale/prefix`.

## TP2 profile

The TP2 profile (`deploy/profiles/tp2-prefill.yml`) is required for the production settings; the root Compose file alone is not the recommended configuration. It serves six resident sessions with a 512k context and RAM/disk KV rotation, and enables the measured TP2 coding defaults:

- the 12,288-token prefill chunk (`WW_PREFILL_CHUNK`);
- LFU expert eviction and the peer-index split;
- batch-aware speculative confidence and batched top-k;
- output consensus, repeated-output lookup and text caching.

With no setup variables set, every default is this workstation's:

| Setting | Default |
|---|---|
| GPUs | host GPUs 1 and 2 |
| Model pack | `/mnt/models/dsv41-flash-exl3` |
| Port | 8001 |
| CUDA toolkit | the host's `/usr/local/cuda` |

## Start and stop

Production is `tools/ww up` / `tools/ww down` from the production checkout ([Operate](operate.md#commands)); the benchmark harness restores production the same way. Both need this `deploy/.env` in that checkout (gitignored; create it once, `tools/ww up` refuses to start without an env file):

```sh
WW_ENV_FILE=~/llm/models/.env   # the bridge: key, prefix dir and overrides from the workstation's stack
WW_DEFAULT_MAX_TOKENS=65536     # output cap of the workstation's shared clients (the rotation template's value)
```

- The harness restores production from the checkout it runs from when that one has `deploy/.env`; from a linked worktree (no `deploy/.env`) it uses the main worktree's `tools/ww`, compose files and `plans/` (`WW_PROD_REPO` overrides; `benchmarks/harness/lib.sh`). Production therefore follows whatever branch that checkout has checked out: keep promoted settings on it, or point `WW_PROD_REPO` at a checkout of `main`. `restore_production` writes `<out>/restore.log`.
- `WW_DEFAULT_MAX_TOKENS=65536` lives only in this `deploy/.env`: a shell that exports `WW_ENV_FILE` makes that file the only env file and drops it.
- `WW_ENV_FILE` is the one bridge to files outside the checkout: `tools/ww`, the harness, `tools/ww_env.py` and `ww-top` read the file it names (here `LITELLM_MASTER_KEY`, `WW_HOST_PREFIX_DIR`, `WW_THINK_STYLE`), and its values win over `deploy/.env`. Without that line nothing under `~/llm` is read.
- `tools/ww env` shows the resolved values and their source; `tools/ww status` the container, image and health.

## model-cli integration (this workstation only)

`model-cli` is the workstation's private rotation tool (the `~/llm` repo: one model at a time on GPUs 1 and 2, LiteLLM routing on port 4000). It is not needed to run, operate or benchmark the engine.

- `model-cli switch white-whale` / `model-cli stop` start and stop the same container: its generated compose file (`~/llm/models/white-whale.yml`, from the template `~/llm/model-cli/templates/models/white-whale.yml`) mirrors `compose.yml` + `deploy/profiles/tp2-prefill.yml` with project `models`, service and container `white-whale`, image `${WW_TP2_IMAGE:-white-whale:latest}`, overrides in `~/llm/models/.env` (bridged here by `WW_ENV_FILE`). Use it to switch between White Whale and the other rotation models (the vLLM recipe is `dsv41-flash-exl3`); `switch` also stops a container still named `dsv41-flash-rust` (the deprecated alias id).
- The template keeps its own copy of the settings: after promoting a setting in `deploy/profiles/tp2-prefill.yml`, update the template and run `model-cli sync` so both start the same engine. Order: the image first (`LATEST=1 deploy/build-image.sh promote` or `tools/ww switch-image`), then the template and `model-cli sync`, so `model-cli switch` never starts the old image with a flag it does not know.
- Image selection here ([Operate, Image selection](operate.md#image-selection); since 2026-12-13, [ops review pass 4, S1 and S2](notes/code-review-ops-pass4-2026-12-13.md#s2-the-documented-undo-re-splits-the-two-launchers)):
  - the pin file is `~/llm/models/.env` (the bridged file). The template's `${WW_TP2_IMAGE:-white-whale:latest}` reads it, so `tools/ww`, the harness restore and `model-cli` start the same image;
  - `deploy/.env` never carries `WW_TP2_IMAGE`; `tools/ww` refuses until a leftover line is deleted;
  - roll production to the image the session tested: `LATEST=1 env -u SHELLOPTS bash deploy/build-image.sh promote white-whale:<sha>` (a retag, nothing is built), or `tools/ww switch-image white-whale:<sha>`; never a rebuild of HEAD at roll time and never a manual `docker tag` ([ops review pass 5, T2](notes/code-review-ops-pass5-2026-12-13.md#t2-latest1-promotes-a-rebuild-not-the-tested-image));
  - follow `white-whale:latest` again: `tools/ww switch-image latest` (not a hand edit).
- Harness values for this host: `VLLM_COMPOSE=~/llm/models/dsv41-flash-exl3.yml` for `vllm_reference.sh` (project directory `~/llm/models`, whose `.env` has the key; project `models`), and `LITELLM_BASE=http://127.0.0.1:4000 LITELLM_MODEL="DeepSeek V4.1 Flash (Rust TP2)"` for `turn_ttft.sh end` to send its smoke through LiteLLM as before (default: the engine directly).
- Coding clients through LiteLLM (web search via SearXNG, spend logs): `eval "$(model-cli claude white-whale)"` (also `codex`, `pi`, `omp`); direct to the engine: `tools/ww client ...`.
- `tools/ww up` and `model-cli switch` address the same container; stop the running one with either tool before switching to a different rotation model.
