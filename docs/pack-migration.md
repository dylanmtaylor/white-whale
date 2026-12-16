# Moving the engine to a new model pack

The ordered checklist for moving White Whale to a new Diffbot DeepSeek V4.1 Flash pack, for whoever does the next
move. Each step says why, what to run, which files it touches, and links the 1214 record. Back to the
[README](../README.md).

The 1017 → 1214 move (2026-12-14 to 12-15) is the worked example: [FINDINGS, Phase J](../FINDINGS.md#phase-j-the-1214-pack-2026-12-14-to-12-15)
tells the story, the [1214 pack note](notes/pack-1214-2026-12-14.md) holds the diff. Below, `<old>` and `<new>` are
the pack ids (`1017`, `1214`).

| # | Step | Where it runs | 1214 record |
|---:|---|---|---|
| 1 | [Preserve the old release](#1-preserve-the-old-release) | git, GitHub, registry | [setup, The 1017 pack](setup.md#the-1017-pack) |
| 2 | [Diff the packs](#2-diff-the-packs-on-the-cpu) | CPU | [pack note, diff](notes/pack-1214-2026-12-14.md#diff-and-engine-action) |
| 3 | [Change the engine](#3-change-the-engine) | CPU, a feature branch | commits `85069e79`, `1860a4bb`, `eafd5cdc`, `c3e30dca` |
| 4 | [Independent review](#4-independent-review) | CPU, read-only | [review](notes/pack-1214-2026-12-14-review.md) |
| 5 | [GPU validation session](#5-gpu-validation-session) | GPU | [session pack-1214](../benchmarks/reports/session-pack-1214-20261214.md), [pack-1214-inv](../benchmarks/reports/session-pack-1214-inv-20261215.md) |
| 6 | [Roll production](#6-roll-production) | engine repo and workstation template, one step | [pack note, workstation roll](notes/pack-1214-2026-12-14.md#workstation-roll-one-step) |
| 7 | [Release](#7-release) | merge and tag together | [CHANGELOG](../CHANGELOG.md) `v0.2.0`, `v0.2.1` |
| 8 | [Delete the old pack and tiers](#8-delete-the-old-pack-and-tiers) | host, after 6 and 7 | [FINDINGS, J7](../FINDINGS.md#j7-operational-lessons) |
| 9 | [Re-benchmark against vLLM](#9-re-benchmark-against-vllm) | GPU | Done for 1214 (2026-12-15) |

Before step 1, move the vLLM reference stack to the new pack in its own repository. On 1214 it moved first; its
recipe's `docker/build.sh` still named the image after 1017, so the serving repository passes `TAG=` explicitly
(operator side, not recorded here).

## 1. Preserve the old release

**Why:** the new engine refuses the old pack at boot. Old-pack users need a route that never moves: a tag, a
release title and an image that stay put.

| Item | 1214 example |
|---|---|
| Git tag on the last old-pack release commit | `1017-pack` = `v0.1.1` (`c4c6b70c`) |
| GitHub release titles of the old versions | Retitled "(1017 pack)" |
| Registry tags with the old release's digest | `ghcr.io/theogravity/white-whale:1017` and `:1017-pack` = `0.1.1` |
| Docs: the old pack's route | [setup, The 1017 pack](setup.md#the-1017-pack), [requirements, Model pack](requirements.md#model-pack) |

One way to do it (the 1214 record does not say which commands were used):

```sh
git tag -a <old>-pack v0.1.1^{} -m "White Whale for the <old> pack" && git push origin <old>-pack
gh release edit v0.1.1 --title "White Whale v0.1.1 (<old> pack)"
docker buildx imagetools create -t ghcr.io/theogravity/white-whale:<old> ghcr.io/theogravity/white-whale:0.1.1
docker buildx imagetools inspect ghcr.io/theogravity/white-whale:<old>   # digest = the 0.1.1 digest
```

## 2. Diff the packs on the CPU

**Why:** the diff decides every engine change in step 3, without GPU time. Read no tensor data; compare files and
headers. Record the result as a dated note (`docs/notes/pack-<new>-<date>.md`) with one row per item: what changed,
the engine action, the state.

| What | How to compare | 1214 result |
|---|---|---|
| Revision of each download | First line of `.cache/huggingface/download/*.metadata`; every file should carry the same one | All 307 files at `aae4c056` |
| `config.json`, `generation_config.json` | `diff <(jq -S . old/config.json) <(jq -S . new/config.json)` | Only `quantization_config.source` (the base checkpoint) |
| `tokenizer.json`, `tokenizer_config.json` | `cmp` | Byte-identical |
| `model.safetensors.index.json` and every shard header | Tensor names, dtypes, shapes and byte sizes from the JSON header (8-byte length, then JSON) | Same 190,549 tensors; vision tensors moved shards |
| Reference encoder `encoding/encoding.py`, the recipe's vLLM encoding patch | `diff -r`, then read the rule change | Grounding markers became control tokens in assistant text and tool arguments |
| Drafter | `mtp.*` tensors in the index; extra drafter directories (`drafter-code-*`) | Released head only; no code-tuned head |
| Recipe kernels the build reads | `sha256sum recipe/kernels/xmoe_do_i8/dof_gemm.cu` and `recipe/kernels/xmoe/**` | Byte-identical |
| Recipe plans and CPU runtime | `recipe/plans/plan-*.json`, `recipe/cpuexp/` | A re-ranked agent plan; one new `cpuexp` source |

Shard headers without reading tensor data:

```sh
python3 -I -c 'import json,struct,sys; f=open(sys.argv[1],"rb"); n=struct.unpack("<Q",f.read(8))[0]; h=json.loads(f.read(n)); h.pop("__metadata__",None); [print(k,v["dtype"],v["shape"],v["data_offsets"][1]-v["data_offsets"][0]) for k,v in sorted(h.items())]' <shard>.safetensors
```

## 3. Change the engine

**Why:** the engine must refuse packs it was not validated on, render prompts exactly as the new reference encoder
does, and never restore old-pack KV. Work on a feature branch; CPU only.

| Change | Files | 1214 example |
|---|---|---|
| Pack check: accept only the new base checkpoint, name the old route in the error | `src/pack.rs` (`BASE_REVISION`), `tests/fixtures/pack/<new>/` (`config.json`, index) | Refuses 1017 with the `1017-pack` tag and image `1017` |
| Encoding goldens from the pack's own reference encoder | `tools/gen_encoding_goldens.py --pack <dir> --out tests/fixtures/encoding/pack-<new>-*.json`; the rule in `src/chat.rs` | Five grounding cases; ids checked with `WW_PACK` set |
| Prefix key: pack fingerprint and an epoch bump | `src/prefix.rs` (`PROMPT_PATH_EPOCH`, [CONTRIBUTING rule](../CONTRIBUTING.md#prefix-tier-epoch)) | Epoch 1 → 2; the first boot starts cold |
| Defaults: model directory and container path, drafter | `src/main.rs`, `tools/ww_env.py`, `compose.yml`, `deploy/compose.published.yml`, `deploy/profiles/tp2-prefill.yml`, `deploy/.env.example`, `tools/test_gpu.sh`, harness `production.env` / `override.yml`, `tools/configuration.toml` (then `tools/gen_configuration.py`) | `/mnt/models/dsv41-flash-1214-exl3`; `WW_DRAFTER=released` |
| Explicit `--model-dir` in every compose `command` | The three compose files and the README compose block | Review fix R1 |
| Release-workflow pack pin | `.github/workflows/release-image.yml` (`PACK_REPO`, `PACK_REVISION`), [requirements, Model pack](requirements.md#model-pack) | `aae4c056…` |
| Build recipe path | `build.rs` (`WW_RECIPE_DIR` default), `deploy/build-image.sh`, `deploy/Dockerfile.source` | Kernels unchanged, path moved |
| The recipe's plan, converted (an arm, not the default) | `tools/convert_recipe_plan.py <recipe plan> --out plans/cold-agent30-<new>.json` | Simulated worse than the 1214-ranked plan |
| Records | The pack note, a CHANGELOG draft `## vX.Y.0`, a ledger open item | |

Run the CPU suite before review (`env -u SHELLOPTS bash tools/test_all.sh`, [testing](testing.md)).

## 4. Independent review

**Why:** the engine code was right on 1214; both review findings were deployment order, which the author missed.
Ask a read-only reviewer for the engine changes and for these two questions in particular:

- **Published images:** can main's compose files boot a published image at every point between the merge and the
  release? (1214: no, [R1](notes/pack-1214-2026-12-14-review.md#r1-medium-mains-deploycomposepublishedyml-no-longer-boots-any-published-image).)
- **Workstation roll:** which files outside this repo must change in the same step as the image? (1214: the workstation's
  template, [R2](notes/pack-1214-2026-12-14-review.md#r2-medium-rolling-a-1214-image-on-this-workstation-needs-the-template-and-the-image-pin-changed-together).)

## 5. GPU validation session

**Why:** weights, drafter and routing change together, so every reference, every drafter setting and every
expert plan has to be re-measured. Plan the session per [AGENTS.md](../AGENTS.md) and the
[harness README](../benchmarks/harness/README.md).

1. **Pin the branch image first** (`deploy/build-image.sh host`, then `tools/ww switch-image white-whale:<sha>`). If
   the old pack is already gone, the harness restore would otherwise start an old-pack image.
2. **Gates:** the `model pack: <new>` boot line, `/metrics` `model_pack`, `/v1/models` `metadata.model_pack`,
   `tools/api_conformance.py`, the goldens through the live engine on all four wires plus `count_tokens` (prompt
   tokens = the reference ids), and the prefix tier cold → RAM → disk after a restart.
3. **New references on two boots:** record on one boot with `WW_REF_RECORD=1`, copy them into the harness and
   `tools/needle_hash.py`, check on a second boot without it. Keep the old values in comments.
4. **Drafter width and gate, per drafter:** the widths are boot-only, so one boot per `WW_SPEC_K` / `WW_SPEC_K_SOLO`
   pair; the confidence policy as runtime arms on held engines. On 1214, width 9 → 6 gained +21.8 / +13.3 % on
   planning.
5. **Expert statistics and the cold plan:** one boot with `WW_EXPERT_STATS` over the planning, app and coding
   workloads (snapshot after each); `tools/make_plan.py` with the current weights; `tools/expert_cache_sim.py` to rank
   candidates; boot the best two against controls and compare misses per step on identical texts.
6. **VRAM margins:** a 1 s `nvidia-smi` sampler per phase. Stop the `nvidia-smi` process itself afterwards: the 1214
   session scripts stopped only its subshell.
7. **GPU test suite:** `tools/test_gpu.sh` with `WW_TEST_PACK=<new pack>`. For each failure, build the previous
   release tag's test binary (`tools/ww_build.sh cargo test --release --locked --features
   recipe-prefill,flashinfer-prefill --no-run`, with `WW_RECIPE_DIR` and `WW_PACK` on the new pack) and run that
   test with it. Identical failure: a stale test or an old defect, not a regression. On 1214 this found two stale
   tests and a first-forward defect ([FINDINGS, J3](../FINDINGS.md#j3-three-failing-tests-and-one-real-defect)).
8. **Batch invariance end to end:** fresh concurrent requests equal their solo texts at production settings.

## 6. Roll production

**Why:** the image and every launcher's settings must change together, or production stays down. On this workstation
that is the engine repo's compose files and the workstation template ([workstation](workstation.md)).

In one step:

1. Promote the image the session tested: `LATEST=1 env -u SHELLOPTS bash deploy/build-image.sh promote white-whale:<sha>`
   ([Image selection](operate.md#image-selection)).
2. Workstation template: mount and model directory, drafter, tuned widths, cold plan; then regenerate it ([workstation](workstation.md)).
3. Restart from the production checkout on the merged branch: `tools/ww down && tools/ww up`.
4. Unpin (`tools/ww unpin`) once `latest` is the tested image.

The 1214 roll ran from the session worktree before the merge, because the production checkout still named the old
path. That leaves production depending on a `/tmp` worktree until the checkout catches up; roll from the merged
checkout when possible.

## 7. Release

**Why:** between a merge that moves the pack path and the release, main's compose files name a pack that no
published image reads (R1). Merge and tag together:

1. Finalise the CHANGELOG `## vX.Y.0` section (the release notes come from it); list known open items.
2. Merge, then `git tag vX.Y.0 && git push origin vX.Y.0` (the release workflow publishes the image).
3. Ship fixes found later as a patch release (1214: `v0.2.1`).

## 8. Delete the old pack and tiers

**Why:** until the new pack serves in production and is released, the old pack is the only fallback. On 1214 the
1017 pack and its prefix tiers were deleted before the roll was confirmed (operator side), and nothing could serve
through White Whale until the roll.

- Wait for steps 6 and 7 and for the vLLM stack to have moved.
- Ask for a fresh confirmation, even if a delete was approved earlier.
- Delete the pack directory and only the old pack's prefix-tier directories (`WW_HOST_PREFIX_DIR`, the harness's
  private tiers); new-pack snapshots carry the new fingerprint.

## 9. Re-benchmark against vLLM

**Why:** BENCHMARKS.md and FINDINGS §6 compare the engines on one pack; a new pack makes them stale.

- Run the full comparison on the new pack: two fresh-boot runs per engine, as in
  [session V](../benchmarks/reports/final-native-vs-vllm-20261214.md).
- Update [BENCHMARKS.md](../BENCHMARKS.md) and [FINDINGS §6](../FINDINGS.md#6-where-vllm-still-wins-and-what-is-left).
- On 1214: done 2026-12-15 ([session cmp-1214](../benchmarks/reports/final-native-vs-vllm-20261215.md)).
