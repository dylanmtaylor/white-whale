#!/usr/bin/env bash
# White Whale GPU suite: the #[ignore]d CUDA/checkpoint tests (docs/testing.md, "GPU and checkpoint tests").
#
# Usage: env -u SHELLOPTS bash tools/test_gpu.sh [--no-features | --pdl-check] [TEST_FILTER] [-- extra libtest args]
#   --no-features   build without recipe-prefill,flashinfer-prefill (default: the production feature set,
#                   which also compiles the feature-only GPU tests; needs WW_FLASHINFER_DIR)
#   --pdl-check     the production feature set plus pdl-check (the WW_PDL=check race amplifier; test builds only)
#   TEST_FILTER     optional libtest name filter (e.g. cuda_index)
#
# Needs exclusive use of both inference GPUs: stop the serving profile first (docs/testing.md has the
# docker compose stop/up pair) and restart it afterwards. The compile runs first (through tools/ww_build.sh, frozen in
# timed windows); each test target then runs only while no compute process holds one of the cards: the check is taken
# after the wrapper's wait for the end of any GPU session and right before every target (ops review pass 3, R5; pass 4,
# S4), and a busy card stops the run (exit 1). GPUs: WW_GPUS (default physical cards 1,2) become CUDA_VISIBLE_DEVICES;
# WW_TEST_DEVICE=0, WW_TEST_PEER=1; checkpoint tests read WW_TEST_PACK (default /mnt/models/dsv41-flash-1214-exl3).
# Tests that need extra opt-in flags (WW_PREFILL_LT=1, WW_GPU_SLOT_TABLE=1, WW_FREE_ALL_DEVICES=1, ...) are
# listed by reason in docs/testing.md; export the flag and pass the test name as TEST_FILTER.
#
# Low-confidence tree speculation (WW_TREE_LOWCONF, docs/notes/tree-speculation-lowconf-2026-12-09.md section 8):
#   kernels (one GPU, bit-identity with the per-path chain kernel + masked-mean oracle, copy/remap helpers) and the
#   drafter candidates (checkpoint): env -u SHELLOPTS bash tools/test_gpu.sh cuda_tree_
#   end-to-end identity (checkpoint; ~2k and ~34k prompts, control and tree arms on one model, tokens + attention
#   and drafter snapshots; needs the production decode path, which this script does not export; its name does not
#   match the filter above):
#     WW_GROUP_ATTN=1 WW_GROUP_ROT=1 WW_GROUP_WIN=1 WW_FAST_ATTN=1 WW_FAST_ATTN_V2=1 WW_FAST_ATTN_V3=1 \
#     WW_FAST_ATTN_V3_MIN_ROWS=16 WW_GPU_INDEX=1 WW_GPU_COMPRESS=1 WW_DECODE_DEVICE_PAIRS=1 WW_PREFILL_GPU_POOL_PAIRS=1 \
#     WW_INDEX_SELECT_BATCH=1 WW_INDEX_SELECT_RADIX=1 WW_DECODE_INDEX_MMA=3 WW_QKV_PREP_FUSE=1 WW_SPLIT_ARGMAX=1 \
#     WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2 WW_CONFIDENCE_THRESHOLD=0.4 WW_SPEC_K_SOLO=6 \
#       env -u SHELLOPTS bash tools/test_gpu.sh cuda_e2e_tree_lowconf -- --nocapture
#
# Decode expert balance (WW_BALANCE_PLAN + WW_EXPERT_BALANCE, docs/notes/expert-balance-2026-12-12.md): end-to-end
#   identity on the checkpoint (~2k and ~34k prompts; one discarded control pass, then arms off / on / on bias -2 / off on
#   one model: tokens over >= 200 decode steps, attention and drafter snapshots, moved jobs > 0). Needs the pinned hot
#   set, a balance plan (tools/make_balance_plan.py; --synthetic 8 when no stats file exists) and production.env
#   exported (the test opens a 2,048-token chunk, which needs WW_TP2_PREFILL=1; session Q, 2026-12-12):
#     python3 tools/make_balance_plan.py --synthetic 8 --cold plans/cold-local.json --out /tmp/balance-synth.json
#     set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
#     WW_COLD_PLAN=$PWD/plans/cold-local.json WW_BALANCE_PLAN=/tmp/balance-synth.json \
#       env -u SHELLOPTS bash tools/test_gpu.sh cuda_expert_balance_identity -- --nocapture
#   (session Q also ran it with WW_FETCH_SPLIT, WW_HOP_FUSION*, WW_EARLY_STAGING unset: the event collect path)
#
# Decode graphs (WW_DECODE_GRAPH=2, docs/notes/decode-graph-50k-2026-12-12.md section 8): end-to-end identity on the
#   checkpoint (~2k and ~34k prompts, >= 200 greedy decode steps per arm; one discarded eager pass, then arms eager /
#   graphs / graphs after a runtime flag change / eager on one model, tokens + attention snapshot equal, graphs replayed,
#   no host sync inside a recording). Boot environment: production.env exported plus WW_DECODE_GRAPH=2 (the 2,048-token
#   chunk needs WW_TP2_PREFILL=1; with only the decode flags no segment is captured; session Q, 2026-12-12):
#     set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
#     WW_COLD_PLAN=$PWD/plans/cold-local.json WW_DECODE_GRAPH=2 \
#       env -u SHELLOPTS bash tools/test_gpu.sh cuda_e2e_decode_graph_identity -- --nocapture
#
# Speculative sampling (WW_SPEC_SAMPLING, docs/notes/spec-sampling-2026-12-10.md): one GPU, no checkpoint;
# ds4_spec_verify vs the CPU reference on random rows (<= 1 % of rows may differ by float ULPs), the device
# committed-token histogram (chi2), ds4_markov_sample's rows and draws, and the adaptive draft
# (WW_SPEC_SAMPLING_ADAPTIVE_TAU: argmax decisions, one-hot rows, the verify histogram on a one-hot row):
#   env -u SHELLOPTS bash tools/test_gpu.sh spec_sampling_kernels -- --nocapture
#
# Split verification and device feed (WW_SPEC_VERIFY_SPLIT, WW_SPEC_SAMPLING_DEVICE,
# docs/notes/planning-gap-ledger-2026-12-12.md section 10; the normaliser levers WW_SPEC_VERIFY_HOIST_Q and
# WW_SPEC_VERIFY_PREFETCH, docs/notes/planning-gap-round2-2026-12-13.md section 6):
#   kernels (no checkpoint; the split kernel bit-identical to ds4_spec_verify at 1-256 blocks per row, also with
#   prefetch 8 / 16 and the hoisted q half; the device feed's async read-back and scatter on one GPU and onto the peer):
#     env -u SHELLOPTS bash tools/test_gpu.sh spec_verify_split_kernel -- --nocapture
#     env -u SHELLOPTS bash tools/test_gpu.sh spec_sampling_device_kernels -- --nocapture
#   end-to-end identity (checkpoint; seeded T = 1, arms control / split 32 / split 7 / feed / split + feed / split 64
#   with hoist, prefetch 16, hoist + prefetch 8, hoist + prefetch 16 + feed / hoist without split / control, one
#   session >= 200 decode steps, then two concurrent sessions: every step's committed tokens and the spec_sampling
#   counters must equal the control's; needs the device embedding gather and the production decode path, which this
#   script does not export):
#     WW_GPU_EMBED=1 WW_GROUP_ATTN=1 WW_GROUP_ROT=1 WW_GROUP_WIN=1 WW_FAST_ATTN=1 WW_FAST_ATTN_V2=1 WW_FAST_ATTN_V3=1 \
#     WW_FAST_ATTN_V3_MIN_ROWS=16 WW_GPU_INDEX=1 WW_GPU_COMPRESS=1 WW_DECODE_DEVICE_PAIRS=1 WW_PREFILL_GPU_POOL_PAIRS=1 \
#     WW_INDEX_SELECT_BATCH=1 WW_INDEX_SELECT_RADIX=1 WW_DECODE_INDEX_MMA=3 WW_QKV_PREP_FUSE=1 WW_SPLIT_ARGMAX=1 \
#     WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2 WW_CONFIDENCE_THRESHOLD=0.4 WW_SPEC_K_SOLO=6 \
#       env -u SHELLOPTS bash tools/test_gpu.sh cuda_spec_sampling_verify_split_matches -- --nocapture
#   (review F2: session Q ran it with production.env exported instead, as for the decode-graph test above: passed)
#
# Lenient acceptance (WW_SPEC_ACCEPT=typical, src/spec_accept.rs): one GPU, no checkpoint; ds4_spec_typical vs the CPU
# reference (<= 1 % of rows may differ near the threshold), own tokens equal to ds4_argmax / ds4_sample:
#   env -u SHELLOPTS bash tools/test_gpu.sh spec_accept_kernel -- --nocapture
#
# Programmatic dependent launch (WW_PDL, docs/notes/pdl-decode-2026-12-12.md section 5):
#   probe first (one GPU, no checkpoint): is the attribute honoured on a non-blocking stream (asserted) and on the
#   legacy default stream the engine decodes on (printed; the plan's go / no-go):
#     env -u SHELLOPTS bash tools/test_gpu.sh cuda_pdl_probe -- --nocapture
#   end-to-end identity (checkpoint; ~2k and ~34k prompts, arms 0 / 1 / check / 0 flipped through the runtime cell,
#   >= 200 decode steps per arm, tokens + target attention snapshot, PDL launches > 0 exactly in the PDL arms). The
#   check arm needs a pdl-check build (--pdl-check; without it the arms are 0 / 1 / 0). It needs the production
#   decode path (hop fusion, HC side stream, grouped attention, ...); take production.env's WW_* settings without its
#   container paths (this script then overrides the prefix tier settings):
#     env $(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs) \
#       env -u SHELLOPTS bash tools/test_gpu.sh --pdl-check cuda_pdl_decode_identity -- --nocapture
#   compute-sanitizer racecheck on a few check-mode decode steps of the short prompt (shared-memory hazards of the
#   converted kernels with the early trigger; racecheck does not see inter-grid global-memory races, the check arm of
#   the identity test does). Build the test binary with `cargo test --release --locked --features
#   recipe-prefill,flashinfer-prefill,pdl-check --no-run` (it prints the unit-test binary: target/release/deps/white_whale-<hash>,
#   or target/release/build/white-whale/<hash>/out/white_whale-<hash> with newer cargo), then with the
#   same production WW_* settings, the variables this script exports and WW_TEST_PDL_RACECHECK=1:
#     compute-sanitizer --tool racecheck --racecheck-report hazard \
#       --kernel-name "regex=mx_project|mx_sum|stable_dot|prepare|mix_update|hc_proj|normalize_rows_v2|qkv_prep|window_out_rot|hop_|route_topk|build_decode_descriptors" \
#       <that binary> model::tests::cuda_pdl_decode_identity --include-ignored --exact --test-threads=1 --nocapture
#
# Decode launch fusion (WW_DECODE_FUSE=prep,hop,entry, docs/notes/planning-gap-round2-2026-12-13.md section 8):
#   kernels (one GPU, no checkpoint; prep and entry fused kernels bit-identical to the separate launches, PDL off / on):
#     env -u SHELLOPTS bash tools/test_gpu.sh cuda_decode_fuse_kernels -- --nocapture
#   hop (two GPUs; the TP wires and the MoE collect with the waits spun inside their consumers, the direct return
#   published by its split sum, the negative controls; the TP test needs WW_TEST_PACK, run it once more with
#   WW_HOP_FUSION_TP_RETURN=direct for the folded signal):
#     env -u SHELLOPTS bash tools/test_gpu.sh cuda_hop_fusion_tp_wire_matches_copy -- --nocapture
#     WW_HOP_FUSION_TP_RETURN=direct env -u SHELLOPTS bash tools/test_gpu.sh cuda_hop_fusion_tp_wire_matches_copy -- --nocapture
#     env -u SHELLOPTS bash tools/test_gpu.sh cuda_hop_fusion_collect_matches_copy -- --nocapture
#   end-to-end identity (checkpoint; ~2k and ~34k prompts, arms off / prep / hop / entry / all with PDL on, all and
#   off with PDL off, >= 200 decode steps per arm, tokens + target attention snapshot, launches saved > 0 exactly for
#   the armed groups). Needs the production decode path, as for the PDL test:
#     env $(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs) \
#       env -u SHELLOPTS bash tools/test_gpu.sh cuda_decode_fuse_identity -- --nocapture
#   late hop timeout (checkpoint, review R1 in docs/notes/code-review-runtime-2026-12-13.md): the last MoE collect
#   wait of one decode step spins to its bound (test hook ds_hop_test_stall_wait); that step must fail with no tokens,
#   found by the late check, and the next request must complete on the fallback path. Production decode path plus a
#   short spin bound:
#     env $(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs) \
#     WW_HOP_FUSION_TIMEOUT_MS=200 env -u SHELLOPTS bash tools/test_gpu.sh cuda_hop_late_timeout_fails_its_own_step -- --nocapture
#
# Resident dispatch (WW_RESIDENT_DISPATCH=1, docs/notes/resident-dispatch-2026-12-13.md):
#   kernels (no checkpoint; one GPU, the gather part needs both): every device maps a cold-plan allocation at its host
#   address; the expert pass over the dispatch builder's descriptors (some experts read from pinned host memory) is
#   bit-identical to the pass over an all-VRAM table holding the same bytes (1 / 3 / 8 tokens, parity -1 / 0, plain
#   and packed decode, PDL off / on); counts and the mapped report; an expert with neither slot nor copy is left out
#   and counted; the peer gather equals the copy + scatter:
#     env -u SHELLOPTS bash tools/test_gpu.sh cuda_resident_dispatch_kernels -- --nocapture
#   the upper-bound grid's cost per expert pass (padded against fitted grid, 1-9 tokens; prints us, plan step 1):
#     env -u SHELLOPTS bash tools/test_gpu.sh cuda_resident_dispatch_padding_cost -- --nocapture
#   end-to-end identity (checkpoint; ~2k and ~34k prompts, arms off / on / on with forced misses / off with forced
#   misses / on with forced misses and WW_DECODE_FUSE=hop / on with every WW_DECODE_FUSE group / off, >= 200 decode
#   steps per arm, tokens + target attention snapshot, host residency map consistent after every arm;
#   a forced-miss arm evicts every unpinned backbone slot before the request and every 8 decode steps). Needs the
#   pinned hot set, the cold plan and the production decode path, as for the PDL test but keeping WW_COLD_PLAN:
#     env $(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs) \
#     WW_COLD_PLAN=$PWD/plans/cold-local.json \
#       env -u SHELLOPTS bash tools/test_gpu.sh cuda_resident_dispatch_identity -- --nocapture
#
# First forward after Model::open (session pack-1214-inv, benchmarks/reports/session-pack-1214-inv-20261215.md): the
#   same 3-token request twice must give equal tokens and KV (the side-stream tail used to upload its projection weight
#   inside the side-stream region on first use). Needs WW_FUSE_RESIDUAL=1 and WW_HC_SIDE_STREAM=1; production decode path:
#     env $(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs) \
#       env -u SHELLOPTS bash tools/test_gpu.sh cuda_first_forward_matches_the_warm_forward -- --nocapture
#
# Native code review fixes (docs/notes/code-review-native-2026-12-13.md, F1-F3):
#   F1 hop abort word (two GPUs, no checkpoint): ten pollers on a number nobody publishes at the 10 s bound end in
#   < 15 s (one timeout, nine aborts; ~100 s before), then in a new step one poller times out again and two
#   spin-folded consumers of four CTAs abort (timeouts 2, aborts 17: an abort is not a timeout):
#     env -u SHELLOPTS bash tools/test_gpu.sh cuda_hop_timeout_aborts_the_step -- --nocapture
#   F1 with R1's step checks (docs/notes/native-timeouts-2026-12-13-review.md): rerun the late hop timeout test above
#   (cuda_hop_late_timeout_fails_its_own_step, WW_HOP_FUSION_TIMEOUT_MS=200) on the branch: the request after the
#   failed step must complete.
#   F2 tiny temperature (one GPU): tp = 1e-40 arms of the spec_sampling_kernels and spec_verify_split_kernel tests
#   above (every draft rejected, the target's argmax committed, split equal to the single block).
#   F3 slow decode builder (one GPU, WW_FAST_BUILD unset): 2,000 builds, counts[2] equal to the host's miss count;
#   then the race check (build the test binary with --no-run as for the PDL racecheck above):
#     env -u SHELLOPTS bash tools/test_gpu.sh cuda_slow_builder_counts_every_missing_route -- --nocapture
#     compute-sanitizer --tool racecheck --racecheck-report hazard --kernel-name "regex=build_decode_descriptors" \
#       <that binary> moe::tests::cuda_slow_builder_counts_every_missing_route --include-ignored --exact --test-threads=1
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck source=ww_env.sh
source tools/ww_env.sh; ww_env_import  # legacy-prefix exports -> WW_*
gpus=${WW_GPUS:-1,2}
gpus_free() { # gpus_free WHEN: exit 1 while a compute process holds one of the inference cards
    local busy
    busy=$(nvidia-smi -i "$gpus" --query-compute-apps=pid,process_name --format=csv,noheader || true)
    [[ -z $busy ]] && return 0
    echo "test_gpu: the inference GPUs are in use ($1); stop the serving profile first:" >&2
    echo "$busy" >&2
    exit 1
}
# internal: `test_gpu.sh --gpus-free WHEN`, the wrapper's test gate (WW_BUILD_TEST_GATE, below)
if [[ ${1:-} == --gpus-free ]]; then gpus_free "${2:-now}"; exit 0; fi
features=(--features recipe-prefill,flashinfer-prefill)
if [[ ${1:-} == --no-features ]]; then features=(); shift; fi
if [[ ${1:-} == --pdl-check ]]; then
    features=(--features "recipe-prefill,flashinfer-prefill,pdl-check"); shift
fi
filter=()
if [[ $# -gt 0 && $1 != -- ]]; then filter=("$1"); shift; fi
[[ ${1:-} == -- ]] && shift
uuids=$(nvidia-smi -i "$gpus" --query-gpu=uuid --format=csv,noheader | paste -sd,)
[[ -n $uuids ]] || { echo "test_gpu: no GPUs for WW_GPUS=$gpus" >&2; exit 1; }
if [[ ${#features[@]} -gt 0 && -z ${WW_FLASHINFER_DIR:-} ]]; then
    echo "test_gpu: set WW_FLASHINFER_DIR (FlashInfer 946200de) or pass --no-features" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES=$uuids WW_TEST_DEVICE=${WW_TEST_DEVICE:-0} WW_TEST_PEER=${WW_TEST_PEER:-1} \
    WW_TEST_CUDA_DEVICE=${WW_TEST_CUDA_DEVICE:-0} WW_TEST_PACK=${WW_TEST_PACK:-/mnt/models/dsv41-flash-1214-exl3}
# The production engine flags the fixtures were validated with (same set as docs/testing.md); WW_DRAFTER=released
# since the 1214 pack (no code-tuned head; docs/notes/pack-1214-2026-12-14.md).
export WW_DRAFTER=released WW_PREFIX_RAM_MIB=1024 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_PROMPT_LOOKUP=1 \
    WW_OUTPUT_LOOKUP=repeated WW_ADAPTIVE_LOOKUP=1 WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 WW_AGENT_TEXT_CACHE=1 \
    WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1 \
    WW_EXPERT_EVICTION=lfu
# Through the build wrapper (AGENTS.md "Build and test"): memory cap and shared target. The compile is a build (frozen
# in timed windows, bounded by WW_BUILD_MAX_WAIT_S); its JSON lists the test targets. Each target then runs through the
# wrapper again (compiled already). The wrapper's unfrozen test phase first waits until no GPU session is in progress
# (a session's driver ends only once production is up or known DOWN), then runs this script's GPU-free check as its
# test gate, right before the target's tests (ops review pass 4, S4: the check used to come before that wait). Before
# the gate it takes the GPU job lock (WW_BUILD_TEST_LOCK = WW_GPU_LOCK, default /tmp/ds4-gpu-job.lock, the lock every
# harness boot holds: lib.sh server_up / stop_production) and holds it until the target's tests end; held by another
# process: exit 75 (ops review pass 5, T3). A caller that holds the lock already passes it down, by the harness's
# reentrant rule (tools/ww_env.sh ww_gpu_lock; ops review pass 6, U2): an inherited descriptor (a session script's
# `exec 9>>"$WW_GPU_LOCK"; flock 9; export WW_GPU_LOCK_FD=9`, or `flock /tmp/ds4-gpu-job.lock tools/test_gpu.sh ...`)
# or an ancestor that holds it (its descriptor's /proc fdinfo shows the lock; ops review pass 7, V1; pass 8, W5). The
# exported WW_* engine flags above pass through to the test binaries.
build=(env -u SHELLOPTS bash tools/ww_build.sh)
cargo=(cargo test --release --locked "${features[@]}")
targets=$("${build[@]}" "${cargo[@]}" --no-run --message-format=json < /dev/null | python3 -I -c '
import json, sys
for line in sys.stdin:
    try:
        m = json.loads(line)
    except ValueError:
        continue
    if m.get("reason") == "compiler-artifact" and m.get("executable") and m["profile"].get("test"):
        t = m["target"]
        print("--lib" if "lib" in t["kind"] else "--%s %s" % (t["kind"][0], t["name"]))')
[[ -n $targets ]] || { echo "test_gpu: the compile listed no test targets" >&2; exit 1; }
self=$(printf '%q' "$PWD/tools/test_gpu.sh")
while read -r -a target; do
    gate="bash $self --gpus-free $(printf '%q' "before cargo test ${target[*]}")"
    WW_BUILD_NO_FREEZE_TESTS=1 WW_BUILD_TEST_LOCK=${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock} WW_BUILD_TEST_GATE=$gate \
        "${build[@]}" "${cargo[@]}" "${target[@]}" "${filter[@]}" -- --include-ignored --test-threads=1 "$@" < /dev/null
done <<< "$targets"
