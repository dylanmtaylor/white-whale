#!/usr/bin/env bash
# White Whale CPU test suite: every host-side check in dependency order, no GPU, no containers.
#
# Usage: env -u SHELLOPTS bash tools/test_all.sh [--quick]
#   --quick   skip the debug `cargo test` (the slowest step; release builds are still tested)
#
# Steps: bash -n on every tracked *.sh, py_compile on tools/ and benchmarks/harness/, the env-prefix, the pre-rename
# name check (tools/check_names.py) and
# CONFIGURATION.md staleness checks, the Python unittest suite, cargo test --release without features,
# cargo test --release with recipe-prefill,flashinfer-prefill (the production feature set), the
# warm-bracket harness in --dry-run and --mock mode, and cargo test (debug, no features).
# Every step runs with CUDA_VISIBLE_DEVICES= (no GPU). The cargo steps run through tools/ww_build.sh (memory cap,
# shared target directory; WW_BUILD_TARGET= keeps the checkout's own target/): their compile phase is frozen during
# benchmark windows, their tests run unfrozen once no window is open (a frozen test fails its wall-clock timeouts
# after the thaw; ops review pass 2, N8). The Python and harness-mock steps, which have timeouts of their own, start
# only when no window is open either (tools/ww_build.sh --wait-windows). Run this script directly, not through the
# wrapper: a wrapped run would freeze every step. The feature build needs WW_FLASHINFER_DIR (FlashInfer
# 946200de checkout) and the model pack's recipe/ (WW_RECIPE_DIR, default /mnt/models/dsv41-flash-1214-exl3/recipe);
# without them that step is reported SKIP, not FAIL. Prints a summary; exits 1 if any step failed.
# The Python suite runs in the test sandbox (tests/_sandbox.py, docs/testing.md "Test sandbox"): no test reaches docker,
# nvidia-smi, systemd, production or the real markers and locks.
# GPU-gated tests: tools/test_gpu.sh (docs/testing.md).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck source=ww_env.sh
source tools/ww_env.sh; ww_env_import  # legacy-prefix exports -> WW_*
quick=0
for a in "$@"; do
    case $a in
    --quick) quick=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "test_all: unknown option $a" >&2; exit 64 ;;
    esac
done
export CUDA_VISIBLE_DEVICES=
BUILD=(env -u SHELLOPTS bash tools/ww_build.sh)   # cargo steps: AGENTS.md "Build and test"
if [[ -n ${WW_BUILD_INSIDE:-} && -d /proc/${WW_BUILD_INSIDE} ]]; then
    echo "test_all: warning: running inside tools/ww_build.sh (pid $WW_BUILD_INSIDE): a timed window freezes every" \
         "step, and frozen tests can fail their timeouts. Run env -u SHELLOPTS bash tools/test_all.sh directly" >&2
fi
# wait_windows: no timed window open (tools/ww_build.sh --wait-windows; bounded by WW_BUILD_MAX_WAIT_S)
wait_windows() { "${BUILD[@]}" --wait-windows; }
logdir=$(mktemp -d /tmp/ww-test-all.XXXXXX)
declare -a names=() results=() notes=()
failed=0

# step NAME CMD...: run CMD with its output in $logdir/NAME.log, record PASS/FAIL, duration and the test counts.
step() {
    local name=$1; shift
    local log="$logdir/$name.log" t0=$SECONDS rc
    printf '== %-22s ' "$name"
    "$@" >"$log" 2>&1; rc=$?
    local counts
    counts=$(grep -E '^test result:|^Ran [0-9]+ tests|^(OK|FAILED)( \(|$)' "$log" \
        | sed -E 's/^test result: (ok|FAILED)\. ([0-9]+) passed; ([0-9]+) failed; ([0-9]+) ignored.*/\2 passed, \3 failed, \4 ignored/' \
        | paste -sd';' -)
    names+=("$name")
    if [[ $rc == 0 ]]; then results+=(PASS); else results+=(FAIL); failed=1; fi
    notes+=("$((SECONDS - t0)) s${counts:+; $counts}")
    echo "${results[-1]} ($((SECONDS - t0)) s)"
    if [[ $rc != 0 ]]; then tail -n 30 "$log" | sed 's/^/    /'; fi
}
skip() { names+=("$1"); results+=(SKIP); notes+=("$2"); printf '== %-22s SKIP (%s)\n' "$1" "$2"; }

bash_syntax() {
    local f bad=0
    while IFS= read -r f; do bash -n "$f" || { echo "bash -n failed: $f"; bad=1; }; done < <(git ls-files '*.sh')
    echo "$(git ls-files '*.sh' | wc -l) scripts checked"
    return $bad
}
py_syntax() {
    git ls-files 'tools/*.py' 'benchmarks/harness/*.py' | xargs python3 -m py_compile \
        && echo "$(git ls-files 'tools/*.py' 'benchmarks/harness/*.py' | wc -l) files compiled"
}

step bash-syntax bash_syntax
step py-compile py_syntax
step env-prefix python3 tools/env_rename.py --check .
step names python3 tools/check_names.py .
step configuration-md python3 tools/gen_configuration.py --check
# the test sandbox (tests/_sandbox.py) is automatic through each module's first import; WW_TEST_SANDBOX=1 also makes
# tools/ww up / down / switch-image / rollback and deploy/build-image.sh refuse (exit 3) from the first process on
wait_windows || exit 2
step python-unittest env WW_TEST_SANDBOX=1 python3 -m unittest discover -s tests -p 'test_*.py'
step cargo-release "${BUILD[@]}" cargo test --release --locked
recipe=${WW_RECIPE_DIR:-${WW_MODEL_DIR:-/mnt/models/dsv41-flash-1214-exl3}/recipe}
# the wrapper's default when unset (deploy/.env, else the workstation's checkout)
if [[ -z ${WW_FLASHINFER_DIR:-} ]]; then
    WW_FLASHINFER_DIR=$("${BUILD[@]}" --dry-run true | sed -n 's/^flashinfer: //p' | grep -v '^<unset>$')
    [[ -n $WW_FLASHINFER_DIR ]] && export WW_FLASHINFER_DIR
fi
if [[ -z ${WW_FLASHINFER_DIR:-} || ! -d ${WW_FLASHINFER_DIR:-/nonexistent}/csrc ]]; then
    skip cargo-release-features "WW_FLASHINFER_DIR is not a FlashInfer 946200de checkout"
elif [[ ! -f $recipe/kernels/xmoe_do_i8/dof_gemm.cu ]]; then
    skip cargo-release-features "no recipe kernel under $recipe (set WW_RECIPE_DIR or WW_MODEL_DIR)"
else
    step cargo-release-features env WW_RECIPE_DIR="$recipe" \
        "${BUILD[@]}" cargo test --release --locked --features recipe-prefill,flashinfer-prefill
fi
step warm-bracket-dry env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh --dry-run C X1:WW_FOO=1 C
wait_windows || exit 2
step warm-bracket-mock env -u SHELLOPTS WW_BENCH_OUT="$logdir/warm-mock" \
    bash benchmarks/harness/warm_bracket.sh --mock C X1:WW_MOCK_SPEED=0.9 C
if [[ $quick == 1 ]]; then
    skip cargo-debug "--quick"
else
    step cargo-debug "${BUILD[@]}" cargo test --locked
fi

echo
echo "Summary (logs: $logdir)"
for i in "${!names[@]}"; do printf '  %-4s %-24s %s\n' "${results[i]}" "${names[i]}" "${notes[i]}"; done
if [[ $failed == 1 ]]; then echo "test_all: FAILED"; exit 1; fi
echo "test_all: all steps passed"
