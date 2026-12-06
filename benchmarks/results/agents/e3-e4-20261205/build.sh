#!/bin/bash
# build.sh <worktree> <logname>: release build with the production features.
cd "$1" || exit 1
nice -n 19 env CARGO_BUILD_JOBS=8 CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
  cargo build --release --locked --features recipe-prefill,flashinfer-prefill
echo "rc=$? $(date -Is) head=$(git rev-parse --short HEAD) sha256=$(sha256sum target/release/ds4-flash-rs | cut -c1-16)"
