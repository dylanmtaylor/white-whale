#!/bin/bash
# E3 pre-boot GPU tests (experiment/decode-arena-v2 merged with main), host GPUs 1,2 only, production stopped.
cd /tmp/ds4-arena-v2
export CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID
F="--release --locked --features recipe-prefill,flashinfer-prefill"
t() { name=$1; shift; echo "=== $name $(date -Is)"; "$@"; echo "=== $name rc=$?"; }
t arena_v2_canary env DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 CUDA_VISIBLE_DEVICES=1,2 nice -n 19 cargo test $F cuda_decode_arena_v2_peer_read_needs_a_join_before_drop -- --ignored --nocapture
t arena_v1_peer env DS4_FREE_ALL_DEVICES=1 DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 CUDA_VISIBLE_DEVICES=1,2 nice -n 19 cargo test $F cuda_decode_arena_does_not_reuse_while_peer_side_stream_reads -- --ignored --nocapture
echo ALL_DONE
