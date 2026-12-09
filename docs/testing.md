# Testing

Run the host-side Rust and Python tests from the root of the engine checkout. The Rust build compiles the CUDA sources and needs the CUDA toolkit.

```sh
cargo test --release --locked
python3 -m unittest discover -s tests -p 'test_*.py'
```

## GPU and checkpoint tests

The GPU suite needs exclusive use of both inference GPUs. Let active requests finish before stopping the coding profile. Run the commands below from the checkout root with the same exported `WW_API_KEY` (or `LITELLM_MASTER_KEY`) used at startup, or add `--env-file deploy/.env` immediately after `docker compose` in both commands (on the managed workstation: `--env-file ../models/.env`). The suite includes checkpoint tokenizer, real EXL3, attention, peer-copy, speculative rollback and sampling fixtures.

```sh
export WW_RUN_UID="$(id -u)" WW_RUN_GID="$(id -g)"
docker compose -f compose.yml -f deploy/profiles/decode-round2.yml -f deploy/profiles/coding.yml -f deploy/profiles/concurrent-coding.yml stop
export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/RTX PRO 6000/{print $2}' | paste -sd,)"
WW_DRAFTER=code WW_PREFIX_RAM_MIB=1024 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_PROMPT_LOOKUP=1 WW_OUTPUT_LOOKUP=repeated WW_ADAPTIVE_LOOKUP=1 WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 WW_AGENT_TEXT_CACHE=1 WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1 WW_EXPERT_EVICTION=lfu WW_TEST_DEVICE=0 WW_TEST_CUDA_DEVICE=0 WW_TEST_PACK=/mnt/models/dsv41-flash-exl3 cargo test --release --locked -- --include-ignored --test-threads=1
docker compose -f compose.yml -f deploy/profiles/decode-round2.yml -f deploy/profiles/coding.yml -f deploy/profiles/concurrent-coding.yml up --no-build -d --wait
```

### FlashInfer SM120 prompt attention

The optional `flashinfer-prefill` feature compiles the DSV4 single- and dual-cache kernels from FlashInfer commit `946200de1ae94fc93fdd0926f0a13afd1fa7f0f1`. Set `WW_FLASHINFER_DIR` to the checkout root or installed FlashInfer package's `data` directory containing `csrc/` and `include/`. The build verifies the source hashes. On the serving process set `WW_FLASHINFER_PREFILL=1` to use the kernels during target prompt evaluation. Its prefix snapshots have a separate namespace.

```bash
cargo test --release --features flashinfer-prefill flash_prefill_workspace
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" WW_TEST_DEVICE=0 \
  cargo test --release --features flashinfer-prefill cuda_flash_mla -- --ignored --nocapture
```

Build the two-rank expert and FlashInfer kernels into the serving image from the engine checkout. The build uses the model pack's `recipe/` folder and needs the pinned FlashInfer source tree.

```sh
cargo build --release --locked --features recipe-prefill,flashinfer-prefill
docker build -t ds4-flash-rs:tp2-prefill-20261127 .
export WW_FLASHINFER_PREFILL=1
docker compose -f compose.yml -f deploy/profiles/decode-round2.yml -f deploy/profiles/coding.yml -f deploy/profiles/concurrent-coding.yml -f deploy/profiles/tp2-prefill.yml up -d --force-recreate --no-build --wait
```

### SM120 E4M3 prompt index scores

`WW_PREFILL_INDEX_FP8=1` selects the native FP8 MMA scorer for target prompt evaluation and gives those prefix snapshots their own namespace. The scorer prepares each query row once, checks that every component round-trips through E4M3 with a per-head scale, and uses BF16 MMA for incompatible rows. The GPU selection fixture checks signed near-cutoff scores, earliest tie winners, complete position and block selections, and full selection timing at up to 524,288 positions.

```bash
CUDA_VISIBLE_DEVICES=<inference-gpu-uuid> WW_TEST_DEVICE=0 \
  cargo test --release cuda_index -- --ignored --test-threads=1 --nocapture
```

### Resident ratio-two compressor pooling

`WW_PREFILL_GPU_POOL_PAIRS=1` computes two-token gate-weighted pooling on the inference GPU during resident target prompt evaluation. At odd chunk boundaries the engine keeps the unpaired projected KV and gate row in the snapshot format. Verification uses the host pooling and capture path. The opt-in prefix namespace accounts for CPU and CUDA exponential rounding.

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/RTX PRO 6000/{print $2}' | paste -sd,)"
WW_TEST_PACK=/mnt/models/dsv41-flash-exl3 WW_TEST_DEVICE=0 \
  cargo test --release pool_pairs -- --ignored --test-threads=1 --nocapture
```

### Batched SM120 MQA prompt scoring

`WW_PREFILL_BATCHED_MQA=1` scores four adjacent prompt queries against each 128-key tile. Eight warps share the tile's keys across queries. The adapter reads the native 132-byte key records directly and retains the engine's ordered FP32 head reduction. Production dispatch uses the four-query tile for contiguous scans with at least 16,384 keys, four queries and 1,048,576 query/key pairs. Smaller scans and per-query filtered candidates use the single-query scorer. A query that cannot round-trip through scaled E4M3 uses BF16. The option has its own prefix namespace.

The port follows the installed DeepGEMM `sm120_fp8_mqa_logits<32,128,false,4,128,2,3,188,128,256,float>` scheduling and MMA geometry. The reference header in vLLM image `sha256:3689a42b8a151bf85d72d03b733ec6f353dba5936ff2558b577687c4f5908aa0` has SHA-256 `6f6dbf1158c2e5571bb90835a673f74cfc64f4c28e22a0f3f77ce73c554d702c`. The native build compiles the adapter with nvcc and has no runtime dependency on DeepGEMM. [DeepGEMM license](../THIRD_PARTY_NOTICES.md)

Run the `cuda_index` fixtures above. They compare every MQA score bit against single-query E4M3 on quantized random data, check BF16 fallback, masked candidates, signed cutoffs and exact ties, and print complete top-k selection timings for both implementations.

### Sampled prompt top-512 selection

`WW_PREFILL_SAMPLED_TOPK=1` enables an exact top-512 selector on batches with multiple query rows, widths of at least 8,192 and either prompt MMA scorer enabled. It samples a threshold for each row, keeps every qualifying rank and sorts the compact row. Rows with fewer than 512 or more than 2,048 qualifiers use hierarchical tile selection. The ranking includes signed score order and the chronological tie break. The GPU fixture checks the two rescue branches, mixed rows, ties and masked positions against a CPU reference.

```bash
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_120f tools/check_prompt_selection.cu -o /tmp/check_prompt_selection
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" WW_TEST_DEVICE=0 WW_BATCH_TOPK=1
/tmp/check_prompt_selection
for enabled in 0 1; do
  WW_PREFILL_SAMPLED_TOPK="$enabled" cargo test --release --locked cuda_index -- --ignored --test-threads=1 --nocapture
done
```

### Six resident 404k-token code reviews

With the candidate profile running on an idle native endpoint, use its API key in `DSV41_API_KEY` or `LITELLM_MASTER_KEY`. Each invocation generates a fresh seed and submits six distinct Python modules concurrently in one pass. The receipt requires six admissions, zero prefix reuse or swapping, completed streams, and a single metrics observation with all six decoding and their full prompt token count resident before the first stream ends. The client samples available host RAM and free GPU memory on the `WW_GPUS` cards (default physical cards 1 and 2) for localhost runs.

```sh
python3 tools/six_capacity.py --base http://127.0.0.1:8001 --out six-capacity.json
```

### Two-GPU prompt index search

`WW_TP2_INDEX=1` alternates whole query tiles between both GPUs for contiguous target-prefill searches before layer 20. A search needs at least 128 query rows, 16,384 source positions and two tiles. Each rank runs the original tile geometry. The peer pulls query and weight rows into local scratch with a coalesced kernel, writes chronological top-512 IDs to the layer owner, and retires its stream before caller buffers can be released. Each GPU can retain up to three peer index mirrors and a transfer workspace, capped at 256 MiB total and shared across sessions. VRAM pressure can reclaim these allocations. Restoring or truncating a session invalidates its key identity. Limited peer access or an optional allocation failure uses the owner path.

The GPU test compares both rank directions, append-only mirror copies, truncation, eviction and the memory-cap fallback.

On two RTX PRO 6000 Blackwell cards, the 512-query index-stage median with resident mirrors was 1.178/4.298/8.624 ms on the owner GPU versus 0.713/2.295/4.496 ms split across both GPUs at 32,768/131,072/252,500 indexed positions. Batched-MQA medians were 1.090/3.923/7.958 ms versus 0.671/2.106/4.186 ms. These are index-stage timings only; end-to-end request TTFT has not been qualified. The recommended TP2 profile enables the flag; set `WW_TP2_INDEX=0` to disable it.

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "${WW_GPUS:-1,2}" --query-gpu=uuid --format=csv,noheader | paste -sd,)"
WW_TEST_PACK=/mnt/models/dsv41-flash-exl3 WW_TP2_INDEX=1 WW_PREFILL_INDEX_FP8=1 WW_PREFILL_SAMPLED_TOPK=1 \
  cargo test --release --locked cuda_peer_index -- --ignored --nocapture --test-threads=1
```

`WW_CP_INDEX=1` (default off, stage 1a of [context-parallel decode indexing](context-parallel-attention-2026-12-05.md)) splits the unfiltered decode index scans of layers 2/8/14/20 by 8,192-token block across both GPUs, one exchange per layer for all sessions, and merges the two local top-512 lists exactly (score mode 2 only). The model-free GPU test batches several sessions and compares picks and layer-20 candidate blocks with the unsharded scan, including after a rollback with rewritten keys. Validate the arena allow-list entry with `WW_DECODE_ARENA_POISON=1`. Run it with and without the production selector flags:

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "${WW_GPUS:-1,2}" --query-gpu=uuid --format=csv,noheader | paste -sd,)"
WW_PREFILL_SAMPLED_TOPK=1 WW_BATCH_TOPK=1 \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill cuda_cp_index -- --ignored --nocapture --test-threads=1
cargo test --release --locked --features recipe-prefill,flashinfer-prefill cuda_cp_index -- --ignored --nocapture --test-threads=1
```
