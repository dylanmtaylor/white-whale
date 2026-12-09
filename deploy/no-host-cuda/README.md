Empty stand-in for the host CUDA toolkit. `deploy/bundled-cuda.env` points `WW_CUDA_DIR` here and mounts it
at `WW_HOST_CUDA_TARGET=/opt/no-host-cuda`, so the self-contained image (deploy/Dockerfile.source) keeps its
bundled libraries in /usr/local/cuda/lib64. See docs/notes/portability-2026-12-09.md.
