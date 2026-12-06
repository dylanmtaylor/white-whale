# Debugger sidecar for hang_stacks.sh: gdb only, same base as the engine image (libc/libstdc++ versions match,
# so gdb's unwinder reads the engine's libraries without surprises). Build:
#   docker build -t ds4-gdb:local -f benchmarks/harness/hang/gdb-sidecar.Dockerfile benchmarks/harness/hang
# (hang_stacks.sh builds it on first use when the image is missing; it mounts sidecar_dump.sh at run time, so script
# changes need no rebuild. Same content as the ad-hoc ds4-gdb:local used by the 2026-12-06 watchdogs.)
FROM ubuntu:24.04@sha256:534baea6a22c03a63003dbc8dbe78fe34bc0d7e595d9a9dc9834884ff530eb55
RUN apt-get update -qq && apt-get install -y -qq gdb >/dev/null && rm -rf /var/lib/apt/lists/*
