FROM ubuntu:24.04@sha256:534baea6a22c03a63003dbc8dbe78fe34bc0d7e595d9a9dc9834884ff530eb55
LABEL org.opencontainers.image.title="White Whale" \
      org.opencontainers.image.description="Native Rust + CUDA TP2 inference engine for DeepSeek V4.1 Flash" \
      org.opencontainers.image.licenses="MIT" \
      io.whitewhale.env-prefix="WW_" \
      io.whitewhale.image="white-whale"
# /metrics build.revision (deploy/build-image.sh passes the checkout revision; empty = the build-time git fallback).
ARG REVISION=
ENV WW_BUILD_REVISION="${REVISION}"
# Empty = portable x86-64 binary; else the -C target-cpu value the binary was built for (deploy/build-image.sh WW_TARGET_CPU).
ARG TARGET_CPU=
LABEL io.whitewhale.target-cpu="${TARGET_CPU}"
COPY target/release/white-whale /usr/local/bin/white-whale
COPY THIRD_PARTY_NOTICES.md LICENSE /usr/share/doc/white-whale/
# Static expert placement plans (WW_COLD_PLAN, WW_BALANCE_PLAN): the repo's plans/*.json ship in the image at /plans.
# A bind mount at /plans (compose.yml, WW_PLANS_DIR) overrides them.
COPY plans/*.json /plans/
ENTRYPOINT ["/usr/local/bin/white-whale"]
