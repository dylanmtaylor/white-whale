FROM ubuntu:24.04@sha256:534baea6a22c03a63003dbc8dbe78fe34bc0d7e595d9a9dc9834884ff530eb55
LABEL org.opencontainers.image.title="White Whale" \
      org.opencontainers.image.description="Native Rust + CUDA TP2 inference engine for DeepSeek V4.1 Flash" \
      org.opencontainers.image.licenses="MIT" \
      io.whitewhale.env-prefix="WW_" \
      io.whitewhale.image="white-whale"
COPY target/release/ds4-flash-rs /usr/local/bin/ds4-flash-rs
COPY THIRD_PARTY_NOTICES.md LICENSE /usr/share/doc/ds4-flash-rs/
ENTRYPOINT ["/usr/local/bin/ds4-flash-rs"]
