# Dynamo frontend with one local patch: the Anthropic /v1/messages endpoint maps
# output_config.effort onto DeepSeek V4's reasoning_effort (see
# anthropic-effort.patch). Upstream v1.4.2 drops the effort level, so Claude
# Code's /effort never reaches the model.
#
# Only the Rust extension (dynamo._core) changes; it is rebuilt from the same
# tag the base image ships and installed over it.
ARG DYNAMO_VERSION=1.4.2

FROM ubuntu:24.04 AS build
ARG DYNAMO_VERSION
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
        build-essential clang libclang-dev cmake pkg-config libssl-dev curl ca-certificates \
        unzip git python3 python3-dev python3-venv libnuma-dev libhwloc-dev \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sSL -o /tmp/protoc.zip https://github.com/protocolbuffers/protobuf/releases/download/v25.3/protoc-25.3-linux-x86_64.zip \
    && unzip -o -q /tmp/protoc.zip -d /usr/local bin/protoc 'include/*' && rm /tmp/protoc.zip
ENV PROTOC=/usr/local/bin/protoc CARGO_HOME=/cargo RUSTUP_HOME=/cargo/rustup PATH=/cargo/bin:/venv/bin:$PATH
# The toolchain pinned by the tag's rust-toolchain.toml.
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --default-toolchain 1.96.1 --profile minimal
RUN python3 -m venv /venv && pip install -q 'maturin[patchelf]'
RUN git clone -q --depth 1 --branch v${DYNAMO_VERSION} https://github.com/ai-dynamo/dynamo.git /opt/dynamo
COPY anthropic-effort.patch /tmp/
RUN cd /opt/dynamo && git apply /tmp/anthropic-effort.patch
# Same feature set as upstream's runtime wheel builder, minus media-ffmpeg,
# which the frontend does not use.
RUN cd /opt/dynamo/lib/bindings/python \
    && maturin build --release --features "kv-indexer,slot-tracker,select-service,mm-routing,aic-forward-pass" --out /dist

FROM nvcr.io/nvidia/ai-dynamo/vllm-runtime:${DYNAMO_VERSION}
COPY --from=build /dist/ /tmp/dist/
# The base image runs as the unprivileged "dynamo" user; site-packages is root's.
USER root
RUN pip install --no-deps --force-reinstall --break-system-packages /tmp/dist/*.whl && rm -rf /tmp/dist
USER dynamo
