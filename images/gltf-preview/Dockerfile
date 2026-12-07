# Headless glTF/GLB turntable previews for xgpu nodes: a static-ish Rust binary on wgpu (Vulkan).
#
#   docker build -t xgpu-gltf-preview:0.1.0 images/gltf-preview
#   docker run --rm -v "$PWD:/work" xgpu-gltf-preview:0.1.0 \
#     gltf-preview --input /work/in/model.glb --output-dir /work/out --views 8
#
# With `--gpus all` (NVIDIA Container Toolkit) wgpu picks the NVIDIA Vulkan driver; without a GPU it
# falls back to Mesa lavapipe, a CPU Vulkan implementation, so thumbnails also render on CPU-only nodes.

FROM rust:1.91-bookworm AS build

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --locked \
 && install -m 0755 target/release/gltf-preview /usr/local/bin/gltf-preview


FROM debian:bookworm-slim

LABEL org.opencontainers.image.title="xgpu-gltf-preview" \
      org.opencontainers.image.description="Headless wgpu turntable renders of glTF models for xgpu nodes" \
      org.opencontainers.image.version="0.1.0"

# libvulkan1: the Vulkan loader wgpu opens at runtime; mesa-vulkan-drivers: lavapipe (CPU) fallback.
# The NVIDIA ICD and driver libraries are injected by the container toolkit (graphics capability).
RUN apt-get update \
 && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /usr/local/bin/gltf-preview /usr/local/bin/gltf-preview

RUN useradd --uid 10001 --user-group --no-create-home --home-dir /tmp preview \
 && mkdir /work && chown preview:preview /work

# graphics: Vulkan ICD + libGLX_nvidia, utility: nvidia-smi.
ENV HOME=/tmp \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=graphics,utility \
    WGPU_BACKEND=vulkan \
    XDG_RUNTIME_DIR=/tmp

USER preview
WORKDIR /work

CMD ["gltf-preview", "--help"]
