# Headless Blender for xgpu nodes: the official Linux build, no GUI, no entrypoint, non-root.
#
#   docker build -t xgpu-blender:4.2.23 images/blender
#
# GPU rendering needs the NVIDIA Container Toolkit on the host (`docker run --gpus all`); the CUDA and
# OptiX user-space libraries come from the host driver, Blender ships its own kernels.

FROM ubuntu:24.04 AS download

ARG BLENDER_VERSION=4.2.23
ARG BLENDER_SHA256=bea0eb3146be13eae6225409a117b215184f41b7f79e799f97cb3abb8f6dc404

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl xz-utils \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/blender.tar.xz \
      "https://download.blender.org/release/Blender${BLENDER_VERSION%.*}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
 && echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum -c - \
 && mkdir /opt/blender \
 && tar -xJf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
 && rm /tmp/blender.tar.xz


FROM ubuntu:24.04

ARG BLENDER_VERSION=4.2.23
LABEL org.opencontainers.image.title="xgpu-blender" \
      org.opencontainers.image.description="Headless Blender ${BLENDER_VERSION} LTS for xgpu render nodes" \
      org.opencontainers.image.version="${BLENDER_VERSION}"

# X11/GL client libraries the official build links against even in background (-b) mode.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 libgl1 libegl1 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=download /opt/blender /opt/blender

RUN useradd --uid 10001 --user-group --no-create-home --home-dir /tmp blender \
 && mkdir /work && chown blender:blender /work

# compute: CUDA, utility: nvidia-smi, graphics: libnvoptix (OptiX) and EGL.
ENV PATH=/opt/blender:${PATH} \
    HOME=/tmp \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

USER blender
WORKDIR /work

CMD ["blender", "--version"]
