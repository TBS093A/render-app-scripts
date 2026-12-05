# ffmpeg for the xgpu video-encode workload: Ubuntu's build (libx264, libx265, NVENC through the
# host driver), no entrypoint (the backend's command starts with "ffmpeg"), non-root.
#
#   docker build -t xgpu-ffmpeg:6.1 images/ffmpeg
#
# NVENC needs the NVIDIA Container Toolkit on the host (`docker run --gpus all`) and the "video"
# driver capability below; libnvidia-encode comes from the host driver.

FROM ubuntu:24.04

LABEL org.opencontainers.image.title="xgpu-ffmpeg" \
      org.opencontainers.image.description="ffmpeg (x264, x265, NVENC) for xgpu video-encode"

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --uid 10001 --user-group --no-create-home --home-dir /tmp ffmpeg \
 && mkdir /work && chown ffmpeg:ffmpeg /work

ENV HOME=/tmp \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=video,utility

USER ffmpeg
WORKDIR /work

CMD ["ffmpeg", "-version"]
