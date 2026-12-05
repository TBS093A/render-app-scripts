# Python with PyTorch (CUDA), Hugging Face transformers, diffusers and peft for the xgpu batch-inference,
# image-generation and lora-finetune workloads:
# no entrypoint (the backend's command starts with "python"), non-root.
#
#   docker build -t xgpu-inference:3 images/inference
#
# The model and the input files are downloaded by the agent into /work/in, so the container runs
# without network (HF_HUB_OFFLINE). The root filesystem is read-only on nodes: every cache goes to
# the /tmp tmpfs. CUDA needs the NVIDIA Container Toolkit on the host (`docker run --gpus all`);
# the CPU works too (device CPU in the job).

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

LABEL org.opencontainers.image.title="xgpu-inference" \
      org.opencontainers.image.description="PyTorch + transformers + diffusers + peft for xgpu batch-inference, image-generation and lora-finetune"

# ffmpeg decodes audio for speech recognition
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

RUN useradd --uid 10001 --user-group --no-create-home --home-dir /tmp inference \
 && mkdir /work && chown inference:inference /work

ENV HOME=/tmp \
    HF_HOME=/tmp/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

USER inference
WORKDIR /work

CMD ["python", "-c", "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"]
