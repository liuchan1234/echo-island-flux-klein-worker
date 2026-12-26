FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/runpod-volume/huggingface \
    TRANSFORMERS_CACHE=/runpod-volume/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    FLUX_CPU_OFFLOAD=true

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY handler.py ./

ENTRYPOINT ["python", "-u", "handler.py"]
