"""RunPod Serverless handler for the Echo Island FLUX.2 klein 4B worker.

The worker deliberately exposes a small, stable contract instead of accepting
arbitrary ComfyUI graphs. This keeps the image service isolated from AnimeBox
video workflows and gives the Echo Island platform a controlled text-to-image
and single-reference image-editing API.
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import threading
from typing import Any

import runpod
import torch
from diffusers import Flux2KleinPipeline
from PIL import Image, UnidentifiedImageError


MODEL_ID = os.getenv("FLUX_MODEL_ID", "black-forest-labs/FLUX.2-klein-4B")
MODEL_CACHE = os.getenv("HF_HOME", "/runpod-volume/huggingface")
CPU_OFFLOAD = os.getenv("FLUX_CPU_OFFLOAD", "true").lower() in {"1", "true", "yes"}
DEFAULT_WIDTH = int(os.getenv("FLUX_DEFAULT_WIDTH", "1024"))
DEFAULT_HEIGHT = int(os.getenv("FLUX_DEFAULT_HEIGHT", "1024"))
MAX_PIXELS = int(os.getenv("FLUX_MAX_PIXELS", "2097152"))
MAX_IMAGE_BYTES = int(os.getenv("FLUX_MAX_IMAGE_BYTES", str(15 * 1024 * 1024)))

_pipeline: Flux2KleinPipeline | None = None
_pipeline_lock = threading.Lock()


def _load_pipeline() -> Flux2KleinPipeline:
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    with _pipeline_lock:
        if _pipeline is not None:
            return _pipeline

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        pipe = Flux2KleinPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=dtype,
            cache_dir=MODEL_CACHE,
        )
        if torch.cuda.is_available():
            if CPU_OFFLOAD:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
        _pipeline = pipe
        return pipe


def _decode_image(value: Any) -> Image.Image:
    if not isinstance(value, str) or not value:
        raise ValueError("reference_image must be a non-empty base64 string")
    encoded = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("reference_image is not valid base64") from exc
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("reference_image exceeds the size limit")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("reference_image is not a supported image") from exc
    return image.convert("RGB")


def _bounded_dimension(value: Any, fallback: int) -> int:
    try:
        dimension = int(value)
    except (TypeError, ValueError):
        dimension = fallback
    dimension = max(512, min(dimension, 1536))
    return dimension - (dimension % 16)


def _generate(payload: dict[str, Any]) -> dict[str, Any]:
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt is required")

    mode = payload.get("mode", "text_to_image")
    if mode not in {"text_to_image", "image_to_image"}:
        raise ValueError("mode must be text_to_image or image_to_image")

    reference_value = payload.get("reference_image")
    if mode == "image_to_image" and not reference_value:
        raise ValueError("image_to_image requires reference_image")
    if mode == "text_to_image" and reference_value:
        raise ValueError("text_to_image cannot include reference_image")

    width = _bounded_dimension(payload.get("width"), DEFAULT_WIDTH)
    height = _bounded_dimension(payload.get("height"), DEFAULT_HEIGHT)
    if width * height > MAX_PIXELS:
        raise ValueError("requested image dimensions exceed the pixel limit")

    steps = int(payload.get("num_inference_steps", 4))
    if steps < 1 or steps > 16:
        raise ValueError("num_inference_steps must be between 1 and 16")

    seed = int(payload.get("seed", 0))
    if seed < 0 or seed >= 2**63:
        raise ValueError("seed must be between 0 and 2^63-1")

    kwargs: dict[str, Any] = {
        "prompt": prompt.strip(),
        "height": height,
        "width": width,
        "guidance_scale": float(payload.get("guidance_scale", 1.0)),
        "num_inference_steps": steps,
        "generator": torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed),
    }
    if reference_value:
        kwargs["image"] = _decode_image(reference_value)

    pipe = _load_pipeline()
    with _pipeline_lock:
        image = pipe(**kwargs).images[0]

    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return {
        "images": [{"filename": "echo-island-flux.png", "type": "base64", "data": encoded}],
        "model": MODEL_ID,
        "mode": mode,
        "seed": seed,
        "width": width,
        "height": height,
    }


def handler(event: dict[str, Any]) -> dict[str, Any]:
    payload = event.get("input", event)
    if not isinstance(payload, dict):
        raise ValueError("input must be an object")
    return _generate(payload)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
