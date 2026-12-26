# Echo Island FLUX.2 klein 4B RunPod Worker

This worker is an isolated RunPod Serverless endpoint for Echo Island image
generation. It does not replace or modify AnimeBox's existing Vast, RunPod, or
ComfyUI video workers.

## Contract

Submit a normal RunPod request to `/v2/<endpoint-id>/run`.

Text-to-image:

```json
{
  "input": {
    "mode": "text_to_image",
    "prompt": "Q版2D游戏角色，海岛少女，正面立绘，干净背景",
    "width": 1024,
    "height": 1024,
    "seed": 12345
  }
}
```

Image-to-image:

```json
{
  "input": {
    "mode": "image_to_image",
    "prompt": "保持角色脸部、发型和服装不变，改为挥手姿势",
    "reference_image": "<base64-or-data-url>",
    "seed": 12345
  }
}
```

The result matches the existing AnimeBox image provider shape:

```json
{
  "images": [
    {"filename": "echo-island-flux.png", "type": "base64", "data": "..."}
  ]
}
```

## Endpoint settings

- Active workers: `0`
- Max workers: `1`
- GPUs per worker: `1`
- Concurrency per worker: `1`
- Idle timeout: `5` seconds initially
- FlashBoot: enabled when available
- Network Volume mounted at `/runpod-volume`
- Model: `black-forest-labs/FLUX.2-klein-4B`

The first request may take longer while the model is loaded. The Network
Volume keeps the model cache across worker restarts. The worker serializes
requests internally so one GPU never processes two images concurrently.

## Safety boundary

Do not point existing AnimeBox video templates at this endpoint. The endpoint
is intended for Echo Island image jobs only. Keep the Railway feature flag and
endpoint ID unset until a smoke test has passed.
