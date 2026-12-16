# qwen-media-mcp

An MCP server exposing Alibaba QwenCloud / Model Studio **Token Plan** (DashScope-native API) image and video generation plus vision-language image analysis. Generated results are returned as pre-signed URLs that expire after about 24 hours; this server does not store them.

## Tools

- `list_models` — lists configured models and their defaults and limits. Defaults: image `qwen-image-3.0-pro`, `wan2.7-image`, `wan2.7-image-pro`; video `happyhorse-1.1-t2v`, `happyhorse-1.1-i2v`; vision `qwen3.7-plus`, `qwen3.8-flash`, `qwen3.8-max`, `qwen4-max`. Default image model is `qwen-image-3.0-pro`; default video model is `happyhorse-1.1-t2v`; default vision model is `qwen3.8-flash`. Video resolutions are `480P`, `720P`, or `1080P` up to the configured maximum; default maximum duration is 10 seconds and maximum resolution is `720P`.
- `generate_image(prompt, model?, size?, negative_prompt?, seed?, preview=true)` — image generation. Sizes use `WIDTH*HEIGHT`, for example `1024*1024`, `1664*928` (16:9), or `928*1664` (9:16).
- `edit_image(image, instruction, model?, size?, negative_prompt?, seed?, preview=true)` — edits from an HTTPS URL (including a previous result URL) or a `data:image/(png|jpeg|webp);base64,...` URI up to `MAX_INLINE_IMAGE_BYTES`.
- `inspect_image(image, prompt, model?)` — read-only image analysis: sends an HTTPS URL or base64 data URI plus a question/instruction to a vision-language model and returns its text analysis (for example, a self-review of a rendered screenshot). Returns text only; no image is generated. The Token Plan endpoint has no dedicated `qwen-vl-*` models; visual understanding is served by the vision-capable chat models listed under `VISION_MODELS` on the same multimodal-generation endpoint.
- `preview` attaches a downscaled JPEG (at most `PREVIEW_MAX_PX` pixels on its longest side) as MCP image content, allowing vision-capable models to inspect the result.
- `submit_video(prompt, model?, first_frame?, resolution?, ratio?, duration?)` — submits an asynchronous video job and returns its task ID. Without `first_frame` it creates text-to-video; with it, image-to-video (the ratio follows the supplied image).
- `get_video_status(task_id)` — returns task status and `video_url` when the task succeeds.

## Authentication

Provide a DashScope **Token Plan** key (`sk-sp-...`) as `DASHSCOPE_API_KEY` for local or Docker use. Alternatively, in gateway deployments, send `Authorization: Bearer <key>` on the incoming request (for example, with AgentGateway injecting it); the pod then needs no key configured. An environment key takes precedence over the incoming header.

## Configuration

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `DASHSCOPE_API_KEY` | unset | Token Plan API key |
| `DASHSCOPE_BASE_URL` | `https://token-plan.ap-southeast-1.maas.aliyuncs.com` | DashScope Token Plan API base URL |
| `IMAGE_MODELS` | `qwen-image-3.0-pro,wan2.7-image,wan2.7-image-pro` | Comma-separated allowed image models |
| `DEFAULT_IMAGE_MODEL` | `qwen-image-3.0-pro` | Default image model; must be in `IMAGE_MODELS` |
| `VIDEO_MODELS` | `happyhorse-1.1-t2v,happyhorse-1.1-i2v` | Comma-separated allowed video models |
| `DEFAULT_VIDEO_MODEL` | `happyhorse-1.1-t2v` | Default video model; must be in `VIDEO_MODELS` |
| `VISION_MODELS` | `qwen3.7-plus,qwen3.8-flash,qwen3.8-max,qwen4-max` | Comma-separated allowed vision models for `inspect_image` |
| `DEFAULT_VISION_MODEL` | `qwen3.8-flash` | Default vision model; must be in `VISION_MODELS` |
| `MAX_VIDEO_SECONDS` | `10` | Maximum video duration in seconds |
| `MAX_VIDEO_RESOLUTION` | `720P` | Maximum video resolution (`480P`, `720P`, or `1080P`) |
| `MAX_INLINE_IMAGE_BYTES` | `8388608` | Maximum inline image data size (8 MiB) |
| `PREVIEW_MAX_PX` | `512` | Maximum preview dimension in pixels |
| `REQUEST_TIMEOUT_SECONDS` | `180.0` | Upstream request timeout |
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8080` | HTTP port |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

## Run

With [uv](https://docs.astral.sh/uv/):

```sh
uv sync
uv run qwen-media-mcp
```

With Docker (pass the key through from your shell environment):

```sh
docker build -t qwen-media-mcp .
docker run --rm --read-only --tmpfs /tmp -p 8080:8080 \
  -e DASHSCOPE_API_KEY \
  qwen-media-mcp
```

Health check: `GET /healthz`. MCP endpoint: `POST /mcp`.

OpenCode (v2) project configuration (`opencode.json`). The server has no auth of its own, so OAuth is disabled; image generation can take ~30s, so the execution timeout is raised:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "qwen-media": {
        "type": "remote",
        "url": "http://localhost:8080/mcp",
        "oauth": false,
        "timeout": { "execution": 300000 }
      }
    }
  }
}
```

This repo's own `opencode.json` points at port `18780` (the port used for local testing).

## Development

```sh
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Security

API keys are never logged. Preview image downloads do not send the DashScope key. Video task IDs are validated before use. Configure `HOST` and `PORT` to control the server bind address and port; avoid exposing the service publicly without an authenticated gateway.
