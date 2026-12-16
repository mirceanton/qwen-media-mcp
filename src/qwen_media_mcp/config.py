"""Configuration for the qwen-media MCP server.

Settings are loaded from environment variables via :func:`load_settings`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields

ALLOWED_RESOLUTIONS: tuple[str, ...] = ("480P", "720P", "1080P")

DEFAULT_BASE_URL = "https://token-plan.ap-southeast-1.maas.aliyuncs.com"
DEFAULT_IMAGE_MODELS: tuple[str, ...] = ("qwen-image-3.0-pro", "wan2.7-image", "wan2.7-image-pro")
DEFAULT_VIDEO_MODELS: tuple[str, ...] = ("happyhorse-1.1-t2v", "happyhorse-1.1-i2v")
# The Token Plan endpoint has no dedicated qwen-vl models; visual understanding is
# provided by these vision-capable chat models on the multimodal-generation endpoint.
DEFAULT_VISION_MODELS: tuple[str, ...] = ("qwen3.7-plus", "qwen3.8-flash", "qwen3.8-max", "qwen4-max")
DEFAULT_IMAGE_MODEL = "qwen-image-3.0-pro"
DEFAULT_VIDEO_MODEL = "happyhorse-1.1-t2v"
DEFAULT_VISION_MODEL = "qwen3.8-flash"
DEFAULT_MAX_VIDEO_SECONDS = 10
DEFAULT_MAX_VIDEO_RESOLUTION = "720P"
DEFAULT_MAX_INLINE_IMAGE_BYTES = 8 * 1024 * 1024
DEFAULT_PREVIEW_MAX_PX = 512
DEFAULT_REQUEST_TIMEOUT = 180.0
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080


@dataclass(frozen=True)
class Settings:
    """Immutable server configuration.

    The API key is deliberately kept out of ``__repr__`` so it never shows
    up in logs or error messages.
    """

    base_url: str
    api_key: str | None
    image_models: tuple[str, ...]
    default_image_model: str
    video_models: tuple[str, ...]
    default_video_model: str
    vision_models: tuple[str, ...]
    default_vision_model: str
    max_video_seconds: int
    max_video_resolution: str
    max_inline_image_bytes: int
    preview_max_px: int
    request_timeout: float
    host: str
    port: int

    def __repr__(self) -> str:
        parts = []
        for field in fields(self):
            value = getattr(self, field.name)
            rendered = ("<set>" if value is not None else "None") if field.name == "api_key" else repr(value)
            parts.append(f"{field.name}={rendered}")
        return "Settings(" + ", ".join(parts) + ")"


def parse_models(value: str) -> tuple[str, ...]:
    """Parse a comma-separated model list into a tuple of model names."""
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    """Convert ``name`` from ``env`` to an int, raising a clear ValueError on failure."""
    raw = env.get(name, str(default))
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from None


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    """Convert ``name`` from ``env`` to a float, raising a clear ValueError on failure."""
    raw = env.get(name, str(default))
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from None


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build a :class:`Settings` from environment variables.

    ``env`` defaults to ``os.environ``. Invalid configuration raises
    ``ValueError`` with a message naming the offending env var.
    """
    if env is None:
        env = os.environ

    base_url = env.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL).rstrip("/")

    raw_key = env.get("DASHSCOPE_API_KEY")
    api_key = raw_key.strip() or None if raw_key else None

    image_models = parse_models(env.get("IMAGE_MODELS", ",".join(DEFAULT_IMAGE_MODELS)))
    if not image_models:
        raise ValueError(f"IMAGE_MODELS must contain at least one model, got {env.get('IMAGE_MODELS')!r}.")
    default_image_model = env.get("DEFAULT_IMAGE_MODEL", DEFAULT_IMAGE_MODEL)
    if default_image_model not in image_models:
        raise ValueError(
            f"DEFAULT_IMAGE_MODEL={default_image_model!r} must be a member of the configured "
            f"IMAGE_MODELS list {image_models}."
        )

    video_models = parse_models(env.get("VIDEO_MODELS", ",".join(DEFAULT_VIDEO_MODELS)))
    if not video_models:
        raise ValueError(f"VIDEO_MODELS must contain at least one model, got {env.get('VIDEO_MODELS')!r}.")
    default_video_model = env.get("DEFAULT_VIDEO_MODEL", DEFAULT_VIDEO_MODEL)
    if default_video_model not in video_models:
        raise ValueError(
            f"DEFAULT_VIDEO_MODEL={default_video_model!r} must be a member of the configured "
            f"VIDEO_MODELS list {video_models}."
        )

    vision_models = parse_models(env.get("VISION_MODELS", ",".join(DEFAULT_VISION_MODELS)))
    if not vision_models:
        raise ValueError(f"VISION_MODELS must contain at least one model, got {env.get('VISION_MODELS')!r}.")
    default_vision_model = env.get("DEFAULT_VISION_MODEL", DEFAULT_VISION_MODEL)
    if default_vision_model not in vision_models:
        raise ValueError(
            f"DEFAULT_VISION_MODEL={default_vision_model!r} must be a member of the configured "
            f"VISION_MODELS list {vision_models}."
        )

    max_video_seconds = _int(env, "MAX_VIDEO_SECONDS", DEFAULT_MAX_VIDEO_SECONDS)
    if max_video_seconds <= 0:
        raise ValueError(f"MAX_VIDEO_SECONDS must be a positive integer, got {max_video_seconds}.")

    max_video_resolution = env.get("MAX_VIDEO_RESOLUTION", DEFAULT_MAX_VIDEO_RESOLUTION)
    if max_video_resolution not in ALLOWED_RESOLUTIONS:
        raise ValueError(
            f"MAX_VIDEO_RESOLUTION={max_video_resolution!r} must be one of {ALLOWED_RESOLUTIONS}."
        )

    max_inline_image_bytes = _int(env, "MAX_INLINE_IMAGE_BYTES", DEFAULT_MAX_INLINE_IMAGE_BYTES)
    if max_inline_image_bytes <= 0:
        raise ValueError(f"MAX_INLINE_IMAGE_BYTES must be a positive integer, got {max_inline_image_bytes}.")

    preview_max_px = _int(env, "PREVIEW_MAX_PX", DEFAULT_PREVIEW_MAX_PX)
    if preview_max_px <= 0:
        raise ValueError(f"PREVIEW_MAX_PX must be a positive integer, got {preview_max_px}.")

    request_timeout = _float(env, "REQUEST_TIMEOUT_SECONDS", DEFAULT_REQUEST_TIMEOUT)
    if request_timeout <= 0:
        raise ValueError(f"REQUEST_TIMEOUT_SECONDS must be a positive number, got {request_timeout}.")

    host = env.get("HOST", DEFAULT_HOST)
    port = _int(env, "PORT", DEFAULT_PORT)
    if port <= 0:
        raise ValueError(f"PORT must be a positive integer, got {port}.")

    return Settings(
        base_url=base_url,
        api_key=api_key,
        image_models=image_models,
        default_image_model=default_image_model,
        video_models=video_models,
        default_video_model=default_video_model,
        vision_models=vision_models,
        default_vision_model=default_vision_model,
        max_video_seconds=max_video_seconds,
        max_video_resolution=max_video_resolution,
        max_inline_image_bytes=max_inline_image_bytes,
        preview_max_px=preview_max_px,
        request_timeout=request_timeout,
        host=host,
        port=port,
    )
