"""Inline preview images for qwen-media MCP image tool results.

Downloads generated image URLs, downscales them, and attaches a small JPEG
so vision-capable MCP clients can inspect the result.
"""

from __future__ import annotations

import base64
import io
import logging
import urllib.parse

import anyio
import httpx
from mcp_types import ImageContent
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Settings

logger = logging.getLogger(__name__)

_MAX_PREVIEW_BYTES = 20 * 1024 * 1024  # 20 MiB


def make_preview(data: bytes, max_px: int) -> bytes:
    """Downscale raw image bytes to a small JPEG preview, never upscaling.

    Raises :class:`ValueError` when the input bytes cannot be decoded.
    """
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as err:
        raise ValueError("input bytes are not a decodable image.") from err
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", img.size, "white")
        bg.paste(rgba, mask=rgba.getchannel("A"))
        img = bg
    img = img.convert("RGB")
    img.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return buf.getvalue()


class Previewer:
    """Fetches generated image URLs and returns downscaled JPEG previews."""

    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        if http is None:
            self._http = httpx.AsyncClient(timeout=30.0, follow_redirects=True)
            self._owns_http = True
        else:
            self._http = http
            self._owns_http = False

    async def aclose(self) -> None:
        """Close the HTTP client only if this class created it."""
        if self._owns_http:
            await self._http.aclose()

    async def fetch(self, url: str) -> ImageContent | None:
        """Download an https image URL and return a small JPEG preview, or None.

        Only https:// URLs are fetched; anything else returns None without a
        request. Failures (HTTP errors, non-2xx status, oversized body, or
        undecodable bytes) log a warning naming the URL host only and return
        None, so a preview failure never fails the tool call. No Authorization
        header is sent: the URL is pre-signed and public.
        """
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https":
            return None
        host = parsed.hostname or "?"
        try:
            async with self._http.stream("GET", url) as r:
                if r.status_code // 100 != 2:
                    logger.warning("Preview fetch failed (status %d) for %s", r.status_code, host)
                    return None
                declared = r.headers.get("content-length")
                if declared is not None:
                    try:
                        declared_bytes = int(declared)
                    except ValueError:
                        logger.warning("Preview fetch failed (bad content-length) for %s", host)
                        return None
                    if declared_bytes > _MAX_PREVIEW_BYTES:
                        logger.warning("Preview too large (%d bytes) for %s", declared_bytes, host)
                        return None
                data = bytearray()
                async for chunk in r.aiter_bytes():
                    data.extend(chunk)
                    if len(data) > _MAX_PREVIEW_BYTES:
                        logger.warning("Preview too large (%d bytes) for %s", len(data), host)
                        return None
                jpeg = await anyio.to_thread.run_sync(
                    lambda: make_preview(bytes(data), self.settings.preview_max_px)
                )
                return ImageContent(
                    type="image", data=base64.b64encode(jpeg).decode(), mime_type="image/jpeg"
                )
        except Exception as err:
            logger.warning("Preview fetch failed (%s) for %s", type(err).__name__, host)
            return None
