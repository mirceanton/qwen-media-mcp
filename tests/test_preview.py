"""Tests for qwen_media_mcp.preview: make_preview and Previewer.fetch."""

import base64
import io

import httpx
import pytest
import respx
from mcp_types import ImageContent
from PIL import Image

from qwen_media_mcp.config import load_settings
from qwen_media_mcp.preview import Previewer, make_preview


def _png_bytes(width: int, height: int, mode: str = "RGB") -> bytes:
    """Build PNG bytes for a given size and mode."""
    buf = io.BytesIO()
    Image.new(mode, (width, height)).save(buf, "PNG")
    return buf.getvalue()


def test_make_preview_downscales_long_side() -> None:
    """A 2000x1000 PNG becomes a 512x256 JPEG (long side capped at 512)."""
    data = _png_bytes(2000, 1000)
    jpeg = make_preview(data, 512)
    img = Image.open(io.BytesIO(jpeg))
    assert img.size == (512, 256)
    assert img.mode == "RGB"


def test_make_preview_does_not_upscale() -> None:
    """A 100x100 image is left at 100x100, never upscaled."""
    data = _png_bytes(100, 100)
    jpeg = make_preview(data, 512)
    img = Image.open(io.BytesIO(jpeg))
    assert img.size == (100, 100)


def test_make_preview_rgba_flattens_to_rgb() -> None:
    """RGBA input produces an RGB-mode JPEG."""
    data = _png_bytes(100, 100, "RGBA")
    jpeg = make_preview(data, 512)
    img = Image.open(io.BytesIO(jpeg))
    assert img.mode == "RGB"


def test_make_preview_garbage_raises() -> None:
    """Undecodable bytes raise ValueError."""
    with pytest.raises(ValueError):
        make_preview(b"not an image", 512)


async def test_fetch_success_returns_jpeg() -> None:
    """A 200 response yields an ImageContent with image/jpeg mime and decodable base64."""
    settings = load_settings({"PREVIEW_MAX_PX": "512"})
    png = _png_bytes(2000, 1000)
    with respx.mock(base_url="https://img.example") as mock:
        route = mock.get("https://img.example/a.png")
        route.return_value = httpx.Response(200, content=png)
        previewer = Previewer(settings)
        result = await previewer.fetch("https://img.example/a.png")
        assert isinstance(result, ImageContent)
        assert result.mime_type == "image/jpeg"
        decoded = base64.b64decode(result.data)
        img = Image.open(io.BytesIO(decoded))
        assert img.size == (512, 256)
        await previewer.aclose()


async def test_fetch_404_returns_none() -> None:
    """A 404 response returns None."""
    settings = load_settings({"PREVIEW_MAX_PX": "512"})
    with respx.mock(base_url="https://img.example") as mock:
        route = mock.get("https://img.example/a.png")
        route.return_value = httpx.Response(404)
        previewer = Previewer(settings)
        result = await previewer.fetch("https://img.example/a.png")
        assert result is None
        await previewer.aclose()


async def test_fetch_non_https_returns_none() -> None:
    """A non-https URL returns None and makes no request."""
    settings = load_settings({"PREVIEW_MAX_PX": "512"})
    with respx.mock(base_url="https://img.example") as mock:
        previewer = Previewer(settings)
        result = await previewer.fetch("http://img.example/a.png")
        assert result is None
        assert mock.calls == []
        await previewer.aclose()


async def test_fetch_oversized_content_length_returns_none() -> None:
    """A content-length above 20 MiB returns None."""
    settings = load_settings({"PREVIEW_MAX_PX": "512"})
    with respx.mock(base_url="https://img.example") as mock:
        route = mock.get("https://img.example/a.png")
        route.return_value = httpx.Response(200, headers={"Content-Length": "25165120"})
        previewer = Previewer(settings)
        result = await previewer.fetch("https://img.example/a.png")
        assert result is None
        await previewer.aclose()


async def test_fetch_no_authorization_header() -> None:
    """The preview request carries no Authorization header."""
    settings = load_settings({"PREVIEW_MAX_PX": "512"})
    png = _png_bytes(100, 100)
    with respx.mock(base_url="https://img.example") as mock:
        route = mock.get("https://img.example/a.png")
        route.return_value = httpx.Response(200, content=png)
        previewer = Previewer(settings)
        await previewer.fetch("https://img.example/a.png")
        request = route.calls[0].request
        assert "Authorization" not in request.headers
        await previewer.aclose()
