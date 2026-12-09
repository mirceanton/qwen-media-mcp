"""Tests for the image tools registered by qwen_media_mcp.tools."""

import base64
import datetime
import io

import pytest
import starlette.testclient
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, ImageContent, TextContent
from PIL import Image

from qwen_media_mcp.config import load_settings
from qwen_media_mcp.dashscope import DashScopeError, ImageResult
from qwen_media_mcp.server import create_app, create_server


class FakePreviewer:
    """Reusable fake Previewer: records URLs and returns/raises as configured."""

    def __init__(self, result: ImageContent | None = None) -> None:
        """Initialize the fake with the configured ImageContent or None."""
        self.calls: list[str] = []
        self.result = result

    async def fetch(self, url: str) -> ImageContent | None:
        """Record the URL and return the configured ImageContent or None."""
        self.calls.append(url)
        return self.result


class FakeClient:
    """Reusable fake DashScopeClient: records calls and returns/raises as configured."""

    def __init__(self, result: ImageResult | None = None, error: DashScopeError | None = None) -> None:
        """Initialize the fake, an empty call record, and the configured result/error."""
        self.calls: list[tuple[str, str, dict]] = []
        self.result = result
        self.error = error

    def _default_result(self, model: str) -> ImageResult:
        """Build the default fixed ImageResult for a given model."""
        if self.result is not None:
            return self.result
        return ImageResult(
            url="https://x/a.png?Expires=1796859200",
            model=model,
            width=1024,
            height=1024,
            request_id="r",
        )

    async def generate_image(
        self,
        api_key: str,
        *,
        model: str,
        prompt: str,
        size: str | None = None,
        negative_prompt: str | None = None,
        seed: int | None = None,
    ) -> ImageResult:
        """Record the call and return the configured result or raise the configured error."""
        kwargs = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "negative_prompt": negative_prompt,
            "seed": seed,
        }
        self.calls.append(("generate_image", api_key, kwargs))
        if self.error is not None:
            raise self.error
        return self._default_result(model)

    async def edit_image(
        self,
        api_key: str,
        *,
        model: str,
        image: str,
        instruction: str,
        size: str | None = None,
        negative_prompt: str | None = None,
        seed: int | None = None,
    ) -> ImageResult:
        """Record the call and return the configured result or raise the configured error."""
        kwargs = {
            "model": model,
            "image": image,
            "instruction": instruction,
            "size": size,
            "negative_prompt": negative_prompt,
            "seed": seed,
        }
        self.calls.append(("edit_image", api_key, kwargs))
        if self.error is not None:
            raise self.error
        return self._default_result(model)


async def test_generate_image_smoke() -> None:
    """generate_image returns a non-error result with url and expires_at."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    result = await server.call_tool("generate_image", {"prompt": "cat"})
    assert isinstance(result, CallToolResult)
    assert result.is_error is False
    assert isinstance(result.content[0], TextContent)
    assert result.structured_content["url"] == "https://x/a.png?Expires=1796859200"
    stamp = datetime.datetime.fromtimestamp(1796859200, tz=datetime.UTC)
    assert stamp.isoformat().replace("+00:00", "Z") == result.structured_content["expires_at"]


async def test_generate_image_size() -> None:
    """generate_image with size=1024*1024 succeeds and passes size to the client."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    await server.call_tool("generate_image", {"prompt": "cat", "size": "1024*1024"})
    assert fake.calls[-1][2]["size"] == "1024*1024"


async def test_generate_image_bad_size() -> None:
    """size=1024x1024 fails the pattern check and returns an error result over HTTP."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    app = create_app(settings, client=fake, previewer=FakePreviewer())
    with starlette.testclient.TestClient(app) as c:
        r = c.post(
            "/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "generate_image", "arguments": {"prompt": "cat", "size": "1024x1024"}},
            },
        )
        assert r.status_code == 200
        assert r.json()["result"]["isError"] is True
        assert fake.calls == []


async def test_generate_image_model_default_and_explicit() -> None:
    """Omitted model uses the configured default; an allowed model passes through."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    await server.call_tool("generate_image", {"prompt": "cat"})
    assert fake.calls[-1][0] == "generate_image"
    assert fake.calls[-1][2]["model"] == "qwen-image-3.0-pro"
    await server.call_tool("generate_image", {"prompt": "cat", "model": "wan2.7-image"})
    assert fake.calls[-1][2]["model"] == "wan2.7-image"


async def test_generate_image_disallowed_model() -> None:
    """A model outside the allowed list raises ToolError naming the allowed models."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    with pytest.raises(ToolError) as ei:
        await server.call_tool("generate_image", {"prompt": "cat", "model": "sdxl"})
    msg = str(ei.value)
    assert "not allowed" in msg
    assert "qwen-image-3.0-pro" in msg
    assert "wan2.7-image" in msg
    assert fake.calls == []


async def test_generate_image_optional_params() -> None:
    """Omitted optional params reach the client as None; given ones pass through exactly."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    await server.call_tool("generate_image", {"prompt": "cat"})
    assert fake.calls[-1][2]["size"] is None
    assert fake.calls[-1][2]["negative_prompt"] is None
    assert fake.calls[-1][2]["seed"] is None
    await server.call_tool(
        "generate_image", {"prompt": "cat", "size": "1024*1024", "negative_prompt": "blur", "seed": 42}
    )
    assert fake.calls[-1][2]["size"] == "1024*1024"
    assert fake.calls[-1][2]["negative_prompt"] == "blur"
    assert fake.calls[-1][2]["seed"] == 42


async def test_generate_image_expiry_absent() -> None:
    """A URL without Expires, or with non-numeric Expires, yields expires_at=None."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake_plain = FakeClient(
        result=ImageResult(
            url="https://x/a.png",
            model="qwen-image-3.0-pro",
            width=1024,
            height=1024,
            request_id="r",
        )
    )
    fake_bad = FakeClient(
        result=ImageResult(
            url="https://x/a.png?Expires=abc",
            model="qwen-image-3.0-pro",
            width=1024,
            height=1024,
            request_id="r",
        )
    )
    server_plain = create_server(settings, client=fake_plain, previewer=FakePreviewer())
    server_bad = create_server(settings, client=fake_bad, previewer=FakePreviewer())
    result_plain = await server_plain.call_tool("generate_image", {"prompt": "cat"})
    assert result_plain.structured_content["expires_at"] is None
    assert "expires after ~24h" in result_plain.content[0].text
    result_bad = await server_bad.call_tool("generate_image", {"prompt": "cat"})
    assert result_bad.structured_content["expires_at"] is None
    assert "expires after ~24h" in result_bad.content[0].text


async def test_generate_image_no_dimensions() -> None:
    """Width/height None makes the markdown line just 'Model: <model>'."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient(
        result=ImageResult(
            url="https://x/a.png?Expires=1796859200",
            model="wan2.7-image",
            width=None,
            height=None,
            request_id="r",
        )
    )
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    result = await server.call_tool("generate_image", {"prompt": "cat"})
    assert result.structured_content["width"] is None
    assert result.structured_content["height"] is None
    assert ", " not in result.content[0].text


async def test_generate_image_error_hides_api_key() -> None:
    """A client DashScopeError becomes ToolError; the API key never appears."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient(error=DashScopeError("Model not exist.", status_code=404, code="InvalidParameter"))
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    with pytest.raises(ToolError) as ei:
        await server.call_tool("generate_image", {"prompt": "cat"})
    msg = str(ei.value)
    assert "Model not exist." in msg
    assert "sk-sp-TESTKEY" not in msg


async def test_generate_image_missing_key() -> None:
    """Settings without DASHSCOPE_API_KEY raise ToolError naming that env var."""
    settings = load_settings({})
    server = create_server(settings, client=FakeClient(), previewer=FakePreviewer())
    with pytest.raises(ToolError) as ei:
        await server.call_tool("generate_image", {"prompt": "cat"})
    assert "DASHSCOPE_API_KEY" in str(ei.value)


async def test_generate_image_gateway_key() -> None:
    """Without a local key, the Bearer Authorization header supplies the key."""
    settings = load_settings({})
    fake = FakeClient()
    app = create_app(settings, client=fake, previewer=FakePreviewer())
    with starlette.testclient.TestClient(app) as c:
        r = c.post(
            "/mcp",
            headers={"Accept": "application/json, text/event-stream", "Authorization": "Bearer gateway-key"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "generate_image", "arguments": {"prompt": "cat"}},
            },
        )
        assert r.status_code == 200
        assert r.json()["result"]["isError"] is False
        assert fake.calls[-1][1] == "gateway-key"


async def test_edit_image_https_url() -> None:
    """An https:// URL passes through to the client as image."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    await server.call_tool("edit_image", {"image": "https://x/a.png", "instruction": "make it blue"})
    assert fake.calls[-1][0] == "edit_image"
    assert fake.calls[-1][2]["image"] == "https://x/a.png"


async def test_edit_image_png_data_uri() -> None:
    """A small valid PNG data URI is accepted and passed through as image."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, "PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    await server.call_tool("edit_image", {"image": uri, "instruction": "make it blue"})
    assert fake.calls[-1][0] == "edit_image"
    assert fake.calls[-1][2]["image"] == uri


@pytest.mark.parametrize(
    "image",
    [
        "http://x/a.png",
        "file:///etc/passwd",
        "ftp://x",
        "data:image/gif;base64,R0lG",
        "data:image/png;base64,***notbase64***",
    ],
)
async def test_edit_image_rejects_unusable(image: str) -> None:
    """Unusable image inputs raise ToolError and never reach the client."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    with pytest.raises(ToolError):
        await server.call_tool("edit_image", {"image": image, "instruction": "make it blue"})
    assert fake.calls == []


async def test_edit_image_oversized_data_uri() -> None:
    """A data URI exceeding MAX_INLINE_IMAGE_BYTES raises ToolError."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k", "MAX_INLINE_IMAGE_BYTES": "10"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    payload = base64.b64encode(b"0123456789abcdef").decode("ascii")  # 16 bytes decoded
    uri = "data:image/png;base64," + payload
    with pytest.raises(ToolError) as ei:
        await server.call_tool("edit_image", {"image": uri, "instruction": "make it blue"})
    assert "10" in str(ei.value)
    assert "exceeding" in str(ei.value)
    assert fake.calls == []


def test_tools_list_image_tools() -> None:
    """tools/list exposes generate_image and edit_image.

    edit_image's input schema requires image and instruction and does not expose ctx.
    """
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    app = create_app(settings, client=fake, previewer=FakePreviewer())
    with starlette.testclient.TestClient(app) as c:
        r = c.post(
            "/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert r.status_code == 200
        tools = {t["name"]: t for t in r.json()["result"]["tools"]}
        assert "generate_image" in tools
        assert "edit_image" in tools
        props = tools["edit_image"]["inputSchema"]["properties"]
        assert "image" in props
        assert "instruction" in props
        assert "ctx" not in props


async def test_generate_image_preview_attached_by_default() -> None:
    """By default a preview is fetched and attached after the markdown text."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    previewer = FakePreviewer(result=ImageContent(type="image", data="abc", mime_type="image/jpeg"))
    server = create_server(settings, client=fake, previewer=previewer)
    result = await server.call_tool("generate_image", {"prompt": "cat"})
    assert len(result.content) == 2
    assert isinstance(result.content[1], ImageContent)
    assert previewer.calls == ["https://x/a.png?Expires=1796859200"]


async def test_generate_image_preview_false() -> None:
    """preview=False yields only the markdown text and never fetches."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    previewer = FakePreviewer()
    server = create_server(settings, client=fake, previewer=previewer)
    result = await server.call_tool("generate_image", {"prompt": "cat", "preview": False})
    assert len(result.content) == 1
    assert previewer.calls == []


async def test_generate_image_preview_unavailable() -> None:
    """A None preview fetch appends ' (Preview unavailable.)' to the markdown."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    previewer = FakePreviewer(result=None)
    server = create_server(settings, client=fake, previewer=previewer)
    result = await server.call_tool("generate_image", {"prompt": "cat"})
    assert len(result.content) == 1
    assert "Preview unavailable" in result.content[0].text


async def test_edit_image_preview_attached() -> None:
    """edit_image also attaches a preview by default."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    previewer = FakePreviewer(result=ImageContent(type="image", data="abc", mime_type="image/jpeg"))
    server = create_server(settings, client=fake, previewer=previewer)
    result = await server.call_tool("edit_image", {"image": "https://x/a.png", "instruction": "make it blue"})
    assert len(result.content) == 2
    assert isinstance(result.content[1], ImageContent)
    assert previewer.calls == ["https://x/a.png?Expires=1796859200"]
