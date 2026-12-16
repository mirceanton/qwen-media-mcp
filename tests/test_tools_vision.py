"""Tests for the vision tools registered by qwen_media_mcp.tools."""

import base64
import io

import pytest
import starlette.testclient
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent
from PIL import Image

from qwen_media_mcp.config import load_settings
from qwen_media_mcp.dashscope import DashScopeError, VisionResult
from qwen_media_mcp.server import create_app, create_server


class FakeClient:
    """Reusable fake DashScopeClient: records analyze_image calls as configured."""

    def __init__(self, result: VisionResult | None = None, error: DashScopeError | None = None) -> None:
        """Initialize the fake, an empty call record, and the configured result/error."""
        self.calls: list[tuple[str, str, dict]] = []
        self.result = result
        self.error = error

    def _default_result(self, model: str) -> VisionResult:
        """Build the default fixed VisionResult for a given model."""
        if self.result is not None:
            return self.result
        return VisionResult(text="The part looks correct.", model=model, request_id="r")

    async def analyze_image(
        self,
        api_key: str,
        *,
        model: str,
        image: str,
        prompt: str,
    ) -> VisionResult:
        """Record the call and return the configured result or raise the configured error."""
        kwargs = {"model": model, "image": image, "prompt": prompt}
        self.calls.append(("analyze_image", api_key, kwargs))
        if self.error is not None:
            raise self.error
        return self._default_result(model)


def make_server(fake: FakeClient):
    """Build an MCP server wired to the given fake client."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    return create_server(settings, client=fake)


async def test_inspect_image_smoke() -> None:
    """inspect_image returns a non-error result with the analysis text."""
    fake = FakeClient()
    server = make_server(fake)
    result = await server.call_tool(
        "inspect_image", {"image": "https://x/a.png", "prompt": "Check the fillets."}
    )
    assert isinstance(result, CallToolResult)
    assert result.is_error is False
    assert isinstance(result.content[0], TextContent)
    assert "The part looks correct." in result.content[0].text
    assert result.structured_content["analysis"] == "The part looks correct."
    assert result.structured_content["model"] == "qwen3.8-flash"
    assert result.structured_content["request_id"] == "r"
    assert fake.calls[-1][0] == "analyze_image"
    assert fake.calls[-1][2]["image"] == "https://x/a.png"
    assert fake.calls[-1][2]["prompt"] == "Check the fillets."


async def test_inspect_image_model_default_and_explicit() -> None:
    """Omitted model uses the configured default; an allowed model passes through."""
    fake = FakeClient()
    server = make_server(fake)
    await server.call_tool("inspect_image", {"image": "https://x/a.png", "prompt": "q"})
    assert fake.calls[-1][2]["model"] == "qwen3.8-flash"
    await server.call_tool("inspect_image", {"image": "https://x/a.png", "prompt": "q", "model": "qwen4-max"})
    assert fake.calls[-1][2]["model"] == "qwen4-max"


async def test_inspect_image_disallowed_model() -> None:
    """A model outside the allowed list raises ToolError naming the allowed models."""
    fake = FakeClient()
    server = make_server(fake)
    with pytest.raises(ToolError) as ei:
        await server.call_tool(
            "inspect_image", {"image": "https://x/a.png", "prompt": "q", "model": "qwen-vl-max"}
        )
    msg = str(ei.value)
    assert "not allowed" in msg
    assert "qwen3.8-flash" in msg
    assert "qwen4-max" in msg
    assert fake.calls == []


async def test_inspect_image_png_data_uri() -> None:
    """A small valid PNG data URI is accepted and passed through as image."""
    fake = FakeClient()
    server = make_server(fake)
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, "PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    await server.call_tool("inspect_image", {"image": uri, "prompt": "q"})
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
async def test_inspect_image_rejects_unusable(image: str) -> None:
    """Unusable image inputs raise ToolError and never reach the client."""
    fake = FakeClient()
    server = make_server(fake)
    with pytest.raises(ToolError):
        await server.call_tool("inspect_image", {"image": image, "prompt": "q"})
    assert fake.calls == []


async def test_inspect_image_oversized_data_uri() -> None:
    """A data URI exceeding MAX_INLINE_IMAGE_BYTES raises ToolError."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k", "MAX_INLINE_IMAGE_BYTES": "10"})
    fake = FakeClient()
    server = create_server(settings, client=fake)
    payload = base64.b64encode(b"0123456789abcdef").decode("ascii")  # 16 bytes decoded
    uri = "data:image/png;base64," + payload
    with pytest.raises(ToolError) as ei:
        await server.call_tool("inspect_image", {"image": uri, "prompt": "q"})
    assert "10" in str(ei.value)
    assert "exceeding" in str(ei.value)
    assert fake.calls == []


async def test_inspect_image_prompt_too_long() -> None:
    """A prompt over 4000 characters fails validation over HTTP without a client call."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    fake = FakeClient()
    app = create_app(settings, client=fake)
    with starlette.testclient.TestClient(app) as c:
        r = c.post(
            "/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "inspect_image",
                    "arguments": {"image": "https://x/a.png", "prompt": "y" * 4001},
                },
            },
        )
        assert r.status_code == 200
        assert r.json()["result"]["isError"] is True
        assert fake.calls == []


async def test_inspect_image_error_hides_api_key() -> None:
    """A client DashScopeError becomes ToolError; the API key never appears."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient(error=DashScopeError("Model not exist.", status_code=404, code="InvalidParameter"))
    server = create_server(settings, client=fake)
    with pytest.raises(ToolError) as ei:
        await server.call_tool("inspect_image", {"image": "https://x/a.png", "prompt": "q"})
    msg = str(ei.value)
    assert "Model not exist." in msg
    assert "sk-sp-TESTKEY" not in msg


async def test_inspect_image_missing_key() -> None:
    """Settings without DASHSCOPE_API_KEY raise ToolError naming that env var."""
    settings = load_settings({})
    server = create_server(settings, client=FakeClient())
    with pytest.raises(ToolError) as ei:
        await server.call_tool("inspect_image", {"image": "https://x/a.png", "prompt": "q"})
    assert "DASHSCOPE_API_KEY" in str(ei.value)


async def test_inspect_image_gateway_key() -> None:
    """Without a local key, the Bearer Authorization header supplies the key."""
    settings = load_settings({})
    fake = FakeClient()
    app = create_app(settings, client=fake)
    with starlette.testclient.TestClient(app) as c:
        r = c.post(
            "/mcp",
            headers={"Accept": "application/json, text/event-stream", "Authorization": "Bearer gateway-key"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "inspect_image",
                    "arguments": {"image": "https://x/a.png", "prompt": "q"},
                },
            },
        )
        assert r.status_code == 200
        assert r.json()["result"]["isError"] is False
        assert fake.calls[-1][1] == "gateway-key"


def test_tools_list_inspect_image() -> None:
    """tools/list exposes inspect_image with a read-only hint and the right schema."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    app = create_app(settings, client=FakeClient())
    with starlette.testclient.TestClient(app) as c:
        r = c.post(
            "/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert r.status_code == 200
        tools = {t["name"]: t for t in r.json()["result"]["tools"]}
        assert "inspect_image" in tools
        tool = tools["inspect_image"]
        assert tool["annotations"]["readOnlyHint"] is True
        props = tool["inputSchema"]["properties"]
        assert "image" in props
        assert "prompt" in props
        assert "model" in props
        assert "ctx" not in props
        assert set(tool["inputSchema"]["required"]) == {"image", "prompt"}
