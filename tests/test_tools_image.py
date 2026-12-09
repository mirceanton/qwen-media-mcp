"""Smoke test for the image tools registered by qwen_media_mcp.tools."""

import datetime

from mcp.server.connection import Connection
from mcp.server.context import ServerRequestContext
from mcp.server.session import ServerSession
from mcp.shared.direct_dispatcher import create_direct_dispatcher_pair
from mcp.types.version import LATEST_MODERN_VERSION
from mcp_types import CallToolRequestParams, CallToolResult, TextContent

from qwen_media_mcp.config import load_settings
from qwen_media_mcp.dashscope import ImageResult
from qwen_media_mcp.server import create_server


class FakeClient:
    """Minimal fake DashScopeClient returning a fixed image result."""

    def __init__(self) -> None:
        """Initialize the fake and an empty kwargs record."""
        self.record: dict[str, object] = {}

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
        """Return a fixed ImageResult and record the kwargs of this call."""
        self.record = {
            "api_key": api_key,
            "model": model,
            "prompt": prompt,
            "size": size,
            "negative_prompt": negative_prompt,
            "seed": seed,
        }
        return ImageResult(
            url="https://x/a.png?Expires=1796859200",
            model=model,
            width=1024,
            height=1024,
            request_id="r",
        )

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
        """Return a fixed ImageResult for the smoke test."""
        return await self.generate_image(api_key, model=model, prompt=instruction)


async def test_generate_image_smoke() -> None:
    """generate_image returns a non-error result with url and expires_at."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    server = create_server(settings, client=FakeClient())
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
    server = create_server(settings, client=fake)
    result = await server.call_tool("generate_image", {"prompt": "cat", "size": "1024*1024"})
    assert result.is_error is False
    assert fake.record["size"] == "1024*1024"


async def test_generate_image_bad_size() -> None:
    """size=1024x1024 fails the pattern check and returns an error result."""
    settings = load_settings({"DASHSCOPE_API_KEY": "k"})
    server = create_server(settings, client=FakeClient())
    # python-mcp raises ToolError from call_tool() on schema-validation failure,
    # so drive the protocol handler _handle_call_tool in-process instead: it
    # wraps the ToolError into a CallToolResult(is_error=True).
    _client, srv = create_direct_dispatcher_pair(headers=None)
    dctx = srv._make_context()
    connection = Connection.from_envelope(LATEST_MODERN_VERSION, None, None)
    session = ServerSession(dctx, connection)
    ctx = ServerRequestContext(
        session=session,
        lifespan_context={},
        protocol_version=LATEST_MODERN_VERSION,
        method="tools/call",
    )
    params = CallToolRequestParams(name="generate_image", arguments={"prompt": "cat", "size": "1024x1024"})
    result = await server._handle_call_tool(ctx, params)
    assert isinstance(result, CallToolResult)
    assert result.is_error is True
