"""Tests for qwen_media_mcp.server."""

import starlette.testclient
from mcp_types import CallToolResult, TextContent, ToolAnnotations

from qwen_media_mcp.config import load_settings
from qwen_media_mcp.server import create_app, create_server


def test_create_server_registers_list_models() -> None:
    settings = load_settings({})
    server = create_server(settings)
    tools = server._tool_manager.list_tools()
    assert [t.name for t in tools] == [
        "list_models",
        "generate_image",
        "edit_image",
        "submit_video",
        "get_video_status",
        "inspect_image",
    ]

    tool = server._tool_manager.get_tool("list_models")
    assert tool is not None
    assert tool.annotations == ToolAnnotations(read_only_hint=True)
    assert tool.description.startswith("List the image, video, and vision models")


async def test_call_tool_returns_expected_structure() -> None:
    settings = load_settings({})
    server = create_server(settings)
    result = await server.call_tool("list_models", {})
    assert isinstance(result, CallToolResult)
    assert result.is_error is False
    assert isinstance(result.content[0], TextContent)
    assert "qwen-image-3.0-pro" in result.content[0].text

    structured = result.structured_content
    assert structured["image"]["models"] == ["qwen-image-3.0-pro", "wan2.7-image", "wan2.7-image-pro"]
    assert structured["image"]["default"] == "qwen-image-3.0-pro"
    assert structured["image"]["sizes_hint"] == "WIDTH*HEIGHT, e.g. 1024*1024"
    assert structured["video"]["models"] == ["happyhorse-1.1-t2v", "happyhorse-1.1-i2v"]
    assert structured["video"]["default"] == "happyhorse-1.1-t2v"
    assert structured["video"]["max_seconds"] == 10
    assert structured["video"]["max_resolution"] == "720P"
    assert structured["video"]["resolutions"] == ["480P", "720P"]
    assert structured["video"]["ratios"] == ["16:9", "9:16", "1:1", "4:3", "3:4"]
    assert structured["vision"]["models"] == ["qwen3.7-plus", "qwen3.8-flash", "qwen3.8-max", "qwen4-max"]
    assert structured["vision"]["default"] == "qwen3.8-flash"


async def test_list_models_function_direct() -> None:
    settings = load_settings({})
    server = create_server(settings)
    # The decorated function is still callable directly as a plain function.
    fn = server._tool_manager.get_tool("list_models").fn
    direct = fn()
    assert direct["image"]["default"] == "qwen-image-3.0-pro"
    assert direct["video"]["max_seconds"] == 10


def test_healthz_route() -> None:
    settings = load_settings({"HOST": "127.0.0.1"})
    app = create_app(settings)
    client = starlette.testclient.TestClient(app)
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
