"""Tests for the video tools registered by qwen_media_mcp.tools."""

import datetime

import pytest
import starlette.testclient
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent

from qwen_media_mcp.config import load_settings
from qwen_media_mcp.dashscope import DashScopeError, VideoTask
from qwen_media_mcp.server import create_app, create_server


class FakePreviewer:
    """Reusable fake Previewer whose async fetch returns None."""

    def __init__(self) -> None:
        """Initialize the fake with an empty call record."""
        self.calls: list[str] = []

    async def fetch(self, url: str) -> None:
        """Record the URL and return None."""
        self.calls.append(url)
        return None


class FakeClient:
    """Reusable fake DashScopeClient: records calls and returns/raises as configured."""

    def __init__(self, task: VideoTask | None = None, error: DashScopeError | None = None) -> None:
        """Initialize the fake, an empty call record, and the configured task/error."""
        self.calls: list[tuple[str, str, dict]] = []
        self.task = task
        self.error = error

    def _default_task(self, model: str | None) -> VideoTask:
        """Build the default fixed VideoTask for a given model."""
        if self.task is not None:
            return self.task
        return VideoTask(
            task_id="df536577-2cc8-43ec-bae4-17d7690959db",
            status="PENDING",
            model=model,
            video_url=None,
            duration_seconds=None,
            error_code=None,
            error_message=None,
            request_id=None,
        )

    async def submit_video(
        self,
        api_key: str,
        *,
        model: str,
        prompt: str,
        resolution: str,
        duration: int,
        ratio: str | None = None,
        first_frame: str | None = None,
    ) -> VideoTask:
        """Record the call and return the configured task or raise the configured error."""
        kwargs = {
            "model": model,
            "prompt": prompt,
            "resolution": resolution,
            "duration": duration,
            "ratio": ratio,
            "first_frame": first_frame,
        }
        self.calls.append(("submit_video", api_key, kwargs))
        if self.error is not None:
            raise self.error
        return self._default_task(model)

    async def get_task(self, api_key: str, task_id: str) -> VideoTask:
        """Record the call and return the configured task or raise the configured error."""
        self.calls.append(("get_task", api_key, {"task_id": task_id}))
        if self.error is not None:
            raise self.error
        return self._default_task(None)


async def test_submit_video_t2v_defaults() -> None:
    """submit_video with defaults passes the configured defaults to the client."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    result = await server.call_tool("submit_video", {"prompt": "cat"})
    assert isinstance(result, CallToolResult)
    assert result.is_error is False
    assert isinstance(result.content[0], TextContent)
    assert fake.calls[-1][0] == "submit_video"
    assert fake.calls[-1][2]["model"] == "happyhorse-1.1-t2v"
    assert fake.calls[-1][2]["resolution"] == "720P"
    assert fake.calls[-1][2]["ratio"] == "16:9"
    assert fake.calls[-1][2]["duration"] == 5
    assert fake.calls[-1][2]["first_frame"] is None
    structured = result.structured_content
    assert structured["task_id"] == "df536577-2cc8-43ec-bae4-17d7690959db"
    assert structured["status"] == "PENDING"
    assert structured["model"] == "happyhorse-1.1-t2v"
    assert structured["mode"] == "text-to-video"
    assert structured["resolution"] == "720P"
    assert structured["duration"] == 5
    assert structured["ratio"] == "16:9"
    assert "submitted (PENDING)" in result.content[0].text
    assert "get_video_status" in result.content[0].text


async def test_submit_video_i2v() -> None:
    """submit_video with first_frame auto-selects the i2v model and sends ratio=None."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    result = await server.call_tool("submit_video", {"prompt": "cat", "first_frame": "https://x/a.png"})
    assert fake.calls[-1][0] == "submit_video"
    assert fake.calls[-1][2]["model"] == "happyhorse-1.1-i2v"
    assert fake.calls[-1][2]["ratio"] is None
    assert fake.calls[-1][2]["first_frame"] == "https://x/a.png"
    structured = result.structured_content
    assert structured["mode"] == "image-to-video"
    assert structured["ratio"] is None
    assert structured["model"] == "happyhorse-1.1-i2v"


async def test_submit_video_t2v_model_with_first_frame() -> None:
    """An explicit -t2v model with first_frame raises ToolError; the client is not called."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    with pytest.raises(ToolError) as ei:
        await server.call_tool(
            "submit_video",
            {
                "prompt": "cat",
                "model": "happyhorse-1.1-t2v",
                "first_frame": "https://x/a.png",
            },
        )
    assert "text-to-video" in str(ei.value)
    assert "cannot take first_frame" in str(ei.value)
    assert fake.calls == []


async def test_submit_video_i2v_model_without_first_frame() -> None:
    """An explicit -i2v model without first_frame raises ToolError; the client is not called."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    with pytest.raises(ToolError) as ei:
        await server.call_tool("submit_video", {"prompt": "cat", "model": "happyhorse-1.1-i2v"})
    assert "requires first_frame" in str(ei.value)
    assert fake.calls == []


async def test_submit_video_disallowed_model() -> None:
    """A model outside the allowed list raises ToolError naming the allowed video models."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    with pytest.raises(ToolError) as ei:
        await server.call_tool("submit_video", {"prompt": "cat", "model": "sdxl"})
    assert "not allowed" in str(ei.value)
    assert "happyhorse-1.1-t2v" in str(ei.value)
    assert "happyhorse-1.1-i2v" in str(ei.value)
    assert fake.calls == []


async def test_submit_video_resolution_above_max() -> None:
    """A resolution above the configured maximum raises ToolError."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    with pytest.raises(ToolError) as ei:
        await server.call_tool("submit_video", {"prompt": "cat", "resolution": "1080P"})
    assert "exceeds" in str(ei.value)
    assert "720P" in str(ei.value)
    assert fake.calls == []


async def test_submit_video_resolution_max_1080() -> None:
    """With MAX_VIDEO_RESOLUTION=1080P, a 1080P resolution is allowed and passed through."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY", "MAX_VIDEO_RESOLUTION": "1080P"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    await server.call_tool("submit_video", {"prompt": "cat", "resolution": "1080P"})
    assert fake.calls[-1][2]["resolution"] == "1080P"


async def test_submit_video_duration_above_max() -> None:
    """A duration above the configured maximum raises ToolError."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    with pytest.raises(ToolError) as ei:
        await server.call_tool("submit_video", {"prompt": "cat", "duration": 15})
    assert "exceeds" in str(ei.value)
    assert "10" in str(ei.value)
    assert fake.calls == []


async def test_submit_video_invalid_first_frame() -> None:
    """An http:// first_frame raises ToolError and the client is not called."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    with pytest.raises(ToolError):
        await server.call_tool("submit_video", {"prompt": "cat", "first_frame": "http://x/a.png"})
    assert fake.calls == []


async def test_submit_video_dashscope_error_hides_key() -> None:
    """A client DashScopeError becomes ToolError; the API key never appears."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient(error=DashScopeError("Model not exist.", status_code=404, code="InvalidParameter"))
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    with pytest.raises(ToolError) as ei:
        await server.call_tool("submit_video", {"prompt": "cat"})
    assert "Model not exist." in str(ei.value)
    assert "sk-sp-TESTKEY" not in str(ei.value)


async def test_get_video_status_succeeded() -> None:
    """A SUCCEEDED task returns the video URL and an expires_at parsed from the URL."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient(
        task=VideoTask(
            task_id="df536577-2cc8-43ec-bae4-17d7690959db",
            status="SUCCEEDED",
            model="happyhorse-1.1-t2v",
            video_url="https://x/v.mp4?Expires=1796859299&OSSAccessKeyId=K&Signature=S",
            duration_seconds=3,
            error_code=None,
            error_message=None,
            request_id="r",
        )
    )
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    result = await server.call_tool("get_video_status", {"task_id": "df536577-2cc8-43ec-bae4-17d7690959db"})
    assert isinstance(result, CallToolResult)
    assert result.is_error is False
    assert isinstance(result.content[0], TextContent)
    assert fake.calls[-1][0] == "get_task"
    assert fake.calls[-1][2]["task_id"] == "df536577-2cc8-43ec-bae4-17d7690959db"
    structured = result.structured_content
    assert structured["status"] == "SUCCEEDED"
    assert structured["video_url"] == "https://x/v.mp4?Expires=1796859299&OSSAccessKeyId=K&Signature=S"
    assert structured["duration_seconds"] == 3
    stamp = datetime.datetime.fromtimestamp(1796859299, tz=datetime.UTC)
    assert stamp.isoformat().replace("+00:00", "Z") == structured["expires_at"]
    assert "Video ready:" in result.content[0].text
    assert "Expires at" in result.content[0].text
    assert "~24h" in result.content[0].text


async def test_get_video_status_running() -> None:
    """A RUNNING task returns a 'Still RUNNING' message."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient(
        task=VideoTask(
            task_id="df536577-2cc8-43ec-bae4-17d7690959db",
            status="RUNNING",
            model="happyhorse-1.1-t2v",
            video_url=None,
            duration_seconds=None,
            error_code=None,
            error_message=None,
            request_id="r",
        )
    )
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    result = await server.call_tool("get_video_status", {"task_id": "df536577-2cc8-43ec-bae4-17d7690959db"})
    assert result.structured_content["status"] == "RUNNING"
    assert result.structured_content["expires_at"] is None
    assert "Still RUNNING" in result.content[0].text
    assert "Check again in ~30s" in result.content[0].text


async def test_get_video_status_failed() -> None:
    """A FAILED task reports the error code and message."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient(
        task=VideoTask(
            task_id="df536577-2cc8-43ec-bae4-17d7690959db",
            status="FAILED",
            model="happyhorse-1.1-t2v",
            video_url=None,
            duration_seconds=None,
            error_code="InvalidParameter",
            error_message="Model not exist.",
            request_id="r",
        )
    )
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    result = await server.call_tool("get_video_status", {"task_id": "df536577-2cc8-43ec-bae4-17d7690959db"})
    assert result.structured_content["status"] == "FAILED"
    assert result.structured_content["error_code"] == "InvalidParameter"
    assert result.structured_content["error_message"] == "Model not exist."
    assert "Video generation failed: InvalidParameter: Model not exist." in result.content[0].text


async def test_get_video_status_canceled() -> None:
    """A CANCELED task reports that it was canceled."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient(
        task=VideoTask(
            task_id="df536577-2cc8-43ec-bae4-17d7690959db",
            status="CANCELED",
            model="happyhorse-1.1-t2v",
            video_url=None,
            duration_seconds=None,
            error_code=None,
            error_message=None,
            request_id="r",
        )
    )
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    result = await server.call_tool("get_video_status", {"task_id": "df536577-2cc8-43ec-bae4-17d7690959db"})
    assert result.structured_content["status"] == "CANCELED"
    assert "Video task was canceled." in result.content[0].text


async def test_get_video_status_unknown() -> None:
    """An UNKNOWN task reports that the id is unknown or expired."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient(
        task=VideoTask(
            task_id="00000000-0000-0000-0000-000000000000",
            status="UNKNOWN",
            model=None,
            video_url=None,
            duration_seconds=None,
            error_code=None,
            error_message=None,
            request_id=None,
        )
    )
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    result = await server.call_tool("get_video_status", {"task_id": "00000000-0000-0000-0000-000000000000"})
    assert result.structured_content["status"] == "UNKNOWN"
    assert "Unknown task id" in result.content[0].text
    assert "task ids are valid for 24h" in result.content[0].text


async def test_get_video_status_invalid_task_id() -> None:
    """An invalid task_id fails the schema pattern check and raises ToolError."""
    settings = load_settings({"DASHSCOPE_API_KEY": "sk-sp-TESTKEY"})
    fake = FakeClient()
    server = create_server(settings, client=fake, previewer=FakePreviewer())
    with pytest.raises(ToolError):
        await server.call_tool("get_video_status", {"task_id": "bad/../id"})
    assert fake.calls == []


def test_tools_list_video_tools() -> None:
    """tools/list exposes submit_video and get_video_status, and neither exposes ctx."""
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
        assert "submit_video" in tools
        assert "get_video_status" in tools
        assert "ctx" not in tools["submit_video"]["inputSchema"]["properties"]
        assert "ctx" not in tools["get_video_status"]["inputSchema"]["properties"]
