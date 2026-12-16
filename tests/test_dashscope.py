"""Tests for the DashScope HTTP client and API key resolution."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest
import respx

from qwen_media_mcp.config import Settings
from qwen_media_mcp.dashscope import (
    DEFAULT_RATIO,
    DashScopeClient,
    DashScopeError,
    ImageResult,
    MissingApiKeyError,
    VideoTask,
    VisionResult,
    resolve_api_key,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
BASE_URL = "https://dashscope.test"
API_KEY = "secret-api-key-never-in-logs"


def make_settings(api_key: str | None = API_KEY) -> Settings:
    """Build a test Settings instance."""
    return Settings(
        base_url=BASE_URL,
        api_key=api_key,
        image_models=("test-image-model",),
        default_image_model="test-image-model",
        video_models=("test-video-model",),
        default_video_model="test-video-model",
        vision_models=("test-vision-model",),
        default_vision_model="test-vision-model",
        max_video_seconds=10,
        max_video_resolution="720P",
        max_inline_image_bytes=8 * 1024 * 1024,
        preview_max_px=512,
        request_timeout=180.0,
        host="0.0.0.0",
        port=8080,
    )


def load_fixture(name: str) -> dict[str, object]:
    """Load a fixture JSON file from tests/fixtures/."""
    return json.loads((FIXTURE_DIR / name).read_text())


def make_client() -> DashScopeClient:
    """Build a client with an injected httpx.AsyncClient."""
    return DashScopeClient(make_settings(), http=httpx.AsyncClient(base_url=BASE_URL))


GENERATION_URL = f"{BASE_URL}/api/v1/services/aigc/multimodal-generation/generation"
VIDEO_URL = f"{BASE_URL}/api/v1/services/aigc/video-generation/video-synthesis"


async def test_generate_image_request():
    """Exact JSON body, headers, omitted optional params, parsed result."""
    fixture = load_fixture("image_generate_ok.json")
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(200, json=fixture)
        client = make_client()
        result = await client.generate_image(API_KEY, model="test-image-model", prompt="a red fox")
        request = route.calls[0].request
        assert request.headers["Authorization"] == f"Bearer {API_KEY}"
        assert request.headers["Content-Type"] == "application/json"
        assert "X-DashScope-Async" not in request.headers
        assert json.loads(request.content) == {
            "model": "test-image-model",
            "input": {"messages": [{"role": "user", "content": [{"text": "a red fox"}]}]},
            "parameters": {},
        }
        assert isinstance(result, ImageResult)
        assert result.url == fixture["output"]["choices"][0]["message"]["content"][0]["image"]
        assert result.model == "test-image-model"
        assert result.width == 1024
        assert result.height == 1024
        assert result.request_id == "296bfaef-a421-952b-a8ed-6a8193afe2e3"


async def test_generate_image_optional_params():
    """Optional params appear only when given."""
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(200, json=load_fixture("image_generate_ok.json"))
        client = make_client()
        await client.generate_image(
            API_KEY, model="test-image-model", prompt="p", size="1024*1024", negative_prompt="blur", seed=7
        )
        body = json.loads(route.calls[0].request.content)
        assert body["parameters"] == {"size": "1024*1024", "negative_prompt": "blur", "seed": 7}


async def test_edit_image_request():
    """Image edit sends image first, then instruction text."""
    fixture = load_fixture("image_edit_ok.json")
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(200, json=fixture)
        client = make_client()
        result = await client.edit_image(
            API_KEY, model="test-image-model", image="https://example.com/img.png", instruction="make it blue"
        )
        body = json.loads(route.calls[0].request.content)
        assert body["input"]["messages"][0]["content"] == [
            {"image": "https://example.com/img.png"},
            {"text": "make it blue"},
        ]
        assert route.calls[0].request.headers["Authorization"] == f"Bearer {API_KEY}"
        assert result.url == fixture["output"]["choices"][0]["message"]["content"][0]["image"]


async def test_analyze_image_request():
    """Image analysis sends image first, then prompt text, and parses the reply."""
    fixture = load_fixture("vision_ok.json")
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(200, json=fixture)
        client = make_client()
        result = await client.analyze_image(
            API_KEY,
            model="test-vision-model",
            image="https://example.com/img.png",
            prompt="Describe defects.",
        )
        request = route.calls[0].request
        assert request.headers["Authorization"] == f"Bearer {API_KEY}"
        assert "X-DashScope-Async" not in request.headers
        assert json.loads(request.content) == {
            "model": "test-vision-model",
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"image": "https://example.com/img.png"},
                            {"text": "Describe defects."},
                        ],
                    }
                ]
            },
        }
        assert isinstance(result, VisionResult)
        expected = fixture["output"]["choices"][0]["message"]["content"][0]["text"]
        assert result.text == expected
        assert result.model == "test-vision-model"
        assert result.request_id == "3f51fad8-b828-9933-9269-4dfc568bfb6b"


async def test_analyze_image_string_content():
    """A plain-string message content is also accepted."""
    payload = {
        "request_id": "vision-str-0000",
        "output": {"choices": [{"message": {"role": "assistant", "content": "plain string"}}]},
    }
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(200, json=payload)
        client = make_client()
        result = await client.analyze_image(
            API_KEY, model="test-vision-model", image="https://example.com/img.png", prompt="p"
        )
        assert result.text == "plain string"
        assert result.request_id == "vision-str-0000"


async def test_analyze_image_malformed_no_text():
    """A 200 whose message content carries no text raises MalformedResponse."""
    payload = {
        "request_id": "vision-malformed-0000",
        "output": {"choices": [{"message": {"role": "assistant", "content": [{"image": "x"}]}}]},
    }
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(200, json=payload)
        client = make_client()
        with pytest.raises(DashScopeError) as raised:
            await client.analyze_image(
                API_KEY, model="test-vision-model", image="https://example.com/img.png", prompt="p"
            )
        err = raised.value
        assert err.code == "MalformedResponse"
        assert err.status_code == 200
        assert err.request_id == "vision-malformed-0000"


async def test_analyze_image_error_maps_and_hides_key():
    """A 404 on analyze_image maps to DashScopeError without leaking the key."""
    fixture = load_fixture("error_model_not_found.json")
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(404, json=fixture)
        client = make_client()
        with pytest.raises(DashScopeError) as raised:
            await client.analyze_image(
                API_KEY, model="nonexistent-model", image="https://example.com/img.png", prompt="p"
            )
        err = raised.value
        assert err.status_code == 404
        assert err.code == "InvalidParameter"
        assert API_KEY not in str(err)


async def test_submit_video_text_to_video():
    """Text-to-video body, default ratio, async header."""
    fixture = load_fixture("video_submit_ok.json")
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(VIDEO_URL)
        route.return_value = httpx.Response(200, json=fixture)
        client = make_client()
        task = await client.submit_video(
            API_KEY, model="test-video-model", prompt="a boat", resolution="720P", duration=5
        )
        request = route.calls[0].request
        assert request.headers["Authorization"] == f"Bearer {API_KEY}"
        assert request.headers["Content-Type"] == "application/json"
        assert request.headers["X-DashScope-Async"] == "enable"
        assert json.loads(request.content) == {
            "model": "test-video-model",
            "input": {"prompt": "a boat"},
            "parameters": {
                "resolution": "720P",
                "ratio": DEFAULT_RATIO,
                "duration": 5,
                "watermark": False,
            },
        }
        assert isinstance(task, VideoTask)
        assert task.task_id == "df536577-2cc8-43ec-bae4-17d7690959db"
        assert task.status == "PENDING"
        assert task.model == "test-video-model"
        assert task.video_url is None
        assert task.request_id == "1bde6a87-d1d8-92c9-9058-ed7dc7c2cbd5"


async def test_submit_video_explicit_ratio():
    """A given ratio is used instead of the default."""
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(VIDEO_URL)
        route.return_value = httpx.Response(200, json=load_fixture("video_submit_ok.json"))
        client = make_client()
        await client.submit_video(
            API_KEY, model="test-video-model", prompt="p", resolution="720P", duration=5, ratio="9:16"
        )
        body = json.loads(route.calls[0].request.content)
        assert body["parameters"]["ratio"] == "9:16"


async def test_submit_video_image_to_video():
    """First frame sends media, and no ratio key."""
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(VIDEO_URL)
        route.return_value = httpx.Response(200, json=load_fixture("video_submit_ok.json"))
        client = make_client()
        task = await client.submit_video(
            API_KEY,
            model="test-video-model",
            prompt="the boat sets off",
            resolution="720P",
            duration=5,
            first_frame="https://example.com/frame.png",
        )
        body = json.loads(route.calls[0].request.content)
        assert body["input"] == {
            "prompt": "the boat sets off",
            "media": [{"type": "first_frame", "url": "https://example.com/frame.png"}],
        }
        assert "ratio" not in body["parameters"]
        assert body["parameters"] == {"resolution": "720P", "duration": 5, "watermark": False}
        assert route.calls[0].request.headers["X-DashScope-Async"] == "enable"
        assert task.status == "PENDING"


async def test_get_task_running():
    """Parse task_running.json: RUNNING status, no video_url or duration."""
    fixture = load_fixture("task_running.json")
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.get(f"{BASE_URL}/api/v1/tasks/{fixture['output']['task_id']}")
        route.return_value = httpx.Response(200, json=fixture)
        client = make_client()
        task = await client.get_task(API_KEY, fixture["output"]["task_id"])
        assert task.task_id == "df536577-2cc8-43ec-bae4-17d7690959db"
        assert task.status == "RUNNING"
        assert task.model == "happyhorse-1.1-t2v"
        assert task.video_url is None
        assert task.duration_seconds is None
        assert task.error_code is None
        assert task.error_message is None
        assert task.request_id == "9338bce2-b731-911b-8b8c-d95a1927b582"
        assert route.calls[0].request.headers["Authorization"] == f"Bearer {API_KEY}"
        assert "X-DashScope-Async" not in route.calls[0].request.headers


async def test_get_task_succeeded():
    """Parse task_succeeded.json: video_url, duration, model."""
    fixture = load_fixture("task_succeeded.json")
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.get(f"{BASE_URL}/api/v1/tasks/{fixture['output']['task_id']}")
        route.return_value = httpx.Response(200, json=fixture)
        client = make_client()
        task = await client.get_task(API_KEY, fixture["output"]["task_id"])
        assert task.status == "SUCCEEDED"
        assert task.video_url == fixture["output"]["video_url"]
        assert task.duration_seconds == fixture["usage"]["output_video_duration"]
        assert task.model == "happyhorse-1.1-t2v"
        assert task.error_code is None
        assert task.error_message is None
        assert task.request_id == "f94624e1-09df-9839-856a-58ac64d75cbf"


async def test_get_task_unknown():
    """A nonexistent id returns HTTP 200 with status UNKNOWN."""
    fixture = load_fixture("task_unknown.json")
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.get(f"{BASE_URL}/api/v1/tasks/{fixture['output']['task_id']}")
        route.return_value = httpx.Response(200, json=fixture)
        client = make_client()
        task = await client.get_task(API_KEY, "00000000-0000-0000-0000-000000000000")
        assert task.status == "UNKNOWN"
        assert task.task_id == "00000000-0000-0000-0000-000000000000"
        assert task.video_url is None
        assert task.request_id == "704adffa-4c49-9e41-bc54-9e57b86938ae"


async def test_get_task_failed():
    """A FAILED task carries output.code and output.message."""
    failed = {
        "request_id": "55555555-0000-0000-0000-000000000000",
        "output": {
            "task_id": "df536577-2cc8-43ec-bae4-17d7690959db",
            "task_status": "FAILED",
            "code": "InvalidParameter",
            "message": "The input image is too large.",
        },
    }
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.get(f"{BASE_URL}/api/v1/tasks/df536577-2cc8-43ec-bae4-17d7690959db")
        route.return_value = httpx.Response(200, json=failed)
        client = make_client()
        task = await client.get_task(API_KEY, "df536577-2cc8-43ec-bae4-17d7690959db")
        assert task.status == "FAILED"
        assert task.error_code == "InvalidParameter"
        assert task.error_message == "The input image is too large."
        assert task.request_id == "55555555-0000-0000-0000-000000000000"


async def test_error_404_model_not_found():
    """Map the 404 fixture to status/code/message/request_id."""
    fixture = load_fixture("error_model_not_found.json")
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(404, json=fixture)
        client = make_client()
        with pytest.raises(DashScopeError) as raised:
            await client.generate_image(API_KEY, model="nonexistent-model", prompt="p")
        err = raised.value
        assert err.status_code == 404
        assert err.code == "InvalidParameter"
        assert err.message == "Model not exist."
        assert err.request_id == "9168eb7b-7aae-9b6b-bf2b-01ba9dc88211"
        assert str(err) == (
            "DashScope error 404 InvalidParameter: Model not exist. "
            "(request_id=9168eb7b-7aae-9b6b-bf2b-01ba9dc88211)"
        )


async def test_error_401_invalid_api_key():
    """Map the 401 fixture; the API key never appears in str(err)."""
    fixture = load_fixture("error_invalid_api_key.json")
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(401, json=fixture)
        client = make_client()
        with pytest.raises(DashScopeError) as raised:
            await client.generate_image(API_KEY, model="test-image-model", prompt="p")
        err = raised.value
        assert err.status_code == 401
        assert err.code == "InvalidApiKey"
        assert err.request_id == "190a1a2e-afdf-9b51-af89-9eedac5857c1"
        assert API_KEY not in str(err)


async def test_non_json_error_body():
    """A gateway HTML error body is handled as raw text."""
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.get(f"{BASE_URL}/api/v1/tasks/abc123")
        route.return_value = httpx.Response(502, text="<html><body>502 Bad Gateway</body></html>")
        client = make_client()
        with pytest.raises(DashScopeError) as raised:
            await client.get_task(API_KEY, "abc123")
        err = raised.value
        assert err.status_code == 502
        assert err.code is None
        assert err.message == "<html><body>502 Bad Gateway</body></html>"
        assert err.request_id is None


async def test_malformed_image_response():
    """A 200 without an image URL raises MalformedResponse."""
    payload = {
        "request_id": "malformed-0000",
        "output": {
            "choices": [{"message": {"content": [{"text": "no image"}]}}],
        },
    }
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(200, json=payload)
        client = make_client()
        with pytest.raises(DashScopeError) as raised:
            await client.generate_image(API_KEY, model="test-image-model", prompt="p")
        err = raised.value
        assert err.code == "MalformedResponse"
        assert err.status_code == 200
        assert err.request_id == "malformed-0000"


class RaisingTransport(httpx.AsyncBaseTransport):
    """Transport that raises a preset error instead of sending a request."""

    def __init__(self, error: httpx.HTTPError) -> None:
        self.error = error

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raise self.error


async def test_timeout_wrapping():
    """httpx.TimeoutException is wrapped into DashScopeError code Timeout."""
    timeout = httpx.TimeoutException("the operation timed out")
    client = DashScopeClient(
        make_settings(),
        http=httpx.AsyncClient(base_url=BASE_URL, transport=RaisingTransport(timeout)),
    )
    with pytest.raises(DashScopeError) as raised:
        await client.generate_image(API_KEY, model="test-image-model", prompt="p")
    err = raised.value
    assert err.code == "Timeout"
    assert err.status_code is None
    assert err.__cause__ is timeout
    assert API_KEY not in str(err)


async def test_network_error_wrapping():
    """httpx.ConnectError is wrapped into DashScopeError code NetworkError."""
    connect = httpx.ConnectError("connection refused")
    client = DashScopeClient(
        make_settings(),
        http=httpx.AsyncClient(base_url=BASE_URL, transport=RaisingTransport(connect)),
    )
    with pytest.raises(DashScopeError) as raised:
        await client.get_task(API_KEY, "abc123")
    err = raised.value
    assert err.code == "NetworkError"
    assert err.status_code is None
    assert err.__cause__ is connect
    assert API_KEY not in str(err)


async def test_owned_client_close():
    """aclose() only closes a client the class created itself."""
    client = DashScopeClient(make_settings())
    assert client._owns_http is True
    await client.aclose()
    injected = httpx.AsyncClient()
    client2 = DashScopeClient(make_settings(), http=injected)
    assert client2._owns_http is False
    await client2.aclose()
    assert injected.is_closed is False
    await client.aclose()


async def test_resolve_api_key_settings_wins():
    """settings.api_key is used even when a header carries a token."""
    settings = make_settings(api_key="local-key")
    key = resolve_api_key(settings, {"Authorization": "Bearer header-key"})
    assert key == "local-key"


async def test_resolve_api_key_header_fallback():
    """No settings key: fall back to the Authorization bearer token."""
    settings = make_settings(api_key=None)
    key = resolve_api_key(settings, {"Authorization": "Bearer gateway-key"})
    assert key == "gateway-key"


async def test_resolve_api_key_case_insensitive():
    """Header name and scheme are compared case-insensitively."""
    settings = make_settings(api_key=None)
    key = resolve_api_key(settings, {"AUTHORIZATION": "bearer gateway-key"})
    assert key == "gateway-key"
    key = resolve_api_key(settings, {"authorization": "Bearer gateway-key"})
    assert key == "gateway-key"


async def test_resolve_api_key_missing():
    """Missing key raises MissingApiKeyError with status_code None."""
    settings = make_settings(api_key=None)
    with pytest.raises(MissingApiKeyError) as raised:
        resolve_api_key(settings, None)
    err = raised.value
    assert err.status_code is None
    assert API_KEY not in str(err)
    with pytest.raises(MissingApiKeyError):
        resolve_api_key(settings, {"X-Api-Key": "anything"})
    with pytest.raises(MissingApiKeyError):
        resolve_api_key(settings, {"Authorization": "Bearer"})
    with pytest.raises(MissingApiKeyError):
        resolve_api_key(settings, {"Authorization": "Basic gateway-key"})


async def test_logs_one_info_line_per_call(caplog):
    """The log line carries method, model and status only - no prompt, no key."""
    caplog.set_level(logging.INFO)
    fixture = load_fixture("image_generate_ok.json")
    video_fixture = load_fixture("video_submit_ok.json")
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(200, json=fixture)
        video_route = mock.post(VIDEO_URL)
        video_route.return_value = httpx.Response(200, json=video_fixture)
        client = make_client()
        await client.generate_image(API_KEY, model="test-image-model", prompt="a secret prompt")
        await client.submit_video(
            API_KEY, model="test-video-model", prompt="a secret prompt", resolution="720P", duration=5
        )
        lines = [
            record.message
            for record in caplog.records
            if record.levelname == "INFO" and record.name == "qwen_media_mcp.dashscope"
        ]
        assert len(lines) == 2
        assert "POST" in lines[0]
        assert "test-image-model" in lines[0]
        assert "200" in lines[0]
        assert "a secret prompt" not in lines[0]
        assert API_KEY not in lines[0]
        assert "POST" in lines[1]
        assert "test-video-model" in lines[1]
        assert "200" in lines[1]
        assert "a secret prompt" not in lines[1]
        assert API_KEY not in lines[1]


async def test_resolve_api_key_unusable_header_no_leak():
    """Regression: unusable Authorization header must not echo the credential."""
    settings = make_settings(api_key=None)
    secret = "sk-sp-SECRET123"
    with pytest.raises(MissingApiKeyError) as raised:
        resolve_api_key(settings, {"Authorization": secret})
    err = raised.value
    assert secret not in str(err)
    assert "SECRET123" not in str(err)
    assert "sk-sp" not in str(err)


async def test_get_task_invalid_task_id_path_injection():
    """Regression: invalid task_id raises InvalidTaskId with no HTTP call."""
    client = make_client()
    with pytest.raises(DashScopeError) as raised:
        await client.get_task(API_KEY, "../services/x?y=1")
    err = raised.value
    assert err.code == "InvalidTaskId"
    assert err.status_code is None


async def test_malformed_2xx_non_json_body():
    """Regression: 200 with non-JSON body raises MalformedResponse, not JSONDecodeError."""
    with respx.mock(base_url=BASE_URL) as mock:
        route = mock.post(GENERATION_URL)
        route.return_value = httpx.Response(200, text="<html>oops</html>")
        client = make_client()
        with pytest.raises(DashScopeError) as raised:
            await client.generate_image(API_KEY, model="test-image-model", prompt="p")
        err = raised.value
        assert err.code == "MalformedResponse"
        assert err.status_code == 200


async def test_timeout_empty_message_fallback():
    """Regression: timeout with empty str(exc) falls back to descriptive message."""
    timeout = httpx.TimeoutException("")
    client = DashScopeClient(
        make_settings(),
        http=httpx.AsyncClient(base_url=BASE_URL, transport=RaisingTransport(timeout)),
    )
    with pytest.raises(DashScopeError) as raised:
        await client.generate_image(API_KEY, model="test-image-model", prompt="p")
    err = raised.value
    assert err.code == "Timeout"
    assert "timed out" in str(err)
    assert "180" in str(err)
