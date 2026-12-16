"""HTTP client for Alibaba QwenCloud (DashScope) image and video generation.

Wraps the image generation/edit endpoint (which also serves vision-language
image analysis), the async video synthesis endpoint and the task query
endpoint. API keys never appear in exceptions, logs or reprs.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass

import httpx

from .config import Settings

logger = logging.getLogger(__name__)

GENERATION_PATH = "/api/v1/services/aigc/multimodal-generation/generation"
VIDEO_PATH = "/api/v1/services/aigc/video-generation/video-synthesis"
TASK_PATH_PREFIX = "/api/v1/tasks/"
DEFAULT_RATIO = "16:9"
TASK_ID_RE = re.compile(r"^[A-Za-z0-9-]{1,128}$")


class DashScopeError(Exception):
    """Error raised by :class:`DashScopeClient` and :func:`resolve_api_key`.

    Attributes carry the HTTP status (if any), DashScope error code, message
    and request id. The API key never appears in ``str(err)``.
    """

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        code: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.request_id = request_id

    def __str__(self) -> str:
        prefix = "DashScope"
        if self.status_code is not None:
            prefix += f" error {self.status_code}"
        if self.code is not None:
            prefix += f" {self.code}:"
        suffix = ""
        if self.request_id is not None:
            suffix = f" (request_id={self.request_id})"
        return f"{prefix} {self.args[0]}{suffix}"


class MissingApiKeyError(DashScopeError):
    """Raised by :func:`resolve_api_key` when no API key can be resolved."""


def resolve_api_key(settings: Settings, headers: Mapping[str, str] | None) -> str:
    """Resolve an API key for a DashScope call.

    First uses ``settings.api_key`` (local/Docker mode). Otherwise falls back
    to the incoming request's ``Authorization`` bearer token (gateway mode),
    comparing header name and scheme case-insensitively. Raises
    :class:`MissingApiKeyError` (status_code None) when nothing is available.
    """
    if settings.api_key:
        return settings.api_key
    if headers is None:
        raise MissingApiKeyError("No API key: set DASHSCOPE_API_KEY or send a Bearer Authorization header.")
    for name, value in headers.items():
        if name.lower() == "authorization":
            parts = value.strip().split()
            if len(parts) == 2 and parts[0].lower() == "bearer":
                token = parts[1]
                if token:
                    return token
            raise MissingApiKeyError("Authorization header is not a Bearer <token>.")
    raise MissingApiKeyError("No API key: set DASHSCOPE_API_KEY or send a Bearer Authorization header.")


@dataclass(frozen=True)
class ImageResult:
    """Result of an image generation or edit call."""

    url: str
    model: str
    width: int | None
    height: int | None
    request_id: str | None


@dataclass(frozen=True)
class VideoTask:
    """State of an asynchronous DashScope video task."""

    task_id: str
    status: str
    model: str | None
    video_url: str | None
    duration_seconds: int | float | None
    error_code: str | None
    error_message: str | None
    request_id: str | None


@dataclass(frozen=True)
class VisionResult:
    """Result of a vision-language image analysis call."""

    text: str
    model: str
    request_id: str | None


class DashScopeClient:
    """Async HTTP client for DashScope image and video generation."""

    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        if http is None:
            self._http = httpx.AsyncClient(base_url=settings.base_url, timeout=settings.request_timeout)
            self._owns_http = True
        else:
            self._http = http
            self._owns_http = False

    async def aclose(self) -> None:
        """Close the HTTP client only if this class created it."""
        if self._owns_http:
            await self._http.aclose()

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
        """Generate an image from a text prompt."""
        body = {
            "model": model,
            "input": {"messages": [{"role": "user", "content": [{"text": prompt}]}]},
        }
        body["parameters"] = self._image_parameters(size, negative_prompt, seed)
        response = await self._call("POST", GENERATION_PATH, body, api_key, model=model)
        return self._parse_image(response, model)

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
        """Edit an image (https URL or data URI) following an instruction."""
        body = {
            "model": model,
            "input": {"messages": [{"role": "user", "content": [{"image": image}, {"text": instruction}]}]},
        }
        body["parameters"] = self._image_parameters(size, negative_prompt, seed)
        response = await self._call("POST", GENERATION_PATH, body, api_key, model=model)
        return self._parse_image(response, model)

    async def analyze_image(
        self,
        api_key: str,
        *,
        model: str,
        image: str,
        prompt: str,
    ) -> VisionResult:
        """Analyze an image (https URL or data URI) with a vision-language model.

        Sends the image and prompt to the multimodal-generation endpoint and
        returns the model's text analysis. No image is generated.
        """
        body = {
            "model": model,
            "input": {"messages": [{"role": "user", "content": [{"image": image}, {"text": prompt}]}]},
        }
        response = await self._call("POST", GENERATION_PATH, body, api_key, model=model)
        return self._parse_text(response, model)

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
        """Submit an asynchronous video generation task.

        With ``first_frame`` the request is image-to-video (no ratio; the
        output follows the image ratio). Otherwise it is text-to-video and
        ``ratio`` defaults to ``16:9`` when None.
        """
        body: dict[str, object] = {"model": model, "input": {"prompt": prompt}}
        if first_frame is not None:
            body["input"]["media"] = [{"type": "first_frame", "url": first_frame}]
            parameters = {"resolution": resolution, "duration": duration, "watermark": False}
        else:
            parameters = {
                "resolution": resolution,
                "ratio": ratio or DEFAULT_RATIO,
                "duration": duration,
                "watermark": False,
            }
        body["parameters"] = parameters
        response = await self._call(
            "POST", VIDEO_PATH, body, api_key, extra_headers={"X-DashScope-Async": "enable"}, model=model
        )
        return self._parse_video(response, model)

    async def get_task(self, api_key: str, task_id: str) -> VideoTask:
        """Query the state of an asynchronous video task by id.

        ``task_id`` comes from an untrusted LLM, so validate it against
        ``^[A-Za-z0-9-]{1,128}$`` before building the URL. Invalid ids raise
        ``DashScopeError`` (code ``InvalidTaskId``, status None) with no HTTP
        call, preventing path injection into the request URL.
        """
        if not isinstance(task_id, str) or not TASK_ID_RE.fullmatch(task_id):
            raise DashScopeError("task_id is not a valid identifier.", code="InvalidTaskId")
        response = await self._call("GET", f"{TASK_PATH_PREFIX}{task_id}", None, api_key)
        return self._parse_video(response, None)

    @staticmethod
    def _image_parameters(
        size: str | None, negative_prompt: str | None, seed: int | None
    ) -> dict[str, object]:
        """Build the optional image parameters, omitting keys that were not given."""
        parameters: dict[str, object] = {}
        if size is not None:
            parameters["size"] = size
        if negative_prompt is not None:
            parameters["negative_prompt"] = negative_prompt
        if seed is not None:
            parameters["seed"] = seed
        return parameters

    async def _call(
        self,
        method: str,
        path: str,
        body: dict[str, object] | None,
        api_key: str,
        extra_headers: dict[str, str] | None = None,
        model: str | None = None,
    ) -> httpx.Response:
        """Send one request to DashScope, log it, and map failures to errors."""
        headers: dict[str, str] = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if extra_headers is not None:
            headers.update(extra_headers)
        try:
            if method == "GET":
                response = await self._http.get(path, headers=headers)
            else:
                response = await self._http.post(path, json=body, headers=headers)
        except httpx.TimeoutException as exc:
            raw = str(exc).strip()
            message = raw or f"Request to DashScope timed out after {self.settings.request_timeout}s"
            raise DashScopeError(message, code="Timeout") from exc
        except httpx.HTTPError as exc:
            raise DashScopeError(str(exc), code="NetworkError") from exc
        logger.info("DashScope %s: model=%s status=%d", method, model, response.status_code)
        if response.status_code >= 400:
            raise self._map_error(response)
        return response

    @staticmethod
    def _map_error(response: httpx.Response) -> DashScopeError:
        """Map a non-2xx response to :class:`DashScopeError`, JSON or raw text.

        Defensive: wraps ``response.json()`` so a non-JSON error body cannot
        leak a raw ``JSONDecodeError``, and checks ``isinstance(payload, dict)``
        before accessing keys so a valid-JSON-but-not-object body (e.g. ``[]``)
        cannot leak ``AttributeError``. All failure paths raise ``DashScopeError``.
        """
        try:
            payload = response.json()
        except ValueError:
            return DashScopeError(response.text.strip() or "empty body", status_code=response.status_code)
        if not isinstance(payload, dict):
            return DashScopeError(
                "Error body is not a JSON object.",
                status_code=response.status_code,
                code="MalformedResponse",
            )
        message = payload.get("message")
        if not isinstance(message, str):
            message = "unknown"
        code = payload.get("code")
        if not isinstance(code, str):
            code = None
        request_id = payload.get("request_id")
        if not isinstance(request_id, str):
            request_id = None
        return DashScopeError(message, status_code=response.status_code, code=code, request_id=request_id)

    @staticmethod
    def _parse_image(response: httpx.Response, model: str) -> ImageResult:
        """Parse a 200 image response; raise MalformedResponse without an image URL.

        Defensive at every level: wraps ``response.json()`` so a non-JSON 2xx
        body cannot leak a raw ``JSONDecodeError``, and checks ``isinstance``
        for ``dict``/``list`` at each nesting level instead of chaining
        ``.get(..., {})`` which would leak ``AttributeError`` on ``None``.
        """
        try:
            payload = response.json()
        except ValueError:
            raise DashScopeError(
                response.text.strip() or "empty body",
                status_code=response.status_code,
                code="MalformedResponse",
            ) from None
        if not isinstance(payload, dict):
            raise DashScopeError(
                "Response body is not a JSON object.",
                status_code=response.status_code,
                code="MalformedResponse",
            )
        request_id = payload.get("request_id")
        output = payload.get("output")
        if not isinstance(output, dict):
            raise DashScopeError(
                "Response has no output object.",
                status_code=response.status_code,
                code="MalformedResponse",
                request_id=request_id if isinstance(request_id, str) else None,
            )
        choices = output.get("choices")
        if not isinstance(choices, list) or not choices:
            raise DashScopeError(
                "Response has no output choices.",
                status_code=response.status_code,
                code="MalformedResponse",
                request_id=request_id if isinstance(request_id, str) else None,
            )
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise DashScopeError(
                "First choice is not a JSON object.",
                status_code=response.status_code,
                code="MalformedResponse",
                request_id=request_id if isinstance(request_id, str) else None,
            )
        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise DashScopeError(
                "Choice has no message object.",
                status_code=response.status_code,
                code="MalformedResponse",
                request_id=request_id if isinstance(request_id, str) else None,
            )
        content = message.get("content")
        if not isinstance(content, list):
            raise DashScopeError(
                "Response has no message content.",
                status_code=response.status_code,
                code="MalformedResponse",
                request_id=request_id if isinstance(request_id, str) else None,
            )
        url = None
        for item in content:
            if isinstance(item, dict):
                candidate = item.get("image")
                if isinstance(candidate, str) and candidate:
                    url = candidate
                    break
        if url is None:
            raise DashScopeError(
                "Response contains no image URL.",
                status_code=response.status_code,
                code="MalformedResponse",
                request_id=request_id if isinstance(request_id, str) else None,
            )
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        width = usage.get("output_width")
        height = usage.get("output_height")
        return ImageResult(
            url=url,
            model=model,
            width=width if isinstance(width, int) else None,
            height=height if isinstance(height, int) else None,
            request_id=request_id if isinstance(request_id, str) else None,
        )

    @staticmethod
    def _parse_text(response: httpx.Response, model: str) -> VisionResult:
        """Parse a 200 vision-language response; raise MalformedResponse without text.

        Defensive at every level: wraps ``response.json()`` so a non-JSON 2xx
        body cannot leak a raw ``JSONDecodeError``, and checks ``isinstance``
        for ``dict``/``list`` at each nesting level. Message content is a list
        of ``{"text": ...}`` parts for vision models (a plain string is also
        accepted); reasoning_content is ignored and only text is returned.
        """
        try:
            payload = response.json()
        except ValueError:
            raise DashScopeError(
                response.text.strip() or "empty body",
                status_code=response.status_code,
                code="MalformedResponse",
            ) from None
        if not isinstance(payload, dict):
            raise DashScopeError(
                "Response body is not a JSON object.",
                status_code=response.status_code,
                code="MalformedResponse",
            )
        request_id = payload.get("request_id")
        output = payload.get("output")
        if not isinstance(output, dict):
            raise DashScopeError(
                "Response has no output object.",
                status_code=response.status_code,
                code="MalformedResponse",
                request_id=request_id if isinstance(request_id, str) else None,
            )
        choices = output.get("choices")
        if not isinstance(choices, list) or not choices:
            raise DashScopeError(
                "Response has no output choices.",
                status_code=response.status_code,
                code="MalformedResponse",
                request_id=request_id if isinstance(request_id, str) else None,
            )
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise DashScopeError(
                "First choice is not a JSON object.",
                status_code=response.status_code,
                code="MalformedResponse",
                request_id=request_id if isinstance(request_id, str) else None,
            )
        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise DashScopeError(
                "Choice has no message object.",
                status_code=response.status_code,
                code="MalformedResponse",
                request_id=request_id if isinstance(request_id, str) else None,
            )
        content = message.get("content")
        parts: list[str] = []
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    candidate = item.get("text")
                    if isinstance(candidate, str) and candidate:
                        parts.append(candidate)
        text = "\n".join(parts).strip()
        if not text:
            raise DashScopeError(
                "Response contains no text content.",
                status_code=response.status_code,
                code="MalformedResponse",
                request_id=request_id if isinstance(request_id, str) else None,
            )
        return VisionResult(
            text=text,
            model=model,
            request_id=request_id if isinstance(request_id, str) else None,
        )

    @staticmethod
    def _parse_video(response: httpx.Response, model: str | None) -> VideoTask:
        """Parse a task response (submit or query) into a :class:`VideoTask`.

        Defensive at every level: wraps ``response.json()`` so a non-JSON body
        cannot leak a raw ``JSONDecodeError``, and checks ``isinstance`` for
        ``dict``/``str`` at each level instead of chaining ``.get(..., {})``
        which would leak ``AttributeError`` on ``None``.
        """
        try:
            payload = response.json()
        except ValueError:
            raise DashScopeError(
                response.text.strip() or "empty body",
                status_code=response.status_code,
                code="MalformedResponse",
            ) from None
        if not isinstance(payload, dict):
            raise DashScopeError(
                "Response body is not a JSON object.",
                status_code=response.status_code,
                code="MalformedResponse",
            )
        output = payload.get("output")
        if not isinstance(output, dict):
            raise DashScopeError(
                "Response has no output object.",
                status_code=response.status_code,
                code="MalformedResponse",
            )
        task_id = output.get("task_id")
        status = output.get("task_status")
        if not isinstance(task_id, str) or not isinstance(status, str):
            raise DashScopeError(
                "Response has no task_id or task_status.",
                status_code=response.status_code,
                code="MalformedResponse",
            )
        video_url = output.get("video_url")
        duration = output.get("duration") or payload.get("usage", {}).get("output_video_duration")
        error_code = output.get("code")
        error_message = output.get("message")
        request_id = payload.get("request_id")
        response_model = payload.get("model")
        return VideoTask(
            task_id=task_id,
            status=status,
            model=response_model if isinstance(response_model, str) else model,
            video_url=video_url if isinstance(video_url, str) else None,
            duration_seconds=duration if isinstance(duration, (int, float)) else None,
            error_code=error_code if isinstance(error_code, str) else None,
            error_message=error_message if isinstance(error_message, str) else None,
            request_id=request_id if isinstance(request_id, str) else None,
        )
