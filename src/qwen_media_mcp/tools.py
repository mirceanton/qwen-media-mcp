"""Image, video, and vision tools for the qwen-media MCP server."""

from __future__ import annotations

import base64
import datetime
import re
import urllib.parse
from typing import Annotated, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from .config import ALLOWED_RESOLUTIONS, Settings
from .dashscope import DashScopeClient, DashScopeError, ImageResult, VideoTask, resolve_api_key
from .preview import Previewer

_SIZE_PATTERN = r"^\d{3,4}\*\d{3,4}$"
_TASK_ID_PATTERN = r"^[A-Za-z0-9-]{1,128}$"
_IMAGE_TOOL_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=True,
)
_VIDEO_SUBMIT_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=True,
)
_VIDEO_STATUS_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    idempotent_hint=True,
    open_world_hint=True,
)
_VISION_TOOL_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    idempotent_hint=True,
    open_world_hint=True,
)


def _allowed_models_text(settings: Settings) -> str:
    """Describe the configured image models, marking the default."""
    models = ", ".join(settings.image_models)
    return f"Allowed models: {models}. Default model: {settings.default_image_model}."


def _video_models_text(settings: Settings) -> str:
    """Describe the configured video models, marking the default."""
    models = ", ".join(settings.video_models)
    return f"Allowed video models: {models}. Default model: {settings.default_video_model}."


def _vision_models_text(settings: Settings) -> str:
    """Describe the configured vision models, marking the default."""
    models = ", ".join(settings.vision_models)
    return f"Allowed vision models: {models}. Default model: {settings.default_vision_model}."


def _resolve_api_key(settings: Settings, ctx: Context) -> str:
    """Resolve the DashScope API key, converting key errors into ToolError."""
    try:
        headers = ctx.headers
    except ValueError:
        headers = None
    try:
        return resolve_api_key(settings, headers)
    except DashScopeError as err:
        raise ToolError(str(err)) from err


def _resolve_model(settings: Settings, model: str | None) -> str:
    """Resolve the requested model; None means the configured default."""
    if model is None:
        return settings.default_image_model
    if model not in settings.image_models:
        raise ToolError(
            f"model {model!r} is not allowed; allowed models are {', '.join(settings.image_models)}."
        )
    return model


def _resolve_video_model(settings: Settings, model: str | None, first_frame: str | None) -> str:
    """Resolve the video model; enforce the text-to-video / image-to-video rules.

    ``first_frame`` switches the request to image-to-video: the model must then
    be an ``-i2v`` model (auto-selected when None), and ``-t2v`` models are
    rejected. Without ``first_frame`` the request is text-to-video: the model
    defaults to ``settings.default_video_model`` and ``-i2v`` models are
    rejected.
    """
    if model is not None and model not in settings.video_models:
        raise ToolError(
            f"model {model!r} is not allowed; allowed video models are {', '.join(settings.video_models)}."
        )
    if first_frame is not None:
        if model is None:
            candidates = [name for name in settings.video_models if name.endswith("-i2v")]
            if not candidates:
                raise ToolError(
                    "No image-to-video model is configured; allowed video models are "
                    f"{', '.join(settings.video_models)}."
                )
            return candidates[0]
        if model.endswith("-t2v"):
            raise ToolError(f"text-to-video model {model!r} cannot take first_frame.")
        if not model.endswith("-i2v"):
            raise ToolError(f"model {model!r} cannot take first_frame.")
        return model
    if model is None:
        return settings.default_video_model
    if model.endswith("-i2v"):
        raise ToolError(f"image-to-video model {model!r} requires first_frame.")
    return model


def _resolve_vision_model(settings: Settings, model: str | None) -> str:
    """Resolve the requested vision model; None means the configured default."""
    if model is None:
        return settings.default_vision_model
    if model not in settings.vision_models:
        raise ToolError(
            f"model {model!r} is not allowed; allowed vision models are {', '.join(settings.vision_models)}."
        )
    return model


def _resolve_video_resolution(settings: Settings, resolution: str | None) -> str:
    """Resolve the video resolution; None means the configured maximum.

    Raises ToolError when the requested resolution ranks above the configured
    maximum. The schema already restricts the literal to the allowed
    resolutions, so ``index`` comparisons are safe.
    """
    if resolution is None:
        return settings.max_video_resolution
    rank = ALLOWED_RESOLUTIONS.index(resolution)
    max_rank = ALLOWED_RESOLUTIONS.index(settings.max_video_resolution)
    if rank > max_rank:
        raise ToolError(
            f"resolution {resolution!r} exceeds the configured maximum {settings.max_video_resolution}."
        )
    return resolution


def _resolve_video_duration(settings: Settings, duration: int) -> int:
    """Validate the duration against the configured maximum, raising ToolError."""
    if duration > settings.max_video_seconds:
        raise ToolError(
            f"duration {duration} seconds exceeds the configured "
            f"maximum of {settings.max_video_seconds} seconds."
        )
    return duration


def _validate_image_input(image: str, settings: Settings) -> None:
    """Validate an image input; raise ToolError on anything unusable.

    Accepts https:// URLs or data:image/(png|jpeg|jpg|webp);base64,<b64> data
    URIs, checks the base64 decodes cleanly, and enforces the byte limit.
    """
    if image.startswith("https://"):
        return
    if not re.match(r"data:image/(png|jpeg|jpg|webp);base64,", image):
        raise ToolError(
            "image must be an https:// URL or a data:image/(png|jpeg|jpg|webp);base64,<b64> data URI."
        )
    payload = image.split(",", 1)[1]
    try:
        decoded = base64.b64decode(payload, validate=True)
    except ValueError as err:
        raise ToolError("image data URI contains invalid base64.") from err
    if len(decoded) > settings.max_inline_image_bytes:
        raise ToolError(
            f"decoded image is {len(decoded)} bytes, "
            f"exceeding the {settings.max_inline_image_bytes} byte limit."
        )


def _parse_expiry(url: str) -> str | None:
    """Parse the URL's Expires query param into an ISO-8601 UTC string, or None."""
    try:
        params = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        value = params.get("Expires")
        if value:
            stamp = datetime.datetime.fromtimestamp(int(value[0]), tz=datetime.UTC)
            return stamp.isoformat().replace("+00:00", "Z")
    except (ValueError, OverflowError, TypeError):
        return None
    return None


def _video_status_text(task: VideoTask, expires_at: str | None) -> str:
    """Describe the task state by status; the query itself always succeeded."""
    if task.status == "SUCCEEDED":
        ready = f"Video ready: {task.video_url}"
        if expires_at is not None:
            expiry = f"Expires at {expires_at} (~24h). Download it if you need to keep it."
        else:
            expiry = "Expires after ~24h. Download it if you need to keep it."
        return "\n".join([ready, expiry])
    if task.status in ("PENDING", "RUNNING"):
        return f"Still {task.status}. Check again in ~30s."
    if task.status == "FAILED":
        code = task.error_code or "no error code"
        message = task.error_message or "no error message"
        return f"Video generation failed: {code}: {message}"
    if task.status == "CANCELED":
        return "Video task was canceled."
    return "Unknown task id, or the task expired (task ids are valid for 24h)."


def _build_result(result: ImageResult, expires_at: str | None) -> CallToolResult:
    """Build a CallToolResult with structured content and markdown text."""
    structured = {
        "url": result.url,
        "model": result.model,
        "width": result.width,
        "height": result.height,
        "request_id": result.request_id,
        "expires_at": expires_at,
    }
    if result.width is not None and result.height is not None:
        dims = f", {result.width}x{result.height}"
    else:
        dims = ""
    if expires_at is not None:
        expiry = f"This URL expires at {expires_at} (~24h). Download it if you need to keep it."
    else:
        expiry = "This URL expires after ~24h. Download it if you need to keep it."
    text = "\n".join([f"![generated image]({result.url})", f"Model: {result.model}{dims}", expiry])
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=structured)


async def _attach_preview(
    result: CallToolResult, url: str, preview: bool, previewer: Previewer | None
) -> None:
    """Attach a downscaled JPEG preview after the markdown text, or note its absence.

    Only fetches when ``preview`` is true and a previewer exists. A None fetch
    result appends " (Preview unavailable.)" to the markdown's last line; a
    successful fetch appends the ImageContent after the TextContent.
    """
    if not preview or previewer is None:
        return
    img = await previewer.fetch(url)
    if img is not None:
        result.content.append(img)
    else:
        result.content[-1].text += " (Preview unavailable.)"


def register_image_tools(
    server: MCPServer,
    settings: Settings,
    client: DashScopeClient,
    previewer: Previewer | None = None,
) -> None:
    """Register the generate_image and edit_image tools on ``server``."""
    models_text = _allowed_models_text(settings)

    @server.tool(
        name="generate_image",
        title="Generate an image",
        description=(
            "Generate a new image from a text prompt using an Alibaba QwenCloud "
            "(DashScope) image model. " + models_text + " "
            "The result is an image URL that expires after ~24 hours."
        ),
        annotations=_IMAGE_TOOL_ANNOTATIONS,
        structured_output=True,
    )
    async def generate_image(
        ctx: Context,
        prompt: Annotated[
            str, Field(description="Text prompt describing the image.", min_length=1, max_length=4000)
        ],
        model: Annotated[str | None, Field(description="Image model name.", default=None)] = None,
        size: Annotated[
            str | None,
            Field(
                description=(
                    "Image size as WIDTH*HEIGHT, e.g. 1024*1024 (1:1), "
                    "1328*1328, 1664*928 (16:9), 928*1664 (9:16)."
                ),
                pattern=_SIZE_PATTERN,
                default=None,
            ),
        ] = None,
        negative_prompt: Annotated[
            str | None, Field(description="Prompt describing what to avoid.", max_length=1000, default=None)
        ] = None,
        seed: Annotated[
            int | None,
            Field(description="Seed for reproducible generation.", ge=0, le=2147483647, default=None),
        ] = None,
        preview: Annotated[
            bool,
            Field(
                description=(
                    "Attach a small downscaled JPEG preview so you can inspect the result. "
                    "Set false to save context."
                ),
                default=True,
            ),
        ] = True,
    ) -> CallToolResult:
        """Generate an image and return its URL, model, dimensions, and expiry."""
        api_key = _resolve_api_key(settings, ctx)
        resolved = _resolve_model(settings, model)
        try:
            result = await client.generate_image(
                api_key, model=resolved, prompt=prompt, size=size, negative_prompt=negative_prompt, seed=seed
            )
        except DashScopeError as err:
            raise ToolError(str(err)) from err
        url = result.url
        result = _build_result(result, _parse_expiry(url))
        await _attach_preview(result, url, preview, previewer)
        return result

    @server.tool(
        name="edit_image",
        title="Edit an image",
        description=(
            "Edit an existing image following an instruction using an Alibaba "
            "QwenCloud (DashScope) image model. The image must be an https:// URL "
            "or a data:image/(png|jpeg|jpg|webp);base64,<b64> data URI; the https "
            "URLs returned by previous generate_image and edit_image results are "
            "valid inputs. " + models_text + " "
            "The result is an image URL that expires after ~24 hours."
        ),
        annotations=_IMAGE_TOOL_ANNOTATIONS,
        structured_output=True,
    )
    async def edit_image(
        ctx: Context,
        image: Annotated[
            str, Field(description="Image to edit: an https:// URL or a base64 data URI.", min_length=1)
        ],
        instruction: Annotated[
            str, Field(description="Instruction describing the edit.", min_length=1, max_length=4000)
        ],
        model: Annotated[str | None, Field(description="Image model name.", default=None)] = None,
        size: Annotated[
            str | None,
            Field(description="Output size as WIDTH*HEIGHT.", pattern=_SIZE_PATTERN, default=None),
        ] = None,
        negative_prompt: Annotated[
            str | None, Field(description="Prompt describing what to avoid.", max_length=1000, default=None)
        ] = None,
        seed: Annotated[
            int | None,
            Field(description="Seed for reproducible generation.", ge=0, le=2147483647, default=None),
        ] = None,
        preview: Annotated[
            bool,
            Field(
                description=(
                    "Attach a small downscaled JPEG preview so you can inspect the result. "
                    "Set false to save context."
                ),
                default=True,
            ),
        ] = True,
    ) -> CallToolResult:
        """Edit an image and return its URL, model, dimensions, and expiry."""
        _validate_image_input(image, settings)
        api_key = _resolve_api_key(settings, ctx)
        resolved = _resolve_model(settings, model)
        try:
            result = await client.edit_image(
                api_key,
                model=resolved,
                image=image,
                instruction=instruction,
                size=size,
                negative_prompt=negative_prompt,
                seed=seed,
            )
        except DashScopeError as err:
            raise ToolError(str(err)) from err
        url = result.url
        result = _build_result(result, _parse_expiry(url))
        await _attach_preview(result, url, preview, previewer)
        return result


def register_video_tools(server: MCPServer, settings: Settings, client: DashScopeClient) -> None:
    """Register the submit_video and get_video_status tools on ``server``."""
    models_text = _video_models_text(settings)

    @server.tool(
        name="submit_video",
        title="Submit a video generation task",
        description=(
            "Submit an asynchronous video generation task using an Alibaba "
            "QwenCloud (DashScope) video model. This is async: it returns a "
            "task_id, and you must poll get_video_status with that task_id to "
            "get the result. Video generation costs significantly more credits "
            "than images. " + models_text + " "
            "Pass first_frame (an https:// URL or a base64 data URI) to do "
            "image-to-video; omit it for text-to-video. Resolution and duration "
            "are limited by the server config."
        ),
        annotations=_VIDEO_SUBMIT_ANNOTATIONS,
        structured_output=True,
    )
    async def submit_video(
        ctx: Context,
        prompt: Annotated[
            str, Field(description="Text prompt describing the video.", min_length=1, max_length=5000)
        ],
        model: Annotated[str | None, Field(description="Video model name.", default=None)] = None,
        first_frame: Annotated[
            str | None,
            Field(
                description=(
                    "First frame image: an https:// URL or a base64 data URI. "
                    "Presence switches the request to image-to-video."
                ),
                default=None,
            ),
        ] = None,
        resolution: Annotated[
            Literal["480P", "720P", "1080P"] | None,
            Field(description="Video resolution.", default=None),
        ] = None,
        ratio: Annotated[
            Literal["16:9", "9:16", "1:1", "4:3", "3:4"],
            Field(description="Aspect ratio for text-to-video.", default="16:9"),
        ] = "16:9",
        duration: Annotated[int, Field(description="Video duration in seconds.", ge=3, le=15, default=5)] = 5,
    ) -> CallToolResult:
        """Submit a video task and return its task_id, status, and settings."""
        if first_frame is not None:
            _validate_image_input(first_frame, settings)
        api_key = _resolve_api_key(settings, ctx)
        resolved_model = _resolve_video_model(settings, model, first_frame)
        resolved_resolution = _resolve_video_resolution(settings, resolution)
        resolved_duration = _resolve_video_duration(settings, duration)
        mode = "image-to-video" if first_frame is not None else "text-to-video"
        sent_ratio = None if first_frame is not None else ratio
        try:
            task = await client.submit_video(
                api_key,
                model=resolved_model,
                prompt=prompt,
                resolution=resolved_resolution,
                duration=resolved_duration,
                ratio=sent_ratio,
                first_frame=first_frame,
            )
        except DashScopeError as err:
            raise ToolError(str(err)) from err
        structured = {
            "task_id": task.task_id,
            "status": task.status,
            "model": resolved_model,
            "mode": mode,
            "resolution": resolved_resolution,
            "duration": resolved_duration,
            "ratio": sent_ratio,
        }
        text = (
            f"Video task {task.task_id} submitted ({task.status}). "
            "Generation usually takes 1-3 minutes; call get_video_status with "
            "this task_id in ~30-60s. Task ids are valid for 24h."
        )
        return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=structured)

    @server.tool(
        name="get_video_status",
        title="Get video task status",
        description=(
            "Query the status of an asynchronous video task by task_id. Use the "
            "task_id returned by submit_video. Read-only and idempotent. The "
            "task_id must match ^[A-Za-z0-9-]{1,128}$."
        ),
        annotations=_VIDEO_STATUS_ANNOTATIONS,
        structured_output=True,
    )
    async def get_video_status(
        ctx: Context,
        task_id: Annotated[str, Field(description="Video task id.", pattern=_TASK_ID_PATTERN)],
    ) -> CallToolResult:
        """Query a video task and return its status, URL, and expiry."""
        api_key = _resolve_api_key(settings, ctx)
        try:
            task = await client.get_task(api_key, task_id)
        except DashScopeError as err:
            raise ToolError(str(err)) from err
        expires_at = _parse_expiry(task.video_url) if task.video_url else None
        structured = {
            "task_id": task.task_id,
            "status": task.status,
            "model": task.model,
            "video_url": task.video_url,
            "expires_at": expires_at,
            "duration_seconds": task.duration_seconds,
            "error_code": task.error_code,
            "error_message": task.error_message,
        }
        text = _video_status_text(task, expires_at)
        return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=structured)


def register_vision_tools(server: MCPServer, settings: Settings, client: DashScopeClient) -> None:
    """Register the inspect_image tool on ``server``."""
    models_text = _vision_models_text(settings)

    @server.tool(
        name="inspect_image",
        title="Inspect an image with a vision model",
        description=(
            "Analyze an existing image with an Alibaba QwenCloud (DashScope) "
            "vision-language model and return a text analysis. The image must be "
            "an https:// URL or a data:image/(png|jpeg|jpg|webp);base64,<b64> data "
            "URI; the https URLs returned by previous generate_image and edit_image "
            "results are valid inputs. Use it to review or critique an image (for "
            "example a rendered screenshot: check details, defects, orientation, or "
            "answer questions about the content). Read-only: it returns text only "
            "and never generates or modifies images. " + models_text
        ),
        annotations=_VISION_TOOL_ANNOTATIONS,
        structured_output=True,
    )
    async def inspect_image(
        ctx: Context,
        image: Annotated[
            str, Field(description="Image to inspect: an https:// URL or a base64 data URI.", min_length=1)
        ],
        prompt: Annotated[
            str,
            Field(
                description=(
                    "Question or analysis instruction for the vision model, e.g. "
                    "'Check whether all fillets are present and the engraving is mirrored.'"
                ),
                min_length=1,
                max_length=4000,
            ),
        ],
        model: Annotated[str | None, Field(description="Vision model name.", default=None)] = None,
    ) -> CallToolResult:
        """Analyze an image and return the vision model's text analysis."""
        _validate_image_input(image, settings)
        api_key = _resolve_api_key(settings, ctx)
        resolved = _resolve_vision_model(settings, model)
        try:
            result = await client.analyze_image(api_key, model=resolved, image=image, prompt=prompt)
        except DashScopeError as err:
            raise ToolError(str(err)) from err
        structured = {
            "analysis": result.text,
            "model": result.model,
            "request_id": result.request_id,
        }
        text = "\n".join([f"Model: {result.model}", "", result.text])
        return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=structured)
