"""Image tools (generate_image, edit_image) for the qwen-media MCP server."""

from __future__ import annotations

import base64
import datetime
import re
import urllib.parse
from typing import Annotated

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from .config import Settings
from .dashscope import DashScopeClient, DashScopeError, ImageResult, resolve_api_key
from .preview import Previewer

_SIZE_PATTERN = r"^\d{3,4}\*\d{3,4}$"
_IMAGE_TOOL_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=True,
)


def _allowed_models_text(settings: Settings) -> str:
    """Describe the configured image models, marking the default."""
    models = ", ".join(settings.image_models)
    return f"Allowed models: {models}. Default model: {settings.default_image_model}."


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


def _validate_edit_image(image: str, settings: Settings) -> None:
    """Validate the edit_image input; raise ToolError on anything unusable."""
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
        _validate_edit_image(image, settings)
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
