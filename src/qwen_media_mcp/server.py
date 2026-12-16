"""MCP server exposing QwenCloud (DashScope) image and video generation tools."""

from __future__ import annotations

import logging
import os

import starlette.applications
import starlette.requests
import starlette.responses
import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations

from .config import ALLOWED_RESOLUTIONS, Settings, load_settings
from .dashscope import DashScopeClient
from .preview import Previewer
from .tools import register_image_tools, register_video_tools, register_vision_tools

logger = logging.getLogger(__name__)

INSTRUCTIONS = (
    "This server generates images and videos with Alibaba QwenCloud (DashScope) models. "
    "Use generate_image to create images from text prompts and edit_image to edit "
    "existing images (https URLs or base64 data URIs). Use inspect_image to analyze an "
    "existing image with a vision-language model and get a text critique or answer back "
    "(read-only; useful for self-reviewing generated or rendered images). Use submit_video "
    "to start an async video generation task, then poll get_video_status with the returned "
    "task_id until the video is ready (generation usually takes 1-3 minutes). Use "
    "list_models to discover the available image, video, and vision models and their limits. "
    "Generated images and videos are returned as URLs that expire after ~24 hours, "
    "so download them if you need to keep them."
)

_RESOLUTION_ORDER = {"480P": 0, "720P": 1, "1080P": 2}


def create_server(
    settings: Settings,
    client: DashScopeClient | None = None,
    previewer: Previewer | None = None,
) -> MCPServer:
    """Build an MCPServer configured from ``settings`` and register its tools."""
    server = MCPServer(name="qwen-media", instructions=INSTRUCTIONS)

    @server.tool(
        name="list_models",
        title="List available media models",
        description=(
            "List the image, video, and vision models this server can use, together with "
            "their defaults and generation limits. Read-only; takes no arguments."
        ),
        annotations=ToolAnnotations(read_only_hint=True),
        structured_output=True,
    )
    def list_models() -> dict[str, object]:
        """Return the configured image, video, and vision model lists, defaults, and limits.

        The result is a structured dictionary with three keys:

        - ``image``: ``models`` (list of configured image model names), ``default``
          (the default image model), and ``sizes_hint`` describing how to specify
          image size as ``WIDTH*HEIGHT`` (e.g. ``1024*1024``).
        - ``video``: ``models`` (list of configured video model names), ``default``
          (the default video model), ``max_seconds`` (the maximum video length),
          ``max_resolution`` (the maximum resolution), ``resolutions`` (the allowed
          resolutions up to and including ``max_resolution``), and ``ratios`` (the
          supported aspect ratios).
        - ``vision``: ``models`` (list of configured vision model names for
          inspect_image) and ``default`` (the default vision model).
        """
        max_rank = _RESOLUTION_ORDER[settings.max_video_resolution]
        resolutions = [r for r in ALLOWED_RESOLUTIONS if _RESOLUTION_ORDER[r] <= max_rank]
        return {
            "image": {
                "models": list(settings.image_models),
                "default": settings.default_image_model,
                "sizes_hint": "WIDTH*HEIGHT, e.g. 1024*1024",
            },
            "video": {
                "models": list(settings.video_models),
                "default": settings.default_video_model,
                "max_seconds": settings.max_video_seconds,
                "max_resolution": settings.max_video_resolution,
                "resolutions": resolutions,
                "ratios": ["16:9", "9:16", "1:1", "4:3", "3:4"],
            },
            "vision": {
                "models": list(settings.vision_models),
                "default": settings.default_vision_model,
            },
        }

    @server.custom_route("/healthz", methods=["GET"])
    async def healthz(request: starlette.requests.Request) -> starlette.responses.Response:
        """Return a JSON health check payload with HTTP status 200."""
        return starlette.responses.JSONResponse({"status": "ok"})

    register_image_tools(
        server,
        settings,
        client if client is not None else DashScopeClient(settings),
        previewer if previewer is not None else Previewer(settings),
    )

    register_video_tools(
        server,
        settings,
        client if client is not None else DashScopeClient(settings),
    )

    register_vision_tools(
        server,
        settings,
        client if client is not None else DashScopeClient(settings),
    )

    return server


def create_app(
    settings: Settings,
    client: DashScopeClient | None = None,
    previewer: Previewer | None = None,
) -> starlette.applications.Starlette:
    """Return the Starlette ASGI app serving the streamable-HTTP MCP endpoint."""
    server = create_server(settings, client, previewer)
    return server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        host=settings.host,
    )


def main() -> None:
    """Load settings and run the MCP server over HTTP with uvicorn."""
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = load_settings()
    logger.info(
        "Starting qwen-media MCP server: base_url=%s host=%s port=%d "
        "image_models=%s video_models=%s vision_models=%s api_key=%s",
        settings.base_url,
        settings.host,
        settings.port,
        settings.image_models,
        settings.video_models,
        settings.vision_models,
        "<set>" if settings.api_key is not None else "None",
    )
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
