"""Tests for qwen_media_mcp.config."""

import pytest

from qwen_media_mcp.config import (
    ALLOWED_RESOLUTIONS,
    DEFAULT_BASE_URL,
    DEFAULT_IMAGE_MODEL,
    DEFAULT_IMAGE_MODELS,
    DEFAULT_MAX_VIDEO_RESOLUTION,
    DEFAULT_MAX_VIDEO_SECONDS,
    DEFAULT_PORT,
    DEFAULT_PREVIEW_MAX_PX,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_VIDEO_MODEL,
    DEFAULT_VIDEO_MODELS,
    DEFAULT_VISION_MODEL,
    DEFAULT_VISION_MODELS,
    load_settings,
    parse_models,
)


def test_defaults() -> None:
    settings = load_settings({})
    assert settings.base_url == DEFAULT_BASE_URL
    assert settings.api_key is None
    assert settings.image_models == DEFAULT_IMAGE_MODELS
    assert settings.default_image_model == DEFAULT_IMAGE_MODEL
    assert settings.video_models == DEFAULT_VIDEO_MODELS
    assert settings.default_video_model == DEFAULT_VIDEO_MODEL
    assert settings.vision_models == DEFAULT_VISION_MODELS
    assert settings.default_vision_model == DEFAULT_VISION_MODEL
    assert settings.max_video_seconds == DEFAULT_MAX_VIDEO_SECONDS
    assert settings.max_video_resolution == DEFAULT_MAX_VIDEO_RESOLUTION
    assert settings.max_inline_image_bytes == 8 * 1024 * 1024
    assert settings.preview_max_px == DEFAULT_PREVIEW_MAX_PX
    assert settings.request_timeout == DEFAULT_REQUEST_TIMEOUT
    assert settings.host == "0.0.0.0"
    assert settings.port == DEFAULT_PORT


def test_env_overrides() -> None:
    env = {
        "DASHSCOPE_BASE_URL": "https://example.com/api/",
        "DASHSCOPE_API_KEY": "sk-test",
        "IMAGE_MODELS": "qwen-image-3.0-pro,wan2.7-image",
        "DEFAULT_IMAGE_MODEL": "wan2.7-image",
        "VIDEO_MODELS": "happyhorse-1.1-i2v,happyhorse-1.1-t2v",
        "DEFAULT_VIDEO_MODEL": "happyhorse-1.1-i2v",
        "VISION_MODELS": "qwen3.8-max,qwen3.7-plus",
        "DEFAULT_VISION_MODEL": "qwen3.7-plus",
        "MAX_VIDEO_SECONDS": "20",
        "MAX_VIDEO_RESOLUTION": "1080P",
        "MAX_INLINE_IMAGE_BYTES": "1024",
        "PREVIEW_MAX_PX": "256",
        "REQUEST_TIMEOUT_SECONDS": "60.5",
        "HOST": "127.0.0.1",
        "PORT": "9000",
    }
    settings = load_settings(env)
    assert settings.base_url == "https://example.com/api"  # trailing "/" stripped
    assert settings.api_key == "sk-test"
    assert settings.image_models == ("qwen-image-3.0-pro", "wan2.7-image")
    assert settings.default_image_model == "wan2.7-image"
    assert settings.video_models == ("happyhorse-1.1-i2v", "happyhorse-1.1-t2v")
    assert settings.default_video_model == "happyhorse-1.1-i2v"
    assert settings.vision_models == ("qwen3.8-max", "qwen3.7-plus")
    assert settings.default_vision_model == "qwen3.7-plus"
    assert settings.max_video_seconds == 20
    assert settings.max_video_resolution == "1080P"
    assert settings.max_inline_image_bytes == 1024
    assert settings.preview_max_px == 256
    assert settings.request_timeout == 60.5
    assert settings.host == "127.0.0.1"
    assert settings.port == 9000


def test_comma_list_parsing() -> None:
    assert parse_models("a,b,c") == ("a", "b", "c")
    assert parse_models(" a , b ") == ("a", "b")  # whitespace stripped
    assert parse_models("") == ()
    assert parse_models("x,") == ("x",)  # trailing comma, empty tail dropped


def test_empty_api_key_is_none() -> None:
    assert load_settings({"DASHSCOPE_API_KEY": ""}).api_key is None
    assert load_settings({"DASHSCOPE_API_KEY": "   "}).api_key is None
    assert load_settings({"DASHSCOPE_API_KEY": "sk-abc"}).api_key == "sk-abc"


def test_invalid_default_image_model_raises() -> None:
    with pytest.raises(ValueError, match="DEFAULT_IMAGE_MODEL"):
        load_settings({"DEFAULT_IMAGE_MODEL": "grok-image"})


def test_invalid_default_video_model_raises() -> None:
    with pytest.raises(ValueError, match="DEFAULT_VIDEO_MODEL"):
        load_settings({"DEFAULT_VIDEO_MODEL": "grok-video"})


def test_invalid_default_vision_model_raises() -> None:
    with pytest.raises(ValueError, match="DEFAULT_VISION_MODEL"):
        load_settings({"DEFAULT_VISION_MODEL": "grok-vision"})


def test_valid_resolutions() -> None:
    for resolution in ALLOWED_RESOLUTIONS:
        settings = load_settings({"MAX_VIDEO_RESOLUTION": resolution})
        assert settings.max_video_resolution == resolution


def test_invalid_resolution_raises() -> None:
    with pytest.raises(ValueError, match="MAX_VIDEO_RESOLUTION"):
        load_settings({"MAX_VIDEO_RESOLUTION": "600P"})


def test_non_positive_ints_raise() -> None:
    with pytest.raises(ValueError, match="MAX_VIDEO_SECONDS"):
        load_settings({"MAX_VIDEO_SECONDS": "0"})
    with pytest.raises(ValueError, match="MAX_INLINE_IMAGE_BYTES"):
        load_settings({"MAX_INLINE_IMAGE_BYTES": "-1"})
    with pytest.raises(ValueError, match="PREVIEW_MAX_PX"):
        load_settings({"PREVIEW_MAX_PX": "-5"})
    with pytest.raises(ValueError, match="PORT"):
        load_settings({"PORT": "-1"})


def test_default_models_are_configured_list_members() -> None:
    settings = load_settings({})
    assert settings.default_image_model in settings.image_models
    assert settings.default_video_model in settings.video_models
    assert settings.default_vision_model in settings.vision_models


def test_configurable_allowlist_accepts_custom_model() -> None:
    # The env-configured IMAGE_MODELS/VIDEO_MODELS lists ARE the allowlists, so a
    # custom model that is a member of its configured list is accepted.
    settings = load_settings({"IMAGE_MODELS": "foo", "DEFAULT_IMAGE_MODEL": "foo"})
    assert settings.image_models == ("foo",)
    assert settings.default_image_model == "foo"

    settings = load_settings({"VIDEO_MODELS": "bar", "DEFAULT_VIDEO_MODEL": "bar"})
    assert settings.video_models == ("bar",)
    assert settings.default_video_model == "bar"

    settings = load_settings({"VISION_MODELS": "baz", "DEFAULT_VISION_MODEL": "baz"})
    assert settings.vision_models == ("baz",)
    assert settings.default_vision_model == "baz"


def test_empty_model_list_raises() -> None:
    with pytest.raises(ValueError, match="IMAGE_MODELS"):
        load_settings({"IMAGE_MODELS": " , "})
    with pytest.raises(ValueError, match="VIDEO_MODELS"):
        load_settings({"VIDEO_MODELS": " , "})
    with pytest.raises(ValueError, match="VISION_MODELS"):
        load_settings({"VISION_MODELS": " , "})


def test_non_numeric_int_raises_helpful_error() -> None:
    with pytest.raises(ValueError, match="MAX_VIDEO_SECONDS must be an integer, got 'abc'"):
        load_settings({"MAX_VIDEO_SECONDS": "abc"})


def test_non_numeric_float_raises_helpful_error() -> None:
    with pytest.raises(ValueError, match="REQUEST_TIMEOUT_SECONDS must be a number, got 'abc'"):
        load_settings({"REQUEST_TIMEOUT_SECONDS": "abc"})


def test_repr_hides_api_key() -> None:
    with_key = load_settings({"DASHSCOPE_API_KEY": "sk-secret-123"})
    repr_with_key = repr(with_key)
    assert "sk-secret-123" not in repr_with_key
    assert "api_key=<set>" in repr_with_key

    without_key = load_settings({})
    repr_without_key = repr(without_key)
    assert "api_key=None" in repr_without_key
