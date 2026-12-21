from __future__ import annotations

import pytest
from PIL import Image

from aerial_vlm.model import ModelConfig, build_messages, prepare_image
from aerial_vlm.schema import SYSTEM_PROMPT, USER_PROMPT


def test_model_config_defaults_and_overrides() -> None:
    default_cfg = ModelConfig()
    assert default_cfg.model_id == "Qwen/Qwen2-VL-2B-Instruct"
    assert default_cfg.adapter_path is None
    assert default_cfg.load_in_4bit is True
    assert default_cfg.resize_max_dim == 1024
    assert default_cfg.max_new_tokens == 128

    custom_cfg = ModelConfig(
        model_id="org/custom",
        adapter_path="/tmp/adapter",
        load_in_4bit=False,
        resize_max_dim=512,
        max_new_tokens=64,
    )
    assert custom_cfg.model_id == "org/custom"
    assert custom_cfg.adapter_path == "/tmp/adapter"
    assert custom_cfg.load_in_4bit is False
    assert custom_cfg.resize_max_dim == 512
    assert custom_cfg.max_new_tokens == 64


def test_prepare_image_converts_and_resizes_without_upscaling() -> None:
    large_rgba = Image.new("RGBA", (2000, 1000), color=(10, 20, 30, 255))
    resized = prepare_image(large_rgba, max_dim=1024)
    assert resized.mode == "RGB"
    assert resized.size == (1024, 512)

    small_gray = Image.new("L", (200, 100), color=128)
    kept = prepare_image(small_gray, max_dim=1024)
    assert kept.mode == "RGB"
    assert kept.size == (200, 100)

    with pytest.raises(ValueError, match="positive"):
        prepare_image(small_gray, max_dim=0)


def test_build_messages_contains_system_user_and_image_slot() -> None:
    messages = build_messages()
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == [{"type": "text", "text": SYSTEM_PROMPT}]
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == [
        {"type": "image"},
        {"type": "text", "text": USER_PROMPT},
    ]
