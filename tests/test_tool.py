from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, UnidentifiedImageError

from aerial_vlm.schema import AerialCountOutput, ParseError
from aerial_vlm.tool import TOOL_SPEC, analyze_aerial_image


class FakeAnalyzer:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def analyze(self, image: Image.Image) -> tuple[AerialCountOutput, str]:
        if self.fail:
            raise ParseError("Invalid JSON", raw_text="oops")
        out = AerialCountOutput(
            people_count=2,
            vehicle_count=5,
            two_wheeler_count=1,
            total_objects=8,
            lighting="bright",
        )
        return out, out.model_dump_json()


def test_analyze_aerial_image_tool(tmp_path: Path) -> None:
    assert TOOL_SPEC["function"]["name"] == "analyze_aerial_image"
    img_path = tmp_path / "frame.png"
    Image.new("RGB", (32, 32), color=(150, 150, 150)).save(img_path)

    res = analyze_aerial_image(img_path, FakeAnalyzer())
    assert res["ok"] is True
    assert res["result"]["total_objects"] == 8
    assert res["result"]["lighting"] == "bright"
    assert isinstance(res["latency_ms"], float)
    assert res["latency_ms"] >= 0.0

    err = analyze_aerial_image(img_path, FakeAnalyzer(fail=True))
    assert err["ok"] is False
    assert err["raw_text"] == "oops"
    assert isinstance(err["latency_ms"], float)
    assert err["latency_ms"] >= 0.0


def test_analyze_aerial_image_missing_and_corrupt_errors(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.jpg"
    with pytest.raises(FileNotFoundError, match="Image not found"):
        analyze_aerial_image(missing, FakeAnalyzer())

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not a real jpeg file")
    with pytest.raises(UnidentifiedImageError, match="Invalid or corrupt image file"):
        analyze_aerial_image(corrupt, FakeAnalyzer())


def test_analyze_aerial_image_in_memory_pil_skips_disk_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received_modes: list[str] = []

    class RecordingAnalyzer(FakeAnalyzer):
        def analyze(self, image: Image.Image) -> tuple[AerialCountOutput, str]:
            received_modes.append(image.mode)
            return super().analyze(image)

    def _forbid_open(*args: object, **kwargs: object) -> object:
        raise AssertionError("Image.open must not be called for in-memory PIL Images")

    monkeypatch.setattr(Image, "open", _forbid_open)

    rgb_img = Image.new("RGB", (32, 32), color=(100, 120, 140))
    res_rgb = analyze_aerial_image(rgb_img, RecordingAnalyzer())
    assert res_rgb["ok"] is True
    assert res_rgb["result"]["total_objects"] == 8

    rgba_img = Image.new("RGBA", (32, 32), color=(100, 120, 140, 255))
    res_rgba = analyze_aerial_image(rgba_img, RecordingAnalyzer())
    assert res_rgba["ok"] is True
    assert received_modes == ["RGB", "RGB"]

    err = analyze_aerial_image(rgb_img, FakeAnalyzer(fail=True))
    assert err["ok"] is False
    assert err["raw_text"] == "oops"
