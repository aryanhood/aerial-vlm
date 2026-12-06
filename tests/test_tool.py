from pathlib import Path

from PIL import Image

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


def test_analyze_aerial_image_tool(tmp_path: Path):
    assert TOOL_SPEC["function"]["name"] == "analyze_aerial_image"
    img_path = tmp_path / "frame.png"
    Image.new("RGB", (32, 32), color=(150, 150, 150)).save(img_path)

    res = analyze_aerial_image(img_path, FakeAnalyzer())
    assert res["ok"] is True
    assert res["result"]["total_objects"] == 8
    assert res["result"]["lighting"] == "bright"

    err = analyze_aerial_image(img_path, FakeAnalyzer(fail=True))
    assert err["ok"] is False
    assert err["raw_text"] == "oops"
