from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from aerial_vlm.schema import AerialCountOutput, ParseError
from aerial_vlm.serve import create_app


class _OkAnalyzer:
    def analyze(self, image: Image.Image) -> tuple[AerialCountOutput, str]:
        out = AerialCountOutput(
            people_count=3,
            vehicle_count=5,
            two_wheeler_count=1,
            total_objects=9,
            lighting="bright",
        )
        return out, out.model_dump_json()


class _BadJsonAnalyzer:
    def analyze(self, image: Image.Image) -> tuple[AerialCountOutput, str]:
        raise ParseError("Invalid JSON from model", "not json")


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_analyze_success() -> None:
    client = TestClient(create_app(analyzer=_OkAnalyzer()))
    assert client.get("/health").json() == {"status": "ok"}

    resp = client.post(
        "/v1/analyze",
        files={"file": ("frame.png", _png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "people_count": 3,
        "vehicle_count": 5,
        "two_wheeler_count": 1,
        "total_objects": 9,
        "lighting": "bright",
    }


def test_analyze_returns_422_on_parse_error_with_zero_repair() -> None:
    client = TestClient(create_app(analyzer=_BadJsonAnalyzer()))
    resp = client.post(
        "/v1/analyze",
        files={"file": ("frame.png", _png_bytes(), "image/png")},
    )
    assert resp.status_code == 422
