from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Protocol

from PIL import Image, UnidentifiedImageError

from aerial_vlm.schema import AerialCountOutput, ParseError

TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "analyze_aerial_image",
        "description": (
            "Analyze an aerial drone image and return JSON counts for people, vehicles, "
            "two-wheelers, total objects, and lighting."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "image_path": {
                    "type": "string",
                    "description": "Path to the aerial image file.",
                }
            },
            "required": ["image_path"],
        },
    },
}


class Analyzer(Protocol):
    def analyze(self, image: Image.Image) -> tuple[AerialCountOutput, str]: ...


def analyze_aerial_image(
    image_path: str | Path | Image.Image,
    analyzer: Analyzer,
) -> dict[str, Any]:
    """Agent-tool wrapper: image path or PIL Image -> validated JSON dict (no silent JSON repair)."""
    t0 = time.perf_counter()
    if isinstance(image_path, Image.Image):
        rgb = image_path if image_path.mode == "RGB" else image_path.convert("RGB")
    else:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        try:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise UnidentifiedImageError(f"Invalid or corrupt image file: {path}") from exc

    try:
        output, raw_text = analyzer.analyze(rgb)
    except ParseError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "raw_text": exc.raw_text,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    return {
        "ok": True,
        "result": output.model_dump(),
        "raw_text": raw_text,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
