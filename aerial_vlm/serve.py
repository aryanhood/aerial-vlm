from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile

from aerial_vlm.tool import Analyzer, analyze_aerial_image


def _load_default_analyzer() -> Analyzer:
    from aerial_vlm.model import Qwen2VLAnalyzer

    return Qwen2VLAnalyzer()


def create_app(analyzer: Analyzer | None = None) -> FastAPI:
    """Create a minimal FastAPI server around aerial_vlm.tool.analyze_aerial_image."""
    app = FastAPI(title="AerialVLM Inference Service", version="0.1.0")
    cached_analyzer: Analyzer | None = analyzer

    def _get_analyzer() -> Analyzer:
        nonlocal cached_analyzer
        if cached_analyzer is None:
            cached_analyzer = _load_default_analyzer()
        return cached_analyzer

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/analyze")
    async def analyze(file: UploadFile = File(...)) -> dict[str, Any]:
        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

        suffix = Path(file.filename or "frame.jpg").suffix or ".jpg"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(payload)
                tmp_path = Path(tmp.name)
            res = analyze_aerial_image(tmp_path, _get_analyzer())
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        if not res["ok"]:
            raise HTTPException(status_code=422, detail=res["error"])
        return dict(res["result"])

    return app


app = create_app()
