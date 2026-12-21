from __future__ import annotations

import hmac
import io
import os
import tempfile
import threading
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError

from aerial_vlm.schema import AerialCountOutput
from aerial_vlm.tool import Analyzer, analyze_aerial_image

DEFAULT_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
DEFAULT_MAX_IMAGE_SIDE = 1024
DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_MAX_UPLOAD_MB = 15.0


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    stripped = value.strip()
    return stripped or default


def _env_optional_str(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _env_bool(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes"}


def _env_int(name: str, *, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _max_upload_bytes() -> tuple[float, int]:
    raw = os.getenv("AERIAL_VLM_MAX_UPLOAD_MB")
    max_mb = DEFAULT_MAX_UPLOAD_MB if raw is None or not raw.strip() else float(raw.strip())
    if max_mb <= 0:
        raise ValueError("AERIAL_VLM_MAX_UPLOAD_MB must be positive.")
    return max_mb, max(1, int(max_mb * 1024 * 1024))


def _load_default_analyzer() -> Analyzer:
    from aerial_vlm.model import AerialVLM, ModelConfig

    config = ModelConfig(
        model_id=_env_str("AERIAL_VLM_MODEL_ID", DEFAULT_MODEL_ID),
        adapter_path=_env_optional_str("AERIAL_VLM_ADAPTER_PATH"),
        load_in_4bit=_env_bool("AERIAL_VLM_LOAD_IN_4BIT", default=True),
        resize_max_dim=_env_int("AERIAL_VLM_MAX_IMAGE_SIDE", default=DEFAULT_MAX_IMAGE_SIDE),
        max_new_tokens=_env_int("AERIAL_VLM_MAX_NEW_TOKENS", default=DEFAULT_MAX_NEW_TOKENS),
    )
    return AerialVLM(config)


def _verify_api_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    expected = _env_optional_str("AERIAL_VLM_API_KEY")
    if expected is None:
        return

    provided = x_api_key.strip() if x_api_key else None
    if not provided and authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            provided = token.strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def _validate_image_bytes(payload: bytes) -> None:
    try:
        with Image.open(io.BytesIO(payload)) as img:
            img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupt image file.") from exc


def create_app(analyzer: Analyzer | None = None) -> FastAPI:
    """Create a production FastAPI server around aerial_vlm.tool.analyze_aerial_image."""
    app = FastAPI(title="AerialVLM Inference Service", version="0.1.0")
    cached_analyzer: Analyzer | None = analyzer
    analyzer_lock = threading.Lock()

    def _get_analyzer() -> Analyzer:
        nonlocal cached_analyzer
        if cached_analyzer is None:
            with analyzer_lock:
                if cached_analyzer is None:
                    cached_analyzer = _load_default_analyzer()
        return cached_analyzer

    def _analyze_sync(payload: bytes, suffix: str) -> dict[str, Any]:
        _validate_image_bytes(payload)
        current_analyzer = _get_analyzer()

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(payload)
                tmp_path = Path(tmp.name)
            try:
                return analyze_aerial_image(tmp_path, current_analyzer)
            except (UnidentifiedImageError, OSError) as exc:
                raise HTTPException(
                    status_code=400, detail="Invalid or corrupt image file."
                ) from exc
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    @app.get("/health")
    def health() -> dict[str, Any]:
        cfg = getattr(cached_analyzer, "config", None)
        model_id = (
            cfg.model_id
            if cfg is not None and hasattr(cfg, "model_id")
            else _env_str("AERIAL_VLM_MODEL_ID", DEFAULT_MODEL_ID)
        )
        adapter_configured = (
            bool(cfg.adapter_path)
            if cfg is not None and hasattr(cfg, "adapter_path")
            else _env_optional_str("AERIAL_VLM_ADAPTER_PATH") is not None
        )
        return {
            "status": "ok",
            "model_loaded": cached_analyzer is not None,
            "model_id": model_id,
            "adapter_configured": adapter_configured,
        }

    @app.post(
        "/v1/analyze",
        response_model=AerialCountOutput,
        dependencies=[Depends(_verify_api_key)],
    )
    async def analyze(file: Annotated[UploadFile, File(...)]) -> AerialCountOutput:
        max_mb, max_bytes = _max_upload_bytes()
        payload = await file.read(max_bytes + 1)
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        if len(payload) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded image exceeds maximum size of {max_mb:g} MB.",
            )

        suffix = Path(file.filename or "frame.jpg").suffix or ".jpg"
        res = await run_in_threadpool(_analyze_sync, payload, suffix)

        if not res["ok"]:
            raise HTTPException(status_code=422, detail=res["error"])
        return AerialCountOutput.model_validate(res["result"])

    return app


app = create_app()
