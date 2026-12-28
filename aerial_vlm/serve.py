from __future__ import annotations

import hmac
import io
import os
import threading
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from aerial_vlm.schema import AerialCountOutput
from aerial_vlm.tool import Analyzer, analyze_aerial_image
from aerial_vlm.triage import (
    BatchTriageOutput,
    BatchTriageRequest,
    IndustrialTriageOutput,
    RefineryInspectionInput,
    SolarThermalTelemetry,
    SolarThermalTriageOutput,
    TargetCMMS,
    ZoneType,
    aggregate_batch,
    triage_counts,
    triage_refinery,
    triage_solar_thermal,
)

DEFAULT_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
DEFAULT_MAX_IMAGE_SIDE = 1024
DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_MAX_UPLOAD_MB = 15.0
DEFAULT_MAX_CONCURRENCY = 1
DEFAULT_INFERENCE_TIMEOUT_SECONDS = 30.0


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


def _env_float(name: str, *, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return float(value.strip())


def _max_upload_bytes() -> tuple[float, int]:
    raw = os.getenv("AERIAL_VLM_MAX_UPLOAD_MB")
    max_mb = DEFAULT_MAX_UPLOAD_MB if raw is None or not raw.strip() else float(raw.strip())
    if max_mb <= 0:
        raise ValueError("AERIAL_VLM_MAX_UPLOAD_MB must be positive.")
    return max_mb, max(1, int(max_mb * 1024 * 1024))


def _resolve_concurrency_settings(
    *,
    max_concurrency: int | None,
    inference_timeout_seconds: float | None,
) -> tuple[int, float]:
    resolved_concurrency = (
        _env_int("AERIAL_VLM_MAX_CONCURRENCY", default=DEFAULT_MAX_CONCURRENCY)
        if max_concurrency is None
        else max_concurrency
    )
    if resolved_concurrency <= 0:
        raise ValueError("AERIAL_VLM_MAX_CONCURRENCY must be positive.")

    resolved_timeout = (
        _env_float(
            "AERIAL_VLM_INFERENCE_TIMEOUT_SECONDS",
            default=DEFAULT_INFERENCE_TIMEOUT_SECONDS,
        )
        if inference_timeout_seconds is None
        else inference_timeout_seconds
    )
    if resolved_timeout < 0:
        raise ValueError("AERIAL_VLM_INFERENCE_TIMEOUT_SECONDS must be non-negative.")

    return resolved_concurrency, resolved_timeout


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


def _validate_image_bytes(payload: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(payload)) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupt image file.") from exc


def _resolve_triage_inputs(
    *,
    zone_type_query: ZoneType | None,
    zone_type_form: ZoneType | None,
    baseline_json_query: str | None,
    baseline_json_form: str | None,
) -> tuple[ZoneType, AerialCountOutput | None]:
    if (
        zone_type_query is not None
        and zone_type_form is not None
        and zone_type_query != zone_type_form
    ):
        raise HTTPException(
            status_code=400,
            detail="Conflicting zone_type values provided in query and form fields.",
        )
    resolved_zone: ZoneType = zone_type_form or zone_type_query or "restricted_perimeter"

    query_baseline = baseline_json_query.strip() if baseline_json_query is not None else ""
    form_baseline = baseline_json_form.strip() if baseline_json_form is not None else ""
    if query_baseline and form_baseline and query_baseline != form_baseline:
        raise HTTPException(
            status_code=400,
            detail="Conflicting baseline_json values provided in query and form fields.",
        )

    raw_baseline = form_baseline or query_baseline
    if not raw_baseline:
        return resolved_zone, None

    try:
        baseline = AerialCountOutput.model_validate_json(raw_baseline)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid baseline_json: {exc}") from exc

    return resolved_zone, baseline


def create_app(
    analyzer: Analyzer | None = None,
    *,
    max_concurrency: int | None = None,
    inference_timeout_seconds: float | None = None,
) -> FastAPI:
    """Create a production FastAPI server around aerial_vlm.tool.analyze_aerial_image."""
    app = FastAPI(title="AerialVLM Inference Service", version="0.1.0")
    cached_analyzer: Analyzer | None = analyzer
    analyzer_lock = threading.Lock()
    resolved_concurrency, resolved_timeout = _resolve_concurrency_settings(
        max_concurrency=max_concurrency,
        inference_timeout_seconds=inference_timeout_seconds,
    )
    inference_semaphore = threading.BoundedSemaphore(resolved_concurrency)

    def _get_analyzer() -> Analyzer:
        nonlocal cached_analyzer
        if cached_analyzer is None:
            with analyzer_lock:
                if cached_analyzer is None:
                    cached_analyzer = _load_default_analyzer()
        return cached_analyzer

    def _analyze_sync(payload: bytes) -> dict[str, Any]:
        rgb = _validate_image_bytes(payload)
        current_analyzer = _get_analyzer()

        acquired = inference_semaphore.acquire(timeout=resolved_timeout)
        if not acquired:
            raise HTTPException(
                status_code=503,
                detail="Inference service is busy; please retry shortly.",
                headers={"Retry-After": "1"},
            )
        try:
            return analyze_aerial_image(rgb, current_analyzer)
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Invalid or corrupt image file.") from exc
        finally:
            inference_semaphore.release()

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

    async def _run_image_analysis(file: UploadFile) -> AerialCountOutput:
        max_mb, max_bytes = _max_upload_bytes()
        payload = await file.read(max_bytes + 1)
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        if len(payload) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded image exceeds maximum size of {max_mb:g} MB.",
            )

        res = await run_in_threadpool(_analyze_sync, payload)

        if not res["ok"]:
            raise HTTPException(status_code=422, detail=res["error"])
        return AerialCountOutput.model_validate(res["result"])

    @app.post(
        "/v1/analyze",
        response_model=AerialCountOutput,
        dependencies=[Depends(_verify_api_key)],
    )
    async def analyze(file: Annotated[UploadFile, File(...)]) -> AerialCountOutput:
        return await _run_image_analysis(file)

    @app.post(
        "/v1/triage",
        response_model=IndustrialTriageOutput,
        dependencies=[Depends(_verify_api_key)],
    )
    async def triage(
        file: Annotated[UploadFile, File(...)],
        zone_type_query: Annotated[ZoneType | None, Query(alias="zone_type")] = None,
        zone_type_form: Annotated[ZoneType | None, Form(alias="zone_type")] = None,
        baseline_json_query: Annotated[str | None, Query(alias="baseline_json")] = None,
        baseline_json_form: Annotated[str | None, Form(alias="baseline_json")] = None,
    ) -> IndustrialTriageOutput:
        resolved_zone, baseline = _resolve_triage_inputs(
            zone_type_query=zone_type_query,
            zone_type_form=zone_type_form,
            baseline_json_query=baseline_json_query,
            baseline_json_form=baseline_json_form,
        )
        counts = await _run_image_analysis(file)
        return triage_counts(counts, zone_type=resolved_zone, baseline=baseline)

    @app.post(
        "/v1/triage/solar",
        response_model=SolarThermalTriageOutput,
        dependencies=[Depends(_verify_api_key)],
    )
    def triage_solar(
        payload: SolarThermalTelemetry,
        target_cmms: Annotated[TargetCMMS, Query()] = "SAP_PM",
    ) -> SolarThermalTriageOutput:
        return triage_solar_thermal(payload, target_cmms=target_cmms)

    @app.post(
        "/v1/triage/refinery",
        response_model=IndustrialTriageOutput,
        dependencies=[Depends(_verify_api_key)],
    )
    def triage_refinery_endpoint(
        payload: RefineryInspectionInput,
        target_cmms: Annotated[TargetCMMS, Query()] = "SERVICENOW",
    ) -> IndustrialTriageOutput:
        return triage_refinery(payload, target_cmms=target_cmms)

    @app.post(
        "/v1/triage/batch",
        response_model=BatchTriageOutput,
        dependencies=[Depends(_verify_api_key)],
    )
    def triage_batch(payload: BatchTriageRequest) -> BatchTriageOutput:
        return aggregate_batch(payload)

    return app


app = create_app()
