from __future__ import annotations

import io
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import aerial_vlm.model as model_mod
from aerial_vlm.model import ModelConfig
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


def _png_bytes(size: tuple[int, int] = (32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(120, 140, 160)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_analyze_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    monkeypatch.delenv("AERIAL_VLM_MODEL_ID", raising=False)
    monkeypatch.delenv("AERIAL_VLM_ADAPTER_PATH", raising=False)

    client = TestClient(create_app(analyzer=_OkAnalyzer()))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_id": "Qwen/Qwen2-VL-2B-Instruct",
        "adapter_configured": False,
    }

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


def test_default_analyzer_env_wiring_and_lazy_singleton(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    monkeypatch.setenv("AERIAL_VLM_MODEL_ID", "org/custom-qwen2-vl")
    monkeypatch.setenv("AERIAL_VLM_ADAPTER_PATH", "/models/lora-adapter")
    monkeypatch.setenv("AERIAL_VLM_LOAD_IN_4BIT", "false")
    monkeypatch.setenv("AERIAL_VLM_MAX_IMAGE_SIDE", "768")
    monkeypatch.setenv("AERIAL_VLM_MAX_NEW_TOKENS", "64")

    captured_configs: list[ModelConfig] = []

    class _FakeAerialVLM:
        def __init__(self, config: ModelConfig | None = None) -> None:
            self.config = config or ModelConfig()
            captured_configs.append(self.config)

        def analyze(self, image: Image.Image) -> tuple[AerialCountOutput, str]:
            return _OkAnalyzer().analyze(image)

    monkeypatch.setattr(model_mod, "AerialVLM", _FakeAerialVLM)

    client = TestClient(create_app())

    before = client.get("/health").json()
    assert before == {
        "status": "ok",
        "model_loaded": False,
        "model_id": "org/custom-qwen2-vl",
        "adapter_configured": True,
    }

    for _ in range(2):
        resp = client.post(
            "/v1/analyze",
            files={"file": ("frame.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 200

    assert len(captured_configs) == 1
    cfg = captured_configs[0]
    assert cfg.model_id == "org/custom-qwen2-vl"
    assert cfg.adapter_path == "/models/lora-adapter"
    assert cfg.load_in_4bit is False
    assert cfg.resize_max_dim == 768
    assert cfg.max_new_tokens == 64

    after = client.get("/health").json()
    assert after == {
        "status": "ok",
        "model_loaded": True,
        "model_id": "org/custom-qwen2-vl",
        "adapter_configured": True,
    }


def test_analyze_returns_422_on_parse_error_with_zero_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    client = TestClient(create_app(analyzer=_BadJsonAnalyzer()))
    resp = client.post(
        "/v1/analyze",
        files={"file": ("frame.png", _png_bytes(), "image/png")},
    )
    assert resp.status_code == 422


def test_analyze_rejects_empty_corrupt_and_oversized_uploads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    client = TestClient(create_app(analyzer=_OkAnalyzer()))

    empty_resp = client.post(
        "/v1/analyze",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_resp.status_code == 400
    assert "empty" in empty_resp.json()["detail"].lower()

    corrupt_resp = client.post(
        "/v1/analyze",
        files={"file": ("broken.jpg", b"not-a-valid-image", "image/jpeg")},
    )
    assert corrupt_resp.status_code == 400
    assert corrupt_resp.json()["detail"] == "Invalid or corrupt image file."

    monkeypatch.setenv("AERIAL_VLM_MAX_UPLOAD_MB", "0.0001")
    oversized_resp = client.post(
        "/v1/analyze",
        files={"file": ("big.png", b"x" * 2048, "image/png")},
    )
    assert oversized_resp.status_code == 413


def test_optional_api_key_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AERIAL_VLM_API_KEY", "secret-skycrew-token")
    client = TestClient(create_app(analyzer=_OkAnalyzer()))

    # /health stays accessible without auth for container probes.
    assert client.get("/health").status_code == 200

    payload: dict[str, Any] = {"file": ("frame.png", _png_bytes(), "image/png")}

    no_key = client.post("/v1/analyze", files=payload)
    assert no_key.status_code == 401

    wrong_key = client.post("/v1/analyze", files=payload, headers={"X-API-Key": "wrong"})
    assert wrong_key.status_code == 401

    x_api_key_ok = client.post(
        "/v1/analyze",
        files=payload,
        headers={"X-API-Key": "secret-skycrew-token"},
    )
    assert x_api_key_ok.status_code == 200

    bearer_ok = client.post(
        "/v1/analyze",
        files=payload,
        headers={"Authorization": "Bearer secret-skycrew-token"},
    )
    assert bearer_ok.status_code == 200


class _CountingAnalyzer:
    def __init__(self, output: AerialCountOutput) -> None:
        self.output = output
        self.calls = 0

    def analyze(self, image: Image.Image) -> tuple[AerialCountOutput, str]:
        self.calls += 1
        return self.output, self.output.model_dump_json()


def test_triage_end_to_end_with_zone_and_baseline_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    app = create_app(analyzer=_OkAnalyzer())
    client = TestClient(app)

    # OpenAPI schema includes both endpoints cleanly.
    openapi = app.openapi()
    assert "/v1/analyze" in openapi["paths"]
    assert "/v1/triage" in openapi["paths"]

    # Default zone is restricted_perimeter -> 3 people triggers CRITICAL / DISPATCH_SECURITY.
    baseline = AerialCountOutput(
        people_count=1,
        vehicle_count=4,
        two_wheeler_count=1,
        total_objects=6,
        lighting="bright",
    )
    resp = client.post(
        "/v1/triage",
        files={"file": ("patrol.png", _png_bytes(), "image/png")},
        data={"baseline_json": baseline.model_dump_json()},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["severity"] == "CRITICAL"
    assert body["operator_action"] == "DISPATCH_SECURITY"
    assert body["counts"] == {
        "people_count": 3,
        "vehicle_count": 5,
        "two_wheeler_count": 1,
        "total_objects": 9,
        "lighting": "bright",
    }
    assert body["change_summary"] == "+2 people and +1 vehicle compared to previous patrol."
    categories = [f["category"] for f in body["findings"]]
    assert "perimeter_intrusion" in categories
    assert "site_change" in categories
    assert body["limitations_note"]

    # Query-param zone_type=general_yard with same baseline -> ADVISORY only via site_change.
    query_resp = client.post(
        "/v1/triage",
        params={"zone_type": "general_yard", "baseline_json": baseline.model_dump_json()},
        files={"file": ("patrol.png", _png_bytes(), "image/png")},
    )
    assert query_resp.status_code == 200
    query_body = query_resp.json()
    assert query_body["severity"] == "ADVISORY"
    assert query_body["operator_action"] == "VERIFY_FEED"
    assert [f["category"] for f in query_body["findings"]] == ["site_change"]

    # Clear patrol in general_yard without baseline -> CLEAR / LOG_ONLY.
    clear_resp = client.post(
        "/v1/triage",
        params={"zone_type": "general_yard"},
        files={"file": ("patrol.png", _png_bytes(), "image/png")},
    )
    assert clear_resp.status_code == 200
    assert clear_resp.json()["severity"] == "CLEAR"
    assert clear_resp.json()["operator_action"] == "LOG_ONLY"


def test_triage_validation_errors_corrupt_image_and_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    analyzer = _CountingAnalyzer(
        AerialCountOutput(
            people_count=0,
            vehicle_count=0,
            two_wheeler_count=0,
            total_objects=0,
            lighting="bright",
        )
    )
    client = TestClient(create_app(analyzer=analyzer))

    invalid_zone_query = client.post(
        "/v1/triage",
        params={"zone_type": "not_a_zone"},
        files={"file": ("frame.png", _png_bytes(), "image/png")},
    )
    assert invalid_zone_query.status_code == 422

    invalid_zone_form = client.post(
        "/v1/triage",
        data={"zone_type": "not_a_zone"},
        files={"file": ("frame.png", _png_bytes(), "image/png")},
    )
    assert invalid_zone_form.status_code == 422

    bad_baseline = client.post(
        "/v1/triage",
        data={"baseline_json": '{"people_count": -1}'},
        files={"file": ("frame.png", _png_bytes(), "image/png")},
    )
    assert bad_baseline.status_code == 422

    conflict_zone = client.post(
        "/v1/triage",
        params={"zone_type": "tank_farm"},
        data={"zone_type": "gate_access"},
        files={"file": ("frame.png", _png_bytes(), "image/png")},
    )
    assert conflict_zone.status_code == 400
    # None of the failed parameter checks should invoke model inference.
    assert analyzer.calls == 0

    empty = client.post(
        "/v1/triage",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty.status_code == 400
    assert "empty" in empty.json()["detail"].lower()

    corrupt = client.post(
        "/v1/triage",
        files={"file": ("broken.jpg", b"not-a-valid-image", "image/jpeg")},
    )
    assert corrupt.status_code == 400
    assert corrupt.json()["detail"] == "Invalid or corrupt image file."

    monkeypatch.setenv("AERIAL_VLM_MAX_UPLOAD_MB", "0.0001")
    oversized = client.post(
        "/v1/triage",
        files={"file": ("big.png", b"x" * 2048, "image/png")},
    )
    assert oversized.status_code == 413

    monkeypatch.delenv("AERIAL_VLM_MAX_UPLOAD_MB", raising=False)
    bad_json_client = TestClient(create_app(analyzer=_BadJsonAnalyzer()))
    parse_err = bad_json_client.post(
        "/v1/triage",
        files={"file": ("frame.png", _png_bytes(), "image/png")},
    )
    assert parse_err.status_code == 422


def test_triage_api_key_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AERIAL_VLM_API_KEY", "secret-skycrew-token")
    client = TestClient(create_app(analyzer=_OkAnalyzer()))
    payload: dict[str, Any] = {"file": ("frame.png", _png_bytes(), "image/png")}

    assert client.post("/v1/triage", files=payload).status_code == 401
    assert (
        client.post("/v1/triage", files=payload, headers={"X-API-Key": "wrong"}).status_code == 401
    )
    assert (
        client.post(
            "/v1/triage",
            files=payload,
            headers={"X-API-Key": "secret-skycrew-token"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/v1/triage",
            files=payload,
            headers={"Authorization": "Bearer secret-skycrew-token"},
        ).status_code
        == 200
    )


def test_v2_solar_and_refinery_endpoints_and_openapi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    app = create_app()
    client = TestClient(app)

    openapi = app.openapi()
    assert "/v1/triage/solar" in openapi["paths"]
    assert "/v1/triage/refinery" in openapi["paths"]
    assert "/v1/triage/batch" in openapi["paths"]

    solar_resp = client.post(
        "/v1/triage/solar",
        params={"target_cmms": "MAXIMO"},
        json={
            "asset_id": "BLOCK-B04-STR-12",
            "max_cell_temp_c": 73.0,
            "baseline_module_temp_c": 50.0,
            "irradiance_wm2": 790.0,
            "frame_id": "wp-12",
        },
    )
    assert solar_resp.status_code == 200
    solar_body = solar_resp.json()
    assert solar_body["standard"] == "IEC TS 62446-3"
    assert solar_body["compliance_valid"] is True
    assert solar_body["fault_class"] == "BYPASS_DIODE_FAULT"
    assert solar_body["severity"] == "CRITICAL"
    assert solar_body["work_order"]["iec_class"] == "IEC-62446-3-Class-3"
    assert solar_body["work_order"]["target_cmms"] == "MAXIMO"

    # Non-compliant irradiance (< 600 W/m2)
    low_irr_resp = client.post(
        "/v1/triage/solar",
        json={
            "asset_id": "BLOCK-B04-STR-13",
            "max_cell_temp_c": 62.0,
            "baseline_module_temp_c": 49.0,
            "irradiance_wm2": 420.0,
        },
    )
    assert low_irr_resp.status_code == 200
    assert low_irr_resp.json()["compliance_valid"] is False
    assert low_irr_resp.json()["fault_class"] == "HOT_CELL"

    refinery_resp = client.post(
        "/v1/triage/refinery",
        json={
            "asset_id": "FLARE-STACK-02",
            "flare_temp_c": 505.0,
            "flare_baseline_c": 380.0,
            "containment_sheen_detected": True,
            "perimeter_people_count": 1,
        },
    )
    assert refinery_resp.status_code == 200
    ref_body = refinery_resp.json()
    assert ref_body["severity"] == "CRITICAL"
    assert ref_body["operator_action"] == "ISOLATE_AND_DISPATCH_CREW"
    assert ref_body["work_order"]["priority"] == "URGENT"
    assert ref_body["work_order"]["target_cmms"] == "SERVICENOW"

    # Extra unknown fields rejected strictly (422)
    bad_solar = client.post(
        "/v1/triage/solar",
        json={
            "asset_id": "A1",
            "max_cell_temp_c": 55.0,
            "baseline_module_temp_c": 50.0,
            "unexpected": 123,
        },
    )
    assert bad_solar.status_code == 422


def test_v2_batch_triage_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    client = TestClient(create_app())

    solar_frames = [
        {
            "asset_id": "BLOCK-B04-STR-12",
            "max_cell_temp_c": 72.0,
            "baseline_module_temp_c": 50.0,
            "irradiance_wm2": 780.0,
            "frame_id": f"wp-{i}",
        }
        for i in range(4)
    ] + [
        {
            "asset_id": "BLOCK-B04-STR-14",
            "max_cell_temp_c": 51.0,
            "baseline_module_temp_c": 48.0,
            "irradiance_wm2": 510.0,
            "frame_id": "wp-low-irr",
        }
    ]

    resp = client.post(
        "/v1/triage/batch",
        json={"solar_frames": solar_frames, "target_cmms": "SAP_PM"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_frames"] == 5
    assert body["valid_compliance_frames"] == 4
    assert body["critical_count"] == 4
    assert body["clear_count"] == 1
    assert body["overall_severity"] == "CRITICAL"
    assert len(body["deduplicated_work_orders"]) == 1
    assert body["deduplicated_work_orders"][0]["asset_tag"] == "BLOCK-B04-STR-12"
    assert body["deduplicated_work_orders"][0]["defect_code"] == "BYPASS_DIODE_FAULT"

    empty_batch = client.post("/v1/triage/batch", json={})
    assert empty_batch.status_code == 422


def test_v2_batch_triage_security_and_refinery_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    client = TestClient(create_app())

    resp = client.post(
        "/v1/triage/batch",
        json={
            "security_frames": [
                {
                    "asset_id": "PERIMETER-WEST",
                    "zone_type": "restricted_perimeter",
                    "counts": {
                        "people_count": 2,
                        "vehicle_count": 0,
                        "two_wheeler_count": 0,
                        "total_objects": 2,
                        "lighting": "bright",
                    },
                },
                {
                    "asset_id": "PERIMETER-WEST",
                    "zone_type": "restricted_perimeter",
                    "counts": {
                        "people_count": 1,
                        "vehicle_count": 1,
                        "two_wheeler_count": 0,
                        "total_objects": 2,
                        "lighting": "bright",
                    },
                },
            ],
            "refinery_frames": [
                {
                    "asset_id": "TANK-B02",
                    "containment_sheen_detected": True,
                }
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_frames"] == 3
    assert body["critical_count"] == 3
    assert body["overall_severity"] == "CRITICAL"
    assert len(body["deduplicated_work_orders"]) == 2
    by_asset = {wo["asset_tag"]: wo for wo in body["deduplicated_work_orders"]}
    assert by_asset["PERIMETER-WEST"]["target_cmms"] == "SECURITY_VMS"
    assert by_asset["TANK-B02"]["target_cmms"] == "SERVICENOW"
    assert by_asset["TANK-B02"]["defect_code"] == "CONTAINMENT_LEAK"


def test_v2_industrial_endpoints_api_key_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AERIAL_VLM_API_KEY", "secret-skycrew-token")
    client = TestClient(create_app())

    endpoints_and_payloads: list[tuple[str, dict[str, Any]]] = [
        (
            "/v1/triage/solar",
            {
                "asset_id": "BLOCK-A01",
                "max_cell_temp_c": 52.0,
                "baseline_module_temp_c": 49.0,
            },
        ),
        (
            "/v1/triage/refinery",
            {
                "asset_id": "TANK-01",
                "flare_temp_c": 390.0,
            },
        ),
        (
            "/v1/triage/batch",
            {
                "solar_frames": [
                    {
                        "asset_id": "BLOCK-A01",
                        "max_cell_temp_c": 52.0,
                        "baseline_module_temp_c": 49.0,
                    }
                ]
            },
        ),
    ]

    for path, body in endpoints_and_payloads:
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, json=body, headers={"X-API-Key": "wrong"}).status_code == 401
        assert (
            client.post(path, json=body, headers={"X-API-Key": "secret-skycrew-token"}).status_code
            == 200
        )
        assert (
            client.post(
                path,
                json=body,
                headers={"Authorization": "Bearer secret-skycrew-token"},
            ).status_code
            == 200
        )


def test_analyze_avoids_tempfiles_and_decodes_image_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)

    def _forbid_tempfile(*args: object, **kwargs: object) -> object:
        raise AssertionError("NamedTemporaryFile must not be called on /v1/analyze")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", _forbid_tempfile)

    open_calls = 0
    real_open = Image.open

    def _counting_open(*args: Any, **kwargs: Any) -> Any:
        nonlocal open_calls
        open_calls += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", _counting_open)

    received_images: list[Image.Image] = []

    class _RecordingAnalyzer:
        def analyze(self, image: Image.Image) -> tuple[AerialCountOutput, str]:
            received_images.append(image)
            return _OkAnalyzer().analyze(image)

    client = TestClient(create_app(analyzer=_RecordingAnalyzer()))
    resp = client.post(
        "/v1/analyze",
        files={"file": ("frame.png", _png_bytes((40, 24)), "image/png")},
    )
    assert resp.status_code == 200
    assert open_calls == 1
    assert len(received_images) == 1
    assert received_images[0].mode == "RGB"
    assert received_images[0].size == (40, 24)


def test_concurrent_inference_serialized_under_gpu_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)

    state_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    first_entered = threading.Event()
    total_calls = 0

    class _SlowSerialAnalyzer:
        def analyze(self, image: Image.Image) -> tuple[AerialCountOutput, str]:
            nonlocal in_flight, max_in_flight, total_calls
            with state_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                total_calls += 1
            first_entered.set()
            try:
                time.sleep(0.08)
                return _OkAnalyzer().analyze(image)
            finally:
                with state_lock:
                    in_flight -= 1

    app = create_app(
        analyzer=_SlowSerialAnalyzer(),
        max_concurrency=1,
        inference_timeout_seconds=5.0,
    )
    payload = _png_bytes()

    def _call() -> int:
        with TestClient(app) as c:
            resp = c.post("/v1/analyze", files={"file": ("frame.png", payload, "image/png")})
            return resp.status_code

    with ThreadPoolExecutor(max_workers=3) as pool:
        fut1 = pool.submit(_call)
        assert first_entered.wait(timeout=2.0)
        fut2 = pool.submit(_call)
        fut3 = pool.submit(_call)
        statuses = [fut1.result(), fut2.result(), fut3.result()]

    assert statuses == [200, 200, 200]
    assert total_calls == 3
    assert max_in_flight == 1


def test_saturated_inference_returns_503_backpressure_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    monkeypatch.setenv("AERIAL_VLM_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("AERIAL_VLM_INFERENCE_TIMEOUT_SECONDS", "0.05")

    entered = threading.Event()
    release = threading.Event()

    class _BlockingAnalyzer:
        def analyze(self, image: Image.Image) -> tuple[AerialCountOutput, str]:
            entered.set()
            release.wait(timeout=5.0)
            return _OkAnalyzer().analyze(image)

    app = create_app(analyzer=_BlockingAnalyzer())
    payload = _png_bytes()

    def _first_call() -> int:
        with TestClient(app) as c:
            return c.post(
                "/v1/analyze",
                files={"file": ("frame.png", payload, "image/png")},
            ).status_code

    with ThreadPoolExecutor(max_workers=1) as pool:
        first_future = pool.submit(_first_call)
        assert entered.wait(timeout=2.0)

        with TestClient(app) as busy_client:
            busy_analyze = busy_client.post(
                "/v1/analyze",
                files={"file": ("frame.png", payload, "image/png")},
            )
            assert busy_analyze.status_code == 503
            assert busy_analyze.headers.get("retry-after") == "1"
            assert "busy" in busy_analyze.json()["detail"].lower()

            busy_triage = busy_client.post(
                "/v1/triage",
                files={"file": ("frame.png", payload, "image/png")},
            )
            assert busy_triage.status_code == 503

        release.set()
        assert first_future.result() == 200

    # Slot is released cleanly after completion; next request succeeds.
    with TestClient(app) as client:
        recovered = client.post(
            "/v1/analyze",
            files={"file": ("frame.png", payload, "image/png")},
        )
        assert recovered.status_code == 200

    with pytest.raises(ValueError, match="AERIAL_VLM_MAX_CONCURRENCY"):
        create_app(analyzer=_OkAnalyzer(), max_concurrency=0)
    with pytest.raises(ValueError, match="AERIAL_VLM_INFERENCE_TIMEOUT_SECONDS"):
        create_app(analyzer=_OkAnalyzer(), inference_timeout_seconds=-1.0)


def test_triage_critical_work_order_and_port_zones_on_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    app = create_app(analyzer=_OkAnalyzer())
    client = TestClient(app)

    # OpenAPI exposes maritime/port zone types on /v1/triage.
    triage_post = app.openapi()["paths"]["/v1/triage"]["post"]
    zone_param = next(p for p in triage_post["parameters"] if p["name"] == "zone_type")
    zone_enum = next(item["enum"] for item in zone_param["schema"]["anyOf"] if "enum" in item)
    assert "berth_quay" in zone_enum
    assert "container_yard" in zone_enum

    # Single-frame CRITICAL triage populates work_order and work_orders.
    crit = client.post(
        "/v1/triage",
        params={"zone_type": "berth_quay"},
        files={"file": ("berth.png", _png_bytes(), "image/png")},
    )
    assert crit.status_code == 200
    body = crit.json()
    assert body["severity"] == "CRITICAL"
    assert body["operator_action"] == "DISPATCH_SECURITY"
    assert body["work_order"] is not None
    assert body["work_order"]["asset_tag"] == "BERTH_QUAY"
    assert body["work_order"]["defect_code"] == "PERIMETER_INTRUSION"
    assert body["work_order"]["priority"] == "URGENT"
    assert body["work_order"]["target_cmms"] == "SECURITY_VMS"
    assert body["work_order"]["recommended_crew"] == "Port Security Rapid Response"
    assert body["work_orders"] == [body["work_order"]]

    # Container yard with 3 people escalates to CRITICAL via form parameter.
    yard_crit = client.post(
        "/v1/triage",
        data={"zone_type": "container_yard"},
        files={"file": ("yard.png", _png_bytes(), "image/png")},
    )
    assert yard_crit.status_code == 200
    yard_body = yard_crit.json()
    assert yard_body["severity"] == "CRITICAL"
    assert yard_body["work_order"]["asset_tag"] == "CONTAINER_YARD"
    assert len(yard_body["work_orders"]) == 1

    # Container yard with 1 person in bright light is ADVISORY with no work_order.
    single_person_client = TestClient(
        create_app(
            analyzer=_CountingAnalyzer(
                AerialCountOutput(
                    people_count=1,
                    vehicle_count=2,
                    two_wheeler_count=0,
                    total_objects=3,
                    lighting="bright",
                )
            )
        )
    )
    yard_adv = single_person_client.post(
        "/v1/triage",
        params={"zone_type": "container_yard"},
        files={"file": ("yard_one.png", _png_bytes(), "image/png")},
    )
    assert yard_adv.status_code == 200
    assert yard_adv.json()["severity"] == "ADVISORY"
    assert yard_adv.json()["work_order"] is None
    assert yard_adv.json()["work_orders"] == []


def test_v2_endpoints_return_multiple_work_orders_and_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AERIAL_VLM_API_KEY", raising=False)
    client = TestClient(create_app())

    solar_resp = client.post(
        "/v1/triage/solar",
        json={
            "asset_id": "BLOCK-B04-CB-02",
            "max_cell_temp_c": 62.0,
            "baseline_module_temp_c": 50.0,
            "combiner_box_temp_c": 82.0,
            "string_voltage_drop_pct": 25.0,
            "irradiance_wm2": 820.0,
            "frame_id": "wp-042",
            "lat": 24.4539,
            "lon": 54.3773,
        },
    )
    assert solar_resp.status_code == 200
    solar_body = solar_resp.json()
    assert solar_body["frame_id"] == "wp-042"
    assert solar_body["lat"] == 24.4539
    assert solar_body["lon"] == 54.3773
    assert solar_body["work_order"]["defect_code"] == "COMBINER_BOX_OVERHEAT"
    assert [wo["defect_code"] for wo in solar_body["work_orders"]] == [
        "COMBINER_BOX_OVERHEAT",
        "STRING_DROPOUT",
        "HOT_CELL",
    ]
    for wo in solar_body["work_orders"]:
        assert wo["frame_id"] == "wp-042"
        assert wo["lat"] == 24.4539
        assert wo["lon"] == 54.3773

    ref_resp = client.post(
        "/v1/triage/refinery",
        json={
            "asset_id": "TANK-FARM-09",
            "containment_sheen_detected": True,
            "perimeter_people_count": 2,
            "frame_id": "ref-09",
        },
    )
    assert ref_resp.status_code == 200
    ref_body = ref_resp.json()
    assert ref_body["work_order"]["defect_code"] == "CONTAINMENT_LEAK"
    assert [wo["defect_code"] for wo in ref_body["work_orders"]] == [
        "CONTAINMENT_LEAK",
        "RESTRICTED_INTRUSION",
    ]
    assert all(wo["frame_id"] == "ref-09" for wo in ref_body["work_orders"])
