from __future__ import annotations

import io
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
