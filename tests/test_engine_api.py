"""API contract & security tests for the pure stateless GAIA Agentic Engine."""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from gaia.agents.visual_agronomy import build_default_tool_registry
from gaia.config import Settings
from gaia.container import Container
from gaia.providers.embedder import EmbeddingConfig
from gaia.providers.farm_data.base import (
    FarmDataProvider,
    ProviderCoverageResult,
    ProviderSemanticResult,
    ProviderTelemetryResult,
)
from gaia.services.vision_diagnosis import VisionDiagnosisService
from gaia_vlm.dev_ui import create_dev_app
from gaia_vlm.serve import create_app


def _png_bytes(size: tuple[int, int] = (128, 128)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (45, 130, 55)).save(buf, format="PNG")
    return buf.getvalue()


def _hybrid_payload() -> dict[str, Any]:
    return {
        "raw_text": "{}",
        "valid_json": True,
        "parsed": {
            "raw_observations": {
                "leaf_shape": "palmate lobed cotton leaf",
                "lesion_color": "dark brown angular spots",
                "lesion_texture_and_elevation": "water-soaked necrosis",
                "pattern_location": "interveinal blade regions",
            },
            "plant": "Cotton",
            "health_status": "unhealthy",
            "condition": "Bacterial Blight",
            "possible_diagnosis": "Possible Cotton Bacterial Blight",
            "issue_categories": ["disease", "bacterial"],
            "visible_evidence": ["Angular water-soaked leaf lesions"],
            "assumptions": ["Vein-delimited lesions indicate Xanthomonas."],
            "differential": ["Alternaria Leaf Spot"],
            "image_quality": "good",
            "is_confused": False,
            "confidence": 0.91,
            "top_candidates": [
                {
                    "class_id": "Cotton___Bacterial_Blight",
                    "plant": "Cotton",
                    "condition": "Bacterial Blight",
                    "health_status": "unhealthy",
                    "probability": 0.91,
                }
            ],
            "uncertainty_reason": None,
            "recommended_capture": [],
            "quality_metrics": {
                "image_quality": "good",
                "is_acceptable": True,
                "blur_score": 310.0,
                "brightness": 118.0,
                "contrast": 50.0,
                "issues": [],
                "tips": [],
            },
        },
    }


def _make_settings(tmp_path: Path, *, service_auth_token: str | None = "test-service-secret") -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    return Settings(
        classifier_path=ckpt,
        adapter_dir=adapter,
        fallback_adapter_dir=adapter,
        conf_threshold=0.70,
        margin_threshold=0.20,
        service_auth_token=service_auth_token,
    )


def _make_vision(settings: Settings) -> VisionDiagnosisService:
    return VisionDiagnosisService(
        settings=settings,
        predict_fn=lambda *a, **kw: _hybrid_payload(),
        classifier_factory=lambda p, d: type("Clf", (), {"device": "cpu"})(),
        vlm_loader=lambda ad, bid, loc: (type("VLM", (), {"device": "cpu"})(), object()),
    )


class _StubFarmProvider(FarmDataProvider):
    provider_name = "postgres"

    def is_telemetry_configured(self) -> tuple[bool, str | None]:
        return True, None

    def is_semantic_configured(self) -> tuple[bool, str | None]:
        return False, "backend_schema_not_configured"

    def is_coverage_configured(self) -> tuple[bool, str | None]:
        return True, None

    async def check_connection(self) -> tuple[bool, str | None]:
        return True, None

    async def query_telemetry(self, *, farm_id: str, plot_id: str | None, sensor_names: list[str], start_time: datetime, end_time: datetime, aggregate: str, window_minutes: int | None) -> ProviderTelemetryResult:
        return ProviderTelemetryResult(
            status="ok",
            farm_id=farm_id,
            plot_id=plot_id,
            series=[{"sensor_name": "soil_moisture", "mean_value": 24.5, "reading_count": 8}],
            coverage_status="ok",
            observation_count=8,
        )

    async def semantic_search(self, **kw) -> ProviderSemanticResult:
        raise AssertionError("Semantic search should not run when unconfigured")

    async def get_coverage(self, *, farm_id: str, plot_id: str | None, device_id: str | None, start_time: datetime, end_time: datetime) -> ProviderCoverageResult:
        return ProviderCoverageResult(status="ok", farm_id=farm_id, plot_id=plot_id, overall_status="ok")


def test_operational_endpoints_and_pure_engine_route_surface(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vis = _make_vision(settings)
    container = Container.build(settings=settings, vision_service=vis)
    client = TestClient(create_app(container=container))

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["service"] == "gaia-agentic-engine"

    r = client.get("/readiness")
    assert r.status_code == 200
    r_json = r.json()
    assert r_json["status"] == "ready"
    assert r_json["farm_data"]["provider"] == "postgres"
    assert r_json["farm_data"]["telemetry_configured"] is False
    assert r_json["farm_data"]["reason"] == "farm_db_not_configured"
    assert r_json["embedder"]["configured"] is False
    assert r_json["embedder"]["reason"] == "embedding_model_not_configured"
    assert "test-service-secret" not in r.text

    c = client.get("/capabilities")
    assert c.status_code == 200
    c_json = c.json()
    assert c_json["stateless"] is True
    assert c_json["agents"] == ["agent_b"]
    assert c_json["supported_crops_count"] == 27
    assert c_json["supported_classes_count"] == 169
    assert "vision_diagnosis" in c_json["agent_b_tools"]

    # Backend & dev routes must NOT exist on the pure Engine app
    for legacy_path in ("/diagnose", "/v1/chat/completions", "/crops", "/api/v1/diagnoses"):
        assert client.get(legacy_path).status_code in {404, 405}
        assert client.post(legacy_path).status_code in {404, 405}


def test_service_auth_fail_closed_and_token_enforcement(tmp_path: Path) -> None:
    meta_json = json.dumps(
        {
            "request_id": "req_auth_1",
            "trusted_context": {"user_id": "u1", "farm_authorized": False},
        }
    )

    # 1. Fail closed 503 when GAIA_SERVICE_AUTH_TOKEN is unset
    settings_no_tok = _make_settings(tmp_path / "no_tok", service_auth_token=None)
    (tmp_path / "no_tok").mkdir(parents=True, exist_ok=True)
    c_no_tok = TestClient(create_app(container=Container.build(settings=settings_no_tok, vision_service=_make_vision(settings_no_tok))))
    r503 = c_no_tok.post(
        "/internal/v1/agent-b/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={"metadata": meta_json},
    )
    assert r503.status_code == 503

    # 2. Missing/invalid token -> 401; valid Bearer or X-GAIA-Service-Token -> 200
    settings_tok = _make_settings(tmp_path / "with_tok", service_auth_token="engine-shared-secret")
    (tmp_path / "with_tok").mkdir(parents=True, exist_ok=True)
    c_tok = TestClient(create_app(container=Container.build(settings=settings_tok, vision_service=_make_vision(settings_tok))))

    r401_missing = c_tok.post(
        "/internal/v1/agent-b/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={"metadata": meta_json},
    )
    assert r401_missing.status_code == 401

    r401_wrong = c_tok.post(
        "/internal/v1/agent-b/diagnose",
        headers={"X-GAIA-Service-Token": "wrong-secret"},
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={"metadata": meta_json},
    )
    assert r401_wrong.status_code == 401

    r200 = c_tok.post(
        "/internal/v1/agent-b/diagnose",
        headers={"Authorization": "Bearer engine-shared-secret", "X-GAIA-Caller": "gaia-backend-api"},
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={"metadata": meta_json},
    )
    assert r200.status_code == 200
    assert r200.json()["request_id"] == "req_auth_1"


def test_internal_agent_b_diagnose_validation_stateless_memory_and_tenant_scope(tmp_path: Path) -> None:
    class _MockHiTranslate:
        async def translate_fields(self, *, fields: dict[str, str], source_language: str, target_language: str):
            return {k: f"[HI] {v}" for k, v in fields.items()}

    settings = _make_settings(tmp_path, service_auth_token="engine-secret")
    vis = _make_vision(settings)
    farm_prov = _StubFarmProvider()
    reg = build_default_tool_registry(
        vision_service=vis,
        farm_provider=farm_prov,
        embedding_config=EmbeddingConfig(),
        translation_provider=_MockHiTranslate(),
    )
    container = Container.build(settings=settings, vision_service=vis, farm_provider=farm_prov, registry=reg)
    client = TestClient(create_app(container=container))
    headers = {"X-GAIA-Service-Token": "engine-secret"}

    # Invalid metadata -> 422
    bad_meta = client.post(
        "/internal/v1/agent-b/diagnose",
        headers=headers,
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={"metadata": "{not-valid-json"},
    )
    assert bad_meta.status_code == 422

    # Corrupt image -> 400
    bad_img = client.post(
        "/internal/v1/agent-b/diagnose",
        headers=headers,
        files={"image": ("bad.png", b"not-an-image", "image/png")},
        data={"metadata": json.dumps({"request_id": "req_bad", "trusted_context": {"user_id": "u1"}})},
    )
    assert bad_img.status_code == 400

    # Authorized farm + Hindi translation returns canonical + translated overview without writing disk storage
    valid_meta = {
        "request_id": "req_ok_hi",
        "session_id": "sess_9",
        "trusted_context": {
            "user_id": "farmer_42",
            "farm_id": "farm_42",
            "plot_id": "plot_2",
            "farm_authorized": True,
        },
        "crop_name": "Cotton",
        "language": "hi",
        "requested_actions": ["diagnosis", "farm_context"],
    }
    ok_res = client.post(
        "/internal/v1/agent-b/diagnose",
        headers=headers,
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={"metadata": json.dumps(valid_meta)},
    )
    assert ok_res.status_code == 200
    body = ok_res.json()
    assert body["status"] == "completed"
    assert body["translation_status"] == "applied"
    assert body["canonical_diagnosis"]["condition"] == "Bacterial Blight"
    assert not body["canonical_diagnosis"]["possible_diagnosis"].startswith("[HI]")
    assert body["overview"]["summary"].startswith("[HI] ")
    assert body["overview"]["features"]["farm_context"] is True
    assert body["farm_context"]["sensor_observations"]["series"][0]["mean_value"] == 24.5
    assert not (Path(__file__).resolve().parents[1] / "storage").exists()

    # Unauthorized farm_authorized=False blocks farm_context even when farm_id is present
    unauth_farm_meta = {
        "request_id": "req_no_farm",
        "trusted_context": {"user_id": "farmer_42", "farm_id": "farm_42", "farm_authorized": False},
        "requested_actions": ["diagnosis", "farm_context"],
    }
    no_farm_res = client.post(
        "/internal/v1/agent-b/diagnose",
        headers=headers,
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={"metadata": json.dumps(unauth_farm_meta)},
    )
    assert no_farm_res.status_code == 200
    nf_body = no_farm_res.json()
    assert nf_body["farm_context"] is None
    assert nf_body["overview"]["features"]["farm_context"] is False


def test_optional_dev_ui_routes_remain_functional(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    dev_client = TestClient(create_dev_app(vision_service=_make_vision(settings)))

    assert dev_client.get("/").status_code == 200
    crops_res = dev_client.get("/crops")
    assert crops_res.status_code == 200
    assert len(crops_res.json()["crops"]) == 27

    diag_res = dev_client.post(
        "/diagnose",
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
        data={"crop_hint": "Cotton"},
    )
    assert diag_res.status_code == 200
    assert diag_res.json()["condition"] == "Bacterial Blight"
