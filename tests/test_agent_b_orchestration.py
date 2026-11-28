"""Unit tests for stateless VisualAgronomyAgent orchestration, routing policies, and translation safety."""

from __future__ import annotations

import asyncio
import io
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from gaia.agents.agent_context import AgentContext
from gaia.agents.visual_agronomy import VisualAgronomyAgent, build_default_tool_registry
from gaia.config import Settings
from gaia.pipeline_b.schemas import (
    GeoPoint,
    InternalDiagnosisMetadata,
    TrustedBackendContext,
)
from gaia.providers.farm_data.base import (
    FarmDataProvider,
    ProviderCoverageResult,
    ProviderSemanticResult,
    ProviderTelemetryResult,
)
from gaia.services.vision_diagnosis import VisionDiagnosisService


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (50, 140, 60)).save(buf, format="PNG")
    return buf.getvalue()


def _make_vision_service(tmp_path: Path, payload: dict[str, Any]) -> VisionDiagnosisService:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    settings = Settings(
        classifier_path=ckpt,
        adapter_dir=adapter,
        fallback_adapter_dir=adapter,
        conf_threshold=0.70,
        margin_threshold=0.20,
    )
    return VisionDiagnosisService(
        settings=settings,
        predict_fn=lambda *a, **kw: payload,
        classifier_factory=lambda p, d: type("Clf", (), {"device": "cpu"})(),
        vlm_loader=lambda ad, bid, loc: (type("VLM", (), {"device": "cpu"})(), object()),
    )


def _hybrid_payload(
    *,
    plant: str = "Tomato",
    health_status: str = "unhealthy",
    condition: str = "Early Blight",
    confidence: float = 0.88,
    is_confused: bool = False,
    is_acceptable: bool = True,
    is_plant: bool | None = None,
) -> dict[str, Any]:
    return {
        "raw_text": "{}",
        "valid_json": True,
        "parsed": {
            "raw_observations": {
                "leaf_shape": "pinnately compound deeply serrated tomato leaflets",
                "lesion_color": "dark brown concentric target rings",
                "lesion_texture_and_elevation": "sunken dry necrosis",
                "pattern_location": "older lower leaflets",
            },
            "plant": plant,
            "health_status": health_status,
            "condition": condition,
            "possible_diagnosis": f"Possible {plant} {condition}" if health_status != "healthy" else "Healthy",
            "issue_categories": ["disease", "fungal"] if health_status == "unhealthy" else [],
            "visible_evidence": ["Concentric brown lesions visible on blade"],
            "assumptions": ["Target rings suggest Alternaria solani."],
            "differential": ["Septoria Leaf Spot"],
            "image_quality": "good" if is_acceptable else "poor",
            "is_confused": is_confused,
            "confidence": confidence,
            "top_candidates": [
                {
                    "class_id": "Tomato___Early_Blight",
                    "plant": plant,
                    "condition": condition,
                    "health_status": health_status,
                    "probability": confidence,
                },
                {
                    "class_id": "Tomato___Septoria_Leaf_Spot",
                    "plant": plant,
                    "condition": "Septoria Leaf Spot",
                    "health_status": "unhealthy",
                    "probability": round(max(0.0, 1.0 - confidence), 4),
                },
            ],
            "uncertainty_reason": "Blurred photo." if not is_acceptable else ("Close top-2" if is_confused else None),
            "recommended_capture": ["Hold steady 15–25 cm away."] if not is_acceptable else [],
            "quality_metrics": {
                "image_quality": "good" if is_acceptable else "poor",
                "is_acceptable": is_acceptable,
                "blur_score": 250.0 if is_acceptable else 10.0,
                "brightness": 120.0,
                "contrast": 45.0,
                "issues": [] if is_acceptable else ["blurry or out of focus"],
                "tips": [] if is_acceptable else ["Hold steady 15–25 cm away."],
            },
            **({"is_plant": is_plant} if is_plant is not None else {}),
        },
    }


def _meta(
    request_id: str = "req_1",
    *,
    farm_id: str | None = None,
    farm_authorized: bool = False,
    registered_farm_location: GeoPoint | None = None,
    **overrides: Any,
) -> InternalDiagnosisMetadata:
    return InternalDiagnosisMetadata(
        request_id=request_id,
        session_id="sess_1",
        trusted_context=TrustedBackendContext(
            user_id="farmer_1",
            farm_id=farm_id,
            farm_authorized=farm_authorized,
            registered_farm_location=registered_farm_location,
        ),
        **overrides,
    )


def test_healthy_crop_skips_remedy_and_treatment_tools(tmp_path: Path) -> None:
    class _SpySearch:
        def __init__(self):
            self.called = False

        async def search(self, **kw):
            self.called = True
            return []

    spy = _SpySearch()
    agent = VisualAgronomyAgent(
        vision_service=_make_vision_service(tmp_path, _hybrid_payload(health_status="healthy", condition="Healthy")),
        registry=build_default_tool_registry(web_search_provider=spy),
    )
    meta = _meta("r1", crop_name="Tomato", requested_actions=["diagnosis", "treatment_guidance"])
    ctx = AgentContext.from_internal_request(meta)

    res = asyncio.run(agent.run(context=ctx, image_bytes=_png_bytes()))
    assert spy.called is False
    assert res.status == "completed"
    assert res.stage == "completed"
    assert res.canonical_diagnosis.health_status == "healthy"
    assert res.overview.health_status == "healthy"
    assert res.overview.treatment_highlights == []
    assert res.remedy_research is None
    assert "remedy_research" in res.tool_summary.skipped


def test_poor_image_needs_retake_and_never_calls_gemini(tmp_path: Path) -> None:
    class _SpyGemini:
        def __init__(self):
            self.called = False

        async def second_opinion(self, **kw):
            self.called = True
            return {"plant": "Tomato", "health_status": "unhealthy", "condition": "Early Blight"}

    gem = _SpyGemini()
    agent = VisualAgronomyAgent(
        vision_service=_make_vision_service(
            tmp_path, _hybrid_payload(health_status="uncertain", condition="Uncertain - Poor Image Quality", is_acceptable=False)
        ),
        registry=build_default_tool_registry(gemini_provider=gem),
    )
    ctx = AgentContext.from_internal_request(
        _meta("r2", requested_actions=["diagnosis", "second_opinion", "treatment_guidance"])
    )

    res = asyncio.run(agent.run(context=ctx, image_bytes=_png_bytes()))
    assert gem.called is False
    assert res.status == "needs_retake"
    assert res.stage == "needs_retake"
    assert res.overview.recommended_capture == ["Hold steady 15–25 cm away."]
    assert res.gemini_second_opinion is None


def test_not_plant_short_circuits_all_agricultural_tools(tmp_path: Path) -> None:
    class _SpySearch:
        def __init__(self):
            self.called = False

        async def search(self, **kw):
            self.called = True
            return []

    spy = _SpySearch()
    agent = VisualAgronomyAgent(
        vision_service=_make_vision_service(tmp_path, _hybrid_payload(plant="Not a plant", is_plant=False)),
        registry=build_default_tool_registry(web_search_provider=spy),
    )
    meta = _meta(
        "r3",
        farm_id="farm_1",
        farm_authorized=True,
        registered_farm_location=GeoPoint(latitude=19.9, longitude=73.7),
        requested_actions=["diagnosis", "treatment_guidance", "research", "weather", "nearby_shops"],
    )
    ctx = AgentContext.from_internal_request(meta)

    res = asyncio.run(agent.run(context=ctx, image_bytes=_png_bytes()))
    assert spy.called is False
    assert res.status == "not_plant"
    assert res.stage == "not_plant"
    assert res.remedy_research is None
    assert res.weather is None


def test_uncertain_calls_gemini_and_preserves_local_diagnosis_separately(tmp_path: Path) -> None:
    class _DisagreeGemini:
        async def second_opinion(self, **kw):
            return {
                "provider": "gemini",
                "plant": "Tomato",
                "health_status": "unhealthy",
                "condition": "Late Blight",
                "possible_diagnosis": "Possible Late Blight",
                "visible_evidence": ["Water-soaked dark areas"],
                "differential": ["Early Blight"],
                "notes": "Independent review",
            }

    agent = VisualAgronomyAgent(
        vision_service=_make_vision_service(
            tmp_path,
            _hybrid_payload(
                plant="Tomato",
                health_status="uncertain",
                condition="Uncertain (Early Blight vs Septoria Leaf Spot)",
                confidence=0.52,
                is_confused=True,
            ),
        ),
        registry=build_default_tool_registry(gemini_provider=_DisagreeGemini()),
    )
    ctx = AgentContext.from_internal_request(_meta("r4", requested_actions=["diagnosis"]))

    res = asyncio.run(agent.run(context=ctx, image_bytes=_png_bytes()))
    assert res.status == "completed"
    # Local diagnosis & score must NEVER be overwritten or averaged with Gemini
    assert res.canonical_diagnosis.condition == "Uncertain (Early Blight vs Septoria Leaf Spot)"
    assert res.canonical_diagnosis.confidence == 0.52
    assert res.overview.condition == "Uncertain (Early Blight vs Septoria Leaf Spot)"
    assert res.overview.confidence == 0.52
    assert res.overview.top_candidates[0].probability == 0.52
    assert res.gemini_second_opinion is not None
    assert res.gemini_second_opinion["condition"] == "Late Blight"
    assert res.gemini_second_opinion["agrees_with_local"] is False
    assert res.overview.features.second_opinion is True


def test_weather_uses_farm_gps_only_and_unauthorized_farm_is_blocked(tmp_path: Path) -> None:
    seen_weather_coords: list[tuple[float, float]] = []

    class _SpyWeather:
        async def fetch_weather(self, *, latitude: float, longitude: float, horizon_hours: int):
            seen_weather_coords.append((latitude, longitude))
            return {"temperature_c": 27.5, "humidity_pct": 80.0}

    class _SqlFarmProv(FarmDataProvider):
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
                series=[{"sensor_name": "humidity", "mean_value": 81.2, "reading_count": 12}],
                coverage_status="ok",
                observation_count=12,
            )

        async def semantic_search(self, **kw) -> ProviderSemanticResult:
            raise AssertionError("Semantic search should not execute when unconfigured")

        async def get_coverage(self, *, farm_id: str, plot_id: str | None, device_id: str | None, start_time: datetime, end_time: datetime) -> ProviderCoverageResult:
            return ProviderCoverageResult(status="ok", farm_id=farm_id, plot_id=plot_id, overall_status="ok")

    agent = VisualAgronomyAgent(
        vision_service=_make_vision_service(tmp_path, _hybrid_payload()),
        registry=build_default_tool_registry(farm_provider=_SqlFarmProv(), weather_provider=_SpyWeather()),
    )
    mobile_gps = GeoPoint(latitude=18.52, longitude=73.85)
    farm_gps = GeoPoint(latitude=20.70, longitude=77.00)

    # Case A: farm_id supplied WITHOUT farm_authorized=True strips farm auth & farm GPS
    ctx_unauth = AgentContext.from_internal_request(
        _meta(
            "r5a",
            farm_id="farm_1",
            farm_authorized=False,
            registered_farm_location=farm_gps,
            mobile_location=mobile_gps,
            requested_actions=["diagnosis", "farm_context", "weather", "nearby_shops"],
        )
    )
    res_unauth = asyncio.run(agent.run(context=ctx_unauth, image_bytes=_png_bytes()))
    assert seen_weather_coords == []
    assert res_unauth.farm_context is None
    assert res_unauth.weather is None
    assert any(t.tool_name == "weather" and t.reason_code == "farm_location_not_configured" for t in res_unauth.tool_trace)
    assert any(t.tool_name == "farm_context" and t.reason_code == "unauthorized_or_missing_farm" for t in res_unauth.tool_trace)
    assert any(t.tool_name == "nearby_agri_shops" and t.status == "unavailable" for t in res_unauth.tool_trace)

    # Case B: Authorized farm runs weather using ONLY registered farm GPS & retrieves SQL farm_context
    ctx_auth = AgentContext.from_internal_request(
        _meta(
            "r5b",
            farm_id="farm_1",
            farm_authorized=True,
            registered_farm_location=farm_gps,
            mobile_location=mobile_gps,
            requested_actions=["diagnosis", "farm_context", "weather", "nearby_shops"],
        )
    )
    res_auth = asyncio.run(agent.run(context=ctx_auth, image_bytes=_png_bytes()))
    assert seen_weather_coords == [(20.70, 77.00)]
    assert res_auth.weather is not None and res_auth.weather["latitude"] == 20.70
    assert res_auth.farm_context is not None
    assert res_auth.farm_context["sensor_observations"]["series"][0]["mean_value"] == 81.2
    assert res_auth.overview.features.farm_context is True
    assert res_auth.overview.features.weather is True


def test_remedy_treatment_verification_and_translation_preserves_canonical(tmp_path: Path) -> None:
    class _MockSearch:
        async def search(self, **kw):
            return [
                {
                    "title": "ICAR Tomato Early Blight Advisory",
                    "url": "https://icar.org.in/tomato-early-blight",
                    "domain": "icar.org.in",
                    "snippet": "Remove infected lower leaves and sanitize field debris. Spray mancozeb 2 g/l at 10 day intervals.",
                    "verified_label": False,
                }
            ]

    class _MockTranslate:
        async def translate_fields(self, *, fields: dict[str, str], source_language: str, target_language: str):
            assert target_language == "mr"
            return {k: f"[MR] {v}" for k, v in fields.items()}

    agent = VisualAgronomyAgent(
        vision_service=_make_vision_service(tmp_path, _hybrid_payload()),
        registry=build_default_tool_registry(
            web_search_provider=_MockSearch(),
            translation_provider=_MockTranslate(),
        ),
    )
    ctx = AgentContext.from_internal_request(
        _meta("r6", language="mr", requested_actions=["diagnosis", "treatment_guidance", "research"])
    )
    res = asyncio.run(agent.run(context=ctx, image_bytes=_png_bytes()))

    # Treatment verifier stripped unverified 2 g/l dosage claim
    ver = res.treatment_verification
    assert ver is not None
    assert len(ver["blocked_unverified_claims"]) == 1
    assert "2 g/l" in ver["blocked_unverified_claims"][0]

    # Translation updated display prose cleanly while preserving canonical snapshot, IDs, enums, numbers, URLs
    assert res.translation_status == "applied"
    assert res.overview.language == "mr"
    assert res.overview.features.translation is True
    assert res.overview.summary.startswith("[MR] ")
    assert res.overview.plant == "Tomato"
    assert res.overview.condition == "Early Blight"
    assert res.overview.health_status == "unhealthy"
    assert res.overview.confidence == 0.88
    assert res.overview.top_candidates[0].class_id == "Tomato___Early_Blight"
    assert res.sources[0].url == "https://icar.org.in/tomato-early-blight"
    assert not res.canonical_diagnosis.possible_diagnosis.startswith("[MR] ")


def test_tool_failure_marks_partial_without_erasing_local_diagnosis(tmp_path: Path) -> None:
    class _BrokenSearch:
        async def search(self, **kw):
            raise ConnectionError("network unreachable")

    agent = VisualAgronomyAgent(
        vision_service=_make_vision_service(tmp_path, _hybrid_payload()),
        registry=build_default_tool_registry(web_search_provider=_BrokenSearch()),
    )
    ctx = AgentContext.from_internal_request(_meta("r7", requested_actions=["diagnosis", "research"]))

    res = asyncio.run(agent.run(context=ctx, image_bytes=_png_bytes()))
    assert res.status == "partial"
    assert res.stage == "partial"
    assert res.canonical_diagnosis.plant == "Tomato"
    assert res.overview.condition == "Early Blight"
    assert "web_search" in res.tool_summary.failed
    assert any("ConnectionError" in (t.sanitized_error or "") for t in res.tool_trace)
