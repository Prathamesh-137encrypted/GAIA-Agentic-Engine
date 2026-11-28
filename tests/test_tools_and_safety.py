"""Unit tests for shared tool contracts, ToolRegistry allowlists, FarmDataProvider tools, and safety guards."""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel

from gaia.agents.agent_context import AgentContext
from gaia.pipeline_b.schemas import GeoPoint
from gaia.providers.embedder import EmbeddingConfig
from gaia.providers.farm_data.base import (
    FarmDataProvider,
    ProviderCoverageResult,
    ProviderSemanticResult,
    ProviderTelemetryResult,
)
from gaia.tools.base import BaseTool, SourceCitation, ToolResult, ToolTraceEntry
from gaia.tools.environment.weather import WeatherTool
from gaia.tools.farm.context import FarmContextTool
from gaia.tools.farm.coverage import FarmCoverageTool
from gaia.tools.farm.semantic_search import FarmSemanticSearchTool
from gaia.tools.farm.telemetry_query import FarmTelemetryQueryTool
from gaia.tools.language.translation import TranslationTool
from gaia.tools.location.nearby_agri_shops import NearbyAgriShopsTool
from gaia.tools.registry import AGENT_B_ALLOWLIST, ToolRegistry
from gaia.tools.research.remedy_research import RemedyResearchTool
from gaia.tools.research.treatment_verification import TreatmentVerificationTool
from gaia.tools.research.web_search import WebSearchTool
from gaia.tools.vision.gemini_second_opinion import GeminiSecondOpinionTool


def _ctx(**overrides: Any) -> AgentContext:
    defaults: dict[str, Any] = {
        "request_id": "req_1",
        "diagnosis_id": "req_1",
        "session_id": "sess_1",
        "user_id": "farmer_1",
        "requested_farm_id": "farm_1",
        "authorized_farm_id": "farm_1",
        "authorized_plot_id": "plot_a",
        "authorized_device_id": "rover_1",
        "farm_authorized": True,
        "language": "en",
    }
    defaults.update(overrides)
    return AgentContext(**defaults)


class _SleepyInput(BaseModel):
    delay: float = 0.2
    leak: str = ""


class _SleepyOutput(BaseModel):
    ok: bool = True


class _SleepySecretTool(BaseTool[_SleepyInput, _SleepyOutput]):
    name = "sleepy_tool"
    description = "Test timeout and secret redaction."
    input_schema = _SleepyInput
    output_schema = _SleepyOutput
    timeout_sec = 0.03

    async def _run(self, context: AgentContext, args: _SleepyInput) -> ToolResult:
        if args.leak:
            raise RuntimeError(f"upstream failed with key={args.leak} https://x.test?appid={args.leak}")
        await asyncio.sleep(args.delay)
        return ToolResult(tool_name=self.name, status="success", data={"ok": True})


class _FakeFarmProvider(FarmDataProvider):
    provider_name = "fake_postgres"

    def __init__(
        self,
        *,
        tel_ready: tuple[bool, str | None] = (True, None),
        sem_ready: tuple[bool, str | None] = (True, None),
        cov_ready: tuple[bool, str | None] = (True, None),
    ) -> None:
        self._tel_ready = tel_ready
        self._sem_ready = sem_ready
        self._cov_ready = cov_ready
        self.called = False
        self.last_semantic_kwargs: dict[str, Any] | None = None

    def is_telemetry_configured(self) -> tuple[bool, str | None]:
        return self._tel_ready

    def is_semantic_configured(self) -> tuple[bool, str | None]:
        return self._sem_ready

    def is_coverage_configured(self) -> tuple[bool, str | None]:
        return self._cov_ready

    async def check_connection(self) -> tuple[bool, str | None]:
        return True, None

    async def query_telemetry(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        sensor_names: list[str],
        start_time: datetime,
        end_time: datetime,
        aggregate: str,
        window_minutes: int | None,
    ) -> ProviderTelemetryResult:
        self.called = True
        assert farm_id == "farm_1"
        return ProviderTelemetryResult(
            status="ok",
            farm_id=farm_id,
            plot_id=plot_id,
            query_mode="window" if window_minutes else ("raw" if aggregate == "raw" else "summary"),
            series=[
                {
                    "sensor_name": "humidity",
                    "mean_value": None,
                    "min_value": None,
                    "max_value": None,
                    "stddev_value": None,
                    "reading_count": 0,
                    "first_value": None,
                    "last_value": None,
                    "quality_status": "offline",
                }
            ],
            coverage_status="offline",
            timezone="Asia/Kolkata",
            observation_count=0,
            time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
        )

    async def semantic_search(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        query_vector: list[float],
        embedding_model: str,
        embedding_version: str,
        distance_metric: str,
        source_types: list[str] | None,
        time_start: datetime | None,
        time_end: datetime | None,
        top_k: int,
    ) -> ProviderSemanticResult:
        self.called = True
        self.last_semantic_kwargs = {
            "farm_id": farm_id,
            "plot_id": plot_id,
            "query_vector": query_vector,
            "embedding_model": embedding_model,
            "embedding_version": embedding_version,
            "distance_metric": distance_metric,
            "top_k": top_k,
        }
        return ProviderSemanticResult(
            status="ok",
            farm_id=farm_id,
            plot_id=plot_id,
            embedding_model=embedding_model,
            embedding_version=embedding_version,
            chunks=[
                {
                    "id": "c1",
                    "source_type": "farmer_log",
                    "title": "Scout Note",
                    "content": "Lower leaf spots noticed after irrigation.",
                    "score": 0.91,
                },
                {
                    "id": "c2",
                    "source_type": "ai_digest",
                    "title": "Weekly AI Digest",
                    "content": "Humidity remained elevated over 3 nights.",
                    "score": 0.84,
                },
            ],
        )

    async def get_coverage(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        device_id: str | None,
        start_time: datetime,
        end_time: datetime,
    ) -> ProviderCoverageResult:
        self.called = True
        return ProviderCoverageResult(
            status="ok",
            farm_id=farm_id,
            plot_id=plot_id,
            devices=[{"device_id": "rover_1", "sensor_name": "humidity", "status": "offline"}],
            overall_status="offline",
            completeness_pct=0.0,
            missing_readings_count=48,
            disabled_sensors=["leaf_wetness"],
            missing_windows=[{"start": start_time.isoformat(), "end": end_time.isoformat()}],
        )


class _StubEmbedder:
    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-m3",
        model_version: str = "1.0",
        dimensions: int = 4,
        vec: list[float] | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        self.dimensions = dimensions
        self._vec = vec or [3.0, 4.0, 0.0, 0.0]
        self.seen_texts: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.seen_texts.append(text)
        return list(self._vec)


def test_registry_allowlist_budget_timeout_and_redaction() -> None:
    reg = ToolRegistry()
    reg.register(_SleepySecretTool())
    reg.grant_agent_allowlist("agent_b", ["sleepy_tool"])
    ctx = _ctx(max_tool_calls=2)
    traces: list[ToolTraceEntry] = []

    # Un-allowlisted agent is blocked cleanly
    res_blocked, _ = asyncio.run(
        reg.execute_for_agent("agent_a", "sleepy_tool", ctx, {"delay": 0.01}, trace_sink=traces)
    )
    assert res_blocked.status == "error"
    assert res_blocked.reason_code == "tool_not_allowlisted"

    # Timeout returns normalized error
    res_to, _ = asyncio.run(
        reg.execute_for_agent("agent_b", "sleepy_tool", ctx, {"delay": 0.2}, trace_sink=traces)
    )
    assert res_to.status == "error"
    assert res_to.reason_code == "timeout"

    # Exception redacts API key secrets from trace & message
    secret = "AIzaSySecretKey123456789012345"
    res_err, tr_err = asyncio.run(
        reg.execute_for_agent("agent_b", "sleepy_tool", ctx, {"leak": secret}, trace_sink=traces)
    )
    assert res_err.status == "error"
    assert secret not in (res_err.message or "")
    assert secret not in (tr_err.sanitized_error or "")
    assert "[REDACTED]" in (tr_err.sanitized_error or "")

    # Max call budget skips extra calls
    res_budget, _ = asyncio.run(
        reg.execute_for_agent("agent_b", "sleepy_tool", ctx, {"delay": 0.0}, calls_used=2, trace_sink=traces)
    )
    assert res_budget.status == "skipped"
    assert res_budget.reason_code == "max_tool_calls_reached"

    # Invalid argument rejected by schema
    res_bad, _ = asyncio.run(
        reg.execute_for_agent("agent_b", "sleepy_tool", ctx, {"delay": "not-a-float"}, trace_sink=traces)
    )
    assert res_bad.status == "error"
    assert res_bad.reason_code == "invalid_arguments"

    assert len(AGENT_B_ALLOWLIST) == 12
    assert "vision_diagnosis" in AGENT_B_ALLOWLIST
    assert "farm_coverage" in AGENT_B_ALLOWLIST


def test_farm_tools_enforce_scope_preserve_missing_and_report_unconfigured() -> None:
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=24)

    # 1. None provider -> truthful farm_db_not_configured across all farm tools
    t_none = FarmTelemetryQueryTool(provider=None)
    s_none = FarmSemanticSearchTool(provider=None)
    c_none = FarmCoverageTool(provider=None)
    fc_none = FarmContextTool(telemetry_tool=t_none, semantic_tool=s_none, coverage_tool=c_none)

    auth_ctx = _ctx(authorized_farm_id="farm_1", farm_authorized=True)
    res_fc_none, _ = asyncio.run(fc_none.execute(auth_ctx, {"farm_id": "farm_1", "plot_id": "plot_a"}))
    assert res_fc_none.status == "unavailable"
    assert res_fc_none.reason_code == "farm_db_not_configured"

    # 2. Provider with unconfigured schema returns backend_schema_not_configured
    unconfigured_schema_prov = _FakeFarmProvider(
        tel_ready=(False, "backend_schema_not_configured"),
        sem_ready=(False, "backend_schema_not_configured"),
        cov_ready=(False, "backend_schema_not_configured"),
    )
    res_tel_unconf, _ = asyncio.run(
        FarmTelemetryQueryTool(provider=unconfigured_schema_prov).execute(
            auth_ctx,
            {"farm_id": "farm_1", "sensor_names": ["soil_moisture"], "start_time": start, "end_time": now},
        )
    )
    assert res_tel_unconf.status == "unavailable"
    assert res_tel_unconf.reason_code == "backend_schema_not_configured"

    # 3. Unauthorized or cross-tenant farm_id/plot_id rejected BEFORE provider access
    spy_prov = _FakeFarmProvider()
    tel_tool = FarmTelemetryQueryTool(provider=spy_prov)
    sem_tool = FarmSemanticSearchTool(
        provider=spy_prov,
        embedder=_StubEmbedder(),
        embedding_config=EmbeddingConfig(model="BAAI/bge-m3", version="1.0", dimensions=4),
    )

    unauth_ctx = _ctx(authorized_farm_id=None, farm_authorized=False)
    res_unauth, _ = asyncio.run(
        tel_tool.execute(
            unauth_ctx,
            {"farm_id": "farm_1", "sensor_names": ["soil_moisture"], "start_time": start, "end_time": now},
        )
    )
    assert res_unauth.status == "error"
    assert res_unauth.reason_code == "unauthorized_farm"

    res_cross, _ = asyncio.run(
        sem_tool.execute(auth_ctx, {"farm_id": "farm_2", "query": "blight"})
    )
    assert res_cross.status == "error"
    assert res_cross.reason_code == "unauthorized_farm"

    res_plot_cross, _ = asyncio.run(
        tel_tool.execute(
            auth_ctx,
            {"farm_id": "farm_1", "plot_id": "plot_b", "sensor_names": ["soil_moisture"], "start_time": start, "end_time": now},
        )
    )
    assert res_plot_cross.status == "error"
    assert res_plot_cross.reason_code == "unauthorized_plot"
    assert spy_prov.called is False

    # 4. Unsupported sensor name or invalid date range rejected cleanly
    res_bad_sensor, _ = asyncio.run(
        tel_tool.execute(
            auth_ctx,
            {"farm_id": "farm_1", "sensor_names": ["DROP TABLE readings"], "start_time": start, "end_time": now},
        )
    )
    assert res_bad_sensor.status == "error"
    assert res_bad_sensor.reason_code == "invalid_arguments"

    res_bad_range, _ = asyncio.run(
        tel_tool.execute(
            auth_ctx,
            {"farm_id": "farm_1", "sensor_names": ["soil_moisture"], "start_time": now - timedelta(days=120), "end_time": now},
        )
    )
    assert res_bad_range.status == "error"
    assert res_bad_range.reason_code == "date_range_too_large"


def test_semantic_embedding_compatibility_and_independent_sql_vs_vector() -> None:
    auth_ctx = _ctx(authorized_farm_id="farm_1", farm_authorized=True)
    prov_tel_only = _FakeFarmProvider(
        tel_ready=(True, None),
        sem_ready=(False, "backend_schema_not_configured"),
        cov_ready=(True, None),
    )

    # Unconfigured embedding config -> embedding_model_not_configured (no silent fallback!)
    s_no_cfg = FarmSemanticSearchTool(
        provider=prov_tel_only,
        embedder=_StubEmbedder(),
        embedding_config=EmbeddingConfig(),
    )
    r_no_cfg, _ = asyncio.run(s_no_cfg.execute(auth_ctx, {"farm_id": "farm_1", "query": "Tomato blight"}))
    assert r_no_cfg.status == "unavailable"
    assert r_no_cfg.reason_code == "embedding_model_not_configured"

    # Mismatched embedder model/dimensions -> embedding_model_mismatch
    s_mismatch = FarmSemanticSearchTool(
        provider=_FakeFarmProvider(),
        embedder=_StubEmbedder(model_name="other-model", model_version="1.0", dimensions=4),
        embedding_config=EmbeddingConfig(model="BAAI/bge-m3", version="1.0", dimensions=4),
    )
    r_mismatch, _ = asyncio.run(s_mismatch.execute(auth_ctx, {"farm_id": "farm_1", "query": "Tomato blight"}))
    assert r_mismatch.status == "unavailable"
    assert r_mismatch.reason_code == "embedding_model_mismatch"

    # SQL telemetry + coverage SUCCEED even when semantic search is unconfigured!
    fc_partial = FarmContextTool(
        telemetry_tool=FarmTelemetryQueryTool(provider=prov_tel_only),
        semantic_tool=s_no_cfg,
        coverage_tool=FarmCoverageTool(provider=prov_tel_only),
    )
    r_sql_only, _ = asyncio.run(fc_partial.execute(auth_ctx, {"farm_id": "farm_1", "plot_id": "plot_a"}))
    assert r_sql_only.status == "success"
    assert r_sql_only.data["sensor_observations"]["coverage_status"] == "offline"
    assert r_sql_only.data["sensor_observations"]["series"][0]["mean_value"] is None
    assert r_sql_only.data["coverage_and_quality"]["disabled_sensors"] == ["leaf_wetness"]
    assert any("farm_semantic_search (embedding_model_not_configured)" in w for w in r_sql_only.data["warnings"])

    # Full SQL + compatible pgvector search preprocesses query & L2 normalizes vector
    full_prov = _FakeFarmProvider()
    emb = _StubEmbedder(model_name="BAAI/bge-m3", model_version="1.0", dimensions=4, vec=[3.0, 4.0, 0.0, 0.0])
    emb_cfg = EmbeddingConfig(
        model="BAAI/bge-m3",
        version="1.0",
        dimensions=4,
        distance="cosine",
        normalize_l2=True,
        query_prefix="query: ",
        lowercase=True,
    )
    fc_full = FarmContextTool(
        telemetry_tool=FarmTelemetryQueryTool(provider=full_prov),
        semantic_tool=FarmSemanticSearchTool(provider=full_prov, embedder=emb, embedding_config=emb_cfg),
        coverage_tool=FarmCoverageTool(provider=full_prov),
    )
    r_full, _ = asyncio.run(
        fc_full.execute(auth_ctx, {"farm_id": "farm_1", "plot_id": "plot_a", "query": "Early   Blight"})
    )
    assert r_full.status == "success"
    assert emb.seen_texts == ["query: early blight"]
    assert full_prov.last_semantic_kwargs is not None
    assert full_prov.last_semantic_kwargs["query_vector"] == [0.6, 0.8, 0.0, 0.0]
    assert len(r_full.data["knowledge_chunks"]) == 1
    assert len(r_full.data["historical_summaries"]) == 1
    assert any("Sensor coverage notice: offline" in w for w in r_full.data["warnings"])


def test_treatment_verifier_blocks_unverified_dosage_claims() -> None:
    verifier = TreatmentVerificationTool()
    ctx = _ctx()
    src_unverified = SourceCitation(
        source_id="remedy_1",
        title="Extension Note",
        url="https://kvk.icar.gov.in/note",
        verified_label=False,
    )
    src_verified = SourceCitation(
        source_id="remedy_2",
        title="Official Registered Label",
        url="https://cibrc.nic.in/label",
        verified_label=True,
    )
    res, _ = asyncio.run(
        verifier.execute(
            ctx,
            {
                "crop": "Tomato",
                "condition": "Early Blight",
                "health_status": "unhealthy",
                "proposed_items": [
                    "[remedy_1] Remove severely affected lower leaves and ensure field drainage.",
                    "[remedy_1] Spray fungicide 2.5 g/l every 7 days with 14 day pre-harvest interval.",
                    "[remedy_2] Registered use: copper oxychloride 3 g/l as stated on official label.",
                ],
                "sources": [src_unverified.model_dump(), src_verified.model_dump()],
            },
        )
    )
    assert res.status == "success"
    assert len(res.data["blocked_unverified_claims"]) == 1
    assert "2.5 g/l" in res.data["blocked_unverified_claims"][0]
    assert len(res.data["verified_items"]) == 2
    assert res.data["verification_status"] == "partial_unverified"
    assert any("Consult your local KVK" in g for g in res.data["safe_guidance"])


def test_external_tools_location_and_unconfigured_behavior() -> None:
    mobile = GeoPoint(latitude=18.62, longitude=73.79)
    farm = GeoPoint(latitude=19.99, longitude=73.78)
    ctx_no_gps = _ctx(mobile_location=None, registered_farm_location=None)
    ctx_with_gps = _ctx(mobile_location=mobile, registered_farm_location=farm)

    # Nearby shops skipped if mobile GPS missing; unavailable if provider missing with GPS
    shops = NearbyAgriShopsTool(provider=None)
    r_skip, _ = asyncio.run(shops.execute(ctx_no_gps, {"latitude": 18.62, "longitude": 73.79}))
    assert r_skip.status == "skipped"
    assert r_skip.reason_code == "location_not_provided"

    r_unavail, _ = asyncio.run(shops.execute(ctx_with_gps, {"latitude": 18.62, "longitude": 73.79}))
    assert r_unavail.status == "unavailable"
    assert r_unavail.reason_code == "provider_not_configured"

    # Weather rejects mobile GPS coordinates when registered farm coordinates differ
    class _FakeWeather:
        async def fetch_weather(self, **kw):
            return {"temperature_c": 29.0, "humidity_pct": 68.0}

    weather = WeatherTool(provider=_FakeWeather())
    r_mismatch, _ = asyncio.run(weather.execute(ctx_with_gps, {"latitude": mobile.latitude, "longitude": mobile.longitude}))
    assert r_mismatch.status == "error"
    assert r_mismatch.reason_code == "farm_location_mismatch"

    # Unconfigured providers return explicit unavailable (never mocks)
    b64 = base64.b64encode(b"fakeimg1234").decode("ascii")
    for tool, args in (
        (
            GeminiSecondOpinionTool(provider=None),
            {"image_b64": b64, "local_plant": "Cotton", "local_condition": "Bacterial Blight", "local_health_status": "unhealthy"},
        ),
        (WebSearchTool(provider=None), {"query": "cotton bacterial blight ICAR"}),
        (RemedyResearchTool(search_provider=None), {"crop": "Cotton", "condition": "Bacterial Blight", "health_status": "unhealthy"}),
        (TranslationTool(provider=None), {"target_language": "mr", "prose_fields": {"summary": "Test"}}),
    ):
        r, _ = asyncio.run(tool.execute(ctx_with_gps, args))
        assert r.status == "unavailable", tool.name
