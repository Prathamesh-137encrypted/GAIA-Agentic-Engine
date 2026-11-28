"""Tests verifying Engine alignment with Backend views, sensor registry, hybrid RRF, and readiness."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from gaia.agents.agent_context import AgentContext
from gaia.config import Settings
from gaia.container import Container
from gaia.providers.embedder import EmbeddingConfig
from gaia.providers.farm_data.postgres import (
    PostgresFarmDataProvider,
    PostgresSchemaMapping,
)
from gaia.services.vision_diagnosis import VisionDiagnosisService
from gaia.tools.farm.context import FarmContextTool
from gaia.tools.farm.coverage import FarmCoverageTool
from gaia.tools.farm.semantic_search import FarmSemanticSearchTool
from gaia.tools.farm.telemetry_query import (
    ALLOWLISTED_SENSORS,
    FarmTelemetryQueryInput,
    FarmTelemetryQueryTool,
    normalize_sensor_key,
)
from gaia_vlm.serve import create_app


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeMappings:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def all(self) -> list[dict[str, Any]]:
        return self._rows


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def mappings(self) -> _FakeMappings:
        return _FakeMappings(self._rows)


class _ScriptedConnection:
    def __init__(self, engine: _ScriptedEngine) -> None:
        self._engine = engine

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def begin(self) -> _NullCtx:
        return _NullCtx()

    def execute(self, statement: Any, params: dict[str, Any] | None = None) -> _FakeResult:
        sql_text = getattr(statement, "text", str(statement))
        self._engine.executed.append((sql_text, dict(params or {})))
        if sql_text.startswith(("SET ", "SELECT set_config", "SELECT 1 AS ok")):
            return _FakeResult([{"ok": 1}])
        for substr, rows in self._engine.routes:
            if substr in sql_text:
                return _FakeResult(rows)
        return _FakeResult([])


class _ScriptedEngine:
    def __init__(self, routes: list[tuple[str, list[dict[str, Any]]]]) -> None:
        self.dialect = type("Dialect", (), {"name": "postgresql"})()
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self.routes = routes

    def connect(self) -> _ScriptedConnection:
        return _ScriptedConnection(self)

    def dispose(self) -> None:
        return None


def _backend_schema() -> PostgresSchemaMapping:
    return PostgresSchemaMapping(
        telemetry_view="public.agent_raw_telemetry_v",
        telemetry_farm_col="farm_id",
        telemetry_plot_col="plot_id",
        telemetry_device_col="device_id",
        telemetry_sensor_col="sensor_name",
        telemetry_time_col="recorded_at",
        telemetry_value_col="value",
        telemetry_unit_col="unit",
        telemetry_quality_col="quality_status",
        telemetry_calibration_col="calibration_version",
        windows_view="public.agent_sensor_windows_v",
        windows_farm_col="farm_id",
        windows_plot_col="plot_id",
        windows_device_col="device_id",
        windows_sensor_col="sensor_name",
        windows_start_col="window_start",
        windows_end_col="window_end",
        windows_count_col="count",
        windows_min_col="min_value",
        windows_max_col="max_value",
        windows_avg_col="avg_value",
        windows_std_col="std_value",
        windows_first_col="first_value",
        windows_last_col="last_value",
        windows_min_ts_col="min_ts",
        windows_max_ts_col="max_ts",
        windows_unit_col="unit",
        windows_quality_col="quality_status",
        coverage_view="public.agent_sensor_coverage_v",
        coverage_farm_col="farm_id",
        coverage_plot_col="plot_id",
        coverage_device_col="device_id",
        coverage_sensor_col="sensor_name",
        coverage_status_col="status",
        coverage_raw_status_col="raw_status",
        coverage_last_seen_col="last_seen_at",
        coverage_completeness_col="completeness_pct",
        coverage_missing_count_col="missing_count",
        coverage_disabled_col="disabled",
        coverage_disabled_count_col="disabled_count",
        coverage_offline_windows_col="offline_windows",
        coverage_time_col="window_time",
        knowledge_view="public.agent_knowledge_chunks_v",
        knowledge_id_col="id",
        knowledge_farm_col="farm_id",
        knowledge_plot_col="plot_id",
        knowledge_source_type_col="source_type",
        knowledge_source_id_col="source_id",
        knowledge_title_col="title",
        knowledge_content_col="content",
        knowledge_embedding_col="embedding",
        knowledge_embedding_model_col="embedding_model",
        knowledge_embedding_version_col="embedding_version",
        knowledge_embedding_dimensions_col="embedding_dimensions",
        knowledge_language_col="language",
        knowledge_time_col="time_start",
        knowledge_time_end_col="time_end",
        knowledge_metadata_col="metadata",
    )


def _ctx() -> AgentContext:
    return AgentContext(
        request_id="req_align",
        user_id="u1",
        requested_farm_id="farm_demo_1",
        authorized_farm_id="farm_demo_1",
        authorized_plot_id="plot_north_1",
        farm_authorized=True,
        language="mr",
    )


def test_sensor_allowlist_and_backend_aliases() -> None:
    expected = {
        "temperature",
        "humidity",
        "soil_moisture",
        "soil_moisture_adc",
        "mq2",
        "mq5",
        "mq6",
        "distance_cm",
        "battery_v",
    }
    assert ALLOWLISTED_SENSORS == expected
    assert normalize_sensor_key("air_temperature") == "temperature"
    assert normalize_sensor_key("MQ-5") == "mq5"
    assert normalize_sensor_key("ultrasonic") == "distance_cm"
    assert normalize_sensor_key("soil adc") == "soil_moisture_adc"
    assert normalize_sensor_key("unregistered_sensor") is None

    now = datetime.now(timezone.utc)
    parsed = FarmTelemetryQueryInput(
        farm_id="f1",
        sensor_names=["air_temperature", "mq-5", "ultrasonic"],
        start_time=now - timedelta(hours=1),
        end_time=now,
    )
    assert parsed.sensor_names == ["temperature", "mq5", "distance_cm"]

    with pytest.raises(ValueError, match="Unsupported sensors"):
        FarmTelemetryQueryInput(
            farm_id="f1",
            sensor_names=["rainfall_mm"],
            start_time=now - timedelta(hours=1),
            end_time=now,
        )


def test_precomputed_windows_and_partial_open_tail_without_date_bin() -> None:
    now = datetime(2026, 11, 28, 12, 20, 0, tzinfo=timezone.utc)
    ws = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)
    we = datetime(2026, 11, 28, 12, 15, 0, tzinfo=timezone.utc)

    eng = _ScriptedEngine(
        routes=[
            (
                '"public"."agent_sensor_windows_v"',
                [
                    {
                        "sensor_name": "soil_moisture",
                        "window_start": ws.isoformat(),
                        "window_end": we.isoformat(),
                        "reading_count": 2,
                        "mean_value": 40.0,
                        "min_value": 39.0,
                        "max_value": 41.0,
                        "stddev_value": 1.4142,
                        "first_value": 39.0,
                        "last_value": 41.0,
                        "unit": "%",
                        "quality_status": "ok",
                    }
                ],
            ),
            (
                '"public"."agent_raw_telemetry_v"',
                [
                    # Already inside closed window [12:00, 12:15) -> must NOT double-count!
                    {
                        "sensor_name": "soil_moisture",
                        "recorded_at": (ws + timedelta(minutes=5)).isoformat(),
                        "value": 39.0,
                        "unit": "%",
                        "quality_status": "ok",
                    },
                    # Unclosed partial tail reading at 12:18 -> MUST be merged cleanly!
                    {
                        "sensor_name": "soil_moisture",
                        "recorded_at": (we + timedelta(minutes=3)).isoformat(),
                        "value": 46.0,
                        "unit": "%",
                        "quality_status": "ok",
                    },
                ],
            ),
        ]
    )

    prov = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://gaia_agent_reader:pass@localhost:5432/gaia_backend",
        schema=_backend_schema(),
        engine=eng,
    )
    res = asyncio.run(
        FarmTelemetryQueryTool(provider=prov).execute(
            _ctx(),
            {
                "farm_id": "farm_demo_1",
                "plot_id": "plot_north_1",
                "sensor_names": ["soil_moisture"],
                "start_time": ws,
                "end_time": now,
                "aggregate": "avg",
            },
        )
    )
    assert res[0].status == "success"
    series = res[0].data["series"][0]
    # Weighted avg: (2 * 40.0 + 46.0) / 3 = 42.0
    assert series["reading_count"] == 3
    assert series["mean_value"] == 42.0
    assert series["min_value"] == 39.0
    assert series["max_value"] == 46.0
    assert series["first_value"] == 39.0
    assert series["last_value"] == 46.0
    assert series["includes_partial_open_readings"] is True
    assert series["open_readings_count"] == 1
    assert all("date_bin(" not in sql for sql, _ in eng.executed)


def test_coverage_preserves_backend_statuses_and_raw_status() -> None:
    now = datetime.now(timezone.utc)
    eng = _ScriptedEngine(
        routes=[
            (
                '"public"."agent_sensor_coverage_v"',
                [
                    {
                        "device_id": "dev_rover_001",
                        "sensor_name": "soil_moisture",
                        "status": "disabled",
                        "raw_status": "off",
                        "last_seen_at": now.isoformat(),
                        "completeness_pct": None,
                        "missing_count": 0,
                        "disabled": True,
                        "disabled_count": 12,
                        "offline_windows": 0,
                    },
                    {
                        "device_id": "dev_rover_001",
                        "sensor_name": "temperature",
                        "status": "invalid",
                        "raw_status": "invalid",
                        "last_seen_at": now.isoformat(),
                        "completeness_pct": 50.0,
                        "missing_count": 6,
                        "disabled": False,
                        "disabled_count": 0,
                        "offline_windows": 2,
                    },
                ],
            )
        ]
    )
    prov = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://gaia_agent_reader:pass@localhost:5432/gaia_backend",
        schema=_backend_schema(),
        engine=eng,
    )
    res, _ = asyncio.run(
        FarmCoverageTool(provider=prov).execute(
            _ctx(),
            {
                "farm_id": "farm_demo_1",
                "plot_id": "plot_north_1",
                "start_time": now - timedelta(hours=12),
                "end_time": now,
            },
        )
    )
    assert res.status == "success"
    assert res.data["disabled_sensors"] == ["soil_moisture"]
    assert res.data["disabled_count"] == 12
    assert res.data["offline_windows"] == 2
    assert res.data["raw_status_summary"] == {"off": 1, "invalid": 1}
    assert res.data["overall_status"] == "invalid"


def test_hybrid_rrf_multilingual_lexical_and_strict_unconfigured_embedder() -> None:
    eng = _ScriptedEngine(
        routes=[
            (
                "<=> CAST(:qvec AS vector)",
                [
                    {
                        "id": "diag_c1",
                        "source_type": "diagnosis",
                        "title": "Crop diagnosis Cotton",
                        "content": "Bacterial blight observed earlier",
                        "recorded_at": "2026-11-26T10:00:00+00:00",
                        "time_end": "2026-11-26T10:00:00+00:00",
                        "metadata": "{}",
                        "similarity_score": 0.91,
                    }
                ],
            ),
            (
                "to_tsvector('simple'::regconfig",
                [
                    {
                        "id": "note_mr1",
                        "source_type": "farm_note",
                        "title": "शेत नोंद",
                        "content": "कापूस पानांवर काळे डाग",
                        "recorded_at": "2026-11-26T11:00:00+00:00",
                        "time_end": None,
                        "metadata": "{}",
                        "similarity_score": 0.65,
                    },
                    {
                        "id": "diag_c1",
                        "source_type": "diagnosis",
                        "title": "Crop diagnosis Cotton",
                        "content": "Bacterial blight observed earlier",
                        "recorded_at": "2026-11-26T10:00:00+00:00",
                        "time_end": "2026-11-26T10:00:00+00:00",
                        "metadata": "{}",
                        "similarity_score": 0.40,
                    },
                ],
            ),
        ]
    )
    prov = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://gaia_agent_reader:pass@localhost:5432/gaia_backend",
        schema=_backend_schema(),
        engine=eng,
    )

    # 1. With unconfigured embedder, hybrid search MUST fail closed with embedding_model_not_configured
    tool_no_emb = FarmSemanticSearchTool(provider=prov, embedder=None, embedding_config=EmbeddingConfig())
    r_unavail, _ = asyncio.run(tool_no_emb.execute(_ctx(), {"farm_id": "farm_demo_1", "query": "कापूस"}))
    assert r_unavail.status == "unavailable"
    assert r_unavail.reason_code == "embedding_model_not_configured"

    # 2. With compatible embedder, runs RRF fusing vector + 'simple' multilingual FTS & discloses non-stemmer warning
    class _Emb:
        model_name = "test-embed"
        model_version = "1.0"
        dimensions = 4

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

    tool_ok = FarmSemanticSearchTool(
        provider=prov,
        embedder=_Emb(),
        embedding_config=EmbeddingConfig(model="test-embed", version="1.0", dimensions=4),
    )
    r_hyb, _ = asyncio.run(
        tool_ok.execute(_ctx(), {"farm_id": "farm_demo_1", "query": "कापूस डाग", "language": "mr"})
    )
    assert r_hyb.status == "success"
    assert r_hyb.data["vector_used"] is True
    assert r_hyb.data["lexical_used"] is True
    assert r_hyb.data["lexical_capability"]["stemmer_available"] is False
    assert r_hyb.data["lexical_capability"]["pg_fts_config"] == "simple"
    assert any("lacks a native PostgreSQL stemmer" in w for w in r_hyb.data["warnings"])
    # 'diag_c1' ranked in BOTH vector (#1) and lexical (#2) so RRF ranks it first
    assert r_hyb.data["chunks"][0]["id"] == "diag_c1"

    # 3. FarmContextTool classifies Backend source_types properly (diagnosis -> historical_summaries, farm_note -> knowledge_chunks)
    ctx_tool = FarmContextTool(
        telemetry_tool=FarmTelemetryQueryTool(provider=prov),
        semantic_tool=tool_ok,
        coverage_tool=FarmCoverageTool(provider=prov),
    )
    r_fc, _ = asyncio.run(ctx_tool.execute(_ctx(), {"farm_id": "farm_demo_1", "query": "कापूस"}))
    assert r_fc.status == "success"
    assert len(r_fc.data["historical_summaries"]) == 1
    assert len(r_fc.data["knowledge_chunks"]) == 1


def test_readiness_granularity_never_claims_semantic_ready_from_db_alone(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    settings = Settings(classifier_path=ckpt, adapter_dir=adapter, fallback_adapter_dir=adapter)
    vis = VisionDiagnosisService(
        settings=settings,
        predict_fn=lambda *a, **kw: {"raw_text": "{}", "valid_json": True, "parsed": {}},
        classifier_factory=lambda p, d: type("Clf", (), {"device": "cpu"})(),
        vlm_loader=lambda ad, bid, loc: (type("VLM", (), {"device": "cpu"})(), object()),
    )

    eng = _ScriptedEngine(routes=[])
    prov = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://gaia_agent_reader:pass@localhost:5432/gaia_backend",
        schema=_backend_schema(),
        engine=eng,
    )
    # DB is connected + views configured, EXCEPT embedder is NOT configured
    c = Container.build(settings=settings, vision_service=vis, farm_provider=prov, embedder=None)
    client = TestClient(create_app(container=c))
    r = client.get("/readiness").json()
    assert r["farm_data"]["connected"] is True
    assert r["farm_data"]["raw_telemetry_configured"] is True
    assert r["farm_data"]["precomputed_windows_configured"] is True
    assert r["farm_data"]["lexical_configured"] is True
    assert r["farm_data"]["semantic_configured"] is True
    assert r["embedder"]["configured"] is False
    # CRITICAL INVARIANT: DB connection + pgvector view alone MUST NOT report semantic_search_ready=True!
    assert r["farm_data"]["semantic_search_ready"] is False
    assert r["providers"]["lexical_search"] is True


def test_unequal_window_weighted_aggregation_and_prose_grounding_safeguard() -> None:
    from gaia.agents.agent_a.assistant import FarmAssistantAgent
    from gaia.agents.agent_a.context import AgentAContext
    from gaia.agents.agent_a.schemas import AgentAChatRequest
    from gaia.agents.visual_agronomy import build_default_tool_registry
    from gaia.pipeline_b.schemas import TrustedBackendContext
    from gaia.providers.text_llm import (
        TextGenerationResponse,
        TextLLMProvider,
        TextMessage,
        ToolCallRequest,
    )

    now = datetime(2026, 11, 28, 18, 0, 0, tzinfo=timezone.utc)
    start = now - timedelta(hours=12)

    # 1. Unequal window counts: w1 has 10 readings @ 30.0 %, w2 has 2 readings @ 60.0 %
    #    Weighted avg = (10 * 30.0 + 2 * 60.0) / 12 = 35.0 %; unweighted avg = (30 + 60) / 2 = 45.0 %
    eng_unequal = _ScriptedEngine(
        routes=[
            (
                '"public"."agent_sensor_windows_v"',
                [
                    {
                        "sensor_name": "soil_moisture",
                        "window_start": (start + timedelta(hours=1)).isoformat(),
                        "window_end": (start + timedelta(hours=2)).isoformat(),
                        "reading_count": 10,
                        "mean_value": 30.0,
                        "min_value": 28.0,
                        "max_value": 32.0,
                        "stddev_value": 1.0,
                        "first_value": 29.0,
                        "last_value": 31.0,
                        "unit": "%",
                        "quality_status": "ok",
                    },
                    {
                        "sensor_name": "soil_moisture",
                        "window_start": (start + timedelta(hours=2)).isoformat(),
                        "window_end": (start + timedelta(hours=3)).isoformat(),
                        "reading_count": 2,
                        "mean_value": 60.0,
                        "min_value": 59.0,
                        "max_value": 61.0,
                        "stddev_value": 1.4142,
                        "first_value": 59.0,
                        "last_value": 61.0,
                        "unit": "%",
                        "quality_status": "ok",
                    },
                ],
            ),
            ('"public"."agent_raw_telemetry_v"', []),
        ]
    )
    prov_unequal = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://gaia_agent_reader:pass@localhost:5432/gaia_backend",
        schema=_backend_schema(),
        engine=eng_unequal,
    )
    tel_tool = FarmTelemetryQueryTool(provider=prov_unequal)
    res_sum, _ = asyncio.run(
        tel_tool.execute(
            _ctx(),
            {
                "farm_id": "farm_demo_1",
                "plot_id": "plot_north_1",
                "sensor_names": ["soil_moisture"],
                "start_time": start,
                "end_time": now,
                "aggregate": "summary",
            },
        )
    )
    assert res_sum.status == "success"
    s0 = res_sum.data["series"][0]
    assert s0["reading_count"] == 12
    assert s0["mean_value"] == 35.0
    assert s0["weighted_window_mean"] == 35.0
    assert s0["unweighted_window_mean"] == 45.0
    assert s0["min_value"] == 28.0
    assert s0["max_value"] == 61.0
    assert res_sum.data["authoritative_summaries"][0]["mean_value"] == 35.0

    # Even when window_minutes is specified, authoritative_summaries carries the exact weighted rollup
    res_win, _ = asyncio.run(
        tel_tool.execute(
            _ctx(),
            {
                "farm_id": "farm_demo_1",
                "plot_id": "plot_north_1",
                "sensor_names": ["soil_moisture"],
                "start_time": start,
                "end_time": now,
                "window_minutes": 60,
            },
        )
    )
    assert res_win.status == "success"
    assert len(res_win.data["series"]) == 2
    assert res_win.data["authoritative_summaries"][0]["mean_value"] == 35.0
    assert res_win.data["authoritative_summaries"][0]["unweighted_window_mean"] == 45.0

    # 2. Grounding safeguard fixes bogus prose average (e.g. 41.4% vs true 35.0%) while preserving valid time phrases
    class _ErraticMetricLLM(TextLLMProvider):
        provider_name = "mock_qwen"
        model_id = "qwen-test"
        supports_tool_calling = True

        def __init__(self, prose_answer: str, finding: str = "Mean was 41.4%") -> None:
            self._prose = prose_answer
            self._finding = finding
            self._turn = 0

        def is_configured(self) -> tuple[bool, str | None]:
            return True, None

        async def generate_chat(
            self,
            *,
            system_prompt: str,
            messages: list[TextMessage],
            tools: Any = None,
            response_format: str = "text",
            max_tokens: int = 900,
            temperature: float = 0.1,
            timeout_sec: float | None = None,
            contains_farm_context: bool = False,
        ) -> TextGenerationResponse:
            self._turn += 1
            if self._turn == 1:
                return TextGenerationResponse(
                    text="",
                    provider=self.provider_name,
                    model=self.model_id,
                    completion_status="tool_calls",
                    tool_calls=[
                        ToolCallRequest(
                            call_id="t1",
                            name="farm_telemetry_query",
                            arguments={"farm_id": "farm_demo_1", "sensor_names": ["soil_moisture"], "window_minutes": 15},
                        )
                    ],
                )
            return TextGenerationResponse(
                text='{"answer": "' + self._prose + '", "interpretation": "Checked windows.", "key_findings": ["' + self._finding + '"]}',
                provider=self.provider_name,
                model=self.model_id,
                completion_status="completed",
            )

        async def generate_text(self, **kw: Any) -> TextGenerationResponse:
            return await self.generate_chat(**kw)

    agent = FarmAssistantAgent(
        registry=build_default_tool_registry(farm_provider=prov_unequal),
        text_llm=_ErraticMetricLLM("The average soil moisture over the last 48 hours is 41.4%."),
    )
    req = AgentAChatRequest(
        request_id="req_ground_fix",
        mode="query_my_farm",
        language="en",
        lookback_hours=48,
        message="What is my average soil moisture?",
        trusted_context=TrustedBackendContext(
            user_id="dev_farmer_1",
            farm_id="farm_demo_1",
            plot_id="plot_north_1",
            farm_authorized=True,
        ),
    )
    out = asyncio.run(agent.run(context=AgentAContext.from_chat_request(req)))
    assert out.status == "completed"
    assert "41.4" not in out.answer
    assert "35.0 %" in out.answer
    assert "12 readings" in out.answer
    assert "45.0 %" in out.answer  # explicitly qualified unweighted comparison
    assert out.relevant_numerical_observations[0].mean_value == 35.0
    assert out.relevant_numerical_observations[0].weighted_window_mean == 35.0
    assert out.relevant_numerical_observations[0].unweighted_window_mean == 45.0
    assert any("Grounding safeguard corrected" in w for w in out.warnings)

    # Accurate average phrasing referencing lookback hours must NOT trigger false correction
    agent_ok = FarmAssistantAgent(
        registry=build_default_tool_registry(farm_provider=prov_unequal),
        text_llm=_ErraticMetricLLM("Average soil moisture over the last 48 hours was 35.0%.", finding="Mean was 35.0%"),
    )
    out_ok = asyncio.run(agent_ok.run(context=AgentAContext.from_chat_request(req)))
    assert "35.0%" in out_ok.answer
    assert not any("Grounding safeguard corrected" in w for w in out_ok.warnings)


def test_coverage_classification_distinguishes_disabled_offline_missing_and_unconfigured() -> None:
    from gaia.agents.agent_a.assistant import FarmAssistantAgent
    from gaia.agents.agent_a.context import AgentAContext
    from gaia.agents.agent_a.schemas import AgentAChatRequest
    from gaia.agents.visual_agronomy import build_default_tool_registry
    from gaia.pipeline_b.schemas import TrustedBackendContext
    from gaia.providers.text_llm import (
        TextGenerationResponse,
        TextLLMProvider,
        ToolCallRequest,
    )

    now = datetime(2026, 11, 28, 18, 0, 0, tzinfo=timezone.utc)
    eng = _ScriptedEngine(
        routes=[
            (
                '"public"."agent_sensor_coverage_v"',
                [
                    {
                        "device_id": "dev_rover_001",
                        "sensor_name": "soil_moisture",
                        "status": "offline",
                        "raw_status": "offline",
                        "last_seen_at": now.isoformat(),
                        "completeness_pct": 0.0,
                        "missing_count": 285,
                        "disabled": False,
                        "disabled_count": 1,
                        "offline_windows": 285,
                    },
                    {
                        "device_id": "dev_rover_001",
                        "sensor_name": "soil_moisture_adc",
                        "status": "disabled",
                        "raw_status": "off",
                        "last_seen_at": None,
                        "completeness_pct": None,
                        "missing_count": 0,
                        "disabled": True,
                        "disabled_count": 10,
                        "offline_windows": 0,
                    },
                    {
                        "device_id": "dev_rover_001",
                        "sensor_name": "mq2",
                        "status": "offline",
                        "raw_status": "offline",
                        "last_seen_at": None,
                        "completeness_pct": 0.0,
                        "missing_count": 285,
                        "disabled": False,
                        "disabled_count": 0,
                        "offline_windows": 285,
                    },
                    {
                        "device_id": "dev_rover_001",
                        "sensor_name": "temperature",
                        "status": "ok",
                        "raw_status": "ok",
                        "last_seen_at": now.isoformat(),
                        "completeness_pct": 92.0,
                        "missing_count": 2,
                        "disabled": False,
                        "disabled_count": 0,
                        "offline_windows": 0,
                    },
                    {
                        "device_id": "dev_rover_001",
                        "sensor_name": "battery_v",
                        "status": "weird_state",
                        "raw_status": "weird_state",
                        "last_seen_at": now.isoformat(),
                        "completeness_pct": None,
                        "missing_count": 0,
                        "disabled": False,
                        "disabled_count": 0,
                        "offline_windows": 0,
                    },
                ],
            )
        ]
    )
    prov = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://gaia_agent_reader:pass@localhost:5432/gaia_backend",
        schema=_backend_schema(),
        engine=eng,
    )
    cov_res, _ = asyncio.run(
        FarmCoverageTool(provider=prov).execute(
            _ctx(),
            {"farm_id": "farm_demo_1", "plot_id": "plot_north_1", "start_time": now - timedelta(hours=12), "end_time": now},
        )
    )
    assert cov_res.status == "success"
    data = cov_res.data
    assert data["currently_disabled_sensors"] == ["soil_moisture_adc"]
    assert data["disabled_sensors"] == ["soil_moisture_adc"]
    assert data["historically_disabled_sensors"] == ["soil_moisture"]
    assert "mq2" in data["offline_sensors"]
    assert "mq2" in data["missing_only_sensors"]
    assert "soil_moisture" not in data["missing_only_sensors"]  # had disabled_count=1
    states = {row["sensor_name"]: row["telemetry_state"] for row in data["sensor_classifications"]}
    assert states["soil_moisture_adc"] == "disabled"
    assert states["mq2"] == "offline"
    assert states["temperature"] == "missing_readings"
    assert states["battery_v"] == "unknown"

    # Empty table -> explicit no_reading / Unconfigured provider -> unavailable/farm_db_not_configured
    unconf_res, _ = asyncio.run(
        FarmCoverageTool(provider=None).execute(
            _ctx(),
            {"farm_id": "farm_demo_1", "plot_id": "plot_north_1", "start_time": now - timedelta(hours=12), "end_time": now},
        )
    )
    assert unconf_res.status == "unavailable" and unconf_res.reason_code == "farm_db_not_configured"

    # Agent A rejects LLM hallucination claiming mq2 is disabled
    class _BadCoverageLLM(TextLLMProvider):
        provider_name = "mock_qwen"
        model_id = "qwen-test"
        supports_tool_calling = True
        _turn = 0

        def is_configured(self) -> tuple[bool, str | None]:
            return True, None

        async def generate_chat(self, **kw: Any) -> TextGenerationResponse:
            self._turn += 1
            if self._turn == 1:
                return TextGenerationResponse(
                    text="",
                    provider=self.provider_name,
                    model=self.model_id,
                    completion_status="tool_calls",
                    tool_calls=[ToolCallRequest(call_id="c1", name="farm_coverage", arguments={"farm_id": "farm_demo_1"})],
                )
            return TextGenerationResponse(
                text='{"answer": "Sensors soil_moisture_adc and mq2 are disabled.", "interpretation": "mq2 is disabled", "key_findings": ["mq2 disabled"]}',
                provider=self.provider_name,
                model=self.model_id,
                completion_status="completed",
            )

        async def generate_text(self, **kw: Any) -> TextGenerationResponse:
            return await self.generate_chat(**kw)

    agent = FarmAssistantAgent(
        registry=build_default_tool_registry(farm_provider=prov),
        text_llm=_BadCoverageLLM(),
    )
    req = AgentAChatRequest(
        request_id="req_cov_ground",
        mode="query_my_farm",
        language="en",
        message="Check sensor coverage status.",
        trusted_context=TrustedBackendContext(
            user_id="dev_farmer_1",
            farm_id="farm_demo_1",
            plot_id="plot_north_1",
            farm_authorized=True,
        ),
    )
    out = asyncio.run(agent.run(context=AgentAContext.from_chat_request(req)))
    assert "Currently disabled sensors: soil_moisture_adc." in out.answer
    assert "Sensors with missing readings only (disabled=false, disabled_count=0): mq2, temperature." in out.answer
    assert any("Grounding safeguard corrected" in w for w in out.warnings)


def test_compact_tool_payload_and_farm_context_lexical_fallback() -> None:
    import json

    from gaia.agents.agent_a.assistant import (
        FarmAssistantAgent,
        _compact_tool_data_for_llm,
    )
    from gaia.agents.agent_a.context import AgentAContext
    from gaia.agents.agent_a.schemas import AgentAChatRequest
    from gaia.agents.visual_agronomy import build_default_tool_registry
    from gaia.pipeline_b.schemas import TrustedBackendContext
    from gaia.providers.text_llm import (
        TextGenerationResponse,
        TextLLMProvider,
        TextMessage,
        ToolCallRequest,
    )
    from gaia.tools.farm.context import FarmContextTool
    from gaia.tools.farm.semantic_search import FarmSemanticSearchTool

    now = datetime(2026, 11, 28, 18, 0, 0, tzinfo=timezone.utc)
    cov_rows = [
        {
            "sensor_name": s,
            "device_id": "rover_01",
            "status": "offline" if s == "mq2" else ("disabled" if s == "soil_moisture_adc" else "ok"),
            "raw_status": "missing" if s == "mq2" else ("off" if s == "soil_moisture_adc" else "ok"),
            "disabled": s == "soil_moisture_adc",
            "offline_windows": 2 if s == "mq2" else 0,
            "missing_count": 3 if s == "mq2" else 0,
            "disabled_count": 3 if s == "soil_moisture_adc" else 0,
            "completeness_pct": 0.0 if s in {"mq2", "soil_moisture_adc"} else 100.0,
            "last_seen_at": now.isoformat(),
        }
        for s in ("soil_moisture", "temperature", "humidity", "mq2", "mq5", "mq6", "soil_moisture_adc", "battery_v")
    ]
    eng = _ScriptedEngine(
        routes=[
            ('"public"."agent_sensor_coverage_v"', cov_rows),
            ("to_tsvector('simple'::regconfig", [
                {
                    "id": "chunk_note_1",
                    "source_type": "farm_note",
                    "title": "North Cotton Scouting Note",
                    "content": "[DEV SYNTHETIC FIXTURE] North Cotton Scouting Note: early spot observed.",
                    "recorded_at": now.isoformat(),
                    "time_end": now.isoformat(),
                    "metadata": "{}",
                    "similarity_score": 0.92,
                }
            ]),
            ('"public"."agent_sensor_windows_v"', []),
            ('"public"."agent_raw_telemetry_v"', []),
        ]
    )
    prov = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://gaia_agent_reader:pass@localhost:5432/gaia_backend",
        schema=_backend_schema(),
        engine=eng,
    )
    cov_tool = FarmCoverageTool(provider=prov)
    cov_res, _ = asyncio.run(
        cov_tool.execute(
            _ctx(),
            {"farm_id": "farm_demo_1", "plot_id": "plot_north_1", "start_time": now - timedelta(hours=12), "end_time": now},
        )
    )
    compact_cov = _compact_tool_data_for_llm("farm_coverage", cov_res.data)
    assert compact_cov is not None
    assert "devices" not in compact_cov
    assert len(compact_cov["sensor_classifications"]) == 8
    assert len(json.dumps(compact_cov)) < 2500

    # FarmSemanticSearchTool in default hybrid mode MUST still report embedding_model_not_configured
    sem_tool = FarmSemanticSearchTool(provider=prov, embedder=None)
    sem_res, _ = asyncio.run(
        sem_tool.execute(_ctx(), {"farm_id": "farm_demo_1", "plot_id": "plot_north_1", "query": "cotton scouting"})
    )
    assert sem_res.status == "unavailable"
    assert sem_res.reason_code == "embedding_model_not_configured"

    # FarmContextTool falls back cleanly to lexical retrieval while keeping warning
    fc_tool = FarmContextTool(semantic_tool=sem_tool, telemetry_tool=FarmTelemetryQueryTool(provider=prov), coverage_tool=cov_tool)
    fc_res, _ = asyncio.run(
        fc_tool.execute(_ctx(), {"farm_id": "farm_demo_1", "plot_id": "plot_north_1", "query": "cotton scouting"})
    )
    assert fc_res.status == "success"
    assert len(fc_res.data["knowledge_chunks"]) == 1
    assert any("embedding_model_not_configured" in w for w in fc_res.data["warnings"])

    # Agent A keeps serialized tool message within compact budget (<= 4500 chars)
    observed_tool_msgs: list[int] = []

    class _RecordingLLM(TextLLMProvider):
        provider_name = "mock_qwen"
        model_id = "qwen-test"
        supports_tool_calling = True
        _turn = 0

        def is_configured(self) -> tuple[bool, str | None]:
            return True, None

        async def generate_chat(self, *, messages: list[TextMessage], **kw: Any) -> TextGenerationResponse:
            self._turn += 1
            for m in messages:
                if m.role == "tool":
                    observed_tool_msgs.append(len(m.content))
            if self._turn == 1:
                return TextGenerationResponse(
                    text="",
                    provider=self.provider_name,
                    model=self.model_id,
                    completion_status="tool_calls",
                    tool_calls=[
                        ToolCallRequest(call_id="c1", name="farm_coverage", arguments={"farm_id": "farm_demo_1"}),
                        ToolCallRequest(call_id="c2", name="farm_context", arguments={"farm_id": "farm_demo_1", "query": "cotton scouting"}),
                    ],
                )
            return TextGenerationResponse(
                text='{"answer": "soil_moisture_adc is disabled; mq2 has missing readings.", "interpretation": "Checked.", "key_findings": ["soil_moisture_adc disabled"]}',
                provider=self.provider_name,
                model=self.model_id,
                completion_status="completed",
            )

        async def generate_text(self, **kw: Any) -> TextGenerationResponse:
            return await self.generate_chat(**kw)

    agent = FarmAssistantAgent(registry=build_default_tool_registry(farm_provider=prov), text_llm=_RecordingLLM())
    req = AgentAChatRequest(
        request_id="req_compact",
        mode="query_my_farm",
        language="en",
        message="Check disabled and missing sensors.",
        trusted_context=TrustedBackendContext(
            user_id="dev_farmer_1",
            farm_id="farm_demo_1",
            plot_id="plot_north_1",
            farm_authorized=True,
        ),
    )
    out = asyncio.run(agent.run(context=AgentAContext.from_chat_request(req)))
    assert out.text_generation_status == "applied"
    assert observed_tool_msgs and all(n <= 4500 for n in observed_tool_msgs)

