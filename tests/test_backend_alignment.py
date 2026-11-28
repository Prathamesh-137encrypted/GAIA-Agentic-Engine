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
from gaia.providers.farm_data.postgres import PostgresFarmDataProvider, PostgresSchemaMapping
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
