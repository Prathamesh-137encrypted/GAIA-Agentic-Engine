"""Unit tests for read-only PostgreSQL + pgvector FarmDataProvider and schema mappings."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from gaia.providers.farm_data.postgres import (
    PostgresFarmDataProvider,
    PostgresSchemaMapping,
    _assert_select_only,
)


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


class _RecordingConnection:
    def __init__(self, engine: _RecordingEngine) -> None:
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
        if self._engine.raise_on_data_query and not sql_text.startswith(("SET ", "SELECT set_config")):
            raise self._engine.raise_on_data_query
        if sql_text.startswith(("SET ", "SELECT set_config", "SELECT 1 AS ok")):
            return _FakeResult([{"ok": 1}])
        return _FakeResult(self._engine.next_rows)


class _RecordingEngine:
    def __init__(self, next_rows: list[dict[str, Any]] | None = None, raise_exc: Exception | None = None) -> None:
        self.dialect = type("Dialect", (), {"name": "postgresql"})()
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self.next_rows = next_rows if next_rows is not None else []
        self.raise_on_data_query = raise_exc
        self.disposed = False

    def connect(self) -> _RecordingConnection:
        return _RecordingConnection(self)

    def dispose(self) -> None:
        self.disposed = True


def _full_schema() -> PostgresSchemaMapping:
    return PostgresSchemaMapping(
        telemetry_view="analytics.v_sensor_readings",
        telemetry_farm_col="farm_id",
        telemetry_plot_col="plot_id",
        telemetry_sensor_col="sensor_name",
        telemetry_time_col="recorded_at",
        telemetry_value_col="reading_value",
        telemetry_unit_col="unit",
        telemetry_quality_col="quality_status",
        coverage_view="analytics.v_device_coverage",
        coverage_farm_col="farm_id",
        coverage_plot_col="plot_id",
        coverage_device_col="device_id",
        coverage_sensor_col="sensor_name",
        coverage_status_col="status",
        coverage_last_seen_col="last_seen_at",
        coverage_completeness_col="completeness_pct",
        coverage_missing_count_col="missing_count",
        coverage_disabled_col="disabled",
        knowledge_view="rag.v_knowledge_chunks",
        knowledge_id_col="chunk_id",
        knowledge_farm_col="farm_id",
        knowledge_plot_col="plot_id",
        knowledge_source_type_col="source_type",
        knowledge_title_col="title",
        knowledge_content_col="content",
        knowledge_embedding_col="embedding",
        knowledge_embedding_model_col="embedding_model",
        knowledge_embedding_version_col="embedding_version",
        knowledge_time_col="recorded_at",
        knowledge_metadata_col="metadata",
    )


def test_schema_mapping_defaults_unconfigured_and_rejects_sql_injection() -> None:
    empty = PostgresSchemaMapping()
    assert empty.is_telemetry_ready() is False
    assert empty.is_coverage_ready() is False
    assert empty.is_semantic_ready() is False

    valid = _full_schema()
    assert valid.is_telemetry_ready() is True
    assert valid.is_coverage_ready() is True
    assert valid.is_semantic_ready() is True

    for bad_ident in ("readings; DROP TABLE users", "1bad", "a--b", "a.b.c", "col name"):
        with pytest.raises(ValueError, match="Unsafe or invalid SQL identifier"):
            PostgresSchemaMapping(telemetry_view=bad_ident)


def test_select_only_guard_and_url_validation() -> None:
    _assert_select_only("SELECT 1 AS ok")
    for forbidden in (
        "INSERT INTO t VALUES (1)",
        "UPDATE t SET x=1",
        "DELETE FROM t",
        "SELECT * FROM t; DROP TABLE t",
        "SELECT * FROM t WHERE x = 1; --",
    ):
        with pytest.raises(PermissionError):
            _assert_select_only(forbidden)

    with pytest.raises(ValueError, match="PostgreSQL driver"):
        PostgresFarmDataProvider(database_url="sqlite:///P:/gaia/local.db")


def test_unconfigured_db_and_independent_schema_readiness() -> None:
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=6)

    no_db = PostgresFarmDataProvider(database_url=None)
    assert no_db.is_telemetry_configured() == (False, "farm_db_not_configured")
    assert no_db.is_semantic_configured() == (False, "farm_db_not_configured")
    assert no_db.is_coverage_configured() == (False, "farm_db_not_configured")
    assert asyncio.run(no_db.check_connection()) == (False, "farm_db_not_configured")

    tel_res = asyncio.run(
        no_db.query_telemetry(
            farm_id="farm_1",
            plot_id=None,
            sensor_names=["soil_moisture"],
            start_time=start,
            end_time=now,
            aggregate="summary",
            window_minutes=None,
        )
    )
    assert tel_res.status == "unavailable"
    assert tel_res.reason_code == "farm_db_not_configured"

    # Engine present, but schema unconfigured -> backend_schema_not_configured
    no_schema_prov = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://ro:pass@localhost:5432/gaia",
        engine=_RecordingEngine(),
    )
    assert no_schema_prov.is_telemetry_configured() == (False, "backend_schema_not_configured")
    sem_res = asyncio.run(
        no_schema_prov.semantic_search(
            farm_id="farm_1",
            plot_id=None,
            query_vector=[0.1, 0.2],
            embedding_model="BAAI/bge-m3",
            embedding_version="1.0",
            distance_metric="cosine",
            source_types=None,
            time_start=None,
            time_end=None,
            top_k=5,
        )
    )
    assert sem_res.status == "unavailable"
    assert sem_res.reason_code == "backend_schema_not_configured"

    # SQL telemetry & coverage work independently when knowledge vector columns are omitted
    sql_only_schema = PostgresSchemaMapping(
        telemetry_view="analytics.v_sensor_readings",
        telemetry_farm_col="farm_id",
        telemetry_sensor_col="sensor_name",
        telemetry_time_col="recorded_at",
        telemetry_value_col="reading_value",
        coverage_view="analytics.v_device_coverage",
        coverage_farm_col="farm_id",
        coverage_status_col="status",
    )
    sql_only_prov = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://ro:pass@localhost:5432/gaia",
        schema=sql_only_schema,
        engine=_RecordingEngine(),
    )
    assert sql_only_prov.is_telemetry_configured() == (True, None)
    assert sql_only_prov.is_coverage_configured() == (True, None)
    assert sql_only_prov.is_semantic_configured() == (False, "backend_schema_not_configured")


def test_readonly_session_rls_parameterized_telemetry_and_pgvector_sql() -> None:
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=12)

    tel_rows = [
        {
            "sensor_name": "humidity",
            "window_start": start.isoformat(),
            "mean_value": None,
            "min_value": None,
            "max_value": None,
            "stddev_value": None,
            "reading_count": 0,
            "first_value": None,
            "last_value": None,
            "unit": "%",
            "non_ok_count": 4,
            "quality_status": "offline",
        }
    ]
    eng = _RecordingEngine(next_rows=tel_rows)
    prov = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://ro:pass@localhost:5432/gaia",
        schema=_full_schema(),
        statement_timeout_ms=3500,
        enable_rls_context=True,
        engine=eng,
    )

    res = asyncio.run(
        prov.query_telemetry(
            farm_id="farm_1",
            plot_id="plot_a",
            sensor_names=["humidity", "soil_moisture"],
            start_time=start,
            end_time=now,
            aggregate="summary",
            window_minutes=60,
        )
    )
    assert res.status == "ok"
    assert res.query_mode == "window"
    assert res.coverage_status == "offline"
    assert res.observation_count == 0
    assert res.series[0]["mean_value"] is None

    stmts = [sql for sql, _ in eng.executed]
    assert "SET TRANSACTION READ ONLY" in stmts
    assert "SET LOCAL statement_timeout = 3500" in stmts
    assert ("SELECT set_config('app.current_farm_id', :farm_id, true)", {"farm_id": "farm_1"}) in eng.executed
    assert ("SELECT set_config('app.current_plot_id', :plot_id, true)", {"plot_id": "plot_a"}) in eng.executed

    data_sql, data_params = eng.executed[-1]
    assert '"analytics"."v_sensor_readings"' in data_sql
    assert "date_bin(INTERVAL '60 minutes'" in data_sql
    assert "STDDEV_SAMP(" in data_sql
    assert "ARRAY_AGG(" in data_sql
    assert "CASE WHEN" in data_sql
    assert data_params["farm_id"] == "farm_1"
    assert data_params["plot_id"] == "plot_a"
    assert data_params["s_0"] == "humidity"
    assert data_params["s_1"] == "soil_moisture"

    # Test pgvector semantic search SQL & distance operator
    eng.executed.clear()
    eng.next_rows = [
        {
            "id": "chunk_1",
            "source_type": "farmer_log",
            "title": "Field Note",
            "content": "Yellow halo observed on lower cotton leaves.",
            "recorded_at": now.isoformat(),
            "metadata": '{"crop":"Cotton"}',
            "similarity_score": 0.91234,
        }
    ]
    sem_res = asyncio.run(
        prov.semantic_search(
            farm_id="farm_1",
            plot_id="plot_a",
            query_vector=[0.6, 0.8],
            embedding_model="BAAI/bge-m3",
            embedding_version="1.0",
            distance_metric="cosine",
            source_types=["farmer_log"],
            time_start=start,
            time_end=now,
            top_k=3,
        )
    )
    assert sem_res.status == "ok"
    assert len(sem_res.chunks) == 1
    assert sem_res.chunks[0]["score"] == 0.9123
    assert sem_res.chunks[0]["metadata"] == {"crop": "Cotton"}

    sem_sql, sem_params = eng.executed[-1]
    assert '"rag"."v_knowledge_chunks"' in sem_sql
    assert "<=> CAST(:qvec AS vector)" in sem_sql
    assert sem_params["emb_model"] == "BAAI/bge-m3"
    assert sem_params["emb_version"] == "1.0"
    assert sem_params["top_k"] == 3
    assert sem_params["st_0"] == "farmer_log"


def test_db_errors_and_timeouts_are_sanitized_without_dsn_leak() -> None:
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=2)

    conn_err = OperationalError(
        "SELECT 1",
        {},
        Exception("could not connect to server at postgresql+psycopg://secret_user:top_secret_pw@db.internal:5432/gaia"),
    )
    eng_conn = _RecordingEngine(raise_exc=conn_err)
    prov_conn = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://secret_user:top_secret_pw@db.internal:5432/gaia",
        schema=_full_schema(),
        engine=eng_conn,
    )
    res_conn = asyncio.run(
        prov_conn.get_coverage(farm_id="farm_1", plot_id=None, device_id=None, start_time=start, end_time=now)
    )
    assert res_conn.status == "unavailable"
    assert res_conn.reason_code == "farm_db_connection_error"
    assert "top_secret_pw" not in (res_conn.message or "")
    assert "postgresql://[REDACTED]" in (res_conn.message or "")

    eng_to = _RecordingEngine(raise_exc=RuntimeError("QueryCanceled: canceling statement due to statement timeout"))
    prov_to = PostgresFarmDataProvider(
        database_url="postgresql+psycopg://ro:pass@localhost:5432/gaia",
        schema=_full_schema(),
        engine=eng_to,
    )
    res_to = asyncio.run(
        prov_to.query_telemetry(
            farm_id="farm_1",
            plot_id=None,
            sensor_names=["soil_moisture"],
            start_time=start,
            end_time=now,
            aggregate="raw",
            window_minutes=None,
        )
    )
    assert res_to.status == "unavailable"
    assert res_to.reason_code == "farm_db_query_timeout"
