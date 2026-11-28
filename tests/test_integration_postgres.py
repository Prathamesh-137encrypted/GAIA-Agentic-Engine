r"""Opt-in end-to-end integration tests against a live Backend PostgreSQL + pgvector database.

Skipped by default so unit and API suites run cleanly without PostgreSQL running.
Once Docker/PostgreSQL + Backend Alembic migrations + `provision_agent_reader.sql` + `seed_dev_data.py` run:
  $env:GAIA_RUN_PG_INTEGRATION = "1"
  $env:GAIA_FARM_DATABASE_URL = "postgresql+psycopg://gaia_agent_reader:<pass>@127.0.0.1:5434/gaia_backend"
  $env:GAIA_FARM_SCHEMA_JSON = ...  # or individual GAIA_PG_* variables from docs/agent_integration.md
  P:\gaia\venv\Scripts\python.exe -m pytest -m integration -k postgres -v
"""

from __future__ import annotations

import asyncio
import io
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from PIL import Image

from gaia.agents.agent_a.schemas import AgentAChatRequest
from gaia.agents.agent_context import AgentContext
from gaia.config import Settings, get_settings
from gaia.container import Container
from gaia.pipeline_b.schemas import TrustedBackendContext
from gaia.providers.farm_data.postgres import (
    PostgresFarmDataProvider,
    PostgresSchemaMapping,
)
from gaia.services.vision_diagnosis import VisionDiagnosisService
from gaia.tools.farm.context import FarmContextTool
from gaia.tools.farm.coverage import FarmCoverageTool
from gaia.tools.farm.semantic_search import FarmSemanticSearchTool
from gaia.tools.farm.telemetry_query import FarmTelemetryQueryTool
from gaia_vlm.serve import create_app


def _backend_preset_schema() -> PostgresSchemaMapping:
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
        telemetry_metadata_col="calibration_metadata",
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
        windows_metadata_col="coverage_metadata",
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


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (96, 96), (40, 125, 50)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.integration
def test_live_postgres_readonly_connectivity_and_tools(tmp_path: Path) -> None:
    if os.getenv("GAIA_RUN_PG_INTEGRATION") != "1" or not os.getenv("GAIA_FARM_DATABASE_URL"):
        pytest.skip("Set GAIA_RUN_PG_INTEGRATION=1 and GAIA_FARM_DATABASE_URL to run PostgreSQL integration check.")

    settings = get_settings()
    schema = settings.farm_schema if settings.farm_schema.is_telemetry_ready() else _backend_preset_schema()
    farm_id = os.getenv("GAIA_PG_TEST_FARM_ID", "farm_demo_1")
    plot_id = os.getenv("GAIA_PG_TEST_PLOT_ID", "plot_north_1")

    prov = PostgresFarmDataProvider(
        database_url=settings.farm_database_url,
        schema=schema,
        pool_size=settings.farm_db_pool_size,
        max_overflow=settings.farm_db_max_overflow,
        statement_timeout_ms=settings.farm_db_statement_timeout_ms,
        enable_rls_context=settings.farm_db_enable_rls,
    )
    try:
        # 1. Read-only connectivity, view catalog, pgvector extension & session settings
        connected, reason = asyncio.run(prov.check_connection())
        assert connected is True, f"PostgreSQL connection failed: {reason}"
        assert prov.is_raw_telemetry_configured() == (True, None)
        assert prov.is_windows_configured() == (True, None)
        assert prov.is_coverage_configured() == (True, None)
        assert prov.is_lexical_configured() == (True, None)
        assert prov.is_semantic_configured() == (True, None)

        session_rows = prov._run_readonly_sync(
            "SELECT current_user AS usr, current_database() AS db, "
            "current_setting('transaction_read_only') AS ro, "
            "current_setting('statement_timeout') AS st_timeout",
            {},
        )
        assert session_rows[0]["usr"] == "gaia_agent_reader"
        assert session_rows[0]["ro"] == "on"
        assert session_rows[0]["st_timeout"] in {"5s", "5000ms"}

        ext_rows = prov._run_readonly_sync(
            "SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector', 'pg_trgm')",
            {},
        )
        exts = {r["extname"]: r["extversion"] for r in ext_rows}
        assert "vector" in exts and "pg_trgm" in exts

        vec_dist = prov._run_readonly_sync(
            "SELECT ('[1,2,3]'::vector <-> '[1,2,4]'::vector) AS d",
            {},
        )
        assert vec_dist[0]["d"] == pytest.approx(1.0)

        view_rows = prov._run_readonly_sync(
            "SELECT table_name FROM information_schema.views WHERE table_schema = 'public'",
            {},
        )
        views = {r["table_name"] for r in view_rows}
        assert {
            "agent_raw_telemetry_v",
            "agent_sensor_windows_v",
            "agent_sensor_coverage_v",
            "agent_knowledge_chunks_v",
        }.issubset(views)

        # 2. Enforce Python SELECT-only guard AND PostgreSQL role write/base-table restrictions
        with pytest.raises(PermissionError):
            prov._run_readonly_sync("DELETE FROM sensor_readings", {})

        assert prov._engine is not None
        with prov._engine.connect() as raw_conn:
            for bad_sql in (
                "SELECT count(*) FROM sensor_readings",
                "INSERT INTO farms (id, name, region, timezone, metadata, created_at, updated_at) "
                "VALUES ('x','x','x','UTC','{}'::jsonb, now(), now())",
                "UPDATE sensor_readings SET value = 0",
                "DELETE FROM agent_raw_telemetry_v",
                "CREATE TABLE unauthorized_engine_tbl (id int)",
            ):
                with pytest.raises(sa.exc.DBAPIError):
                    with raw_conn.begin():
                        raw_conn.execute(sa.text(bad_sql))

            # Cross-farm and empty-GUC isolation against agent_raw_telemetry_v
            no_guc = raw_conn.execute(sa.text("SELECT count(*) FROM agent_raw_telemetry_v")).scalar_one()
            assert no_guc == 0
            raw_conn.rollback()
            with raw_conn.begin():
                raw_conn.execute(sa.text("SELECT set_config('app.current_farm_id', 'other_farm_999', true)"))
                other_cnt = raw_conn.execute(sa.text("SELECT count(*) FROM agent_raw_telemetry_v")).scalar_one()
                assert other_cnt == 0

        ctx = AgentContext(
            request_id="pg_int_1",
            user_id="dev_farmer_1",
            requested_farm_id=farm_id,
            authorized_farm_id=farm_id,
            authorized_plot_id=plot_id,
            farm_authorized=True,
            language="en",
        )
        now = datetime.now(timezone.utc)
        start = now - timedelta(hours=36)

        # 3. Telemetry tool across raw + precomputed windows + every aggregate mode matching SQL truth
        tel_tool = FarmTelemetryQueryTool(provider=prov)
        r_raw, _ = asyncio.run(
            tel_tool.execute(
                ctx,
                {
                    "farm_id": farm_id,
                    "plot_id": plot_id,
                    "sensor_names": ["temperature", "humidity", "soil_moisture", "mq_5", "ultrasonic", "battery_v"],
                    "start_time": start,
                    "end_time": now,
                    "aggregate": "raw",
                },
            )
        )
        assert r_raw.status == "success"
        assert 0 < len(r_raw.data["series"]) <= 500

        r_sum, _ = asyncio.run(
            tel_tool.execute(
                ctx,
                {
                    "farm_id": farm_id,
                    "plot_id": plot_id,
                    "sensor_names": ["soil_moisture", "temperature", "humidity"],
                    "start_time": start,
                    "end_time": now,
                    "aggregate": "summary",
                },
            )
        )
        assert r_sum.status == "success"
        sum_map = {row["sensor_name"]: row for row in r_sum.data["series"]}
        assert sum_map["soil_moisture"]["reading_count"] >= 4

        for agg_mode in ("avg", "mean", "min", "max", "stddev", "count", "first", "last"):
            r_agg, _ = asyncio.run(
                tel_tool.execute(
                    ctx,
                    {
                        "farm_id": farm_id,
                        "plot_id": plot_id,
                        "sensor_names": ["soil_moisture"],
                        "start_time": start,
                        "end_time": now,
                        "aggregate": agg_mode,
                    },
                )
            )
            assert r_agg.status == "success", f"Aggregate mode {agg_mode!r} failed"
            assert r_agg.data["series"][0]["reading_count"] == sum_map["soil_moisture"]["reading_count"]

        # Independent direct SQL check across 72h for seeded soil_moisture (6, 40.7333%, 38.5..42.5) and humidity (7, 69.0%, 64..74)
        start_72 = now - timedelta(hours=72)
        for expected_sensor, exp_cnt, exp_avg, exp_min, exp_max in (
            ("soil_moisture", 6, 40.7333, 38.5, 42.5),
            ("humidity", 7, 69.0, 64.0, 74.0),
        ):
            r_s, _ = asyncio.run(
                tel_tool.execute(
                    ctx,
                    {
                        "farm_id": farm_id,
                        "plot_id": plot_id,
                        "sensor_names": [expected_sensor],
                        "start_time": start_72,
                        "end_time": now,
                        "aggregate": "summary",
                    },
                )
            )
            assert r_s.status == "success"
            row_s = r_s.data["authoritative_summaries"][0]
            assert row_s["reading_count"] == exp_cnt
            assert row_s["mean_value"] == pytest.approx(exp_avg, abs=1e-4)
            assert row_s["min_value"] == pytest.approx(exp_min, abs=1e-4)
            assert row_s["max_value"] == pytest.approx(exp_max, abs=1e-4)

            # Even with window_minutes=15, authoritative_summaries retains weighted/raw rollup (not unweighted window mean)
            r_w, _ = asyncio.run(
                tel_tool.execute(
                    ctx,
                    {
                        "farm_id": farm_id,
                        "plot_id": plot_id,
                        "sensor_names": [expected_sensor],
                        "start_time": start_72,
                        "end_time": now,
                        "window_minutes": 15,
                    },
                )
            )
            assert r_w.status == "success"
            assert r_w.data["authoritative_summaries"][0]["reading_count"] == exp_cnt
            assert r_w.data["authoritative_summaries"][0]["mean_value"] == pytest.approx(exp_avg, abs=1e-4)

        # Independent direct SQL check on soil_moisture valid readings inside agent_raw_telemetry_v
        direct_sm = prov._run_readonly_sync(
            "SELECT count(*)::int AS cnt, avg(value) AS avg_v, min(value) AS min_v, max(value) AS max_v "
            "FROM public.agent_raw_telemetry_v "
            "WHERE farm_id = :fid AND plot_id = :pid AND sensor_name = 'soil_moisture' "
            "  AND recorded_at >= :st AND recorded_at <= :et AND quality_status = 'ok' AND value IS NOT NULL",
            {"fid": farm_id, "pid": plot_id, "st": start, "et": now},
            farm_id=farm_id,
            plot_id=plot_id,
        )[0]
        assert sum_map["soil_moisture"]["reading_count"] == direct_sm["cnt"]
        assert sum_map["soil_moisture"]["mean_value"] == pytest.approx(direct_sm["avg_v"], rel=1e-4)
        assert sum_map["soil_moisture"]["min_value"] == pytest.approx(direct_sm["min_v"], rel=1e-4)
        assert sum_map["soil_moisture"]["max_value"] == pytest.approx(direct_sm["max_v"], rel=1e-4)

        # 4. Coverage tool against live agent_sensor_coverage_v (non-numeric missing/disabled never coerced to 0)
        cov_tool = FarmCoverageTool(provider=prov)
        r_cov, _ = asyncio.run(
            cov_tool.execute(
                ctx,
                {"farm_id": farm_id, "plot_id": plot_id, "start_time": start, "end_time": now},
            )
        )
        assert r_cov.status == "success"
        assert len(r_cov.data["devices"]) == 9
        assert r_cov.data["overall_status"] == "offline"
        assert r_cov.data["raw_status_summary"].get("offline", 0) == 9
        assert r_cov.data["disabled_count"] >= 3
        assert r_cov.data["offline_windows"] > 0
        assert r_cov.data["currently_disabled_sensors"] == []
        assert "soil_moisture_adc" in r_cov.data["historically_disabled_sensors"]
        assert "mq2" in r_cov.data["missing_only_sensors"]
        assert "mq2" not in r_cov.data["currently_disabled_sensors"]
        # Missing sensor data (mq2 has 0 readings) must never be fabricated as 0.0
        r_mq2, _ = asyncio.run(
            tel_tool.execute(
                ctx,
                {
                    "farm_id": farm_id,
                    "plot_id": plot_id,
                    "sensor_names": ["mq2"],
                    "start_time": start,
                    "end_time": now,
                    "aggregate": "summary",
                },
            )
        )
        assert r_mq2.status == "empty" or (
            r_mq2.data["series"][0]["reading_count"] == 0 and r_mq2.data["series"][0]["mean_value"] is None
        )

        # 5. Semantic tool: stays unavailable while embedder unconfigured; lexical search works on real PG FTS
        sem_tool = FarmSemanticSearchTool(provider=prov, embedder=None, embedding_config=settings.embedding_config())
        r_sem, _ = asyncio.run(
            sem_tool.execute(ctx, {"farm_id": farm_id, "plot_id": plot_id, "query": "cotton bacterial blight"})
        )
        assert r_sem.status == "unavailable"
        assert r_sem.reason_code == "embedding_model_not_configured"

        lex_en = asyncio.run(
            prov.lexical_search(
                farm_id=farm_id,
                plot_id=plot_id,
                query_text="Cotton Scouting",
                language="en",
            )
        )
        assert lex_en.status == "ok" and lex_en.lexical_used is True and lex_en.vector_used is False
        assert lex_en.lexical_capability["pg_fts_config"] == "english"

        lex_mr = asyncio.run(
            prov.lexical_search(
                farm_id=farm_id,
                plot_id=None,
                query_text="दव आर्द्रता",
                language="mr",
            )
        )
        assert lex_mr.lexical_capability["stemmer_available"] is False
        assert lex_mr.lexical_capability["pg_fts_config"] == "simple"

        # 6. Combined FarmContextTool succeeds on SQL telemetry + coverage when embeddings unconfigured
        fc_tool = FarmContextTool(telemetry_tool=tel_tool, semantic_tool=sem_tool, coverage_tool=cov_tool)
        r_fc, _ = asyncio.run(fc_tool.execute(ctx, {"farm_id": farm_id, "plot_id": plot_id, "lookback_hours": 36}))
        assert r_fc.status == "success"
        assert r_fc.data["sensor_observations"] is not None
        assert r_fc.data["coverage_and_quality"] is not None
        assert any("embedding_model_not_configured" in w for w in r_fc.data["warnings"])

        # 7. Engine /readiness + /capabilities + Agent A with live PG (text LLM unconfigured)
        cfg = Settings(
            farm_database_url=settings.farm_database_url,
            farm_schema=schema,
            service_auth_token="pg-integration-token",
            text_llm_routing_mode="none",
            text_llm_provider="none",
        )
        container = Container.build(settings=cfg, farm_provider=prov, text_llm_provider=None)
        client = TestClient(create_app(container=container))
        read_res = client.get("/readiness").json()
        assert read_res["farm_data"]["connected"] is True
        assert read_res["farm_data"]["raw_telemetry_configured"] is True
        assert read_res["farm_data"]["precomputed_windows_configured"] is True
        assert read_res["farm_data"]["coverage_configured"] is True
        assert read_res["farm_data"]["lexical_configured"] is True
        assert read_res["farm_data"]["semantic_configured"] is True
        assert read_res["embedder"]["configured"] is False
        assert read_res["farm_data"]["semantic_search_ready"] is False
        assert read_res["agents"] == {"agent_b": True, "agent_a": False}

        caps_res = client.get("/capabilities").json()
        assert caps_res["agent_a_operational"] is False
        assert "agent_b" in caps_res["agents"]

        req_a = AgentAChatRequest(
            request_id="pg_int_agent_a",
            session_id="pg_sess_1",
            mode="query_my_farm",
            language="en",
            message="What was the average soil moisture yesterday?",
            trusted_context=TrustedBackendContext(
                user_id="dev_farmer_1",
                farm_id=farm_id,
                plot_id=plot_id,
                farm_authorized=True,
            ),
        )
        chat_res = client.post(
            "/internal/v1/agent-a/chat",
            headers={"X-GAIA-Service-Token": "pg-integration-token"},
            json=json.loads(req_a.model_dump_json()),
        )
        assert chat_res.status_code == 200
        assert chat_res.json()["status"] == "unavailable"
        assert "text_llm" in chat_res.json()["unavailable_integrations"]
    finally:
        prov.dispose()

    # 8. DB unavailability never breaks Agent B independent visual diagnosis pipeline
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    down_cfg = Settings(
        classifier_path=ckpt,
        adapter_dir=adapter,
        fallback_adapter_dir=adapter,
        farm_database_url="postgresql+psycopg://gaia_agent_reader:bad@127.0.0.1:59999/gaia_backend?connect_timeout=2",
        farm_schema=schema,
        service_auth_token="pg-integration-token",
    )
    stub_vis = VisionDiagnosisService(
        settings=down_cfg,
        predict_fn=lambda *a, **kw: {
            "raw_text": "{}",
            "vlm_valid_json": True,
            "parsed": {
                "plant": "Cotton",
                "health_status": "unhealthy",
                "condition": "Bacterial Blight",
                "confidence": 0.9,
                "image_quality": "good",
                "quality_metrics": {"image_quality": "good", "is_acceptable": True},
            },
        },
        classifier_factory=lambda p, d: type("StubClf", (), {"device": "cpu"})(),
        vlm_loader=lambda ad, bid, loc: (type("StubVLM", (), {"device": "cpu"})(), object()),
    )
    down_container = Container.build(settings=down_cfg, vision_service=stub_vis)
    try:
        with TestClient(create_app(container=down_container)) as down_client:
            diag_res = down_client.post(
                "/internal/v1/agent-b/diagnose",
                headers={"X-GAIA-Service-Token": "pg-integration-token"},
                files={"image": ("leaf.png", _png_bytes(), "image/png")},
                data={
                    "metadata": json.dumps(
                        {
                            "request_id": "pg_down_diag_1",
                            "trusted_context": {"user_id": "dev_farmer_1", "farm_id": "farm_demo_1", "farm_authorized": True},
                            "requested_actions": ["diagnosis", "farm_context"],
                            "allow_external_vision": False,
                        }
                    )
                },
            )
    finally:
        if isinstance(down_container.farm_provider, PostgresFarmDataProvider):
            down_container.farm_provider.dispose()
    assert diag_res.status_code == 200
    body = diag_res.json()
    assert body["canonical_diagnosis"]["plant"] == "Cotton"
    assert body["canonical_diagnosis"]["condition"] == "Bacterial Blight"
    assert body["status"] in {"completed", "partial"}
