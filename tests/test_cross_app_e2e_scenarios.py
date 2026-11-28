"""In-process cross-repository wire integration tests between GAIA Backend and GAIA Agentic Engine.

Exercises both HTTP gateways end-to-end using the real GAIA Backend FastAPI app + SQLite seeded
development fixtures connected over httpx transports directly to the real GAIA Agentic Engine
FastAPI app (`gaia_vlm.serve.create_app`):
- Scenario A: Agent A farm telemetry / environmental change QA & multi-turn session persistence
- Scenario B: Agent B visual cotton diagnosis with Cotton___Bacterial_Blight.jpg + farm context

NOTE: Because live PostgreSQL/Docker is unavailable on the host, the Backend DB is SQLite seeded by
`scripts/seed_dev_data.py` (`[DEV SYNTHETIC FIXTURE]`), Vision/Text models use deterministic stubs
unless `GAIA_RUN_INTEGRATION=1`, and real pgvector/FTS SQL generation is verified separately in
`tests/test_backend_alignment.py` and opt-in `tests/test_integration_postgres.py`.
"""

from __future__ import annotations

import io
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from PIL import Image

from gaia.config import Settings as EngineSettings
from gaia.container import Container as EngineContainer
from gaia.providers.farm_data.base import (
    FarmDataProvider,
    ProviderCoverageResult,
    ProviderSemanticResult,
    ProviderTelemetryResult,
)
from gaia.providers.farm_data.postgres import LANGUAGE_LEXICAL_CAPABILITY
from gaia.providers.text_llm import TextGenerationResponse, TextLLMProvider, TextMessage
from gaia.services.vision_diagnosis import VisionDiagnosisService
from gaia_vlm.serve import create_app as create_engine_app


def _discover_backend_root() -> Path:
    if env_root := os.getenv("GAIA_BACKEND_ROOT"):
        return Path(env_root)
    parent = Path(__file__).resolve().parents[2]
    for candidate_name in ("GAIA-Backend", "gaia_backend"):
        candidate = parent / candidate_name
        if (candidate / "app" / "main.py").exists():
            return candidate
    return parent / "gaia_backend"


BACKEND_ROOT = _discover_backend_root()


def _ensure_backend_on_path() -> bool:
    if not (BACKEND_ROOT / "app" / "main.py").exists():
        return False
    root_str = str(BACKEND_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return True


class _SyncASGIBridge(httpx.BaseTransport):
    """Forwards synchronous httpx requests (Backend AgentWorkerTask) to an in-process ASGI app."""

    def __init__(self, asgi_client: TestClient) -> None:
        self._client = asgi_client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        target = request.url.raw_path.decode("ascii")
        resp = self._client.request(
            request.method,
            target,
            headers=dict(request.headers),
            content=request.read(),
        )
        return httpx.Response(
            status_code=resp.status_code,
            headers=resp.headers,
            content=resp.content,
            request=request,
        )


def _as_utc(val: Any) -> datetime:
    if isinstance(val, datetime):
        return val if val.tzinfo else val.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(val))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class _BackendSeededSqliteProvider(FarmDataProvider):
    """Read-only SQLite adapter reading actual seeded Backend rows into the Engine contract."""

    provider_name = "sqlite_backend_fixture"

    def __init__(self, engine: sa.Engine) -> None:
        self._engine = engine

    def is_telemetry_configured(self) -> tuple[bool, str | None]:
        return True, None

    def is_raw_telemetry_configured(self) -> tuple[bool, str | None]:
        return True, None

    def is_windows_configured(self) -> tuple[bool, str | None]:
        return True, None

    def is_semantic_configured(self) -> tuple[bool, str | None]:
        return False, "embedding_model_not_configured"

    def is_lexical_configured(self) -> tuple[bool, str | None]:
        return True, None

    def is_coverage_configured(self) -> tuple[bool, str | None]:
        return True, None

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
        with self._engine.connect() as conn:
            if aggregate == "raw":
                stmt = sa.text(
                    "SELECT sensor_name, recorded_at, value, unit, quality_status "
                    "FROM sensor_readings "
                    "WHERE farm_id = :fid "
                    "  AND (:pid IS NULL OR plot_id = :pid) "
                    "  AND recorded_at >= :st AND recorded_at <= :et "
                    "ORDER BY recorded_at DESC LIMIT 200"
                )
                rows = conn.execute(
                    stmt,
                    {"fid": farm_id, "pid": plot_id, "st": start_time, "et": end_time},
                ).mappings().all()
                series = [
                    {
                        "sensor_name": r["sensor_name"],
                        "recorded_at": _as_utc(r["recorded_at"]).isoformat(),
                        "value": float(r["value"]) if r["quality_status"] == "ok" and r["value"] is not None else None,
                        "unit": r["unit"],
                        "quality_status": r["quality_status"],
                    }
                    for r in rows
                    if r["sensor_name"] in sensor_names
                ]
                return ProviderTelemetryResult(
                    status="ok" if series else "empty",
                    farm_id=farm_id,
                    plot_id=plot_id,
                    query_mode="raw",
                    series=series,
                    coverage_status="recorded" if series else "no_reading",
                    observation_count=len(series),
                    time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
                )

            w_rows = conn.execute(
                sa.text(
                    "SELECT sensor_name, window_start, window_end, count, min_value, max_value, "
                    "       avg_value, first_value, last_value, unit, quality_status "
                    "FROM sensor_windows "
                    "WHERE farm_id = :fid "
                    "  AND (:pid IS NULL OR plot_id = :pid) "
                    "  AND window_end > :st AND window_start < :et "
                    "ORDER BY window_start ASC"
                ),
                {"fid": farm_id, "pid": plot_id, "st": start_time, "et": end_time},
            ).mappings().all()

            max_win_end: dict[str, datetime] = {}
            by_sensor_vals: dict[str, list[dict[str, Any]]] = {}
            for r in w_rows:
                sname = str(r["sensor_name"])
                if sname not in sensor_names:
                    continue
                we = _as_utc(r["window_end"])
                if sname not in max_win_end or we > max_win_end[sname]:
                    max_win_end[sname] = we
                by_sensor_vals.setdefault(sname, []).append(dict(r))

            raw_rows = conn.execute(
                sa.text(
                    "SELECT sensor_name, recorded_at, value, unit, quality_status "
                    "FROM sensor_readings "
                    "WHERE farm_id = :fid "
                    "  AND (:pid IS NULL OR plot_id = :pid) "
                    "  AND recorded_at >= :st AND recorded_at <= :et "
                    "ORDER BY recorded_at ASC"
                ),
                {"fid": farm_id, "pid": plot_id, "st": start_time, "et": end_time},
            ).mappings().all()

            tail_pts: dict[str, list[tuple[datetime, float, str | None]]] = {}
            for r in raw_rows:
                sname = str(r["sensor_name"])
                if sname not in sensor_names:
                    continue
                ts = _as_utc(r["recorded_at"])
                cutoff = max_win_end.get(sname)
                if cutoff is not None and ts <= cutoff:
                    continue
                if r["quality_status"] == "ok" and r["value"] is not None:
                    tail_pts.setdefault(sname, []).append((ts, float(r["value"]), r["unit"]))

            series_out: list[dict[str, Any]] = []
            for sname in sensor_names:
                win_items = by_sensor_vals.get(sname, [])
                tail = tail_pts.get(sname, [])
                total_cnt = sum(int(w["count"] or 0) for w in win_items if (w["count"] or 0) > 0) + len(tail)
                if total_cnt == 0:
                    continue
                weighted_sum = sum(
                    float(w["avg_value"]) * int(w["count"])
                    for w in win_items
                    if (w["count"] or 0) > 0 and w["avg_value"] is not None
                ) + sum(v for _, v, _ in tail)
                mins = [float(w["min_value"]) for w in win_items if w["min_value"] is not None] + [v for _, v, _ in tail]
                maxs = [float(w["max_value"]) for w in win_items if w["max_value"] is not None] + [v for _, v, _ in tail]
                first_v = next((float(w["first_value"]) for w in win_items if w["first_value"] is not None), None)
                if first_v is None and tail:
                    first_v = tail[0][1]
                last_v = tail[-1][1] if tail else next(
                    (float(w["last_value"]) for w in reversed(win_items) if w["last_value"] is not None),
                    None,
                )
                unit = next((w["unit"] for w in win_items if w.get("unit")), None) or (tail[0][2] if tail else None)
                q_vals = {str(w["quality_status"]) for w in win_items}
                q_status = "partial" if "partial" in q_vals else ("ok" if total_cnt > 0 else "no_reading")
                series_out.append(
                    {
                        "sensor_name": sname,
                        "mean_value": round(weighted_sum / total_cnt, 4),
                        "min_value": min(mins) if mins else None,
                        "max_value": max(maxs) if maxs else None,
                        "stddev_value": round(statistics.pstdev([v for _, v, _ in tail]), 4) if len(tail) > 1 else None,
                        "first_value": first_v,
                        "last_value": last_v,
                        "reading_count": total_cnt,
                        "unit": unit,
                        "quality_status": q_status,
                    }
                )

            return ProviderTelemetryResult(
                status="ok" if series_out else "empty",
                farm_id=farm_id,
                plot_id=plot_id,
                query_mode=aggregate,
                series=series_out,
                coverage_status="recorded" if series_out else "no_reading",
                observation_count=sum(int(item["reading_count"]) for item in series_out),
                time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
            )

    async def semantic_search(self, **kwargs) -> ProviderSemanticResult:
        return ProviderSemanticResult(
            status="unavailable",
            reason_code="embedding_model_not_configured",
            farm_id=kwargs["farm_id"],
            plot_id=kwargs.get("plot_id"),
        )

    async def lexical_search(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        query_text: str,
        language: str = "en",
        source_types: list[str] | None = None,
        time_start: datetime | None = None,
        time_end: datetime | None = None,
        top_k: int = 5,
    ) -> ProviderSemanticResult:
        cap = LANGUAGE_LEXICAL_CAPABILITY.get(language, LANGUAGE_LEXICAL_CAPABILITY["en"])
        with self._engine.connect() as conn:
            rows = conn.execute(
                sa.text(
                    "SELECT id, plot_id, source_type, title, content, time_start, time_end "
                    "FROM knowledge_chunks "
                    "WHERE farm_id = :fid AND (:pid IS NULL OR plot_id IS NULL OR plot_id = :pid) "
                    "LIMIT 50"
                ),
                {"fid": farm_id, "pid": plot_id},
            ).mappings().all()
        terms = [t.lower() for t in query_text.split() if len(t) >= 3]
        matched = []
        for r in rows:
            blob = f"{r['title']} {r['content']}".lower()
            if not terms or any(t in blob for t in terms):
                matched.append(
                    {
                        "id": r["id"],
                        "source_type": r["source_type"],
                        "title": r["title"],
                        "content": r["content"],
                        "recorded_at": str(r["time_start"]) if r["time_start"] else None,
                        "time_end": str(r["time_end"]) if r["time_end"] else None,
                        "similarity_score": 0.5,
                    }
                )
        matched = matched[:top_k]
        warnings = []
        if not cap["stemmer_available"]:
            warnings.append(f"Language '{language}' lacks a native PostgreSQL stemmer; using 'simple' tokenization.")
        return ProviderSemanticResult(
            status="ok" if matched else "empty",
            farm_id=farm_id,
            plot_id=plot_id,
            lexical_used=True,
            vector_used=False,
            lexical_capability=cap,
            warnings=warnings,
            chunks=matched,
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
        with self._engine.connect() as conn:
            cov_rows = conn.execute(
                sa.text(
                    "SELECT device_id, sensor_name, status, raw_status, completeness_pct, "
                    "       missing_count, disabled, disabled_count, offline_windows, last_seen_at "
                    "FROM sensor_coverage_records "
                    "WHERE farm_id = :fid AND (:pid IS NULL OR plot_id = :pid)"
                ),
                {"fid": farm_id, "pid": plot_id},
            ).mappings().all()
            partial_rows = conn.execute(
                sa.text(
                    "SELECT sensor_name, quality_status, coverage_metadata "
                    "FROM sensor_windows "
                    "WHERE farm_id = :fid AND (:pid IS NULL OR plot_id = :pid) AND quality_status = 'partial'"
                ),
                {"fid": farm_id, "pid": plot_id},
            ).mappings().all()

        devices = [dict(r) for r in cov_rows]
        disabled = sorted(
            {
                str(r["sensor_name"])
                for r in cov_rows
                if bool(r["disabled"]) or str(r["status"]) in {"disabled", "off"}
            }
            | {str(r["sensor_name"]) for r in partial_rows}
        )
        missing_wins = [
            {"sensor_name": r["sensor_name"], "quality_status": r["quality_status"]}
            for r in partial_rows
        ]
        comp_vals = [float(r["completeness_pct"]) for r in cov_rows if r["completeness_pct"] is not None]
        avg_comp = round(sum(comp_vals) / len(comp_vals), 2) if comp_vals else None
        return ProviderCoverageResult(
            status="ok" if cov_rows else "empty",
            farm_id=farm_id,
            plot_id=plot_id,
            devices=devices,
            overall_status="recorded" if cov_rows else "no_reading",
            completeness_pct=avg_comp,
            missing_readings_count=sum(int(r["missing_count"] or 0) for r in cov_rows),
            disabled_count=len(disabled),
            offline_windows=sum(int(r["offline_windows"] or 0) for r in cov_rows),
            disabled_sensors=disabled,
            missing_windows=missing_wins,
        )


class _GroundedTextLLMStub(TextLLMProvider):
    """Echoes retrieved SQL averages cleanly into Agent A JSON responses without fabricating numbers."""

    provider_name = "stub_grounded"
    model_id = "stub-grounded-test"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def is_configured(self) -> tuple[bool, str | None]:
        return True, None

    async def generate_text(
        self,
        *,
        system_prompt: str,
        messages: list[TextMessage],
        response_format: str = "text",
        max_tokens: int = 900,
        temperature: float = 0.1,
    ) -> TextGenerationResponse:
        last_msg = messages[-1].content
        self.calls.append({"response_format": response_format, "history_len": len(messages) - 1})
        if "routing planner for GAIA Agent A" in system_prompt:
            if "follow-up" in last_msg.lower() or "monitor lower leaves" in last_msg.lower():
                return TextGenerationResponse(
                    text=json.dumps(
                        {
                            "needs_sql": False,
                            "needs_semantic": True,
                            "needs_coverage": False,
                            "needs_weather": False,
                            "needs_web_search": False,
                            "needs_remedy_research": False,
                            "sensors": ["soil_moisture"],
                            "aggregate": "summary",
                            "lookback_hours": 48,
                            "crop": "Cotton",
                            "condition": "Bacterial Blight",
                            "semantic_query": "cotton bacterial blight leaves",
                            "search_query": None,
                        }
                    ),
                    model=self.model_id,
                    provider=self.provider_name,
                )
            return TextGenerationResponse(
                text=json.dumps(
                    {
                        "needs_sql": True,
                        "needs_semantic": False,
                        "needs_coverage": True,
                        "needs_weather": False,
                        "needs_web_search": False,
                        "needs_remedy_research": False,
                        "sensors": ["soil_moisture", "temperature", "humidity"],
                        "aggregate": "summary",
                        "lookback_hours": 48,
                        "crop": "Cotton",
                        "condition": None,
                        "semantic_query": None,
                        "search_query": None,
                    }
                ),
                model=self.model_id,
                provider=self.provider_name,
            )

        bundle = json.loads(last_msg)
        obs = bundle.get("numerical_observations") or []
        sm = next((o for o in obs if o.get("sensor_name") == "soil_moisture"), None)
        temp = next((o for o in obs if o.get("sensor_name") == "temperature"), None)
        if sm:
            sm_mean = sm.get("mean_value")
            t_txt = (
                f"Temperature changed from {temp.get('first_value')} to {temp.get('last_value')} {temp.get('unit') or ''}."
                if temp
                else ""
            )
            answer = f"Yesterday and recent SQL telemetry recorded average soil_moisture={sm_mean} {sm.get('unit') or '%'}. {t_txt}".strip()
        else:
            answer = "Reviewed follow-up agricultural context grounded on previous SQL telemetry."
        payload = {
            "answer": answer,
            "interpretation": (
                "Environmental moisture rose gradually across active intervals while a partial disabled soil_moisture window "
                "occurred mid-window."
            ),
            "key_findings": [bundle.get("retrieved_measurements_summary", "")],
        }
        return TextGenerationResponse(text=json.dumps(payload), model=self.model_id, provider=self.provider_name)


def _stub_cotton_blight_predict(*_args, **_kwargs) -> dict[str, Any]:
    return {
        "raw_text": '{"plant": "Cotton", "condition": "Bacterial Blight"}',
        "vlm_valid_json": True,
        "parsed": {
            "plant": "Cotton",
            "health_status": "unhealthy",
            "condition": "Bacterial Blight",
            "possible_diagnosis": "Angular water-soaked leaf spots consistent with Cotton Bacterial Blight.",
            "confidence": 0.91,
            "image_quality": "good",
            "is_confused": False,
            "raw_observations": {
                "leaf_shape": "Broad palmate cotton leaf",
                "lesion_color": "Dark brown to black angular lesions",
                "lesion_texture_and_elevation": "Water-soaked necrotic margins",
                "pattern_location": "Along veins and lower lamina",
            },
            "visible_evidence": ["Angular vein-limited dark lesions on Cotton leaf"],
            "differential": ["Alternaria leaf spot"],
            "assumptions": ["Evaluated purely from uploaded leaf image"],
            "top_candidates": [
                {
                    "class_id": "Cotton___Bacterial_Blight",
                    "plant": "Cotton",
                    "condition": "Bacterial Blight",
                    "health_status": "unhealthy",
                    "probability": 0.91,
                }
            ],
            "quality_metrics": {"image_quality": "good", "is_acceptable": True},
        },
    }


def _build_wiring(tmp_path: Path, *, enable_text_llm: bool = True):
    assert _ensure_backend_on_path(), f"Expected GAIA Backend at {BACKEND_ROOT}"
    tmp_path.mkdir(parents=True, exist_ok=True)
    from app.agent_gateway import AgentGatewayClient
    from app.config import Settings as BackendSettings
    from app.container import Container as BackendContainer
    from app.infrastructure.database.session import create_db_engine
    from app.main import create_app as create_backend_app
    from scripts.seed_dev_data import seed_development_data

    db_file = tmp_path / "cross_e2e_backend.db"
    backend_settings = BackendSettings(
        gaia_env="test",
        database_url=f"sqlite:///{db_file}",
        media_storage_path=str(tmp_path / "media"),
        agent_engine_url="http://inprocess-engine.local",
        agent_engine_auth_token="shared-cross-repo-token",
        scheduler_enabled=False,
        auth_token_secret="cross-e2e-hmac-secret",
        sensor_window_minutes=15,
        ingest_grace_seconds=90,
        allow_unregistered_sensors=False,
    )
    backend_engine = create_db_engine(backend_settings)
    seeded = seed_development_data(backend_settings, engine=backend_engine)

    # Dummy checkpoint placeholders on disk so VisionDiagnosisService reports ready in-process
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    eng_settings = EngineSettings(
        service_auth_token="shared-cross-repo-token",
        classifier_path=ckpt,
        adapter_dir=adapter,
        fallback_adapter_dir=adapter,
    )
    vis = VisionDiagnosisService(
        settings=eng_settings,
        predict_fn=_stub_cotton_blight_predict,
        classifier_factory=lambda p, d: type("StubClf", (), {"device": "cpu"})(),
        vlm_loader=lambda ad, bid, loc: (type("StubVLM", (), {"device": "cpu"})(), object()),
    )
    farm_provider = _BackendSeededSqliteProvider(backend_engine)
    text_llm = _GroundedTextLLMStub() if enable_text_llm else None
    eng_container = EngineContainer.build(
        settings=eng_settings,
        vision_service=vis,
        farm_provider=farm_provider,
        embedder=None,
        text_llm_provider=text_llm,
    )
    engine_app = create_engine_app(container=eng_container)
    engine_tc = TestClient(engine_app)

    gateway = AgentGatewayClient(
        backend_settings,
        async_transport=httpx.ASGITransport(app=engine_app),
        sync_transport=_SyncASGIBridge(engine_tc),
        max_connect_retries=0,
    )
    backend_container = BackendContainer.build(
        backend_settings,
        engine=backend_engine,
        agent_gateway=gateway,
    )
    backend_app = create_backend_app(settings=backend_settings, container=backend_container)
    return TestClient(backend_app), backend_container, engine_tc, seeded


def test_cross_app_scenario_a_agent_a_telemetry_coverage_and_unconfigured_llm(tmp_path: Path) -> None:
    if not _ensure_backend_on_path():
        pytest.skip("P:\\gaia_backend repository not present for cross-app test.")

    backend_tc, backend_container, engine_tc, seeded = _build_wiring(tmp_path, enable_text_llm=True)
    try:
        tok = backend_tc.post(
            "/api/v1/auth/dev-token",
            json={"email": "farmer@example.local", "display_name": "Demo Farmer"},
        ).json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}

        # Turn 1: Scenario A — query yesterday soil moisture & environmental changes
        r1 = backend_tc.post(
            "/api/v1/assistant/chat",
            headers=hdr,
            json={
                "farm_id": seeded["farm_id"],
                "plot_id": seeded["plot_id"],
                "mode": "query_my_farm",
                "language": "en",
                "lookback_hours": 48,
                "message": "What was my average soil moisture yesterday, and how did the environmental conditions change?",
            },
        )
        assert r1.status_code == 200
        body = r1.json()
        resp = body["response"]
        assert resp["status"] == "completed"
        assert resp["text_generation_status"] == "applied"
        assert "farm_telemetry_query" in resp["tools_invoked"]
        assert "farm_coverage" in resp["tools_invoked"]

        # Exact SQL averages come strictly from Backend seeded windows + open tail
        obs_by_sensor = {o["sensor_name"]: o for o in resp["relevant_numerical_observations"]}
        assert "soil_moisture" in obs_by_sensor
        assert "temperature" in obs_by_sensor
        assert "humidity" in obs_by_sensor
        assert obs_by_sensor["soil_moisture"]["reading_count"] >= 4
        # Disabled interval during yesterday's 33m toggle is preserved in soil_moisture partial quality or coverage
        assert resp["sensor_coverage"] is not None
        assert "soil_moisture" in resp["sensor_coverage"]["disabled_sensors"]
        assert resp["retrieved_measurements_summary"] != resp["interpretation"]

        # Persisted in Backend AssistantSession / AssistantMessage tables
        sess_res = backend_tc.get(f"/api/v1/assistant/sessions/{body['session_id']}", headers=hdr)
        assert sess_res.status_code == 200
        assert len(sess_res.json()["messages"]) == 2

        # Turn 2: Follow-up stays grounded with persisted conversation_history (honest unavailable semantic search if embedder unset)
        r2 = backend_tc.post(
            "/api/v1/assistant/chat",
            headers=hdr,
            json={
                "session_id": body["session_id"],
                "mode": "open_ended",
                "language": "mr",
                "message": "Given my soil moisture readings, should I monitor lower leaves carefully?",
            },
        )
        assert r2.status_code == 200
        assert "embedding_model_not_configured" in r2.json()["response"]["unavailable_integrations"]
        assert len(backend_tc.get(f"/api/v1/assistant/sessions/{body['session_id']}", headers=hdr).json()["messages"]) == 4
    finally:
        engine_tc.close()
        backend_container.engine.dispose()

    # Honest unavailable behavior when TextLLM is unconfigured on Engine
    tc_unavail, bc_unavail, etc_unavail, seeded2 = _build_wiring(tmp_path / "no_llm", enable_text_llm=False)
    try:
        tok2 = tc_unavail.post(
            "/api/v1/auth/dev-token",
            json={"email": "farmer@example.local"},
        ).json()["access_token"]
        r_unavail = tc_unavail.post(
            "/api/v1/assistant/chat",
            headers={"Authorization": f"Bearer {tok2}"},
            json={
                "farm_id": seeded2["farm_id"],
                "plot_id": seeded2["plot_id"],
                "mode": "query_my_farm",
                "message": "What was my soil moisture yesterday?",
            },
        )
        assert r_unavail.status_code == 200
        u_resp = r_unavail.json()["response"]
        assert u_resp["status"] == "unavailable"
        assert "text_llm" in u_resp["unavailable_integrations"]
    finally:
        etc_unavail.close()
        bc_unavail.engine.dispose()


def test_cross_app_scenario_b_agent_b_visual_diagnosis_and_farm_context_persistence(tmp_path: Path) -> None:
    if not _ensure_backend_on_path():
        pytest.skip("GAIA Backend sibling repository not present for cross-app test.")
    # Synthesize an in-memory JPEG so cross-app tests never depend on dataset image files.
    img_buf = io.BytesIO()
    Image.new("RGB", (64, 64), (40, 120, 40)).save(img_buf, format="JPEG")
    sample_bytes = img_buf.getvalue()

    from app.infrastructure.database.models import Diagnosis

    backend_tc, backend_container, engine_tc, seeded = _build_wiring(tmp_path, enable_text_llm=True)
    try:
        tok = backend_tc.post(
            "/api/v1/auth/dev-token",
            json={"email": "farmer@example.local", "display_name": "Demo Farmer"},
        ).json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}

        sub = backend_tc.post(
            "/api/v1/diagnoses",
            headers=hdr,
            data={
                "farm_id": seeded["farm_id"],
                "plot_id": seeded["plot_id"],
                "crop_name": "Cotton",
                "language": "en",
                "user_question": "Inspect these spots along my North Cotton block.",
                "requested_actions": json.dumps(["diagnosis", "farm_context"]),
                "allow_external_vision": "false",
            },
            files={"image": ("synthetic_leaf_fixture.jpg", sample_bytes, "image/jpeg")},
        )
        assert sub.status_code == 200
        d_overview = sub.json()
        diag_id = d_overview["id"]
        assert d_overview["status"] == "completed"
        assert d_overview["overview"]["plant"] == "Cotton"
        assert d_overview["overview"]["condition"] == "Bacterial Blight"

        # Verify persistent diagnosis record & separation between visual diagnosis and synthetic dev farm context
        with backend_container.session_factory() as s:
            db_diag = s.get(Diagnosis, diag_id)
            assert db_diag is not None
            assert db_diag.status == "completed"
            assert db_diag.canonical_diagnosis["plant"] == "Cotton"
            assert db_diag.canonical_diagnosis["condition"] == "Bacterial Blight"
            det = db_diag.detailed_response or {}
            fc = det.get("farm_context") or {}
            assert fc
            assert len(fc["sensor_observations"]["series"]) >= 3
            assert fc["coverage_and_quality"] is not None
            assert "soil_moisture" in fc["coverage_and_quality"]["disabled_sensors"]
            # Without configured embedder, semantic search stays unavailable while SQL telemetry + coverage run cleanly
            assert any("farm_semantic_search (embedding_model_not_configured)" in w for w in fc["warnings"])
    finally:
        engine_tc.close()
        backend_container.engine.dispose()
