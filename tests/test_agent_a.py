"""Unit & API tests for GAIA Agent A (Farm Assistant), planning gates, safety, and readiness."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from gaia.agents.agent_a.assistant import FarmAssistantAgent
from gaia.agents.agent_a.context import AgentAContext
from gaia.agents.agent_a.schemas import AgentAChatRequest
from gaia.agents.agent_context import AgentContext
from gaia.agents.visual_agronomy import build_default_tool_registry
from gaia.config import Settings
from gaia.container import Container
from gaia.pipeline_b.schemas import GeoPoint, TrustedBackendContext
from gaia.providers.embedder import EmbeddingConfig
from gaia.providers.farm_data.base import (
    FarmDataProvider,
    ProviderCoverageResult,
    ProviderSemanticResult,
    ProviderTelemetryResult,
)
from gaia.providers.text_llm import TextGenerationResponse, TextLLMProvider, TextMessage
from gaia.services.vision_diagnosis import VisionDiagnosisService
from gaia.tools.registry import AGENT_A_ALLOWLIST
from gaia_vlm.serve import create_app


class _FakeTextLLM(TextLLMProvider):
    provider_name = "mock_text_llm"

    def __init__(
        self,
        *,
        plan_json: dict[str, Any] | None = None,
        answer_json: dict[str, Any] | None = None,
        configured: bool = True,
        raise_on_synthesis: Exception | None = None,
    ) -> None:
        self.model_id = "mock-text-model" if configured else None
        self._configured = configured
        self._plan_json = plan_json
        self._answer_json = answer_json or {
            "answer": "Grounded response based strictly on tool output.",
            "interpretation": "Measured values come from farm SQL and advisories from verified sources.",
            "key_findings": ["Verified observation 1"],
        }
        self._raise_on_synthesis = raise_on_synthesis
        self.calls: list[dict[str, Any]] = []

    def is_configured(self) -> tuple[bool, str | None]:
        return (True, None) if self._configured else (False, "text_llm_not_configured")

    async def generate_text(
        self,
        *,
        system_prompt: str,
        messages: list[TextMessage],
        response_format: str = "text",
        max_tokens: int = 900,
        temperature: float = 0.1,
    ) -> TextGenerationResponse:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "messages": [m.model_dump() for m in messages],
                "response_format": response_format,
            }
        )
        is_planner = "routing planner" in system_prompt.lower()
        if is_planner:
            if self._plan_json is not None:
                return TextGenerationResponse(
                    text=json.dumps(self._plan_json),
                    model=self.model_id or "mock",
                    provider=self.provider_name,
                )
            raise RuntimeError("No custom planner override; use deterministic fallback cleanly.")

        if self._raise_on_synthesis is not None:
            raise self._raise_on_synthesis

        return TextGenerationResponse(
            text=json.dumps(self._answer_json),
            model=self.model_id or "mock",
            provider=self.provider_name,
        )


class _SpyFarmProvider(FarmDataProvider):
    provider_name = "postgres"

    def __init__(
        self,
        *,
        tel_ready: tuple[bool, str | None] = (True, None),
        sem_ready: tuple[bool, str | None] = (True, None),
        cov_ready: tuple[bool, str | None] = (True, None),
        tel_rows: list[dict[str, Any]] | None = None,
        delay_sec: float = 0.0,
        raise_exc: Exception | None = None,
    ) -> None:
        self._tel_ready = tel_ready
        self._sem_ready = sem_ready
        self._cov_ready = cov_ready
        self._tel_rows = tel_rows or [
            {
                "sensor_name": "soil_moisture",
                "mean_value": 24.5,
                "min_value": 20.1,
                "max_value": 28.4,
                "reading_count": 24,
                "unit": "%",
                "quality_status": "ok",
            }
        ]
        self._delay_sec = delay_sec
        self._raise_exc = raise_exc
        self.tel_calls = 0
        self.sem_calls = 0
        self.cov_calls = 0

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
        self.tel_calls += 1
        if self._delay_sec:
            await asyncio.sleep(self._delay_sec)
        if self._raise_exc:
            raise self._raise_exc
        return ProviderTelemetryResult(
            status="ok",
            farm_id=farm_id,
            plot_id=plot_id,
            query_mode="summary",
            series=self._tel_rows,
            coverage_status="ok",
            observation_count=sum(int(r.get("reading_count") or 0) for r in self._tel_rows),
        )

    async def semantic_search(self, **kw) -> ProviderSemanticResult:
        self.sem_calls += 1
        if self._delay_sec:
            await asyncio.sleep(self._delay_sec)
        if self._raise_exc:
            raise self._raise_exc
        return ProviderSemanticResult(
            status="ok",
            farm_id=kw["farm_id"],
            plot_id=kw.get("plot_id"),
            embedding_model=kw["embedding_model"],
            embedding_version=kw["embedding_version"],
            chunks=[
                {
                    "id": "obs_101",
                    "source_type": "farmer_log",
                    "title": "Plot A Scout Note",
                    "content": "Recorded light yellowing on lower tomato leaves after irrigation.",
                    "score": 0.92,
                },
                {
                    "id": "dig_12",
                    "source_type": "ai_digest",
                    "title": "Weekly Microclimate Summary",
                    "content": "Nighttime humidity stayed above 80%.",
                    "score": 0.87,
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
        self.cov_calls += 1
        return ProviderCoverageResult(
            status="ok",
            farm_id=farm_id,
            plot_id=plot_id,
            overall_status="ok",
            completeness_pct=100.0,
        )


class _StubEmbedder:
    model_name = "BAAI/bge-m3"
    model_version = "1.0"
    dimensions = 4

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class _SpyWebSearch:
    def __init__(self, results: list[dict[str, Any]] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._results = results if results is not None else [
            {
                "title": "ICAR Tomato Early Blight Prevention",
                "url": "https://icar.org.in/tomato-early-blight-ipm",
                "domain": "icar.org.in",
                "snippet": "Remove infected lower leaves cleanly and improve field drainage.",
                "verified_label": True,
            }
        ]

    async def search(self, **kw) -> list[dict[str, Any]]:
        self.calls.append(kw)
        return self._results


class _MockTranslate:
    async def translate_fields(self, *, fields: dict[str, str], source_language: str, target_language: str):
        tag = target_language.upper()
        return {k: f"[{tag}] {v}" for k, v in fields.items()}


def _emb_cfg() -> EmbeddingConfig:
    return EmbeddingConfig(model="BAAI/bge-m3", version="1.0", dimensions=4)


def _req(
    *,
    mode: str = "query_my_farm",
    message: str = "What was the average soil moisture yesterday?",
    language: str = "en",
    farm_id: str | None = "farm_001",
    plot_id: str | None = "plot_a",
    farm_authorized: bool = True,
    registered_farm_location: GeoPoint | None = None,
    history: list[dict[str, Any]] | None = None,
    allow_web_search: bool | None = None,
) -> AgentAChatRequest:
    return AgentAChatRequest(
        request_id="req_001",
        session_id="session_001",
        mode=mode,  # type: ignore[arg-type]
        language=language,  # type: ignore[arg-type]
        message=message,
        trusted_context=TrustedBackendContext(
            user_id="user_001",
            farm_id=farm_id,
            plot_id=plot_id,
            farm_authorized=farm_authorized,
            registered_farm_location=registered_farm_location,
        ),
        conversation_history=history or [],
        allow_web_search=allow_web_search,
    )


def _vision_stub(tmp_path: Path) -> VisionDiagnosisService:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir(exist_ok=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    settings = Settings(
        classifier_path=ckpt,
        adapter_dir=adapter,
        fallback_adapter_dir=adapter,
        service_auth_token="engine-secret",
    )
    return VisionDiagnosisService(
        settings=settings,
        predict_fn=lambda *a, **kw: {"raw_text": "{}", "valid_json": True, "parsed": {}},
        classifier_factory=lambda p, d: type("Clf", (), {"device": "cpu"})(),
        vlm_loader=lambda ad, bid, loc: (type("VLM", (), {"device": "cpu"})(), object()),
    )


def test_query_my_farm_sql_only_and_no_auto_web_search() -> None:
    farm_prov = _SpyFarmProvider()
    web_spy = _SpyWebSearch()
    llm = _FakeTextLLM(
        plan_json={
            "needs_sql": True,
            "needs_semantic": False,
            "needs_coverage": False,
            "needs_weather": False,
            "needs_web_search": True,  # over-eager LLM request MUST be blocked in query_my_farm
            "needs_remedy_research": False,
            "sensors": ["soil_moisture"],
            "aggregate": "avg",
            "lookback_hours": 24,
        },
        answer_json={
            "answer": "Average soil moisture over the last 24 hours was 24.5 %.",
            "interpretation": "Soil moisture stayed within normal irrigation range.",
            "key_findings": ["24 valid readings recorded"],
        },
    )
    reg = build_default_tool_registry(farm_provider=farm_prov, web_search_provider=web_spy)
    agent = FarmAssistantAgent(registry=reg, text_llm=llm)

    res = asyncio.run(agent.run(context=AgentAContext.from_chat_request(_req(mode="query_my_farm"))))
    assert res.status == "completed"
    assert res.agent_id == "agent_a"
    assert farm_prov.tel_calls == 1
    assert farm_prov.sem_calls == 0
    assert web_spy.calls == []
    assert "farm_telemetry_query" in res.tools_invoked
    assert "web_search" in res.tools_skipped
    assert len(res.relevant_numerical_observations) == 1
    assert res.relevant_numerical_observations[0].mean_value == 24.5
    assert "24.5 %" in res.retrieved_measurements_summary
    assert res.interpretation != res.retrieved_measurements_summary


def test_query_my_farm_semantic_and_combined_farm_context() -> None:
    farm_prov = _SpyFarmProvider()
    llm_sem = _FakeTextLLM(
        plan_json={
            "needs_sql": False,
            "needs_semantic": True,
            "needs_coverage": False,
            "needs_weather": False,
            "needs_web_search": False,
            "needs_remedy_research": False,
            "semantic_query": "yellowing tomato leaves",
        }
    )
    reg = build_default_tool_registry(
        farm_provider=farm_prov,
        embedder=_StubEmbedder(),
        embedding_config=_emb_cfg(),
    )
    agent_sem = FarmAssistantAgent(registry=reg, text_llm=llm_sem)
    r_sem = asyncio.run(
        agent_sem.run(
            context=AgentAContext.from_chat_request(
                _req(message="What yellowing notes did we record in Plot A?")
            )
        )
    )
    assert r_sem.status == "completed"
    assert farm_prov.sem_calls == 1
    assert farm_prov.tel_calls == 0
    assert "farm_semantic_search" in r_sem.tools_invoked
    assert len(r_sem.sources) == 2

    # Combined retrieval executes FarmContextTool (SQL + coverage + semantic)
    llm_comb = _FakeTextLLM(
        plan_json={
            "needs_sql": True,
            "needs_semantic": True,
            "needs_coverage": True,
            "needs_weather": False,
            "needs_web_search": False,
            "needs_remedy_research": False,
            "sensors": ["soil_moisture", "humidity"],
        }
    )
    agent_comb = FarmAssistantAgent(registry=reg, text_llm=llm_comb)
    r_comb = asyncio.run(
        agent_comb.run(
            context=AgentAContext.from_chat_request(
                _req(message="Compare my recent soil moisture with scout logs for Tomato.")
            )
        )
    )
    assert r_comb.status == "completed"
    assert "farm_context" in r_comb.tools_invoked
    assert len(r_comb.relevant_numerical_observations) == 1
    assert r_comb.sensor_coverage is not None
    assert len(r_comb.sources) == 2


def test_open_ended_web_search_and_conditional_farm_plus_web() -> None:
    farm_prov = _SpyFarmProvider()
    web_spy = _SpyWebSearch()
    reg = build_default_tool_registry(
        farm_provider=farm_prov,
        embedder=_StubEmbedder(),
        embedding_config=_emb_cfg(),
        web_search_provider=web_spy,
    )

    # Pure open-ended general crop advice MUST NOT query farm DB even if authorized
    llm_gen = _FakeTextLLM()
    agent = FarmAssistantAgent(registry=reg, text_llm=llm_gen)
    r_gen = asyncio.run(
        agent.run(
            context=AgentAContext.from_chat_request(
                _req(mode="open_ended", message="How do I prevent early blight in tomatoes?")
            )
        )
    )
    assert r_gen.status == "completed"
    assert "web_search" in r_gen.tools_invoked
    assert "remedy_research" in r_gen.tools_invoked
    assert "treatment_verification" in r_gen.tools_invoked
    assert farm_prov.tel_calls == 0
    assert farm_prov.sem_calls == 0
    assert len(r_gen.sources) >= 1

    # Open-ended asking explicitly about own farm conditions uses BOTH farm_context and web_search
    r_both = asyncio.run(
        agent.run(
            context=AgentAContext.from_chat_request(
                _req(
                    mode="open_ended",
                    message="Based on my farm soil moisture, humidity, and prior crop notes, how should I manage early blight using latest ICAR research?",
                )
            )
        )
    )
    assert r_both.status == "completed"
    assert "farm_context" in r_both.tools_invoked
    assert "web_search" in r_both.tools_invoked
    assert farm_prov.tel_calls == 1
    assert farm_prov.sem_calls == 1
    assert len(r_both.relevant_numerical_observations) == 1


def test_missing_configs_text_llm_postgres_embedding_web_search() -> None:
    # 1. Missing TextLLMProvider -> explicit unavailable status without fabricated answer
    agent_no_llm = FarmAssistantAgent(
        registry=build_default_tool_registry(farm_provider=_SpyFarmProvider()),
        text_llm=None,
    )
    r_no_llm = asyncio.run(agent_no_llm.run(context=AgentAContext.from_chat_request(_req())))
    assert r_no_llm.status == "unavailable"
    assert r_no_llm.text_generation_status == "unavailable"
    assert "text_llm" in r_no_llm.unavailable_integrations
    assert r_no_llm.interpretation == ""
    assert "text_llm_not_configured" in r_no_llm.answer

    # 2. Missing PostgreSQL configuration -> unavailable, zero fabricated telemetry
    llm = _FakeTextLLM(plan_json={"needs_sql": True, "sensors": ["soil_moisture"]})
    agent_no_db = FarmAssistantAgent(
        registry=build_default_tool_registry(farm_provider=None),
        text_llm=llm,
    )
    r_no_db = asyncio.run(agent_no_db.run(context=AgentAContext.from_chat_request(_req())))
    assert r_no_db.status == "unavailable"
    assert "farm_db_not_configured" in r_no_db.unavailable_integrations
    assert r_no_db.relevant_numerical_observations == []

    # 3. Missing embedding config: standalone semantic -> unavailable; combined -> SQL succeeds + flags embedding
    agent_no_emb = FarmAssistantAgent(
        registry=build_default_tool_registry(farm_provider=_SpyFarmProvider(), embedder=None, embedding_config=EmbeddingConfig()),
        text_llm=_FakeTextLLM(plan_json={"needs_sql": False, "needs_semantic": True, "semantic_query": "blight"}),
    )
    r_no_emb_sem = asyncio.run(agent_no_emb.run(context=AgentAContext.from_chat_request(_req(message="Find field notes"))))
    assert r_no_emb_sem.status == "unavailable"
    assert "embedding_model_not_configured" in r_no_emb_sem.unavailable_integrations

    agent_comb_no_emb = FarmAssistantAgent(
        registry=build_default_tool_registry(farm_provider=_SpyFarmProvider(), embedder=None, embedding_config=EmbeddingConfig()),
        text_llm=_FakeTextLLM(plan_json={"needs_sql": True, "needs_semantic": True, "sensors": ["soil_moisture"]}),
    )
    r_comb_no_emb = asyncio.run(
        agent_comb_no_emb.run(context=AgentAContext.from_chat_request(_req(message="Check moisture and scout notes")))
    )
    assert r_comb_no_emb.status == "completed"
    assert len(r_comb_no_emb.relevant_numerical_observations) == 1
    assert "embedding_model_not_configured" in r_comb_no_emb.unavailable_integrations

    # 4. Missing web-search credentials in open_ended mode
    agent_no_web = FarmAssistantAgent(
        registry=build_default_tool_registry(web_search_provider=None),
        text_llm=_FakeTextLLM(),
    )
    r_no_web = asyncio.run(
        agent_no_web.run(context=AgentAContext.from_chat_request(_req(mode="open_ended", message="Best cover crop in Maharashtra?")))
    )
    assert r_no_web.status == "unavailable"
    assert "web_search" in r_no_web.unavailable_integrations
    assert r_no_web.sources == []


def test_timeout_unauthorized_farm_allowlist_language_and_history_isolation() -> None:
    # 1. Timeout handling -> partial status & trace timeout
    slow_prov = _SpyFarmProvider(delay_sec=1.5)
    slow_agent = FarmAssistantAgent(
        registry=build_default_tool_registry(farm_provider=slow_prov),
        text_llm=_FakeTextLLM(plan_json={"needs_sql": True, "sensors": ["soil_moisture"]}),
    )
    fast_ctx = AgentAContext.from_chat_request(_req(), per_tool_timeout_sec=0.05)
    r_to = asyncio.run(slow_agent.run(context=fast_ctx))
    assert r_to.status == "partial"
    assert any(t.reason_code == "timeout" for t in r_to.execution_trace)

    # 2. Unauthorized farm_authorized=False blocks DB completely even when farm_id provided
    spy_prov = _SpyFarmProvider()
    llm_hist = _FakeTextLLM(plan_json={"needs_sql": True, "sensors": ["soil_moisture"]})
    agent_sec = FarmAssistantAgent(
        registry=build_default_tool_registry(farm_provider=spy_prov, translation_provider=_MockTranslate()),
        text_llm=llm_hist,
    )
    r_unauth = asyncio.run(
        agent_sec.run(
            context=AgentAContext.from_chat_request(
                _req(
                    farm_id="farm_999",
                    farm_authorized=False,
                    language="mr",
                    history=[
                        {"role": "user", "content": "Earlier I planted Cotton in Plot A."},
                        {"role": "assistant", "content": "Noted Cotton in Plot A."},
                    ],
                )
            )
        )
    )
    assert spy_prov.tel_calls == 0
    assert spy_prov.sem_calls == 0
    assert "farm_telemetry_query" in r_unauth.tools_skipped
    assert any(t.reason_code == "unauthorized_or_missing_farm" for t in r_unauth.execution_trace)
    assert r_unauth.language == "mr"
    assert r_unauth.translation_status == "applied"
    assert r_unauth.answer.startswith("[MR] ")
    # Conversation history forwarded cleanly in-memory without writing disk storage
    synth_msgs = llm_hist.calls[-1]["messages"]
    assert any("Cotton in Plot A" in m["content"] for m in synth_msgs)
    assert not (Path(__file__).resolve().parents[1] / "storage").exists()

    # 3. Allowlist blocks vision_diagnosis, gemini_second_opinion, nearby_agri_shops on agent_a
    reg = build_default_tool_registry(vision_service=None)
    assert set(t.name for t in reg.list_for_agent("agent_a")).issubset(set(AGENT_A_ALLOWLIST))
    dummy_ctx = AgentContext(request_id="allow_check")
    for blocked in ("vision_diagnosis", "gemini_second_opinion", "nearby_agri_shops"):
        b_res, b_tr = asyncio.run(reg.execute_for_agent("agent_a", blocked, dummy_ctx, {}))
        assert b_res.status == "error"
        assert b_tr.reason_code == "tool_not_allowlisted"


def test_agent_a_api_endpoint_auth_readiness_and_capabilities(tmp_path: Path) -> None:
    vis = _vision_stub(tmp_path)

    # A. Default Engine (no TextLLM configured) reports Agent A not ready / not operational
    c_unconf = Container.build(settings=vis.settings, vision_service=vis, text_llm_provider=None)
    app_unconf = create_app(container=c_unconf)
    client_u = TestClient(app_unconf)

    cap_u = client_u.get("/capabilities").json()
    assert cap_u["agents"] == ["agent_b"]
    assert cap_u["agent_a_operational"] is False

    read_u = client_u.get("/readiness").json()
    assert read_u["vision"]["ready"] is True
    assert read_u["text_llm"]["configured"] is False
    assert read_u["text_llm"]["reason"] == "text_llm_not_configured"
    assert read_u["agents"] == {"agent_b": True, "agent_a": False}

    # Unauthenticated -> 401; Authorized without TextLLM -> HTTP 200 with status="unavailable"
    payload = _req(language="mr").model_dump()
    assert client_u.post("/internal/v1/agent-a/chat", json=payload).status_code == 401
    r_u = client_u.post(
        "/internal/v1/agent-a/chat",
        headers={"X-GAIA-Service-Token": "engine-secret"},
        json=payload,
    )
    assert r_u.status_code == 200
    assert r_u.json()["status"] == "unavailable"
    assert "text_llm" in r_u.json()["unavailable_integrations"]

    # B. Operational Agent A updates /capabilities, /readiness, and serves Marathi chat + keeps Agent B working
    farm_prov = _SpyFarmProvider()
    c_ready = Container.build(
        settings=vis.settings,
        vision_service=vis,
        farm_provider=farm_prov,
        text_llm_provider=_FakeTextLLM(plan_json={"needs_sql": True, "sensors": ["soil_moisture"]}),
        web_search_provider=_SpyWebSearch(),
        translation_provider=_MockTranslate(),
    )
    client_r = TestClient(create_app(container=c_ready))

    cap_r = client_r.get("/capabilities").json()
    assert cap_r["agents"] == ["agent_b", "agent_a"]
    assert cap_r["agent_a_operational"] is True
    assert set(cap_r["agent_a_tools"]) == set(AGENT_A_ALLOWLIST)

    read_r = client_r.get("/readiness").json()
    assert read_r["vision"]["ready"] is True
    assert read_r["text_llm"]["configured"] is True
    assert read_r["text_llm"]["model"] == "mock-text-model"
    assert read_r["providers"]["web_search"] is True
    assert read_r["providers"]["translation"] is True
    assert read_r["agents"] == {"agent_b": True, "agent_a": True}

    chat_res = client_r.post(
        "/internal/v1/agent-a/chat",
        headers={"Authorization": "Bearer engine-secret"},
        json=payload,
    )
    assert chat_res.status_code == 200
    body = chat_res.json()
    assert body["request_id"] == "req_001"
    assert body["session_id"] == "session_001"
    assert body["agent_id"] == "agent_a"
    assert body["status"] == "completed"
    assert body["language"] == "mr"
    assert body["translation_status"] == "applied"
    assert body["answer"].startswith("[MR] ")
    assert body["relevant_numerical_observations"][0]["mean_value"] == 24.5

    # Ensure Agent B endpoint still works cleanly on the exact same app
    import io

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (40, 120, 40)).save(buf, format="PNG")
    b_res = client_r.post(
        "/internal/v1/agent-b/diagnose",
        headers={"X-GAIA-Service-Token": "engine-secret"},
        files={"image": ("leaf.png", buf.getvalue(), "image/png")},
        data={"metadata": json.dumps({"request_id": "req_b1", "trusted_context": {"user_id": "u1"}})},
    )
    assert b_res.status_code == 200
