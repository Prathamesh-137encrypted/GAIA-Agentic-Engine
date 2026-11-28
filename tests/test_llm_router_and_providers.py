"""Comprehensive unit & mocked integration tests for Ollama, llama.cpp, Gemini, and FallbackTextLLMRouter."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from gaia.agents.agent_a.assistant import FarmAssistantAgent
from gaia.agents.agent_a.context import AgentAContext
from gaia.agents.agent_a.schemas import AgentAChatRequest
from gaia.agents.visual_agronomy import build_default_tool_registry
from gaia.config import Settings
from gaia.container import Container, build_text_llm_provider_from_settings
from gaia.pipeline_b.schemas import TrustedBackendContext
from gaia.providers.farm_data.base import (
    FarmDataProvider,
    ProviderCoverageResult,
    ProviderSemanticResult,
    ProviderTelemetryResult,
)
from gaia.providers.gemini_llm import GeminiTextLLMProvider
from gaia.providers.llm_router import FallbackTextLLMProvider
from gaia.providers.ollama_llm import OllamaTextLLMProvider
from gaia.providers.text_llm import (
    TextGenerationResponse,
    TextLLMProvider,
    TextLLMProviderError,
    TextMessage,
    ToolCallRequest,
    ToolDefinition,
    strip_reasoning_tokens,
)
from gaia.services.vision_diagnosis import VisionDiagnosisService
from gaia_vlm.serve import create_app


class _SpyFarm(FarmDataProvider):
    provider_name = "postgres"

    def __init__(self) -> None:
        self.tel_calls = 0

    def is_telemetry_configured(self) -> tuple[bool, str | None]:
        return True, None

    def is_semantic_configured(self) -> tuple[bool, str | None]:
        return False, "embedding_model_not_configured"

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
        self.tel_calls += 1
        return ProviderTelemetryResult(
            status="ok",
            farm_id=farm_id,
            plot_id=plot_id,
            query_mode=aggregate,
            series=[
                {
                    "sensor_name": "soil_moisture",
                    "mean_value": 40.25,
                    "min_value": 38.5,
                    "max_value": 42.0,
                    "reading_count": 4,
                    "unit": "%",
                    "quality_status": "ok",
                }
            ],
            coverage_status="recorded",
            observation_count=4,
        )

    async def semantic_search(self, **kw) -> ProviderSemanticResult:
        return ProviderSemanticResult(
            status="unavailable",
            reason_code="embedding_model_not_configured",
            farm_id=kw["farm_id"],
        )

    async def get_coverage(self, **kw) -> ProviderCoverageResult:
        return ProviderCoverageResult(status="ok", farm_id=kw["farm_id"], overall_status="recorded")


def _vision_stub(tmp_path: Path) -> VisionDiagnosisService:
    tmp_path.mkdir(parents=True, exist_ok=True)
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    cfg = Settings(
        classifier_path=ckpt,
        adapter_dir=adapter,
        fallback_adapter_dir=adapter,
        service_auth_token="engine-test-token",
    )
    return VisionDiagnosisService(
        settings=cfg,
        predict_fn=lambda *a, **kw: {"raw_text": "{}", "vlm_valid_json": True, "parsed": {"plant": "Cotton", "health_status": "healthy", "condition": "Healthy", "quality_metrics": {"is_acceptable": True}}},
        classifier_factory=lambda p, d: type("Clf", (), {"device": "cpu"})(),
        vlm_loader=lambda ad, bid, loc: (type("VLM", (), {"device": "cpu"})(), object()),
    )


def test_ollama_adapter_tools_json_reasoning_strip_and_errors() -> None:
    # Remote Ollama URL strictly disallowed by default
    remote = OllamaTextLLMProvider(model="qwen3:4b", base_url="https://ollama.com")
    assert remote.is_configured() == (False, "remote_ollama_disallowed")

    seen_bodies: list[dict[str, Any]] = []
    mode = {"state": "tool_call"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b", "model": "qwen3:4b"}]})
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if mode["state"] == "tool_call":
            return httpx.Response(
                200,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "<think>internal hidden reasoning</think>",
                        "thinking": "hidden field reasoning",
                        "tool_calls": [
                            {"function": {"name": "farm_telemetry_query", "arguments": {"farm_id": "f1", "sensor_names": ["soil_moisture"]}}}
                        ],
                    },
                    "prompt_eval_count": 40,
                    "eval_count": 15,
                },
            )
        if mode["state"] == "final_text":
            return httpx.Response(
                200,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": "<think>secret</think>{\"answer\": \"Avg 40.25%\", \"interpretation\": \"Normal\", \"key_findings\": [\"40.25%\"]}"},
                    "prompt_eval_count": 60,
                    "eval_count": 20,
                },
            )
        if mode["state"] == "missing_model":
            return httpx.Response(404, json={"error": "model 'qwen3:4b' not found"})
        if mode["state"] == "malformed":
            return httpx.Response(200, content=b"{not json")
        return httpx.Response(500, json={"error": "failed to load model"})

    prov = OllamaTextLLMProvider(
        model="qwen3:4b",
        base_url="http://127.0.0.1:11434",
        keep_alive="10m",
        transport=httpx.MockTransport(handler),
    )
    assert asyncio.run(prov.probe_health()) == (True, None)

    tools = [ToolDefinition(name="farm_telemetry_query", description="Query farm", parameters={"type": "object", "properties": {"farm_id": {"type": "string"}}})]
    r1 = asyncio.run(prov.generate_chat(system_prompt="Sys", messages=[TextMessage(role="user", content="Moisture?")], tools=tools))
    assert r1.completion_status == "tool_calls"
    assert r1.text == ""  # reasoning stripped completely
    assert len(r1.tool_calls) == 1
    assert r1.tool_calls[0].name == "farm_telemetry_query"
    assert r1.usage and r1.usage.total_tokens == 55
    assert seen_bodies[-1]["think"] is False
    assert seen_bodies[-1]["keep_alive"] == "10m"

    mode["state"] = "final_text"
    r2 = asyncio.run(
        prov.generate_chat(
            system_prompt="Sys",
            messages=[
                TextMessage(role="user", content="Moisture?"),
                TextMessage(role="assistant", content="", tool_calls=r1.tool_calls),
                TextMessage(role="tool", name="farm_telemetry_query", tool_call_id=r1.tool_calls[0].call_id, content='{"mean": 40.25}'),
            ],
            response_format="json",
        )
    )
    assert "<think>" not in r2.text and "hidden" not in r2.text
    assert seen_bodies[-1]["format"] == "json"

    for st, exp_code in (("missing_model", "model_not_found"), ("malformed", "invalid_response"), ("server", "model_load_failed")):
        mode["state"] = st
        with pytest.raises(TextLLMProviderError) as ei:
            asyncio.run(prov.generate_chat(system_prompt="Sys", messages=[TextMessage(role="user", content="Hi")]))
        assert ei.value.code == exp_code and ei.value.retryable_with_fallback is True


def test_gemini_adapter_sdk_mapping_safety_errors_and_secret_redaction() -> None:
    unconf = GeminiTextLLMProvider(api_key=None, model="gemini-3.8-flash")
    assert unconf.is_configured() == (False, "gemini_api_key_not_configured")
    assert unconf.key_present() is False

    seen: list[dict[str, Any]] = []
    fake_secret = "AIzaSySecretKeyDoNotLeak1234567890ABCD"

    class _FakeAioModels:
        async def generate_content(self, *, model: str, contents: Any, config: Any):
            seen.append({"model": model, "contents": contents, "config": config})
            if contents and any("trigger_safety" in str(p.text) for c in contents for p in c.parts if getattr(p, "text", None)):
                return type(
                    "Resp",
                    (),
                    {
                        "prompt_feedback": type("PF", (), {"block_reason": "SAFETY"})(),
                        "candidates": [],
                        "function_calls": [],
                        "text": "",
                        "usage_metadata": None,
                    },
                )()
            if contents and any("trigger_fc" in str(p.text) for c in contents for p in c.parts if getattr(p, "text", None)):
                return type(
                    "Resp",
                    (),
                    {
                        "prompt_feedback": None,
                        "candidates": [type("Cand", (), {"finish_reason": "STOP"})()],
                        "function_calls": [type("FC", (), {"id": "g_c1", "name": "web_search", "args": {"query": "cotton blight"}})()],
                        "text": None,
                        "usage_metadata": type("UM", (), {"prompt_token_count": 12, "candidates_token_count": 8, "total_token_count": 20})(),
                    },
                )()
            if contents and any("trigger_leak_err" in str(p.text) for c in contents for p in c.parts if getattr(p, "text", None)):
                raise RuntimeError(f"Upstream call with {fake_secret} failed")
            return type(
                "Resp",
                (),
                {
                    "prompt_feedback": None,
                    "candidates": [type("Cand", (), {"finish_reason": "STOP"})()],
                    "function_calls": [],
                    "text": '{"answer": "Use disease-free cotton seed.", "interpretation": "Preventive IPM.", "key_findings": ["Clean seed"]}',
                    "usage_metadata": type("UM", (), {"prompt_token_count": 20, "candidates_token_count": 10, "total_token_count": 30})(),
                },
            )()

    fake_client = type("FakeClient", (), {"aio": type("Aio", (), {"models": _FakeAioModels()})()})()
    gem = GeminiTextLLMProvider(
        api_key=fake_secret,
        model="gemini-3.8-flash",
        timeout_sec=30.0,
        client_factory=lambda key, t: fake_client,
    )
    assert gem.is_configured() == (True, None)
    assert gem.key_present() is True
    assert fake_secret not in json.dumps(gem.provider_status())

    r_fc = asyncio.run(
        gem.generate_chat(
            system_prompt="System",
            messages=[TextMessage(role="user", content="trigger_fc")],
            tools=[ToolDefinition(name="web_search", description="Search", parameters={"type": "object", "properties": {"query": {"type": "string"}}})],
        )
    )
    assert r_fc.completion_status == "tool_calls"
    assert r_fc.tool_calls[0].name == "web_search"
    assert r_fc.usage and r_fc.usage.total_tokens == 20

    r_json = asyncio.run(
        gem.generate_chat(
            system_prompt="System",
            messages=[
                TextMessage(role="user", content="Hi"),
                TextMessage(role="assistant", content="", tool_calls=r_fc.tool_calls),
                TextMessage(role="tool", name="web_search", tool_call_id=r_fc.tool_calls[0].call_id, content='{"tips": ["Clean seed"]}'),
            ],
            response_format="json",
        )
    )
    assert r_json.completion_status == "completed"
    assert seen[-1]["config"].response_mime_type == "application/json"

    with pytest.raises(TextLLMProviderError) as ei_safe:
        asyncio.run(gem.generate_chat(system_prompt="Sys", messages=[TextMessage(role="user", content="trigger_safety")]))
    assert ei_safe.value.code == "safety_refusal"
    assert ei_safe.value.retryable_with_fallback is False

    with pytest.raises(TextLLMProviderError) as ei_leak:
        asyncio.run(gem.generate_chat(system_prompt="Sys", messages=[TextMessage(role="user", content="trigger_leak_err")]))
    assert fake_secret not in str(ei_leak.value)
    assert "[REDACTED]" in str(ei_leak.value)

    # 401 auth error & 404 model_not_found error never leak keys or crash
    from google.genai import errors as genai_errors

    class _ErrClient:
        def __init__(self, code: int, msg: str) -> None:
            self._err = genai_errors.APIError(code, {"error": {"message": msg}})

            class _M:
                @staticmethod
                async def generate_content(**kw: Any):
                    raise self._err

            self.aio = type("Aio", (), {"models": _M()})()

    for http_code, err_text, exp_code in (
        (401, f"API key not valid: {fake_secret}", "auth_failed"),
        (404, "models/bad-model is not found", "model_not_found"),
    ):
        g_err = GeminiTextLLMProvider(
            api_key=fake_secret,
            model="bad-model" if http_code == 404 else "gemini-3.8-flash",
            client_factory=lambda key, t, _c=http_code, _m=err_text: _ErrClient(_c, _m),
        )
        with pytest.raises(TextLLMProviderError) as ei_api:
            asyncio.run(g_err.generate_chat(system_prompt="Sys", messages=[TextMessage(role="user", content="hi")]))
        assert ei_api.value.code == exp_code
        assert fake_secret not in str(ei_api.value)


def test_router_failover_non_retryable_blocks_and_tool_state_preservation() -> None:
    class _ScriptProvider(TextLLMProvider):
        supports_tool_calling = True

        def __init__(self, *, name: str, model: str, is_cloud: bool = False, handler=None, available: bool = True) -> None:
            self.provider_name = name
            self.model_id = model
            self.is_cloud_provider = is_cloud
            self._handler = handler
            self._available = available
            self.calls: list[list[TextMessage]] = []

        def is_configured(self) -> tuple[bool, str | None]:
            return (True, None) if self._available else (False, "not_configured")

        async def generate_chat(self, *, system_prompt, messages, tools=None, response_format="text", max_tokens=900, temperature=0.1, timeout_sec=None, contains_farm_context=False):
            self.calls.append(messages)
            return await self._handler(system_prompt, messages, tools, response_format, contains_farm_context)

        async def generate_text(self, **kw):
            return await self.generate_chat(**kw)

    # 1. Primary success -> Fallback NOT called
    gem_calls = {"n": 0}
    async def ok_primary(*a):
        return TextGenerationResponse(text="ok primary", model="qwen3:4b", provider="ollama")
    async def ok_gem(*a):
        gem_calls["n"] += 1
        return TextGenerationResponse(text="ok gem", model="gemini-3.8-flash", provider="gemini")

    r_ok = FallbackTextLLMProvider(
        primary=_ScriptProvider(name="ollama", model="qwen3:4b", handler=ok_primary),
        fallback=_ScriptProvider(name="gemini", model="gemini-3.8-flash", is_cloud=True, handler=ok_gem),
    )
    out1 = asyncio.run(r_ok.generate_chat(system_prompt="s", messages=[TextMessage(role="user", content="q")]))
    assert out1.provider == "ollama" and out1.fallback_used is False and gem_calls["n"] == 0

    # 2. Timeout / Connection / Model Missing trigger Gemini fallback cleanly; 3. Non-retryable never triggers fallback
    for code, retryable in (
        ("provider_timeout", True),
        ("provider_connection_failed", True),
        ("model_not_found", True),
        ("invalid_request", False),
        ("unauthorized", False),
        ("safety_refusal", False),
    ):
        gem_cnt = {"n": 0}
        async def fail_p(*a, _code=code, _retryable=retryable):
            raise TextLLMProviderError("err", code=_code, retryable_with_fallback=_retryable, provider="ollama", model="qwen3:4b")
        async def run_fb(*a, _cnt=gem_cnt):
            _cnt["n"] += 1
            return TextGenerationResponse(text="fb answer", model="gemini-3.8-flash", provider="gemini")

        router = FallbackTextLLMProvider(
            primary=_ScriptProvider(name="ollama", model="qwen3:4b", handler=fail_p),
            fallback=_ScriptProvider(name="gemini", model="gemini-3.8-flash", is_cloud=True, handler=run_fb),
        )
        if retryable:
            res = asyncio.run(router.generate_chat(system_prompt="s", messages=[TextMessage(role="user", content="open question")], contains_farm_context=False))
            assert res.fallback_used is True and res.fallback_reason == code and gem_cnt["n"] == 1
        else:
            with pytest.raises(TextLLMProviderError) as ei:
                asyncio.run(router.generate_chat(system_prompt="s", messages=[TextMessage(role="user", content="bad")], contains_farm_context=False))
            assert ei.value.code == code and gem_cnt["n"] == 0

    # 4. Both fail -> explicit error raised
    async def fail_both_p(*a):
        raise TextLLMProviderError("down", code="provider_connection_failed", retryable_with_fallback=True, provider="ollama")
    async def fail_both_f(*a):
        raise TextLLMProviderError("rate", code="provider_rate_limited", retryable_with_fallback=False, provider="gemini")
    r_both = FallbackTextLLMProvider(
        primary=_ScriptProvider(name="ollama", model="qwen3:4b", handler=fail_both_p),
        fallback=_ScriptProvider(name="gemini", model="gemini-3.8-flash", is_cloud=True, handler=fail_both_f),
    )
    with pytest.raises(TextLLMProviderError) as ei_both:
        asyncio.run(r_both.generate_chat(system_prompt="s", messages=[TextMessage(role="user", content="q")], contains_farm_context=False))
    assert ei_both.value.code == "provider_rate_limited"

    # 5. Mid-conversation failover inside Agent A: Turn 1 Qwen requests tool -> Tool executes ONCE -> Turn 2 Qwen fails -> Gemini receives full tool-result history!
    farm = _SpyFarm()
    turn_state = {"n": 0}
    async def qwen_mid_fail(sys_p, msgs, tools, rf, has_farm):
        turn_state["n"] += 1
        if turn_state["n"] == 1:
            return TextGenerationResponse(
                text="",
                model="qwen3:4b",
                provider="ollama",
                completion_status="tool_calls",
                tool_calls=[ToolCallRequest(call_id="c1", name="farm_telemetry_query", arguments={"farm_id": "farm_1", "sensor_names": ["soil_moisture"]})],
            )
        raise TextLLMProviderError("Qwen crashed on turn 2", code="provider_timeout", retryable_with_fallback=True, provider="ollama", model="qwen3:4b")

    gemini_seen_msgs: list[TextMessage] = []
    async def gem_mid_continue(sys_p, msgs, tools, rf, has_farm):
        gemini_seen_msgs.extend(msgs)
        return TextGenerationResponse(
            text=json.dumps({"answer": "Average soil moisture is 40.25%.", "interpretation": "Stable", "key_findings": ["40.25 %"]}),
            model="gemini-3.8-flash",
            provider="gemini",
        )

    # 5a. Data-transfer policy BLOCKS cloud Gemini when allow_cloud_farm_context=False
    blocked_router = FallbackTextLLMProvider(
        primary=_ScriptProvider(name="ollama", model="qwen3:4b", handler=qwen_mid_fail),
        fallback=_ScriptProvider(name="gemini", model="gemini-3.8-flash", is_cloud=True, handler=gem_mid_continue),
        allow_cloud_farm_context=False,
    )
    agent_blocked = FarmAssistantAgent(registry=build_default_tool_registry(farm_provider=farm), text_llm=blocked_router)
    req_farm = AgentAChatRequest(
        request_id="req_mid_block",
        mode="query_my_farm",
        message="What was my average soil moisture yesterday?",
        trusted_context=TrustedBackendContext(user_id="u1", farm_id="farm_1", farm_authorized=True),
    )
    res_blocked = asyncio.run(agent_blocked.run(context=AgentAContext.from_chat_request(req_farm)))
    assert farm.tel_calls == 1
    assert res_blocked.status == "unavailable"
    assert res_blocked.error_code == "fallback_blocked_farm_context"
    assert "cloud_fallback_blocked" in res_blocked.unavailable_integrations
    assert gemini_seen_msgs == []  # Cloud NEVER received farm telemetry!

    # 5b. With allow_cloud_farm_context=True, Gemini continues seamlessly WITHOUT re-executing the SQL tool!
    farm.tel_calls = 0
    turn_state["n"] = 0
    allowed_router = FallbackTextLLMProvider(
        primary=_ScriptProvider(name="ollama", model="qwen3:4b", handler=qwen_mid_fail),
        fallback=_ScriptProvider(name="gemini", model="gemini-3.8-flash", is_cloud=True, handler=gem_mid_continue),
        allow_cloud_farm_context=True,
    )
    agent_allowed = FarmAssistantAgent(registry=build_default_tool_registry(farm_provider=farm), text_llm=allowed_router)
    from gaia.agents.agent_a.schemas import ConversationTurn

    res_ok = asyncio.run(
        agent_allowed.run(
            context=AgentAContext.from_chat_request(
                req_farm.model_copy(
                    update={
                        "request_id": "req_mid_ok",
                        "conversation_history": [ConversationTurn(role="user", content="Prior cotton sowing question")],
                    }
                )
            )
        )
    )
    assert farm.tel_calls == 1  # CRITICAL: tool NEVER executed twice across provider switch!
    assert res_ok.status == "completed"
    assert res_ok.fallback_used is True and res_ok.llm_provider == "gemini"
    assert any(m.role == "tool" and "40.25" in m.content for m in gemini_seen_msgs)
    assert any("Prior cotton sowing question" in m.content for m in gemini_seen_msgs)
    assert res_ok.relevant_numerical_observations[0].mean_value == 40.25


def test_readiness_capabilities_and_model_swapping_from_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vis = _vision_stub(tmp_path)

    class _DownLocal(OllamaTextLLMProvider):
        async def probe_health(self) -> tuple[bool, str | None]:
            return False, "provider_connection_failed"

    # Case 1: Local primary down + Gemini key missing -> Agent A NOT operational on /readiness AND /capabilities
    r_none = FallbackTextLLMProvider(
        primary=_DownLocal(model="qwen3:4b"),
        fallback=GeminiTextLLMProvider(api_key=None, model="gemini-3.8-flash"),
    )
    c1 = Container.build(settings=vis.settings, vision_service=vis, text_llm_provider=r_none)
    tc1 = TestClient(create_app(container=c1))
    rd1 = tc1.get("/readiness").json()
    assert rd1["text_llm"]["configured"] is True
    assert rd1["text_llm"]["available"] is False
    assert rd1["text_llm"]["primary_available"] is False
    assert rd1["text_llm"]["fallback_available"] is False
    assert rd1["text_llm"]["gemini_key_present"] is False
    assert rd1["agents"]["agent_a"] is False
    assert tc1.get("/capabilities").json()["agent_a_operational"] is False

    # Case 2: Local primary down + Gemini key present -> degraded=True, operational=True, key never leaked
    fake_secret = "AIzaSyAnotherSecret9876543210XYZ"
    r_deg = FallbackTextLLMProvider(
        primary=_DownLocal(model="qwen3:4b"),
        fallback=GeminiTextLLMProvider(api_key=fake_secret, model="gemini-3.8-flash"),
    )
    c2 = Container.build(settings=vis.settings, vision_service=vis, text_llm_provider=r_deg)
    tc2 = TestClient(create_app(container=c2))
    raw_rd2 = tc2.get("/readiness")
    assert fake_secret not in raw_rd2.text
    rd2 = raw_rd2.json()
    assert rd2["text_llm"]["available"] is True
    assert rd2["text_llm"]["degraded"] is True
    assert rd2["text_llm"]["primary_available"] is False
    assert rd2["text_llm"]["fallback_available"] is True
    assert rd2["text_llm"]["gemini_key_present"] is True
    assert rd2["agents"]["agent_a"] is True
    assert tc2.get("/capabilities").json()["agent_a_operational"] is True

    # Case 3: Swapping local & Gemini models strictly via environment variables (no Agent A edits)
    monkeypatch.setenv("GAIA_TEXT_LLM_ROUTING_MODE", "primary_with_fallback")
    monkeypatch.setenv("GAIA_TEXT_LLM_PRIMARY_PROVIDER", "ollama")
    monkeypatch.setenv("GAIA_TEXT_LLM_OLLAMA_MODEL", "qwen3:8b-custom")
    monkeypatch.setenv("GAIA_TEXT_LLM_FALLBACK_PROVIDER", "gemini")
    monkeypatch.setenv("GAIA_TEXT_LLM_GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-stub")
    monkeypatch.setenv("GAIA_TEXT_LLM_GEMINI_ALLOW_FARM_CONTEXT", "false")
    swapped = build_text_llm_provider_from_settings(Settings())
    assert isinstance(swapped, FallbackTextLLMProvider)
    assert swapped.primary is not None and swapped.primary.model_id == "qwen3:8b-custom"
    assert swapped.fallback is not None and swapped.fallback.model_id == "gemini-2.5-flash"
    assert swapped.allow_cloud_farm_context is False
    assert strip_reasoning_tokens("<think>a</think>hello<think>partial") == "hello"
