r"""Opt-in live integration tests for local Qwen 3 4B, Ollama runtime, Gemini smoke, and live Postgres Agent A.

Skipped by default so unit and mocked suites run cleanly without local model servers or paid APIs.
Run explicitly with:
  $env:GAIA_RUN_LLM_INTEGRATION = "1"
  .\venv\Scripts\python.exe -m pytest tests/test_integration_llm_qwen_gemini.py -v -s
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from gaia.agents.agent_a.schemas import AgentAChatRequest
from gaia.config import Settings
from gaia.container import Container
from gaia.pipeline_b.schemas import TrustedBackendContext
from gaia.providers.farm_data.postgres import PostgresFarmDataProvider
from gaia.providers.gemini_llm import GeminiTextLLMProvider
from gaia.providers.llm_router import FallbackTextLLMProvider
from gaia.providers.ollama_llm import OllamaTextLLMProvider
from gaia.providers.text_llm import (
    OpenAICompatibleTextLLMProvider,
    TextLLMProviderError,
    TextMessage,
    ToolDefinition,
)
from tests.test_integration_postgres import _backend_preset_schema

RUN_LLM_INT = os.getenv("GAIA_RUN_LLM_INTEGRATION", "").strip().lower() in {"1", "true", "yes"}

def _discover_gguf_path() -> Path:
    if env_val := os.getenv("GAIA_QWEN_GGUF_PATH"):
        return Path(env_val)
    roots: list[Path] = []
    if hf_home := os.getenv("HF_HOME"):
        roots.append(Path(hf_home) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    for hub_dir in roots:
        if hub_dir.exists():
            matches = sorted(hub_dir.glob("**/*Qwen3*4B*Q4_K_M*.gguf"))
            if matches:
                return matches[0]
    return roots[-1] / "Qwen3-VL-4B-Instruct-Q4_K_M.gguf"


def _discover_llama_server() -> Path:
    if env_val := os.getenv("GAIA_LLAMA_SERVER_EXE"):
        return Path(env_val)
    if which := shutil.which("llama-server"):
        return Path(which)
    winget_root = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
    matches = sorted(winget_root.glob("ggml.llamacpp*/**/llama-server.exe")) if winget_root.exists() else []
    return matches[0] if matches else Path("llama-server")


def _discover_ollama_exe() -> Path:
    if env_val := os.getenv("GAIA_OLLAMA_EXE"):
        return Path(env_val)
    if which := shutil.which("ollama"):
        return Path(which)
    return Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"


_LOCAL_QWEN3_4B_GGUF = _discover_gguf_path()
_LLAMA_SERVER_EXE = _discover_llama_server()
_OLLAMA_EXE = _discover_ollama_exe()


def _wait_http(url: str, timeout_s: float = 35.0, proc: subprocess.Popen[bytes] | None = None) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            r = httpx.get(url, timeout=1.5, trust_env=False)
            if r.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    return False


@pytest.fixture(scope="module")
def live_qwen3_4b_url(tmp_path_factory: pytest.TempPathFactory):
    """Yield local Qwen 3 4B OpenAI-compatible base URL (reusing running server or spawning llama-server.exe)."""
    if not RUN_LLM_INT:
        pytest.skip("Set GAIA_RUN_LLM_INTEGRATION=1 to run live local Qwen/Ollama integration tests.")
    configured_url = os.getenv("GAIA_TEST_QWEN_BASE_URL")
    if configured_url:
        yield configured_url
        return
    if not (_LOCAL_QWEN3_4B_GGUF.exists() and _LLAMA_SERVER_EXE.exists()):
        pytest.skip("Local Qwen3-VL-4B-Instruct-Q4_K_M.gguf or llama-server.exe not found on disk.")

    port = 11439
    base = f"http://127.0.0.1:{port}/v1"
    log_dir = tmp_path_factory.mktemp("llama")
    proc: subprocess.Popen[bytes] | None = None
    last_err = ""
    for ngl in ("20", "12", "0"):
        log_path = log_dir / f"server_ngl{ngl}.err.log"
        err_fh = log_path.open("wb")
        proc = subprocess.Popen(
            [
                str(_LLAMA_SERVER_EXE),
                "-m",
                str(_LOCAL_QWEN3_4B_GGUF),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--ctx-size",
                "3584",
                "--parallel",
                "1",
                "--jinja",
                "-ngl",
                ngl,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=err_fh,
        )
        if _wait_http(f"{base}/models", timeout_s=45.0, proc=proc):
            try:
                yield base
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                err_fh.close()
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        err_fh.close()
        last_err = log_path.read_text(encoding="utf-8", errors="ignore")[-1200:]
    raise AssertionError(f"llama-server.exe failed to become ready. Tail:\n{last_err}")


@pytest.mark.integration
def test_live_local_qwen3_4b_text_tool_calling_timeouts_and_errors(live_qwen3_4b_url: str) -> None:
    prov = OpenAICompatibleTextLLMProvider(
        provider_name="llamacpp",
        model="Qwen3-VL-4B-Instruct-Q4_K_M.gguf",
        base_url=live_qwen3_4b_url,
        timeout_sec=90.0,
        local_only=True,
        require_api_key=False,
    )
    ok, reason = asyncio.run(prov.probe_health())
    assert ok is True, f"Health probe failed: {reason}"

    # 1. Text-generation smoke test (zero leaked <think> tags)
    smoke = asyncio.run(
        prov.generate_chat(
            system_prompt="Reply concisely in one plain sentence without reasoning tags.",
            messages=[TextMessage(role="user", content="Name two preventive agronomic practices for cotton.")],
            max_tokens=160,
            temperature=0.0,
        )
    )
    assert smoke.text and "<think>" not in smoke.text.lower()
    assert smoke.provider == "llamacpp"
    assert smoke.usage and (smoke.usage.total_tokens or 0) > 0

    # 2. Real Qwen multi-turn native tool calling -> receives tool output -> final answer
    tools = [
        ToolDefinition(
            name="farm_telemetry_query",
            description="Query farm SQL soil moisture and temperature averages.",
            parameters={
                "type": "object",
                "properties": {
                    "farm_id": {"type": "string"},
                    "sensor_names": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["farm_id", "sensor_names"],
            },
        )
    ]
    t1 = asyncio.run(
        prov.generate_chat(
            system_prompt="You are GAIA Agent A. Always call farm_telemetry_query when asked for soil moisture numbers.",
            messages=[TextMessage(role="user", content="Check my soil_moisture average on farm_demo_1.")],
            tools=tools,
            max_tokens=200,
            temperature=0.0,
        )
    )
    assert t1.completion_status == "tool_calls", f"Expected tool_calls, got text={t1.text!r}"
    assert t1.tool_calls[0].name == "farm_telemetry_query"

    t2 = asyncio.run(
        prov.generate_chat(
            system_prompt="Summarize the retrieved SQL reading accurately in one sentence.",
            messages=[
                TextMessage(role="user", content="Check my soil_moisture average on farm_demo_1."),
                TextMessage(role="assistant", content=t1.text, tool_calls=t1.tool_calls),
                TextMessage(
                    role="tool",
                    name="farm_telemetry_query",
                    tool_call_id=t1.tool_calls[0].call_id,
                    content=json.dumps({"sensor": "soil_moisture", "mean_value": 40.3, "unit": "%", "reading_count": 4}),
                ),
            ],
            max_tokens=160,
            temperature=0.0,
        )
    )
    assert "40.3" in t2.text

    # 3. Timeout handling & unavailable runtime handling
    with pytest.raises(TextLLMProviderError) as ei_to:
        asyncio.run(
            prov.generate_chat(
                system_prompt="Write a short sentence.",
                messages=[TextMessage(role="user", content="Explain soil health.")],
                timeout_sec=0.01,
            )
        )
    assert ei_to.value.code == "provider_timeout"

    down = OpenAICompatibleTextLLMProvider(
        provider_name="llamacpp",
        model="Qwen3-VL-4B-Instruct-Q4_K_M.gguf",
        base_url="http://127.0.0.1:11999/v1",
        local_only=True,
        require_api_key=False,
    )
    assert asyncio.run(down.probe_health()) == (False, "provider_connection_failed")


@pytest.mark.integration
def test_live_agent_a_with_qwen3_4b_and_seeded_postgres_plus_policy(live_qwen3_4b_url: str, tmp_path: Path) -> None:
    pg_url = os.getenv("GAIA_FARM_DATABASE_URL")
    if not pg_url:
        pytest.skip("Set GAIA_FARM_DATABASE_URL (gaia_agent_reader) alongside GAIA_RUN_LLM_INTEGRATION=1.")

    from gaia.services.vision_diagnosis import VisionDiagnosisService
    from gaia_vlm.serve import create_app

    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    cfg = Settings(
        classifier_path=ckpt,
        adapter_dir=adapter,
        fallback_adapter_dir=adapter,
        farm_database_url=pg_url,
        farm_schema=_backend_preset_schema(),
        service_auth_token="llm-pg-token",
    )
    vis = VisionDiagnosisService(
        settings=cfg,
        predict_fn=lambda *a, **kw: {"raw_text": "{}", "vlm_valid_json": True, "parsed": {"plant": "Cotton", "health_status": "healthy", "condition": "Healthy", "quality_metrics": {"is_acceptable": True}}},
        classifier_factory=lambda p, d: type("Clf", (), {"device": "cpu"})(),
        vlm_loader=lambda ad, bid, loc: (type("VLM", (), {"device": "cpu"})(), object()),
    )
    primary = OpenAICompatibleTextLLMProvider(
        provider_name="llamacpp",
        model="Qwen3-VL-4B-Instruct-Q4_K_M.gguf",
        base_url=live_qwen3_4b_url,
        timeout_sec=90.0,
        local_only=True,
        require_api_key=False,
    )
    router = FallbackTextLLMProvider(
        primary=primary,
        fallback=GeminiTextLLMProvider(api_key=None, model="gemini-3.8-flash"),
        routing_mode="primary_with_fallback",
        fallback_enabled=True,
        allow_cloud_farm_context=False,
    )
    farm_prov = PostgresFarmDataProvider(
        database_url=pg_url,
        schema=_backend_preset_schema(),
        enable_rls_context=True,
    )
    container = Container.build(settings=cfg, vision_service=vis, farm_provider=farm_prov, text_llm_provider=router)
    try:
        with TestClient(create_app(container=container)) as client:
            rd = client.get("/readiness").json()
            assert rd["farm_data"]["connected"] is True
            assert rd["text_llm"]["available"] is True
            assert rd["text_llm"]["primary_provider"] == "llamacpp"
            assert rd["agents"]["agent_a"] is True

            caps = client.get("/capabilities").json()
            assert caps["agent_a_operational"] is True
            assert "agent_a" in caps["agents"]

            # 1. Mode 1 (query_my_farm): Qwen + live Backend Postgres views
            req = AgentAChatRequest(
                request_id="live_llm_pg_1",
                session_id="live_sess_1",
                mode="query_my_farm",
                language="en",
                lookback_hours=72,
                message="What was my average soil moisture over the last 72 hours?",
                trusted_context=TrustedBackendContext(
                    user_id="dev_farmer_1",
                    farm_id="farm_demo_1",
                    plot_id="plot_north_1",
                    farm_authorized=True,
                ),
            )
            r_farm = client.post(
                "/internal/v1/agent-a/chat",
                headers={"X-GAIA-Service-Token": "llm-pg-token"},
                json=json.loads(req.model_dump_json()),
            )
            assert r_farm.status_code == 200
            body = r_farm.json()
            assert body["text_generation_status"] == "applied", f"Unexpected body={body!r}"
            assert body["llm_provider"] == "llamacpp"
            assert body["fallback_used"] is False
            assert "<think>" not in body["answer"].lower()
            assert any(t in body["tools_invoked"] for t in ("farm_telemetry_query", "farm_context"))

            # Verify returned SQL average matches independent direct PG query on agent_raw_telemetry_v
            now_dt = datetime.now(UTC)
            direct = farm_prov._run_readonly_sync(
                "SELECT count(*)::int AS cnt, avg(value) AS avg_v "
                "FROM public.agent_raw_telemetry_v "
                "WHERE farm_id='farm_demo_1' AND plot_id='plot_north_1' AND sensor_name='soil_moisture' "
                "  AND recorded_at >= :st AND recorded_at <= :et AND quality_status='ok' AND value IS NOT NULL",
                {"st": now_dt - timedelta(hours=72), "et": now_dt},
                farm_id="farm_demo_1",
                plot_id="plot_north_1",
            )[0]
            obs = [o for o in body["relevant_numerical_observations"] if o["sensor_name"] == "soil_moisture"]
            assert obs and obs[0]["reading_count"] == direct["cnt"]
            assert obs[0]["mean_value"] == pytest.approx(direct["avg_v"], rel=1e-2)

            # 2. Mode 2 (open_ended): answers general agronomy without touching farm DB
            req_open = AgentAChatRequest(
                request_id="live_llm_open_1",
                mode="open_ended",
                language="en",
                allow_web_search=False,
                message="What cultural practices reduce leaf blight spread in cotton crops?",
                trusted_context=TrustedBackendContext(user_id="dev_farmer_1", farm_id="farm_demo_1", farm_authorized=True),
            )
            r_open = client.post(
                "/internal/v1/agent-a/chat",
                headers={"X-GAIA-Service-Token": "llm-pg-token"},
                json=json.loads(req_open.model_dump_json()),
            )
            assert r_open.status_code == 200
            ob = r_open.json()
            assert ob["status"] == "completed"
            assert not any(t.startswith("farm_") for t in ob["tools_invoked"])
    finally:
        farm_prov.dispose()

    # 3. Simulated local outage with Gemini key stub: farm_context transfer BLOCKED cleanly when policy=false
    down_router = FallbackTextLLMProvider(
        primary=OllamaTextLLMProvider(model="qwen3:4b", base_url="http://127.0.0.1:11999"),
        fallback=GeminiTextLLMProvider(api_key="AIzaSyStubPolicyTestOnly0000000000000", model="gemini-3.8-flash"),
        allow_cloud_farm_context=False,
    )
    c_block = Container.build(settings=cfg, vision_service=vis, farm_provider=None, text_llm_provider=down_router)
    with TestClient(create_app(container=c_block)) as tc_block:
        blk_res = tc_block.post(
            "/internal/v1/agent-a/chat",
            headers={"X-GAIA-Service-Token": "llm-pg-token"},
            json=json.loads(
                AgentAChatRequest(
                    request_id="live_policy_block",
                    mode="query_my_farm",
                    message="What was my average soil moisture yesterday?",
                    trusted_context=TrustedBackendContext(user_id="dev_farmer_1", farm_id="farm_demo_1", farm_authorized=True),
                ).model_dump_json()
            ),
        )
        assert blk_res.status_code == 200
        assert blk_res.json()["error_code"] == "fallback_blocked_farm_context"
        assert "cloud_fallback_blocked" in blk_res.json()["unavailable_integrations"]


@pytest.mark.integration
def test_live_ollama_daemon_probe() -> None:
    if not RUN_LLM_INT:
        pytest.skip("Set GAIA_RUN_LLM_INTEGRATION=1 to run Ollama live probe.")
    if not _OLLAMA_EXE.exists():
        pytest.skip("Ollama executable not installed.")

    env = dict(os.environ)
    env["OLLAMA_HOST"] = "127.0.0.1:11438"
    op = subprocess.Popen(
        [str(_OLLAMA_EXE), "serve"],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert _wait_http("http://127.0.0.1:11438/api/tags", timeout_s=20.0)
        q3 = OllamaTextLLMProvider(model="qwen3:4b", base_url="http://127.0.0.1:11438")
        # Verifies honestly that qwen3:4b is not pulled in Ollama while qwen2.5-coder:1.5b IS present
        assert asyncio.run(q3.probe_health()) == (False, "model_not_found")
        q25 = OllamaTextLLMProvider(model="qwen2.5-coder:1.5b", base_url="http://127.0.0.1:11438")
        assert asyncio.run(q25.probe_health()) == (True, None)
    finally:
        op.terminate()
        op.wait(timeout=5)


@pytest.mark.integration
def test_live_gemini_smoke_if_key_configured() -> None:
    if not RUN_LLM_INT:
        pytest.skip("Set GAIA_RUN_LLM_INTEGRATION=1 to run Gemini smoke check.")
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        pytest.skip("GEMINI_API_KEY is not configured; live Gemini API smoke test skipped cleanly.")
    gem = GeminiTextLLMProvider(api_key=key, model=os.getenv("GAIA_TEXT_LLM_GEMINI_MODEL", "gemini-3.8-flash"), timeout_sec=30.0)
    resp = asyncio.run(
        gem.generate_chat(
            system_prompt="Reply with JSON {\"ok\": true} only.",
            messages=[TextMessage(role="user", content="ping")],
            response_format="json",
            max_tokens=32,
            temperature=0.0,
        )
    )
    assert resp.provider == "gemini" and resp.text
