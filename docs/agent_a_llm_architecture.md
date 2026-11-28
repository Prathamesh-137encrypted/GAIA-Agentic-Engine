# GAIA Agent A — Provider-Independent LLM & Fallback Architecture

## 1. Architecture Overview

GAIA Agent A (`FarmAssistantAgent` in [assistant.py](file:///P:/gaia/gaia/agents/agent_a/assistant.py)) owns agricultural planning, tool allowlist enforcement, SQL/coverage/knowledge retrieval, and response synthesis without being coupled to any specific LLM vendor or model family.

```text
Agent A (FarmAssistantAgent / AgentAPlanner)
   │
   ▼
TextLLMProvider Contract (gaia/providers/text_llm.py)
   │
   ▼
FallbackTextLLMProvider Router (gaia/providers/llm_router.py)
   ├── Primary Provider ──► OllamaTextLLMProvider (http://127.0.0.1:11434/api/chat)
   │                    └─► OpenAICompatibleTextLLMProvider / llamacpp (http://127.0.0.1:11435/v1)
   └── Backup Provider  ──► GeminiTextLLMProvider (google-genai SDK, GEMINI_API_KEY)
```

---

## 2. Normalized Provider Contract (`gaia/providers/text_llm.py`)

Every adapter implements `TextLLMProvider`:

- **Inputs (`generate_chat` / `generate_text`)**:
  - `system_prompt: str`
  - `messages: list[TextMessage]` (`role`: `"system" | "user" | "assistant" | "tool"`, `content`, `tool_calls`, `tool_call_id`, `name`)
  - `tools: list[ToolDefinition]` (derived dynamically from `ToolRegistry.list_for_agent("agent_a")`)
  - `response_format: Literal["text", "json"]`, `max_tokens: int`, `temperature: float`, `timeout_sec: float | None`
  - `contains_farm_context: bool` (tracks whether private farm/telemetry/diagnosis context is included)
- **Normalized Output (`TextGenerationResponse`)**:
  - `text`, `tool_calls: list[ToolCallRequest]`, `model`, `provider`, `completion_status` (`"completed" | "tool_calls" | "refusal" | "error"`), `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`), `latency_ms`, `fallback_used`, `fallback_reason`, `error_code`, `error_message`, `attempted_providers`
- **Reasoning / CoT Redaction**:
  - `strip_reasoning_tokens()` removes `<think>...</think>` blocks and truncated `<think>` tails before returning text or emitting logs.
- **Error Classification (`TextLLMProviderError`)**:
  - Carries explicit `code`, `retryable_with_fallback`, `provider`, `model`, and redacted message (`sanitize_text`).

---

## 3. Adapters

### A. Local Ollama Adapter ([ollama_llm.py](file:///P:/gaia/gaia/providers/ollama_llm.py))

- `OllamaTextLLMProvider` targets local `POST http://127.0.0.1:11434/api/chat` (`stream=False`, `think=False`, `keep_alive=GAIA_TEXT_LLM_OLLAMA_KEEP_ALIVE`).
- **Local-only guard**: `is_local_url()` rejects non-loopback hosts with `remote_ollama_disallowed` (`trust_env=False` bypasses external proxies for localhost).
- Supports multi-turn tool calling, `tool` responses, JSON `format`, token usage (`prompt_eval_count` / `eval_count`), and live model verification via `/api/tags` (`probe_health()`).

### B. Local `llama.cpp` / OpenAI-Compatible Adapter ([text_llm.py](file:///P:/gaia/gaia/providers/text_llm.py))

- `OpenAICompatibleTextLLMProvider` supports both local `ggml.llamacpp` (`llama-server.exe` serving GGUF weights such as `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` on `http://127.0.0.1:11435/v1` without requiring an external API key) and standard OpenAI-compatible servers.
- Verifies loaded models via `GET /v1/models` and supports full `tools` + `tool_calls` + `tool` message serialization.

### C. Google Gemini Backup Adapter ([gemini_llm.py](file:///P:/gaia/gaia/providers/gemini_llm.py))

- `GeminiTextLLMProvider` uses the official `google-genai` SDK (`from google import genai` / `client.aio.models.generate_content`).
- Translates normalized `ToolDefinition`, `TextMessage` tool calls/responses, `system_instruction`, and `response_mime_type="application/json"`.
- Reads credentials strictly from `GEMINI_API_KEY`; never exposes the key in `/readiness`, `/capabilities`, exception messages, or logs.

---

## 4. Failover Routing & Cloud Data-Transfer Policy ([llm_router.py](file:///P:/gaia/gaia/providers/llm_router.py))

`FallbackTextLLMProvider` routes each LLM call cleanly:

1. **Recoverable primary errors trigger automatic fallback** (when `GAIA_TEXT_LLM_ROUTING_MODE=primary_with_fallback` and `GAIA_TEXT_LLM_FALLBACK_ENABLED=true`):
   - `provider_connection_failed`, `provider_timeout`, `provider_unavailable`, `model_not_found`, `model_load_failed`, `provider_server_error`, `invalid_response`.
2. **Non-fallbackable errors never trigger fallback**:
   - `invalid_request`, `invalid_arguments`, `unauthorized`, `permission_denied`, `safety_refusal`, `fallback_blocked_farm_context`.
3. **Tool-execution preservation invariant**:
   - Tools execute inside `FarmAssistantAgent` through `ToolRegistry` (deduplicated per request).
   - If the primary provider fails *after* returning a tool call and receiving the tool result in conversation history, failover happens **at the LLM invocation boundary** — Gemini continues with the existing conversation and tool-result messages without re-executing tools.
4. **Farm-Context Cloud Transfer Policy**:
   - Protected farm telemetry, coverage, plot context, and historical records are never sent to Google's cloud Gemini API unless **`GAIA_TEXT_LLM_GEMINI_ALLOW_FARM_CONTEXT=true`**.
   - While `false` (default), if a farm-context turn fails over and would reach a cloud provider, the router raises `fallback_blocked_farm_context` and Agent A returns `status="unavailable"` with `"cloud_fallback_blocked"` in `unavailable_integrations` rather than silently stripping farm context.
   - To enable cloud failover for farm-context queries after obtaining farmer/deployment approval for cloud telemetry transfer, set `GAIA_TEXT_LLM_GEMINI_ALLOW_FARM_CONTEXT=true` in gitignored `.env`.

---

## 5. Configuration & Model Swapping

Swap local or backup models purely via environment variables without modifying Agent A planner, tools, or orchestration:

```dotenv
GAIA_TEXT_LLM_ROUTING_MODE=primary_with_fallback   # primary_with_fallback | primary_only | fallback_only | none
GAIA_TEXT_LLM_PRIMARY_PROVIDER=ollama              # ollama | llamacpp | openai_compatible | none
GAIA_TEXT_LLM_FALLBACK_PROVIDER=gemini             # gemini | ollama | openai_compatible | none
GAIA_TEXT_LLM_FALLBACK_ENABLED=true

# Ollama (local-only)
GAIA_TEXT_LLM_OLLAMA_BASE_URL=http://127.0.0.1:11434
GAIA_TEXT_LLM_OLLAMA_MODEL=qwen3:4b
GAIA_TEXT_LLM_OLLAMA_TIMEOUT_SECONDS=90
GAIA_TEXT_LLM_OLLAMA_KEEP_ALIVE=10m

# Local llama.cpp GGUF server (when Qwen3 4B is hosted as local GGUF without Ollama)
GAIA_TEXT_LLM_LLAMACPP_BASE_URL=http://127.0.0.1:11435/v1
GAIA_TEXT_LLM_LLAMACPP_MODEL=Qwen3-VL-4B-Instruct-Q4_K_M.gguf
GAIA_TEXT_LLM_LLAMACPP_TIMEOUT_SECONDS=90

# Gemini fallback (store key only in gitignored .env or secret manager)
GEMINI_API_KEY=
GAIA_TEXT_LLM_GEMINI_MODEL=gemini-3.8-flash
GAIA_TEXT_LLM_GEMINI_TIMEOUT_SECONDS=45
GAIA_TEXT_LLM_GEMINI_ALLOW_FARM_CONTEXT=false
```

To add a future provider (e.g., Anthropic, vLLM, or HuggingFace TGI):
1. Implement `TextLLMProvider` (`is_configured()`, `probe_health()`, `generate_chat()`, `generate_text()`).
2. Register it in `_build_single_text_provider()` inside [container.py](file:///P:/gaia/gaia/container.py).
3. Configure `GAIA_TEXT_LLM_PRIMARY_PROVIDER` or `GAIA_TEXT_LLM_FALLBACK_PROVIDER` in `.env`.

---

## 6. Grounding, Coverage, Knowledge & Readiness

- **Numerical Grounding & Anti-Hallucination**: `PostgresFarmDataProvider` computes deterministic `authoritative_summaries` (`raw_mean_value`, `weighted_window_mean`, `unweighted_window_mean`, `reading_count`, `window_count`, `aggregation_basis`), preventing LLM window-averaging errors on unequal-size time buckets. `FarmAssistantAgent` injects compact tool projections into LLM context and runs a post-synthesis grounding safeguard against SQL facts.
- **Sensor Coverage Distinction**: `FarmCoverageTool` classifies sensors across `currently_disabled_sensors`, `historically_disabled_sensors`, `offline_sensors`, `missing_only_sensors`, `no_historical_data`, and `unknown`, never conflating missing or offline readings with disabled sensors.
- **Knowledge Retrieval**: With `GAIA_EMBEDDING_*` unset, `semantic_search_ready` stays `false` and `FarmSemanticSearchTool` default `hybrid` mode reports `embedding_model_not_configured`, while `FarmContextTool` falls back automatically to PostgreSQL lexical FTS + `pg_trgm` (`agent_knowledge_chunks_v`) and preserves an explicit warning.
- **Gemini Backup Status**: `gemini-3.8-flash` is validated via `google-genai`; live cloud failover remains **not tested** until `GEMINI_API_KEY` is supplied in `.env` (mocked fallback & error-redaction tests run in default CI).
- **Local Lifecycle Scripts**: Use `scripts/start_gaia.ps1`, `scripts/stop_gaia.ps1`, and `scripts/status_gaia.ps1` (`llama-server` runs `-ngl 0 --ctx-size 8192` to keep RTX 3050 VRAM free for Agent B).
- `GET /readiness` (`text_llm` section): reports `configured`, `available`, `degraded`, `routing_mode`, `primary_configured`, `primary_available`, `primary_provider`, `primary_model`, `fallback_configured`, `fallback_available`, `fallback_enabled`, `gemini_key_present` (boolean only), `allow_cloud_farm_context`, `last_used_provider`, `last_used_model`, `last_fallback_used`, and `last_fallback_reason`.
- `GET /capabilities`: reports `agent_a_operational` and `agents` based on live provider readiness (`probe_health()`).

```powershell
# Default unit, mocked provider/router, and cross-app suite (fast, zero network/GPU)
cd P:\gaia
.\venv\Scripts\python.exe -m pytest -v -rs

# Opt-in live local Qwen3-4B + llama.cpp/Ollama + PostgreSQL Agent A integration tests
$env:GAIA_RUN_LLM_INTEGRATION = "1"
.\venv\Scripts\python.exe -m pytest tests/test_integration_llm_qwen_gemini.py -v -rs
```
