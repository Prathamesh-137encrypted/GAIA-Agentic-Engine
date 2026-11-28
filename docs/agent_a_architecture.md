# GAIA Agent A — Farm Assistant Architecture

**Agent ID:** `agent_a`
**Service:** Stateless GAIA Agentic Engine (`gaia_vlm.serve`)
**Branch Baseline Target:** `feat/agent-a-farm-assistant`

---

## 1. Purpose & Responsibility Boundaries

`FarmAssistantAgent` (`Agent A`) is the **text-centric agricultural assistant** inside the stateless GAIA Agentic Engine:
- Receives authenticated JSON requests from the GAIA Backend (`POST /internal/v1/agent-a/chat`).
- Plans tool selection cleanly using bounded LLM-assisted structured planning paired with deterministic Python policy gates (`AgentAPlanner`).
- Executes authorized shared tools via the single shared `ToolRegistry` (`AGENT_A_ALLOWLIST`).
- Never imports or depends on Agent B's vision models (`ConvNeXt-Tiny`, `Qwen3-VL-2B`, or `VisionDiagnosisService`).
- Never stores conversations, creates databases/RAG pipelines, or mutates farm data; the **GAIA Backend** owns user authentication, session history, ingestion, and PostgreSQL + pgvector storage.

---

## 2. Module Layout

```text
gaia/
├── providers/
│   └── text_llm.py                # TextLLMProvider interface, TextLLMConfig, OpenAICompatibleTextLLMProvider
├── agents/
│   └── agent_a/
│       ├── __init__.py
│       ├── schemas.py             # AgentAChatRequest, AgentAChatResponse, NumericalObservation, ConversationTurn
│       ├── context.py             # AgentAContext.from_chat_request() (strictly enforces TrustedBackendContext)
│       ├── planner.py             # AgentAPlanner (bounded JSON intent + deterministic mode/security gates)
│       ├── assistant.py           # FarmAssistantAgent orchestrator
│       └── prompts/
│           └── system.py          # Planner & grounded synthesis system prompts
└── api/
    ├── agent_a.py                 # POST /internal/v1/agent-a/chat (guarded by verify_service_caller)
    └── operational.py             # Updated /readiness (vision + text_llm + farm_data + embedder) & /capabilities
```

---

## 3. Shared Tool Ecosystem & Allowlist (`AGENT_A_ALLOWLIST`)

Agent A shares the same `ToolRegistry` and `BaseTool` / `FarmDataProvider` implementations as Agent B under an explicit allowlist defined in [registry.py](file:///P:/gaia/gaia/tools/registry.py):

- **Allowed for `agent_a` (9 tools):**
  1. `farm_telemetry_query` ([telemetry_query.py](file:///P:/gaia/gaia/tools/farm/telemetry_query.py)) — SQL numeric aggregates/readings
  2. `farm_semantic_search` ([semantic_search.py](file:///P:/gaia/gaia/tools/farm/semantic_search.py)) — pgvector retrieval with strict `EmbeddingConfig` parity
  3. `farm_coverage` ([coverage.py](file:///P:/gaia/gaia/tools/farm/coverage.py)) — device/sensor connectivity & missing intervals
  4. `farm_context` ([context.py](file:///P:/gaia/gaia/tools/farm/context.py)) — parallel SQL + coverage + semantic coordination
  5. `web_search` ([web_search.py](file:///P:/gaia/gaia/tools/research/web_search.py)) — bounded Indian agricultural literature search
  6. `remedy_research` ([remedy_research.py](file:///P:/gaia/gaia/tools/research/remedy_research.py)) — cultural, biological & preventive IPM options
  7. `treatment_verification` ([treatment_verification.py](file:///P:/gaia/gaia/tools/research/treatment_verification.py)) — blocks unverified pesticide dosages/mixing claims
  8. `weather` ([weather.py](file:///P:/gaia/gaia/tools/environment/weather.py)) — strictly uses `registered_farm_location`
  9. `translation` ([translation.py](file:///P:/gaia/gaia/tools/language/translation.py)) — post-synthesis localization (`mr`, `hi`, `en`, `ta`, `kn`)
- **Explicitly Excluded:** `vision_diagnosis`, `gemini_second_opinion`, `nearby_agri_shops` (blocked by `ToolRegistry` with `tool_not_allowlisted`).

---

## 4. Operating Modes & Deterministic Planning (`AgentAPlanner`)

`AgentAPlanner` runs a non-recursive single planning step: an optional bounded structured JSON call to `TextLLMProvider` (falling back deterministically to `_heuristic_proposal` on parse error/timeout), followed by mandatory Python policy enforcement:

| Operating Mode | Priority & Tool Routing | Web Search Policy | Farm Access Policy |
| --- | --- | --- | --- |
| **`query_my_farm`** | Prioritizes authorized SQL telemetry (`farm_telemetry_query`), coverage (`farm_coverage`), semantic retrieval (`farm_semantic_search`), or combined (`farm_context`). | **Not invoked automatically.** Skipped unless explicit research keywords exist or request policy (`allow_web_search=true`) genuinely permits it. | Runs **only** when `trusted_context.farm_authorized=true` and `farm_id` is non-empty; otherwise skipped with `unauthorized_or_missing_farm`. |
| **`open_ended`** | Prioritizes external agricultural knowledge (`web_search`, plus `remedy_research` + `treatment_verification` when disease/spray topics appear). | Enabled by default unless `allow_web_search=false` or credentials are missing (`unavailable`). | Invoked **only** when the user explicitly requests own-farm context (e.g., *"on my farm"*, *"my soil moisture"*) **and** farm authorization is verified. |

Safety & grounding invariants enforced across all modes:
- Maximum tool-call budget (`max_tool_calls=8`), per-tool timeouts (`per_tool_timeout_sec=10.0`), and sanitized error traces (`ToolTraceEntry`).
- Retrieved SQL sensor measurements (`NumericalObservation` + `retrieved_measurements_summary`) are kept structurally distinct from generated `interpretation`.
- Missing readings (`None` / `offline` / `no_reading`) and unconfigured providers are never coerced or fabricated; explicit `unavailable` status is returned (`text_llm_not_configured`, `farm_db_not_configured`, `backend_schema_not_configured`, `embedding_model_not_configured`, `provider_not_configured`).

---

## 5. Text Model Abstraction (`TextLLMProvider`)

Defined in [text_llm.py](file:///P:/gaia/gaia/providers/text_llm.py):
- `TextLLMProvider` exposes `is_configured() -> (bool, reason_code)` and `async generate_text(system_prompt, messages, response_format, max_tokens, temperature)`.
- Includes `OpenAICompatibleTextLLMProvider` driven cleanly by `GAIA_TEXT_LLM_*` environment variables.
- Completely decoupled from `gaia_vlm` ConvNeXt / Qwen3-VL checkpoints.
- If unconfigured (`GAIA_TEXT_LLM_PROVIDER=none` or missing model/URL/key), `FarmAssistantAgent` returns `status="unavailable"`, `text_generation_status="unavailable"`, and `"text_llm"` in `unavailable_integrations` rather than fabricating responses.

---

## 6. API Contract (`POST /internal/v1/agent-a/chat`)

Requires Backend service authentication (`Authorization: Bearer <GAIA_SERVICE_AUTH_TOKEN>` or `X-GAIA-Service-Token`).

### Request Example

```json
{
  "request_id": "req_001",
  "session_id": "session_001",
  "agent": "agent_a",
  "mode": "query_my_farm",
  "language": "mr",
  "message": "What was the average soil moisture yesterday?",
  "trusted_context": {
    "user_id": "user_001",
    "farm_id": "farm_001",
    "plot_id": null,
    "farm_authorized": true
  },
  "conversation_history": []
}
```

### Response Shape (`AgentAChatResponse`)

```json
{
  "request_id": "req_001",
  "session_id": "session_001",
  "agent_id": "agent_a",
  "status": "completed",
  "mode": "query_my_farm",
  "language": "mr",
  "answer": "...",
  "retrieved_measurements_summary": "soil_moisture: avg=24.5 %, min=20.1, max=28.4, readings=24, status=ok",
  "interpretation": "...",
  "key_findings": ["..."],
  "relevant_numerical_observations": [
    {
      "sensor_name": "soil_moisture",
      "mean_value": 24.5,
      "min_value": 20.1,
      "max_value": 28.4,
      "reading_count": 24,
      "unit": "%",
      "quality_status": "ok",
      "source": "sql_telemetry"
    }
  ],
  "sensor_coverage": null,
  "sources": [],
  "tools_invoked": ["farm_telemetry_query", "translation"],
  "tools_skipped": ["web_search"],
  "unavailable_integrations": [],
  "execution_trace": [],
  "text_generation_status": "applied",
  "translation_status": "applied",
  "warnings": [],
  "timings": {"planning_ms": 1.2, "tools_ms": 3.4, "generation_ms": 5.1, "total_ms": 11.0}
}
```

---

## 7. Known Limitations & Pending Integration Dependencies

1. **Text LLM Credentials:** `GAIA_TEXT_LLM_PROVIDER` defaults to `"none"`; configure `GAIA_TEXT_LLM_PROVIDER`, `GAIA_TEXT_LLM_MODEL`, `GAIA_TEXT_LLM_BASE_URL`, and `GAIA_TEXT_LLM_API_KEY` (or inject a custom `TextLLMProvider`) to enable Agent A (`agent_a_operational=true` on `/capabilities`).
2. **PostgreSQL Views & Rover Sensor Registry:** `PostgresFarmDataProvider` remains unconfigured (`farm_db_not_configured` / `backend_schema_not_configured`) until real Backend DDL/views and MQ-5/MQ-6/DHT11/ultrasonic allowlist mappings are connected.
3. **Compatible Query Embedder:** Semantic retrieval stays `unavailable` (`embedding_model_not_configured`) until `QueryEmbedderProtocol` + matching `GAIA_EMBEDDING_*` specs are supplied.
4. **External Web Search / Weather / Translation Providers:** Return honest `unavailable` until API adapters/keys are wired cleanly into `Container`.
