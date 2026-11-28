# GAIA Shared Architecture & API Integration Contract

This document defines the exact integration boundary and implemented HTTP APIs between **GAIA Backend** (`GAIA-Backend`) and **GAIA Agentic Engine** (`GAIA-Agentic-Engine`).

> **Rule for Frontend & Client Developers:** See [FRONTEND_INTEGRATION.md](FRONTEND_INTEGRATION.md). **All normal user-facing frontend requests go through GAIA Backend (`/api/v1/...`).** Internal Engine routes (`/internal/v1/...`) and PostgreSQL must never be exposed publicly.

---

## 1. System Architecture & Ownership Boundary

```text
Frontend / Mobile Client
        │  HTTPS / JSON + Multipart (Authorization: Bearer <user_token>)
        ▼
GAIA Backend (:8000)
  ├── Owns: Users, Auth, RBAC, Farms, Plots, Devices, Telemetry Ingestion,
  │         15m Windows, Coverage, Daily Rollups, Media Storage, Session History,
  │         PostgreSQL + pgvector Schema & Alembic Migrations
  │
  ├── Reads/Writes: PostgreSQL 16 + pgvector (:5432 / :5434)
  │
  └── Calls privately (X-GAIA-Service-Token + TrustedBackendContext)
        ▼
GAIA Agentic Engine (:8010, stateless)
  ├── Owns: Agent A Orchestration, Agent B Hybrid Inference Orchestration,
  │         ToolRegistry Allowlists, LLM Provider Routing, Grounding Safeguards
  ├── Reads: 4 Approved PostgreSQL Views (agent_*_v via gaia_agent_reader)
  ├── Calls Agent A Text LLM: Local Qwen (llama.cpp / Ollama) + Optional Gemini Fallback
  └── Runs Agent B Vision: Local ConvNeXt-Tiny + Qwen3-VL-2B QLoRA (GPU/CPU)
```

---

## 2. Backend Public APIs (`/api/v1/*`, Default `:8000`)

All Backend routes sit under `/api/v1`. Non-`2xx` errors return `{"error": {"code": "...", "message": "...", "detail": ...}}`.

### A. Backend Health Endpoint
- **Method & URL:** `GET /api/v1/health`
- **Authentication:** None
- **Response (`200 OK`):** Reports `status` (`"ok" | "degraded"`), `service` (`"gaia-backend"`), `version`, `environment`, `database` (`connected`, `dialect`), `embedding` (`configured`, `provider`, `model`, `version`, `dimensions`, `distance`), `agent_engine` (`reachable`, `status`, `agents`), `window_minutes`, and `pending_dirty_windows`.
- **Example Response:**
```json
{
  "status": "ok",
  "service": "gaia-backend",
  "version": "0.1.0",
  "environment": "development",
  "database": {"connected": true, "dialect": "postgresql"},
  "embedding": {"configured": false, "provider": "none", "model": null, "version": null, "dimensions": null, "distance": "cosine"},
  "agent_engine": {"reachable": true, "status": "ok"},
  "window_minutes": 15,
  "pending_dirty_windows": 0
}
```

### B. Development Auth Token Endpoint (Dev/Test Only)
- **Method & URL:** `POST /api/v1/auth/dev-token`
- **Authentication:** None (forcibly returns `403` unless `GAIA_ENV` is `development` or `test`, `503` if `GAIA_AUTH_TOKEN_SECRET` is unset).
- **Request (`DevTokenRequest`):**
```json
{
  "email": "farmer@example.local",
  "display_name": "Demo Farmer",
  "preferred_language": "en"
}
```
- **Response (`200 OK`, `DevTokenResponse`):**
```json
{
  "access_token": "gaia_tok.<payload>.<signature>",
  "token_type": "bearer",
  "user_id": "dev_farmer_1",
  "email": "farmer@example.local",
  "display_name": "Demo Farmer"
}
```

### C. Backend Assistant Chat Endpoint (Proxies Agent A + Persists Session)
- **Method & URL:** `POST /api/v1/assistant/chat`
- **Authentication:** Required (`Authorization: Bearer <token>`)
- **Request (`AssistantChatIn`):**
```json
{
  "message": "What was the average soil moisture in the last 72 hours?",
  "mode": "query_my_farm",
  "language": "en",
  "farm_id": "farm_demo_1",
  "plot_id": "plot_north_1",
  "device_id": null,
  "session_id": null,
  "allow_web_search": null,
  "lookback_hours": 72,
  "crop_hint": "Cotton"
}
```
- **Response (`200 OK`, `AssistantChatOut`):**
```json
{
  "session_id": "9d73bee4abb343f2b38b61f6c8672c9a",
  "response": {
    "request_id": "agent_a_...",
    "session_id": "9d73bee4abb343f2b38b61f6c8672c9a",
    "agent_id": "agent_a",
    "status": "completed",
    "mode": "query_my_farm",
    "language": "en",
    "answer": "soil_moisture: average 40.73% (raw mean across 6 readings, min 38.5%, max 42.5%).",
    "retrieved_measurements_summary": "soil_moisture: avg=40.7333 %, raw_avg=40.7333 %, min=38.5, max=42.5, readings=6, status=ok.",
    "interpretation": "Measured values are within typical irrigated cotton vegetative range.",
    "key_findings": ["soil_moisture avg=40.7333% across 6 readings"],
    "relevant_numerical_observations": [
      {
        "sensor_name": "soil_moisture",
        "mean_value": 40.7333,
        "min_value": 38.5,
        "max_value": 42.5,
        "reading_count": 6,
        "unit": "%",
        "quality_status": "ok",
        "weighted_window_mean": 40.7333,
        "raw_mean_value": 40.7333,
        "aggregation_basis": "raw_readings",
        "source": "sql_telemetry"
      }
    ],
    "sensor_coverage": null,
    "sources": [],
    "tools_invoked": ["farm_telemetry_query"],
    "tools_skipped": [],
    "unavailable_integrations": [],
    "execution_trace": [],
    "text_generation_status": "applied",
    "translation_status": "not_requested",
    "llm_provider": "llamacpp",
    "llm_model": "Qwen3-VL-4B-Instruct-Q4_K_M.gguf",
    "fallback_used": false,
    "fallback_reason": null,
    "warnings": []
  }
}
```
- **Errors:** `401 authentication_error`, `403 forbidden` (not a member of `farm_id`), `422 validation_error`, `503 agent_unavailable`, `504 agent_timeout`.

### D. Backend Assistant Session Retrieval
- **List Sessions:** `GET /api/v1/assistant/sessions?limit=20` (`Authorization: Bearer <token>`) $\rightarrow$ `list[AssistantSessionOut]`
- **Get Session Messages:** `GET /api/v1/assistant/sessions/{session_id}` (`Authorization: Bearer <token>`)
- **Example Response (`200 OK`):**
```json
{
  "session": {
    "id": "9d73bee4abb343f2b38b61f6c8672c9a",
    "farm_id": "farm_demo_1",
    "plot_id": "plot_north_1",
    "mode": "query_my_farm",
    "language": "en",
    "title": "What was the average soil moisture...",
    "created_at": "2026-11-28T20:01:40Z",
    "updated_at": "2026-11-28T20:01:48Z"
  },
  "messages": [
    {"id": "msg_1", "role": "user", "mode": "query_my_farm", "language": "en", "content": "...", "status": "completed", "text_generation_status": null, "structured_response": null, "warnings": [], "created_at": "..."},
    {"id": "msg_2", "role": "assistant", "mode": "query_my_farm", "language": "en", "content": "...", "status": "completed", "text_generation_status": "applied", "structured_response": {"...": "..."}, "warnings": [], "created_at": "..."}
  ]
}
```
- **Errors:** `401 authentication_error`, `404 http_error` (missing or owned by another user).

### E. Backend Image Diagnosis Endpoint (Proxies Agent B + Persists Diagnosis & Media)
- **Method & URL:** `POST /api/v1/diagnoses` (optional query `?async_mode=true`, optional header `Idempotency-Key: <key>`)
- **Authentication:** Required (`Authorization: Bearer <token>`)
- **Request (`multipart/form-data`):** `farm_id` (required), `image` (`UploadFile`) or `media_id` (`string`), optional `plot_id`, `device_id`, `session_id`, `crop_name`, `language` (`en|mr|hi|ta|kn`), `user_question`, `requested_actions` (JSON array or comma-separated), `mobile_lat`, `mobile_lon`, `allow_external_vision`.
- **Example `curl` Request:**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/diagnoses \
  -H "Authorization: Bearer <user_token>" \
  -H "Idempotency-Key: diag-001" \
  -F "farm_id=farm_demo_1" \
  -F "crop_name=Cotton" \
  -F "language=en" \
  -F "image=@/path/to/leaf.jpg"
```
- **Response (`200 OK`, `DiagnosisDetailsOut`):**
```json
{
  "id": "diag_123",
  "user_id": "dev_farmer_1",
  "farm_id": "farm_demo_1",
  "plot_id": "plot_north_1",
  "device_id": null,
  "media_id": "med_123",
  "session_id": null,
  "agent_request_id": "req_diag_123",
  "language": "en",
  "status": "completed",
  "stage": "completed",
  "hybrid_mode": "hybrid",
  "classifier_available": true,
  "overview": {
    "language": "en",
    "plant": "Cotton",
    "health_status": "unhealthy",
    "condition": "Bacterial Blight",
    "confidence": 0.94,
    "score_type": "model_score",
    "confidence_caveat": "Model score is not a calibrated field probability.",
    "summary": "..."
  },
  "canonical_diagnosis": {"plant": "Cotton", "health_status": "unhealthy", "condition": "Bacterial Blight"},
  "detailed_response": {"...": "..."},
  "knowledge_chunk_ids": [],
  "error_code": null,
  "error_message": null,
  "image_url": "/api/v1/diagnoses/diag_123/image",
  "created_at": "2026-11-28T20:05:00Z",
  "updated_at": "2026-11-28T20:05:10Z"
}
```
- **Errors:** `400 bad_request`, `401 authentication_error`, `403 forbidden`, `422 validation_error`, `503 agent_unavailable`, `504 agent_timeout`.

---

## 3. Agentic Engine Internal APIs (`:8010`, Private Only)

Internal `/internal/v1/*` routes validate `X-GAIA-Service-Token: <GAIA_SERVICE_AUTH_TOKEN>` (or `Authorization: Bearer <token>`) and fail closed with `503` if unset or `401` if invalid.

### A. Engine Health & Readiness (`GET /health`, `GET /readiness`)
- **Method & URL:** `GET /health` and `GET /readiness` (unauthenticated internal probes)
- **`GET /readiness` Response (`EngineReadinessResponse`, `200 OK`):**
```json
{
  "status": "ready",
  "service": "gaia-agentic-engine",
  "agents": {"agent_b": true, "agent_a": true},
  "vision": {"ready": true, "mode": "hybrid", "degraded": false, "stage1": {"...": "..."}, "stage2": {"...": "..."}},
  "text_llm": {
    "configured": true,
    "available": true,
    "degraded": false,
    "routing_mode": "primary_with_fallback",
    "provider": "llamacpp",
    "model": "Qwen3-VL-4B-Instruct-Q4_K_M.gguf",
    "primary_configured": true,
    "primary_available": true,
    "primary_provider": "llamacpp",
    "primary_model": "Qwen3-VL-4B-Instruct-Q4_K_M.gguf",
    "fallback_configured": false,
    "fallback_available": false,
    "fallback_enabled": true,
    "fallback_provider": "gemini",
    "fallback_model": "gemini-3.8-flash",
    "gemini_key_present": false,
    "allow_cloud_farm_context": false
  },
  "farm_data": {
    "provider": "postgres",
    "telemetry_configured": true,
    "raw_telemetry_configured": true,
    "precomputed_windows_configured": true,
    "semantic_configured": true,
    "lexical_configured": true,
    "semantic_search_ready": false,
    "coverage_configured": true,
    "connected": true,
    "reason": null
  },
  "embedder": {"configured": false, "model": null, "version": null, "dimensions": null, "distance": "cosine", "reason": "embedding_model_not_configured"},
  "providers": {"farm_sql": true, "lexical_search": true, "semantic_search": false, "text_llm": true}
}
```

### B. Engine Capabilities (`GET /capabilities`)
- **Method & URL:** `GET /capabilities`
- **Response (`EngineCapabilitiesResponse`, `200 OK`):** reports `stateless: true`, `agents` (`["agent_b", "agent_a"]`), `agent_a_operational`, `agent_b_tools`, `agent_a_tools` (9 tools), `agent_a_modes` (`["query_my_farm", "open_ended"]`), `supported_crops_count` (`27`), `supported_classes_count` (`169`), `supported_languages` (`["mr", "hi", "en", "ta", "kn"]`), `supported_actions`.

### C. Engine Agent A Chat (`POST /internal/v1/agent-a/chat`)
- **Authentication:** `X-GAIA-Service-Token` / `Authorization: Bearer` (`401` / `503`)
- **Request (`AgentAChatRequest`):** `request_id`, `session_id`, `agent="agent_a"`, `mode`, `language`, `message`, `trusted_context` (`user_id`, `farm_id`, `plot_id`, `device_id`, `farm_authorized`, `registered_farm_location`), `conversation_history`, `allow_web_search`, `lookback_hours`, `crop_hint`.
- **Response (`200 OK`, `AgentAChatResponse`):** same `response` object documented in Section 2.C above (`status`, `answer`, `retrieved_measurements_summary`, `interpretation`, `key_findings`, `relevant_numerical_observations`, `sensor_coverage`, `sources`, `tools_invoked`, `tools_skipped`, `unavailable_integrations`, `execution_trace`, `text_generation_status`, `translation_status`, `llm_provider`, `llm_model`, `fallback_used`, `fallback_reason`, `warnings`, `timings`).
- **Errors:** `401`, `422`, `503` (missing `GAIA_SERVICE_AUTH_TOKEN`), or `200` with `status="unavailable"` / `"error"`.

### D. Engine Agent B Visual Diagnosis (`POST /internal/v1/agent-b/diagnose`)
- **Authentication:** `X-GAIA-Service-Token` / `Authorization: Bearer` (`401` / `503`)
- **Request (`multipart/form-data`):**
  - `image`: binary leaf image upload (processed strictly in RAM and discarded immediately)
  - `metadata`: JSON string matching `InternalDiagnosisMetadata` (`request_id`, `session_id`, `trusted_context`, `crop_name`, `language`, `user_question`, `requested_actions`, `mobile_location`, `allow_external_vision`)
- **Response (`200 OK`, `AgentBExecutionResponse`):** `request_id`, `session_id`, `agent_id="agent_b"`, `status`, `stage`, `language`, `image_sha256`, `hybrid_mode`, `classifier_available`, `canonical_diagnosis`, `overview`, `visual_observations`, `evidence`, `assumptions`, `differential`, optional enrichments (`gemini_second_opinion`, `farm_context`, `weather`, `remedy_research`, `treatment_verification`, `web_search`, `nearby_shops`), `sources`, `tool_summary`, `tool_trace`, `translation_status`, `warnings`, `unavailable_tools`, `timings`.
- **Errors:** `400` (`empty_upload`, `invalid_image`, `image_too_large`), `401`, `413` (`file_too_large`), `422`, `503`.
