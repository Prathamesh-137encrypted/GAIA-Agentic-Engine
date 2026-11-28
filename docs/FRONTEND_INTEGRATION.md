# GAIA Frontend Integration Guide

> **Golden Rule for Frontend Developers:**
> **All normal user-facing frontend requests go through GAIA Backend (`/api/v1/...`).**
> Never connect the browser or mobile app directly to PostgreSQL (`:5434` / `:5432`) or the GAIA Agentic Engine internal API (`:8010`, `/internal/v1/...`, `/readiness`, `/capabilities`). The Agentic Engine runs inside a private trusted boundary and validates a shared service secret (`X-GAIA-Service-Token`).

---

## 1. APIs the Frontend Should Call vs. Internal-Only APIs

### Public GAIA Backend APIs (`/api/v1/*`, Default `http://127.0.0.1:8000`)

| Area | Method & Path | Purpose |
| --- | --- | --- |
| **System** | `GET /api/v1/health` | Backend DB status, embedding readiness, Engine reachability, pending windows |
| **System** | `GET /api/v1/sensors` | Canonical sensor definitions, units, valid bounds, calibration semantics |
| **Auth** | `POST /api/v1/auth/dev-token` | Issue HMAC bearer token (**active only when `GAIA_ENV` is `development` or `test`**) |
| **Auth / Profile** | `GET /api/v1/auth/me`, `GET /api/v1/farmers/me`, `PATCH /api/v1/farmers/me` | Current user profile & farm memberships |
| **Farms & Plots** | `POST /api/v1/farms`, `GET /api/v1/farms`, `GET /api/v1/farms/{farm_id}`, `PATCH /api/v1/farms/{farm_id}`, `POST /api/v1/farms/{farm_id}/plots`, `GET /api/v1/farms/{farm_id}/plots` | Multi-farm and plot management |
| **Devices & Toggles** | `GET /api/v1/farms/{farm_id}/devices`, `GET/PATCH /api/v1/farms/{farm_id}/devices/{device_id}/sensor-collection` | Device list and mobile software collection switches (`soil_moisture`, `mq5`, `mq6`) |
| **Telemetry & Coverage** | `GET /api/v1/farms/{farm_id}/telemetry`, `GET /api/v1/farms/{farm_id}/history`, `GET /api/v1/farms/{farm_id}/coverage` | Dashboard latest readings, historical time series, device/sensor connectivity |
| **Knowledge** | `GET /api/v1/farms/{farm_id}/knowledge`, `GET /api/v1/farms/{farm_id}/knowledge/search`, `POST /api/v1/farms/{farm_id}/knowledge/notes`, `POST /api/v1/farms/{farm_id}/knowledge/documents` | Scouting notes, uploaded farm PDFs/text docs, hybrid/lexical knowledge search |
| **Agent A Assistant** | `POST /api/v1/assistant/chat`, `GET /api/v1/assistant/sessions`, `GET /api/v1/assistant/sessions/{session_id}` | Farm assistant chat turns and persisted conversation history |
| **Agent B Diagnosis** | `POST /api/v1/diagnoses`, `GET /api/v1/diagnoses`, `GET /api/v1/diagnoses/{diagnosis_id}`, `GET /api/v1/diagnoses/{diagnosis_id}/details`, `GET /api/v1/diagnoses/{diagnosis_id}/image` | Leaf image upload + plant disease diagnosis, status polling, and stored image fetch |

### Strictly Internal / Private (Never Expose to Frontend)

- Agentic Engine routes on `:8010`: `POST /internal/v1/agent-a/chat`, `POST /internal/v1/agent-b/diagnose`, `GET /readiness`, `GET /capabilities`
- Device ingestion routes authenticated with rover device tokens (`X-Device-Token`): `POST /api/v1/telemetry`, `POST /api/v1/devices/{device_id}/heartbeat`, `POST /api/v1/devices/{device_id}/sensor-events`
- PostgreSQL server and `gaia_agent_reader` credentials.

---

## 2. Base URL & CORS Configuration

Configure your frontend environment with a single API base URL pointing to GAIA Backend:

```env
# Next.js / Vite example
VITE_API_BASE_URL=http://127.0.0.1:8000
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```

In GAIA Backend `.env`, add your frontend dev/prod origins to `GAIA_CORS_ORIGINS` (JSON string array):

```env
GAIA_CORS_ORIGINS=["http://localhost:3000","http://127.0.0.1:3000","http://localhost:5173"]
```

Backend attaches `CORSMiddleware` allowing the configured `GAIA_CORS_ORIGINS` with `allow_methods=["*"]` and `allow_headers=["*"]`. Never use `["*"]` in production.

---

## 3. Authentication Flow

1. **Local Development (`GAIA_ENV=development` or `test`)**:
   - Call `POST /api/v1/auth/dev-token`:
     ```json
     {
       "email": "farmer@example.local",
       "display_name": "Demo Farmer",
       "preferred_language": "en"
     }
     ```
   - Response (`200 OK`):
     ```json
     {
       "access_token": "gaia_tok.<payload>.<hmac>",
       "token_type": "bearer",
       "user_id": "dev_farmer_1",
       "email": "farmer@example.local",
       "display_name": "Demo Farmer"
     }
     ```
   - Send `Authorization: Bearer <access_token>` on every subsequent request.
   - Alternative dev-only headers (`X-Dev-User-Id` or `X-Dev-User-Email`) work **only** in `development`/`test` environments and are forcibly rejected (`401`) when `GAIA_ENV=production`.
2. **Authorization & RBAC**:
   - Backend derives user identity strictly from the verified token and checks active `FarmMembership` (`viewer`, `operator`, `farm_admin`, `farm_owner`).
   - Passing another farmer's `farm_id` returns `403 Forbidden` (`{"error": {"code": "forbidden", ...}}`).
   - Missing/expired/invalid tokens return `401 Unauthorized` (`{"error": {"code": "authentication_error", ...}}`).

---

## 4. User & Conversation / Session Flow

- **Start a new chat**: call `POST /api/v1/assistant/chat` with `session_id: null` (or omit `session_id`).
- Backend creates an `AssistantSession`, saves the user turn, calls Agent A with bounded prior conversation history, saves the assistant turn, and returns `{"session_id": "<uuid>", "response": { ... }}`.
- **Continue the conversation**: include `"session_id": "<uuid>"` in the next `POST /api/v1/assistant/chat` call.
- **Sidebar / history list**: call `GET /api/v1/assistant/sessions?limit=20`.
- **Restore chat thread**: call `GET /api/v1/assistant/sessions/{session_id}` (returns `{"session": {...}, "messages": [...]}`). Accessing another user's session returns `404`.

---

## 5. Agent A Chat (`POST /api/v1/assistant/chat`)

### Request Schema (`AssistantChatIn`)

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `message` | `string` | **Yes** | `1..2000` chars |
| `mode` | `"query_my_farm" \| "open_ended"` | No (default `"query_my_farm"`) | `"query_my_farm"` anchors to farm SQL/knowledge; `"open_ended"` answers general agronomy |
| `language` | `"en" \| "mr" \| "hi" \| "ta" \| "kn"` | No (default `"en"`) | UI target language |
| `farm_id` | `string \| null` | For own-farm mode | Verified against user's `FarmMembership` |
| `plot_id` | `string \| null` | No | Optional plot filter |
| `device_id` | `string \| null` | No | Optional device filter |
| `session_id` | `string \| null` | No | Reuse existing session |
| `lookback_hours` | `int` | No (default `72`) | `1..720` |
| `allow_web_search` | `bool \| null` | No | Override external search toggle |
| `crop_hint` | `string \| null` | No | Optional crop hint |

### Example Request

```json
{
  "message": "What was the soil moisture average and are any sensors disabled on North Cotton Leaf Block?",
  "mode": "query_my_farm",
  "language": "en",
  "farm_id": "farm_demo_1",
  "plot_id": "plot_north_1",
  "lookback_hours": 72
}
```

### Example Response (`AssistantChatOut`)

```json
{
  "session_id": "9d73bee4abb343f2b38b61f6c8672c9a",
  "response": {
    "request_id": "agent_a_3c9d...",
    "session_id": "9d73bee4abb343f2b38b61f6c8672c9a",
    "agent_id": "agent_a",
    "status": "completed",
    "mode": "query_my_farm",
    "language": "en",
    "answer": "The average soil moisture over the last 72 hours was 40.73% (raw mean across 6 readings, min 38.5%, max 42.5%). Currently disabled sensors: soil_moisture_adc.",
    "retrieved_measurements_summary": "soil_moisture: avg=40.7333 %, raw_avg=40.7333 %, min=38.5, max=42.5, readings=6, status=ok. ...",
    "interpretation": "Soil moisture readings remain within typical cotton vegetative range; verify whether soil_moisture_adc should remain software-disabled.",
    "key_findings": [
      "soil_moisture avg=40.7333% (38.5% - 42.5% across 6 readings)",
      "Currently disabled: soil_moisture_adc; mq2 has missing_readings only"
    ],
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
        "unweighted_window_mean": 40.55,
        "raw_mean_value": 40.7333,
        "window_count": 2,
        "aggregation_basis": "raw_readings",
        "source": "sql_telemetry"
      }
    ],
    "sensor_coverage": {
      "overall_status": "offline",
      "currently_disabled_sensors": ["soil_moisture_adc"],
      "historically_disabled_sensors": ["soil_moisture"],
      "offline_sensors": ["mq2"],
      "missing_only_sensors": ["mq2"]
    },
    "sources": [
      {
        "source_id": "chunk_001",
        "title": "[DEV SYNTHETIC FIXTURE] North Cotton Scouting Note",
        "source_type": "farm_note",
        "snippet": "..."
      }
    ],
    "tools_invoked": ["farm_telemetry_query", "farm_coverage"],
    "tools_skipped": [],
    "unavailable_integrations": ["embedding_model_not_configured"],
    "text_generation_status": "applied",
    "translation_status": "not_requested",
    "llm_provider": "llamacpp",
    "llm_model": "Qwen3-VL-4B-Instruct-Q4_K_M.gguf",
    "fallback_used": false,
    "fallback_reason": null,
    "warnings": [
      "farm_semantic_search (embedding_model_not_configured): Fell back to PostgreSQL lexical retrieval."
    ]
  }
}
```

### UI Rendering Rules for Agent A Payloads

1. **Numerical Observations & Grounded Units**:
   - Render `relevant_numerical_observations` as structured metric chips/tables (`mean_value` + `unit`, `min_value`..`max_value`, `reading_count`).
   - When both `weighted_window_mean` and `unweighted_window_mean` are present and differ, prefer `mean_value` / `raw_mean_value` / `weighted_window_mean` (`aggregation_basis` explains how it was computed).
   - Keep `retrieved_measurements_summary` (observed DB measurements) visually distinct from `interpretation` (agronomic advice).
2. **Sensor Coverage Classifications**:
   - Treat each category distinctly in badges/status panels:
     - `currently_disabled_sensors`: software toggle currently OFF (`disabled=true`).
     - `historically_disabled_sensors`: toggled OFF in part of the window, may be active now.
     - `offline_sensors`: connectivity dropped or offline windows recorded (`offline`).
     - `missing_only_sensors`: `missing_count > 0` without ever being disabled (`disabled_count=0`). Never label these "disabled".
3. **Sources, Fixture Notices & Provider Badges**:
   - Render `sources` as clickable citations (displaying `title`, `domain`, `url` if present, `source_type`).
   - If notes/warnings contain `[DEV SYNTHETIC FIXTURE]`, show a clear development-fixture badge.
   - Surface `llm_provider` / `llm_model` and display a subtle badge when `fallback_used === true` (`fallback_reason`).

---

## 6. Agent B Image Diagnosis (`POST /api/v1/diagnoses`)

Send `multipart/form-data` to `POST /api/v1/diagnoses`:

| Form / Query / Header | Type | Required | Notes |
| --- | --- | --- | --- |
| `farm_id` (Form) | `string` | **Yes** | Verified against user membership |
| `image` (File) or `media_id` (Form) | `UploadFile` / `string` | One required | Validated by magic bytes (`JPEG`, `PNG`) |
| `plot_id`, `device_id`, `session_id`, `crop_name`, `user_question` (Form) | `string` | No | Optional agricultural context |
| `language` (Form) | `"en" \| "mr" \| "hi" \| "ta" \| "kn"` | No (default `"en"`) | Target language for `overview` |
| `requested_actions` (Form) | `string` | No | JSON array e.g. `["diagnosis","farm_context","research"]` or comma-separated |
| `allow_external_vision` (Form) | `bool` | No (default `true`) | Privacy control for cloud second opinion |
| `async_mode` (Query) | `bool` | No (default `false`) | Set `true` to queue background job (`agent_jobs`) and poll `/details` |
| `Idempotency-Key` (Header) | `string` | Recommended | Prevents duplicate submissions across mobile retries |

### Response Highlights (`DiagnosisDetailsOut`)

- `status`: `"completed" | "not_plant" | "needs_retake" | "partial" | "failed" | "queued"` (when `async_mode=true`).
- `overview`: localized presentation block (`plant`, `health_status`, `condition`, `possible_diagnosis`, `confidence`, `score_type: "model_score"`, `confidence_caveat`, `image_quality`, `summary`, `treatment_highlights`, `top_candidates`, `recommended_capture`, `features`).
- `canonical_diagnosis`: **immutable** local ConvNeXt + Qwen output (`raw_observations`, `differential`, `evidence`, `assumptions`, `hybrid_mode`, `classifier_available`). Always display `confidence_caveat` alongside `confidence` — never label `model_score` as a calibrated probability percentage.
- **Image Display**: fetch original leaf image via `GET /api/v1/diagnoses/{diagnosis_id}/image` with `Authorization: Bearer <token>`.

---

## 7. Loading, Partial, and Error States

### Loading States
- **Assistant Chat (`POST /api/v1/assistant/chat`)**: can take `5–120s` when local Qwen 3 4B runs multi-tool CPU inference. Show a streaming/thinking indicator and enforce client timeout `>= 130s`.
- **Image Diagnosis (`POST /api/v1/diagnoses`)**: use `async_mode=true` on slow/mobile networks and poll `GET /api/v1/diagnoses/{diagnosis_id}/details` every `2s` until `status !== "queued" && status !== "processing"`.

### Partial & Degraded States (`200 OK`)
Inspect these fields even on HTTP `200`:
- `status === "partial"` or `"unavailable"`: render the partial result (e.g., SQL telemetry or visual diagnosis) plus a non-blocking banner showing `warnings` and `unavailable_integrations` / `unavailable_tools`:
  - `embedding_model_not_configured`: vector search pending; lexical PostgreSQL notes were used instead.
  - `text_llm_not_configured`: Agent A LLM unavailable (SQL measurements still returned in `retrieved_measurements_summary`).
  - `cloud_fallback_blocked`: local LLM failed and `GAIA_TEXT_LLM_GEMINI_ALLOW_FARM_CONTEXT=false` blocked sending private farm data to cloud Gemini.
- `status === "needs_retake"`: display `overview.recommended_capture` tips and prompt user to upload a clearer leaf photo.
- `status === "not_plant"`: inform user the uploaded image does not appear to contain a crop leaf.

### HTTP Error Envelope
All non-`2xx` Backend errors follow one consistent JSON structure (`app/api/errors.py`):

```json
{
  "error": {
    "code": "agent_unavailable",
    "message": "Agentic Engine transport error: ...",
    "detail": null
  }
}
```

| Status | `error.code` | Frontend Action |
| --- | --- | --- |
| `401` | `authentication_error` | Prompt login / refresh bearer token |
| `403` | `forbidden` | Inform user they lack access to this farm |
| `404` | `http_error` | Session, farm, or diagnosis not found |
| `422` | `validation_error` | Highlight invalid form/field from `error.detail` |
| `503` | `agent_unavailable` | Engine offline or cold-loading; retry with backoff |
| `504` | `agent_timeout` | Inference timed out; advise retry or `async_mode=true` |
