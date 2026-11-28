# GAIA Backend ↔ GAIA Agentic Engine Integration Contract

**Document Status:** Live PostgreSQL 16.15 + pgvector 0.8.6 & Local Qwen 3 4B Connected & Verified (`gaia_agent_reader`); Gemini API Key & Production Embedder Pending Configuration

**Agentic Engine Version:** `3.0.0` (`gaia_vlm.serve`, branch `feat/backend-agent-integration`)

**Scope:** Strictly defines the integration boundary between the **GAIA Backend** (application, auth, storage, ingestion, PostgreSQL/pgvector ownership) and the **GAIA Agentic Engine** (`P:\gaia`, stateless inference + tool orchestration + read-only farm retrieval).

---

## Responsibility Boundary Summary

| Concern | Owner | Notes |
| --- | --- | --- |
| User auth, JWT/sessions, RBAC, farm membership | **GAIA Backend** | Engine trusts only authenticated Backend service requests (`TrustedBackendContext`). |
| Rover telemetry ingestion, MQ-5/MQ-6/DHT11/ultrasonic normalization, window aggregation | **GAIA Backend** | Engine never ingests or mutates sensor data. |
| Knowledge chunking & ingestion embedding generation | **GAIA Backend** | Engine computes query embeddings only at search time using an identical compatible model/config. |
| PostgreSQL DDL, pgvector extension, indexes, RLS policies, Alembic migrations | **GAIA Backend / DBA** | Engine contains zero ORM models, migrations, or write queries. |
| Permanent image storage, diagnosis history DB, mobile APIs | **GAIA Backend** | Engine processes image bytes strictly in memory and returns complete JSON synchronously. |
| ConvNeXt-Tiny (`320x320`, `169` classes) + Qwen3-VL-2B QLoRA (`384x384`) hybrid inference | **Agentic Engine** | Single-lifecycle concurrency-guarded GPU/CPU service (`VisionDiagnosisService`). |
| `VisualAgronomyAgent` deterministic orchestration & `ToolRegistry` | **Agentic Engine** | Runs `Agent B` tools and returns `AgentBExecutionResponse`. |
| Read-only farm telemetry & hybrid knowledge retrieval | **Agentic Engine** | Executes parameterized `SELECT`-only queries via `PostgresFarmDataProvider`. |

---

## A. Agent API Contract (`gaia_vlm.serve`)

### 1. Endpoints

| Method & Path | Auth Required | Purpose |
| --- | --- | --- |
| `POST /internal/v1/agent-b/diagnose` | **Yes** (`ServiceCaller`) | Stateless synchronous `Agent B` execution on uploaded image + trusted Backend metadata. |
| `POST /internal/v1/agent-a/chat` | **Yes** (`ServiceCaller`) | Stateless synchronous `Agent A` farm assistant chat + grounded tool execution. |
| `GET /health` | No | Lightweight liveness check (`{"status": "ok", "service": "gaia-agentic-engine", "model": "gaia-hybrid-qwen3-vl-2b-convnext"}`). |
| `GET /readiness` | No | Reports vision, `text_llm`, granular farm view readiness (`raw_telemetry_configured`, `precomputed_windows_configured`, `lexical_configured`, `semantic_search_ready`), embedder compatibility, and provider flags (`providers["lexical_search"]`, etc.). |
| `GET /capabilities` | No | Reports `stateless: true`, `agents: ["agent_b", "agent_a"]`, `agent_a_operational`, `agent_b_tools`, `agent_a_tools`, `agent_a_modes`, crop count (`27`), class count (`169`), and languages (`["mr", "hi", "en", "ta", "kn"]`). |

> [!NOTE]
> Manual browser testing routes (`/`, `/crops`, `/diagnose`, `/v1/chat/completions`) are isolated in optional `gaia_vlm.dev_ui` (`create_dev_app()`) and are **not** mounted on `gaia_vlm.serve`.

### 2. Service-to-Service Authentication ([auth.py](file:///P:/gaia/gaia/api/auth.py))

Every call to `POST /internal/v1/agent-b/diagnose` is guarded by `verify_service_caller`:
- Accepted headers:
  - `X-GAIA-Service-Token: <GAIA_SERVICE_AUTH_TOKEN>` **or**
  - `Authorization: Bearer <GAIA_SERVICE_AUTH_TOKEN>`
- Optional audit header: `X-GAIA-Caller` (default `"gaia-backend"`, truncated to 64 chars).
- Verification uses constant-time `hmac.compare_digest`.
- **Fail-closed behavior:** If `GAIA_SERVICE_AUTH_TOKEN` is unset on the Engine, the endpoint returns HTTP `503 Service Unavailable`.

### 3. Request Contract: `POST /internal/v1/agent-b/diagnose` ([internal_agent_b.py](file:///P:/gaia/gaia/api/internal_agent_b.py))

`Content-Type: multipart/form-data` with two form parts:

1. **`image`** (required `UploadFile`):
   - Validated strictly in memory by `VisionDiagnosisService.validate_image_input` ([vision_diagnosis.py](file:///P:/gaia/gaia/services/vision_diagnosis.py)) and discarded immediately after inference.
   - Default limits: `max_image_bytes = 10485760` (`10 MiB`), `max_image_side = 4096`, `max_image_pixels = 16000000`. EXIF orientation normalized, converted to `RGB`.
2. **`metadata`** (required JSON string matching `InternalDiagnosisMetadata` in [schemas.py](file:///P:/gaia/gaia/pipeline_b/schemas.py)):

#### `InternalDiagnosisMetadata` Schema

| Field | Type | Required | Constraints / Default | Notes |
| --- | --- | --- | --- | --- |
| `request_id` | `string` | **Yes** | `len 1..128` | Idempotency / correlation ID propagated through response & traces. |
| `trusted_context` | `TrustedBackendContext` | **Yes** | Object | Backend-verified user/farm/plot authorization context (see below). |
| `session_id` | `string \| null` | No | `max 128`, default `null` | Backend conversation/session correlation ID. |
| `crop_name` | `string \| null` | No | `max 128`, default `null` | Optional English/Marathi crop hint (resolved via `maharashtra_schema`). |
| `language` | `LanguageCode` | No | `"mr" \| "hi" \| "en" \| "ta" \| "kn"`, default `"en"` | Target language for `overview` display prose; never mutates `canonical_diagnosis`. |
| `user_question` | `string \| null` | No | `max 1000`, default `null` | Optional farmer question used for deterministic guidance routing. |
| `requested_actions` | `list[RequestedAction]` | No | Default `["diagnosis"]` | Allowed: `"diagnosis"`, `"second_opinion"`, `"farm_context"`, `"research"`, `"treatment_guidance"`, `"weather"`, `"nearby_shops"`, `"news"`. |
| `mobile_location` | `GeoPoint \| null` | No | `{latitude, longitude, accuracy_m?}` | Used **only** for `nearby_agri_shops`; never substituted for weather/farm telemetry. |
| `allow_external_vision` | `boolean` | No | Default `true` | Privacy toggle gating `gemini_second_opinion`. |

#### `TrustedBackendContext` Schema

| Field | Type | Required | Constraints / Default | Notes |
| --- | --- | --- | --- | --- |
| `user_id` | `string` | **Yes** | `len 1..128` | Authenticated Backend user ID. |
| `farm_id` | `string \| null` | No | `max 128`, default `null` | Authoritative farm ID asserted by Backend after RBAC check. |
| `plot_id` | `string \| null` | No | `max 128`, default `null` | Optional plot scope asserted by Backend. |
| `device_id` | `string \| null` | No | `max 128`, default `null` | Optional rover/station device ID associated with the plot. |
| `farm_authorized` | `boolean` | No | Default `false` | Set `true` **only** by Backend after verifying user-to-farm authorization; Engine treats `farm_authorized=false` or missing `farm_id` as unauthorized (`authorized_farm_id=None`, `registered_farm_location=None`). |
| `registered_farm_location` | `GeoPoint \| null` | No | `{latitude: -90..90, longitude: -180..180, accuracy_m?}` | Used exclusively for farm-anchored weather lookups; stripped if `farm_authorized=false`. |

### 4. Response JSON Schema: `AgentBExecutionResponse` (`200 OK`)

Key top-level sections returned synchronously by `VisualAgronomyAgent.run`:

- **Execution Identity & Terminal State**: `request_id`, `session_id`, `agent_id` (`"agent_b"`), `status` (`"completed" | "not_plant" | "needs_retake" | "partial" | "failed"`), `stage` (`AgentStage`), `language`, `image_sha256`, `hybrid_mode` (`"hybrid" | "vlm_only_degraded"`), `classifier_available` (`bool`).
- **`canonical_diagnosis` (`CanonicalVisualDiagnosis`)**: Immutable local ConvNeXt + Qwen output (`raw_observations`, `plant`, `health_status`, `condition`, `possible_diagnosis`, `issue_categories`, `visible_evidence`, `assumptions`, `differential`, `image_quality`, `is_confused`, `confidence`, `score_type: "model_score"`, `confidence_caveat`, `top_candidates`, `uncertainty_reason`, `recommended_capture`, `quality_metrics`, `is_plant`, `terminal_hint`, `hybrid_mode`, `classifier_available`, `crop_hint_applied`, `image_sha256`, `image_width`, `image_height`, `timings`). Never overwritten by Gemini scores or translated prose.
- **`overview` (`LocalizedOverview`)**: Compact localized presentation (`language`, `plant`, `health_status`, `condition`, `possible_diagnosis`, `confidence`, `score_type`, `confidence_caveat`, `image_quality`, `summary`, `treatment_highlights`, `top_candidates`, `recommended_capture`, `features`: `{second_opinion, farm_context, weather, nearby_shops, research, translation}`).
- **Structured Diagnostic Details**: `visual_observations`, `evidence`, `assumptions`, `differential`.
- **Optional Enrichment Payloads** (`dict | null`): `gemini_second_opinion`, `farm_context`, `weather`, `remedy_research`, `treatment_verification`, `web_search`, `nearby_shops`.
- **Citations, Tool Observability & Translation State**:
  - `sources`: `list[SourceCitation]` (`source_id`, `title`, `url`, `domain`, `source_type`, `published_at`, `snippet`, `verified_label`, `untrusted_reference`).
  - `tool_summary`: `ToolExecutionSummary` (`total_calls`, `succeeded`, `unavailable`, `skipped`, `empty`, `failed`).
  - `tool_trace`: `list[ToolTraceEntry]` (`tool_name`, `purpose_code`, `status`, `reason_code`, `started_at`, `ended_at`, `duration_ms`, `sanitized_error` — secrets redacted, zero prompts/CoT).
  - `translation_status`: `"not_requested" | "applied" | "unavailable" | "failed"`.
  - `warnings`: `list[str]`, `unavailable_tools`: `list[str]`, `timings`: `dict[str, float]` (`image_validation_ms`, `local_vision_ms`, `planning_ms`, `tools_ms`, `total_ms`).

### 5. Error Handling & HTTP Status Codes

| HTTP Code | Trigger | Response Behavior |
| --- | --- | --- |
| `400 Bad Request` | Empty file (`empty_upload`), corrupt/unsupported image (`invalid_image`), image dimension/pixel limit exceeded (`image_too_large`) | JSON `{"detail": "..."}` |
| `401 Unauthorized` | Missing or invalid service token | JSON `{"detail": "..."}` |
| `413 Content Too Large` | Raw upload exceeds `GAIA_MAX_IMAGE_BYTES` (`file_too_large`) | JSON `{"detail": "..."}` |
| `422 Unprocessable Content` | Malformed JSON string or Pydantic validation error in `metadata` | JSON `{"detail": "..."}` |
| `503 Service Unavailable` | `GAIA_SERVICE_AUTH_TOKEN` is unconfigured on Engine | JSON `{"detail": "..."}` |
| `200 OK` with `status="partial"` | Local vision succeeded, one or more optional enrichment/farm tools errored/timed out | Preserves `canonical_diagnosis`, marks failed tool in `tool_summary.failed` + `tool_trace` |

### 6. Timeout & Concurrency Considerations

- Stage 2 GPU inference (`Qwen3-VL-2B` + `ConvNeXt-Tiny`) is serialized by `GAIA_GPU_CONCURRENCY` (default `1` per worker to avoid 4 GB VRAM OOM).
- Tool timeouts enforced individually via `ToolRegistry` (`per_tool_timeout_sec=10.0` baseline; tool overrides: `vision_diagnosis=90s`, `gemini_second_opinion=20s`, `remedy_research=12s`, `farm_context=12s`, `farm_telemetry_query=8s`, `farm_semantic_search=8s`, `farm_coverage=8s`, `weather=10s`, `nearby_agri_shops=10s`, `web_search=10s`, `translation=10s`, `treatment_verification=5s`).
- PostgreSQL SQL queries enforce `GAIA_FARM_DB_STATEMENT_TIMEOUT_MS` (default `5000 ms`) inside each transaction (`SET LOCAL statement_timeout`).
- **Recommended GAIA Backend HTTP Client Settings**:
  - Connect timeout: `5s`
  - Read timeout: `>= 60s` warm / `>= 120s` cold start (allow extra headroom if requests queue behind `GAIA_GPU_CONCURRENCY=1`).
  - Bound Backend outbound concurrency to match Engine GPU worker replicas and pass stable `request_id` values for tracing.

---

## B. PostgreSQL Integration Contract (`PostgresFarmDataProvider`)

> [!IMPORTANT]
> **Schema Ownership & Aligned Read-Only Views:**
>
> All PostgreSQL extensions (`pgvector`, `pg_trgm`), tables, read-only `agent_*_v` views, indexes, RLS policies, and Alembic migrations are owned exclusively by GAIA Backend (`P:\gaia_backend`). The Engine contains **zero DDL** and leaves `PostgresSchemaMapping` **unconfigured by default** (`backend_schema_not_configured` / `farm_db_not_configured`) until environment mappings are provided.
>
> `PostgresFarmDataProvider` ([postgres.py](file:///P:/gaia/gaia/providers/farm_data/postgres.py)) supports all four confirmed Backend views independently: `public.agent_raw_telemetry_v`, `public.agent_sensor_windows_v` (precomputed 15m buckets merged with unclosed raw tail rows without requiring PostgreSQL 14 `date_bin()`), `public.agent_sensor_coverage_v`, and `public.agent_knowledge_chunks_v` (pgvector + `'english'`/`'simple'` FTS + `pg_trgm` RRF hybrid search).

### Canonical Rover Sensor Allowlist ([telemetry_query.py](file:///P:/gaia/gaia/tools/farm/telemetry_query.py))

Matched strictly to GAIA Backend `app/domain/sensors/registry.py`:
- Canonical sensors (`ALLOWLISTED_SENSORS`): `temperature`, `humidity`, `soil_moisture`, `soil_moisture_adc`, `mq2`, `mq5`, `mq6`, `distance_cm`, `battery_v`.
- Supported aliases (`SENSOR_ALIASES`): `air_temperature` / `dht11_temperature` / `dht11_temp` / `temp` / `temperature_c` $\rightarrow$ `temperature`; `hum` / `humidity_pct` / `rh` / `dht11_humidity` $\rightarrow$ `humidity`; `soil` / `soil_pct` / `soilmoisture` $\rightarrow$ `soil_moisture`; `soil_raw` / `soil_adc` / `soil_moisture_raw` $\rightarrow$ `soil_moisture_adc`; `mq_2` / `mq-2` $\rightarrow$ `mq2`; `mq_5` / `mq-5` $\rightarrow$ `mq5`; `mq_6` / `mq-6` $\rightarrow$ `mq6`; `distance` / `ultrasonic` / `ultrasonic_cm` / `obstacle_distance` $\rightarrow$ `distance_cm`; `battery` / `batt_v` $\rightarrow$ `battery_v`.

### View 1: Raw Telemetry (`public.agent_raw_telemetry_v`)

| Backend Column | Engine Mapping Key | Type | Notes |
| --- | --- | --- | --- |
| `farm_id` | `telemetry_farm_col` (**req**) | `VARCHAR` | Tenant scope enforced in `WHERE` + RLS GUC |
| `plot_id` | `telemetry_plot_col` | `VARCHAR` | Optional plot scope |
| `device_id` | `telemetry_device_col` | `VARCHAR` | Device / rover internal ID |
| `sensor_name` | `telemetry_sensor_col` (**req**) | `VARCHAR` | Canonical sensor name from 9-sensor registry |
| `recorded_at` | `telemetry_time_col` (**req**) | `TIMESTAMPTZ` | Normalized UTC reading timestamp |
| `value` | `telemetry_value_col` (**req**) | `DOUBLE PRECISION` | Calibrated reading value (`NULL` on non-`'ok'`/`disabled` preserved honestly) |
| `unit` | `telemetry_unit_col` | `VARCHAR` | Unit (`°C`, `%`, `ppm`, `cm`, `V`, `adc`) |
| `quality_status` | `telemetry_quality_col` | `VARCHAR` | Quality literal (`'ok'` treated as valid numeric) |
| `calibration_version` | `telemetry_calibration_col` | `VARCHAR` | Optional calibration metadata |
| `calibration_metadata` | `telemetry_metadata_col` | `JSONB` | Optional per-reading calibration JSON |

### View 2: Precomputed Sensor Windows (`public.agent_sensor_windows_v`)

Used directly for `summary`, `avg`/`mean`, `min`, `max`, `stddev`, `first`, `last`, and `count` queries without requiring PostgreSQL 14 `date_bin(...)`; any unclosed tail after the latest closed bucket is merged from `agent_raw_telemetry_v`.

| Backend Column | Engine Mapping Key | Type | Notes |
| --- | --- | --- | --- |
| `farm_id`, `plot_id`, `device_id` | `windows_farm_col` (**req**), `windows_plot_col`, `windows_device_col` | `VARCHAR` | Tenant & device scoping |
| `sensor_name` | `windows_sensor_col` (**req**) | `VARCHAR` | Canonical sensor key |
| `window_start`, `window_end` | `windows_start_col` (**req**), `windows_end_col` (**req**) | `TIMESTAMPTZ` | Precomputed 15-minute bucket bounds |
| `count` | `windows_count_col` (**req**) | `INTEGER` | Valid sample count (`0` for missing/offline windows) |
| `avg_value`, `min_value`, `max_value`, `std_value`, `first_value`, `last_value` | `windows_avg_col` (**req**), `windows_min_col`, `windows_max_col`, `windows_std_col`, `windows_first_col`, `windows_last_col` | `DOUBLE PRECISION` | Exact nullable aggregates (`NULL` never coalesced to `0.0`) |
| `min_ts`, `max_ts`, `unit`, `quality_status`, `coverage_metadata` | `windows_min_ts_col`, `windows_max_ts_col`, `windows_unit_col`, `windows_quality_col`, `windows_metadata_col` | `TIMESTAMPTZ` / `VARCHAR` / `JSONB` | Partial collection / disabled minute metadata preserved |

### View 3: Sensor & Device Coverage (`public.agent_sensor_coverage_v`)

Independently checked via `is_coverage_configured()` (`coverage_view`, `coverage_farm_col`, `coverage_status_col` required). Backend emits normalized statuses (`recorded`, `off`, `no_reading`, `offline`, `invalid`, `unknown` alongside raw status).

| Backend Column | Engine Mapping Key | Expected Type | Notes |
| --- | --- | --- | --- |
| `public.agent_sensor_coverage_v` | `coverage_view` (**req**) | SQL view | Read-only coverage view |
| `farm_id`, `plot_id`, `device_id` | `coverage_farm_col` (**req**), `coverage_plot_col`, `coverage_device_col` | `VARCHAR` | Scoping |
| `sensor_name`, `status`, `raw_status` | `coverage_sensor_col`, `coverage_status_col` (**req**), `coverage_raw_status_col` | `VARCHAR` | Normalized + Backend raw status (`recorded`/`off`/`no_reading`/...) |
| `last_seen_at`, `completeness_pct`, `missing_count`, `disabled`, `disabled_count`, `offline_windows`, `window_time` | `coverage_last_seen_col`, `coverage_completeness_col`, `coverage_missing_count_col`, `coverage_disabled_col`, `coverage_disabled_count_col`, `coverage_offline_windows_col`, `coverage_time_col` | `TIMESTAMPTZ` / `FLOAT` / `INT` / `BOOL` | Preserves disabled vs offline distinctions honestly |

### View 4: Knowledge Chunks with pgvector + Multilingual FTS (`public.agent_knowledge_chunks_v`)

Independently checked via `is_lexical_configured()` (view + `id` + `farm_id` + `content`) and `is_semantic_configured()` (plus `knowledge_embedding_col`); runtime readiness requires BOTH `semantic_configured` AND compatible query `embedder` to report `semantic_search_ready=true`.

| Backend Column | Engine Mapping Key | Expected Type | Notes |
| --- | --- | --- | --- |
| `public.agent_knowledge_chunks_v` | `knowledge_view` (**req**) | SQL view | Knowledge store view |
| `id`, `farm_id`, `plot_id` | `knowledge_id_col` (**req**), `knowledge_farm_col` (**req**), `knowledge_plot_col` | `VARCHAR` | Primary key & tenant scope |
| `source_type`, `source_id`, `title`, `content`, `language` | `knowledge_source_type_col`, `knowledge_source_id_col`, `knowledge_title_col`, `knowledge_content_col` (**req**), `knowledge_language_col` | `VARCHAR` / `TEXT` | `FarmContextTool` maps `sensor_*`, `diagnosis`, `agent_finding` to `historical_summaries` and `farm_note`/`document` to `knowledge_chunks` |
| `embedding`, `embedding_model`, `embedding_version`, `embedding_dimensions` | `knowledge_embedding_col` (**req for vector**), `knowledge_embedding_model_col`, `knowledge_embedding_version_col`, `knowledge_embedding_dimensions_col` | `vector` / `TEXT` / `INT` | Filtered on `embedding_model` & `embedding_version` for index safety |
| `time_start`, `time_end`, `metadata` | `knowledge_time_col`, `knowledge_time_end_col`, `knowledge_metadata_col` | `TIMESTAMPTZ` / `JSONB` | Used for diagnosis time-window extraction |
| **Multilingual Lexical / FTS** | Uses `knowledge_content_col`, `knowledge_title_col`, `knowledge_language_col` | FTS + `pg_trgm` | Uses `to_tsvector('english', ...)` for `"en"` (`stemmer_available=true`) and `to_tsvector('simple', ...)` + `pg_trgm` `%` similarity for `"mr"`, `"hi"`, `"ta"`, `"kn"` (`stemmer_available=false` warning attached; never uses `'english'` stemmer for Indic text). Fused with pgvector via RRF (`RRF_K = 60`). |

---

## C. Embedding Integration Contract ([embedder.py](file:///P:/gaia/gaia/providers/embedder.py))

Semantic search requires strict parity between **Backend ingestion embeddings** and **Engine query embeddings**. The Engine will **not** invent a default model or fall back to hashing embeddings.

| Parameter / Interface | Env Var / Symbol | Status / Behavior |
| --- | --- | --- |
| Model identity | `GAIA_EMBEDDING_MODEL` | Required (string). Unset $\rightarrow$ `embedding_model_not_configured`. Must equal `embedder.model_name`. |
| Model version | `GAIA_EMBEDDING_VERSION` | Required (string). Unset $\rightarrow$ `embedding_model_not_configured`. Must equal `embedder.model_version`. |
| Vector dimensions | `GAIA_EMBEDDING_DIMENSIONS` | Required (`int > 0`). Checked at config time AND runtime vector length check (`embedding_model_mismatch` on mismatch). |
| Distance metric | `GAIA_EMBEDDING_DISTANCE` | `"cosine"` (`<=>`), `"l2"` (`<->`), or `"inner_product"` (`<#>`). Must match Backend pgvector index opclass. |
| L2 normalization | `GAIA_EMBEDDING_NORMALIZE_L2` | Boolean (`true` default). Applied via `l2_normalize()` after query embedding if `true`. |
| Whitespace / Lowercase | `GAIA_EMBEDDING_LOWERCASE` | `preprocess_query_text()` collapses whitespace cleanly and optionally lowercases before prefixing. |
| Query prefix | `GAIA_EMBEDDING_QUERY_PREFIX` | String prepended to preprocessed query text (e.g., `"query: "` for asymmetric retrievers; `""` default). |
| Provider interface | `QueryEmbedderProtocol` | Synchronous `.embed_query(text: str) -> list[float]` exposing `model_name`, `model_version`, `dimensions`, injected via `Container.build(..., embedder=...)`. |

---

## D. Farm Tool Routing & Access Contract

All four farm tools enforce tenant authorization (`check_farm_scope` verifying `farm_authorized=True`, `farm_id == authorized_farm_id`, and `plot_id == authorized_plot_id` when plot-scoped) **before** touching `FarmDataProvider`.

| Tool | Mechanism | Questions Handled | Availability Independence |
| --- | --- | --- | --- |
| **`FarmTelemetryQueryTool`** ([telemetry_query.py](file:///P:/gaia/gaia/tools/farm/telemetry_query.py)) | Parameterized SQL (`SELECT` only, bounded $\le 90$ days, allowlisted sensors) | Exact numeric readings, sensor min/max/avg/stddev/first/last, recent heat/moisture/gas/ultrasonic spikes | Runs **independently** even if semantic search or embeddings are unconfigured (`backend_schema_not_configured` / `embedding_model_not_configured`). |
| **`FarmCoverageTool`** ([coverage.py](file:///P:/gaia/gaia/tools/farm/coverage.py)) | Parameterized SQL on device/sensor coverage view | Is the rover online? Which sensors are disabled, offline, or missing data in the last $N$ hours? | Runs **independently** alongside SQL telemetry. |
| **`FarmSemanticSearchTool`** ([semantic_search.py](file:///P:/gaia/gaia/tools/farm/semantic_search.py)) | Compatible query embedding + pgvector similarity (+ Backend FTS once mapped) | Farmer scout notes, prior agronomist advisories, qualitative symptom logs, weekly AI digests | Stays cleanly `unavailable` (`embedding_model_not_configured`) until Backend schema + compatible embedder are provided. |
| **`FarmContextTool`** ([context.py](file:///P:/gaia/gaia/tools/farm/context.py)) | Concurrent `asyncio.gather` over Telemetry, Coverage, and Semantic tools | Combined visual diagnosis context (correlates microclimate telemetry + coverage caveats + farm notes) | Succeeds cleanly if **any** sub-tool succeeds (attaching warnings for unavailable sub-tools); returns `unavailable` only if **all 3** sub-tools are unavailable. |

---

## E. Security Architecture

1. **Read-Only PostgreSQL Credentials**:
   - Engine connects using a dedicated low-privilege PostgreSQL user with **`SELECT` only** on DBA-approved views/tables (no `INSERT`, `UPDATE`, `DELETE`, `CREATE`, `ALTER`, `TRUNCATE`, or `EXECUTE` grants).
   - Every transaction executes `SET TRANSACTION READ ONLY` and `SET LOCAL statement_timeout`, guarded further by `_assert_select_only()` and `_SAFE_IDENT_RE` identifier validation in [postgres.py](file:///P:/gaia/gaia/providers/farm_data/postgres.py).
   - Database exception strings scrub embedded `postgresql://user:pass@...` URLs before returning `ToolResult` messages or traces.
2. **Farm & Plot Scoping + RLS**:
   - Client requests never talk directly to the Engine. Only Backend-verified `TrustedBackendContext` (`farm_authorized=True` + non-empty `farm_id`) unlocks `authorized_farm_id` / `authorized_plot_id` / `registered_farm_location`.
   - Backend views run under owner (`gaia_backend`) permissions without `security_invoker`; `gaia_agent_reader` has `SELECT` exclusively on the four `agent_*_v` views (`NOSUPERUSER`, `NOINHERIT`, `NOBYPASSRLS`, `default_transaction_read_only = on`, `statement_timeout = 5000ms`), and direct queries against underlying tables fail with `InsufficientPrivilege`.
   - When `GAIA_FARM_DB_ENABLE_RLS=true`, `PostgresFarmDataProvider` sets transaction-local session context (`SELECT set_config('app.current_farm_id', :farm_id, true)` and `app.current_plot_id`) **and** binds explicit `WHERE` predicates (`:farm_id`, `:plot_id`). Note that a GUC session variable is settable by any caller holding `gaia_agent_reader` credentials and is therefore a scoping filter rather than an independent cryptographic boundary.
3. **Service-to-Service Auth & Network Boundary**:
   - `GAIA_SERVICE_AUTH_TOKEN` is mandatory (fail-closed `503` if unset).
   - Deploy Engine (`uvicorn gaia_vlm.serve:app`) on localhost or a private VPC/internal cluster network reachable **only** from the GAIA Backend API service (not directly from mobile/browser clients), with TLS/mTLS at the service mesh or reverse proxy layer.

---

## F. Complete `.env.example` (Placeholders Only)

```dotenv
# ==============================================================================
# GAIA Agentic Engine Configuration Template (Placeholders Only — No Real Secrets)
# ==============================================================================

# --- Runtime Environment & Service Auth ---
GAIA_ENV=production
GAIA_SERVICE_AUTH_TOKEN=<replace-with-high-entropy-shared-service-token>
GAIA_BACKEND_SERVICE_URL=http://<backend-internal-host>:<port>

# --- Local Storage Caches (if running on custom volume such as P:\gaia) ---
HF_HOME=./.cache/huggingface
TORCH_HOME=./.cache/torch

# --- Preserved Hybrid Vision Pipeline (ConvNeXt-Tiny + Qwen3-VL-2B QLoRA) ---
GAIA_CLASSIFIER_PATH=./outputs/convnext-tiny-maharashtra/model.pt
GAIA_CLASSIFIER_DEVICE=cuda:0
GAIA_BASE_MODEL_ID=unsloth/Qwen3-VL-2B-Instruct-bnb-4bit
GAIA_ADAPTER_DIR=./outputs/qwen3-vl-2b-gaia-maharashtra-v2
GAIA_FALLBACK_ADAPTER_DIR=./outputs/qwen3-vl-2b-gaia-maharashtra
GAIA_LOCAL_FILES_ONLY=true
GAIA_CONF_THRESHOLD=0.70
GAIA_MARGIN_THRESHOLD=0.20
GAIA_MAX_NEW_TOKENS=360
GAIA_GPU_CONCURRENCY=1

# --- In-Memory Upload Safety Limits ---
GAIA_MAX_IMAGE_BYTES=10485760
GAIA_MAX_IMAGE_SIDE=4096
GAIA_MAX_IMAGE_PIXELS=16000000

# --- Read-Only PostgreSQL + pgvector Farm Integration ---
# Leave GAIA_FARM_DATABASE_URL & schema unset until Backend views/role are provisioned
GAIA_FARM_DATA_PROVIDER=postgres
GAIA_FARM_DATABASE_URL=postgresql+psycopg://<readonly_role>:<readonly_password>@<pg_host>:5432/<gaia_db>?sslmode=require
GAIA_FARM_DB_POOL_SIZE=4
GAIA_FARM_DB_MAX_OVERFLOW=2
GAIA_FARM_DB_STATEMENT_TIMEOUT_MS=5000
GAIA_FARM_DB_ENABLE_RLS=true

# Configure EITHER GAIA_FARM_SCHEMA_JSON OR individual GAIA_PG_* variables below
# GAIA_FARM_SCHEMA_JSON={"telemetry_view":"<schema>.<view>","telemetry_farm_col":"<col>",...}
GAIA_PG_TELEMETRY_VIEW=
GAIA_PG_TELEMETRY_FARM_COL=
GAIA_PG_TELEMETRY_PLOT_COL=
GAIA_PG_TELEMETRY_DEVICE_COL=
GAIA_PG_TELEMETRY_SENSOR_COL=
GAIA_PG_TELEMETRY_TIME_COL=
GAIA_PG_TELEMETRY_VALUE_COL=
GAIA_PG_TELEMETRY_UNIT_COL=
GAIA_PG_TELEMETRY_QUALITY_COL=
GAIA_PG_TELEMETRY_CALIBRATION_COL=
GAIA_PG_TELEMETRY_METADATA_COL=

GAIA_PG_WINDOWS_VIEW=
GAIA_PG_WINDOWS_FARM_COL=
GAIA_PG_WINDOWS_PLOT_COL=
GAIA_PG_WINDOWS_DEVICE_COL=
GAIA_PG_WINDOWS_SENSOR_COL=
GAIA_PG_WINDOWS_START_COL=
GAIA_PG_WINDOWS_END_COL=
GAIA_PG_WINDOWS_COUNT_COL=
GAIA_PG_WINDOWS_MIN_COL=
GAIA_PG_WINDOWS_MAX_COL=
GAIA_PG_WINDOWS_AVG_COL=
GAIA_PG_WINDOWS_STD_COL=
GAIA_PG_WINDOWS_FIRST_COL=
GAIA_PG_WINDOWS_LAST_COL=
GAIA_PG_WINDOWS_MIN_TS_COL=
GAIA_PG_WINDOWS_MAX_TS_COL=
GAIA_PG_WINDOWS_UNIT_COL=
GAIA_PG_WINDOWS_QUALITY_COL=
GAIA_PG_WINDOWS_METADATA_COL=

GAIA_PG_COVERAGE_VIEW=
GAIA_PG_COVERAGE_FARM_COL=
GAIA_PG_COVERAGE_PLOT_COL=
GAIA_PG_COVERAGE_DEVICE_COL=
GAIA_PG_COVERAGE_SENSOR_COL=
GAIA_PG_COVERAGE_STATUS_COL=
GAIA_PG_COVERAGE_RAW_STATUS_COL=
GAIA_PG_COVERAGE_LAST_SEEN_COL=
GAIA_PG_COVERAGE_COMPLETENESS_COL=
GAIA_PG_COVERAGE_MISSING_COUNT_COL=
GAIA_PG_COVERAGE_DISABLED_COL=
GAIA_PG_COVERAGE_DISABLED_COUNT_COL=
GAIA_PG_COVERAGE_OFFLINE_WINDOWS_COL=
GAIA_PG_COVERAGE_TIME_COL=

GAIA_PG_KNOWLEDGE_VIEW=
GAIA_PG_KNOWLEDGE_ID_COL=
GAIA_PG_KNOWLEDGE_FARM_COL=
GAIA_PG_KNOWLEDGE_PLOT_COL=
GAIA_PG_KNOWLEDGE_SOURCE_TYPE_COL=
GAIA_PG_KNOWLEDGE_SOURCE_ID_COL=
GAIA_PG_KNOWLEDGE_TITLE_COL=
GAIA_PG_KNOWLEDGE_CONTENT_COL=
GAIA_PG_KNOWLEDGE_LANGUAGE_COL=
GAIA_PG_KNOWLEDGE_EMBEDDING_COL=
GAIA_PG_KNOWLEDGE_EMBEDDING_MODEL_COL=
GAIA_PG_KNOWLEDGE_EMBEDDING_VERSION_COL=
GAIA_PG_KNOWLEDGE_EMBEDDING_DIMENSIONS_COL=
GAIA_PG_KNOWLEDGE_TIME_COL=
GAIA_PG_KNOWLEDGE_TIME_END_COL=
GAIA_PG_KNOWLEDGE_METADATA_COL=

# --- Agent A Text LLM Routing (Local Primary + Gemini Automatic Fallback) ---
GAIA_TEXT_LLM_ROUTING_MODE=primary_with_fallback
GAIA_TEXT_LLM_PRIMARY_PROVIDER=ollama
GAIA_TEXT_LLM_FALLBACK_PROVIDER=gemini
GAIA_TEXT_LLM_FALLBACK_ENABLED=true
GAIA_TEXT_LLM_OLLAMA_BASE_URL=http://127.0.0.1:11434
GAIA_TEXT_LLM_OLLAMA_MODEL=qwen3:4b
GAIA_TEXT_LLM_OLLAMA_TIMEOUT_SECONDS=90
GAIA_TEXT_LLM_OLLAMA_KEEP_ALIVE=10m
GAIA_TEXT_LLM_LLAMACPP_BASE_URL=http://127.0.0.1:11435/v1
GAIA_TEXT_LLM_LLAMACPP_MODEL=Qwen3-VL-4B-Instruct-Q4_K_M.gguf
GAIA_TEXT_LLM_LLAMACPP_TIMEOUT_SECONDS=90
GEMINI_API_KEY=
GAIA_TEXT_LLM_GEMINI_MODEL=gemini-3.8-flash
GAIA_TEXT_LLM_GEMINI_TIMEOUT_SECONDS=45
GAIA_TEXT_LLM_GEMINI_ALLOW_FARM_CONTEXT=false

# --- Query Embedding Compatibility (Must Match Backend Ingestion Exactly) ---
GAIA_EMBEDDING_MODEL=
GAIA_EMBEDDING_VERSION=
GAIA_EMBEDDING_DIMENSIONS=
GAIA_EMBEDDING_DISTANCE=cosine
GAIA_EMBEDDING_NORMALIZE_L2=true
GAIA_EMBEDDING_QUERY_PREFIX=
GAIA_EMBEDDING_LOWERCASE=false

# --- Optional External Vision/Search Tool Credentials (Omit to report 'unavailable') ---
GAIA_GEMINI_MODEL=gemini-2.5-flash
GAIA_WEB_SEARCH_API_KEY=
GAIA_WEATHER_API_KEY=
GAIA_PLACES_API_KEY=
GAIA_TRANSLATION_API_KEY=
```

---

## 4. End-to-End Integration Testing Protocol

1. **Rover Telemetry Ingestion (Backend)**:
   - Ingest sample telemetry batches from rover sensors (`temperature`, `humidity`, `soil_moisture`, `soil_moisture_adc`, `mq2`, `mq5`, `mq6`, `distance_cm`, `battery_v`, and intentional `offline`/`disabled` windows) into Backend PostgreSQL.
   - Verify Backend stores calibrated values, exact units, quality statuses, and UTC timestamps under `farm_id` / `plot_id` / `device_id`.
2. **Raw Readings & Precomputed Sensor Windows Storage (Backend)**:
   - Run `AggregationService` (15m/daily rollups) and confirm `agent_sensor_windows_v` preserves `NULL` averages and non-zero missing/disabled counts for offline/disabled intervals rather than fabricating zeros.
3. **Knowledge Chunk & pgvector Embedding Generation (Backend)**:
   - Ingest multilingual knowledge chunks (`en`/`mr`/`hi`/`ta`/`kn`) using identical `GAIA_EMBEDDING_*` configuration across Backend and Engine, verifying `embedding_model`, `embedding_version`, and `embedding_dimensions` match `agent_knowledge_chunks_v`.
4. **Agent A & Agent B SQL Retrieval Verification (`FarmTelemetryQueryTool` & `FarmCoverageTool`)**:
   - Run `GAIA_RUN_PG_INTEGRATION=1 GAIA_FARM_DATABASE_URL="..." P:\gaia\venv\Scripts\python.exe -m pytest -m integration -k postgres`.
   - Execute `FarmTelemetryQueryTool` & `FarmCoverageTool` against the `gaia_agent_reader` read-only role and verify: (a) read-only enforcement rejects writes, (b) `app.current_farm_id` RLS scoping filters cross-farm queries, and (c) returned values, units, and `offline`/`disabled`/`no_reading` counts match Backend tables identically.
5. **Hybrid Semantic / Lexical Retrieval Verification (`FarmSemanticSearchTool`)**:
   - Wire `QueryEmbedderProtocol` + matching `GAIA_EMBEDDING_*` settings, verify compatible queries fuse pgvector + `'english'`/`'simple'` FTS + `pg_trgm` RRF results, and confirm mismatched `GAIA_EMBEDDING_VERSION` or dimension fails safely with `embedding_model_mismatch`.
6. **Combined `FarmContextTool` Retrieval Verification**:
   - Verify parallel execution merges SQL `sensor_observations`, `coverage_and_quality`, `historical_summaries`, and `knowledge_chunks`, and verify that disabling vector config leaves SQL telemetry operational with an explicit `embedding_model_not_configured` warning.
7. **Live Image Diagnosis + Live Farm Context Verification**:
   - Enable `GAIA_RUN_INTEGRATION=1` (real ConvNeXt + Qwen3-VL GPU checkpoints) alongside live staging PostgreSQL (`PostgresFarmDataProvider`) and verify `VisualAgronomyAgent.run` combines real leaf diagnosis (`samples/Cotton___Bacterial_Blight.jpg`) with real staging `farm_context`.
8. **Cross-App Gateway Round-Trip (`Agent A` & `Agent B`)**:
   - Automated in-process cross-app wire scenarios in [test_cross_app_e2e_scenarios.py](file:///P:/gaia/tests/test_cross_app_e2e_scenarios.py) verify `POST /api/v1/assistant/chat` $\rightarrow$ `POST /internal/v1/agent-a/chat` (session/message persistence, exact SQL measurements, unavailable TextLLM) and `POST /api/v1/diagnoses` $\rightarrow$ `AgentWorkerTask` $\rightarrow$ `POST /internal/v1/agent-b/diagnose` (`Cotton___Bacterial_Blight.jpg`, `canonical_diagnosis` immutability, synthetic dev `farm_context`). Against live hosts, repeat over real PostgreSQL (`pgvector` + `pg_trgm`), configured `GAIA_TEXT_LLM_*`, and live `uvicorn` processes on ports `8000` and `8010`.
9. **Agent A LLM Provider Routing, Fallback & Policy Verification ([agent_a_llm_architecture.md](file:///P:/gaia/docs/agent_a_llm_architecture.md))**:
   - Mocked unit & router suite: `P:\gaia\venv\Scripts\python.exe -m pytest tests/test_llm_router_and_providers.py -v` verifies `TextLLMProvider` normalization, Ollama/OpenAI-compatible/Gemini request translation, `<think>` redaction, single-pass tool-calling loop, mid-loop failover without duplicate tool execution, and `GAIA_TEXT_LLM_GEMINI_ALLOW_FARM_CONTEXT=false` blocking.
   - Live Qwen 3 4B + Ollama + seeded PostgreSQL integration check: `GAIA_RUN_LLM_INTEGRATION=1 GAIA_FARM_DATABASE_URL="..." P:\gaia\venv\Scripts\python.exe -m pytest tests/test_integration_llm_qwen_gemini.py -v -rs`.

---

## 5. Semantic Vector Activation & Security Boundary Notes

- **Enabling Vector Semantic Search**: Configure matching `GAIA_EMBEDDING_MODEL`, `GAIA_EMBEDDING_VERSION`, and `GAIA_EMBEDDING_DIMENSIONS` across Backend ingestion and Engine (`QueryEmbedderProtocol`), generate embeddings in `knowledge_chunks`, and verify `/readiness` transitions `farm_data.semantic_search_ready` from `false` to `true`. Until then, `FarmSemanticSearchTool` fails closed on `hybrid`/`vector` queries (`embedding_model_not_configured`) while `FarmContextTool` falls back automatically to PostgreSQL lexical FTS + `pg_trgm` with an explicit warning.
- **Database Isolation & GUC Boundary**: `gaia_agent_reader` holds `SELECT`-only access on the four public `agent_*_v` views and zero access to base tables (`sensor_readings`, etc.). As documented in Backend `scripts/provision_agent_reader.sql`, `agent_*_v` row filtering relies on Engine-set `app.current_farm_id` session GUC combined with explicit parameterized `farm_id` predicates inside Backend/Engine services — it is safe within the trusted Engine boundary, not against arbitrary untrusted SQL sessions holding `gaia_agent_reader` credentials directly.
