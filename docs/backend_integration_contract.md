# GAIA Backend ↔ GAIA Agentic Engine Integration Contract

**Document Status:** Baseline Ready — Waiting on Backend Schema, Rover Registry & Embedding Specifications

**Agentic Engine Version:** `3.0.0` (`gaia_vlm.serve`)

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
| `GET /health` | No | Lightweight liveness check (`{"status": "ok", "service": "gaia-agentic-engine", "model": "gaia-hybrid-qwen3-vl-2b-convnext"}`). |
| `GET /readiness` | No | Reports Stage 1 & Stage 2 vision readiness, read-only PostgreSQL telemetry/coverage/semantic readiness, embedder compatibility status, and external provider flags (zero secrets/paths exposed). |
| `GET /capabilities` | No | Reports `stateless: true`, `agents: ["agent_b"]`, allowlisted tools (`AGENT_B_ALLOWLIST`), crop count (`27`), class count (`169`), languages (`["mr", "hi", "en", "ta", "kn"]`), and supported actions. |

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
> **Schema Ownership & Current Placeholder Guardrail:**
>
> All PostgreSQL extensions (`pgvector`, FTS extensions if any), tables, materialized/read views, indexes, and RLS policies are owned exclusively by the GAIA Backend DBA/migrations. The Engine contains **zero DDL** and leaves `PostgresSchemaMapping` **unconfigured by default** (returning `backend_schema_not_configured` until real Backend schema details are mapped).
>
> Note: The current `PostgresSchemaMapping` in [postgres.py](file:///P:/gaia/gaia/providers/farm_data/postgres.py) combines raw/windowed telemetry under a single `telemetry_*` block and computes ad-hoc windows via PostgreSQL 14+ `date_bin(...)`. Per the approved integration architecture, once Backend models and aggregation code are provided, `PostgresSchemaMapping` will separate **Raw Telemetry** and **Precomputed Sensor Windows** cleanly so precomputed windows do not require PostgreSQL 14 `date_bin()`.

### View 1: Raw Telemetry (`raw sensor readings`)

Used when exact point-in-time rover/station readings or fine-grained anomalies are requested.

| Logical Field | Expected SQL Type | Engine Requirement Status | Backend Confirmation Needed |
| --- | --- | --- | --- |
| Farm identifier | `TEXT` / `VARCHAR` / `UUID` | **Required** for tenant isolation | Confirm exact column name & scalar type matching `trusted_context.farm_id` |
| Plot identifier | `TEXT` / `VARCHAR` / `UUID` | Optional / Strongly Recommended | Confirm exact column name & nullability when rover readings span plot/farm |
| Device / Rover identifier | `TEXT` / `VARCHAR` / `UUID` | Optional | Confirm exact column name & mapping to `trusted_context.device_id` |
| Canonical sensor name | `TEXT` / `VARCHAR` | **Required** | **Must confirm** exact Backend ingestion registry names (including **MQ-5**, **MQ-6**, **DHT11 temperature/humidity**, **ultrasonic** telemetry) so `ALLOWLISTED_SENSORS` is derived rather than guessed |
| Reading timestamp | `TIMESTAMPTZ` | **Required** | Confirm timezone normalization (UTC vs `Asia/Kolkata`) and column name |
| Calibrated numeric value | `DOUBLE PRECISION` / `NUMERIC` | **Required** | Confirm calibration semantics (calibrated vs raw ADC/PPM/cm) and handling of missing `NULL` rows |
| Measurement unit | `TEXT` / `VARCHAR` | Optional | Confirm exact unit strings per sensor (`%`, `°C`, `ppm`, `cm`, etc.) |
| Quality / validity flag | `TEXT` / `VARCHAR` | Optional (Recommended) | Confirm exact Backend status literals (currently Engine treats `'ok'` as valid numeric and preserves non-`'ok'` as `NULL`/missing) |

### View 2: Precomputed Sensor Windows (`precomputed aggregates`)

Used for historical baselines, trend analysis, and fast multi-day context without forcing `date_bin()` on raw tables.

| Logical Field | Expected SQL Type | Engine Requirement Status | Backend Confirmation Needed |
| --- | --- | --- | --- |
| Farm / Plot / Device IDs | `TEXT` / `VARCHAR` / `UUID` | **Required** (`farm_id`) | Confirm exact column names matching Backend window aggregation tables/views |
| Canonical sensor name | `TEXT` / `VARCHAR` | **Required** | Confirm matches Backend registry (including rover MQ-5/MQ-6/DHT11/ultrasonic windows) |
| Window start / end (or window duration) | `TIMESTAMPTZ` + interval/granularity | **Required** | Confirm exact Backend window bucket size(s) (e.g., 15m, 1h, daily) and column names so Engine does not require PostgreSQL 14 `date_bin()` |
| Aggregate stats (`mean`/`avg`, `min`, `max`, `stddev`, `first`, `last`) | `DOUBLE PRECISION` / `NUMERIC` | **Required** (`mean`/`min`/`max`; others optional) | Confirm exact columns materialized by Backend aggregation jobs and nullable behavior on empty/offline windows |
| Valid sample count & missing/expected counts | `INTEGER` / `BIGINT` | **Required** (`reading_count` or equivalent) | Confirm exact names so missing windows are never coalesced to `0.0` numeric averages |
| Unit & window quality / completeness status | `TEXT` / `DOUBLE PRECISION` | Optional / Recommended | Confirm quality/completeness semantics produced by Backend aggregator |

### View 3: Sensor & Device Coverage (`coverage_view`, currently supported in [postgres.py](file:///P:/gaia/gaia/providers/farm_data/postgres.py))

Independently checked via `is_coverage_ready()` (`coverage_view`, `coverage_farm_col`, `coverage_status_col` required).

| Logical Field | Current Engine Mapping Key | Expected Type | Confirmation Needed |
| --- | --- | --- | --- |
| View/table name | `coverage_view` | SQL identifier | Confirm Backend device/sensor health view or table name |
| Farm / Plot / Device IDs | `coverage_farm_col` (**req**), `coverage_plot_col`, `coverage_device_col` | `TEXT` / `UUID` | Confirm column names |
| Sensor & Status | `coverage_sensor_col`, `coverage_status_col` (**req**) | `TEXT` | Confirm canonical health literals (currently expects `'ok'`, `'offline'`, `'disabled'`, `'no_reading'`) |
| Diagnostics metadata | `coverage_last_seen_col`, `coverage_completeness_col`, `coverage_missing_count_col`, `coverage_disabled_col`, `coverage_time_col` | `TIMESTAMPTZ` / `FLOAT` / `INT` / `BOOL` | Confirm which optional columns exist in Backend schema |

### View 4: Knowledge Chunks with pgvector + Lexical Support (`knowledge_view`)

Independently checked via `is_semantic_ready()` (`knowledge_view`, `knowledge_id_col`, `knowledge_farm_col`, `knowledge_content_col`, `knowledge_embedding_col` required).

| Logical Field | Current Engine Mapping Key | Expected Type | Confirmation Needed |
| --- | --- | --- | --- |
| View/table & ID | `knowledge_view`, `knowledge_id_col` (**req**) | SQL ident, `TEXT`/`UUID` | Confirm exact Backend knowledge store table/view & primary key |
| Farm / Plot scope | `knowledge_farm_col` (**req**), `knowledge_plot_col` | `TEXT` / `UUID` | Confirm tenant scoping columns (or nullable farm-wide/plot-wide conventions) |
| Source type & title | `knowledge_source_type_col`, `knowledge_title_col` | `TEXT` | **Confirm exact `source_type` values** (currently `FarmContextTool` maps strings containing `"digest"`, `"summary"`, `"history"`, `"observation"` into `historical_summaries` and others into `knowledge_chunks`) |
| Chunk text & timestamp | `knowledge_content_col` (**req**), `knowledge_time_col` | `TEXT`, `TIMESTAMPTZ` | Confirm exact text & timestamp columns |
| pgvector embedding | `knowledge_embedding_col` (**req**) | `vector(N)` | Confirm column name & dimension `N` (provisioned by DBA) |
| Model & version provenance | `knowledge_embedding_model_col`, `knowledge_embedding_version_col` | `TEXT` | Confirm whether Backend tracks per-row embedding model/version columns for safe query filtering |
| Extra metadata JSON | `knowledge_metadata_col` | `JSONB` / `JSON` | Confirm JSON metadata structure if present |
| **Multilingual Lexical / FTS** | *(To be mapped post-Backend spec)* | `TSVECTOR` / indexed `TEXT` | **Must confirm** Backend full-text / trigram columns, indexing, and language tokenization supporting `mr`, `hi`, `en`, `ta`, `kn` (Engine will **not** assume English-only `to_tsvector('english', ...)`) |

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
   - When `GAIA_FARM_DB_ENABLE_RLS=true`, `PostgresFarmDataProvider` sets transaction-local session context (`SELECT set_config('app.current_farm_id', :farm_id, true)` and `app.current_plot_id`) **and** binds explicit `WHERE` predicates (`:farm_id`, `:plot_id`) on every query. RLS policy GUC names and `BYPASSRLS` restrictions must be verified against Backend DDL (`NOBYPASSRLS` + `FORCE ROW LEVEL SECURITY` on tenant tables/views).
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

GAIA_PG_COVERAGE_VIEW=
GAIA_PG_COVERAGE_FARM_COL=
GAIA_PG_COVERAGE_PLOT_COL=
GAIA_PG_COVERAGE_DEVICE_COL=
GAIA_PG_COVERAGE_SENSOR_COL=
GAIA_PG_COVERAGE_STATUS_COL=
GAIA_PG_COVERAGE_LAST_SEEN_COL=
GAIA_PG_COVERAGE_COMPLETENESS_COL=
GAIA_PG_COVERAGE_MISSING_COUNT_COL=
GAIA_PG_COVERAGE_DISABLED_COL=
GAIA_PG_COVERAGE_TIME_COL=

GAIA_PG_KNOWLEDGE_VIEW=
GAIA_PG_KNOWLEDGE_ID_COL=
GAIA_PG_KNOWLEDGE_FARM_COL=
GAIA_PG_KNOWLEDGE_PLOT_COL=
GAIA_PG_KNOWLEDGE_SOURCE_TYPE_COL=
GAIA_PG_KNOWLEDGE_TITLE_COL=
GAIA_PG_KNOWLEDGE_CONTENT_COL=
GAIA_PG_KNOWLEDGE_EMBEDDING_COL=
GAIA_PG_KNOWLEDGE_EMBEDDING_MODEL_COL=
GAIA_PG_KNOWLEDGE_EMBEDDING_VERSION_COL=
GAIA_PG_KNOWLEDGE_TIME_COL=
GAIA_PG_KNOWLEDGE_METADATA_COL=

# --- Query Embedding Compatibility (Must Match Backend Ingestion Exactly) ---
GAIA_EMBEDDING_MODEL=
GAIA_EMBEDDING_VERSION=
GAIA_EMBEDDING_DIMENSIONS=
GAIA_EMBEDDING_DISTANCE=cosine
GAIA_EMBEDDING_NORMALIZE_L2=true
GAIA_EMBEDDING_QUERY_PREFIX=
GAIA_EMBEDDING_LOWERCASE=false

# --- Optional External Tool Credentials (Omit to report 'unavailable') ---
GEMINI_API_KEY=
GAIA_GEMINI_MODEL=gemini-2.5-flash
GAIA_WEB_SEARCH_API_KEY=
GAIA_WEATHER_API_KEY=
GAIA_PLACES_API_KEY=
GAIA_TRANSLATION_API_KEY=
```

---

## 4. End-to-End Integration Testing Protocol (Post-Backend Delivery)

Once the Backend DDL, ingestion pipeline, and embedding specification are provided and mapped, run integration validation in the following staged sequence against a **staging PostgreSQL + pgvector database**:

1. **Rover Telemetry Ingestion (Backend)**:
   - Ingest sample telemetry batches from rover sensors (including MQ-5, MQ-6, DHT11 temperature/humidity, ultrasonic distance, and intentional `offline`/null windows) into Backend PostgreSQL.
   - Verify Backend stores calibrated values, exact units, quality statuses, and UTC timestamps under `farm_id` / `plot_id` / `device_id`.
2. **Raw Readings & Precomputed Sensor Windows Storage (Backend)**:
   - Trigger Backend window aggregation jobs (e.g., 15m/1h/daily windows) and confirm precomputed aggregate rows preserve `NULL` averages and non-zero missing counts for offline intervals rather than fabricating zeros.
3. **Knowledge Chunk & pgvector Embedding Generation (Backend)**:
   - Ingest multilingual knowledge chunks (farmer logs, scouting observations, digests across `en`/`mr`/`hi`/`ta`/`kn`) using the exact production embedding model, version, dimension, and normalization settings, verifying `embedding_model` and `embedding_version` metadata match.
4. **Agent B SQL Retrieval Verification (`FarmTelemetryQueryTool` & `FarmCoverageTool`)**:
   - Run `GAIA_RUN_PG_INTEGRATION=1 GAIA_FARM_DATABASE_URL="..." pytest -m integration -k postgres`.
   - Execute `FarmTelemetryQueryTool` & `FarmCoverageTool` against the staging read-only role and verify: (a) read-only enforcement rejects any write attempt, (b) RLS blocks cross-farm queries for a different `farm_id`, and (c) returned values, units, and `offline`/`no_reading` counts match Backend tables identically.
5. **Agent B Semantic / Hybrid Retrieval Verification (`FarmSemanticSearchTool`)**:
   - Wire `QueryEmbedderProtocol` + matching `GAIA_EMBEDDING_*` settings, verify compatible queries return tenant-scoped top-$k$ chunks + citations, and confirm intentionally mismatched `GAIA_EMBEDDING_VERSION` or dimension fails safely with `embedding_model_mismatch`.
6. **Combined `FarmContextTool` Retrieval Verification**:
   - Verify parallel execution merges SQL `sensor_observations`, `coverage_and_quality`, `historical_summaries`, and `knowledge_chunks`, and verify that disabling vector config leaves SQL telemetry operational with an explicit warning.
7. **Live Image Diagnosis + Live Farm Context Verification**:
   - Enable `GAIA_RUN_INTEGRATION=1` (real ConvNeXt + Qwen3-VL GPU checkpoints) alongside live staging PostgreSQL (`PostgresFarmDataProvider`) and verify `VisualAgronomyAgent.run` combines real leaf diagnosis (`samples/Cotton___Bacterial_Blight.jpg`) with real staging `farm_context`.
8. **End-to-End `POST /internal/v1/agent-b/diagnose` ↔ Backend Persistence Round-Trip**:
   - Have the GAIA Backend post multipart `image` + signed `InternalDiagnosisMetadata` (`Authorization: Bearer ...`) to `POST /internal/v1/agent-b/diagnose`.
   - Confirm Engine returns HTTP `200` `AgentBExecutionResponse`, creates zero persistent image files on Engine disk, keeps `canonical_diagnosis` unmutated relative to localized `overview`, and Backend persists the returned canonical diagnosis, traces, and sources into Backend history storage.
