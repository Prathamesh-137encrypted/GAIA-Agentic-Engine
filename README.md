# GAIA Agentic Engine (`Agent A` & `Agent B`)

Stateless **GAIA Agentic Engine** serving two strictly separated agents sharing one `ToolRegistry` and read-only `FarmDataProvider`:

- **Agent B — Visual Agronomy (`POST /internal/v1/agent-b/diagnose`):**
  - **Stage 1:** Temperature-calibrated `ConvNeXt-Tiny` (`320x320`, `169` classes across **27 Maharashtra crops**, `T=1.19426`)
  - **Stage 2:** Visual-First `Qwen3-VL-2B-Instruct-bnb-4bit` (`384x384` QLoRA adapter, `raw_observations`-first JSON, optional farmer `crop_hint`, calibrated uncertainty/retake gates)
- **Agent A — Farm Assistant (`POST /internal/v1/agent-a/chat`):**
  - Text-centric agricultural assistant using configurable `TextLLMProvider`, `AgentAPlanner`, shared SQL/semantic farm tools, web search, and translation (`mr`, `hi`, `en`, `ta`, `kn`) with zero dependency on Agent B's vision pipeline.

The Agentic Engine does **not** own user auth, farm CRUD, telemetry ingestion, embedding writes, database migrations, or permanent media/conversation storage — those live in the separate **GAIA Backend**.

## Verified Vision Benchmark Results (`eval_hybrid.json`)

- **Stage 1 `ConvNeXt-Tiny` (`T=1.194`):** `97.08%` val Top-1 | `96.07%` held-out test Top-1 (`98.62%` Top-2) | `97.96%` accuracy on `96.46%` confident frames
- **Hybrid Blind (auto-detect across `169` classes):** `100.0%` plant accuracy | `95.27%` Top-1 disease (`98.22%` Top-2) | **`98.68%` (`149/151`)** selective accuracy (`89.35%` confident coverage)
- **Hybrid Crop-Hinted (`crop_hint` supplied across `169` classes):** `95.27%` Top-1 (`98.22%` Top-2) | **`98.73%` (`155/157`)** selective accuracy (`92.90%` confident coverage) | `100%` valid `raw_observations`-first JSON across quality-accepted VLM runs

## Architecture Overview

```text
GAIA Backend ──(authenticated HTTP)──▶ GAIA Agentic Engine (gaia_vlm.serve)
                                         ├── Service Token Auth (gaia.api.auth)
                                         ├── Agent B: VisualAgronomyAgent (ConvNeXt + Qwen3-VL)
                                         ├── Agent A: FarmAssistantAgent (TextLLMProvider + AgentAPlanner)
                                         └── Shared ToolRegistry
                                               ├── AGENT_B_ALLOWLIST (12 tools)
                                               ├── AGENT_A_ALLOWLIST (9 tools)
                                               └── Farm tools ──▶ FarmDataProvider (PostgreSQL SQLAlchemy Core + pgvector, read-only)
```

Architecture & contract references: [docs/backend_integration_contract.md](docs/backend_integration_contract.md), [docs/agent_a_architecture.md](docs/agent_a_architecture.md).

- All runtime dependencies live in `P:\gaia\requirements.txt` (includes `SQLAlchemy`, `psycopg[binary]==3.3.9`, `pgvector==0.5.1`).
- Development/testing dependencies (`pytest`) are separated in `P:\gaia\requirements-dev.txt`.

## Internal Engine API (`gaia_vlm.serve`)

Start the stateless Agentic Engine server on `http://127.0.0.1:8010`:

```powershell
P:\gaia\venv\Scripts\python.exe -m gaia_vlm.serve
```

Endpoints exposed:

- `POST /internal/v1/agent-b/diagnose` — Authenticated Backend-to-Engine synchronous Agent B execution (`Authorization: Bearer <GAIA_SERVICE_AUTH_TOKEN>` or `X-GAIA-Service-Token`). Accepts multipart `image` + `metadata` (`InternalDiagnosisMetadata` JSON) strictly in memory and returns `AgentBExecutionResponse`. Fails closed (`503`) if `GAIA_SERVICE_AUTH_TOKEN` is unset.
- `POST /internal/v1/agent-a/chat` — Authenticated Backend-to-Engine synchronous Agent A execution (`AgentAChatRequest` JSON $\rightarrow$ `AgentAChatResponse` JSON).
- `GET /health` — Liveness probe.
- `GET /readiness` — Distinguishes `vision`, `text_llm`, `farm_data`, `embedder`, external `providers` (`web_search`, `translation`, `weather`, etc.), and per-agent operational flags (`agents`).
- `GET /capabilities` — Reports active `agents` (`["agent_b", "agent_a"]` when Agent A is operational, `["agent_b"]` otherwise), `agent_a_operational`, `agent_b_tools`, `agent_a_tools`, `agent_a_modes`, crop/class counts (`27` / `169`), and supported languages (`mr`, `hi`, `en`, `ta`, `kn`).

### Agent A Operating Modes & Tool Allowlist

- **Operating Modes:**
  - `query_my_farm`: Prioritizes authorized SQL (`farm_telemetry_query`, `farm_coverage`), semantic retrieval (`farm_semantic_search`), or combined `farm_context`. External `web_search` is skipped unless explicit research is requested or permitted.
  - `open_ended`: Prioritizes `web_search` (and `remedy_research` + `treatment_verification` for disease management). Invokes farm tools only when own-farm context is explicitly requested and authorized.
- **`AGENT_A_ALLOWLIST` (9 tools):** `farm_telemetry_query`, `farm_semantic_search`, `farm_coverage`, `farm_context`, `web_search`, `remedy_research`, `treatment_verification`, `weather`, `translation` (`vision_diagnosis`, `gemini_second_opinion`, `nearby_agri_shops` are strictly excluded).

#### Example `POST /internal/v1/agent-a/chat` Request & Response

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

Response (`AgentAChatResponse`, abbreviating arrays):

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
  "relevant_numerical_observations": [{"sensor_name": "soil_moisture", "mean_value": 24.5, "unit": "%", "reading_count": 24}],
  "sources": [],
  "tools_invoked": ["farm_telemetry_query", "translation"],
  "tools_skipped": ["web_search"],
  "unavailable_integrations": [],
  "execution_trace": [],
  "text_generation_status": "applied",
  "translation_status": "applied",
  "timings": {}
}
```

### Optional Local Development Vision UI (`gaia_vlm.dev_ui`)

For manual local browser testing of `/`, `/crops`, `/diagnose`, and `/v1/chat/completions` outside the Engine API:

```powershell
P:\gaia\venv\Scripts\python.exe -m gaia_vlm.dev_ui
```

## Environment Configuration

### Service Boundary & Vision

- `GAIA_SERVICE_AUTH_TOKEN` — Shared secret required on `POST /internal/v1/agent-b/diagnose`
- `GAIA_BACKEND_SERVICE_URL` — Optional Backend service base URL (used if `GAIA_FARM_DATA_PROVIDER=backend_api`)
- `GAIA_ENV` — Runtime environment label (default `development`)
- `GAIA_CLASSIFIER_PATH`, `GAIA_CLASSIFIER_DEVICE`, `GAIA_ADAPTER_DIR`, `GAIA_FALLBACK_ADAPTER_DIR`, `GAIA_BASE_MODEL_ID`, `GAIA_LOCAL_FILES_ONLY`
- `GAIA_CONF_THRESHOLD` (`0.70`), `GAIA_MARGIN_THRESHOLD` (`0.20`), `GAIA_MAX_NEW_TOKENS` (`360`), `GAIA_GPU_CONCURRENCY` (`1`)
- `GAIA_MAX_IMAGE_BYTES` (`10485760`), `GAIA_MAX_IMAGE_SIDE` (`4096`), `GAIA_MAX_IMAGE_PIXELS` (`16000000`)

### Read-Only PostgreSQL + pgvector & Query Embedding Compatibility

Telemetry SQL, coverage views, and pgvector semantic search are **independently configurable** and unconfigured by default (`farm_db_not_configured` / `backend_schema_not_configured` / `embedding_model_not_configured`):

- `GAIA_FARM_DATA_PROVIDER` — `postgres` (default), `backend_api`, or `none`
- `GAIA_FARM_DATABASE_URL` — Read-only PostgreSQL DSN (`postgresql+psycopg://...`)
- `GAIA_FARM_DB_POOL_SIZE` (`4`), `GAIA_FARM_DB_MAX_OVERFLOW` (`2`), `GAIA_FARM_DB_STATEMENT_TIMEOUT_MS` (`5000`), `GAIA_FARM_DB_ENABLE_RLS` (`true`)
- `GAIA_FARM_SCHEMA_JSON` or `GAIA_PG_<FIELD_NAME>` — Configurable approved table/view and column names for `PostgresSchemaMapping`
- `GAIA_EMBEDDING_MODEL`, `GAIA_EMBEDDING_VERSION`, `GAIA_EMBEDDING_DIMENSIONS`, `GAIA_EMBEDDING_DISTANCE` (`cosine` | `l2` | `inner_product`), `GAIA_EMBEDDING_NORMALIZE_L2` (`true`), `GAIA_EMBEDDING_QUERY_PREFIX`, `GAIA_EMBEDDING_LOWERCASE`

### Optional External & Agent A Text LLM Providers

When omitted, providers explicitly report `unavailable` with no mock data or fabricated outputs:

- `GAIA_TEXT_LLM_PROVIDER` (`none` | `openai_compatible`), `GAIA_TEXT_LLM_MODEL`, `GAIA_TEXT_LLM_BASE_URL`, `GAIA_TEXT_LLM_API_KEY`, `GAIA_TEXT_LLM_TIMEOUT_SEC` (`20.0`)
- `GEMINI_API_KEY`, `GAIA_GEMINI_MODEL` (`gemini-2.5-flash`)
- `GAIA_WEB_SEARCH_API_KEY` (or `TAVILY_API_KEY`)
- `GAIA_WEATHER_API_KEY` (or `OPENWEATHER_API_KEY`)
- `GAIA_PLACES_API_KEY` (or `GOOGLE_MAPS_API_KEY`)
- `GAIA_TRANSLATION_API_KEY`

### Known Limitations

- Agent A reports `status="unavailable"` (`text_llm_not_configured`) and `agent_a_operational=false` until a compatible `TextLLMProvider` (`GAIA_TEXT_LLM_*` or injected provider) is supplied.
- PostgreSQL SQL telemetry/coverage, compatible query embeddings (`GAIA_EMBEDDING_*`), and external web/weather/translation adapters remain `unavailable` until wired to Backend infrastructure and credentials.

## CLI, Training, Evaluation & Testing

```powershell
# Single leaf inference (CLI)
P:\gaia\venv\Scripts\python.exe -m gaia_vlm.infer P:\gaia\samples\Cotton___Bacterial_Blight.jpg --crop Cotton

# Run unit & API test suite (integration tests skipped cleanly by default)
P:\gaia\venv\Scripts\python.exe -m pytest -v -rs

# Opt-in live hybrid GPU test (requires local checkpoints)
$env:GAIA_RUN_INTEGRATION = "1"
P:\gaia\venv\Scripts\python.exe -m pytest -v -m integration -k hybrid

# Opt-in live read-only PostgreSQL connectivity test
$env:GAIA_RUN_PG_INTEGRATION = "1"
$env:GAIA_FARM_DATABASE_URL = "postgresql+psycopg://readonly_user:pass@host:5432/gaia"
P:\gaia\venv\Scripts\python.exe -m pytest -v -m integration -k postgres

# Dataset, training & evaluation scripts (preserved)
P:\gaia\venv\Scripts\python.exe scripts\expand_and_build_hybrid_data.py
P:\gaia\venv\Scripts\python.exe -m gaia_vlm.train_classifier --epochs 12 --batch-size 16 --num-workers 0 --image-size 320 --lr 4e-4
P:\gaia\venv\Scripts\python.exe -m gaia_vlm.train_qlora --dataset maharashtra --train-per-class 12 --val-per-class 1 --epochs 1.0 --grad-accum 8 --eval-every 100 --lr 2e-4
P:\gaia\venv\Scripts\python.exe -m gaia_vlm.eval_hybrid --per-class 1 --batch-size 4 --output-file P:\gaia\outputs\eval_hybrid.json
```
