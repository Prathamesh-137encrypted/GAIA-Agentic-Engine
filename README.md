# GAIA Agentic Engine & Visual Agronomy Pipeline (`Agent B`)

Stateless **GAIA Agentic Engine** executing bounded, deterministic **Agent B — Visual Agronomy** orchestration around the preserved two-stage Maharashtra plant diagnosis pipeline:

- **Stage 1:** Temperature-calibrated `ConvNeXt-Tiny` (`320x320`, `169` classes across **27 Maharashtra crops**, `T=1.19426`)
- **Stage 2:** Visual-First `Qwen3-VL-2B-Instruct-bnb-4bit` (`384x384` QLoRA adapter, `raw_observations`-first JSON, optional farmer `crop_hint`, calibrated uncertainty/retake gates)

The Agentic Engine does **not** own user auth, farm CRUD, telemetry ingestion, embedding writes, database migrations, or permanent media/diagnosis storage — those live in the separate **GAIA Backend**.

## Verified Vision Benchmark Results (`eval_hybrid.json`)

- **Stage 1 `ConvNeXt-Tiny` (`T=1.194`):** `97.08%` val Top-1 | `96.07%` held-out test Top-1 (`98.62%` Top-2) | `97.96%` accuracy on `96.46%` confident frames
- **Hybrid Blind (auto-detect across `169` classes):** `100.0%` plant accuracy | `95.27%` Top-1 disease (`98.22%` Top-2) | **`98.68%` (`149/151`)** selective accuracy (`89.35%` confident coverage)
- **Hybrid Crop-Hinted (`crop_hint` supplied across `169` classes):** `95.27%` Top-1 (`98.22%` Top-2) | **`98.73%` (`155/157`)** selective accuracy (`92.90%` confident coverage) | `100%` valid `raw_observations`-first JSON across quality-accepted VLM runs

## Architecture Overview

```text
GAIA Backend ──(authenticated multipart POST)──▶ GAIA Agentic Engine (gaia_vlm.serve)
                                                     ├── Service Token Auth (gaia.api.auth)
                                                     ├── VisualAgronomyAgent (gaia.agents.visual_agronomy)
                                                     │     ├── DeterministicToolPlanner (Python policy gates)
                                                     │     ├── VisionDiagnosisService (ConvNeXt + Qwen3-VL)
                                                     │     └── ToolRegistry (12 Agent B tools)
                                                     │           └── Farm tools ──▶ FarmDataProvider (PostgreSQL SQLAlchemy Core + pgvector, read-only)
                                                     └── Returns stateless AgentBExecutionResponse JSON
```

- All runtime dependencies live in `P:\gaia\requirements.txt` (includes `SQLAlchemy`, `psycopg[binary]==3.3.9`, `pgvector==0.5.1`).
- Development/testing dependencies (`pytest`) are separated in `P:\gaia\requirements-dev.txt`.

## Internal Engine API (`gaia_vlm.serve`)

Start the stateless Agentic Engine server on `http://127.0.0.1:8010`:

```powershell
P:\gaia\venv\Scripts\python.exe -m gaia_vlm.serve
```

Endpoints exposed:

- `POST /internal/v1/agent-b/diagnose` — Authenticated Backend-to-Engine synchronous execution (`Authorization: Bearer <GAIA_SERVICE_AUTH_TOKEN>` or `X-GAIA-Service-Token`, optional `X-GAIA-Caller`). Accepts multipart `image` + `metadata` (`InternalDiagnosisMetadata` JSON) strictly in memory and returns `AgentBExecutionResponse`. Fails closed (`503`) if `GAIA_SERVICE_AUTH_TOKEN` is unset.
- `GET /health` — Liveness probe.
- `GET /readiness` — Readiness report covering local hybrid vision models, read-only PostgreSQL telemetry/coverage/semantic schema status, query embedder compatibility status, and external tool availability (no secrets exposed).
- `GET /capabilities` — Lists supported agent, `AGENT_B_ALLOWLIST` tool names, crop/class counts (`27` / `169`), supported languages (`mr`, `hi`, `en`, `ta`, `kn`), and actions.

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

### Optional External Providers

When omitted, external tools explicitly report `unavailable` with no mock data or fabricated outputs:

- `GEMINI_API_KEY`, `GAIA_GEMINI_MODEL` (`gemini-2.5-flash`)
- `GAIA_WEB_SEARCH_API_KEY` (or `TAVILY_API_KEY`)
- `GAIA_WEATHER_API_KEY` (or `OPENWEATHER_API_KEY`)
- `GAIA_PLACES_API_KEY` (or `GOOGLE_MAPS_API_KEY`)
- `GAIA_TRANSLATION_API_KEY`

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
