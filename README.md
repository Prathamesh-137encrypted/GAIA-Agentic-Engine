# GAIA Agentic Engine (`Agent A` & `Agent B`)

Stateless **GAIA Agentic Engine** serving two strictly separated agricultural AI agents over one shared `ToolRegistry` and read-only PostgreSQL `FarmDataProvider`:

- **Agent A — Farm Assistant (`POST /internal/v1/agent-a/chat`):** Provider-independent text assistant (`TextLLMProvider` $\rightarrow$ local Qwen 3 4B via `llama.cpp` or `Ollama`, with optional Google Gemini backup) combining SQL farm telemetry, sensor coverage classification, lexical/semantic farm knowledge, web research, weather, and translation (`en`, `mr`, `hi`, `ta`, `kn`).
- **Agent B — Visual Agronomy (`POST /internal/v1/agent-b/diagnose`):** Two-stage hybrid leaf disease diagnosis combining temperature-calibrated `ConvNeXt-Tiny` (`320x320`, `169` Maharashtra classes across `27` crops, `T=1.19426`) with QLoRA fine-tuned `Qwen3-VL-2B-Instruct-bnb-4bit` (`384x384`, visual-first `raw_observations` JSON, uncertainty/retake gates).

> **Ownership Boundary:** The Agentic Engine does **not** own user authentication, farm CRUD, IoT ingestion, database migrations, embeddings writes, or conversation/media persistence. Those live in the companion **GAIA Backend** repository (`GAIA-Backend`), which sits between the frontend/mobile app and this internal Engine.

---

## 1. Architecture & Documentation Map

```text
Frontend / Mobile App
        │  (public REST + JWT/HMAC Bearer)
        ▼
GAIA Backend (:8000) ──(owns DB, Alembic, ingestion, sessions, media, RBAC)
        │  (private internal HTTP + X-GAIA-Service-Token)
        ▼
GAIA Agentic Engine (:8010, gaia_vlm.serve)
  ├── Agent A (FarmAssistantAgent) ──► TextLLMProvider (llama.cpp / Ollama / Gemini)
  ├── Agent B (VisualAgronomyAgent) ──► ConvNeXt-Tiny + Qwen3-VL-2B QLoRA
  └── Shared ToolRegistry ──► Read-only PostgreSQL views (agent_*_v via gaia_agent_reader)
```

- [docs/backend_integration_contract.md](docs/backend_integration_contract.md) — Shared Backend $\leftrightarrow$ Engine API schemas, PostgreSQL view contract, and E2E protocol
- [docs/FRONTEND_INTEGRATION.md](docs/FRONTEND_INTEGRATION.md) — Complete guide for frontend developers (always call Backend, never Engine directly)
- [docs/agent_a_architecture.md](docs/agent_a_architecture.md) — Agent A planner, allowlist (`AGENT_A_ALLOWLIST`), and safety policies
- [docs/agent_a_llm_architecture.md](docs/agent_a_llm_architecture.md) — Local Qwen (`llama.cpp` / Ollama) + Gemini fallback router, grounding & coverage safeguards

---

## 2. Directory Structure

```text
GAIA-Agentic-Engine/
├── gaia/
│   ├── agents/
│   │   ├── agent_a/                 # Assistant orchestrator, planner, prompts, context, schemas
│   │   ├── visual_agronomy.py       # Agent B orchestrator & allowlisted tool wiring
│   │   └── agent_context.py         # Shared trusted-context scoping & tool context
│   ├── api/                         # FastAPI routes (/health, /readiness, /capabilities, /internal/v1/*)
│   ├── pipeline_b/                  # Internal Diagnosis Metadata & AgentBExecutionResponse contracts
│   ├── providers/
│   │   ├── farm_data/               # Read-only PostgreSQL + pgvector views provider
│   │   ├── text_llm.py              # Normalized TextLLMProvider + OpenAICompatible/llamacpp adapter
│   │   ├── ollama_llm.py            # Local Ollama adapter
│   │   ├── gemini_llm.py            # Google Gemini backup adapter (google-genai)
│   │   ├── llm_router.py            # FallbackTextLLMProvider & cloud farm-context privacy guard
│   │   └── embedder.py              # Strict QueryEmbedderProtocol compatibility check
│   ├── services/                    # VisionDiagnosisService (in-memory image validation + GPU lock)
│   └── tools/                       # Shared allowlisted farm, environment, location, research, vision tools
├── gaia_vlm/                        # Stage 1 ConvNeXt + Stage 2 Qwen3-VL modeling, schema, CLI, FastAPI app
├── outputs/eval_*.json              # Lightweight reproducible benchmark metrics (weights excluded)
├── scripts/                         # PowerShell stack lifecycle scripts (start/stop/status_gaia.ps1) & dataset tools
├── docs/                            # Architecture, integration contract, and frontend integration docs
├── tests/                           # Unit, mocked E2E, opt-in Postgres/LLM/GPU integration suites
├── .env.example                     # Safe environment template (no secrets)
├── requirements.txt                 # Pinned runtime dependencies
└── requirements-dev.txt             # Test & lint dependencies (pytest, ruff)
```

---

## 3. Prerequisites & Setup

### System Requirements
- **Python:** `3.11+` (verified on Python `3.13.7`)
- **Database:** PostgreSQL `16` + `pgvector` + `pg_trgm` provisioned and migrated by **GAIA Backend** (`gaia_agent_reader` least-privilege view access)
- **Agent A Local LLM (choose one):**
  - `llama.cpp` (`llama-server`) serving a local GGUF such as `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` (default `http://127.0.0.1:11435/v1`), **or**
  - Ollama serving `qwen3:4b` locally (`http://127.0.0.1:11434`)
- **Agent B Vision Hardware (optional for local visual inference):** NVIDIA CUDA GPU (tested architecture targets CUDA `11.8` + 4-bit `bitsandbytes`; see *Known Limitations* for host virtual memory requirements)

### 1. Create Virtual Environment & Install Dependencies

```powershell
git clone <GAIA-Agentic-Engine-repo-url> GAIA-Agentic-Engine
cd GAIA-Agentic-Engine

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
# Optional for running tests and linting:
pip install -r requirements-dev.txt
```

> Install PyTorch with CUDA support matching your GPU driver (tested with `torch==2.7.1+cu118`, `torchvision==0.22.1+cu118`).

### 2. Configure Environment (`.env`)

```powershell
Copy-Item .env.example .env
```

Edit `.env` (gitignored, **never commit real credentials**):
- `GAIA_SERVICE_AUTH_TOKEN`: high-entropy shared token matching `GAIA_AGENT_ENGINE_AUTH_TOKEN` in **GAIA Backend**
- `GAIA_FARM_DATABASE_URL`: read-only DSN e.g. `postgresql+psycopg://gaia_agent_reader:<readonly_password>@127.0.0.1:5432/gaia_backend?sslmode=require`
- `GAIA_TEXT_LLM_*`: choose `ollama` (`11434`) or `llamacpp` (`11435/v1`) and optional `GEMINI_API_KEY`
- **Privacy Policy Default:** Keep `GAIA_TEXT_LLM_GEMINI_ALLOW_FARM_CONTEXT=false` unless deployment/farmer policy permits sending farm telemetry to Google Gemini during failover.

---

## 4. Supplying Excluded Model Weights (Not Uploaded to Git)

Model checkpoints, LoRA adapters, GGUF weights, datasets, and sample diagnosis images are intentionally **excluded** from this repository. Supply compatible local models separately:

1. **Agent A Local Qwen Model (`llama.cpp` or `Ollama`)**:
   - **`llama.cpp`**: Download a compatible `Qwen3` 4B GGUF (e.g., `Qwen3-VL-4B-Instruct-Q4_K_M.gguf`) via Hugging Face CLI into your HF cache or `./models/`, install `llama-server`, and start it on `127.0.0.1:11435`:
     ```powershell
     llama-server -m ./models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf --host 127.0.0.1 --port 11435 --ctx-size 8192 --parallel 1 --jinja -ngl 0
     ```
     (`-ngl 0` keeps GPU VRAM dedicated to Agent B.)
   - **`Ollama`**: Install Ollama, run `ollama pull qwen3:4b`, and set `GAIA_TEXT_LLM_PRIMARY_PROVIDER=ollama`.
2. **Agent B Vision Models (Preserved Hybrid Architecture)**:
   - Stage 1 ConvNeXt-Tiny checkpoint (`model.pt`): supply path in `GAIA_CLASSIFIER_PATH` (default `./outputs/convnext-tiny-maharashtra/model.pt`).
   - Stage 2 Qwen3-VL-2B base + QLoRA adapter (`adapter_model.safetensors`, `adapter_config.json`): cache `unsloth/Qwen3-VL-2B-Instruct-bnb-4bit` under `HF_HOME` and place the adapter in `GAIA_ADAPTER_DIR` (default `./outputs/qwen3-vl-2b-gaia-maharashtra-v2`).

---

## 5. Starting & Checking the Engine

### Direct Engine Startup

```powershell
.\venv\Scripts\uvicorn.exe gaia_vlm.serve:app --env-file .env --host 127.0.0.1 --port 8010
```

### Integrated Local Stack Lifecycle Scripts (Windows PowerShell)

Set `GAIA_BACKEND_ROOT`, `GAIA_LLAMA_SERVER_EXE`, and `GAIA_QWEN_GGUF_PATH` (or place `GAIA-Backend` alongside `GAIA-Agentic-Engine`), then manage PostgreSQL + `llama-server` + Engine + Backend together:

```powershell
.\scripts\start_gaia.ps1
.\scripts\status_gaia.ps1
.\scripts\stop_gaia.ps1
```

### Operational Endpoints

| Method & Path | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | No | Lightweight liveness check |
| `GET /readiness` | No | Detailed status of `vision`, `text_llm` (primary/fallback & policy flags), `farm_data` views, `embedder`, and external providers (`secrets` redacted) |
| `GET /capabilities` | No | Active agents, tool allowlists, modes, supported crop/class counts (`27` / `169`), languages |
| `POST /internal/v1/agent-a/chat` | Required (`X-GAIA-Service-Token` / `Bearer`) | Internal Agent A Farm Assistant endpoint |
| `POST /internal/v1/agent-b/diagnose` | Required (`X-GAIA-Service-Token` / `Bearer`) | Internal Agent B synchronous in-memory visual diagnosis endpoint |

Full request/response contracts are documented in [docs/backend_integration_contract.md](docs/backend_integration_contract.md).

---

## 6. Test Suites & Classification

Tests are organized by execution requirements so offline unit suites run anywhere without datasets or GPUs:

| Suite / Command | Category | Requirements |
| --- | --- | --- |
| `.\venv\Scripts\pytest.exe -v -rs` | **Unit & Mocked Integration** (`54 passed, 6 opt-in skipped`) | Offline, zero DB/LLM/GPU required |
| `tests/test_cross_app_e2e_scenarios.py` | **Cross-App In-Process E2E** (runs in default suite if sibling `GAIA-Backend` exists) | Sibling `GAIA-Backend` folder or `GAIA_BACKEND_ROOT`; uses synthetic in-memory JPEG |
| `GAIA_RUN_PG_INTEGRATION=1 GAIA_FARM_DATABASE_URL="..." .\venv\Scripts\pytest.exe tests/test_integration_postgres.py -v` | **Live PostgreSQL Integration** | Live Backend Postgres + `gaia_agent_reader` + seeded dev data |
| `GAIA_RUN_LLM_INTEGRATION=1 GAIA_FARM_DATABASE_URL="..." .\venv\Scripts\pytest.exe tests/test_integration_llm_qwen_gemini.py -v -rs` | **Live Local Qwen + Gemini Smoke** | Local Qwen (`llama-server` or Ollama) + live Postgres (+ optional `GEMINI_API_KEY`) |
| `GAIA_RUN_INTEGRATION=1 GAIA_HYBRID_SAMPLE_IMAGE=/path/to/leaf.jpg .\venv\Scripts\pytest.exe tests/test_integration_hybrid.py -v` | **Live Agent B GPU Hybrid Model** | CUDA GPU, Agent B checkpoints, and locally supplied leaf image |
| `.\venv\Scripts\ruff.exe check --select E,F,I,W --ignore E501 ...` | **Lint** | `ruff` |

---

## 7. Verified Capabilities & Known Limitations

- **Verified End-to-End:**
  - Agent A live Qwen 3 4B (`llama.cpp`) + PostgreSQL (`pgvector` + `pg_trgm`) telemetry rollups, weighted vs. unweighted window aggregation, 6-category coverage distinction, multi-tool execution, and lexical scouting-note retrieval all passed.
  - Backend $\rightarrow$ Engine Agent A chat persistence and RBAC isolation were verified live.
  - Default Engine (`54 passed`) and Backend (`20 passed`) suites, plus Backend and Engine live PostgreSQL integration suites, passed.
- **Known Limitations (Explicitly Preserved):**
  - **Live Gemini API Verification Pending:** `gemini-3.8-flash` adapter and SDK error/redaction handling are verified via mocked tests; live Gemini API failover remains **not tested** until `GEMINI_API_KEY` is supplied.
  - **Vector Semantic Search Pending Embedding Model:** `farm_data.semantic_search_ready` accurately reports `false` (`embedding_model_not_configured`) until matching `GAIA_EMBEDDING_*` settings and vector indexing are enabled in Backend + Engine. `FarmContextTool` automatically falls back to PostgreSQL lexical FTS + `pg_trgm` while preserving the warning.
  - **Live Agent B CUDA Inference Host Constraint:** Live Agent B (`unsloth/Qwen3-VL-2B-Instruct-bnb-4bit`) loading hit a Windows host virtual-memory commit ceiling (`Event ID 2004` / `torch_cpu.dll` `0xc0000005` during safetensors loading when ~6.7–8.5 GB commit remained on a host with concurrent WSL2 Docker & IDE processes). Agent B code, orchestration, and mocked/API contract tests passed cleanly, but **live CUDA inference must not be claimed as currently verified on this constrained host state** until sufficient virtual commit memory (~10+ GB free commit) is available.
  - **Database Isolation Boundary:** `gaia_agent_reader` relies on `app.current_farm_id` session GUC + Backend/Engine parameterized predicates; never expose PostgreSQL or `gaia_agent_reader` directly to external clients.

---

## 8. Troubleshooting

- **`text_llm_not_configured` / `agent_a_operational=false`**: Start `llama-server` (`11435`) or Ollama (`11434`) and confirm `GET /readiness` shows `text_llm.available=true`.
- **`embedding_model_not_configured`**: Expected when `GAIA_EMBEDDING_MODEL` / `GAIA_EMBEDDING_DIMENSIONS` are unset; lexical search still works via `retrieval_mode="lexical"` or `farm_context`.
- **`503 Missing or invalid service token`**: Ensure `GAIA_SERVICE_AUTH_TOKEN` matches `GAIA_AGENT_ENGINE_AUTH_TOKEN` in Backend `.env`.
- **Windows `0xc0000005` / `torch_cpu.dll` when loading Agent B**: Ensure sufficient free disk space on the OS pagefile drive and free virtual commit memory (`>= 10 GB` available commit); optionally set `HF_DEACTIVATE_ASYNC_LOAD=1` to avoid concurrent weight materialization spikes.
