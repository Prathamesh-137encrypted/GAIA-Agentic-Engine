"""Environment-driven settings for GAIA Agentic Engine (zero hardcoded secrets or Backend DB ownership)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from gaia.providers.embedder import DistanceMetric, EmbeddingConfig
from gaia.providers.farm_data.postgres import PostgresSchemaMapping
from gaia.providers.text_llm import RoutingMode
from gaia_vlm.classifier import DEFAULT_CLASSIFIER_PATH
from gaia_vlm.modeling import BASE_MODEL_ID, DEFAULT_ADAPTER_DIR, FALLBACK_ADAPTER_DIR


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() else default


def _env_optional_int(name: str) -> int | None:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() else None


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw.strip() else default


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_schema_mapping_from_env() -> PostgresSchemaMapping:
    raw_json = os.getenv("GAIA_FARM_SCHEMA_JSON")
    if raw_json and raw_json.strip():
        data = json.loads(raw_json)
        if not isinstance(data, dict):
            raise ValueError("GAIA_FARM_SCHEMA_JSON must decode to a JSON object.")
        return PostgresSchemaMapping.model_validate(data)

    mapping_kwargs = {
        fname: os.getenv(f"GAIA_PG_{fname.upper()}") or None
        for fname in PostgresSchemaMapping.model_fields
    }
    return PostgresSchemaMapping.model_validate(mapping_kwargs)


@dataclass(frozen=True)
class Settings:
    """Stateless Agentic Engine settings resolved dynamically from environment."""

    repo_root: Path = field(default_factory=_default_repo_root)
    hf_home: Path = field(default_factory=lambda: Path(os.getenv("HF_HOME", str(_default_repo_root() / ".cache" / "huggingface"))))
    torch_home: Path = field(default_factory=lambda: Path(os.getenv("TORCH_HOME", str(_default_repo_root() / ".cache" / "torch"))))

    # Stage 1 & Stage 2 model settings (preserving calibrated v2 defaults)
    classifier_path: Path = field(default_factory=lambda: Path(os.getenv("GAIA_CLASSIFIER_PATH", str(DEFAULT_CLASSIFIER_PATH))))
    classifier_device: str = field(default_factory=lambda: os.getenv("GAIA_CLASSIFIER_DEVICE", "cuda:0"))
    base_model_id: str = field(default_factory=lambda: os.getenv("GAIA_BASE_MODEL_ID", BASE_MODEL_ID))
    adapter_dir: Path = field(default_factory=lambda: Path(os.getenv("GAIA_ADAPTER_DIR", str(DEFAULT_ADAPTER_DIR))))
    fallback_adapter_dir: Path = field(default_factory=lambda: Path(os.getenv("GAIA_FALLBACK_ADAPTER_DIR", str(FALLBACK_ADAPTER_DIR))))
    local_files_only: bool = field(default_factory=lambda: _env_bool("GAIA_LOCAL_FILES_ONLY", True))

    # Preserved decision thresholds & GPU concurrency guard
    conf_threshold: float = field(default_factory=lambda: _env_float("GAIA_CONF_THRESHOLD", 0.70))
    margin_threshold: float = field(default_factory=lambda: _env_float("GAIA_MARGIN_THRESHOLD", 0.20))
    max_new_tokens: int = field(default_factory=lambda: _env_int("GAIA_MAX_NEW_TOKENS", 360))
    gpu_concurrency: int = field(default_factory=lambda: max(1, _env_int("GAIA_GPU_CONCURRENCY", 1)))

    # In-memory upload validation limits (Backend owns permanent storage)
    max_image_bytes: int = field(default_factory=lambda: _env_int("GAIA_MAX_IMAGE_BYTES", 10 * 1024 * 1024))
    max_image_side: int = field(default_factory=lambda: _env_int("GAIA_MAX_IMAGE_SIDE", 4096))
    max_image_pixels: int = field(default_factory=lambda: _env_int("GAIA_MAX_IMAGE_PIXELS", 16_000_000))

    # Service-to-service boundary & Backend integration
    environment: str = field(default_factory=lambda: os.getenv("GAIA_ENV", "development").strip().lower())
    service_auth_token: str | None = field(default_factory=lambda: os.getenv("GAIA_SERVICE_AUTH_TOKEN") or None)
    backend_service_url: str | None = field(default_factory=lambda: os.getenv("GAIA_BACKEND_SERVICE_URL") or None)

    # Read-only PostgreSQL + pgvector farm data integration (unconfigured until Backend DDL/views supplied)
    farm_data_provider: str = field(default_factory=lambda: os.getenv("GAIA_FARM_DATA_PROVIDER", "postgres").strip().lower())
    farm_database_url: str | None = field(default_factory=lambda: os.getenv("GAIA_FARM_DATABASE_URL") or None)
    farm_db_pool_size: int = field(default_factory=lambda: max(1, _env_int("GAIA_FARM_DB_POOL_SIZE", 4)))
    farm_db_max_overflow: int = field(default_factory=lambda: max(0, _env_int("GAIA_FARM_DB_MAX_OVERFLOW", 2)))
    farm_db_statement_timeout_ms: int = field(default_factory=lambda: max(250, _env_int("GAIA_FARM_DB_STATEMENT_TIMEOUT_MS", 5000)))
    farm_db_enable_rls: bool = field(default_factory=lambda: _env_bool("GAIA_FARM_DB_ENABLE_RLS", True))
    farm_schema: PostgresSchemaMapping = field(default_factory=_load_schema_mapping_from_env)

    # Query embedding compatibility contract (must match Backend ingestion)
    embedding_model: str | None = field(default_factory=lambda: os.getenv("GAIA_EMBEDDING_MODEL") or None)
    embedding_version: str | None = field(default_factory=lambda: os.getenv("GAIA_EMBEDDING_VERSION") or None)
    embedding_dimensions: int | None = field(default_factory=lambda: _env_optional_int("GAIA_EMBEDDING_DIMENSIONS"))
    embedding_distance: DistanceMetric = field(
        default_factory=lambda: (
            os.getenv("GAIA_EMBEDDING_DISTANCE", "cosine").strip().lower()  # type: ignore[return-value]
        )
    )
    embedding_normalize_l2: bool = field(default_factory=lambda: _env_bool("GAIA_EMBEDDING_NORMALIZE_L2", True))
    embedding_query_prefix: str = field(default_factory=lambda: os.getenv("GAIA_EMBEDDING_QUERY_PREFIX", ""))
    embedding_lowercase: bool = field(default_factory=lambda: _env_bool("GAIA_EMBEDDING_LOWERCASE", False))

    # Optional external provider credentials (never hardcoded; None -> tool unavailable)
    gemini_api_key: str | None = field(default_factory=lambda: os.getenv("GEMINI_API_KEY") or None)
    gemini_model: str = field(default_factory=lambda: os.getenv("GAIA_GEMINI_MODEL", "gemini-2.5-flash"))
    web_search_api_key: str | None = field(default_factory=lambda: os.getenv("GAIA_WEB_SEARCH_API_KEY") or os.getenv("TAVILY_API_KEY") or None)
    weather_api_key: str | None = field(default_factory=lambda: os.getenv("GAIA_WEATHER_API_KEY") or os.getenv("OPENWEATHER_API_KEY") or None)
    places_api_key: str | None = field(default_factory=lambda: os.getenv("GAIA_PLACES_API_KEY") or os.getenv("GOOGLE_MAPS_API_KEY") or None)
    translation_api_key: str | None = field(default_factory=lambda: os.getenv("GAIA_TRANSLATION_API_KEY") or None)

    # Optional Text LLM & Fallback Router configuration for Agent A (none -> unavailable)
    text_llm_routing_mode: RoutingMode = field(
        default_factory=lambda: (
            os.getenv("GAIA_TEXT_LLM_ROUTING_MODE", "").strip().lower()
            or (
                "none"
                if os.getenv("GAIA_TEXT_LLM_PROVIDER", "none").strip().lower() in {"", "none", "disabled"}
                else "primary_only"
            )
        )  # type: ignore[return-value]
    )
    text_llm_primary_provider: str = field(
        default_factory=lambda: os.getenv("GAIA_TEXT_LLM_PRIMARY_PROVIDER", "ollama").strip().lower()
    )
    text_llm_fallback_provider: str = field(
        default_factory=lambda: os.getenv("GAIA_TEXT_LLM_FALLBACK_PROVIDER", "gemini").strip().lower()
    )
    text_llm_fallback_enabled: bool = field(
        default_factory=lambda: _env_bool("GAIA_TEXT_LLM_FALLBACK_ENABLED", True)
    )

    # Local Ollama primary settings
    text_llm_ollama_base_url: str = field(
        default_factory=lambda: os.getenv("GAIA_TEXT_LLM_OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip()
    )
    text_llm_ollama_model: str = field(
        default_factory=lambda: os.getenv("GAIA_TEXT_LLM_OLLAMA_MODEL", "qwen3:4b").strip()
    )
    text_llm_ollama_timeout_seconds: float = field(
        default_factory=lambda: max(1.0, _env_float("GAIA_TEXT_LLM_OLLAMA_TIMEOUT_SECONDS", 90.0))
    )
    text_llm_ollama_keep_alive: str = field(
        default_factory=lambda: os.getenv("GAIA_TEXT_LLM_OLLAMA_KEEP_ALIVE", "10m").strip()
    )

    # Optional local llama.cpp OpenAI-compatible runtime (e.g. local GGUF without extra copy)
    text_llm_llamacpp_base_url: str = field(
        default_factory=lambda: os.getenv("GAIA_TEXT_LLM_LLAMACPP_BASE_URL", "http://127.0.0.1:11435/v1").strip()
    )
    text_llm_llamacpp_model: str = field(
        default_factory=lambda: os.getenv(
            "GAIA_TEXT_LLM_LLAMACPP_MODEL",
            "Qwen3-VL-4B-Instruct-Q4_K_M.gguf",
        ).strip()
    )
    text_llm_llamacpp_timeout_seconds: float = field(
        default_factory=lambda: max(1.0, _env_float("GAIA_TEXT_LLM_LLAMACPP_TIMEOUT_SECONDS", 90.0))
    )

    # Google Gemini API fallback settings
    text_llm_gemini_model: str = field(
        default_factory=lambda: os.getenv("GAIA_TEXT_LLM_GEMINI_MODEL", "gemini-3.8-flash").strip()
    )
    text_llm_gemini_timeout_seconds: float = field(
        default_factory=lambda: max(1.0, _env_float("GAIA_TEXT_LLM_GEMINI_TIMEOUT_SECONDS", 45.0))
    )
    text_llm_gemini_allow_farm_context: bool = field(
        default_factory=lambda: _env_bool("GAIA_TEXT_LLM_GEMINI_ALLOW_FARM_CONTEXT", False)
    )

    # Legacy single-provider keys preserved for compatibility
    text_llm_provider: str = field(default_factory=lambda: os.getenv("GAIA_TEXT_LLM_PROVIDER", "none").strip().lower())
    text_llm_model: str | None = field(default_factory=lambda: os.getenv("GAIA_TEXT_LLM_MODEL") or None)
    text_llm_base_url: str | None = field(default_factory=lambda: os.getenv("GAIA_TEXT_LLM_BASE_URL") or None)
    text_llm_api_key: str | None = field(default_factory=lambda: os.getenv("GAIA_TEXT_LLM_API_KEY") or None)
    text_llm_timeout_sec: float = field(default_factory=lambda: max(1.0, _env_float("GAIA_TEXT_LLM_TIMEOUT_SEC", 20.0)))

    def embedding_config(self) -> EmbeddingConfig:
        dist = self.embedding_distance if self.embedding_distance in {"cosine", "l2", "inner_product"} else "cosine"
        return EmbeddingConfig(
            model=self.embedding_model,
            version=self.embedding_version,
            dimensions=self.embedding_dimensions,
            distance=dist,
            normalize_l2=self.embedding_normalize_l2,
            query_prefix=self.embedding_query_prefix,
            lowercase=self.embedding_lowercase,
        )


def get_settings() -> Settings:
    """Build Settings from the current environment."""
    return Settings()
