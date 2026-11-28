"""Dependency composition container for the stateless GAIA Agentic Engine."""

from __future__ import annotations

from dataclasses import dataclass

from gaia.agents.agent_a.assistant import FarmAssistantAgent
from gaia.agents.visual_agronomy import VisualAgronomyAgent, build_default_tool_registry
from gaia.config import Settings, get_settings
from gaia.providers.embedder import EmbeddingConfig, QueryEmbedderProtocol
from gaia.providers.farm_data.backend_api import BackendApiFarmDataProvider
from gaia.providers.farm_data.base import FarmDataProvider
from gaia.providers.farm_data.postgres import PostgresFarmDataProvider
from gaia.providers.gemini_llm import GeminiTextLLMProvider
from gaia.providers.llm_router import FallbackTextLLMProvider
from gaia.providers.ollama_llm import OllamaTextLLMProvider
from gaia.providers.text_llm import (
    OpenAICompatibleTextLLMProvider,
    RoutingMode,
    TextLLMProvider,
)
from gaia.services.vision_diagnosis import VisionDiagnosisService
from gaia.tools.environment.weather import WeatherProviderProtocol
from gaia.tools.language.translation import TranslationProviderProtocol
from gaia.tools.registry import ToolRegistry
from gaia.tools.research.web_search import WebSearchProviderProtocol


def build_farm_provider_from_settings(settings: Settings) -> FarmDataProvider | None:
    """Instantiate configured FarmDataProvider without failing startup when DB is unconfigured."""
    mode = settings.farm_data_provider
    if mode == "none":
        return None
    if mode == "backend_api":
        return BackendApiFarmDataProvider(backend_service_url=settings.backend_service_url)
    # Default: postgres read-only provider (returns truthful unavailable if URL or schema mapping missing)
    return PostgresFarmDataProvider(
        database_url=settings.farm_database_url,
        schema=settings.farm_schema,
        pool_size=settings.farm_db_pool_size,
        max_overflow=settings.farm_db_max_overflow,
        statement_timeout_ms=settings.farm_db_statement_timeout_ms,
        enable_rls_context=settings.farm_db_enable_rls,
    )


def _build_single_text_provider(name: str, settings: Settings) -> TextLLMProvider | None:
    key = (name or "none").strip().lower()
    if key in {"", "none", "disabled"}:
        return None
    if key == "ollama":
        return OllamaTextLLMProvider(
            model=settings.text_llm_ollama_model,
            base_url=settings.text_llm_ollama_base_url,
            timeout_sec=settings.text_llm_ollama_timeout_seconds,
            keep_alive=settings.text_llm_ollama_keep_alive,
            local_only=True,
        )
    if key == "llamacpp":
        return OpenAICompatibleTextLLMProvider(
            provider_name="llamacpp",
            model=settings.text_llm_llamacpp_model,
            base_url=settings.text_llm_llamacpp_base_url,
            timeout_sec=settings.text_llm_llamacpp_timeout_seconds,
            local_only=True,
            require_api_key=False,
        )
    if key == "gemini":
        return GeminiTextLLMProvider(
            api_key=settings.gemini_api_key,
            model=settings.text_llm_gemini_model,
            timeout_sec=settings.text_llm_gemini_timeout_seconds,
        )
    if key == "openai_compatible":
        return OpenAICompatibleTextLLMProvider(
            model=settings.text_llm_model or "",
            base_url=settings.text_llm_base_url or "",
            api_key=settings.text_llm_api_key,
            timeout_sec=settings.text_llm_timeout_sec,
        )
    return None


def build_text_llm_provider_from_settings(settings: Settings) -> TextLLMProvider | None:
    """Instantiate configurable primary+fallback TextLLMRouter cleanly from Settings."""
    valid_modes: set[str] = {"primary_with_fallback", "primary_only", "fallback_only", "none"}
    mode: RoutingMode = (
        settings.text_llm_routing_mode if settings.text_llm_routing_mode in valid_modes else "none"  # type: ignore[assignment]
    )
    if mode == "none":
        legacy = (settings.text_llm_provider or "none").strip().lower()
        if legacy in {"", "none", "disabled"}:
            return None
        return _build_single_text_provider(legacy, settings)

    # Support legacy GAIA_TEXT_LLM_PROVIDER override if explicit primary isn't customized
    primary_name = settings.text_llm_primary_provider
    if settings.text_llm_provider not in {"", "none", "disabled"} and settings.text_llm_provider != primary_name:
        primary_name = settings.text_llm_provider

    primary = _build_single_text_provider(primary_name, settings)
    fallback = _build_single_text_provider(settings.text_llm_fallback_provider, settings)
    return FallbackTextLLMProvider(
        primary=primary,
        fallback=fallback,
        routing_mode=mode,
        fallback_enabled=settings.text_llm_fallback_enabled,
        allow_cloud_farm_context=settings.text_llm_gemini_allow_farm_context,
    )


@dataclass
class Container:
    """Engine DI container wiring Vision/Text providers, FarmDataProvider, Tools, Agent B, and Agent A."""

    settings: Settings
    vision_service: VisionDiagnosisService
    farm_provider: FarmDataProvider | None
    embedder: QueryEmbedderProtocol | None
    embedding_config: EmbeddingConfig
    text_llm_provider: TextLLMProvider | None
    registry: ToolRegistry
    agent: VisualAgronomyAgent
    agent_a: FarmAssistantAgent

    @classmethod
    def build(
        cls,
        settings: Settings | None = None,
        *,
        vision_service: VisionDiagnosisService | None = None,
        farm_provider: FarmDataProvider | None = None,
        embedder: QueryEmbedderProtocol | None = None,
        text_llm_provider: TextLLMProvider | None = None,
        web_search_provider: WebSearchProviderProtocol | None = None,
        weather_provider: WeatherProviderProtocol | None = None,
        translation_provider: TranslationProviderProtocol | None = None,
        registry: ToolRegistry | None = None,
    ) -> Container:
        cfg = settings or get_settings()
        vis = vision_service or VisionDiagnosisService(settings=cfg)
        resolved_farm = (
            farm_provider
            if farm_provider is not None
            else build_farm_provider_from_settings(cfg)
        )
        resolved_text_llm = (
            text_llm_provider
            if text_llm_provider is not None
            else build_text_llm_provider_from_settings(cfg)
        )
        emb_cfg = cfg.embedding_config()
        reg = registry or build_default_tool_registry(
            vision_service=vis,
            farm_provider=resolved_farm,
            embedder=embedder,
            embedding_config=emb_cfg,
            web_search_provider=web_search_provider,
            weather_provider=weather_provider,
            translation_provider=translation_provider,
        )
        agent_b = VisualAgronomyAgent(vision_service=vis, registry=reg)
        agent_a = FarmAssistantAgent(registry=reg, text_llm=resolved_text_llm)
        return cls(
            settings=cfg,
            vision_service=vis,
            farm_provider=resolved_farm,
            embedder=embedder,
            embedding_config=emb_cfg,
            text_llm_provider=resolved_text_llm,
            registry=reg,
            agent=agent_b,
            agent_a=agent_a,
        )

    async def startup(self) -> None:
        return None

    async def shutdown(self) -> None:
        if isinstance(self.farm_provider, PostgresFarmDataProvider):
            self.farm_provider.dispose()
