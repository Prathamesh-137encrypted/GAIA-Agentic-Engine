"""Dependency composition container for the stateless GAIA Agentic Engine."""

from __future__ import annotations

from dataclasses import dataclass

from gaia.agents.visual_agronomy import VisualAgronomyAgent, build_default_tool_registry
from gaia.config import Settings, get_settings
from gaia.providers.embedder import EmbeddingConfig, QueryEmbedderProtocol
from gaia.providers.farm_data.backend_api import BackendApiFarmDataProvider
from gaia.providers.farm_data.base import FarmDataProvider
from gaia.providers.farm_data.postgres import PostgresFarmDataProvider
from gaia.services.vision_diagnosis import VisionDiagnosisService
from gaia.tools.registry import ToolRegistry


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


@dataclass
class Container:
    """Engine DI container wiring VisionDiagnosisService, FarmDataProvider, Tools, and Agent B."""

    settings: Settings
    vision_service: VisionDiagnosisService
    farm_provider: FarmDataProvider | None
    embedder: QueryEmbedderProtocol | None
    embedding_config: EmbeddingConfig
    registry: ToolRegistry
    agent: VisualAgronomyAgent

    @classmethod
    def build(
        cls,
        settings: Settings | None = None,
        *,
        vision_service: VisionDiagnosisService | None = None,
        farm_provider: FarmDataProvider | None = None,
        embedder: QueryEmbedderProtocol | None = None,
        registry: ToolRegistry | None = None,
    ) -> Container:
        cfg = settings or get_settings()
        vis = vision_service or VisionDiagnosisService(settings=cfg)
        resolved_farm = (
            farm_provider
            if farm_provider is not None
            else build_farm_provider_from_settings(cfg)
        )
        emb_cfg = cfg.embedding_config()
        reg = registry or build_default_tool_registry(
            vision_service=vis,
            farm_provider=resolved_farm,
            embedder=embedder,
            embedding_config=emb_cfg,
        )
        agent = VisualAgronomyAgent(vision_service=vis, registry=reg)
        return cls(
            settings=cfg,
            vision_service=vis,
            farm_provider=resolved_farm,
            embedder=embedder,
            embedding_config=emb_cfg,
            registry=reg,
            agent=agent,
        )

    async def startup(self) -> None:
        return None

    async def shutdown(self) -> None:
        if isinstance(self.farm_provider, PostgresFarmDataProvider):
            self.farm_provider.dispose()
