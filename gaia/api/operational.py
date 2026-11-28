"""Operational health, readiness, and capabilities endpoints for the Agentic Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from gaia.agents.agent_context import AgentContext
from gaia.api.auth import get_container
from gaia.container import Container
from gaia.providers.embedder import validate_embedder_compatibility
from gaia.services.vision_diagnosis import HybridReadinessReport
from gaia_vlm.maharashtra_schema import MAHARASHTRA_CLASSES, list_crops

router = APIRouter(tags=["Operational"])


class FarmDataReadinessSchema(BaseModel):
    provider: str
    telemetry_configured: bool
    semantic_configured: bool
    coverage_configured: bool
    connected: bool
    reason: str | None = None


class EmbedderReadinessSchema(BaseModel):
    configured: bool
    model: str | None = None
    version: str | None = None
    dimensions: int | None = None
    distance: str = "cosine"
    reason: str | None = None


class EngineReadinessResponse(BaseModel):
    status: str
    service: str = "gaia-agentic-engine"
    vision: HybridReadinessReport
    farm_data: FarmDataReadinessSchema
    embedder: EmbedderReadinessSchema
    providers: dict[str, bool]


class EngineCapabilitiesResponse(BaseModel):
    service: str = "gaia-agentic-engine"
    stateless: bool = True
    agents: list[str]
    agent_b_tools: list[str]
    supported_crops_count: int
    supported_classes_count: int
    supported_languages: list[str]
    supported_actions: list[str]


@router.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "gaia-agentic-engine",
        "model": "gaia-hybrid-qwen3-vl-2b-convnext",
    }


@router.get("/readiness", response_model=EngineReadinessResponse)
async def readiness(container: Container = Depends(get_container)) -> EngineReadinessResponse:
    vision_rep = container.vision_service.readiness()

    if container.farm_provider is None:
        farm_rep = FarmDataReadinessSchema(
            provider="none",
            telemetry_configured=False,
            semantic_configured=False,
            coverage_configured=False,
            connected=False,
            reason="farm_provider_disabled",
        )
    else:
        tel_ok, tel_r = container.farm_provider.is_telemetry_configured()
        sem_ok, sem_r = container.farm_provider.is_semantic_configured()
        cov_ok, cov_r = container.farm_provider.is_coverage_configured()
        conn_ok, conn_r = await container.farm_provider.check_connection()
        farm_rep = FarmDataReadinessSchema(
            provider=container.farm_provider.provider_name,
            telemetry_configured=tel_ok,
            semantic_configured=sem_ok,
            coverage_configured=cov_ok,
            connected=conn_ok,
            reason=conn_r or tel_r or sem_r or cov_r,
        )

    emb_cfg = container.embedding_config
    emb_ok, emb_reason, _ = validate_embedder_compatibility(container.embedder, emb_cfg)
    embedder_rep = EmbedderReadinessSchema(
        configured=emb_ok,
        model=emb_cfg.model,
        version=emb_cfg.version,
        dimensions=emb_cfg.dimensions,
        distance=emb_cfg.distance,
        reason=emb_reason,
    )

    dummy_ctx = AgentContext(request_id="readiness")
    tool_map = {t.name: t for t in container.registry.list_for_agent("agent_b")}
    providers: dict[str, bool] = {}
    for name in ("gemini_second_opinion", "web_search", "weather", "nearby_agri_shops", "translation"):
        t = tool_map.get(name)
        providers[name] = bool(t and t.is_available(dummy_ctx)[0])

    return EngineReadinessResponse(
        status="ready" if vision_rep.ready else "degraded",
        vision=vision_rep,
        farm_data=farm_rep,
        embedder=embedder_rep,
        providers=providers,
    )


@router.get("/capabilities", response_model=EngineCapabilitiesResponse)
def capabilities(container: Container = Depends(get_container)) -> EngineCapabilitiesResponse:
    tools = [t.name for t in container.registry.list_for_agent("agent_b")]
    return EngineCapabilitiesResponse(
        agents=["agent_b"],
        agent_b_tools=tools,
        supported_crops_count=len(list_crops()),
        supported_classes_count=len(MAHARASHTRA_CLASSES),
        supported_languages=["mr", "hi", "en", "ta", "kn"],
        supported_actions=[
            "diagnosis",
            "second_opinion",
            "farm_context",
            "research",
            "treatment_guidance",
            "weather",
            "nearby_shops",
            "news",
        ],
    )
