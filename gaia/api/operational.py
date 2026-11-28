"""Operational health, readiness, and capabilities endpoints for the Agentic Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.api.auth import get_container
from gaia.container import Container
from gaia.providers.embedder import validate_embedder_compatibility
from gaia.providers.text_llm import validate_text_llm_provider
from gaia.services.vision_diagnosis import HybridReadinessReport
from gaia_vlm.maharashtra_schema import MAHARASHTRA_CLASSES, list_crops

router = APIRouter(tags=["Operational"])


class TextLLMReadinessSchema(BaseModel):
    configured: bool
    provider: str = "none"
    model: str | None = None
    reason: str | None = None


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
    agents: dict[str, bool] = Field(default_factory=dict)
    vision: HybridReadinessReport
    text_llm: TextLLMReadinessSchema
    farm_data: FarmDataReadinessSchema
    embedder: EmbedderReadinessSchema
    providers: dict[str, bool]


class EngineCapabilitiesResponse(BaseModel):
    service: str = "gaia-agentic-engine"
    stateless: bool = True
    agents: list[str]
    agent_a_operational: bool = False
    agent_b_tools: list[str]
    agent_a_tools: list[str] = Field(default_factory=list)
    agent_a_modes: list[str] = Field(default_factory=lambda: ["query_my_farm", "open_ended"])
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
    text_ok, text_prov, text_model, text_reason = validate_text_llm_provider(container.text_llm_provider)
    text_rep = TextLLMReadinessSchema(
        configured=text_ok,
        provider=text_prov,
        model=text_model,
        reason=text_reason,
    )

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

    overall_status = "ready" if vision_rep.ready else ("degraded" if text_ok else "unavailable")
    return EngineReadinessResponse(
        status=overall_status,
        agents={"agent_b": vision_rep.ready, "agent_a": text_ok},
        vision=vision_rep,
        text_llm=text_rep,
        farm_data=farm_rep,
        embedder=embedder_rep,
        providers=providers,
    )


@router.get("/capabilities", response_model=EngineCapabilitiesResponse)
def capabilities(container: Container = Depends(get_container)) -> EngineCapabilitiesResponse:
    b_tools = [t.name for t in container.registry.list_for_agent("agent_b")]
    a_tools = [t.name for t in container.registry.list_for_agent("agent_a")]
    a_ready = container.agent_a.is_operational()
    agents = ["agent_b", "agent_a"] if a_ready else ["agent_b"]
    return EngineCapabilitiesResponse(
        agents=agents,
        agent_a_operational=a_ready,
        agent_b_tools=b_tools,
        agent_a_tools=a_tools,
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
