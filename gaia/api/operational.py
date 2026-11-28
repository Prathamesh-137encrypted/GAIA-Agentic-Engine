"""Operational health, readiness, and capabilities endpoints for the Agentic Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.api.auth import get_container
from gaia.container import Container
from gaia.providers.embedder import validate_embedder_compatibility
from gaia.providers.llm_router import FallbackTextLLMProvider
from gaia.providers.text_llm import validate_text_llm_provider
from gaia.services.vision_diagnosis import HybridReadinessReport
from gaia_vlm.maharashtra_schema import MAHARASHTRA_CLASSES, list_crops

router = APIRouter(tags=["Operational"])


class TextLLMReadinessSchema(BaseModel):
    configured: bool
    available: bool = False
    degraded: bool = False
    routing_mode: str = "none"
    provider: str = "none"
    model: str | None = None
    reason: str | None = None
    primary_configured: bool = False
    primary_available: bool = False
    primary_provider: str = "none"
    primary_model: str | None = None
    fallback_configured: bool = False
    fallback_available: bool = False
    fallback_enabled: bool = False
    fallback_provider: str = "none"
    fallback_model: str | None = None
    gemini_key_present: bool = False
    allow_cloud_farm_context: bool = False
    last_used_provider: str | None = None
    last_used_model: str | None = None
    last_fallback_used: bool = False
    last_fallback_reason: str | None = None


class FarmDataReadinessSchema(BaseModel):
    provider: str
    telemetry_configured: bool
    raw_telemetry_configured: bool = False
    precomputed_windows_configured: bool = False
    semantic_configured: bool
    lexical_configured: bool = False
    semantic_search_ready: bool = False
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
    llm_prov = container.text_llm_provider
    if isinstance(llm_prov, FallbackTextLLMProvider):
        snap = await llm_prov.probe_status()
        text_ok = bool(snap["operational"])
        text_rep = TextLLMReadinessSchema(
            configured=bool(snap["configured"]),
            available=bool(snap["operational"]),
            degraded=bool(snap["degraded"]),
            routing_mode=str(snap["routing_mode"]),
            provider=str(snap["provider"]),
            model=snap["model"],
            reason=snap["reason"],
            primary_configured=bool(snap["primary_configured"]),
            primary_available=bool(snap["primary_available"]),
            primary_provider=str(snap["primary_provider"]),
            primary_model=snap["primary_model"],
            fallback_configured=bool(snap["fallback_configured"]),
            fallback_available=bool(snap["fallback_available"]),
            fallback_enabled=bool(snap["fallback_enabled"]),
            fallback_provider=str(snap["fallback_provider"]),
            fallback_model=snap["fallback_model"],
            gemini_key_present=bool(snap["gemini_key_present"]),
            allow_cloud_farm_context=bool(snap["allow_cloud_farm_context"]),
            last_used_provider=snap["last_used_provider"],
            last_used_model=snap["last_used_model"],
            last_fallback_used=bool(snap["last_fallback_used"]),
            last_fallback_reason=snap["last_fallback_reason"],
        )
    else:
        cfg_ok, text_prov, text_model, text_reason = validate_text_llm_provider(llm_prov)
        avail_ok, avail_reason = (await llm_prov.probe_health()) if (llm_prov is not None and cfg_ok) else (False, text_reason)
        text_ok = bool(cfg_ok and avail_ok)
        gem_key = bool(getattr(llm_prov, "key_present", lambda: False)()) if llm_prov is not None else False
        text_rep = TextLLMReadinessSchema(
            configured=cfg_ok,
            available=text_ok,
            degraded=False,
            routing_mode="single" if cfg_ok else "none",
            provider=text_prov,
            model=text_model,
            reason=avail_reason or text_reason,
            primary_configured=cfg_ok,
            primary_available=text_ok,
            primary_provider=text_prov,
            primary_model=text_model,
            gemini_key_present=gem_key,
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

    if container.farm_provider is None:
        lex_ok = False
        farm_rep = FarmDataReadinessSchema(
            provider="none",
            telemetry_configured=False,
            raw_telemetry_configured=False,
            precomputed_windows_configured=False,
            semantic_configured=False,
            lexical_configured=False,
            semantic_search_ready=False,
            coverage_configured=False,
            connected=False,
            reason="farm_provider_disabled",
        )
    else:
        tel_ok, tel_r = container.farm_provider.is_telemetry_configured()
        raw_ok, _ = container.farm_provider.is_raw_telemetry_configured()
        win_ok, _ = container.farm_provider.is_windows_configured()
        sem_ok, sem_r = container.farm_provider.is_semantic_configured()
        lex_ok, _ = container.farm_provider.is_lexical_configured()
        cov_ok, cov_r = container.farm_provider.is_coverage_configured()
        conn_ok, conn_r = await container.farm_provider.check_connection()
        farm_rep = FarmDataReadinessSchema(
            provider=container.farm_provider.provider_name,
            telemetry_configured=tel_ok,
            raw_telemetry_configured=raw_ok,
            precomputed_windows_configured=win_ok,
            semantic_configured=sem_ok,
            lexical_configured=lex_ok,
            semantic_search_ready=bool(conn_ok and sem_ok and emb_ok),
            coverage_configured=cov_ok,
            connected=conn_ok,
            reason=conn_r or tel_r or sem_r or cov_r,
        )

    dummy_ctx = AgentContext(request_id="readiness")
    tool_map = {t.name: t for t in container.registry.list_for_agent("agent_b")}
    providers: dict[str, bool] = {}
    for name in ("gemini_second_opinion", "web_search", "weather", "nearby_agri_shops", "translation"):
        t = tool_map.get(name)
        providers[name] = bool(t and t.is_available(dummy_ctx)[0])
    providers["lexical_search"] = lex_ok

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
async def capabilities(container: Container = Depends(get_container)) -> EngineCapabilitiesResponse:
    b_tools = [t.name for t in container.registry.list_for_agent("agent_b")]
    a_tools = [t.name for t in container.registry.list_for_agent("agent_a")]
    a_ready = await container.agent_a.check_operational()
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
