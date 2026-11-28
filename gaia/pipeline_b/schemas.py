"""Validated Pydantic contracts for the pure stateless Agentic Engine internal API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from gaia.agents.agent_context import GeoPoint, LanguageCode, RequestedAction
from gaia.services.vision_diagnosis import (
    CanonicalVisualDiagnosis,
    RawObservationsSchema,
    TopCandidateSchema,
)
from gaia.tools.base import SourceCitation, ToolTraceEntry

AgentStage = Literal[
    "received",
    "validating_image",
    "local_visual_diagnosis",
    "checking_uncertainty",
    "planning_tools",
    "executing_tools",
    "assembling_response",
    "translating",
    "completed",
    "not_plant",
    "needs_retake",
    "partial",
    "failed",
]

ExecutionStatus = Literal["completed", "not_plant", "needs_retake", "partial", "failed"]
TranslationStatus = Literal["not_requested", "applied", "unavailable", "failed"]


class TrustedBackendContext(BaseModel):
    """Authorization and farm references asserted by the authenticated GAIA Backend."""

    user_id: str = Field(min_length=1, max_length=128)
    farm_id: str | None = Field(default=None, max_length=128)
    plot_id: str | None = Field(default=None, max_length=128)
    device_id: str | None = Field(default=None, max_length=128)
    farm_authorized: bool = False
    registered_farm_location: GeoPoint | None = None


class InternalDiagnosisMetadata(BaseModel):
    """Multipart `metadata` JSON payload sent by GAIA Backend to `/internal/v1/agent-b/diagnose`."""

    request_id: str = Field(min_length=1, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    trusted_context: TrustedBackendContext
    crop_name: str | None = Field(default=None, max_length=128)
    language: LanguageCode = "en"
    user_question: str | None = Field(default=None, max_length=1000)
    requested_actions: list[RequestedAction] = Field(default_factory=lambda: ["diagnosis"])
    mobile_location: GeoPoint | None = None
    allow_external_vision: bool = True


class FeatureAvailability(BaseModel):
    second_opinion: bool = False
    farm_context: bool = False
    weather: bool = False
    nearby_shops: bool = False
    research: bool = False
    translation: bool = False


class LocalizedOverview(BaseModel):
    """Compact presentation block returned alongside immutable canonical diagnosis."""

    language: LanguageCode = "en"
    plant: str
    health_status: Literal["healthy", "unhealthy", "uncertain"]
    condition: str
    possible_diagnosis: str = ""
    confidence: float | None = None
    score_type: Literal["model_score"] = "model_score"
    confidence_caveat: str
    image_quality: str
    summary: str
    treatment_highlights: list[str] = Field(default_factory=list)
    top_candidates: list[TopCandidateSchema] = Field(default_factory=list)
    recommended_capture: list[str] = Field(default_factory=list)
    features: FeatureAvailability = Field(default_factory=FeatureAvailability)


class ToolExecutionSummary(BaseModel):
    total_calls: int = 0
    succeeded: list[str] = Field(default_factory=list)
    unavailable: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    empty: list[str] = Field(default_factory=list)
    failed: list[str] = Field(default_factory=list)


class AgentBExecutionResponse(BaseModel):
    """Complete stateless JSON response returned from the Agentic Engine to the GAIA Backend."""

    request_id: str
    session_id: str | None = None
    agent_id: Literal["agent_b"] = "agent_b"
    status: ExecutionStatus
    stage: AgentStage
    language: LanguageCode = "en"
    image_sha256: str
    hybrid_mode: Literal["hybrid", "vlm_only_degraded"]
    classifier_available: bool

    # Immutable local ConvNeXt + Qwen diagnosis (never mutated by Gemini or translation)
    canonical_diagnosis: CanonicalVisualDiagnosis
    overview: LocalizedOverview
    visual_observations: RawObservationsSchema
    evidence: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    differential: list[str] = Field(default_factory=list)

    # Optional enrichment sections
    gemini_second_opinion: dict[str, Any] | None = None
    farm_context: dict[str, Any] | None = None
    weather: dict[str, Any] | None = None
    remedy_research: dict[str, Any] | None = None
    treatment_verification: dict[str, Any] | None = None
    web_search: dict[str, Any] | None = None
    nearby_shops: dict[str, Any] | None = None

    sources: list[SourceCitation] = Field(default_factory=list)
    tool_summary: ToolExecutionSummary = Field(default_factory=ToolExecutionSummary)
    tool_trace: list[ToolTraceEntry] = Field(default_factory=list)
    translation_status: TranslationStatus = "not_requested"
    warnings: list[str] = Field(default_factory=list)
    unavailable_tools: list[str] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
