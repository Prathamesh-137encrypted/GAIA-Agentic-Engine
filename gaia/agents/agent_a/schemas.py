"""Validated Pydantic request & response schemas for GAIA Agent A (Farm Assistant)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from gaia.agents.agent_context import LanguageCode
from gaia.pipeline_b.schemas import TranslationStatus, TrustedBackendContext
from gaia.tools.base import SourceCitation, ToolTraceEntry

AgentAMode = Literal["query_my_farm", "open_ended"]
AgentAStatus = Literal["completed", "partial", "unavailable", "error"]


class ConversationTurn(BaseModel):
    """Stateless per-request recent turn supplied by Backend (never stored in Engine)."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)
    timestamp: str | None = Field(default=None, max_length=64)


class AgentAChatRequest(BaseModel):
    """JSON request contract for `POST /internal/v1/agent-a/chat`."""

    request_id: str = Field(min_length=1, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    agent: Literal["agent_a"] = "agent_a"
    mode: AgentAMode = "query_my_farm"
    language: LanguageCode = "en"
    message: str = Field(min_length=1, max_length=2000)
    trusted_context: TrustedBackendContext
    conversation_history: list[ConversationTurn] = Field(default_factory=list, max_length=20)
    allow_web_search: bool | None = None
    lookback_hours: int = Field(default=72, ge=1, le=720)
    crop_hint: str | None = Field(default=None, max_length=128)


class NumericalObservation(BaseModel):
    """Exact structured telemetry measurement extracted strictly from SQL tool output."""

    sensor_name: str
    mean_value: float | None = None
    min_value: float | None = None
    max_value: float | None = None
    stddev_value: float | None = None
    first_value: float | None = None
    last_value: float | None = None
    reading_count: int = 0
    unit: str | None = None
    quality_status: str = "unknown"
    window_start: str | None = None
    recorded_at: str | None = None
    value: float | None = None
    weighted_window_mean: float | None = None
    unweighted_window_mean: float | None = None
    raw_mean_value: float | None = None
    window_count: int | None = None
    aggregation_basis: str | None = None
    source: Literal["sql_telemetry"] = "sql_telemetry"


class AgentAChatResponse(BaseModel):
    """Structured stateless JSON response returned by `POST /internal/v1/agent-a/chat`."""

    request_id: str
    session_id: str | None = None
    agent_id: Literal["agent_a"] = "agent_a"
    status: AgentAStatus
    mode: AgentAMode
    language: LanguageCode = "en"

    # Grounded prose + explicit separation between measured facts and interpretation
    answer: str
    retrieved_measurements_summary: str = ""
    interpretation: str = ""
    key_findings: list[str] = Field(default_factory=list)
    relevant_numerical_observations: list[NumericalObservation] = Field(default_factory=list)
    sensor_coverage: dict[str, Any] | None = None

    sources: list[SourceCitation] = Field(default_factory=list)
    tools_invoked: list[str] = Field(default_factory=list)
    tools_skipped: list[str] = Field(default_factory=list)
    unavailable_integrations: list[str] = Field(default_factory=list)
    execution_trace: list[ToolTraceEntry] = Field(default_factory=list)
    text_generation_status: Literal["applied", "unavailable", "failed"] = "unavailable"
    translation_status: TranslationStatus = "not_requested"
    llm_provider: str | None = None
    llm_model: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    error_code: str | None = None
    warnings: list[str] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
