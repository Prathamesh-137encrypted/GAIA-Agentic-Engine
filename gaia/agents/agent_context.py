"""Stateless execution context passed from trusted GAIA Backend requests into Agent B & shared tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from gaia.pipeline_b.schemas import InternalDiagnosisMetadata

LanguageCode = Literal["mr", "hi", "en", "ta", "kn"]

RequestedAction = Literal[
    "diagnosis",
    "second_opinion",
    "farm_context",
    "research",
    "treatment_guidance",
    "weather",
    "nearby_shops",
    "news",
]


class GeoPoint(BaseModel):
    """Validated WGS84 coordinate pair (kept strictly separate between mobile and farm)."""

    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    accuracy_m: float | None = Field(default=None, ge=0.0)


@dataclass(frozen=True)
class AgentContext:
    """Trusted execution context scoping all agent and farm tool invocations."""

    request_id: str
    diagnosis_id: str = ""
    session_id: str | None = None
    user_id: str | None = None
    requested_farm_id: str | None = None
    authorized_farm_id: str | None = None
    authorized_plot_id: str | None = None
    authorized_device_id: str | None = None
    farm_authorized: bool = False
    language: LanguageCode = "en"
    crop_hint: str | None = None
    user_question: str | None = None
    requested_actions: tuple[RequestedAction, ...] = ("diagnosis",)
    mobile_location: GeoPoint | None = None
    registered_farm_location: GeoPoint | None = None
    allow_external_vision: bool = True
    max_tool_calls: int = 10
    max_search_rounds: int = 2
    per_tool_timeout_sec: float = 10.0

    @classmethod
    def from_internal_request(
        cls,
        metadata: InternalDiagnosisMetadata,
        *,
        max_tool_calls: int = 10,
        max_search_rounds: int = 2,
        per_tool_timeout_sec: float = 10.0,
    ) -> AgentContext:
        """Build AgentContext strictly from Backend-authenticated trusted_context."""
        tc = metadata.trusted_context
        is_auth = bool(tc.farm_authorized and tc.farm_id)
        return cls(
            request_id=metadata.request_id,
            diagnosis_id=metadata.request_id,
            session_id=metadata.session_id,
            user_id=tc.user_id,
            requested_farm_id=tc.farm_id,
            authorized_farm_id=tc.farm_id if is_auth else None,
            authorized_plot_id=tc.plot_id if is_auth else None,
            authorized_device_id=tc.device_id if is_auth else None,
            farm_authorized=is_auth,
            language=metadata.language,
            crop_hint=metadata.crop_name,
            user_question=metadata.user_question,
            requested_actions=tuple(dict.fromkeys(metadata.requested_actions or ["diagnosis"])),
            mobile_location=metadata.mobile_location,
            registered_farm_location=tc.registered_farm_location if is_auth else None,
            allow_external_vision=metadata.allow_external_vision,
            max_tool_calls=max_tool_calls,
            max_search_rounds=max_search_rounds,
            per_tool_timeout_sec=per_tool_timeout_sec,
        )
