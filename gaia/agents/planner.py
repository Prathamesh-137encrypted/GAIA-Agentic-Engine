"""Deterministic policy-gated tool planner for Agent B."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from gaia.agents.agent_context import AgentContext
from gaia.services.vision_diagnosis import CanonicalVisualDiagnosis
from gaia.tools.base import ToolTraceEntry


@dataclass(frozen=True)
class PlannedToolCall:
    tool_name: str
    purpose_code: str
    args: dict[str, Any]


@dataclass
class ToolPlan:
    calls: list[PlannedToolCall] = field(default_factory=list)
    skipped_traces: list[ToolTraceEntry] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)


def _skipped_trace(tool_name: str, purpose_code: str, reason_code: str, error: str | None = None) -> ToolTraceEntry:
    now_iso = datetime.now(timezone.utc).isoformat()
    return ToolTraceEntry(
        tool_name=tool_name,
        purpose_code=purpose_code,
        status="skipped",
        reason_code=reason_code,
        started_at=now_iso,
        ended_at=now_iso,
        duration_ms=0.0,
        sanitized_error=error,
    )


class DeterministicToolPlanner:
    """Enforces Agent B routing policies in Python before invoking registered tools."""

    def __init__(self, *, conf_threshold: float = 0.70) -> None:
        self.conf_threshold = conf_threshold

    def build_plan(
        self,
        *,
        context: AgentContext,
        diagnosis: CanonicalVisualDiagnosis,
        normalized_image_bytes: bytes | None = None,
    ) -> ToolPlan:
        plan = ToolPlan()
        actions = set(context.requested_actions)
        question_lower = (context.user_question or "").lower()

        if not diagnosis.is_plant or diagnosis.terminal_hint == "not_plant":
            plan.notices.append("Non-plant image detected; agricultural tools skipped.")
            return plan

        if diagnosis.terminal_hint == "needs_retake" or not diagnosis.quality_metrics.is_acceptable:
            plan.notices.append(
                "Image quality failed pre-check; prioritizing recapture guidance and skipping external vision/remedy tools."
            )
            return plan

        # Reserve 1 call slot for treatment_verification if remedy research might run
        reserve_for_verifier = int(
            diagnosis.health_status in {"unhealthy", "uncertain"}
            and bool(actions.intersection({"treatment_guidance", "research"}) or "treat" in question_lower or "spray" in question_lower)
        )
        budget = max(0, context.max_tool_calls - reserve_for_verifier)

        # 1. Gemini Second Opinion (conditional on uncertainty/explicit request + consent)
        needs_second_opinion = (
            diagnosis.health_status == "uncertain"
            or diagnosis.is_confused
            or (diagnosis.confidence is not None and diagnosis.confidence < self.conf_threshold)
            or ("second_opinion" in actions)
        )
        if needs_second_opinion:
            if not context.allow_external_vision:
                plan.skipped_traces.append(
                    _skipped_trace("gemini_second_opinion", "uncertainty_review", "external_vision_disallowed")
                )
                plan.notices.append("External second opinion skipped by privacy setting.")
            elif normalized_image_bytes and len(plan.calls) < budget:
                plan.calls.append(
                    PlannedToolCall(
                        tool_name="gemini_second_opinion",
                        purpose_code="uncertainty_second_opinion",
                        args={
                            "image_b64": base64.b64encode(normalized_image_bytes).decode("ascii"),
                            "local_plant": diagnosis.plant,
                            "local_condition": diagnosis.condition,
                            "local_health_status": diagnosis.health_status,
                            "crop_hint": diagnosis.crop_hint_applied or context.crop_hint,
                            "raw_observations": diagnosis.raw_observations.model_dump(),
                        },
                    )
                )

        # 2. Farm Context (strictly requires verified farm authorization)
        wants_farm = ("farm_context" in actions) or (
            context.farm_authorized and diagnosis.health_status in {"unhealthy", "uncertain"}
        )
        if wants_farm:
            if not context.farm_authorized or not context.authorized_farm_id:
                plan.skipped_traces.append(
                    _skipped_trace("farm_context", "farm_history_context", "unauthorized_or_missing_farm")
                )
                if "farm_context" in actions or context.requested_farm_id:
                    plan.notices.append("Farm telemetry/history skipped: farm access is not authorized.")
            elif len(plan.calls) < budget:
                plan.calls.append(
                    PlannedToolCall(
                        tool_name="farm_context",
                        purpose_code="farm_history_and_sensors",
                        args={
                            "farm_id": context.authorized_farm_id,
                            "plot_id": context.authorized_plot_id,
                            "query": f"{diagnosis.plant} {diagnosis.condition} symptoms microclimate",
                            "lookback_hours": 72,
                        },
                    )
                )

        # 3. Weather (strictly uses registered farm GPS; NEVER substitutes mobile GPS)
        wants_weather = ("weather" in actions) or (
            "farm_context" in actions and context.registered_farm_location is not None
        )
        if wants_weather:
            if context.registered_farm_location is None:
                plan.skipped_traces.append(
                    _skipped_trace("weather", "farm_weather_context", "farm_location_not_configured")
                )
                if "weather" in actions:
                    plan.notices.append("Weather lookup skipped: registered farm coordinates are unavailable.")
            elif len(plan.calls) < budget:
                plan.calls.append(
                    PlannedToolCall(
                        tool_name="weather",
                        purpose_code="farm_weather_context",
                        args={
                            "latitude": context.registered_farm_location.latitude,
                            "longitude": context.registered_farm_location.longitude,
                            "horizon_hours": 48,
                        },
                    )
                )

        # 4. Research & Treatment (strictly skipped on healthy visual assessment)
        wants_guidance = bool(
            actions.intersection({"treatment_guidance", "research"})
            or any(w in question_lower for w in ("treat", "remedy", "control", "spray", "manage", "cure"))
        )
        if diagnosis.health_status == "healthy":
            if "treatment_guidance" in actions:
                plan.skipped_traces.append(
                    _skipped_trace("remedy_research", "healthy_guard", "healthy_crop_no_treatment_needed")
                )
        elif wants_guidance:
            if len(plan.calls) < budget:
                plan.calls.append(
                    PlannedToolCall(
                        tool_name="remedy_research",
                        purpose_code="disease_management_research",
                        args={
                            "crop": diagnosis.plant,
                            "condition": diagnosis.condition,
                            "health_status": diagnosis.health_status,
                            "differential": diagnosis.differential[:3],
                            "region": "Maharashtra, India",
                        },
                    )
                )
            if "research" in actions and len(plan.calls) < budget:
                plan.calls.append(
                    PlannedToolCall(
                        tool_name="web_search",
                        purpose_code="supporting_agri_literature",
                        args={
                            "query": f"{diagnosis.plant} {diagnosis.condition} ICAR extension advisory",
                            "max_results": 4,
                            "prefer_indian_agri": True,
                        },
                    )
                )

        # 5. Optional news search ONLY when explicitly requested
        if "news" in actions and len(plan.calls) < budget:
            plan.calls.append(
                PlannedToolCall(
                    tool_name="web_search",
                    purpose_code="requested_agri_news",
                    args={
                        "query": f"{diagnosis.plant} {diagnosis.condition} Maharashtra agriculture advisory latest",
                        "max_results": 3,
                        "prefer_indian_agri": True,
                    },
                )
            )

        # 6. Nearby Agricultural Shops (strictly mobile GPS, only when explicitly requested)
        wants_shops = ("nearby_shops" in actions) or any(
            w in question_lower for w in ("shop", "dealer", "store", "kvk near", "buy")
        )
        if wants_shops:
            if context.mobile_location is None:
                plan.skipped_traces.append(
                    _skipped_trace("nearby_agri_shops", "dealer_discovery", "location_not_provided")
                )
                plan.notices.append("Nearby agricultural shops skipped: mobile GPS location was not provided.")
            elif len(plan.calls) < budget:
                plan.calls.append(
                    PlannedToolCall(
                        tool_name="nearby_agri_shops",
                        purpose_code="dealer_discovery",
                        args={
                            "latitude": context.mobile_location.latitude,
                            "longitude": context.mobile_location.longitude,
                            "radius_m": 10000,
                        },
                    )
                )

        return plan
