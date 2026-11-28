"""Bounded LLM-assisted + deterministically gated planner for GAIA Agent A."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from gaia.agents.agent_a.context import AgentAContext
from gaia.agents.agent_a.prompts.system import AGENT_A_PLANNER_SYSTEM_PROMPT
from gaia.providers.text_llm import TextLLMProvider, TextMessage
from gaia.tools.base import ToolTraceEntry, sanitize_text
from gaia.tools.farm.telemetry_query import ALLOWLISTED_SENSORS
from gaia.tools.registry import AGENT_A_ALLOWLIST

_AGENT_A_ALLOW_SET = frozenset(AGENT_A_ALLOWLIST)

_OWN_FARM_CUE_RE = re.compile(
    r"\b(?:my farm|our farm|my plot|our plot|my field|my crop|my soil|my sensor|my sensors|rover|given my|based on my)\b",
    flags=re.IGNORECASE,
)
_EXPLICIT_RESEARCH_RE = re.compile(
    r"\b(?:research|web search|search web|look up online|icar|kvk advisory|latest study|publication|guidelines?)\b",
    flags=re.IGNORECASE,
)
_REMEDY_OR_DISEASE_RE = re.compile(
    r"\b(?:treat|treatment|remedy|spray|fungicide|pesticide|control|prevent|prevention|manage|blight|wilt|rot|rust|pest|disease)\b",
    flags=re.IGNORECASE,
)
_SEMANTIC_CUE_RE = re.compile(
    r"\b(?:note|notes|log|logs|observation|observations|scout|scouting|digest|summary|history|recorded|previously|incident)\b",
    flags=re.IGNORECASE,
)
_SQL_CUE_RE = re.compile(
    r"\b(?:average|avg|mean|min|minimum|max|maximum|lowest|highest|peak|trend|value|reading|readings|measurement|moisture|humidity|temperature|mq2|mq-2|mq5|mq-5|mq6|mq-6|distance|ultrasonic|battery|voltage)\b",
    flags=re.IGNORECASE,
)
_COVERAGE_CUE_RE = re.compile(
    r"\b(?:offline|online|coverage|missing reading|missing data|uptime|connectivity|disabled sensor|device status|working)\b",
    flags=re.IGNORECASE,
)
_WEATHER_CUE_RE = re.compile(
    r"\b(?:weather|forecast|rain tomorrow|upcoming rain|wind|monsoon)\b",
    flags=re.IGNORECASE,
)


class PlannerProposal(BaseModel):
    """Structured tool routing proposal validated in Python before deterministic gates."""

    needs_sql: bool = False
    needs_semantic: bool = False
    needs_coverage: bool = False
    needs_weather: bool = False
    needs_web_search: bool = False
    needs_remedy_research: bool = False
    sensors: list[str] = Field(default_factory=list)
    aggregate: Literal[
        "raw", "avg", "mean", "min", "max", "stddev", "count", "first", "last", "summary"
    ] = "summary"
    lookback_hours: int = Field(default=72, ge=1, le=720)
    crop: str | None = None
    condition: str | None = None
    semantic_query: str | None = None
    search_query: str | None = None


@dataclass(frozen=True)
class PlannedAgentACall:
    tool_name: str
    purpose_code: str
    args: dict[str, Any]


@dataclass
class AgentAPlan:
    calls: list[PlannedAgentACall] = field(default_factory=list)
    skipped_traces: list[ToolTraceEntry] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    proposal: PlannerProposal | None = None
    planner_source: Literal["llm_plus_gates", "deterministic_fallback"] = "deterministic_fallback"


def _skipped_trace(tool_name: str, purpose_code: str, reason_code: str, err: str | None = None) -> ToolTraceEntry:
    now_iso = datetime.now(timezone.utc).isoformat()
    return ToolTraceEntry(
        tool_name=tool_name,
        purpose_code=purpose_code,
        status="skipped",
        reason_code=reason_code,
        started_at=now_iso,
        ended_at=now_iso,
        duration_ms=0.0,
        sanitized_error=sanitize_text(err) if err else None,
    )


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Planner output did not contain a valid JSON object.")


def _infer_sensors(message: str) -> list[str]:
    low = message.lower()
    picked: list[str] = []
    mapping = (
        (("soil moisture", "moisture", "soil"), "soil_moisture"),
        (("soil adc", "soil raw"), "soil_moisture_adc"),
        (("air temperature", "temperature", "temp", "heat", "dht11"), "temperature"),
        (("humidity", "rh"), "humidity"),
        (("mq2", "mq-2", "smoke"), "mq2"),
        (("mq5", "mq-5", "methane", "natural gas", "biogas"), "mq5"),
        (("mq6", "mq-6", "lpg", "butane", "propane"), "mq6"),
        (("distance", "ultrasonic", "obstacle"), "distance_cm"),
        (("battery", "voltage"), "battery_v"),
    )
    for cues, sensor in mapping:
        if any(c in low for c in cues):
            picked.append(sensor)
    return list(dict.fromkeys(picked)) or ["temperature", "humidity", "soil_moisture", "mq5", "mq6"]


def _infer_lookback(message: str, default_hours: int) -> int:
    low = message.lower()
    if "yesterday" in low or "24 hour" in low or "last day" in low:
        return 24
    if "7 day" in low or "last week" in low or "past week" in low:
        return 168
    if "30 day" in low or "last month" in low:
        return 720
    return max(1, min(int(default_hours), 720))


def _infer_aggregate(message: str) -> str:
    low = message.lower()
    if any(w in low for w in ("average", "mean", "avg")):
        return "avg"
    if any(w in low for w in ("minimum", "min ", "lowest")):
        return "min"
    if any(w in low for w in ("maximum", "max ", "highest", "peak")):
        return "max"
    if "raw" in low:
        return "raw"
    return "summary"


def _heuristic_proposal(ctx: AgentAContext) -> PlannerProposal:
    msg = ctx.message
    sensors = _infer_sensors(msg)
    lookback = _infer_lookback(msg, ctx.lookback_hours)
    aggregate = _infer_aggregate(msg)

    has_sql = bool(_SQL_CUE_RE.search(msg))
    has_sem = bool(_SEMANTIC_CUE_RE.search(msg))
    has_cov = bool(_COVERAGE_CUE_RE.search(msg))
    has_weather = bool(_WEATHER_CUE_RE.search(msg))
    has_research = bool(_EXPLICIT_RESEARCH_RE.search(msg))
    has_remedy = bool(_REMEDY_OR_DISEASE_RE.search(msg))
    has_own_farm = bool(_OWN_FARM_CUE_RE.search(msg))

    if ctx.mode == "query_my_farm":
        # Default query_my_farm toward combined SQL + semantic unless strictly clear
        if not (has_sql or has_sem or has_cov or has_weather):
            has_sql = True
            has_sem = True
        return PlannerProposal(
            needs_sql=has_sql,
            needs_semantic=has_sem,
            needs_coverage=has_cov,
            needs_weather=has_weather,
            needs_web_search=has_research,
            needs_remedy_research=(has_remedy and has_research),
            sensors=sensors,
            aggregate=aggregate,  # type: ignore[arg-type]
            lookback_hours=lookback,
            crop=ctx.crop_hint,
            condition=None,
            semantic_query=msg[:280],
            search_query=msg[:220],
        )

    # open_ended mode
    return PlannerProposal(
        needs_sql=(has_own_farm and has_sql) or (has_own_farm and not has_sem),
        needs_semantic=(has_own_farm and has_sem),
        needs_coverage=(has_own_farm and has_cov),
        needs_weather=has_weather,
        needs_web_search=True,
        needs_remedy_research=has_remedy,
        sensors=sensors,
        aggregate=aggregate,  # type: ignore[arg-type]
        lookback_hours=lookback,
        crop=ctx.crop_hint,
        condition=None,
        semantic_query=msg[:280],
        search_query=msg[:220],
    )


class AgentAPlanner:
    """Plans non-recursive tool calls for Agent A using bounded LLM planning + Python safety gates."""

    def __init__(self, *, text_llm: TextLLMProvider | None = None) -> None:
        self._text_llm = text_llm

    async def build_plan(self, ctx: AgentAContext) -> AgentAPlan:
        llm_used = False
        proposal: PlannerProposal | None = None
        notices: list[str] = []

        if self._text_llm is not None and self._text_llm.is_configured()[0]:
            try:
                prompt_payload = {
                    "mode": ctx.mode,
                    "message": ctx.message,
                    "crop_hint": ctx.crop_hint,
                    "lookback_hours": ctx.lookback_hours,
                    "farm_authorized": ctx.tool_context.farm_authorized,
                    "has_registered_farm_location": ctx.tool_context.registered_farm_location is not None,
                    "history_turns": [
                        {"role": t.role, "content": t.content[:300]} for t in ctx.conversation_history[-4:]
                    ],
                }
                resp = await self._text_llm.generate_text(
                    system_prompt=AGENT_A_PLANNER_SYSTEM_PROMPT,
                    messages=[TextMessage(role="user", content=json.dumps(prompt_payload))],
                    response_format="json",
                    max_tokens=320,
                    temperature=0.0,
                )
                raw_dict = _extract_json_dict(resp.text)
                if isinstance(raw_dict.get("sensors"), list):
                    raw_dict["sensors"] = [s for s in raw_dict["sensors"] if s in ALLOWLISTED_SENSORS]
                proposal = PlannerProposal.model_validate(raw_dict)
                llm_used = True
            except (Exception, ValidationError) as exc:
                notices.append(
                    f"LLM planner fallback used ({sanitize_text(type(exc).__name__, max_len=80)})."
                )

        if proposal is None:
            proposal = _heuristic_proposal(ctx)

        return self._apply_deterministic_gates(
            ctx=ctx,
            proposal=proposal,
            llm_used=llm_used,
            notices=notices,
        )

    def _apply_deterministic_gates(
        self,
        *,
        ctx: AgentAContext,
        proposal: PlannerProposal,
        llm_used: bool,
        notices: list[str],
    ) -> AgentAPlan:
        plan = AgentAPlan(
            proposal=proposal,
            planner_source="llm_plus_gates" if llm_used else "deterministic_fallback",
            notices=list(notices),
        )
        tctx = ctx.tool_context
        now_dt = datetime.now(timezone.utc)
        hours = max(1, min(int(proposal.lookback_hours or ctx.lookback_hours), 720))
        start_dt = now_dt - timedelta(hours=hours)
        sensors = [s for s in proposal.sensors if s in ALLOWLISTED_SENSORS] or _infer_sensors(ctx.message)
        sem_query = (proposal.semantic_query or ctx.message).strip()[:280]
        web_query = (proposal.search_query or ctx.message).strip()[:220]

        explicit_research = bool(_EXPLICIT_RESEARCH_RE.search(ctx.message))
        own_farm_requested = bool(_OWN_FARM_CUE_RE.search(ctx.message))

        wants_farm_sql = proposal.needs_sql
        wants_farm_sem = proposal.needs_semantic
        wants_farm_cov = proposal.needs_coverage

        if ctx.mode == "query_my_farm":
            if not (wants_farm_sql or wants_farm_sem or wants_farm_cov or proposal.needs_weather):
                wants_farm_sql = True
                wants_farm_sem = True
        else:
            # In open_ended mode, farm retrieval runs ONLY if the user asks using own-farm conditions
            if not own_farm_requested:
                wants_farm_sql = False
                wants_farm_sem = False
                wants_farm_cov = False
            elif not (wants_farm_sql or wants_farm_sem or wants_farm_cov):
                wants_farm_sql = True
                wants_farm_sem = True

        # Reserve 1 call slot for treatment_verification if remedy_research runs
        wants_web = False
        wants_remedy = False
        if ctx.mode == "open_ended":
            wants_remedy = bool(proposal.needs_remedy_research)
            wants_web = bool(proposal.needs_web_search or not wants_remedy)
        else:
            # query_my_farm: never invoke external search automatically for ordinary farm queries
            if explicit_research or (proposal.needs_web_search and ctx.allow_web_search is True):
                wants_web = True
                wants_remedy = bool(proposal.needs_remedy_research)
            elif proposal.needs_web_search:
                plan.skipped_traces.append(
                    _skipped_trace("web_search", "query_my_farm_focus", "web_search_not_needed_for_farm_query")
                )

        if ctx.allow_web_search is False and (wants_web or wants_remedy):
            if wants_web:
                plan.skipped_traces.append(
                    _skipped_trace("web_search", "policy_guard", "web_search_disallowed_by_policy")
                )
            if wants_remedy:
                plan.skipped_traces.append(
                    _skipped_trace("remedy_research", "policy_guard", "web_search_disallowed_by_policy")
                )
            wants_web = False
            wants_remedy = False

        reserve_verifier = 1 if wants_remedy else 0
        budget = max(0, tctx.max_tool_calls - reserve_verifier)

        def _append(tool_name: str, purpose_code: str, args: dict[str, Any]) -> None:
            if tool_name not in _AGENT_A_ALLOW_SET:
                plan.skipped_traces.append(
                    _skipped_trace(tool_name, "allowlist_guard", "tool_not_allowlisted")
                )
                return
            if len(plan.calls) >= budget:
                plan.skipped_traces.append(
                    _skipped_trace(tool_name, "budget_guard", "max_tool_calls_reached")
                )
                return
            plan.calls.append(PlannedAgentACall(tool_name=tool_name, purpose_code=purpose_code, args=args))

        # 1. Authorized Farm Data Scheduling
        wants_any_farm = wants_farm_sql or wants_farm_sem or wants_farm_cov
        if wants_any_farm:
            if not tctx.farm_authorized or not tctx.authorized_farm_id:
                denied_tool = (
                    "farm_context"
                    if (wants_farm_sql and wants_farm_sem)
                    else (
                        "farm_telemetry_query"
                        if wants_farm_sql
                        else ("farm_semantic_search" if wants_farm_sem else "farm_coverage")
                    )
                )
                plan.skipped_traces.append(
                    _skipped_trace(denied_tool, "farm_auth_guard", "unauthorized_or_missing_farm")
                )
                plan.notices.append("Farm telemetry and knowledge lookup skipped: farm access is not authorized.")
            else:
                if wants_farm_sql and wants_farm_sem:
                    _append(
                        "farm_context",
                        "combined_farm_context",
                        {
                            "farm_id": tctx.authorized_farm_id,
                            "plot_id": tctx.authorized_plot_id,
                            "query": sem_query if len(sem_query) >= 2 else "farm observations",
                            "lookback_hours": hours,
                            "sensor_names": sensors,
                        },
                    )
                else:
                    if wants_farm_sql:
                        _append(
                            "farm_telemetry_query",
                            "sql_farm_telemetry",
                            {
                                "farm_id": tctx.authorized_farm_id,
                                "plot_id": tctx.authorized_plot_id,
                                "sensor_names": sensors,
                                "start_time": start_dt,
                                "end_time": now_dt,
                                "aggregate": proposal.aggregate,
                            },
                        )
                    if wants_farm_cov:
                        _append(
                            "farm_coverage",
                            "farm_sensor_coverage",
                            {
                                "farm_id": tctx.authorized_farm_id,
                                "plot_id": tctx.authorized_plot_id,
                                "device_id": tctx.authorized_device_id,
                                "start_time": start_dt,
                                "end_time": now_dt,
                            },
                        )
                    if wants_farm_sem:
                        _append(
                            "farm_semantic_search",
                            "farm_semantic_retrieval",
                            {
                                "farm_id": tctx.authorized_farm_id,
                                "plot_id": tctx.authorized_plot_id,
                                "query": sem_query if len(sem_query) >= 2 else "farm notes",
                                "top_k": 5,
                            },
                        )

        # 2. Farm-Anchored Weather Check (strictly uses registered_farm_location)
        if proposal.needs_weather:
            if tctx.registered_farm_location is None:
                plan.skipped_traces.append(
                    _skipped_trace("weather", "farm_weather_context", "farm_location_not_configured")
                )
                plan.notices.append("Weather lookup skipped: registered farm coordinates are unavailable.")
            else:
                _append(
                    "weather",
                    "farm_weather_context",
                    {
                        "latitude": tctx.registered_farm_location.latitude,
                        "longitude": tctx.registered_farm_location.longitude,
                        "horizon_hours": 48,
                    },
                )

        # 3. External Research & Remedy Research
        if wants_remedy:
            crop_name = (proposal.crop or ctx.crop_hint or "Crop").strip()
            cond_name = (proposal.condition or ctx.message[:80]).strip()
            _append(
                "remedy_research",
                "agronomy_remedy_research",
                {
                    "crop": crop_name,
                    "condition": cond_name,
                    "health_status": "unhealthy",
                    "region": "Maharashtra, India",
                    "max_results": 4,
                },
            )
        if wants_web:
            _append(
                "web_search",
                "external_agri_research",
                {
                    "query": web_query if len(web_query) >= 3 else f"{ctx.crop_hint or 'crop'} agronomy advice",
                    "max_results": 4,
                    "prefer_indian_agri": True,
                },
            )

        return plan
