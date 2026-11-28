"""Stateless Agent A (Farm Assistant) orchestrator for GAIA Agentic Engine."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from gaia.agents.agent_a.context import AgentAContext
from gaia.agents.agent_a.planner import (
    _COVERAGE_CUE_RE,
    _EXPLICIT_RESEARCH_RE,
    _OWN_FARM_CUE_RE,
    _SEMANTIC_CUE_RE,
    _SQL_CUE_RE,
    AgentAPlan,
    AgentAPlanner,
    _extract_json_dict,
    _heuristic_proposal,
    _skipped_trace,
)
from gaia.agents.agent_a.prompts.system import (
    AGENT_A_SYNTHESIS_SYSTEM_PROMPT,
    AGENT_A_TOOL_SYSTEM_PROMPT,
)
from gaia.agents.agent_a.schemas import (
    AgentAChatResponse,
    AgentAStatus,
    NumericalObservation,
)
from gaia.pipeline_b.schemas import TranslationStatus
from gaia.providers.text_llm import (
    TextLLMProvider,
    TextLLMProviderError,
    TextMessage,
    ToolCallRequest,
    ToolDefinition,
    strip_reasoning_tokens,
)
from gaia.tools.base import SourceCitation, ToolResult, ToolTraceEntry, sanitize_text
from gaia.tools.registry import AGENT_A_ALLOWLIST, ToolRegistry

_PRIMARY_DATA_TOOLS = frozenset(
    {
        "farm_telemetry_query",
        "farm_semantic_search",
        "farm_coverage",
        "farm_context",
        "web_search",
        "remedy_research",
        "weather",
    }
)
_FARM_TOOLS = frozenset(
    {
        "farm_telemetry_query",
        "farm_semantic_search",
        "farm_coverage",
        "farm_context",
    }
)
_AGENT_A_ALLOW_SET = frozenset(AGENT_A_ALLOWLIST)
_LLM_SKIPPED_TOOLS = frozenset({"translation", "treatment_verification"})


def _dedupe_sources(results: list[ToolResult]) -> list[SourceCitation]:
    seen: set[str] = set()
    merged: list[SourceCitation] = []
    for res in results:
        for src in res.sources:
            key = src.url or f"{src.source_type}:{src.source_id}"
            if key not in seen:
                seen.add(key)
                merged.append(src)
    return merged


def _extract_observations(results_by_name: dict[str, ToolResult]) -> list[NumericalObservation]:
    rows: list[dict[str, Any]] = []
    tel = results_by_name.get("farm_telemetry_query")
    if tel and tel.status == "success" and tel.data:
        rows.extend(tel.data.get("series") or [])

    fc = results_by_name.get("farm_context")
    if fc and fc.status == "success" and fc.data:
        sobs = fc.data.get("sensor_observations") or {}
        if isinstance(sobs, dict):
            rows.extend(sobs.get("series") or [])

    observations: list[NumericalObservation] = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("sensor_name"):
            continue
        observations.append(
            NumericalObservation(
                sensor_name=str(row["sensor_name"]),
                mean_value=row.get("mean_value"),
                min_value=row.get("min_value"),
                max_value=row.get("max_value"),
                stddev_value=row.get("stddev_value"),
                first_value=row.get("first_value"),
                last_value=row.get("last_value"),
                reading_count=int(row.get("reading_count") or 0),
                unit=row.get("unit"),
                quality_status=str(row.get("quality_status") or "unknown"),
                window_start=str(row["window_start"]) if row.get("window_start") is not None else None,
                recorded_at=str(row["recorded_at"]) if row.get("recorded_at") is not None else None,
                value=row.get("value"),
            )
        )
    return observations


def _format_measurements_summary(
    observations: list[NumericalObservation],
    coverage: dict[str, Any] | None,
) -> str:
    if not observations and not coverage:
        return "No SQL sensor measurements were retrieved for this request."
    parts: list[str] = []
    for obs in observations:
        unit_suffix = f" {obs.unit}" if obs.unit else ""
        if obs.value is not None:
            parts.append(f"{obs.sensor_name}: {obs.value}{unit_suffix} (at {obs.recorded_at}, status={obs.quality_status})")
        elif obs.reading_count > 0 and obs.mean_value is not None:
            parts.append(
                f"{obs.sensor_name}: avg={obs.mean_value}{unit_suffix}, min={obs.min_value}, max={obs.max_value}, readings={obs.reading_count}, status={obs.quality_status}"
            )
        else:
            parts.append(f"{obs.sensor_name}: no valid readings recorded (readings={obs.reading_count}, status={obs.quality_status})")
    if coverage:
        parts.append(f"Sensor coverage overall_status={coverage.get('overall_status', 'unknown')}.")
    return " ".join(parts)


def _history_to_messages(history: tuple[Any, ...]) -> list[TextMessage]:
    out: list[TextMessage] = []
    for turn in history:
        if isinstance(turn, dict):
            out.append(TextMessage(role=turn["role"], content=turn["content"]))
        else:
            out.append(TextMessage(role=turn.role, content=turn.content))
    return out


class FarmAssistantAgent:
    """Stateless Agent A orchestrating SQL/semantic farm retrieval, research, and grounded text replies."""

    agent_name = "agent_a"

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        text_llm: TextLLMProvider | None = None,
        planner: AgentAPlanner | None = None,
    ) -> None:
        self._registry = registry
        self._text_llm = text_llm
        self._planner = planner or AgentAPlanner(text_llm=text_llm)

    def is_operational(self) -> bool:
        """True when configured (prefer check_operational() for live runtime probe)."""
        return bool(self._text_llm is not None and self._text_llm.is_configured()[0])

    async def check_operational(self) -> bool:
        """Probe configured TextLLMProvider / router to verify at least one live permitted path exists."""
        if self._text_llm is None:
            return False
        ok, _ = await self._text_llm.probe_health()
        return ok

    def _exposed_tool_definitions(self, context: AgentAContext) -> list[ToolDefinition]:
        """Build JSON schemas for Agent A tools permitted under the current request mode & auth."""
        tctx = context.tool_context
        own_farm_requested = bool(_OWN_FARM_CUE_RE.search(context.message))
        farm_permitted = bool(tctx.farm_authorized and tctx.authorized_farm_id) and (
            context.mode == "query_my_farm" or own_farm_requested
        )
        web_permitted = (
            context.allow_web_search is not False
            and (
                context.mode == "open_ended"
                or bool(_EXPLICIT_RESEARCH_RE.search(context.message))
                or context.allow_web_search is True
            )
        )
        weather_permitted = tctx.registered_farm_location is not None and tctx.farm_authorized

        defs: list[ToolDefinition] = []
        for tool in self._registry.list_for_agent(self.agent_name):
            if tool.name in _LLM_SKIPPED_TOOLS:
                continue
            if tool.name in _FARM_TOOLS and not farm_permitted:
                continue
            if tool.name in {"web_search", "remedy_research"} and not web_permitted:
                continue
            if tool.name == "weather" and not weather_permitted:
                continue
            if not tool.is_available(tctx)[0]:
                continue
            defs.append(
                ToolDefinition(
                    name=tool.name,
                    description=tool.description,
                    parameters=tool.input_schema.model_json_schema(),
                )
            )
        return defs

    @staticmethod
    def _normalize_tool_args(tool_name: str, raw_args: dict[str, Any], context: AgentAContext) -> dict[str, Any]:
        args = dict(raw_args or {})
        tctx = context.tool_context
        now_dt = datetime.now(timezone.utc)
        default_start = now_dt - timedelta(hours=max(1, min(context.lookback_hours, 720)))

        if tool_name in _FARM_TOOLS:
            if not args.get("farm_id") and tctx.farm_authorized and tctx.authorized_farm_id:
                args["farm_id"] = tctx.authorized_farm_id
            if "plot_id" not in args and tctx.farm_authorized and tctx.authorized_plot_id:
                args["plot_id"] = tctx.authorized_plot_id
        if tool_name in {"farm_telemetry_query", "farm_coverage"}:
            args.setdefault("start_time", default_start.isoformat())
            args.setdefault("end_time", now_dt.isoformat())
        if tool_name == "farm_telemetry_query":
            if "sensors" in args and "sensor_names" not in args:
                args["sensor_names"] = args.pop("sensors")
            if isinstance(args.get("sensor_names"), str):
                args["sensor_names"] = [args["sensor_names"]]
        if tool_name == "weather" and tctx.registered_farm_location is not None:
            args.setdefault("latitude", tctx.registered_farm_location.latitude)
            args.setdefault("longitude", tctx.registered_farm_location.longitude)
        return args

    def _gate_and_prepare_tool_call(
        self,
        tc: ToolCallRequest,
        context: AgentAContext,
        executed_sigs: set[str],
    ) -> tuple[bool, dict[str, Any], ToolTraceEntry | None, str | None]:
        tctx = context.tool_context
        if tc.name not in _AGENT_A_ALLOW_SET:
            return False, {}, _skipped_trace(tc.name, "allowlist_guard", "tool_not_allowlisted"), "tool_not_allowlisted"

        if tc.name in _FARM_TOOLS and (not tctx.farm_authorized or not tctx.authorized_farm_id):
            return (
                False,
                {},
                _skipped_trace(tc.name, "farm_auth_guard", "unauthorized_or_missing_farm"),
                "unauthorized_or_missing_farm",
            )

        if tc.name in _FARM_TOOLS and context.mode == "open_ended" and not _OWN_FARM_CUE_RE.search(context.message):
            return (
                False,
                {},
                _skipped_trace(tc.name, "open_ended_focus", "farm_context_not_requested"),
                "farm_context_not_requested",
            )

        if tc.name in {"web_search", "remedy_research"} and context.allow_web_search is False:
            return (
                False,
                {},
                _skipped_trace(tc.name, "policy_guard", "web_search_disallowed_by_policy"),
                "web_search_disallowed_by_policy",
            )

        if tc.name in {"web_search", "remedy_research"} and context.mode == "query_my_farm":
            if not (_EXPLICIT_RESEARCH_RE.search(context.message) or context.allow_web_search is True):
                return (
                    False,
                    {},
                    _skipped_trace(tc.name, "query_my_farm_focus", "web_search_not_needed_for_farm_query"),
                    "web_search_not_needed_for_farm_query",
                )

        if tc.name == "weather" and tctx.registered_farm_location is None:
            return (
                False,
                {},
                _skipped_trace(tc.name, "farm_weather_context", "farm_location_not_configured"),
                "farm_location_not_configured",
            )

        norm_args = self._normalize_tool_args(tc.name, tc.arguments, context)
        sig = f"{tc.name}:{json.dumps(norm_args, sort_keys=True, default=str)}"
        if sig in executed_sigs:
            return (
                False,
                norm_args,
                _skipped_trace(tc.name, "dedupe_guard", "duplicate_tool_call_skipped"),
                "duplicate_tool_call_skipped",
            )
        return True, norm_args, None, sig

    async def _run_single_tool(
        self,
        *,
        tool_name: str,
        args: dict[str, Any],
        purpose_code: str,
        calls_used: int,
        context: AgentAContext,
        raw_results: list[ToolResult],
        results_by_name: dict[str, ToolResult],
        trace: list[ToolTraceEntry],
    ) -> ToolResult:
        res, entry = await self._registry.execute_for_agent(
            self.agent_name,
            tool_name,
            context.tool_context,
            args,
            purpose_code=purpose_code,
            calls_used=calls_used,
        )
        trace.append(entry)
        raw_results.append(res)
        results_by_name[res.tool_name] = res
        return res

    async def run(self, *, context: AgentAContext) -> AgentAChatResponse:
        t_start = time.perf_counter()
        timings: dict[str, float] = {}
        trace: list[ToolTraceEntry] = []
        warnings: list[str] = []
        raw_results: list[ToolResult] = []
        results_by_name: dict[str, ToolResult] = {}
        calls_used = 0
        tctx = context.tool_context

        llm_provider_used: str | None = self._text_llm.provider_name if self._text_llm else None
        llm_model_used: str | None = self._text_llm.model_id if self._text_llm else None
        fallback_used = False
        fallback_reason: str | None = None
        error_code: str | None = None

        text_gen_status: str = "unavailable"
        answer_en = ""
        interpretation_en = ""
        key_findings_en: list[str] = []

        use_native_tool_loop = bool(self._text_llm is not None and self._text_llm.supports_tool_calling)
        executed_sigs: set[str] = set()
        contains_farm_context = bool(
            tctx.farm_authorized
            and (context.mode == "query_my_farm" or bool(_OWN_FARM_CUE_RE.search(context.message)))
        )

        # Path A: Multi-turn provider-independent tool-calling loop (Ollama / llama.cpp / Gemini / Router)
        if self._text_llm is not None and self.is_operational() and use_native_tool_loop:
            t_plan = time.perf_counter()
            tool_defs = self._exposed_tool_definitions(context)
            now_dt = datetime.now(timezone.utc)
            default_start = now_dt - timedelta(hours=context.lookback_hours)

            # Build clean turn messages carrying Backend history without storing any state locally
            conv: list[TextMessage] = _history_to_messages(context.conversation_history)
            meta_lines = [
                f"Mode: {context.mode}",
                f"Current UTC time: {now_dt.isoformat()}",
                f"Default telemetry window: {default_start.isoformat()} to {now_dt.isoformat()} ({context.lookback_hours}h)",
                f"Farm authorized: {tctx.farm_authorized}",
            ]
            if tctx.farm_authorized and tctx.authorized_farm_id:
                meta_lines.append(f"Authorized farm_id: {tctx.authorized_farm_id}")
                if tctx.authorized_plot_id:
                    meta_lines.append(f"Authorized plot_id: {tctx.authorized_plot_id}")
            if context.crop_hint:
                meta_lines.append(f"Crop hint: {context.crop_hint}")
            conv.append(
                TextMessage(
                    role="user",
                    content=f"{context.message}\n\n[Execution metadata]\n" + "\n".join(meta_lines),
                )
            )
            timings["planning_ms"] = round((time.perf_counter() - t_plan) * 1000.0, 2)

            t_tools_start = time.perf_counter()
            raw_final_text = ""
            llm_failed = False
            max_turns = 5

            for turn_idx in range(max_turns):
                try:
                    llm_resp = await self._text_llm.generate_chat(
                        system_prompt=AGENT_A_TOOL_SYSTEM_PROMPT,
                        messages=conv,
                        tools=tool_defs if (turn_idx < max_turns - 1 and calls_used < tctx.max_tool_calls) else None,
                        response_format="text",
                        max_tokens=900,
                        temperature=0.1,
                        contains_farm_context=contains_farm_context,
                    )
                    llm_provider_used = llm_resp.provider
                    llm_model_used = llm_resp.model
                    fallback_used = fallback_used or llm_resp.fallback_used
                    if llm_resp.fallback_reason:
                        fallback_reason = llm_resp.fallback_reason
                except TextLLMProviderError as exc:
                    llm_failed = True
                    error_code = exc.code
                    llm_provider_used = exc.provider
                    llm_model_used = exc.model
                    if exc.code == "fallback_blocked_farm_context":
                        fallback_reason = exc.code
                        text_gen_status = "unavailable"
                        warnings.append(str(exc))
                        answer_en = (
                            "Cloud fallback (Gemini) is blocked by policy because this request contains farm context "
                            "and GAIA_TEXT_LLM_GEMINI_ALLOW_FARM_CONTEXT is false."
                        )
                    elif exc.code in {"text_llm_not_configured", "provider_connection_failed", "model_not_found"}:
                        fallback_reason = exc.code
                        text_gen_status = "unavailable"
                        warnings.append(f"Text generation provider unavailable ({exc.code}).")
                        answer_en = f"Text generation model is unavailable ({exc.code}); cannot synthesize answer."
                    else:
                        text_gen_status = "failed"
                        warnings.append(f"Text generation failed ({exc.code}): {exc}")
                        answer_en = f"Text generation failed ({exc.code})."
                    break

                if llm_resp.tool_calls and calls_used < tctx.max_tool_calls:
                    conv.append(
                        TextMessage(
                            role="assistant",
                            content=strip_reasoning_tokens(llm_resp.text),
                            tool_calls=llm_resp.tool_calls,
                        )
                    )
                    for tc in llm_resp.tool_calls:
                        if calls_used >= tctx.max_tool_calls:
                            trace.append(_skipped_trace(tc.name, "budget_guard", "max_tool_calls_reached"))
                            conv.append(
                                TextMessage(
                                    role="tool",
                                    tool_call_id=tc.call_id,
                                    name=tc.name,
                                    content=json.dumps({"status": "skipped", "reason": "max_tool_calls_reached"}),
                                )
                            )
                            continue
                        allowed, norm_args, skip_entry, sig_or_reason = self._gate_and_prepare_tool_call(
                            tc, context, executed_sigs
                        )
                        if not allowed:
                            assert skip_entry is not None
                            trace.append(skip_entry)
                            conv.append(
                                TextMessage(
                                    role="tool",
                                    tool_call_id=tc.call_id,
                                    name=tc.name,
                                    content=json.dumps({"status": "skipped", "reason": sig_or_reason}),
                                )
                            )
                            continue

                        if sig_or_reason:
                            executed_sigs.add(sig_or_reason)
                        res = await self._run_single_tool(
                            tool_name=tc.name,
                            args=norm_args,
                            purpose_code=f"agent_a_tool_{tc.name}",
                            calls_used=calls_used,
                            context=context,
                            raw_results=raw_results,
                            results_by_name=results_by_name,
                            trace=trace,
                        )
                        calls_used += 1
                        if tc.name in _FARM_TOOLS and res.status == "success":
                            contains_farm_context = True
                        tool_payload = {
                            "tool_name": res.tool_name,
                            "status": res.status,
                            "reason_code": res.reason_code,
                            "message": res.message,
                            "data": res.data,
                            "sources": [s.model_dump() for s in res.sources],
                        }
                        conv.append(
                            TextMessage(
                                role="tool",
                                tool_call_id=tc.call_id,
                                name=tc.name,
                                content=json.dumps(tool_payload, default=str)[:18000],
                            )
                        )
                    continue

                # Deterministic farm-grounding safety check if model tried answering own-farm metric question without calling tools
                if (
                    turn_idx == 0
                    and not executed_sigs
                    and context.mode == "query_my_farm"
                    and tctx.farm_authorized
                    and (_SQL_CUE_RE.search(context.message) or _COVERAGE_CUE_RE.search(context.message) or _SEMANTIC_CUE_RE.search(context.message))
                ):
                    det_plan = self._planner._apply_deterministic_gates(
                        ctx=context,
                        proposal=_heuristic_proposal(context),
                        llm_used=False,
                        notices=[],
                    )
                    if det_plan.calls:
                        det_results = await asyncio.gather(
                            *[
                                self._run_single_tool(
                                    tool_name=c.tool_name,
                                    args=c.args,
                                    purpose_code=c.purpose_code,
                                    calls_used=calls_used + idx,
                                    context=context,
                                    raw_results=raw_results,
                                    results_by_name=results_by_name,
                                    trace=trace,
                                )
                                for idx, c in enumerate(det_plan.calls)
                                if calls_used + idx < tctx.max_tool_calls
                            ]
                        )
                        calls_used += len(det_results)
                        contains_farm_context = True
                        bundle = [
                            {"tool_name": r.tool_name, "status": r.status, "reason_code": r.reason_code, "data": r.data}
                            for r in det_results
                        ]
                        conv.append(
                            TextMessage(
                                role="user",
                                content=(
                                    "Ground your response strictly on these authorized farm tool results:\n"
                                    + json.dumps(bundle, default=str)[:18000]
                                ),
                            )
                        )
                        continue

                raw_final_text = strip_reasoning_tokens(llm_resp.text)
                text_gen_status = "applied"
                break

            timings["tools_ms"] = round((time.perf_counter() - t_tools_start) * 1000.0, 2)
            timings["generation_ms"] = timings.get("tools_ms", 0.0)

            if not llm_failed and text_gen_status == "applied":
                try:
                    parsed = _extract_json_dict(raw_final_text)
                    answer_en = strip_reasoning_tokens(str(parsed.get("answer") or raw_final_text))
                    interpretation_en = strip_reasoning_tokens(str(parsed.get("interpretation") or ""))
                    raw_kf = parsed.get("key_findings") or []
                    key_findings_en = [strip_reasoning_tokens(str(item)) for item in raw_kf if str(item).strip()][:8]
                except ValueError:
                    answer_en = raw_final_text or "Completed agricultural request."
                    interpretation_en = ""

        # Path B: Legacy deterministic/JSON planner flow (no TextLLM OR simple test TextLLMProvider without tool calling)
        else:
            t_plan = time.perf_counter()
            plan: AgentAPlan = await self._planner.build_plan(context)
            timings["planning_ms"] = round((time.perf_counter() - t_plan) * 1000.0, 2)
            trace.extend(plan.skipped_traces)
            warnings.extend(plan.notices)

            t_tools = time.perf_counter()
            if plan.calls:
                coros = []
                for idx, planned in enumerate(plan.calls):
                    if calls_used >= tctx.max_tool_calls:
                        break
                    calls_used += 1
                    coros.append(
                        self._registry.execute_for_agent(
                            self.agent_name,
                            planned.tool_name,
                            tctx,
                            planned.args,
                            purpose_code=planned.purpose_code,
                            calls_used=idx,
                        )
                    )
                for res, entry in await asyncio.gather(*coros):
                    trace.append(entry)
                    raw_results.append(res)
                    results_by_name[res.tool_name] = res
                    if res.tool_name in _FARM_TOOLS and res.status == "success":
                        contains_farm_context = True
            timings["tools_ms"] = round((time.perf_counter() - t_tools) * 1000.0, 2)

        # Run mandatory TreatmentVerificationTool if remedy_research returned proposed actions
        remedy_res = results_by_name.get("remedy_research")
        proposed_treatments: list[str] = []
        if remedy_res and remedy_res.status == "success":
            proposed_treatments.extend(remedy_res.data.get("cultural_and_sanitation") or [])
            proposed_treatments.extend(remedy_res.data.get("biological_and_preventive") or [])
            proposed_treatments.extend(remedy_res.data.get("chemical_notes") or [])
            proposed_treatments.extend(remedy_res.data.get("conditional_checks") or [])

        if proposed_treatments:
            crop_name = context.crop_hint or "Crop"
            cond_name = context.message[:80]
            ver_res, ver_trace = await self._registry.execute_for_agent(
                self.agent_name,
                "treatment_verification",
                tctx,
                {
                    "crop": crop_name,
                    "condition": cond_name,
                    "health_status": "unhealthy",
                    "proposed_items": proposed_treatments,
                    "sources": [s.model_dump() for s in _dedupe_sources(raw_results)],
                },
                purpose_code="verify_proposed_treatments",
                calls_used=calls_used,
            )
            calls_used += 1
            trace.append(ver_trace)
            raw_results.append(ver_res)
            results_by_name["treatment_verification"] = ver_res

        # Extract factual SQL observations & tool/unavailable states
        observations = _extract_observations(results_by_name)
        cov_data: dict[str, Any] | None = None
        if "farm_coverage" in results_by_name and results_by_name["farm_coverage"].data:
            cov_data = results_by_name["farm_coverage"].data
        elif "farm_context" in results_by_name and results_by_name["farm_context"].data:
            cov_data = results_by_name["farm_context"].data.get("coverage_and_quality")

        measurements_summary = _format_measurements_summary(observations, cov_data)
        all_sources = _dedupe_sources(raw_results)

        unavailable_integrations: list[str] = []
        for res in raw_results:
            if res.status == "unavailable":
                key = (
                    res.reason_code
                    if res.reason_code in {"farm_db_not_configured", "backend_schema_not_configured", "embedding_model_not_configured"}
                    else res.tool_name
                )
                unavailable_integrations.append(res.tool_name)
                if key not in unavailable_integrations and res.tool_name != key:
                    unavailable_integrations.append(key)
                if res.message:
                    warnings.append(f"{res.tool_name} ({res.reason_code or 'unavailable'}): {res.message}")
            elif res.status == "error" and res.message:
                warnings.append(f"{res.tool_name} ({res.reason_code or 'error'}): {res.message}")

        fc_res = results_by_name.get("farm_context")
        if fc_res and fc_res.data and fc_res.data.get("warnings"):
            warnings.extend(fc_res.data["warnings"])
            for w in fc_res.data["warnings"]:
                for sub_name in ("farm_telemetry_query", "farm_coverage", "farm_semantic_search"):
                    if w.startswith(f"{sub_name} ("):
                        unavailable_integrations.append(sub_name)
                for code in (
                    "farm_db_not_configured",
                    "backend_schema_not_configured",
                    "embedding_model_not_configured",
                    "embedding_model_mismatch",
                ):
                    if f"({code})" in w:
                        unavailable_integrations.append(code)

        # Complete synthesis for Path B or unconfigured Path
        if not use_native_tool_loop:
            t_gen = time.perf_counter()
            if not self.is_operational():
                unavailable_integrations.append("text_llm")
                reason = self._text_llm.is_configured()[1] if self._text_llm is not None else "text_llm_not_configured"
                error_code = reason or "text_llm_not_configured"
                warnings.append(f"Text generation provider unavailable ({error_code}).")
                answer_en = (
                    "Text generation model is unavailable (text_llm_not_configured); "
                    "cannot generate a synthesized answer without a configured TextLLMProvider."
                )
                if observations:
                    answer_en += f" Retrieved SQL measurements: {measurements_summary}"
                text_gen_status = "unavailable"
            else:
                assert self._text_llm is not None
                evidence_bundle = {
                    "mode": context.mode,
                    "question": context.message,
                    "farm_authorized": tctx.farm_authorized,
                    "retrieved_measurements_summary": measurements_summary,
                    "numerical_observations": [o.model_dump() for o in observations],
                    "sensor_coverage": cov_data,
                    "semantic_chunks": (
                        (results_by_name.get("farm_semantic_search").data if results_by_name.get("farm_semantic_search") else None)
                        or (
                            {
                                "historical_summaries": fc_res.data.get("historical_summaries", []),
                                "knowledge_chunks": fc_res.data.get("knowledge_chunks", []),
                            }
                            if fc_res and fc_res.data
                            else None
                        )
                    ),
                    "weather": results_by_name["weather"].data if "weather" in results_by_name and results_by_name["weather"].data else None,
                    "web_search": results_by_name["web_search"].data if "web_search" in results_by_name and results_by_name["web_search"].data else None,
                    "remedy_research": results_by_name["remedy_research"].data if "remedy_research" in results_by_name and results_by_name["remedy_research"].data else None,
                    "verified_treatments": results_by_name["treatment_verification"].data if "treatment_verification" in results_by_name and results_by_name["treatment_verification"].data else None,
                    "unavailable_integrations": list(dict.fromkeys(unavailable_integrations)),
                    "warnings": list(dict.fromkeys(warnings)),
                }
                messages = _history_to_messages(context.conversation_history)
                messages.append(TextMessage(role="user", content=json.dumps(evidence_bundle, default=str)))

                try:
                    gen = await self._text_llm.generate_chat(
                        system_prompt=AGENT_A_SYNTHESIS_SYSTEM_PROMPT,
                        messages=messages,
                        response_format="json",
                        max_tokens=900,
                        temperature=0.1,
                        contains_farm_context=contains_farm_context,
                    )
                    llm_provider_used = gen.provider
                    llm_model_used = gen.model
                    fallback_used = gen.fallback_used
                    fallback_reason = gen.fallback_reason
                    clean_gen = strip_reasoning_tokens(gen.text)
                    try:
                        parsed = _extract_json_dict(clean_gen)
                        answer_en = strip_reasoning_tokens(str(parsed.get("answer") or clean_gen))
                        interpretation_en = strip_reasoning_tokens(str(parsed.get("interpretation") or ""))
                        raw_kf = parsed.get("key_findings") or []
                        key_findings_en = [strip_reasoning_tokens(str(item)) for item in raw_kf if str(item).strip()][:8]
                    except ValueError:
                        answer_en = clean_gen
                        interpretation_en = answer_en
                    text_gen_status = "applied"
                except Exception as exc:
                    safe_err = sanitize_text(f"{type(exc).__name__}: {exc}")
                    error_code = getattr(exc, "code", "text_generation_failed")
                    warnings.append(f"Text generation failed ({safe_err}).")
                    answer_en = "Text generation failed before producing an interpretation."
                    if observations:
                        answer_en += f" Retrieved SQL measurements: {measurements_summary}"
                    text_gen_status = "failed"
            timings["generation_ms"] = round((time.perf_counter() - t_gen) * 1000.0, 2)
        else:
            if not self.is_operational():
                unavailable_integrations.append("text_llm")
                reason = self._text_llm.is_configured()[1] if self._text_llm is not None else "text_llm_not_configured"
                error_code = reason or "text_llm_not_configured"
                warnings.append(f"Text generation provider unavailable ({error_code}).")
                answer_en = (
                    "Text generation model is unavailable (text_llm_not_configured); "
                    "cannot generate a synthesized answer without a configured TextLLMProvider."
                )
                text_gen_status = "unavailable"
            elif error_code == "fallback_blocked_farm_context":
                unavailable_integrations.append("cloud_fallback_blocked")
                unavailable_integrations.append("text_llm")
                if observations:
                    answer_en += f" Retrieved SQL measurements: {measurements_summary}"
            elif text_gen_status == "unavailable":
                unavailable_integrations.append("text_llm")
                if observations:
                    answer_en += f" Retrieved SQL measurements: {measurements_summary}"

        # Optional post-synthesis translation without mutating numerical observations or sources
        display_answer = answer_en
        display_measurements = measurements_summary
        display_interpretation = interpretation_en
        display_findings = list(key_findings_en)
        translation_status: TranslationStatus = "not_requested"

        if tctx.language != "en" and text_gen_status == "applied":
            prose_payload: dict[str, str] = {
                "answer": display_answer,
                "retrieved_measurements_summary": display_measurements,
            }
            if display_interpretation:
                prose_payload["interpretation"] = display_interpretation
            for idx, item in enumerate(display_findings):
                prose_payload[f"kf_{idx}"] = item

            tr_res, tr_trace = await self._registry.execute_for_agent(
                self.agent_name,
                "translation",
                tctx,
                {"target_language": tctx.language, "prose_fields": prose_payload},
                purpose_code="localize_agent_a_response",
                calls_used=calls_used,
            )
            trace.append(tr_trace)
            if tr_res.status == "success":
                tfields = tr_res.data.get("translated_fields") or {}
                display_answer = str(tfields.get("answer") or display_answer)
                display_measurements = str(tfields.get("retrieved_measurements_summary") or display_measurements)
                if display_interpretation:
                    display_interpretation = str(tfields.get("interpretation") or display_interpretation)
                display_findings = [str(tfields.get(f"kf_{idx}") or item) for idx, item in enumerate(display_findings)]
                translation_status = "applied"
            elif tr_res.status == "unavailable":
                translation_status = "unavailable"
                unavailable_integrations.append("translation")
                warnings.append(
                    f"Translation to '{tctx.language}' unavailable ({tr_res.reason_code}); returning English prose."
                )
            else:
                translation_status = "failed"
                warnings.append(
                    f"Translation to '{tctx.language}' failed ({tr_res.reason_code or tr_res.status}); returning English prose."
                )

        # Compute honest terminal status
        primary_executed = [r for r in raw_results if r.tool_name in _PRIMARY_DATA_TOOLS]
        has_tool_error = any(r.status == "error" for r in raw_results)
        has_primary_success = any(r.status in {"success", "empty"} for r in primary_executed)
        all_primary_unavailable = bool(primary_executed) and all(r.status == "unavailable" for r in primary_executed)
        has_partial_unavailable = any(r.status == "unavailable" for r in primary_executed) and has_primary_success

        if text_gen_status == "failed":
            final_status: AgentAStatus = "error"
        elif text_gen_status == "unavailable" or all_primary_unavailable:
            final_status = "unavailable"
        elif has_tool_error or has_partial_unavailable:
            final_status = "partial"
        else:
            final_status = "completed"

        tools_invoked = [t.tool_name for t in trace if t.status in {"success", "empty", "error", "unavailable"}]
        tools_skipped = [t.tool_name for t in trace if t.status == "skipped"]
        timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)

        return AgentAChatResponse(
            request_id=tctx.request_id,
            session_id=tctx.session_id,
            agent_id="agent_a",
            status=final_status,
            mode=context.mode,
            language=tctx.language,
            answer=display_answer,
            retrieved_measurements_summary=display_measurements,
            interpretation=display_interpretation,
            key_findings=display_findings,
            relevant_numerical_observations=observations,
            sensor_coverage=cov_data,
            sources=all_sources,
            tools_invoked=tools_invoked,
            tools_skipped=tools_skipped,
            unavailable_integrations=list(dict.fromkeys(unavailable_integrations)),
            execution_trace=trace,
            text_generation_status=text_gen_status,  # type: ignore[arg-type]
            translation_status=translation_status,
            llm_provider=llm_provider_used,
            llm_model=llm_model_used,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            error_code=error_code,
            warnings=list(dict.fromkeys(warnings)),
            timings=timings,
        )
