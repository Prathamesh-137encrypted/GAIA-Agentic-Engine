"""Stateless Agent A (Farm Assistant) orchestrator for GAIA Agentic Engine."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from gaia.agents.agent_a.context import AgentAContext
from gaia.agents.agent_a.planner import AgentAPlan, AgentAPlanner, _extract_json_dict
from gaia.agents.agent_a.prompts.system import AGENT_A_SYNTHESIS_SYSTEM_PROMPT
from gaia.agents.agent_a.schemas import AgentAChatResponse, AgentAStatus, NumericalObservation
from gaia.pipeline_b.schemas import TranslationStatus
from gaia.providers.text_llm import TextLLMProvider, TextMessage
from gaia.tools.base import SourceCitation, ToolResult, ToolTraceEntry, sanitize_text
from gaia.tools.registry import ToolRegistry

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
        """True only when a compatible TextLLMProvider is configured."""
        return bool(self._text_llm is not None and self._text_llm.is_configured()[0])

    async def run(self, *, context: AgentAContext) -> AgentAChatResponse:
        t_start = time.perf_counter()
        timings: dict[str, float] = {}
        trace: list[ToolTraceEntry] = []
        warnings: list[str] = []
        tctx = context.tool_context

        # 1. Plan tool invocations (bounded LLM + deterministic Python policy gates)
        t_plan = time.perf_counter()
        plan: AgentAPlan = await self._planner.build_plan(context)
        timings["planning_ms"] = round((time.perf_counter() - t_plan) * 1000.0, 2)
        trace.extend(plan.skipped_traces)
        warnings.extend(plan.notices)

        # 2. Execute bounded tool plan concurrently via shared ToolRegistry allowlist
        t_tools = time.perf_counter()
        raw_results: list[ToolResult] = []
        results_by_name: dict[str, ToolResult] = {}
        calls_used = 0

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

        # Run mandatory TreatmentVerificationTool if remedy_research returned proposed actions
        remedy_res = results_by_name.get("remedy_research")
        proposed_treatments: list[str] = []
        if remedy_res and remedy_res.status == "success":
            proposed_treatments.extend(remedy_res.data.get("cultural_and_sanitation") or [])
            proposed_treatments.extend(remedy_res.data.get("biological_and_preventive") or [])
            proposed_treatments.extend(remedy_res.data.get("chemical_notes") or [])
            proposed_treatments.extend(remedy_res.data.get("conditional_checks") or [])

        if proposed_treatments:
            crop_name = (plan.proposal.crop if plan.proposal and plan.proposal.crop else context.crop_hint) or "Crop"
            cond_name = (plan.proposal.condition if plan.proposal and plan.proposal.condition else context.message[:80])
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

        timings["tools_ms"] = round((time.perf_counter() - t_tools) * 1000.0, 2)

        # 3. Extract factual observations & classify tool/unavailable states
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
                key = res.reason_code if res.reason_code in {"farm_db_not_configured", "backend_schema_not_configured", "embedding_model_not_configured"} else res.tool_name
                unavailable_integrations.append(res.tool_name)
                if key not in unavailable_integrations and res.tool_name != key:
                    unavailable_integrations.append(key)
                if res.message:
                    warnings.append(f"{res.tool_name} ({res.reason_code or 'unavailable'}): {res.message}")
            elif res.status == "error" and res.message:
                warnings.append(f"{res.tool_name} ({res.reason_code or 'error'}): {res.message}")

        # Propagate sub-tool unavailability surfaced inside FarmContextTool
        fc_res = results_by_name.get("farm_context")
        if fc_res and fc_res.data and fc_res.data.get("warnings"):
            warnings.extend(fc_res.data["warnings"])
            for w in fc_res.data["warnings"]:
                for sub_name in ("farm_telemetry_query", "farm_coverage", "farm_semantic_search"):
                    if w.startswith(f"{sub_name} ("):
                        unavailable_integrations.append(sub_name)
                for code in ("farm_db_not_configured", "backend_schema_not_configured", "embedding_model_not_configured", "embedding_model_mismatch"):
                    if f"({code})" in w:
                        unavailable_integrations.append(code)

        # 4. Synthesize grounded answer via TextLLMProvider (explicit unavailable if unconfigured)
        t_gen = time.perf_counter()
        text_gen_status: str = "unavailable"
        answer_en = ""
        interpretation_en = ""
        key_findings_en: list[str] = []

        if not self.is_operational():
            unavailable_integrations.append("text_llm")
            reason = self._text_llm.is_configured()[1] if self._text_llm is not None else "text_llm_not_configured"
            warnings.append(f"Text generation provider unavailable ({reason or 'text_llm_not_configured'}).")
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
            messages = [TextMessage(role=turn.role, content=turn.content) for turn in context.conversation_history]
            messages.append(TextMessage(role="user", content=json.dumps(evidence_bundle, default=str)))

            try:
                gen = await self._text_llm.generate_text(
                    system_prompt=AGENT_A_SYNTHESIS_SYSTEM_PROMPT,
                    messages=messages,
                    response_format="json",
                    max_tokens=900,
                    temperature=0.1,
                )
                try:
                    parsed = _extract_json_dict(gen.text)
                    answer_en = str(parsed.get("answer") or gen.text).strip()
                    interpretation_en = str(parsed.get("interpretation") or "").strip()
                    raw_kf = parsed.get("key_findings") or []
                    key_findings_en = [str(item).strip() for item in raw_kf if str(item).strip()][:8]
                except ValueError:
                    answer_en = gen.text.strip()
                    interpretation_en = answer_en
                text_gen_status = "applied"
            except Exception as exc:
                safe_err = sanitize_text(f"{type(exc).__name__}: {exc}")
                warnings.append(f"Text generation failed ({safe_err}).")
                answer_en = "Text generation failed before producing an interpretation."
                if observations:
                    answer_en += f" Retrieved SQL measurements: {measurements_summary}"
                text_gen_status = "failed"

        timings["generation_ms"] = round((time.perf_counter() - t_gen) * 1000.0, 2)

        # 5. Optional post-synthesis translation without mutating numerical observations or sources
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

        # 6. Compute honest terminal status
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
            warnings=list(dict.fromkeys(warnings)),
            timings=timings,
        )
