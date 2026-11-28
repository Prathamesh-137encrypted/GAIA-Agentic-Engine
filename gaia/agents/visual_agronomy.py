"""Agent B: Visual Agronomy Agent orchestrator returning stateless structured JSON."""

from __future__ import annotations

import asyncio
import io
import time
from typing import Any

from PIL import Image

from gaia.agents.agent_context import AgentContext
from gaia.agents.planner import DeterministicToolPlanner
from gaia.pipeline_b.schemas import (
    AgentBExecutionResponse,
    AgentStage,
    ExecutionStatus,
    FeatureAvailability,
    LocalizedOverview,
    ToolExecutionSummary,
    TranslationStatus,
)
from gaia.providers.embedder import EmbeddingConfig, QueryEmbedderProtocol
from gaia.providers.farm_data.base import FarmDataProvider
from gaia.services.vision_diagnosis import CanonicalVisualDiagnosis, VisionDiagnosisService
from gaia.tools.base import SourceCitation, ToolResult, ToolTraceEntry
from gaia.tools.environment.weather import WeatherProviderProtocol, WeatherTool
from gaia.tools.farm.context import FarmContextTool
from gaia.tools.farm.coverage import FarmCoverageTool
from gaia.tools.farm.semantic_search import FarmSemanticSearchTool
from gaia.tools.farm.telemetry_query import FarmTelemetryQueryTool
from gaia.tools.language.translation import TranslationProviderProtocol, TranslationTool
from gaia.tools.location.nearby_agri_shops import NearbyAgriShopsTool, PlacesProviderProtocol
from gaia.tools.registry import AGENT_A_ALLOWLIST, AGENT_B_ALLOWLIST, ToolRegistry
from gaia.tools.research.remedy_research import RemedyResearchTool
from gaia.tools.research.treatment_verification import TreatmentVerificationTool
from gaia.tools.research.web_search import WebSearchProviderProtocol, WebSearchTool
from gaia.tools.vision.diagnosis import VisionDiagnosisTool
from gaia.tools.vision.gemini_second_opinion import GeminiProviderProtocol, GeminiSecondOpinionTool


def build_default_tool_registry(
    *,
    vision_service: VisionDiagnosisService | None = None,
    farm_provider: FarmDataProvider | None = None,
    embedder: QueryEmbedderProtocol | None = None,
    embedding_config: EmbeddingConfig | None = None,
    gemini_provider: GeminiProviderProtocol | None = None,
    web_search_provider: WebSearchProviderProtocol | None = None,
    weather_provider: WeatherProviderProtocol | None = None,
    places_provider: PlacesProviderProtocol | None = None,
    translation_provider: TranslationProviderProtocol | None = None,
) -> ToolRegistry:
    """Create shared tool registry backed by FarmDataProvider and Agent B allowlist."""
    registry = ToolRegistry()
    telemetry_tool = FarmTelemetryQueryTool(provider=farm_provider)
    semantic_tool = FarmSemanticSearchTool(
        provider=farm_provider,
        embedder=embedder,
        embedding_config=embedding_config,
    )
    coverage_tool = FarmCoverageTool(provider=farm_provider)
    farm_context_tool = FarmContextTool(
        telemetry_tool=telemetry_tool,
        semantic_tool=semantic_tool,
        coverage_tool=coverage_tool,
    )

    tools = [
        GeminiSecondOpinionTool(provider=gemini_provider),
        WebSearchTool(provider=web_search_provider),
        RemedyResearchTool(search_provider=web_search_provider),
        TreatmentVerificationTool(),
        telemetry_tool,
        semantic_tool,
        coverage_tool,
        farm_context_tool,
        WeatherTool(provider=weather_provider),
        NearbyAgriShopsTool(provider=places_provider),
        TranslationTool(provider=translation_provider),
    ]
    if vision_service is not None:
        tools.insert(0, VisionDiagnosisTool(vision_service))

    for tool in tools:
        registry.register(tool)

    registry.grant_agent_allowlist(
        "agent_b",
        AGENT_B_ALLOWLIST if vision_service is not None else [t for t in AGENT_B_ALLOWLIST if t != "vision_diagnosis"],
    )
    registry.grant_agent_allowlist("agent_a", AGENT_A_ALLOWLIST)
    return registry


def _encode_normalized_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _dedupe_sources(results: list[ToolResult]) -> list[SourceCitation]:
    seen: set[str] = set()
    merged: list[SourceCitation] = []
    for r in results:
        for src in r.sources:
            key = src.url or f"{src.source_type}:{src.source_id}"
            if key not in seen:
                seen.add(key)
                merged.append(src)
    return merged


def _summarize_traces(trace: list[ToolTraceEntry]) -> ToolExecutionSummary:
    summary = ToolExecutionSummary(total_calls=len(trace))
    for item in trace:
        if item.status == "success":
            summary.succeeded.append(item.tool_name)
        elif item.status == "unavailable":
            summary.unavailable.append(item.tool_name)
        elif item.status == "skipped":
            summary.skipped.append(item.tool_name)
        elif item.status == "empty":
            summary.empty.append(item.tool_name)
        elif item.status == "error":
            summary.failed.append(item.tool_name)
    return summary


class VisualAgronomyAgent:
    """Stateless Agent B orchestrator for internal service-to-service diagnosis calls."""

    agent_name = "agent_b"

    def __init__(
        self,
        *,
        vision_service: VisionDiagnosisService,
        registry: ToolRegistry,
        planner: DeterministicToolPlanner | None = None,
    ) -> None:
        self._vision = vision_service
        self._registry = registry
        self._planner = planner or DeterministicToolPlanner(
            conf_threshold=vision_service.settings.conf_threshold
        )

    async def run(
        self,
        *,
        context: AgentContext,
        image_bytes: bytes,
    ) -> AgentBExecutionResponse:
        t_start = time.perf_counter()
        timings: dict[str, float] = {}
        trace: list[ToolTraceEntry] = []
        warnings: list[str] = []

        # 1. Validate image strictly in memory
        t_v = time.perf_counter()
        pil_img, image_sha256, _ = self._vision.validate_image_input(image_bytes)
        normalized_jpeg = _encode_normalized_jpeg(pil_img)
        timings["image_validation_ms"] = round((time.perf_counter() - t_v) * 1000.0, 2)

        # 2. Mandatory local ConvNeXt-Tiny + Qwen3-VL hybrid diagnosis
        exec_res = await self._vision.diagnose_image_async(
            image_bytes,
            crop_hint=context.crop_hint,
        )
        canonical_diag = exec_res.diagnosis
        timings["local_vision_ms"] = canonical_diag.timings.inference_ms
        if canonical_diag.hybrid_mode == "vlm_only_degraded":
            warnings.append("Stage 1 classifier unavailable; diagnosis ran in VLM-only degraded mode.")

        # 3. Deterministic policy-gated tool planning
        t_plan = time.perf_counter()
        plan = self._planner.build_plan(
            context=context,
            diagnosis=canonical_diag,
            normalized_image_bytes=normalized_jpeg,
        )
        timings["planning_ms"] = round((time.perf_counter() - t_plan) * 1000.0, 2)
        trace.extend(plan.skipped_traces)
        warnings.extend(plan.notices)

        # 4. Bounded concurrent tool execution + mandatory treatment verification
        t_tools = time.perf_counter()
        results_by_name: dict[str, ToolResult] = {}
        raw_results: list[ToolResult] = []
        calls_used = 0

        if plan.calls:
            coros = []
            for idx, planned in enumerate(plan.calls):
                if calls_used >= context.max_tool_calls:
                    break
                calls_used += 1
                coros.append(
                    self._registry.execute_for_agent(
                        self.agent_name,
                        planned.tool_name,
                        context,
                        planned.args,
                        purpose_code=planned.purpose_code,
                        calls_used=idx,
                    )
                )
            for res, entry in await asyncio.gather(*coros):
                trace.append(entry)
                raw_results.append(res)
                if res.tool_name == "web_search" and "web_search" in results_by_name:
                    prev = results_by_name["web_search"]
                    merged_items = list(prev.data.get("results") or []) + list(res.data.get("results") or [])
                    results_by_name["web_search"] = res.model_copy(
                        update={"data": {"query": prev.data.get("query", ""), "results": merged_items}}
                    )
                else:
                    results_by_name[res.tool_name] = res

        remedy_res = results_by_name.get("remedy_research")
        proposed_treatments: list[str] = []
        if remedy_res and remedy_res.status == "success":
            proposed_treatments.extend(remedy_res.data.get("cultural_and_sanitation") or [])
            proposed_treatments.extend(remedy_res.data.get("biological_and_preventive") or [])
            proposed_treatments.extend(remedy_res.data.get("chemical_notes") or [])
            proposed_treatments.extend(remedy_res.data.get("conditional_checks") or [])

        if (
            canonical_diag.is_plant
            and canonical_diag.terminal_hint != "needs_retake"
            and canonical_diag.health_status in {"unhealthy", "uncertain"}
            and proposed_treatments
        ):
            ver_res, ver_trace = await self._registry.execute_for_agent(
                self.agent_name,
                "treatment_verification",
                context,
                {
                    "crop": canonical_diag.plant,
                    "condition": canonical_diag.condition,
                    "health_status": canonical_diag.health_status,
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

        unavailable_tools: list[str] = []
        for res in raw_results:
            if res.status == "unavailable":
                unavailable_tools.append(res.tool_name)
                if res.message:
                    warnings.append(f"{res.tool_name} ({res.reason_code or 'unavailable'}): {res.message}")
            elif res.status == "error" and res.message:
                warnings.append(f"{res.tool_name} (error): {res.message}")

        timings["tools_ms"] = round((time.perf_counter() - t_tools) * 1000.0, 2)

        # 5. Assemble response while keeping canonical_diagnosis immutable
        summary_en = self._build_summary(canonical_diag, results_by_name.get("gemini_second_opinion"))
        highlights_en = self._build_treatment_highlights(canonical_diag, results_by_name)
        all_sources = _dedupe_sources(raw_results)

        has_tool_error = any(r.status == "error" for r in raw_results)
        if not canonical_diag.is_plant:
            terminal_status: ExecutionStatus = "not_plant"
            final_stage: AgentStage = "not_plant"
        elif canonical_diag.terminal_hint == "needs_retake":
            terminal_status = "needs_retake"
            final_stage = "needs_retake"
        elif has_tool_error:
            terminal_status = "partial"
            final_stage = "partial"
        else:
            terminal_status = "completed"
            final_stage = "completed"

        display_possible = canonical_diag.possible_diagnosis
        display_summary = summary_en
        display_highlights = list(highlights_en)
        display_tips = list(canonical_diag.recommended_capture)
        translation_status: TranslationStatus = "not_requested"

        # 6. Post-assembly translation of overview display prose ONLY
        if context.language != "en":
            prose_payload: dict[str, str] = {
                "summary": display_summary,
                "possible_diagnosis": display_possible,
            }
            for idx, tip in enumerate(display_tips):
                prose_payload[f"tip_{idx}"] = tip
            for idx, hl in enumerate(display_highlights):
                prose_payload[f"hl_{idx}"] = hl

            tr_res, tr_trace = await self._registry.execute_for_agent(
                self.agent_name,
                "translation",
                context,
                {
                    "target_language": context.language,
                    "prose_fields": prose_payload,
                },
                purpose_code="localize_user_prose",
                calls_used=calls_used,
            )
            trace.append(tr_trace)
            if tr_res.status == "success":
                tfields = tr_res.data.get("translated_fields") or {}
                display_summary = str(tfields.get("summary") or display_summary)
                display_possible = str(tfields.get("possible_diagnosis") or display_possible)
                display_tips = [str(tfields.get(f"tip_{idx}") or tip) for idx, tip in enumerate(display_tips)]
                display_highlights = [str(tfields.get(f"hl_{idx}") or hl) for idx, hl in enumerate(display_highlights)]
                translation_status = "applied"
            elif tr_res.status == "unavailable":
                translation_status = "unavailable"
                unavailable_tools.append("translation")
                warnings.append(
                    f"Translation to '{context.language}' unavailable ({tr_res.reason_code}); returning English prose."
                )
            else:
                translation_status = "failed"
                warnings.append(
                    f"Translation to '{context.language}' failed ({tr_res.reason_code or tr_res.status}); returning English prose."
                )

        timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)

        def _data_if_present(name: str) -> dict[str, Any] | None:
            r = results_by_name.get(name)
            return r.data if (r and r.data) else None

        features = FeatureAvailability(
            second_opinion="gemini_second_opinion" in results_by_name and results_by_name["gemini_second_opinion"].status == "success",
            farm_context="farm_context" in results_by_name and results_by_name["farm_context"].status == "success",
            weather="weather" in results_by_name and results_by_name["weather"].status == "success",
            nearby_shops="nearby_agri_shops" in results_by_name and results_by_name["nearby_agri_shops"].status == "success",
            research=bool(
                (results_by_name.get("remedy_research") and results_by_name["remedy_research"].status == "success")
                or (results_by_name.get("web_search") and results_by_name["web_search"].status == "success")
            ),
            translation=(translation_status == "applied"),
        )

        overview = LocalizedOverview(
            language=context.language,
            plant=canonical_diag.plant,
            health_status=canonical_diag.health_status,
            condition=canonical_diag.condition,
            possible_diagnosis=display_possible,
            confidence=canonical_diag.confidence,
            score_type="model_score",
            confidence_caveat=canonical_diag.confidence_caveat,
            image_quality=canonical_diag.image_quality,
            summary=display_summary,
            treatment_highlights=display_highlights[:4],
            top_candidates=canonical_diag.top_candidates,
            recommended_capture=display_tips,
            features=features,
        )

        return AgentBExecutionResponse(
            request_id=context.request_id,
            session_id=context.session_id,
            agent_id="agent_b",
            status=terminal_status,
            stage=final_stage,
            language=context.language,
            image_sha256=image_sha256,
            hybrid_mode=canonical_diag.hybrid_mode,
            classifier_available=canonical_diag.classifier_available,
            canonical_diagnosis=canonical_diag,
            overview=overview,
            visual_observations=canonical_diag.raw_observations,
            evidence=list(canonical_diag.visible_evidence),
            assumptions=list(canonical_diag.assumptions),
            differential=list(canonical_diag.differential),
            gemini_second_opinion=_data_if_present("gemini_second_opinion"),
            farm_context=_data_if_present("farm_context"),
            weather=_data_if_present("weather"),
            remedy_research=_data_if_present("remedy_research"),
            treatment_verification=_data_if_present("treatment_verification"),
            web_search=_data_if_present("web_search"),
            nearby_shops=_data_if_present("nearby_agri_shops"),
            sources=all_sources,
            tool_summary=_summarize_traces(trace),
            tool_trace=trace,
            translation_status=translation_status,
            warnings=list(dict.fromkeys(warnings)),
            unavailable_tools=list(dict.fromkeys(unavailable_tools)),
            timings=timings,
        )

    @staticmethod
    def _build_summary(
        diag: CanonicalVisualDiagnosis,
        gemini_res: ToolResult | None,
    ) -> str:
        if not diag.is_plant:
            return "The uploaded photo does not appear to show a crop leaf or plant; retake showing the symptomatic plant."
        if diag.terminal_hint == "needs_retake":
            return diag.uncertainty_reason or "Image quality is insufficient for diagnosis; please retake the photo."
        if diag.health_status == "healthy":
            return f"{diag.plant} appears visually healthy with no significant foliar lesions observed."
        base = (
            f"{diag.plant}: {diag.possible_diagnosis or diag.condition}."
            if diag.health_status == "unhealthy"
            else f"{diag.plant}: visual findings are uncertain ({diag.condition})."
        )
        if gemini_res and gemini_res.status == "success":
            comp = gemini_res.data.get("comparison_summary")
            if comp:
                base += f" {comp}"
        return base

    @staticmethod
    def _build_treatment_highlights(
        diag: CanonicalVisualDiagnosis,
        results_by_name: dict[str, ToolResult],
    ) -> list[str]:
        if not diag.is_plant or diag.terminal_hint == "needs_retake" or diag.health_status == "healthy":
            return []
        ver = results_by_name.get("treatment_verification")
        if ver and ver.data:
            verified = list(ver.data.get("verified_items") or [])
            safe_notes = list(ver.data.get("safe_guidance") or [])
            return (verified + safe_notes)[:4]
        return [
            f"Consult a local KVK or agronomist before spraying for {diag.plant} ({diag.condition})."
        ]
