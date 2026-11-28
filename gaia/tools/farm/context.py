"""Deterministic FarmContextTool coordinating SQL telemetry, coverage, and semantic search."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.tools.base import BaseTool, SourceCitation, ToolResult
from gaia.tools.farm._auth import check_farm_scope
from gaia.tools.farm.coverage import FarmCoverageTool
from gaia.tools.farm.semantic_search import FarmSemanticSearchTool
from gaia.tools.farm.telemetry_query import FarmTelemetryQueryTool


class FarmContextInput(BaseModel):
    farm_id: str = Field(min_length=1, max_length=128)
    plot_id: str | None = Field(default=None, max_length=128)
    query: str = Field(default="recent leaf disease and microclimate observations", min_length=2, max_length=300)
    lookback_hours: int = Field(default=72, ge=1, le=720)
    sensor_names: list[str] = Field(
        default_factory=lambda: ["soil_moisture", "air_temperature", "humidity", "rainfall_mm", "leaf_wetness"]
    )


class FarmContextOutput(BaseModel):
    farm_id: str
    plot_id: str | None = None
    observation_period: dict[str, str]
    sensor_observations: dict[str, Any] | None = None
    coverage_and_quality: dict[str, Any] | None = None
    historical_summaries: list[dict[str, Any]] = Field(default_factory=list)
    knowledge_chunks: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class FarmContextTool(BaseTool[FarmContextInput, FarmContextOutput]):
    """Coordinates SQL telemetry, coverage, and vector retrieval without mixing SQL numbers and prose."""

    name = "farm_context"
    description = "Combine authorized SQL sensor observations, coverage, and compatible knowledge chunks."
    input_schema = FarmContextInput
    output_schema = FarmContextOutput
    timeout_sec = 12.0

    def __init__(
        self,
        telemetry_tool: FarmTelemetryQueryTool | None = None,
        semantic_tool: FarmSemanticSearchTool | None = None,
        coverage_tool: FarmCoverageTool | None = None,
    ) -> None:
        self._telemetry = telemetry_tool or FarmTelemetryQueryTool()
        self._semantic = semantic_tool or FarmSemanticSearchTool()
        self._coverage = coverage_tool or FarmCoverageTool()

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        return True, None, None

    async def _run(self, context: AgentContext, args: FarmContextInput) -> ToolResult:
        auth_err = check_farm_scope(self.name, context, args.farm_id, args.plot_id)
        if auth_err is not None:
            return auth_err

        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(hours=args.lookback_hours)

        (t_res, _), (c_res, _), (s_res, _) = await asyncio.gather(
            self._telemetry.execute(
                context,
                {
                    "farm_id": args.farm_id,
                    "plot_id": args.plot_id,
                    "sensor_names": args.sensor_names,
                    "start_time": start_dt,
                    "end_time": end_dt,
                    "aggregate": "summary",
                },
                purpose_code="farm_context_telemetry",
            ),
            self._coverage.execute(
                context,
                {
                    "farm_id": args.farm_id,
                    "plot_id": args.plot_id,
                    "device_id": context.authorized_device_id,
                    "start_time": start_dt,
                    "end_time": end_dt,
                },
                purpose_code="farm_context_coverage",
            ),
            self._semantic.execute(
                context,
                {
                    "farm_id": args.farm_id,
                    "plot_id": args.plot_id,
                    "query": args.query,
                    "time_start": start_dt,
                    "time_end": end_dt,
                    "top_k": 5,
                },
                purpose_code="farm_context_semantic",
            ),
        )

        # If ALL sub-tools are unavailable, report the root unavailability reason cleanly
        if all(r.status == "unavailable" for r in (t_res, c_res, s_res)):
            root_reason = t_res.reason_code or c_res.reason_code or s_res.reason_code or "farm_db_not_configured"
            return ToolResult(
                tool_name=self.name,
                status="unavailable",
                reason_code=root_reason,
                message=t_res.message or "Farm data provider and schema mappings are not configured.",
            )

        warnings: list[str] = []
        for r in (t_res, c_res, s_res):
            if r.status in {"unavailable", "error"} and r.message:
                warnings.append(f"{r.tool_name} ({r.reason_code or r.status}): {r.message}")

        chunks_plain: list[dict[str, Any]] = []
        summaries: list[dict[str, Any]] = []
        for chunk in (s_res.data.get("chunks") or []) if s_res.data else []:
            stype = str(chunk.get("source_type") or "").lower()
            if "digest" in stype or "summary" in stype or "history" in stype or "observation" in stype:
                summaries.append(chunk)
            else:
                chunks_plain.append(chunk)

        if c_res.data and c_res.data.get("overall_status") in {"offline", "no_reading", "disabled", "unknown"}:
            warnings.append(f"Sensor coverage notice: {c_res.data.get('overall_status')}.")

        out = FarmContextOutput(
            farm_id=args.farm_id,
            plot_id=args.plot_id,
            observation_period={"start": start_dt.isoformat(), "end": end_dt.isoformat()},
            sensor_observations=t_res.data if t_res.status in {"success", "empty"} else None,
            coverage_and_quality=c_res.data if c_res.status in {"success", "empty"} else None,
            historical_summaries=summaries,
            knowledge_chunks=chunks_plain,
            warnings=warnings,
        )
        citations: list[SourceCitation] = list(s_res.sources)
        return ToolResult(
            tool_name=self.name,
            status="success",
            data=out.model_dump(),
            sources=citations,
        )
