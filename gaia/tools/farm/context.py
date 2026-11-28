"""Deterministic FarmContextTool coordinating SQL telemetry, coverage, and knowledge retrieval."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.tools.base import BaseTool, ToolResult
from gaia.tools.farm._auth import check_farm_scope
from gaia.tools.farm.coverage import FarmCoverageTool
from gaia.tools.farm.semantic_search import FarmSemanticSearchTool
from gaia.tools.farm.telemetry_query import FarmTelemetryQueryTool

_HISTORICAL_OR_AI_SOURCE_TYPES = frozenset(
    {
        "ai_digest",
        "sensor_digest_llm",
        "sensor_window",
        "sensor_daily",
        "sensor_sessions",
        "diagnosis",
        "agent_finding",
    }
)


class FarmContextInput(BaseModel):
    farm_id: str = Field(min_length=1, max_length=128)
    plot_id: str | None = Field(default=None, max_length=128)
    query: str = Field(default="recent crop observations and field conditions", min_length=2, max_length=300)
    lookback_hours: int = Field(default=72, ge=1, le=720)
    start_time: datetime | None = None
    end_time: datetime | None = None
    sensor_names: list[str] = Field(
        default_factory=lambda: ["temperature", "humidity", "soil_moisture", "mq5", "mq6"]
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


def _parse_iso(val: Any) -> datetime | None:
    if not val:
        return None
    try:
        dt = datetime.fromisoformat(str(val))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class FarmContextTool(BaseTool[FarmContextInput, FarmContextOutput]):
    """Coordinates SQL telemetry, coverage, and knowledge retrieval without mixing measurements and digests."""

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

        end_dt = args.end_time or datetime.now(timezone.utc)
        start_dt = args.start_time or (end_dt - timedelta(hours=args.lookback_hours))
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=timezone.utc)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=timezone.utc)

        # If caller did not pin explicit start/end, check knowledge first for historical diagnosis window extraction
        s_res, s_trace = await self._semantic.execute(
            context,
            {
                "farm_id": args.farm_id,
                "plot_id": args.plot_id,
                "query": args.query,
                "language": context.language,
                "time_start": args.start_time,
                "time_end": args.end_time,
                "top_k": 5,
            },
            purpose_code="farm_context_semantic",
        )
        fallback_warning: str | None = None
        if s_res.status == "unavailable" and s_res.reason_code == "embedding_model_not_configured":
            fallback_warning = (
                f"{s_res.tool_name} ({s_res.reason_code}): {s_res.message} "
                "Fell back to PostgreSQL lexical retrieval for farm knowledge."
            )
            s_res, s_trace = await self._semantic.execute(
                context,
                {
                    "farm_id": args.farm_id,
                    "plot_id": args.plot_id,
                    "query": args.query,
                    "language": context.language,
                    "retrieval_mode": "lexical",
                    "time_start": args.start_time,
                    "time_end": args.end_time,
                    "top_k": 5,
                },
                purpose_code="farm_context_lexical_fallback",
            )

        # Extract diagnosis time window automatically if diagnosis chunk fell outside default lookback
        if args.start_time is None and args.end_time is None and s_res.data:
            diag_times = [
                (_parse_iso(c.get("time_start")), _parse_iso(c.get("time_end")))
                for c in (s_res.data.get("chunks") or [])
                if str(c.get("source_type") or "").lower() == "diagnosis"
            ]
            diag_ts = [ts for ts, _ in diag_times if ts is not None]
            if diag_ts and diag_ts[0] < start_dt:
                anchor = diag_ts[0]
                start_dt = anchor - timedelta(hours=min(args.lookback_hours, 24))
                end_dt = max(end_dt, anchor + timedelta(hours=6))

        sensor_names = args.sensor_names or ["temperature", "humidity", "soil_moisture", "mq5", "mq6"]
        (t_res, _), (c_res, _) = await asyncio.gather(
            self._telemetry.execute(
                context,
                {
                    "farm_id": args.farm_id,
                    "plot_id": args.plot_id,
                    "sensor_names": sensor_names,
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
        )

        if all(r.status == "unavailable" for r in (t_res, c_res, s_res)):
            root_reason = t_res.reason_code or c_res.reason_code or s_res.reason_code or "farm_db_not_configured"
            return ToolResult(
                tool_name=self.name,
                status="unavailable",
                reason_code=root_reason,
                message=t_res.message or "Farm data provider and schema mappings are not configured.",
            )

        warnings: list[str] = []
        if fallback_warning:
            warnings.append(fallback_warning)
        for r in (t_res, c_res, s_res):
            if r.status in {"unavailable", "error"} and r.message:
                warnings.append(f"{r.tool_name} ({r.reason_code or r.status}): {r.message}")
        if s_res.data and s_res.data.get("warnings"):
            warnings.extend(s_res.data["warnings"])

        chunks_plain: list[dict[str, Any]] = []
        summaries: list[dict[str, Any]] = []
        for chunk in (s_res.data.get("chunks") or []) if s_res.data else []:
            stype = str(chunk.get("source_type") or "").lower()
            if stype in _HISTORICAL_OR_AI_SOURCE_TYPES or any(
                k in stype for k in ("digest", "summary", "history", "observation", "diagnosis")
            ):
                summaries.append(chunk)
            else:
                chunks_plain.append(chunk)

        if c_res.data and c_res.data.get("overall_status") in {"offline", "no_reading", "disabled", "invalid", "unknown"}:
            warnings.append(f"Sensor coverage notice: {c_res.data.get('overall_status')}.")

        out = FarmContextOutput(
            farm_id=args.farm_id,
            plot_id=args.plot_id,
            observation_period={"start": start_dt.isoformat(), "end": end_dt.isoformat()},
            sensor_observations=t_res.data if t_res.status in {"success", "empty"} else None,
            coverage_and_quality=c_res.data if c_res.status in {"success", "empty"} else None,
            historical_summaries=summaries,
            knowledge_chunks=chunks_plain,
            warnings=list(dict.fromkeys(warnings)),
        )
        return ToolResult(
            tool_name=self.name,
            status="success",
            data=out.model_dump(),
            sources=list(s_res.sources),
        )
