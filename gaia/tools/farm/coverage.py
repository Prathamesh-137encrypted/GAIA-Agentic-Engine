"""Farm sensor & rover coverage tool backed by read-only FarmDataProvider."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.providers.farm_data.base import FarmDataProvider
from gaia.tools.base import BaseTool, ToolResult
from gaia.tools.farm._auth import check_farm_scope, check_time_window


class FarmCoverageInput(BaseModel):
    farm_id: str = Field(min_length=1, max_length=128)
    plot_id: str | None = Field(default=None, max_length=128)
    device_id: str | None = Field(default=None, max_length=128)
    start_time: datetime
    end_time: datetime


class FarmCoverageOutput(BaseModel):
    farm_id: str
    plot_id: str | None = None
    devices: list[dict[str, Any]] = Field(default_factory=list)
    overall_status: str = "unknown"
    raw_status_summary: dict[str, int] = Field(default_factory=dict)
    completeness_pct: float | None = None
    missing_readings_count: int = 0
    disabled_count: int = 0
    offline_windows: int = 0
    disabled_sensors: list[str] = Field(default_factory=list)
    currently_disabled_sensors: list[str] = Field(default_factory=list)
    historically_disabled_sensors: list[str] = Field(default_factory=list)
    offline_sensors: list[str] = Field(default_factory=list)
    missing_only_sensors: list[str] = Field(default_factory=list)
    sensor_classifications: list[dict[str, Any]] = Field(default_factory=list)
    missing_windows: list[dict[str, Any]] = Field(default_factory=list)


class FarmCoverageTool(BaseTool[FarmCoverageInput, FarmCoverageOutput]):
    name = "farm_coverage"
    description = "Inspect sensor availability, rover connectivity, disabled sensors, and data completeness."
    input_schema = FarmCoverageInput
    output_schema = FarmCoverageOutput
    timeout_sec = 8.0

    def __init__(self, provider: FarmDataProvider | None = None) -> None:
        self._provider = provider

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        return True, None, None

    async def _run(self, context: AgentContext, args: FarmCoverageInput) -> ToolResult:
        auth_err = check_farm_scope(self.name, context, args.farm_id, args.plot_id)
        if auth_err is not None:
            return auth_err
        range_err = check_time_window(self.name, args.start_time, args.end_time)
        if range_err is not None:
            return range_err

        if self._provider is None:
            return ToolResult(
                tool_name=self.name,
                status="unavailable",
                reason_code="farm_db_not_configured",
                message="FarmDataProvider is not configured for coverage queries.",
            )

        ready, reason = self._provider.is_coverage_configured()
        if not ready:
            return ToolResult(
                tool_name=self.name,
                status="unavailable",
                reason_code=reason or "backend_schema_not_configured",
                message="Backend read-only coverage schema mapping or PostgreSQL URL is not configured.",
            )

        res = await self._provider.get_coverage(
            farm_id=args.farm_id,
            plot_id=args.plot_id,
            device_id=args.device_id,
            start_time=args.start_time,
            end_time=args.end_time,
        )
        if res.status in {"unavailable", "error"}:
            return ToolResult(
                tool_name=self.name,
                status=res.status,
                reason_code=res.reason_code,
                message=res.message,
            )

        out = FarmCoverageOutput(
            farm_id=res.farm_id,
            plot_id=res.plot_id,
            devices=res.devices,
            overall_status=res.overall_status,
            raw_status_summary=res.raw_status_summary,
            completeness_pct=res.completeness_pct,
            missing_readings_count=res.missing_readings_count,
            disabled_count=res.disabled_count,
            offline_windows=res.offline_windows,
            disabled_sensors=res.disabled_sensors,
            currently_disabled_sensors=res.currently_disabled_sensors,
            historically_disabled_sensors=res.historically_disabled_sensors,
            offline_sensors=res.offline_sensors,
            missing_only_sensors=res.missing_only_sensors,
            sensor_classifications=res.sensor_classifications,
            missing_windows=res.missing_windows,
        )
        return ToolResult(
            tool_name=self.name,
            status="success" if res.status == "ok" else "empty",
            reason_code=res.reason_code,
            data=out.model_dump(),
        )
