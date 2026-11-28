"""Parameterized SQL farm telemetry query tool backed by FarmDataProvider."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from gaia.agents.agent_context import AgentContext
from gaia.providers.farm_data.base import FarmDataProvider
from gaia.tools.base import BaseTool, ToolResult
from gaia.tools.farm._auth import check_farm_scope, check_time_window

ALLOWLISTED_SENSORS: frozenset[str] = frozenset(
    {
        "soil_moisture",
        "air_temperature",
        "humidity",
        "rainfall_mm",
        "soil_ec",
        "soil_ph",
        "leaf_wetness",
        "light_lux",
    }
)


class FarmTelemetryQueryInput(BaseModel):
    farm_id: str = Field(min_length=1, max_length=128)
    plot_id: str | None = Field(default=None, max_length=128)
    sensor_names: list[str] = Field(min_length=1, max_length=8)
    start_time: datetime
    end_time: datetime
    aggregate: Literal[
        "raw", "avg", "mean", "min", "max", "stddev", "count", "first", "last", "summary"
    ] = "summary"
    window_minutes: int | None = Field(default=None, ge=5, le=1440)

    @field_validator("sensor_names")
    @classmethod
    def _validate_sensors(cls, v: list[str]) -> list[str]:
        bad = [s for s in v if s not in ALLOWLISTED_SENSORS]
        if bad:
            raise ValueError(f"Unsupported sensors requested: {bad}")
        return list(dict.fromkeys(v))


class FarmTelemetryQueryOutput(BaseModel):
    farm_id: str
    plot_id: str | None = None
    query_mode: str = "summary"
    series: list[dict[str, Any]] = Field(default_factory=list)
    coverage_status: str = "unknown"
    timezone: str = "UTC"
    observation_count: int = 0
    time_coverage: dict[str, str | None] = Field(default_factory=dict)


class FarmTelemetryQueryTool(BaseTool[FarmTelemetryQueryInput, FarmTelemetryQueryOutput]):
    name = "farm_telemetry_query"
    description = "Retrieve exact SQL sensor aggregates or raw readings via read-only FarmDataProvider."
    input_schema = FarmTelemetryQueryInput
    output_schema = FarmTelemetryQueryOutput
    timeout_sec = 8.0

    def __init__(self, provider: FarmDataProvider | None = None) -> None:
        self._provider = provider

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        # Let _run verify tenant authorization and date bounds before provider checks
        return True, None, None

    async def _run(self, context: AgentContext, args: FarmTelemetryQueryInput) -> ToolResult:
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
                message="FarmDataProvider is not configured for telemetry SQL queries.",
            )

        ready, reason = self._provider.is_telemetry_configured()
        if not ready:
            return ToolResult(
                tool_name=self.name,
                status="unavailable",
                reason_code=reason or "backend_schema_not_configured",
                message="Backend read-only telemetry schema mapping or PostgreSQL URL is not configured.",
            )

        res = await self._provider.query_telemetry(
            farm_id=args.farm_id,
            plot_id=args.plot_id,
            sensor_names=args.sensor_names,
            start_time=args.start_time,
            end_time=args.end_time,
            aggregate=args.aggregate,
            window_minutes=args.window_minutes,
        )
        if res.status in {"unavailable", "error"}:
            return ToolResult(
                tool_name=self.name,
                status=res.status,
                reason_code=res.reason_code,
                message=res.message,
            )

        out = FarmTelemetryQueryOutput(
            farm_id=res.farm_id,
            plot_id=res.plot_id,
            query_mode=res.query_mode,
            series=res.series,
            coverage_status=res.coverage_status,
            timezone=res.timezone,
            observation_count=res.observation_count,
            time_coverage=res.time_coverage,
        )
        return ToolResult(
            tool_name=self.name,
            status="success" if res.status == "ok" else "empty",
            reason_code=res.reason_code,
            data=out.model_dump(),
        )
