"""Parameterized SQL farm telemetry query tool backed by FarmDataProvider."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from gaia.agents.agent_context import AgentContext
from gaia.providers.farm_data.base import FarmDataProvider
from gaia.tools.base import BaseTool, ToolResult
from gaia.tools.farm._auth import check_farm_scope, check_time_window

# Canonical sensor registry matching GAIA Backend (`app/domain/sensors/registry.py`)
ALLOWLISTED_SENSORS: frozenset[str] = frozenset(
    {
        "temperature",
        "humidity",
        "soil_moisture",
        "soil_moisture_adc",
        "mq2",
        "mq5",
        "mq6",
        "distance_cm",
        "battery_v",
    }
)

SENSOR_ALIASES: dict[str, str] = {
    "temp": "temperature",
    "temperature_c": "temperature",
    "dht11_temp": "temperature",
    "dht11_temperature": "temperature",
    "air_temperature": "temperature",
    "hum": "humidity",
    "humidity_pct": "humidity",
    "rh": "humidity",
    "dht11_humidity": "humidity",
    "soil": "soil_moisture",
    "soil_pct": "soil_moisture",
    "soilmoisture": "soil_moisture",
    "soil_raw": "soil_moisture_adc",
    "soil_adc": "soil_moisture_adc",
    "soil_moisture_raw": "soil_moisture_adc",
    "mq_2": "mq2",
    "mq2_gas": "mq2",
    "mq_5": "mq5",
    "mq5_gas": "mq5",
    "mq_6": "mq6",
    "mq6_gas": "mq6",
    "distance": "distance_cm",
    "ultrasonic": "distance_cm",
    "ultrasonic_cm": "distance_cm",
    "obstacle_distance": "distance_cm",
    "battery": "battery_v",
    "batt_v": "battery_v",
}


def normalize_sensor_key(raw_key: str) -> str | None:
    """Resolve Backend aliases into canonical sensors; return None if unsupported."""
    cleaned = raw_key.strip().lower().replace("-", "_").replace(" ", "_")
    canonical = SENSOR_ALIASES.get(cleaned, cleaned)
    return canonical if canonical in ALLOWLISTED_SENSORS else None


class FarmTelemetryQueryInput(BaseModel):
    farm_id: str = Field(min_length=1, max_length=128)
    plot_id: str | None = Field(default=None, max_length=128)
    sensor_names: list[str] = Field(min_length=1, max_length=9)
    start_time: datetime
    end_time: datetime
    aggregate: Literal[
        "raw", "avg", "mean", "min", "max", "stddev", "count", "first", "last", "summary"
    ] = "summary"
    window_minutes: int | None = Field(default=None, ge=5, le=1440)

    @field_validator("sensor_names")
    @classmethod
    def _validate_sensors(cls, v: list[str]) -> list[str]:
        normalized: list[str] = []
        bad: list[str] = []
        for raw in v:
            canon = normalize_sensor_key(raw)
            if canon is None:
                bad.append(raw)
            else:
                normalized.append(canon)
        if bad:
            raise ValueError(f"Unsupported sensors requested: {bad}")
        return list(dict.fromkeys(normalized))


class FarmTelemetryQueryOutput(BaseModel):
    farm_id: str
    plot_id: str | None = None
    query_mode: str = "summary"
    series: list[dict[str, Any]] = Field(default_factory=list)
    authoritative_summaries: list[dict[str, Any]] = Field(default_factory=list)
    aggregation_notes: dict[str, Any] = Field(default_factory=dict)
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
            authoritative_summaries=res.authoritative_summaries,
            aggregation_notes=res.aggregation_notes,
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
