"""Farm weather tool anchored strictly to registered farm coordinates (never mobile GPS)."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.tools.base import BaseTool, ToolResult


class WeatherProviderProtocol(Protocol):
    async def fetch_weather(
        self,
        *,
        latitude: float,
        longitude: float,
        horizon_hours: int,
    ) -> dict[str, Any]:
        """Fetch current & forecast weather for farm coordinates."""


class WeatherInput(BaseModel):
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    horizon_hours: int = Field(default=48, ge=1, le=168)


class WeatherOutput(BaseModel):
    latitude: float
    longitude: float
    horizon_hours: int
    temperature_c: float | None = None
    humidity_pct: float | None = None
    rainfall_mm: float | None = None
    wind_kmh: float | None = None
    observed_at: str | None = None
    forecast_summary: str | None = None
    forecast_window_hours: int = 48
    context_caveat: str = "Weather provides environmental context only; it does not prove disease causation."


class WeatherTool(BaseTool[WeatherInput, WeatherOutput]):
    name = "weather"
    description = "Fetch weather observations/forecast using registered farm coordinates."
    input_schema = WeatherInput
    output_schema = WeatherOutput
    timeout_sec = 10.0

    def __init__(self, provider: WeatherProviderProtocol | None = None) -> None:
        self._provider = provider

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        if context.registered_farm_location is None:
            return False, "farm_location_not_configured", "Registered farm coordinates are unavailable."
        if self._provider is None:
            return False, "provider_not_configured", "Weather provider is not configured."
        return True, None, None

    async def _run(self, context: AgentContext, args: WeatherInput) -> ToolResult:
        farm_loc = context.registered_farm_location
        assert farm_loc is not None and self._provider is not None
        if abs(args.latitude - farm_loc.latitude) > 1e-5 or abs(args.longitude - farm_loc.longitude) > 1e-5:
            return ToolResult(
                tool_name=self.name,
                status="error",
                reason_code="farm_location_mismatch",
                message="Weather requests must use the registered farm location rather than mobile GPS.",
            )
        raw = await self._provider.fetch_weather(
            latitude=farm_loc.latitude,
            longitude=farm_loc.longitude,
            horizon_hours=args.horizon_hours,
        )
        out = WeatherOutput(
            latitude=farm_loc.latitude,
            longitude=farm_loc.longitude,
            horizon_hours=args.horizon_hours,
            temperature_c=raw.get("temperature_c"),
            humidity_pct=raw.get("humidity_pct"),
            rainfall_mm=raw.get("rainfall_mm"),
            wind_kmh=raw.get("wind_kmh"),
            observed_at=raw.get("observed_at"),
            forecast_summary=raw.get("forecast_summary"),
            forecast_window_hours=args.horizon_hours,
        )
        return ToolResult(tool_name=self.name, status="success", data=out.model_dump())
