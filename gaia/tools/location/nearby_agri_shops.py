"""Nearby agricultural shop lookup using mobile GPS (never fabricated or inferred)."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.tools.base import BaseTool, SourceCitation, ToolResult


class PlacesProviderProtocol(Protocol):
    async def find_nearby_shops(
        self,
        *,
        latitude: float,
        longitude: float,
        radius_m: int,
        categories: list[str],
    ) -> list[dict[str, Any]]:
        """Return real agricultural dealer listings near mobile coordinates."""


class NearbyAgriShopsInput(BaseModel):
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    radius_m: int = Field(default=10000, ge=500, le=50000)
    categories: list[str] = Field(default_factory=lambda: ["agricultural_supply", "fertilizer", "seeds", "kvk"])


class NearbyAgriShopsOutput(BaseModel):
    shops: list[dict[str, Any]] = Field(default_factory=list)
    stock_disclaimer: str = "Live product stock availability is not confirmed unless explicitly reported by a dealer."


class NearbyAgriShopsTool(BaseTool[NearbyAgriShopsInput, NearbyAgriShopsOutput]):
    name = "nearby_agri_shops"
    description = "Locate nearby agricultural supply dealers using explicit mobile GPS coordinates."
    input_schema = NearbyAgriShopsInput
    output_schema = NearbyAgriShopsOutput
    timeout_sec = 10.0

    def __init__(self, provider: PlacesProviderProtocol | None = None) -> None:
        self._provider = provider

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        if context.mobile_location is None:
            return False, "location_not_provided", "Mobile GPS location was not provided."
        if self._provider is None:
            return False, "provider_not_configured", "Nearby agricultural shops provider is not configured."
        return True, None, None

    async def execute(self, context: AgentContext, raw_args: dict[str, Any] | BaseModel, *, purpose_code: str = "", timeout_sec: float | None = None):
        # Return explicit 'skipped' when mobile GPS is absent before provider checks
        if context.mobile_location is None:
            res = ToolResult(
                tool_name=self.name,
                status="skipped",
                reason_code="location_not_provided",
                message="Nearby agricultural shop search skipped because mobile GPS was not provided.",
            )
            from datetime import datetime, timezone
            from gaia.tools.base import ToolTraceEntry

            now_iso = datetime.now(timezone.utc).isoformat()
            trace = ToolTraceEntry(
                tool_name=self.name,
                purpose_code=purpose_code or "missing_mobile_gps",
                status="skipped",
                reason_code="location_not_provided",
                started_at=now_iso,
                ended_at=now_iso,
                duration_ms=0.0,
            )
            return res, trace
        return await super().execute(context, raw_args, purpose_code=purpose_code, timeout_sec=timeout_sec)

    async def _run(self, context: AgentContext, args: NearbyAgriShopsInput) -> ToolResult:
        mob = context.mobile_location
        assert mob is not None and self._provider is not None
        if abs(args.latitude - mob.latitude) > 1e-5 or abs(args.longitude - mob.longitude) > 1e-5:
            return ToolResult(
                tool_name=self.name,
                status="error",
                reason_code="invalid_location",
                message="Shop search coordinates must match validated mobile_location.",
            )
        raw_shops = await self._provider.find_nearby_shops(
            latitude=mob.latitude,
            longitude=mob.longitude,
            radius_m=args.radius_m,
            categories=args.categories,
        )
        shops: list[dict[str, Any]] = []
        citations: list[SourceCitation] = []
        for idx, item in enumerate(raw_shops):
            name = str(item.get("name") or "").strip()
            addr = str(item.get("address") or "").strip()
            if not name:
                continue
            sid = f"shop_{idx + 1}"
            entry = {
                "source_id": sid,
                "name": name,
                "address": addr,
                "distance_m": item.get("distance_m"),
                "contact": item.get("contact"),
                "website": item.get("website"),
                "attribution": item.get("attribution"),
                "live_stock_verified": False,
            }
            shops.append(entry)
            if item.get("website"):
                citations.append(
                    SourceCitation(
                        source_id=sid,
                        title=name,
                        url=str(item["website"]),
                        source_type="places",
                        untrusted_reference=True,
                    )
                )

        status = "success" if shops else "empty"
        return ToolResult(
            tool_name=self.name,
            status=status,  # type: ignore[arg-type]
            reason_code=None if shops else "no_nearby_shops_found",
            data=NearbyAgriShopsOutput(shops=shops).model_dump(),
            sources=citations,
        )
