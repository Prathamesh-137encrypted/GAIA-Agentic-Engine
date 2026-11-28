"""Future optional HTTP BackendApiFarmDataProvider adapter stub."""

from __future__ import annotations

from datetime import datetime

from gaia.providers.farm_data.base import (
    FarmDataProvider,
    ProviderCoverageResult,
    ProviderSemanticResult,
    ProviderTelemetryResult,
)


class BackendApiFarmDataProvider(FarmDataProvider):
    """Reserved adapter interface for future HTTP farm-data calls to the GAIA Backend."""

    provider_name = "backend_api"

    def __init__(self, *, backend_service_url: str | None = None) -> None:
        self._base_url = backend_service_url

    def is_telemetry_configured(self) -> tuple[bool, str | None]:
        return False, "backend_api_farm_provider_not_implemented"

    def is_semantic_configured(self) -> tuple[bool, str | None]:
        return False, "backend_api_farm_provider_not_implemented"

    def is_coverage_configured(self) -> tuple[bool, str | None]:
        return False, "backend_api_farm_provider_not_implemented"

    async def check_connection(self) -> tuple[bool, str | None]:
        return False, "backend_api_farm_provider_not_implemented"

    async def query_telemetry(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        sensor_names: list[str],
        start_time: datetime,
        end_time: datetime,
        aggregate: str,
        window_minutes: int | None,
    ) -> ProviderTelemetryResult:
        return ProviderTelemetryResult(
            status="unavailable",
            reason_code="backend_api_farm_provider_not_implemented",
            message="BackendApiFarmDataProvider is reserved for a future integration.",
            farm_id=farm_id,
            plot_id=plot_id,
        )

    async def semantic_search(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        query_vector: list[float],
        embedding_model: str,
        embedding_version: str,
        distance_metric: str,
        source_types: list[str] | None,
        time_start: datetime | None,
        time_end: datetime | None,
        top_k: int,
    ) -> ProviderSemanticResult:
        return ProviderSemanticResult(
            status="unavailable",
            reason_code="backend_api_farm_provider_not_implemented",
            message="BackendApiFarmDataProvider is reserved for a future integration.",
            farm_id=farm_id,
            plot_id=plot_id,
        )

    async def get_coverage(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        device_id: str | None,
        start_time: datetime,
        end_time: datetime,
    ) -> ProviderCoverageResult:
        return ProviderCoverageResult(
            status="unavailable",
            reason_code="backend_api_farm_provider_not_implemented",
            message="BackendApiFarmDataProvider is reserved for a future integration.",
            farm_id=farm_id,
            plot_id=plot_id,
        )
