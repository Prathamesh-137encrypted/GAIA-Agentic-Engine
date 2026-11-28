"""Abstract FarmDataProvider contract consumed by Agent A and Agent B shared tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

FarmProviderStatus = Literal["ok", "empty", "unavailable", "error"]


class ProviderTelemetryResult(BaseModel):
    status: FarmProviderStatus
    reason_code: str | None = None
    message: str | None = None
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


class ProviderSemanticResult(BaseModel):
    status: FarmProviderStatus
    reason_code: str | None = None
    message: str | None = None
    farm_id: str
    plot_id: str | None = None
    embedding_model: str | None = None
    embedding_version: str | None = None
    vector_used: bool = False
    lexical_used: bool = False
    lexical_capability: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    chunks: list[dict[str, Any]] = Field(default_factory=list)


class ProviderCoverageResult(BaseModel):
    status: FarmProviderStatus
    reason_code: str | None = None
    message: str | None = None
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


class FarmDataProvider(ABC):
    """Read-only farm context provider abstraction decoupled from storage implementation."""

    provider_name: str = "base"

    @abstractmethod
    def is_telemetry_configured(self) -> tuple[bool, str | None]:
        """Return (ready, reason_code) for SQL telemetry queries (raw and/or precomputed windows)."""

    def is_raw_telemetry_configured(self) -> tuple[bool, str | None]:
        """Return (ready, reason_code) specifically for raw telemetry readings view."""
        return self.is_telemetry_configured()

    def is_windows_configured(self) -> tuple[bool, str | None]:
        """Return (ready, reason_code) specifically for precomputed sensor windows view."""
        return False, "windows_schema_not_configured"

    @abstractmethod
    def is_semantic_configured(self) -> tuple[bool, str | None]:
        """Return (ready, reason_code) for pgvector semantic retrieval."""

    def is_lexical_configured(self) -> tuple[bool, str | None]:
        """Return (ready, reason_code) for PostgreSQL FTS/trigram lexical retrieval."""
        return False, "lexical_schema_not_configured"

    @abstractmethod
    def is_coverage_configured(self) -> tuple[bool, str | None]:
        """Return (ready, reason_code) for coverage/connectivity retrieval."""

    @abstractmethod
    async def check_connection(self) -> tuple[bool, str | None]:
        """Verify provider connectivity cleanly for readiness reporting."""

    @abstractmethod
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
        """Query exact structured telemetry via approved read-only source."""

    @abstractmethod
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
        """Retrieve farm-scoped knowledge chunks using compatible vector similarity."""

    async def lexical_search(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        query_text: str,
        language: str = "en",
        source_types: list[str] | None = None,
        time_start: datetime | None = None,
        time_end: datetime | None = None,
        top_k: int = 5,
    ) -> ProviderSemanticResult:
        """Optional read-only PostgreSQL FTS + trigram lexical retrieval."""
        return ProviderSemanticResult(
            status="unavailable",
            reason_code="lexical_not_supported",
            message="Provider does not implement read-only lexical retrieval.",
            farm_id=farm_id,
            plot_id=plot_id,
        )

    async def hybrid_search(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        query_text: str,
        language: str = "en",
        query_vector: list[float] | None = None,
        embedding_model: str | None = None,
        embedding_version: str | None = None,
        embedding_dimensions: int | None = None,
        distance_metric: str = "cosine",
        source_types: list[str] | None = None,
        time_start: datetime | None = None,
        time_end: datetime | None = None,
        top_k: int = 5,
    ) -> ProviderSemanticResult:
        """Combine vector + lexical retrieval via RRF when both are configured."""
        if query_vector is not None and embedding_model and embedding_version:
            return await self.semantic_search(
                farm_id=farm_id,
                plot_id=plot_id,
                query_vector=query_vector,
                embedding_model=embedding_model,
                embedding_version=embedding_version,
                distance_metric=distance_metric,
                source_types=source_types,
                time_start=time_start,
                time_end=time_end,
                top_k=top_k,
            )
        return ProviderSemanticResult(
            status="unavailable",
            reason_code="embedding_model_not_configured",
            farm_id=farm_id,
            plot_id=plot_id,
        )

    @abstractmethod
    async def get_coverage(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        device_id: str | None,
        start_time: datetime,
        end_time: datetime,
    ) -> ProviderCoverageResult:
        """Retrieve sensor availability, connectivity, disabled sensors, and completeness."""
