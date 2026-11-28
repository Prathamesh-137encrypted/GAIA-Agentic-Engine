"""Abstract FarmDataProvider contract consumed by Agent B and future Agent A tools."""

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
    query_mode: str = "window"
    series: list[dict[str, Any]] = Field(default_factory=list)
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
    chunks: list[dict[str, Any]] = Field(default_factory=list)


class ProviderCoverageResult(BaseModel):
    status: FarmProviderStatus
    reason_code: str | None = None
    message: str | None = None
    farm_id: str
    plot_id: str | None = None
    devices: list[dict[str, Any]] = Field(default_factory=list)
    overall_status: str = "unknown"
    completeness_pct: float | None = None
    missing_readings_count: int = 0
    disabled_sensors: list[str] = Field(default_factory=list)
    missing_windows: list[dict[str, Any]] = Field(default_factory=list)


class FarmDataProvider(ABC):
    """Read-only farm context provider abstraction decoupled from storage implementation."""

    provider_name: str = "base"

    @abstractmethod
    def is_telemetry_configured(self) -> tuple[bool, str | None]:
        """Return (ready, reason_code) for SQL telemetry queries."""

    @abstractmethod
    def is_semantic_configured(self) -> tuple[bool, str | None]:
        """Return (ready, reason_code) for vector/semantic retrieval."""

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
