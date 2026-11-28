"""FarmDataProvider implementations (PostgreSQL read-only & future Backend API adapter)."""

from gaia.providers.farm_data.backend_api import BackendApiFarmDataProvider
from gaia.providers.farm_data.base import (
    FarmDataProvider,
    FarmProviderStatus,
    ProviderCoverageResult,
    ProviderSemanticResult,
    ProviderTelemetryResult,
)
from gaia.providers.farm_data.postgres import PostgresFarmDataProvider, PostgresSchemaMapping

__all__ = [
    "BackendApiFarmDataProvider",
    "FarmDataProvider",
    "FarmProviderStatus",
    "PostgresFarmDataProvider",
    "PostgresSchemaMapping",
    "ProviderCoverageResult",
    "ProviderSemanticResult",
    "ProviderTelemetryResult",
]
