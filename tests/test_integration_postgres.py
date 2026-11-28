r"""Opt-in integration test for read-only PostgreSQL + pgvector connectivity.

Run manually when a PostgreSQL instance is configured:
  GAIA_RUN_PG_INTEGRATION=1 GAIA_FARM_DATABASE_URL="postgresql+psycopg://..." P:\gaia\venv\Scripts\python.exe -m pytest -m integration -k postgres
"""

from __future__ import annotations

import asyncio
import os

import pytest

from gaia.config import get_settings
from gaia.providers.farm_data.postgres import PostgresFarmDataProvider


@pytest.mark.integration
def test_live_postgres_readonly_connectivity() -> None:
    if os.getenv("GAIA_RUN_PG_INTEGRATION") != "1" or not os.getenv("GAIA_FARM_DATABASE_URL"):
        pytest.skip("Set GAIA_RUN_PG_INTEGRATION=1 and GAIA_FARM_DATABASE_URL to run PostgreSQL integration check.")

    settings = get_settings()
    prov = PostgresFarmDataProvider(
        database_url=settings.farm_database_url,
        schema=settings.farm_schema,
        statement_timeout_ms=settings.farm_db_statement_timeout_ms,
        enable_rls_context=settings.farm_db_enable_rls,
    )
    try:
        connected, reason = asyncio.run(prov.check_connection())
        assert connected is True, f"PostgreSQL connection failed: {reason}"
    finally:
        prov.dispose()
