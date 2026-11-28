"""Read-only SQLAlchemy Core PostgreSQL + pgvector FarmDataProvider.

Notes:
- Zero Backend ORM models, tables, or migrations live here.
- All view/table and column names come strictly from `PostgresSchemaMapping` (unconfigured by
  default until Backend deployment supplies approved read-only mappings).
- Supports all four Backend views independently:
  1. `agent_raw_telemetry_v` (`telemetry_*`)
  2. `agent_sensor_windows_v` (`windows_*`) — precomputed aggregates without needing PG 14 date_bin()
  3. `agent_sensor_coverage_v` (`coverage_*`)
  4. `agent_knowledge_chunks_v` (`knowledge_*`) — pgvector + FTS/trigram hybrid retrieval with RRF
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, model_validator
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from gaia.providers.farm_data.base import (
    FarmDataProvider,
    ProviderCoverageResult,
    ProviderSemanticResult,
    ProviderTelemetryResult,
)
from gaia.tools.base import sanitize_text

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?$")
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE|GRANT|REVOKE|COPY|EXECUTE)\b|;",
    flags=re.IGNORECASE,
)

_DISTANCE_OPS = {
    "cosine": "<=>",
    "l2": "<->",
    "inner_product": "<#>",
}

RRF_K = 60

LANGUAGE_LEXICAL_CAPABILITY: dict[str, dict[str, Any]] = {
    "en": {
        "stemmer_available": True,
        "pg_fts_config": "english",
        "supports_unicode_tokens": True,
        "notes": "PostgreSQL English snowball stemmer + pg_trgm.",
    },
    "mr": {
        "stemmer_available": False,
        "pg_fts_config": "simple",
        "supports_unicode_tokens": True,
        "notes": "No native PostgreSQL Marathi stemmer; uses 'simple' tokenization and pg_trgm.",
    },
    "hi": {
        "stemmer_available": False,
        "pg_fts_config": "simple",
        "supports_unicode_tokens": True,
        "notes": "No native PostgreSQL Hindi stemmer; uses 'simple' tokenization and pg_trgm.",
    },
    "ta": {
        "stemmer_available": False,
        "pg_fts_config": "simple",
        "supports_unicode_tokens": True,
        "notes": "No native PostgreSQL Tamil stemmer; uses 'simple' tokenization and pg_trgm.",
    },
    "kn": {
        "stemmer_available": False,
        "pg_fts_config": "simple",
        "supports_unicode_tokens": True,
        "notes": "No native PostgreSQL Kannada stemmer; uses 'simple' tokenization and pg_trgm.",
    },
}


def _validate_ident(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if not _SAFE_IDENT_RE.fullmatch(cleaned):
        raise ValueError(f"Unsafe or invalid SQL identifier: {value!r}")
    return cleaned


def _quote_ident(ident: str) -> str:
    return ".".join(f'"{part}"' for part in ident.split("."))


def _assert_select_only(sql: str) -> None:
    stripped = sql.strip()
    if not stripped.upper().startswith("SELECT "):
        raise PermissionError("Only SELECT queries are permitted on read-only FarmDataProvider.")
    if _FORBIDDEN_SQL_RE.search(stripped):
        raise PermissionError("Forbidden SQL keyword or multi-statement detected in read-only query.")


def _sanitize_db_error(exc: Exception) -> str:
    msg = sanitize_text(f"{type(exc).__name__}: {exc}", max_len=240)
    return re.sub(r"postgresql(?:\+\w+)?://[^\s]+", "postgresql://[REDACTED]", msg)


def _as_utc(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo else val.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(val))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class PostgresSchemaMapping(BaseModel):
    """Configurable read-only view/table & column mapping aligned to Backend views."""

    # 1. Raw Telemetry view & columns (agent_raw_telemetry_v)
    telemetry_view: str | None = None
    telemetry_farm_col: str | None = None
    telemetry_plot_col: str | None = None
    telemetry_device_col: str | None = None
    telemetry_sensor_col: str | None = None
    telemetry_time_col: str | None = None
    telemetry_value_col: str | None = None
    telemetry_unit_col: str | None = None
    telemetry_quality_col: str | None = None
    telemetry_calibration_col: str | None = None
    telemetry_metadata_col: str | None = None

    # 2. Precomputed Sensor Windows view & columns (agent_sensor_windows_v)
    windows_view: str | None = None
    windows_farm_col: str | None = None
    windows_plot_col: str | None = None
    windows_device_col: str | None = None
    windows_sensor_col: str | None = None
    windows_start_col: str | None = None
    windows_end_col: str | None = None
    windows_count_col: str | None = None
    windows_min_col: str | None = None
    windows_max_col: str | None = None
    windows_avg_col: str | None = None
    windows_std_col: str | None = None
    windows_first_col: str | None = None
    windows_last_col: str | None = None
    windows_min_ts_col: str | None = None
    windows_max_ts_col: str | None = None
    windows_unit_col: str | None = None
    windows_quality_col: str | None = None
    windows_metadata_col: str | None = None

    # 3. Coverage / device status view & columns (agent_sensor_coverage_v)
    coverage_view: str | None = None
    coverage_farm_col: str | None = None
    coverage_plot_col: str | None = None
    coverage_device_col: str | None = None
    coverage_sensor_col: str | None = None
    coverage_status_col: str | None = None
    coverage_raw_status_col: str | None = None
    coverage_last_seen_col: str | None = None
    coverage_completeness_col: str | None = None
    coverage_missing_count_col: str | None = None
    coverage_disabled_col: str | None = None
    coverage_disabled_count_col: str | None = None
    coverage_offline_windows_col: str | None = None
    coverage_time_col: str | None = None

    # 4. Knowledge / pgvector + FTS view & columns (agent_knowledge_chunks_v)
    knowledge_view: str | None = None
    knowledge_id_col: str | None = None
    knowledge_farm_col: str | None = None
    knowledge_plot_col: str | None = None
    knowledge_source_type_col: str | None = None
    knowledge_source_id_col: str | None = None
    knowledge_title_col: str | None = None
    knowledge_content_col: str | None = None
    knowledge_embedding_col: str | None = None
    knowledge_embedding_model_col: str | None = None
    knowledge_embedding_version_col: str | None = None
    knowledge_embedding_dimensions_col: str | None = None
    knowledge_language_col: str | None = None
    knowledge_time_col: str | None = None
    knowledge_time_end_col: str | None = None
    knowledge_metadata_col: str | None = None

    @model_validator(mode="after")
    def _validate_all_identifiers(self) -> PostgresSchemaMapping:
        for fname in type(self).model_fields:
            setattr(self, fname, _validate_ident(getattr(self, fname)))
        return self

    def is_raw_telemetry_ready(self) -> bool:
        return all(
            [
                self.telemetry_view,
                self.telemetry_farm_col,
                self.telemetry_sensor_col,
                self.telemetry_time_col,
                self.telemetry_value_col,
            ]
        )

    def is_windows_ready(self) -> bool:
        return all(
            [
                self.windows_view,
                self.windows_farm_col,
                self.windows_sensor_col,
                self.windows_start_col,
                self.windows_end_col,
                self.windows_count_col,
                self.windows_avg_col,
            ]
        )

    def is_telemetry_ready(self) -> bool:
        return self.is_raw_telemetry_ready() or self.is_windows_ready()

    def is_coverage_ready(self) -> bool:
        return all([self.coverage_view, self.coverage_farm_col, self.coverage_status_col])

    def is_lexical_ready(self) -> bool:
        return all(
            [
                self.knowledge_view,
                self.knowledge_id_col,
                self.knowledge_farm_col,
                self.knowledge_content_col,
            ]
        )

    def is_semantic_ready(self) -> bool:
        return self.is_lexical_ready() and bool(self.knowledge_embedding_col)


class PostgresFarmDataProvider(FarmDataProvider):
    """SQLAlchemy Core read-only PostgreSQL + pgvector farm provider."""

    provider_name = "postgres"

    def __init__(
        self,
        *,
        database_url: str | None,
        schema: PostgresSchemaMapping | None = None,
        pool_size: int = 4,
        max_overflow: int = 2,
        statement_timeout_ms: int = 5000,
        enable_rls_context: bool = True,
        engine: Engine | None = None,
    ) -> None:
        self._database_url = database_url.strip() if database_url else None
        self._schema = schema or PostgresSchemaMapping()
        self._pool_size = max(1, pool_size)
        self._max_overflow = max(0, max_overflow)
        self._statement_timeout_ms = max(250, min(int(statement_timeout_ms), 60_000))
        self._enable_rls_context = enable_rls_context
        self._engine: Engine | None = engine

        if self._engine is None and self._database_url:
            parsed = make_url(self._database_url)
            backend = parsed.get_backend_name()
            if not backend.startswith("postgresql"):
                raise ValueError(
                    f"GAIA_FARM_DATABASE_URL must use a PostgreSQL driver, got {backend!r}."
                )
            self._engine = create_engine(
                self._database_url,
                future=True,
                pool_size=self._pool_size,
                max_overflow=self._max_overflow,
                pool_timeout=10,
                pool_recycle=1800,
                pool_pre_ping=True,
            )

    @property
    def schema(self) -> PostgresSchemaMapping:
        return self._schema

    def dispose(self) -> None:
        if self._engine is not None:
            self._engine.dispose()

    def is_raw_telemetry_configured(self) -> tuple[bool, str | None]:
        if self._engine is None:
            return False, "farm_db_not_configured"
        if not self._schema.is_raw_telemetry_ready():
            return False, "backend_schema_not_configured"
        return True, None

    def is_windows_configured(self) -> tuple[bool, str | None]:
        if self._engine is None:
            return False, "farm_db_not_configured"
        if not self._schema.is_windows_ready():
            return False, "backend_schema_not_configured"
        return True, None

    def is_telemetry_configured(self) -> tuple[bool, str | None]:
        if self._engine is None:
            return False, "farm_db_not_configured"
        if not self._schema.is_telemetry_ready():
            return False, "backend_schema_not_configured"
        return True, None

    def is_semantic_configured(self) -> tuple[bool, str | None]:
        if self._engine is None:
            return False, "farm_db_not_configured"
        if not self._schema.is_semantic_ready():
            return False, "backend_schema_not_configured"
        return True, None

    def is_lexical_configured(self) -> tuple[bool, str | None]:
        if self._engine is None:
            return False, "farm_db_not_configured"
        if not self._schema.is_lexical_ready():
            return False, "backend_schema_not_configured"
        return True, None

    def is_coverage_configured(self) -> tuple[bool, str | None]:
        if self._engine is None:
            return False, "farm_db_not_configured"
        if not self._schema.is_coverage_ready():
            return False, "backend_schema_not_configured"
        return True, None

    def _run_readonly_sync(
        self,
        sql: str,
        params: dict[str, Any],
        *,
        farm_id: str | None = None,
        plot_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if self._engine is None:
            raise RuntimeError("PostgreSQL engine is not configured.")
        _assert_select_only(sql)
        with self._engine.connect() as conn:
            with conn.begin():
                if self._engine.dialect.name.startswith("postgresql"):
                    conn.execute(text("SET TRANSACTION READ ONLY"))
                    conn.execute(text(f"SET LOCAL statement_timeout = {self._statement_timeout_ms}"))
                    if self._enable_rls_context and farm_id is not None:
                        conn.execute(
                            text("SELECT set_config('app.current_farm_id', :farm_id, true)"),
                            {"farm_id": farm_id},
                        )
                    if self._enable_rls_context and plot_id is not None:
                        conn.execute(
                            text("SELECT set_config('app.current_plot_id', :plot_id, true)"),
                            {"plot_id": plot_id},
                        )
                rows = conn.execute(text(sql), params).mappings().all()
                return [dict(r) for r in rows]

    async def check_connection(self) -> tuple[bool, str | None]:
        if self._engine is None:
            return False, "farm_db_not_configured"
        try:
            await asyncio.to_thread(self._run_readonly_sync, "SELECT 1 AS ok", {})
            return True, None
        except Exception as exc:
            return False, _sanitize_db_error(exc)

    def _classify_db_exc(self, exc: Exception) -> tuple[str, str]:
        txt = _sanitize_db_error(exc)
        low = txt.lower()
        if "timeout" in low or "querycanceled" in low or "statement timeout" in low:
            return "farm_db_query_timeout", f"PostgreSQL read query timed out: {txt}"
        if isinstance(exc, OperationalError) or "connection" in low or "could not connect" in low:
            return "farm_db_connection_error", f"PostgreSQL connection failed: {txt}"
        return "farm_db_query_error", f"PostgreSQL read query failed: {txt}"

    def _build_raw_sql(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        sensor_names: list[str],
        start_time: datetime,
        end_time: datetime,
        limit: int = 500,
    ) -> tuple[str, dict[str, Any]]:
        s = self._schema
        assert s.telemetry_view and s.telemetry_farm_col and s.telemetry_sensor_col and s.telemetry_time_col and s.telemetry_value_col
        tbl = _quote_ident(s.telemetry_view)
        c_farm = _quote_ident(s.telemetry_farm_col)
        c_sensor = _quote_ident(s.telemetry_sensor_col)
        c_time = _quote_ident(s.telemetry_time_col)
        c_val = _quote_ident(s.telemetry_value_col)
        c_unit = _quote_ident(s.telemetry_unit_col) if s.telemetry_unit_col else "NULL"
        c_qual = _quote_ident(s.telemetry_quality_col) if s.telemetry_quality_col else "'ok'"
        c_cal = _quote_ident(s.telemetry_calibration_col) if s.telemetry_calibration_col else "NULL"
        c_plot = _quote_ident(s.telemetry_plot_col) if s.telemetry_plot_col else None

        sensor_placeholders = ", ".join(f":s_{i}" for i in range(len(sensor_names)))
        params: dict[str, Any] = {
            "farm_id": farm_id,
            "start_time": start_time,
            "end_time": end_time,
            "row_limit": limit,
            **{f"s_{i}": name for i, name in enumerate(sensor_names)},
        }
        where_parts = [
            f"{c_farm} = :farm_id",
            f"{c_sensor} IN ({sensor_placeholders})",
            f"{c_time} >= :start_time",
            f"{c_time} <= :end_time",
        ]
        if plot_id is not None and c_plot is not None:
            where_parts.append(f"{c_plot} = :plot_id")
            params["plot_id"] = plot_id
        sql = (
            f"SELECT {c_sensor} AS sensor_name, {c_time} AS recorded_at, {c_val} AS value, "
            f"{c_unit} AS unit, {c_qual} AS quality_status, {c_cal} AS calibration_version "
            f"FROM {tbl} WHERE {' AND '.join(where_parts)} ORDER BY {c_time} ASC LIMIT :row_limit"
        )
        return sql, params

    def _build_windows_sql(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        sensor_names: list[str],
        start_time: datetime,
        end_time: datetime,
    ) -> tuple[str, dict[str, Any]]:
        s = self._schema
        assert (
            s.windows_view
            and s.windows_farm_col
            and s.windows_sensor_col
            and s.windows_start_col
            and s.windows_end_col
            and s.windows_count_col
            and s.windows_avg_col
        )
        tbl = _quote_ident(s.windows_view)
        c_farm = _quote_ident(s.windows_farm_col)
        c_sensor = _quote_ident(s.windows_sensor_col)
        c_ws = _quote_ident(s.windows_start_col)
        c_we = _quote_ident(s.windows_end_col)
        c_cnt = _quote_ident(s.windows_count_col)
        c_avg = _quote_ident(s.windows_avg_col)
        c_min = _quote_ident(s.windows_min_col) if s.windows_min_col else "NULL"
        c_max = _quote_ident(s.windows_max_col) if s.windows_max_col else "NULL"
        c_std = _quote_ident(s.windows_std_col) if s.windows_std_col else "NULL"
        c_first = _quote_ident(s.windows_first_col) if s.windows_first_col else "NULL"
        c_last = _quote_ident(s.windows_last_col) if s.windows_last_col else "NULL"
        c_min_ts = _quote_ident(s.windows_min_ts_col) if s.windows_min_ts_col else "NULL"
        c_max_ts = _quote_ident(s.windows_max_ts_col) if s.windows_max_ts_col else "NULL"
        c_unit = _quote_ident(s.windows_unit_col) if s.windows_unit_col else "NULL"
        c_qual = _quote_ident(s.windows_quality_col) if s.windows_quality_col else "'ok'"
        c_plot = _quote_ident(s.windows_plot_col) if s.windows_plot_col else None

        sensor_placeholders = ", ".join(f":s_{i}" for i in range(len(sensor_names)))
        params: dict[str, Any] = {
            "farm_id": farm_id,
            "start_time": start_time,
            "end_time": end_time,
            **{f"s_{i}": name for i, name in enumerate(sensor_names)},
        }
        where_parts = [
            f"{c_farm} = :farm_id",
            f"{c_sensor} IN ({sensor_placeholders})",
            f"{c_ws} < :end_time",
            f"{c_we} > :start_time",
        ]
        if plot_id is not None and c_plot is not None:
            where_parts.append(f"{c_plot} = :plot_id")
            params["plot_id"] = plot_id

        sql = (
            f"SELECT {c_sensor} AS sensor_name, {c_ws} AS window_start, {c_we} AS window_end, "
            f"{c_cnt} AS reading_count, {c_avg} AS mean_value, {c_min} AS min_value, {c_max} AS max_value, "
            f"{c_std} AS stddev_value, {c_first} AS first_value, {c_last} AS last_value, "
            f"{c_min_ts} AS min_ts, {c_max_ts} AS max_ts, {c_unit} AS unit, {c_qual} AS quality_status "
            f"FROM {tbl} WHERE {' AND '.join(where_parts)} ORDER BY {c_sensor} ASC, {c_ws} ASC LIMIT 2000"
        )
        return sql, params

    @classmethod
    def _compute_authoritative_rollups(
        cls,
        *,
        window_rows: list[dict[str, Any]],
        raw_rows: list[dict[str, Any]],
        requested_sensors: list[str] | None = None,
        raw_truncated: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, list[dict[str, Any]]]]:
        """Compute deterministic weighted + raw rollups without ever using unweighted unequal-window means."""
        win_by_sensor: dict[str, list[dict[str, Any]]] = defaultdict(list)
        uncovered_raw_by_sensor: dict[str, list[dict[str, Any]]] = defaultdict(list)
        all_valid_raw_by_sensor: dict[str, list[dict[str, Any]]] = defaultdict(list)
        covered_by_sensor: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)

        for r in window_rows:
            sname = str(r["sensor_name"])
            win_by_sensor[sname].append(r)
            ws = _as_utc(r.get("window_start"))
            we = _as_utc(r.get("window_end"))
            if ws and we and int(r.get("reading_count") or 0) > 0:
                covered_by_sensor[sname].append((ws, we))

        for r in raw_rows:
            sname = str(r["sensor_name"])
            if str(r.get("quality_status") or "ok").lower() in {"ok", "recorded"} and r.get("value") is not None:
                all_valid_raw_by_sensor[sname].append(r)
            ts = _as_utc(r.get("recorded_at"))
            if ts is not None and any(ws <= ts < we for ws, we in covered_by_sensor[sname]):
                continue
            uncovered_raw_by_sensor[sname].append(r)

        all_sensors = sorted(set(win_by_sensor.keys()) | set(uncovered_raw_by_sensor.keys()))
        summaries: list[dict[str, Any]] = []
        missing_sensors: list[str] = []
        unequal_window_sensors: list[str] = []

        for sname in all_sensors:
            wrows = win_by_sensor[sname]
            rrows = uncovered_raw_by_sensor[sname]
            all_valid_raw = all_valid_raw_by_sensor[sname]
            active_w = [w for w in wrows if int(w.get("reading_count") or 0) > 0 and w.get("mean_value") is not None]
            valid_raw = [
                r
                for r in rrows
                if str(r.get("quality_status") or "ok").lower() in {"ok", "recorded"} and r.get("value") is not None
            ]

            win_counts = [int(w["reading_count"]) for w in active_w]
            if len(set(win_counts)) > 1:
                unequal_window_sensors.append(sname)

            total_win_count = sum(win_counts)
            total_count = total_win_count + len(valid_raw)
            unit = next((w.get("unit") for w in wrows if w.get("unit")), None) or next(
                (r.get("unit") for r in rrows if r.get("unit")), None
            )
            statuses = {
                str(w.get("quality_status") or "unknown").lower() for w in wrows
            } | {
                str(r.get("quality_status") or "unknown").lower() for r in rrows
            }

            if total_count == 0:
                q_stat = sorted(statuses - {"ok", "recorded"})[0] if (statuses - {"ok", "recorded"}) else "no_reading"
                missing_sensors.append(sname)
                summaries.append(
                    {
                        "sensor_name": sname,
                        "window_start": wrows[0].get("window_start") if wrows else None,
                        "mean_value": None,
                        "weighted_window_mean": None,
                        "unweighted_window_mean": None,
                        "raw_mean_value": None,
                        "min_value": None,
                        "max_value": None,
                        "stddev_value": None,
                        "reading_count": 0,
                        "window_count": len(wrows),
                        "first_value": None,
                        "last_value": None,
                        "unit": unit,
                        "quality_status": q_stat,
                        "aggregation_basis": "no_reading",
                        "includes_partial_open_readings": False,
                        "open_readings_count": 0,
                    }
                )
                continue

            weighted_win_mean = (
                round(sum(float(w["mean_value"]) * int(w["reading_count"]) for w in active_w) / total_win_count, 4)
                if active_w and total_win_count > 0
                else None
            )
            unweighted_win_mean = (
                round(sum(float(w["mean_value"]) for w in active_w) / len(active_w), 4)
                if active_w
                else None
            )
            raw_mean_val = (
                round(sum(float(r["value"]) for r in all_valid_raw) / len(all_valid_raw), 4)
                if (not raw_truncated and len(all_valid_raw) > 0 and len(all_valid_raw) == total_count)
                else None
            )

            weighted_sum = sum(float(w["mean_value"]) * int(w["reading_count"]) for w in active_w) + sum(
                float(r["value"]) for r in valid_raw
            )
            mean_val = raw_mean_val if raw_mean_val is not None else round(weighted_sum / total_count, 4)

            if raw_mean_val is not None and active_w:
                basis = "raw_readings_and_windows"
            elif raw_mean_val is not None:
                basis = "raw_readings"
            elif active_w and valid_raw:
                basis = "weighted_windows_plus_open_tail"
            else:
                basis = "weighted_windows"

            mins = [float(w["min_value"]) for w in active_w if w.get("min_value") is not None] + [
                float(r["value"]) for r in valid_raw
            ]
            maxs = [float(w["max_value"]) for w in active_w if w.get("max_value") is not None] + [
                float(r["value"]) for r in valid_raw
            ]
            first_val = (
                active_w[0].get("first_value")
                if active_w and active_w[0].get("first_value") is not None
                else (float(valid_raw[0]["value"]) if valid_raw else None)
            )
            last_val = (
                float(valid_raw[-1]["value"])
                if valid_raw
                else (active_w[-1].get("last_value") if active_w else None)
            )

            std_val: float | None = None
            if len(active_w) == 1 and not valid_raw and active_w[0].get("stddev_value") is not None:
                std_val = round(float(active_w[0]["stddev_value"]), 4)
            elif total_count >= 2:
                ss_total = 0.0
                for w in active_w:
                    n_i = int(w["reading_count"])
                    mu_i = float(w["mean_value"])
                    sd_i = float(w.get("stddev_value") or 0.0)
                    if n_i > 1:
                        ss_total += (n_i - 1) * (sd_i ** 2)
                    ss_total += n_i * ((mu_i - mean_val) ** 2)
                for r in valid_raw:
                    ss_total += (float(r["value"]) - mean_val) ** 2
                std_val = round(math.sqrt(max(0.0, ss_total) / (total_count - 1)), 4)

            summaries.append(
                {
                    "sensor_name": sname,
                    "window_start": wrows[0].get("window_start") if wrows else None,
                    "mean_value": mean_val,
                    "weighted_window_mean": weighted_win_mean,
                    "unweighted_window_mean": unweighted_win_mean,
                    "raw_mean_value": raw_mean_val,
                    "min_value": min(mins) if mins else None,
                    "max_value": max(maxs) if maxs else None,
                    "stddev_value": std_val,
                    "reading_count": total_count,
                    "window_count": len(active_w),
                    "first_value": first_val,
                    "last_value": last_val,
                    "unit": unit,
                    "quality_status": "ok",
                    "aggregation_basis": basis,
                    "includes_partial_open_readings": bool(valid_raw),
                    "open_readings_count": len(valid_raw),
                }
            )

        if requested_sensors:
            present = {s["sensor_name"] for s in summaries if int(s.get("reading_count") or 0) > 0}
            for req_s in requested_sensors:
                if req_s not in present and req_s not in missing_sensors:
                    missing_sensors.append(req_s)

        notes = {
            "missing_sensors": missing_sensors,
            "unequal_count_window_sensors": unequal_window_sensors,
            "authoritative_rule": "exact_raw_or_weighted_windows_never_unweighted_mean",
        }
        return summaries, notes, uncovered_raw_by_sensor

    @classmethod
    def _merge_windows_and_open_tail(
        cls,
        *,
        window_rows: list[dict[str, Any]],
        raw_rows: list[dict[str, Any]],
        include_window_buckets: bool,
    ) -> list[dict[str, Any]]:
        summaries, _, uncovered_raw_by_sensor = cls._compute_authoritative_rollups(
            window_rows=window_rows,
            raw_rows=raw_rows,
        )
        if include_window_buckets and window_rows and not any(uncovered_raw_by_sensor.values()):
            return window_rows
        return summaries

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
        ok, reason = self.is_telemetry_configured()
        if not ok:
            return ProviderTelemetryResult(
                status="unavailable",
                reason_code=reason,
                message="Telemetry SQL schema mapping or PostgreSQL URL is not configured.",
                farm_id=farm_id,
                plot_id=plot_id,
                time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
            )

        s = self._schema
        authoritative_summaries: list[dict[str, Any]] = []
        aggregation_notes: dict[str, Any] = {
            "missing_sensors": [],
            "unequal_count_window_sensors": [],
            "authoritative_rule": "exact_raw_or_weighted_windows_never_unweighted_mean",
        }
        # Mode 1: Raw readings explicitly requested
        if aggregate == "raw":
            raw_ok, raw_reason = self.is_raw_telemetry_configured()
            if not raw_ok:
                return ProviderTelemetryResult(
                    status="unavailable",
                    reason_code=raw_reason,
                    message="Raw telemetry view schema mapping is not configured.",
                    farm_id=farm_id,
                    plot_id=plot_id,
                    query_mode="raw",
                    time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
                )
            sql, params = self._build_raw_sql(
                farm_id=farm_id,
                plot_id=plot_id,
                sensor_names=sensor_names,
                start_time=start_time,
                end_time=end_time,
                limit=2000,
            )
            query_mode = "raw"
            try:
                rows = await asyncio.to_thread(
                    self._run_readonly_sync, sql, params, farm_id=farm_id, plot_id=plot_id
                )
                authoritative_summaries, aggregation_notes, _ = self._compute_authoritative_rollups(
                    window_rows=[],
                    raw_rows=rows,
                    requested_sensors=sensor_names,
                    raw_truncated=(len(rows) >= 2000),
                )
            except (SQLAlchemyError, TimeoutError, Exception) as exc:
                code, msg = self._classify_db_exc(exc)
                return ProviderTelemetryResult(
                    status="unavailable" if "connection" in code or "timeout" in code else "error",
                    reason_code=code,
                    message=msg,
                    farm_id=farm_id,
                    plot_id=plot_id,
                    query_mode=query_mode,
                    time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
                )
        # Mode 2: Precomputed sensor windows view (+ live partial open tail from raw view)
        elif s.is_windows_ready():
            w_sql, w_params = self._build_windows_sql(
                farm_id=farm_id,
                plot_id=plot_id,
                sensor_names=sensor_names,
                start_time=start_time,
                end_time=end_time,
            )
            query_mode = "window" if window_minutes is not None else "summary"
            try:
                window_rows = await asyncio.to_thread(
                    self._run_readonly_sync, w_sql, w_params, farm_id=farm_id, plot_id=plot_id
                )
                raw_tail: list[dict[str, Any]] = []
                if s.is_raw_telemetry_ready():
                    r_sql, r_params = self._build_raw_sql(
                        farm_id=farm_id,
                        plot_id=plot_id,
                        sensor_names=sensor_names,
                        start_time=start_time,
                        end_time=end_time,
                        limit=2000,
                    )
                    raw_tail = await asyncio.to_thread(
                        self._run_readonly_sync, r_sql, r_params, farm_id=farm_id, plot_id=plot_id
                    )
                authoritative_summaries, aggregation_notes, uncovered_tail = self._compute_authoritative_rollups(
                    window_rows=window_rows,
                    raw_rows=raw_tail,
                    requested_sensors=sensor_names,
                    raw_truncated=(len(raw_tail) >= 2000),
                )
                if window_minutes is not None:
                    # Keep requested bucketed series cleanly without losing partial open-tail buckets
                    rows = list(window_rows)
                    for sname, tail_list in uncovered_tail.items():
                        valid_t = [
                            r for r in tail_list
                            if str(r.get("quality_status") or "ok").lower() in {"ok", "recorded"} and r.get("value") is not None
                        ]
                        if valid_t:
                            vals = [float(r["value"]) for r in valid_t]
                            rows.append(
                                {
                                    "sensor_name": sname,
                                    "window_start": valid_t[0].get("recorded_at"),
                                    "window_end": valid_t[-1].get("recorded_at"),
                                    "reading_count": len(valid_t),
                                    "mean_value": round(sum(vals) / len(vals), 4),
                                    "min_value": min(vals),
                                    "max_value": max(vals),
                                    "stddev_value": round(
                                        math.sqrt(sum((v - (sum(vals) / len(vals))) ** 2 for v in vals) / (len(vals) - 1)), 4
                                    )
                                    if len(vals) >= 2
                                    else None,
                                    "first_value": vals[0],
                                    "last_value": vals[-1],
                                    "unit": valid_t[0].get("unit"),
                                    "quality_status": "partial",
                                    "is_open_tail_bucket": True,
                                }
                            )
                else:
                    rows = list(authoritative_summaries)
            except (SQLAlchemyError, TimeoutError, Exception) as exc:
                code, msg = self._classify_db_exc(exc)
                return ProviderTelemetryResult(
                    status="unavailable" if "connection" in code or "timeout" in code else "error",
                    reason_code=code,
                    message=msg,
                    farm_id=farm_id,
                    plot_id=plot_id,
                    query_mode=query_mode,
                    time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
                )
        # Mode 3: Raw-only fallback SQL aggregation (when windows_view is unconfigured)
        else:
            assert s.telemetry_view and s.telemetry_farm_col and s.telemetry_sensor_col and s.telemetry_time_col and s.telemetry_value_col
            tbl = _quote_ident(s.telemetry_view)
            c_farm = _quote_ident(s.telemetry_farm_col)
            c_sensor = _quote_ident(s.telemetry_sensor_col)
            c_time = _quote_ident(s.telemetry_time_col)
            c_val = _quote_ident(s.telemetry_value_col)
            c_unit = _quote_ident(s.telemetry_unit_col) if s.telemetry_unit_col else "NULL"
            c_qual = _quote_ident(s.telemetry_quality_col) if s.telemetry_quality_col else "'ok'"
            c_plot = _quote_ident(s.telemetry_plot_col) if s.telemetry_plot_col else None

            sensor_placeholders = ", ".join(f":s_{i}" for i in range(len(sensor_names)))
            params = {
                "farm_id": farm_id,
                "start_time": start_time,
                "end_time": end_time,
                **{f"s_{i}": name for i, name in enumerate(sensor_names)},
            }
            where_parts = [
                f"{c_farm} = :farm_id",
                f"{c_sensor} IN ({sensor_placeholders})",
                f"{c_time} >= :start_time",
                f"{c_time} <= :end_time",
            ]
            if plot_id is not None and c_plot is not None:
                where_parts.append(f"{c_plot} = :plot_id")
                params["plot_id"] = plot_id
            where_sql = " AND ".join(where_parts)

            valid_val = (
                f"CASE WHEN {c_qual} IN ('ok', 'recorded') THEN {c_val} ELSE NULL END"
                if s.telemetry_quality_col
                else c_val
            )
            bucket_expr = (
                f"date_bin(INTERVAL '{int(window_minutes)} minutes', {c_time}, :start_time)"
                if (window_minutes is not None)
                else "NULL"
            )
            group_extra = f", {bucket_expr}" if window_minutes is not None else ""
            sql = (
                f"SELECT {c_sensor} AS sensor_name, "
                f"{bucket_expr} AS window_start, "
                f"AVG({valid_val}) AS mean_value, "
                f"MIN({valid_val}) AS min_value, "
                f"MAX({valid_val}) AS max_value, "
                f"STDDEV_SAMP({valid_val}) AS stddev_value, "
                f"COUNT({valid_val}) AS reading_count, "
                f"(ARRAY_AGG({valid_val} ORDER BY {c_time} ASC) FILTER (WHERE {valid_val} IS NOT NULL))[1] AS first_value, "
                f"(ARRAY_AGG({valid_val} ORDER BY {c_time} DESC) FILTER (WHERE {valid_val} IS NOT NULL))[1] AS last_value, "
                f"MAX({c_unit}) AS unit, "
                f"COUNT(*) FILTER (WHERE {c_qual} NOT IN ('ok', 'recorded')) AS non_ok_count, "
                f"MAX({c_qual}) AS quality_status "
                f"FROM {tbl} WHERE {where_sql} "
                f"GROUP BY {c_sensor}{group_extra} "
                f"ORDER BY {c_sensor} ASC"
            )
            query_mode = "window" if window_minutes is not None else "summary"
            try:
                rows = await asyncio.to_thread(
                    self._run_readonly_sync, sql, params, farm_id=farm_id, plot_id=plot_id
                )
                if window_minutes is not None and rows:
                    authoritative_summaries, aggregation_notes, _ = self._compute_authoritative_rollups(
                        window_rows=rows,
                        raw_rows=[],
                        requested_sensors=sensor_names,
                    )
                else:
                    authoritative_summaries = [
                        {
                            **dict(r),
                            "raw_mean_value": round(float(r["mean_value"]), 4) if r.get("mean_value") is not None else None,
                            "aggregation_basis": "raw_sql",
                        }
                        for r in rows
                    ]
                    present = {str(r["sensor_name"]) for r in rows if int(r.get("reading_count") or 0) > 0}
                    aggregation_notes["missing_sensors"] = [sn for sn in sensor_names if sn not in present]
            except (SQLAlchemyError, TimeoutError, Exception) as exc:
                code, msg = self._classify_db_exc(exc)
                return ProviderTelemetryResult(
                    status="unavailable" if "connection" in code or "timeout" in code else "error",
                    reason_code=code,
                    message=msg,
                    farm_id=farm_id,
                    plot_id=plot_id,
                    query_mode=query_mode,
                    time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
                )

        if not rows:
            aggregation_notes["missing_sensors"] = list(sensor_names)
            return ProviderTelemetryResult(
                status="empty",
                reason_code="no_reading",
                farm_id=farm_id,
                plot_id=plot_id,
                query_mode=query_mode,
                series=[],
                authoritative_summaries=[],
                aggregation_notes=aggregation_notes,
                coverage_status="no_reading",
                observation_count=0,
                time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
            )

        total_obs = (
            len([r for r in rows if r.get("value") is not None and str(r.get("quality_status") or "ok").lower() in {"ok", "recorded"}])
            if query_mode == "raw"
            else sum(int(r.get("reading_count") or 0) for r in rows)
        )
        statuses = {str(r.get("quality_status") or "unknown").lower() for r in rows}
        cov_status = "ok" if (total_obs > 0 and statuses.issubset({"ok", "recorded"})) else (sorted(statuses)[0] if statuses else "no_reading")
        return ProviderTelemetryResult(
            status="ok",
            farm_id=farm_id,
            plot_id=plot_id,
            query_mode=query_mode,
            series=rows,
            authoritative_summaries=authoritative_summaries,
            aggregation_notes=aggregation_notes,
            coverage_status=cov_status,
            observation_count=total_obs,
            time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
        )

    def _knowledge_where(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        source_types: list[str] | None,
        time_start: datetime | None,
        time_end: datetime | None,
    ) -> tuple[list[str], dict[str, Any]]:
        s = self._schema
        assert s.knowledge_farm_col
        c_farm = _quote_ident(s.knowledge_farm_col)
        c_plot = _quote_ident(s.knowledge_plot_col) if s.knowledge_plot_col else None
        c_time = _quote_ident(s.knowledge_time_col) if s.knowledge_time_col else None
        c_time_end = _quote_ident(s.knowledge_time_end_col) if s.knowledge_time_end_col else None

        params: dict[str, Any] = {"farm_id": farm_id}
        where_parts = [f"{c_farm} = :farm_id"]
        if plot_id is not None and c_plot is not None:
            where_parts.append(f"{c_plot} = :plot_id")
            params["plot_id"] = plot_id
        if source_types and s.knowledge_source_type_col:
            st_ph = ", ".join(f":st_{i}" for i in range(len(source_types)))
            where_parts.append(f"{_quote_ident(s.knowledge_source_type_col)} IN ({st_ph})")
            for i, st in enumerate(source_types):
                params[f"st_{i}"] = st
        if time_start is not None and time_end is not None and c_time is not None and c_time_end is not None:
            where_parts.append(
                f"({c_time} IS NULL OR ({c_time} < :time_end AND COALESCE({c_time_end}, {c_time}) >= :time_start))"
            )
            params["time_start"] = time_start
            params["time_end"] = time_end
        else:
            if time_start is not None and c_time is not None:
                where_parts.append(f"{c_time} >= :time_start")
                params["time_start"] = time_start
            if time_end is not None and c_time is not None:
                where_parts.append(f"{c_time} <= :time_end")
                params["time_end"] = time_end
        return where_parts, params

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
        ok, reason = self.is_semantic_configured()
        if not ok:
            return ProviderSemanticResult(
                status="unavailable",
                reason_code=reason,
                message="Knowledge/pgvector schema mapping or PostgreSQL URL is not configured.",
                farm_id=farm_id,
                plot_id=plot_id,
            )

        op = _DISTANCE_OPS.get(distance_metric)
        if op is None:
            return ProviderSemanticResult(
                status="error",
                reason_code="invalid_distance_metric",
                message=f"Unsupported vector distance metric: {distance_metric!r}",
                farm_id=farm_id,
                plot_id=plot_id,
            )

        s = self._schema
        assert s.knowledge_view and s.knowledge_id_col and s.knowledge_farm_col and s.knowledge_content_col and s.knowledge_embedding_col
        tbl = _quote_ident(s.knowledge_view)
        c_id = _quote_ident(s.knowledge_id_col)
        c_content = _quote_ident(s.knowledge_content_col)
        c_emb = _quote_ident(s.knowledge_embedding_col)
        c_stype = _quote_ident(s.knowledge_source_type_col) if s.knowledge_source_type_col else "'knowledge'"
        c_title = _quote_ident(s.knowledge_title_col) if s.knowledge_title_col else "NULL"
        c_model = _quote_ident(s.knowledge_embedding_model_col) if s.knowledge_embedding_model_col else None
        c_ver = _quote_ident(s.knowledge_embedding_version_col) if s.knowledge_embedding_version_col else None
        c_dims = _quote_ident(s.knowledge_embedding_dimensions_col) if s.knowledge_embedding_dimensions_col else None
        c_time = _quote_ident(s.knowledge_time_col) if s.knowledge_time_col else None
        c_time_end = _quote_ident(s.knowledge_time_end_col) if s.knowledge_time_end_col else None
        c_meta = _quote_ident(s.knowledge_metadata_col) if s.knowledge_metadata_col else "NULL"

        where_parts, params = self._knowledge_where(
            farm_id=farm_id,
            plot_id=plot_id,
            source_types=source_types,
            time_start=time_start,
            time_end=time_end,
        )
        vec_literal = "[" + ",".join(f"{float(v):.8f}" for v in query_vector if math.isfinite(float(v))) + "]"
        params["qvec"] = vec_literal
        params["top_k"] = int(top_k)
        where_parts.append(f"{c_emb} IS NOT NULL")
        if c_model is not None:
            where_parts.append(f"{c_model} = :emb_model")
            params["emb_model"] = embedding_model
        if c_ver is not None:
            where_parts.append(f"{c_ver} = :emb_version")
            params["emb_version"] = embedding_version
        if c_dims is not None and len(query_vector) > 0:
            where_parts.append(f"{c_dims} = :emb_dims")
            params["emb_dims"] = len(query_vector)

        dist_expr = f"({c_emb} {op} CAST(:qvec AS vector))"
        score_expr = (
            f"(1.0 - {dist_expr})"
            if distance_metric == "cosine"
            else (f"(-{dist_expr})" if distance_metric == "inner_product" else f"(1.0 / (1.0 + {dist_expr}))")
        )
        time_sel = f"{c_time} AS recorded_at" if c_time is not None else "NULL AS recorded_at"
        time_end_sel = f"{c_time_end} AS time_end" if c_time_end is not None else "NULL AS time_end"

        sql = (
            f"SELECT {c_id} AS id, {c_stype} AS source_type, {c_title} AS title, "
            f"{c_content} AS content, {time_sel}, {time_end_sel}, {c_meta} AS metadata, "
            f"{score_expr} AS similarity_score "
            f"FROM {tbl} WHERE {' AND '.join(where_parts)} "
            f"ORDER BY {dist_expr} ASC LIMIT :top_k"
        )

        try:
            rows = await asyncio.to_thread(
                self._run_readonly_sync, sql, params, farm_id=farm_id, plot_id=plot_id
            )
        except (SQLAlchemyError, TimeoutError, Exception) as exc:
            code, msg = self._classify_db_exc(exc)
            return ProviderSemanticResult(
                status="unavailable" if "connection" in code or "timeout" in code else "error",
                reason_code=code,
                message=msg,
                farm_id=farm_id,
                plot_id=plot_id,
            )

        cleaned = self._format_knowledge_rows(rows)
        return ProviderSemanticResult(
            status="ok" if cleaned else "empty",
            reason_code=None if cleaned else "no_matching_chunks",
            farm_id=farm_id,
            plot_id=plot_id,
            embedding_model=embedding_model,
            embedding_version=embedding_version,
            vector_used=True,
            chunks=cleaned,
        )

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
        ok, reason = self.is_lexical_configured()
        if not ok:
            return ProviderSemanticResult(
                status="unavailable",
                reason_code=reason,
                message="Knowledge view schema mapping or PostgreSQL URL is not configured.",
                farm_id=farm_id,
                plot_id=plot_id,
            )

        lang = language if language in LANGUAGE_LEXICAL_CAPABILITY else "en"
        cap = LANGUAGE_LEXICAL_CAPABILITY[lang]
        warnings: list[str] = []
        if not cap["stemmer_available"]:
            warnings.append(
                f"Language '{lang}' lacks a native PostgreSQL stemmer; lexical search uses 'simple' tokenization and pg_trgm."
            )

        s = self._schema
        assert s.knowledge_view and s.knowledge_id_col and s.knowledge_content_col
        tbl = _quote_ident(s.knowledge_view)
        c_id = _quote_ident(s.knowledge_id_col)
        c_content = _quote_ident(s.knowledge_content_col)
        c_stype = _quote_ident(s.knowledge_source_type_col) if s.knowledge_source_type_col else "'knowledge'"
        c_title = _quote_ident(s.knowledge_title_col) if s.knowledge_title_col else "NULL"
        c_time = _quote_ident(s.knowledge_time_col) if s.knowledge_time_col else None
        c_time_end = _quote_ident(s.knowledge_time_end_col) if s.knowledge_time_end_col else None
        c_meta = _quote_ident(s.knowledge_metadata_col) if s.knowledge_metadata_col else "NULL"

        where_parts, params = self._knowledge_where(
            farm_id=farm_id,
            plot_id=plot_id,
            source_types=source_types,
            time_start=time_start,
            time_end=time_end,
        )
        cfg = "english" if lang == "en" else "simple"
        text_expr = f"(coalesce({c_title}, '') || ' ' || {c_content})" if s.knowledge_title_col else c_content
        doc_expr = f"to_tsvector('{cfg}'::regconfig, {text_expr})"
        q_expr = f"to_tsquery('{cfg}'::regconfig, replace(websearch_to_tsquery('{cfg}'::regconfig, :qtext)::text, ' & ', ' | '))"
        time_sel = f"{c_time} AS recorded_at" if c_time is not None else "NULL AS recorded_at"
        time_end_sel = f"{c_time_end} AS time_end" if c_time_end is not None else "NULL AS time_end"

        params["qtext"] = query_text.strip()
        params["top_k"] = int(top_k)

        fts_sql = (
            f"SELECT {c_id} AS id, {c_stype} AS source_type, {c_title} AS title, "
            f"{c_content} AS content, {time_sel}, {time_end_sel}, {c_meta} AS metadata, "
            f"ts_rank_cd({doc_expr}, {q_expr}) AS similarity_score "
            f"FROM {tbl} WHERE {' AND '.join(where_parts)} AND {doc_expr} @@ {q_expr} "
            f"ORDER BY similarity_score DESC LIMIT :top_k"
        )
        trgm_sql = (
            f"SELECT {c_id} AS id, {c_stype} AS source_type, {c_title} AS title, "
            f"{c_content} AS content, {time_sel}, {time_end_sel}, {c_meta} AS metadata, "
            f"similarity({text_expr}, :qtext) AS similarity_score "
            f"FROM {tbl} WHERE {' AND '.join(where_parts)} AND {text_expr} % :qtext "
            f"ORDER BY similarity_score DESC LIMIT :top_k"
        )

        try:
            rows = await asyncio.to_thread(
                self._run_readonly_sync, fts_sql, params, farm_id=farm_id, plot_id=plot_id
            )
            if not rows:
                try:
                    rows = await asyncio.to_thread(
                        self._run_readonly_sync, trgm_sql, params, farm_id=farm_id, plot_id=plot_id
                    )
                except Exception:
                    rows = []
        except (SQLAlchemyError, TimeoutError, Exception) as exc:
            code, msg = self._classify_db_exc(exc)
            return ProviderSemanticResult(
                status="unavailable" if "connection" in code or "timeout" in code else "error",
                reason_code=code,
                message=msg,
                farm_id=farm_id,
                plot_id=plot_id,
                lexical_capability=cap,
                warnings=warnings,
            )

        cleaned = self._format_knowledge_rows(rows)
        return ProviderSemanticResult(
            status="ok" if cleaned else "empty",
            reason_code=None if cleaned else "no_matching_chunks",
            farm_id=farm_id,
            plot_id=plot_id,
            vector_used=False,
            lexical_used=True,
            lexical_capability=cap,
            warnings=warnings,
            chunks=cleaned,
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
        if query_vector is None or not embedding_model or not embedding_version:
            return ProviderSemanticResult(
                status="unavailable",
                reason_code="embedding_model_not_configured",
                message="Vector search requires a configured compatible embedding model and query embedder.",
                farm_id=farm_id,
                plot_id=plot_id,
            )

        pool_k = max(top_k * 3, 15)
        vec_res, lex_res = await asyncio.gather(
            self.semantic_search(
                farm_id=farm_id,
                plot_id=plot_id,
                query_vector=query_vector,
                embedding_model=embedding_model,
                embedding_version=embedding_version,
                distance_metric=distance_metric,
                source_types=source_types,
                time_start=time_start,
                time_end=time_end,
                top_k=pool_k,
            ),
            self.lexical_search(
                farm_id=farm_id,
                plot_id=plot_id,
                query_text=query_text,
                language=language,
                source_types=source_types,
                time_start=time_start,
                time_end=time_end,
                top_k=pool_k,
            ),
        )
        if vec_res.status in {"unavailable", "error"}:
            return vec_res

        fused: dict[str, dict[str, Any]] = {}
        for rank, ch in enumerate(vec_res.chunks, start=1):
            item = fused.setdefault(ch["id"], {**ch, "rrf_score": 0.0, "vector_rank": None, "lexical_rank": None})
            item["vector_rank"] = rank
            item["vector_similarity"] = ch.get("score")
            item["rrf_score"] += 1.0 / (RRF_K + rank)

        if lex_res.status == "ok":
            for rank, ch in enumerate(lex_res.chunks, start=1):
                item = fused.setdefault(ch["id"], {**ch, "rrf_score": 0.0, "vector_rank": None, "lexical_rank": None})
                item["lexical_rank"] = rank
                item["lexical_score"] = ch.get("score")
                item["rrf_score"] += 1.0 / (RRF_K + rank)

        ranked = sorted(fused.values(), key=lambda x: float(x["rrf_score"]), reverse=True)[:top_k]
        for item in ranked:
            item["score"] = round(float(item.pop("rrf_score")), 6)

        return ProviderSemanticResult(
            status="ok" if ranked else "empty",
            reason_code=None if ranked else "no_matching_chunks",
            farm_id=farm_id,
            plot_id=plot_id,
            embedding_model=embedding_model,
            embedding_version=embedding_version,
            vector_used=True,
            lexical_used=(lex_res.status in {"ok", "empty"}),
            lexical_capability=lex_res.lexical_capability,
            warnings=list(dict.fromkeys(vec_res.warnings + lex_res.warnings)),
            chunks=ranked,
        )

    @staticmethod
    def _format_knowledge_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned_chunks: list[dict[str, Any]] = []
        for r in rows:
            meta = r.get("metadata")
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except json.JSONDecodeError:
                    meta = {"raw_metadata": meta}
            start_s = str(r["recorded_at"]) if r.get("recorded_at") is not None else None
            end_s = str(r["time_end"]) if r.get("time_end") is not None else None
            time_range = f"{start_s}..{end_s}" if (start_s and end_s) else start_s
            cleaned_chunks.append(
                {
                    "id": str(r["id"]),
                    "source_type": str(r.get("source_type") or "knowledge"),
                    "title": r.get("title") or str(r["id"]),
                    "content": str(r.get("content") or ""),
                    "score": round(float(r["similarity_score"]), 4) if r.get("similarity_score") is not None else None,
                    "time_range": time_range,
                    "time_start": start_s,
                    "time_end": end_s,
                    "metadata": meta if isinstance(meta, dict) else {},
                }
            )
        return cleaned_chunks

    async def get_coverage(
        self,
        *,
        farm_id: str,
        plot_id: str | None,
        device_id: str | None,
        start_time: datetime,
        end_time: datetime,
    ) -> ProviderCoverageResult:
        ok, reason = self.is_coverage_configured()
        if not ok:
            return ProviderCoverageResult(
                status="unavailable",
                reason_code=reason,
                message="Coverage schema mapping or PostgreSQL URL is not configured.",
                farm_id=farm_id,
                plot_id=plot_id,
            )

        s = self._schema
        assert s.coverage_view and s.coverage_farm_col and s.coverage_status_col
        tbl = _quote_ident(s.coverage_view)
        c_farm = _quote_ident(s.coverage_farm_col)
        c_stat = _quote_ident(s.coverage_status_col)
        c_raw_stat = _quote_ident(s.coverage_raw_status_col) if s.coverage_raw_status_col else "NULL"
        c_dev = _quote_ident(s.coverage_device_col) if s.coverage_device_col else "NULL"
        c_sensor = _quote_ident(s.coverage_sensor_col) if s.coverage_sensor_col else "NULL"
        c_seen = _quote_ident(s.coverage_last_seen_col) if s.coverage_last_seen_col else "NULL"
        c_comp = _quote_ident(s.coverage_completeness_col) if s.coverage_completeness_col else "NULL"
        c_miss = _quote_ident(s.coverage_missing_count_col) if s.coverage_missing_count_col else "0"
        c_dis = _quote_ident(s.coverage_disabled_col) if s.coverage_disabled_col else "false"
        c_dis_cnt = _quote_ident(s.coverage_disabled_count_col) if s.coverage_disabled_count_col else "0"
        c_off_win = _quote_ident(s.coverage_offline_windows_col) if s.coverage_offline_windows_col else "0"
        c_plot = _quote_ident(s.coverage_plot_col) if s.coverage_plot_col else None
        c_time = _quote_ident(s.coverage_time_col) if s.coverage_time_col else None

        params: dict[str, Any] = {"farm_id": farm_id}
        where_parts = [f"{c_farm} = :farm_id"]
        if plot_id is not None and c_plot is not None:
            where_parts.append(f"{c_plot} = :plot_id")
            params["plot_id"] = plot_id
        if device_id is not None and s.coverage_device_col is not None:
            where_parts.append(f"{_quote_ident(s.coverage_device_col)} = :device_id")
            params["device_id"] = device_id
        if c_time is not None:
            where_parts.append(f"{c_time} >= :start_time AND {c_time} <= :end_time")
            params["start_time"] = start_time
            params["end_time"] = end_time

        sql = (
            f"SELECT {c_dev} AS device_id, {c_sensor} AS sensor_name, {c_stat} AS status, "
            f"{c_raw_stat} AS raw_status, {c_seen} AS last_seen_at, {c_comp} AS completeness_pct, "
            f"{c_miss} AS missing_count, {c_dis} AS disabled, "
            f"{c_dis_cnt} AS disabled_count, {c_off_win} AS offline_windows "
            f"FROM {tbl} WHERE {' AND '.join(where_parts)} LIMIT 200"
        )

        try:
            rows = await asyncio.to_thread(
                self._run_readonly_sync, sql, params, farm_id=farm_id, plot_id=plot_id
            )
        except (SQLAlchemyError, TimeoutError, Exception) as exc:
            code, msg = self._classify_db_exc(exc)
            return ProviderCoverageResult(
                status="unavailable" if "connection" in code or "timeout" in code else "error",
                reason_code=code,
                message=msg,
                farm_id=farm_id,
                plot_id=plot_id,
            )

        if not rows:
            return ProviderCoverageResult(
                status="empty",
                reason_code="no_devices_registered",
                farm_id=farm_id,
                plot_id=plot_id,
                overall_status="no_reading",
            )

        sensor_classifications: list[dict[str, Any]] = []
        disabled: list[str] = []
        historically_disabled: list[str] = []
        offline_sensors: list[str] = []
        missing_only_sensors: list[str] = []

        for r in rows:
            label = str(r.get("sensor_name") or r.get("device_id") or "unknown")
            stat = str(r.get("status") or "unknown").lower()
            raw_stat = str(r.get("raw_status") or stat).lower()
            is_dis = bool(r.get("disabled")) or stat in {"disabled", "off"} or raw_stat == "off"
            dis_cnt = int(r.get("disabled_count") or 0)
            miss_cnt = int(r.get("missing_count") or 0)
            off_win = int(r.get("offline_windows") or 0)
            is_off = (not is_dis) and (stat == "offline" or raw_stat == "offline")

            if is_dis:
                telemetry_state = "disabled"
                disabled.append(label)
            elif is_off:
                telemetry_state = "offline"
                offline_sensors.append(label)
            elif miss_cnt > 0 or stat in {"partial", "missing", "no_reading"}:
                telemetry_state = "missing_readings" if stat != "no_reading" else "no_historical_data"
            elif stat in {"ok", "recorded"}:
                telemetry_state = "ok"
            elif stat in {"not_configured", "unconfigured"}:
                telemetry_state = "not_configured"
            else:
                telemetry_state = "unknown"

            if not is_dis and dis_cnt > 0:
                historically_disabled.append(label)
            if not is_dis and dis_cnt == 0 and (miss_cnt > 0 or off_win > 0):
                missing_only_sensors.append(label)

            sensor_classifications.append(
                {
                    "sensor_name": r.get("sensor_name"),
                    "device_id": r.get("device_id"),
                    "telemetry_state": telemetry_state,
                    "status": stat,
                    "raw_status": raw_stat,
                    "currently_disabled": is_dis,
                    "historically_disabled": bool(dis_cnt > 0),
                    "disabled_count": dis_cnt,
                    "missing_count": miss_cnt,
                    "offline_windows": off_win,
                    "completeness_pct": r.get("completeness_pct"),
                    "last_seen_at": str(r.get("last_seen_at")) if r.get("last_seen_at") is not None else None,
                }
            )

        raw_summary: dict[str, int] = defaultdict(int)
        for r in rows:
            rs = str(r.get("raw_status") or r.get("status") or "unknown").lower()
            raw_summary[rs] += 1

        missing_total = sum(int(r.get("missing_count") or 0) for r in rows)
        disabled_total = sum(int(r.get("disabled_count") or 0) for r in rows)
        offline_total = sum(int(r.get("offline_windows") or 0) for r in rows)
        comps = [float(r["completeness_pct"]) for r in rows if r.get("completeness_pct") is not None]
        avg_comp = round(sum(comps) / len(comps), 2) if comps else None
        statuses = {str(r.get("status") or "unknown").lower() for r in rows}

        if statuses.issubset({"ok", "recorded"}):
            overall = "ok"
        elif "offline" in statuses:
            overall = "offline"
        elif "invalid" in statuses:
            overall = "invalid"
        elif statuses.issubset({"disabled", "off"}):
            overall = "disabled"
        else:
            overall = sorted(statuses - {"ok", "recorded"})[0]

        return ProviderCoverageResult(
            status="ok",
            farm_id=farm_id,
            plot_id=plot_id,
            devices=rows,
            overall_status=overall,
            raw_status_summary=dict(raw_summary),
            completeness_pct=avg_comp,
            missing_readings_count=missing_total,
            disabled_count=disabled_total,
            offline_windows=offline_total,
            disabled_sensors=disabled,
            currently_disabled_sensors=disabled,
            historically_disabled_sensors=list(dict.fromkeys(historically_disabled)),
            offline_sensors=list(dict.fromkeys(offline_sensors)),
            missing_only_sensors=list(dict.fromkeys(missing_only_sensors)),
            sensor_classifications=sensor_classifications,
        )
