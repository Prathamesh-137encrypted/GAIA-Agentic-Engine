"""Read-only SQLAlchemy Core PostgreSQL + pgvector FarmDataProvider.

Notes:
- Zero Backend ORM models or migrations live here.
- All table/view and column names come strictly from `PostgresSchemaMapping` (unconfigured by
  default so no unverified schema assumptions are made).
- Telemetry SQL and vector semantic retrieval are independently configurable.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, model_validator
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
    # Scrub postgresql://user:pass@host connection strings if driver echoed them
    return re.sub(r"postgresql(?:\+\w+)?://[^\s]+", "postgresql://[REDACTED]", msg)


class PostgresSchemaMapping(BaseModel):
    """Configurable read-only view/table & column mapping provided by Backend deployment."""

    # Telemetry view & columns
    telemetry_view: str | None = None
    telemetry_farm_col: str | None = None
    telemetry_plot_col: str | None = None
    telemetry_device_col: str | None = None
    telemetry_sensor_col: str | None = None
    telemetry_time_col: str | None = None
    telemetry_value_col: str | None = None
    telemetry_unit_col: str | None = None
    telemetry_quality_col: str | None = None

    # Coverage / device status view & columns
    coverage_view: str | None = None
    coverage_farm_col: str | None = None
    coverage_plot_col: str | None = None
    coverage_device_col: str | None = None
    coverage_sensor_col: str | None = None
    coverage_status_col: str | None = None
    coverage_last_seen_col: str | None = None
    coverage_completeness_col: str | None = None
    coverage_missing_count_col: str | None = None
    coverage_disabled_col: str | None = None
    coverage_time_col: str | None = None

    # Knowledge / pgvector view & columns
    knowledge_view: str | None = None
    knowledge_id_col: str | None = None
    knowledge_farm_col: str | None = None
    knowledge_plot_col: str | None = None
    knowledge_source_type_col: str | None = None
    knowledge_title_col: str | None = None
    knowledge_content_col: str | None = None
    knowledge_embedding_col: str | None = None
    knowledge_embedding_model_col: str | None = None
    knowledge_embedding_version_col: str | None = None
    knowledge_time_col: str | None = None
    knowledge_metadata_col: str | None = None

    @model_validator(mode="after")
    def _validate_all_identifiers(self) -> PostgresSchemaMapping:
        for fname in type(self).model_fields:
            setattr(self, fname, _validate_ident(getattr(self, fname)))
        return self

    def is_telemetry_ready(self) -> bool:
        return all(
            [
                self.telemetry_view,
                self.telemetry_farm_col,
                self.telemetry_sensor_col,
                self.telemetry_time_col,
                self.telemetry_value_col,
            ]
        )

    def is_coverage_ready(self) -> bool:
        return all(
            [
                self.coverage_view,
                self.coverage_farm_col,
                self.coverage_status_col,
            ]
        )

    def is_semantic_ready(self) -> bool:
        return all(
            [
                self.knowledge_view,
                self.knowledge_id_col,
                self.knowledge_farm_col,
                self.knowledge_content_col,
                self.knowledge_embedding_col,
            ]
        )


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
        self._engine_error: str | None = None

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
        params: dict[str, Any] = {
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

        if aggregate == "raw":
            sql = (
                f"SELECT {c_sensor} AS sensor_name, {c_time} AS recorded_at, {c_val} AS value, "
                f"{c_unit} AS unit, {c_qual} AS quality_status "
                f"FROM {tbl} WHERE {where_sql} ORDER BY {c_time} ASC LIMIT 500"
            )
            query_mode = "raw"
        else:
            # Parameterized SQL aggregates preserving NULL/missing/offline semantics (never COALESCE to 0)
            valid_val = (
                f"CASE WHEN {c_qual} = 'ok' THEN {c_val} ELSE NULL END"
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
                f"COUNT(*) FILTER (WHERE {c_qual} <> 'ok') AS non_ok_count, "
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
            return ProviderTelemetryResult(
                status="empty",
                reason_code="no_reading",
                farm_id=farm_id,
                plot_id=plot_id,
                query_mode=query_mode,
                series=[],
                coverage_status="no_reading",
                observation_count=0,
                time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
            )

        total_obs = (
            len(rows)
            if aggregate == "raw"
            else sum(int(r.get("reading_count") or 0) for r in rows)
        )
        statuses = {str(r.get("quality_status") or "unknown").lower() for r in rows}
        cov_status = "ok" if (total_obs > 0 and statuses == {"ok"}) else (sorted(statuses)[0] if statuses else "no_reading")
        return ProviderTelemetryResult(
            status="ok",
            farm_id=farm_id,
            plot_id=plot_id,
            query_mode=query_mode,
            series=rows,
            coverage_status=cov_status,
            observation_count=total_obs,
            time_coverage={"start": start_time.isoformat(), "end": end_time.isoformat()},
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
        c_farm = _quote_ident(s.knowledge_farm_col)
        c_content = _quote_ident(s.knowledge_content_col)
        c_emb = _quote_ident(s.knowledge_embedding_col)
        c_plot = _quote_ident(s.knowledge_plot_col) if s.knowledge_plot_col else None
        c_stype = _quote_ident(s.knowledge_source_type_col) if s.knowledge_source_type_col else "'knowledge'"
        c_title = _quote_ident(s.knowledge_title_col) if s.knowledge_title_col else "NULL"
        c_model = _quote_ident(s.knowledge_embedding_model_col) if s.knowledge_embedding_model_col else None
        c_ver = _quote_ident(s.knowledge_embedding_version_col) if s.knowledge_embedding_version_col else None
        c_time = _quote_ident(s.knowledge_time_col) if s.knowledge_time_col else None
        c_meta = _quote_ident(s.knowledge_metadata_col) if s.knowledge_metadata_col else "NULL"

        vec_literal = "[" + ",".join(f"{float(v):.8f}" for v in query_vector if math.isfinite(float(v))) + "]"
        params: dict[str, Any] = {
            "farm_id": farm_id,
            "qvec": vec_literal,
            "top_k": int(top_k),
        }
        where_parts = [f"{c_farm} = :farm_id"]
        if plot_id is not None and c_plot is not None:
            where_parts.append(f"{c_plot} = :plot_id")
            params["plot_id"] = plot_id
        if c_model is not None:
            where_parts.append(f"{c_model} = :emb_model")
            params["emb_model"] = embedding_model
        if c_ver is not None:
            where_parts.append(f"{c_ver} = :emb_version")
            params["emb_version"] = embedding_version
        if source_types and s.knowledge_source_type_col:
            st_ph = ", ".join(f":st_{i}" for i in range(len(source_types)))
            where_parts.append(f"{_quote_ident(s.knowledge_source_type_col)} IN ({st_ph})")
            for i, st in enumerate(source_types):
                params[f"st_{i}"] = st
        if time_start is not None and c_time is not None:
            where_parts.append(f"{c_time} >= :time_start")
            params["time_start"] = time_start
        if time_end is not None and c_time is not None:
            where_parts.append(f"{c_time} <= :time_end")
            params["time_end"] = time_end

        dist_expr = f"({c_emb} {op} CAST(:qvec AS vector))"
        score_expr = f"(1.0 - {dist_expr})" if distance_metric == "cosine" else (f"(-{dist_expr})" if distance_metric == "inner_product" else f"(1.0 / (1.0 + {dist_expr}))")
        time_sel = f"{c_time} AS recorded_at" if c_time is not None else "NULL AS recorded_at"

        sql = (
            f"SELECT {c_id} AS id, {c_stype} AS source_type, {c_title} AS title, "
            f"{c_content} AS content, {time_sel}, {c_meta} AS metadata, "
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

        cleaned_chunks: list[dict[str, Any]] = []
        for r in rows:
            meta = r.get("metadata")
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except json.JSONDecodeError:
                    meta = {"raw_metadata": meta}
            cleaned_chunks.append(
                {
                    "id": str(r["id"]),
                    "source_type": str(r.get("source_type") or "knowledge"),
                    "title": r.get("title") or str(r["id"]),
                    "content": str(r.get("content") or ""),
                    "score": round(float(r["similarity_score"]), 4) if r.get("similarity_score") is not None else None,
                    "time_range": str(r["recorded_at"]) if r.get("recorded_at") is not None else None,
                    "metadata": meta if isinstance(meta, dict) else {},
                }
            )

        return ProviderSemanticResult(
            status="ok" if cleaned_chunks else "empty",
            reason_code=None if cleaned_chunks else "no_matching_chunks",
            farm_id=farm_id,
            plot_id=plot_id,
            embedding_model=embedding_model,
            embedding_version=embedding_version,
            chunks=cleaned_chunks,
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
        c_dev = _quote_ident(s.coverage_device_col) if s.coverage_device_col else "NULL"
        c_sensor = _quote_ident(s.coverage_sensor_col) if s.coverage_sensor_col else "NULL"
        c_seen = _quote_ident(s.coverage_last_seen_col) if s.coverage_last_seen_col else "NULL"
        c_comp = _quote_ident(s.coverage_completeness_col) if s.coverage_completeness_col else "NULL"
        c_miss = _quote_ident(s.coverage_missing_count_col) if s.coverage_missing_count_col else "0"
        c_dis = _quote_ident(s.coverage_disabled_col) if s.coverage_disabled_col else "false"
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
            f"{c_seen} AS last_seen_at, {c_comp} AS completeness_pct, "
            f"{c_miss} AS missing_count, {c_dis} AS disabled "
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

        disabled = [
            str(r.get("sensor_name") or r.get("device_id"))
            for r in rows
            if bool(r.get("disabled")) or str(r.get("status", "")).lower() == "disabled"
        ]
        missing_total = sum(int(r.get("missing_count") or 0) for r in rows)
        comps = [float(r["completeness_pct"]) for r in rows if r.get("completeness_pct") is not None]
        avg_comp = round(sum(comps) / len(comps), 2) if comps else None
        statuses = {str(r.get("status") or "unknown").lower() for r in rows}
        overall = "ok" if statuses == {"ok"} else ("offline" if "offline" in statuses else sorted(statuses)[0])
        return ProviderCoverageResult(
            status="ok",
            farm_id=farm_id,
            plot_id=plot_id,
            devices=rows,
            overall_status=overall,
            completeness_pct=avg_comp,
            missing_readings_count=missing_total,
            disabled_sensors=disabled,
        )
