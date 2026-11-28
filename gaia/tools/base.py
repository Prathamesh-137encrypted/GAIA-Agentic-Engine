"""Shared typed tool contract, sanitization, timeout, and trace helpers."""

from __future__ import annotations

import asyncio
import re
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from gaia.agents.agent_context import AgentContext

ToolStatus = Literal["success", "unavailable", "skipped", "empty", "error"]

_SECRET_PATTERNS = [
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(sk-[0-9A-Za-z\-_]{16,})"),
    re.compile(r"(tvly-[0-9A-Za-z\-_]{12,})"),
    re.compile(r"(Bearer\s+[0-9A-Za-z\-_.=]+)", flags=re.IGNORECASE),
    re.compile(r"([?&](?:key|api_key|appid|token)=)([^&\s]+)", flags=re.IGNORECASE),
]


def sanitize_text(text: str | None, max_len: int = 300) -> str:
    """Redact potential credentials/tokens and bound string length for traces and logs."""
    if not text:
        return ""
    cleaned = str(text)
    for pat in _SECRET_PATTERNS:
        if pat.groups == 2:
            cleaned = pat.sub(r"\1[REDACTED]", cleaned)
        else:
            cleaned = pat.sub("[REDACTED]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


class SourceCitation(BaseModel):
    source_id: str
    title: str
    url: str | None = None
    domain: str | None = None
    source_type: str = "web"
    published_at: str | None = None
    snippet: str | None = None
    verified_label: bool = False
    untrusted_reference: bool = True


class ToolResult(BaseModel):
    tool_name: str
    status: ToolStatus
    reason_code: str | None = None
    message: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    sources: list[SourceCitation] = Field(default_factory=list)
    duration_ms: float = 0.0


class ToolTraceEntry(BaseModel):
    """Sanitized operational trace record (zero private prompts, CoT, or secrets)."""

    tool_name: str
    purpose_code: str
    status: ToolStatus
    reason_code: str | None = None
    started_at: str
    ended_at: str
    duration_ms: float
    sanitized_error: str | None = None


InModelT = TypeVar("InModelT", bound=BaseModel)
OutModelT = TypeVar("OutModelT", bound=BaseModel)


class BaseTool(ABC, Generic[InModelT, OutModelT]):
    """Abstract typed tool contract executable by any authorized agent."""

    name: str
    description: str
    input_schema: type[InModelT]
    output_schema: type[OutModelT]
    timeout_sec: float = 10.0

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        """Check whether provider/repository prerequisites are satisfied."""
        return True, None, None

    @abstractmethod
    async def _run(self, context: AgentContext, args: InModelT) -> ToolResult:
        """Execute core tool behavior after validation and availability checks."""

    async def execute(
        self,
        context: AgentContext,
        raw_args: dict[str, Any] | BaseModel,
        *,
        purpose_code: str = "",
        timeout_sec: float | None = None,
    ) -> tuple[ToolResult, ToolTraceEntry]:
        started_dt = datetime.now(timezone.utc)
        t0 = time.perf_counter()

        def _finish(result: ToolResult, err: str | None = None) -> tuple[ToolResult, ToolTraceEntry]:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ended_dt = datetime.now(timezone.utc)
            res_with_time = result.model_copy(update={"duration_ms": dt_ms})
            trace = ToolTraceEntry(
                tool_name=self.name,
                purpose_code=purpose_code or "unspecified",
                status=res_with_time.status,
                reason_code=res_with_time.reason_code,
                started_at=started_dt.isoformat(),
                ended_at=ended_dt.isoformat(),
                duration_ms=dt_ms,
                sanitized_error=sanitize_text(err) if err else None,
            )
            return res_with_time, trace

        # 1. Typed input validation
        try:
            payload = raw_args.model_dump() if isinstance(raw_args, BaseModel) else dict(raw_args)
            parsed_args = self.input_schema.model_validate(payload)
        except ValidationError as exc:
            msg = sanitize_text(f"Invalid arguments for {self.name}: {exc}")
            return _finish(
                ToolResult(
                    tool_name=self.name,
                    status="error",
                    reason_code="invalid_arguments",
                    message=msg,
                ),
                err=msg,
            )

        # 2. Availability gate
        avail, unavail_code, unavail_msg = self.is_available(context)
        if not avail:
            return _finish(
                ToolResult(
                    tool_name=self.name,
                    status="unavailable",
                    reason_code=unavail_code or "unavailable",
                    message=unavail_msg or f"{self.name} is unavailable.",
                )
            )

        # 3. Bounded execution with timeout & normalized error handling
        eff_timeout = timeout_sec if timeout_sec is not None else min(self.timeout_sec, context.per_tool_timeout_sec)
        try:
            result = await asyncio.wait_for(self._run(context, parsed_args), timeout=eff_timeout)
        except asyncio.TimeoutError:
            msg = f"{self.name} timed out after {eff_timeout:.1f}s."
            return _finish(
                ToolResult(
                    tool_name=self.name,
                    status="error",
                    reason_code="timeout",
                    message=msg,
                ),
                err=msg,
            )
        except Exception as exc:
            msg = sanitize_text(f"{type(exc).__name__}: {exc}")
            return _finish(
                ToolResult(
                    tool_name=self.name,
                    status="error",
                    reason_code="execution_error",
                    message=msg,
                ),
                err=msg,
            )

        # 4. Typed output validation on active payloads
        if result.status in {"success", "empty"} and result.data:
            try:
                validated_out = self.output_schema.model_validate(result.data)
                result = result.model_copy(update={"data": validated_out.model_dump()})
            except ValidationError as exc:
                msg = sanitize_text(f"Tool output schema violation in {self.name}: {exc}")
                return _finish(
                    ToolResult(
                        tool_name=self.name,
                        status="error",
                        reason_code="invalid_output",
                        message=msg,
                    ),
                    err=msg,
                )

        err_text = result.message if result.status == "error" else None
        return _finish(result, err=err_text)
