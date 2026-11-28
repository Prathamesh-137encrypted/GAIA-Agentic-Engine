"""Shared ToolRegistry enforcing explicit per-agent allowlists and execution budgets."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel

from gaia.agents.agent_context import AgentContext
from gaia.tools.base import BaseTool, ToolResult, ToolTraceEntry

AGENT_B_ALLOWLIST: tuple[str, ...] = (
    "vision_diagnosis",
    "gemini_second_opinion",
    "web_search",
    "remedy_research",
    "treatment_verification",
    "farm_telemetry_query",
    "farm_semantic_search",
    "farm_coverage",
    "farm_context",
    "weather",
    "nearby_agri_shops",
    "translation",
)

AGENT_A_ALLOWLIST: tuple[str, ...] = (
    "farm_telemetry_query",
    "farm_semantic_search",
    "farm_coverage",
    "farm_context",
    "web_search",
    "remedy_research",
    "treatment_verification",
    "weather",
    "translation",
)


class ToolRegistry:
    """Central reusable registry with strict per-agent tool allowlists."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool[Any, Any]] = {}
        self._allowlists: dict[str, set[str]] = {}

    def register(self, tool: BaseTool[Any, Any]) -> None:
        """Register a shared tool without automatically granting it to any agent."""
        self._tools[tool.name] = tool

    def grant_agent_allowlist(self, agent_name: str, tool_names: Iterable[str]) -> None:
        """Assign explicit allowlisted tool names for an agent."""
        self._allowlists[agent_name] = set(tool_names)

    def is_allowed(self, agent_name: str, tool_name: str) -> bool:
        return tool_name in self._allowlists.get(agent_name, set())

    def list_for_agent(self, agent_name: str) -> list[BaseTool[Any, Any]]:
        allowed = self._allowlists.get(agent_name, set())
        return [t for name, t in self._tools.items() if name in allowed]

    def get_for_agent(self, agent_name: str, tool_name: str) -> BaseTool[Any, Any]:
        if not self.is_allowed(agent_name, tool_name):
            raise PermissionError(f"Tool {tool_name!r} is not allowlisted for agent {agent_name!r}.")
        if tool_name not in self._tools:
            raise KeyError(f"Tool {tool_name!r} is not registered.")
        return self._tools[tool_name]

    async def execute_for_agent(
        self,
        agent_name: str,
        tool_name: str,
        context: AgentContext,
        raw_args: dict[str, Any] | BaseModel,
        *,
        purpose_code: str = "",
        calls_used: int = 0,
        trace_sink: list[ToolTraceEntry] | None = None,
    ) -> tuple[ToolResult, ToolTraceEntry]:
        """Enforce allowlist, call budget, validation, timeout, and trace recording."""
        now_iso = datetime.now(timezone.utc).isoformat()
        if not self.is_allowed(agent_name, tool_name):
            msg = f"Tool {tool_name!r} is not allowlisted for agent {agent_name!r}."
            res = ToolResult(tool_name=tool_name, status="error", reason_code="tool_not_allowlisted", message=msg)
            trace = ToolTraceEntry(
                tool_name=tool_name,
                purpose_code=purpose_code or "policy_blocked",
                status="error",
                reason_code="tool_not_allowlisted",
                started_at=now_iso,
                ended_at=now_iso,
                duration_ms=0.0,
                sanitized_error=msg,
            )
            if trace_sink is not None:
                trace_sink.append(trace)
            return res, trace

        if tool_name not in self._tools:
            msg = f"Tool {tool_name!r} is not registered."
            res = ToolResult(tool_name=tool_name, status="unavailable", reason_code="tool_not_registered", message=msg)
            trace = ToolTraceEntry(
                tool_name=tool_name,
                purpose_code=purpose_code or "missing_registration",
                status="unavailable",
                reason_code="tool_not_registered",
                started_at=now_iso,
                ended_at=now_iso,
                duration_ms=0.0,
            )
            if trace_sink is not None:
                trace_sink.append(trace)
            return res, trace

        if calls_used >= context.max_tool_calls:
            msg = f"Max tool call budget ({context.max_tool_calls}) reached."
            res = ToolResult(tool_name=tool_name, status="skipped", reason_code="max_tool_calls_reached", message=msg)
            trace = ToolTraceEntry(
                tool_name=tool_name,
                purpose_code=purpose_code or "budget_guard",
                status="skipped",
                reason_code="max_tool_calls_reached",
                started_at=now_iso,
                ended_at=now_iso,
                duration_ms=0.0,
            )
            if trace_sink is not None:
                trace_sink.append(trace)
            return res, trace

        tool = self._tools[tool_name]
        res, trace = await tool.execute(context, raw_args, purpose_code=purpose_code)
        if trace_sink is not None:
            trace_sink.append(trace)
        return res, trace
