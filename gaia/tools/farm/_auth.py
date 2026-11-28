"""Shared tenant/farm authorization and time-range guard helpers for farm tools."""

from __future__ import annotations

from datetime import datetime, timedelta

from gaia.agents.agent_context import AgentContext
from gaia.tools.base import ToolResult


def check_farm_scope(
    tool_name: str,
    context: AgentContext,
    farm_id: str,
    plot_id: str | None = None,
) -> ToolResult | None:
    """Enforce verified farm/plot scope; return rejection ToolResult if unauthorized."""
    if not context.farm_authorized or not context.authorized_farm_id:
        return ToolResult(
            tool_name=tool_name,
            status="error",
            reason_code="unauthorized_farm",
            message="Farm data access denied: caller is not authorized for a farm.",
        )
    if farm_id != context.authorized_farm_id:
        return ToolResult(
            tool_name=tool_name,
            status="error",
            reason_code="unauthorized_farm",
            message="Farm data access denied: requested farm_id does not match authorized farm.",
        )
    if plot_id is not None and context.authorized_plot_id is not None and plot_id != context.authorized_plot_id:
        return ToolResult(
            tool_name=tool_name,
            status="error",
            reason_code="unauthorized_plot",
            message="Plot data access denied: requested plot_id is outside authorized plot scope.",
        )
    return None


def check_time_window(
    tool_name: str,
    start_time: datetime,
    end_time: datetime,
    *,
    max_days: int = 90,
) -> ToolResult | None:
    """Validate bounded query window without allowing unbounded scans."""
    if start_time >= end_time:
        return ToolResult(
            tool_name=tool_name,
            status="error",
            reason_code="invalid_date_range",
            message="start_time must be strictly earlier than end_time.",
        )
    if (end_time - start_time) > timedelta(days=max_days):
        return ToolResult(
            tool_name=tool_name,
            status="error",
            reason_code="date_range_too_large",
            message=f"Requested date range exceeds maximum allowed {max_days} days.",
        )
    return None
