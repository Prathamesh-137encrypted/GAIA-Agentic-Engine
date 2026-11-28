"""Stateless request context builder for GAIA Agent A."""

from __future__ import annotations

from dataclasses import dataclass

from gaia.agents.agent_a.schemas import AgentAChatRequest, AgentAMode, ConversationTurn
from gaia.agents.agent_context import AgentContext


@dataclass(frozen=True)
class AgentAContext:
    """Ephemeral per-request context wrapping trusted shared tool scope & turn history."""

    tool_context: AgentContext
    mode: AgentAMode
    message: str
    conversation_history: tuple[ConversationTurn, ...] = ()
    allow_web_search: bool | None = None
    lookback_hours: int = 72
    crop_hint: str | None = None

    @classmethod
    def from_chat_request(
        cls,
        req: AgentAChatRequest,
        *,
        max_tool_calls: int = 8,
        max_search_rounds: int = 1,
        per_tool_timeout_sec: float = 10.0,
        max_history_turns: int = 10,
    ) -> AgentAContext:
        """Build AgentAContext strictly from Backend-authenticated TrustedBackendContext."""
        tc = req.trusted_context
        is_auth = bool(tc.farm_authorized and tc.farm_id)
        tool_ctx = AgentContext(
            request_id=req.request_id,
            diagnosis_id=req.request_id,
            session_id=req.session_id,
            user_id=tc.user_id,
            requested_farm_id=tc.farm_id,
            authorized_farm_id=tc.farm_id if is_auth else None,
            authorized_plot_id=tc.plot_id if is_auth else None,
            authorized_device_id=tc.device_id if is_auth else None,
            farm_authorized=is_auth,
            language=req.language,
            crop_hint=req.crop_hint,
            user_question=req.message,
            requested_actions=("farm_context",) if req.mode == "query_my_farm" else ("research",),
            mobile_location=None,
            registered_farm_location=tc.registered_farm_location if is_auth else None,
            allow_external_vision=False,
            max_tool_calls=max_tool_calls,
            max_search_rounds=max_search_rounds,
            per_tool_timeout_sec=per_tool_timeout_sec,
        )
        bounded_history = tuple(req.conversation_history[-max_history_turns:])
        return cls(
            tool_context=tool_ctx,
            mode=req.mode,
            message=req.message.strip(),
            conversation_history=bounded_history,
            allow_web_search=req.allow_web_search,
            lookback_hours=req.lookback_hours,
            crop_hint=req.crop_hint,
        )
