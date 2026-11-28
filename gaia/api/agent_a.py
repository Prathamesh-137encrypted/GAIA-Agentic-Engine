"""Internal synchronous Agent A (Farm Assistant) endpoint for GAIA Backend."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from gaia.agents.agent_a.context import AgentAContext
from gaia.agents.agent_a.schemas import AgentAChatRequest, AgentAChatResponse
from gaia.api.auth import ServiceCaller, get_container, verify_service_caller
from gaia.container import Container

router = APIRouter(prefix="/internal/v1/agent-a", tags=["Agent A Internal Execution"])


@router.post(
    "/chat",
    response_model=AgentAChatResponse,
    status_code=status.HTTP_200_OK,
)
async def execute_agent_a_chat(
    request: AgentAChatRequest,
    _caller: ServiceCaller = Depends(verify_service_caller),
    container: Container = Depends(get_container),
) -> AgentAChatResponse:
    """Validate trusted Backend text request, run stateless Agent A, and return grounded JSON."""
    context = AgentAContext.from_chat_request(request)
    return await container.agent_a.run(context=context)
