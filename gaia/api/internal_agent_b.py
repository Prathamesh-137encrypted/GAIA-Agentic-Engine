"""Internal synchronous Agent B execution endpoint for GAIA Backend."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import ValidationError

from gaia.agents.agent_context import AgentContext
from gaia.api.auth import ServiceCaller, get_container, verify_service_caller
from gaia.container import Container
from gaia.pipeline_b.schemas import AgentBExecutionResponse, InternalDiagnosisMetadata
from gaia.services.vision_diagnosis import ImageValidationError

router = APIRouter(prefix="/internal/v1/agent-b", tags=["Agent B Internal Execution"])


@router.post(
    "/diagnose",
    response_model=AgentBExecutionResponse,
    status_code=status.HTTP_200_OK,
)
async def execute_agent_b_diagnosis(
    image: UploadFile = File(...),
    metadata: str = Form(...),
    _caller: ServiceCaller = Depends(verify_service_caller),
    container: Container = Depends(get_container),
) -> AgentBExecutionResponse:
    """Validate trusted Backend request & binary image in memory, run Agent B, and return structured JSON."""
    try:
        meta_obj = json.loads(metadata)
        if not isinstance(meta_obj, dict):
            raise ValueError("metadata must be a JSON object")
        parsed_meta = InternalDiagnosisMetadata.model_validate(meta_obj)
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid Agent B execution metadata: {exc}",
        ) from exc

    raw_bytes = await image.read()
    context = AgentContext.from_internal_request(parsed_meta)

    try:
        return await container.agent.run(
            context=context,
            image_bytes=raw_bytes,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    finally:
        # Release uploaded memory buffer explicitly; no permanent image storage on disk
        await image.close()
        del raw_bytes
