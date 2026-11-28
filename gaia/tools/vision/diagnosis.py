"""VisionDiagnosisTool wrapping the existing ConvNeXt-Tiny + Qwen3-VL hybrid pipeline."""

from __future__ import annotations

import base64
from typing import Any

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.services.vision_diagnosis import VisionDiagnosisService
from gaia.tools.base import BaseTool, ToolResult


class VisionDiagnosisInput(BaseModel):
    image_b64: str = Field(min_length=8)
    crop_hint: str | None = None


class VisionDiagnosisOutput(BaseModel):
    plant: str
    health_status: str
    condition: str
    possible_diagnosis: str = ""
    is_plant: bool = True
    terminal_hint: str = "completed"
    hybrid_mode: str = "hybrid"
    confidence: float | None = None
    top_candidates: list[dict[str, Any]] = Field(default_factory=list)
    raw_observations: dict[str, str] = Field(default_factory=dict)


class VisionDiagnosisTool(BaseTool[VisionDiagnosisInput, VisionDiagnosisOutput]):
    """Registered tool interface around the sole canonical VisionDiagnosisService."""

    name = "vision_diagnosis"
    description = "Run local calibrated ConvNeXt-Tiny + Qwen3-VL hybrid plant leaf diagnosis."
    input_schema = VisionDiagnosisInput
    output_schema = VisionDiagnosisOutput
    timeout_sec = 90.0

    def __init__(self, vision_service: VisionDiagnosisService) -> None:
        self._vision = vision_service

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        rep = self._vision.readiness()
        if not rep.ready:
            return False, "vision_model_unavailable", "Local hybrid vision model is not ready."
        return True, None, None

    async def _run(self, context: AgentContext, args: VisionDiagnosisInput) -> ToolResult:
        raw_bytes = base64.b64decode(args.image_b64)
        exec_res = await self._vision.diagnose_image_async(
            raw_bytes,
            crop_hint=args.crop_hint,
        )
        d = exec_res.diagnosis
        out = VisionDiagnosisOutput(
            plant=d.plant,
            health_status=d.health_status,
            condition=d.condition,
            possible_diagnosis=d.possible_diagnosis,
            is_plant=d.is_plant,
            terminal_hint=d.terminal_hint,
            hybrid_mode=d.hybrid_mode,
            confidence=d.confidence,
            top_candidates=[c.model_dump() for c in d.top_candidates],
            raw_observations=d.raw_observations.model_dump(),
        )
        return ToolResult(tool_name=self.name, status="success", data=out.model_dump())
