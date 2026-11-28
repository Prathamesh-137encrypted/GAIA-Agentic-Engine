"""Conditional Gemini second-opinion tool (never overwrites or averages local scores)."""

from __future__ import annotations

import base64
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.agents.prompts.visual_agronomy import GEMINI_SECOND_OPINION_PROMPT
from gaia.tools.base import BaseTool, ToolResult


class GeminiProviderProtocol(Protocol):
    async def second_opinion(
        self,
        *,
        image_bytes: bytes,
        prompt: str,
        crop_hint: str | None,
    ) -> dict[str, Any]:
        """Return structured second-opinion dict from external Gemini VLM."""


class GeminiSecondOpinionInput(BaseModel):
    image_b64: str = Field(min_length=8)
    local_plant: str
    local_condition: str
    local_health_status: Literal["healthy", "unhealthy", "uncertain"]
    crop_hint: str | None = None
    raw_observations: dict[str, str] = Field(default_factory=dict)


class GeminiSecondOpinionOutput(BaseModel):
    provider: str = "gemini"
    plant: str
    health_status: Literal["healthy", "unhealthy", "uncertain"]
    condition: str
    possible_diagnosis: str = ""
    visible_evidence: list[str] = Field(default_factory=list)
    differential: list[str] = Field(default_factory=list)
    notes: str = ""
    agrees_with_local: bool | None = None
    comparison_summary: str = ""


class GeminiSecondOpinionTool(BaseTool[GeminiSecondOpinionInput, GeminiSecondOpinionOutput]):
    name = "gemini_second_opinion"
    description = "Request an independent Gemini second opinion on ambiguous acceptable-quality plant images."
    input_schema = GeminiSecondOpinionInput
    output_schema = GeminiSecondOpinionOutput
    timeout_sec = 20.0

    def __init__(self, provider: GeminiProviderProtocol | None = None) -> None:
        self._provider = provider

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        if self._provider is None:
            return False, "provider_not_configured", "Gemini provider is not configured."
        return True, None, None

    async def _run(self, context: AgentContext, args: GeminiSecondOpinionInput) -> ToolResult:
        if not context.allow_external_vision:
            return ToolResult(
                tool_name=self.name,
                status="skipped",
                reason_code="external_vision_disallowed",
                message="External vision review skipped by privacy/consent setting.",
            )
        assert self._provider is not None
        image_bytes = base64.b64decode(args.image_b64)
        context_note = (
            f"\nCrop hint: {args.crop_hint or 'unspecified'}.\n"
            f"Local visual observations (for reference comparison only): {args.raw_observations}."
        )
        raw = await self._provider.second_opinion(
            image_bytes=image_bytes,
            prompt=GEMINI_SECOND_OPINION_PROMPT + context_note,
            crop_hint=args.crop_hint,
        )
        ext_plant = str(raw.get("plant") or "Unknown")
        ext_cond = str(raw.get("condition") or "Uncertain")
        ext_health = str(raw.get("health_status") or "uncertain").lower()
        if ext_health not in {"healthy", "unhealthy", "uncertain"}:
            ext_health = "uncertain"

        agrees = (
            ext_plant.strip().lower() == args.local_plant.strip().lower()
            and ext_cond.strip().lower() == args.local_condition.strip().lower()
        )
        summary = (
            f"Gemini agrees with local assessment ({ext_plant}: {ext_cond})."
            if agrees
            else f"Gemini differs ({ext_plant}: {ext_cond}) vs local ({args.local_plant}: {args.local_condition}); local assessment preserved."
        )
        out = GeminiSecondOpinionOutput(
            provider=str(raw.get("provider") or "gemini"),
            plant=ext_plant,
            health_status=ext_health,  # type: ignore[arg-type]
            condition=ext_cond,
            possible_diagnosis=str(raw.get("possible_diagnosis") or ""),
            visible_evidence=[str(x) for x in (raw.get("visible_evidence") or [])],
            differential=[str(x) for x in (raw.get("differential") or [])],
            notes=str(raw.get("notes") or ""),
            agrees_with_local=agrees,
            comparison_summary=summary,
        )
        return ToolResult(tool_name=self.name, status="success", data=out.model_dump())
