"""Treatment verification gate blocking unverified pesticide dosages/labels."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.tools.base import BaseTool, SourceCitation, ToolResult, sanitize_text

_DOSAGE_OR_CHEMICAL_DETAIL_RE = re.compile(
    r"(\b\d+(?:\.\d+)?\s*(?:ml|g|gm|kg|l|lit|ppm|%)\s*(?:/|\s*per\s*)?\s*(?:l|lit|liter|litre|ha|acre|tank)?\b"
    r"|\bpre[- ]?harvest\b|\bphi\b|\bdilution\b|\bspray\s+interval\b)",
    flags=re.IGNORECASE,
)


class TreatmentVerificationInput(BaseModel):
    crop: str = Field(min_length=1, max_length=120)
    condition: str = Field(min_length=1, max_length=160)
    health_status: Literal["healthy", "unhealthy", "uncertain"]
    proposed_items: list[str] = Field(default_factory=list)
    sources: list[SourceCitation] = Field(default_factory=list)


class TreatmentVerificationOutput(BaseModel):
    verification_status: Literal["verified", "partial_unverified", "unverified", "not_applicable"]
    verified_items: list[str] = Field(default_factory=list)
    blocked_unverified_claims: list[str] = Field(default_factory=list)
    safe_guidance: list[str] = Field(default_factory=list)
    requires_kvk_confirmation: bool = True


class TreatmentVerificationTool(BaseTool[TreatmentVerificationInput, TreatmentVerificationOutput]):
    name = "treatment_verification"
    description = "Verify treatment recommendations and strip unverified chemical dosages or mixing rates."
    input_schema = TreatmentVerificationInput
    output_schema = TreatmentVerificationOutput
    timeout_sec = 5.0

    async def _run(self, context: AgentContext, args: TreatmentVerificationInput) -> ToolResult:
        if args.health_status == "healthy":
            out = TreatmentVerificationOutput(
                verification_status="not_applicable",
                safe_guidance=["Crop appears visually healthy; no disease treatment required."],
                requires_kvk_confirmation=False,
            )
            return ToolResult(tool_name=self.name, status="skipped", reason_code="healthy_crop", data=out.model_dump())

        verified_source_ids = {s.source_id for s in args.sources if s.verified_label}
        any_source_ids = {s.source_id for s in args.sources}
        verified_items: list[str] = []
        blocked: list[str] = []
        safe_guidance: list[str] = []

        for raw in args.proposed_items:
            item = sanitize_text(raw, max_len=360)
            has_dosage = bool(_DOSAGE_OR_CHEMICAL_DETAIL_RE.search(item))
            referenced_ids = set(re.findall(r"\[([^\]]+)\]", item))
            if has_dosage:
                if referenced_ids and referenced_ids.issubset(verified_source_ids):
                    verified_items.append(item)
                else:
                    blocked.append(item)
            elif referenced_ids and referenced_ids.intersection(any_source_ids):
                verified_items.append(item)
            else:
                # General non-chemical cultural advice without dosage can pass only as unverified advisory note
                safe_guidance.append(item)

        if blocked:
            safe_guidance.append(
                "Specific chemical dosages/schedules could not be verified against an official product label for this crop and were omitted. "
                "Consult your local KVK/agricultural officer and follow the registered product label."
            )
        if not verified_items and not blocked:
            safe_guidance.append(
                f"Verify exact registered management practices for {args.crop} ({args.condition}) with a local KVK/agronomist before spraying."
            )

        if verified_items and not blocked and verified_source_ids:
            status_val: Literal["verified", "partial_unverified", "unverified", "not_applicable"] = "verified"
        elif verified_items or safe_guidance:
            status_val = "partial_unverified" if (verified_items and blocked) else "unverified"
        else:
            status_val = "unverified"

        out = TreatmentVerificationOutput(
            verification_status=status_val,
            verified_items=verified_items,
            blocked_unverified_claims=blocked,
            safe_guidance=list(dict.fromkeys(safe_guidance)),
            requires_kvk_confirmation=True,
        )
        return ToolResult(
            tool_name=self.name,
            status="success" if (verified_items or blocked) else "empty",
            reason_code=None if verified_items else "chemical_details_unverified",
            data=out.model_dump(),
        )
