"""Remedy research tool separating source-backed cultural, biological, and conditional checks."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.tools.base import BaseTool, SourceCitation, ToolResult, sanitize_text
from gaia.tools.research.web_search import INDIAN_AGRI_PREFERRED_DOMAINS, WebSearchProviderProtocol


class RemedyResearchInput(BaseModel):
    crop: str = Field(min_length=1, max_length=120)
    condition: str = Field(min_length=1, max_length=160)
    health_status: Literal["healthy", "unhealthy", "uncertain"]
    differential: list[str] = Field(default_factory=list)
    region: str = "Maharashtra, India"
    max_results: int = Field(default=4, ge=1, le=8)


class RemedyResearchOutput(BaseModel):
    crop: str
    condition: str
    is_uncertain: bool
    cultural_and_sanitation: list[str] = Field(default_factory=list)
    biological_and_preventive: list[str] = Field(default_factory=list)
    chemical_notes: list[str] = Field(default_factory=list)
    conditional_checks: list[str] = Field(default_factory=list)
    source_findings: list[dict[str, Any]] = Field(default_factory=list)


class RemedyResearchTool(BaseTool[RemedyResearchInput, RemedyResearchOutput]):
    name = "remedy_research"
    description = "Research cultural, sanitation, biological, and preventive agricultural management options."
    input_schema = RemedyResearchInput
    output_schema = RemedyResearchOutput
    timeout_sec = 12.0

    def __init__(self, search_provider: WebSearchProviderProtocol | None = None) -> None:
        self._search_provider = search_provider

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        if self._search_provider is None:
            return False, "provider_not_configured", "Remedy search provider is not configured."
        return True, None, None

    async def _run(self, context: AgentContext, args: RemedyResearchInput) -> ToolResult:
        if args.health_status == "healthy":
            return ToolResult(
                tool_name=self.name,
                status="skipped",
                reason_code="healthy_crop_no_treatment_needed",
                message="Healthy visual assessment does not trigger disease treatment research.",
            )
        assert self._search_provider is not None
        is_unc = args.health_status == "uncertain"
        diff_part = " OR ".join(args.differential[:2]) if (is_unc and args.differential) else ""
        query = f"{args.crop} {args.condition} {diff_part} IPM management {args.region}".strip()

        raw_items = await self._search_provider.search(
            query=query,
            max_results=args.max_results,
            preferred_domains=INDIAN_AGRI_PREFERRED_DOMAINS,
        )
        if not raw_items:
            return ToolResult(
                tool_name=self.name,
                status="empty",
                reason_code="no_credible_sources_found",
                message="No external management references returned for this crop/condition query.",
                data=RemedyResearchOutput(
                    crop=args.crop,
                    condition=args.condition,
                    is_uncertain=is_unc,
                ).model_dump(),
            )

        cultural: list[str] = []
        biological: list[str] = []
        chemical_notes: list[str] = []
        findings: list[dict[str, Any]] = []
        citations: list[SourceCitation] = []
        seen: set[str] = set()

        for item in raw_items:
            url = str(item.get("url") or "").strip()
            if not url or url in seen:
                continue
            seen.add(url)
            title = sanitize_text(str(item.get("title") or url), max_len=160)
            snippet = sanitize_text(str(item.get("snippet") or ""), max_len=350)
            sid = f"remedy_{len(citations) + 1}"
            lower = snippet.lower()
            if any(k in lower for k in ("sanit", "prune", "drain", "spacing", "crop rotation", "remove infected", "resistant")):
                cultural.append(f"[{sid}] {snippet}")
            elif any(k in lower for k in ("trichoderma", "neem", "pseudomonas", "biocontrol", "bio-control", "biological")):
                biological.append(f"[{sid}] {snippet}")
            elif any(k in lower for k in ("fungicide", "bactericide", "insecticide", "copper", "mancozeb", "chemical")):
                chemical_notes.append(f"[{sid}] {snippet}")
            else:
                cultural.append(f"[{sid}] {snippet}")

            findings.append({"source_id": sid, "title": title, "url": url, "snippet": snippet, "untrusted_reference": True})
            citations.append(
                SourceCitation(
                    source_id=sid,
                    title=title,
                    url=url,
                    domain=item.get("domain"),
                    source_type="agri_research",
                    published_at=item.get("published_at"),
                    snippet=snippet,
                    verified_label=bool(item.get("verified_label", False)),
                    untrusted_reference=True,
                )
            )

        conditional = (
            [f"Diagnosis is uncertain; verify field symptoms distinguishing {', '.join(args.differential[:3])} before applying any chemical control."]
            if is_unc and args.differential
            else []
        )
        out = RemedyResearchOutput(
            crop=args.crop,
            condition=args.condition,
            is_uncertain=is_unc,
            cultural_and_sanitation=cultural,
            biological_and_preventive=biological,
            chemical_notes=chemical_notes,
            conditional_checks=conditional,
            source_findings=findings,
        )
        return ToolResult(tool_name=self.name, status="success", data=out.model_dump(), sources=citations)
