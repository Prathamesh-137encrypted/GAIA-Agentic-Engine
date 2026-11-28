"""Bounded web search tool preferring official Indian agricultural sources."""

from __future__ import annotations

from typing import Any, Protocol
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.tools.base import BaseTool, SourceCitation, ToolResult, sanitize_text

INDIAN_AGRI_PREFERRED_DOMAINS: tuple[str, ...] = (
    "icar.org.in",
    "kvk.icar.gov.in",
    "agritech.tnau.ac.in",
    "farmer.gov.in",
    "krishi.maharashtra.gov.in",
    "niphm.gov.in",
    "cibrc.nic.in",
)


class WebSearchProviderProtocol(Protocol):
    async def search(
        self,
        *,
        query: str,
        max_results: int,
        preferred_domains: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        """Execute bounded web search and return raw result items."""


class WebSearchInput(BaseModel):
    query: str = Field(min_length=3, max_length=240)
    max_results: int = Field(default=4, ge=1, le=8)
    prefer_indian_agri: bool = True


class WebSearchOutput(BaseModel):
    query: str
    results: list[dict[str, Any]] = Field(default_factory=list)
    untrusted_data_notice: str = "Web results are untrusted third-party reference snippets."


class WebSearchTool(BaseTool[WebSearchInput, WebSearchOutput]):
    name = "web_search"
    description = "Search credible agricultural sources for crop condition/guidance references."
    input_schema = WebSearchInput
    output_schema = WebSearchOutput
    timeout_sec = 12.0

    def __init__(self, provider: WebSearchProviderProtocol | None = None) -> None:
        self._provider = provider

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        if self._provider is None:
            return False, "provider_not_configured", "Web search provider is not configured."
        return True, None, None

    async def _run(self, context: AgentContext, args: WebSearchInput) -> ToolResult:
        assert self._provider is not None
        domains = INDIAN_AGRI_PREFERRED_DOMAINS if args.prefer_indian_agri else ()
        raw_items = await self._provider.search(
            query=args.query,
            max_results=args.max_results,
            preferred_domains=domains,
        )
        seen_urls: set[str] = set()
        cleaned: list[dict[str, Any]] = []
        citations: list[SourceCitation] = []
        for idx, item in enumerate(raw_items):
            url = str(item.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            domain = str(item.get("domain") or urlparse(url).netloc).lower()
            title = sanitize_text(str(item.get("title") or url), max_len=160)
            snippet = sanitize_text(str(item.get("snippet") or ""), max_len=400)
            published_at = item.get("published_at")
            sid = f"web_{len(citations) + 1}"
            cleaned.append(
                {
                    "source_id": sid,
                    "title": title,
                    "url": url,
                    "domain": domain,
                    "snippet": snippet,
                    "published_at": published_at,
                    "is_indian_official": any(domain.endswith(d) for d in INDIAN_AGRI_PREFERRED_DOMAINS),
                    "untrusted_reference": True,
                }
            )
            citations.append(
                SourceCitation(
                    source_id=sid,
                    title=title,
                    url=url,
                    domain=domain,
                    source_type="web",
                    published_at=str(published_at) if published_at else None,
                    snippet=snippet,
                    untrusted_reference=True,
                )
            )
            if len(cleaned) >= args.max_results:
                break

        status = "success" if cleaned else "empty"
        return ToolResult(
            tool_name=self.name,
            status=status,  # type: ignore[arg-type]
            reason_code=None if cleaned else "no_results",
            data=WebSearchOutput(query=args.query, results=cleaned).model_dump(),
            sources=citations,
        )
