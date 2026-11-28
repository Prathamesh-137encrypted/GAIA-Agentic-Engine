"""pgvector semantic search tool enforcing embedding compatibility & farm/plot scoping."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.providers.embedder import (
    EmbeddingConfig,
    QueryEmbedderProtocol,
    l2_normalize,
    preprocess_query_text,
    validate_embedder_compatibility,
)
from gaia.providers.farm_data.base import FarmDataProvider
from gaia.tools.base import BaseTool, SourceCitation, ToolResult, sanitize_text
from gaia.tools.farm._auth import check_farm_scope


class FarmSemanticSearchInput(BaseModel):
    farm_id: str = Field(min_length=1, max_length=128)
    plot_id: str | None = Field(default=None, max_length=128)
    query: str = Field(min_length=2, max_length=300)
    source_types: list[str] | None = None
    time_start: datetime | None = None
    time_end: datetime | None = None
    top_k: int = Field(default=5, ge=1, le=10)


class FarmSemanticSearchOutput(BaseModel):
    farm_id: str
    plot_id: str | None = None
    embedding_model: str | None = None
    embedding_version: str | None = None
    chunks: list[dict[str, Any]] = Field(default_factory=list)


class FarmSemanticSearchTool(BaseTool[FarmSemanticSearchInput, FarmSemanticSearchOutput]):
    name = "farm_semantic_search"
    description = "Retrieve farm-scoped observations and knowledge chunks via compatible pgvector search."
    input_schema = FarmSemanticSearchInput
    output_schema = FarmSemanticSearchOutput
    timeout_sec = 8.0

    def __init__(
        self,
        provider: FarmDataProvider | None = None,
        *,
        embedder: QueryEmbedderProtocol | None = None,
        embedding_config: EmbeddingConfig | None = None,
    ) -> None:
        self._provider = provider
        self._embedder = embedder
        self._embedding_config = embedding_config or EmbeddingConfig()

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        # Let _run verify tenant authorization first
        return True, None, None

    async def _run(self, context: AgentContext, args: FarmSemanticSearchInput) -> ToolResult:
        auth_err = check_farm_scope(self.name, context, args.farm_id, args.plot_id)
        if auth_err is not None:
            return auth_err

        emb_ok, emb_reason, emb_msg = validate_embedder_compatibility(
            self._embedder, self._embedding_config
        )
        if not emb_ok:
            return ToolResult(
                tool_name=self.name,
                status="unavailable",
                reason_code=emb_reason,
                message=emb_msg,
            )

        if self._provider is None:
            return ToolResult(
                tool_name=self.name,
                status="unavailable",
                reason_code="farm_db_not_configured",
                message="FarmDataProvider is not configured for semantic vector retrieval.",
            )

        prov_ok, prov_reason = self._provider.is_semantic_configured()
        if not prov_ok:
            return ToolResult(
                tool_name=self.name,
                status="unavailable",
                reason_code=prov_reason or "backend_schema_not_configured",
                message="Backend knowledge/pgvector schema mapping or PostgreSQL URL is not configured.",
            )

        assert self._embedder is not None and self._embedding_config.model and self._embedding_config.version
        preprocessed = preprocess_query_text(args.query, self._embedding_config)
        vec = [float(x) for x in self._embedder.embed_query(preprocessed)]
        if len(vec) != self._embedding_config.dimensions:
            return ToolResult(
                tool_name=self.name,
                status="unavailable",
                reason_code="embedding_model_mismatch",
                message=(
                    f"Embedder output dimension ({len(vec)}) did not match expected "
                    f"({self._embedding_config.dimensions})."
                ),
            )
        if self._embedding_config.normalize_l2:
            vec = l2_normalize(vec)

        res = await self._provider.semantic_search(
            farm_id=args.farm_id,
            plot_id=args.plot_id,
            query_vector=vec,
            embedding_model=self._embedding_config.model,
            embedding_version=self._embedding_config.version,
            distance_metric=self._embedding_config.distance,
            source_types=args.source_types,
            time_start=args.time_start,
            time_end=args.time_end,
            top_k=args.top_k,
        )
        if res.status in {"unavailable", "error"}:
            return ToolResult(
                tool_name=self.name,
                status=res.status,
                reason_code=res.reason_code,
                message=res.message,
            )

        chunks_out: list[dict[str, Any]] = []
        citations: list[SourceCitation] = []
        for idx, chunk in enumerate(res.chunks):
            cid = str(chunk.get("id") or f"chunk_{idx + 1}")
            title = sanitize_text(str(chunk.get("title") or cid), max_len=160)
            content = sanitize_text(str(chunk.get("content") or ""), max_len=500)
            stype = str(chunk.get("source_type") or "knowledge")
            chunks_out.append(
                {
                    "id": cid,
                    "source_type": stype,
                    "title": title,
                    "content": content,
                    "score": chunk.get("score"),
                    "time_range": chunk.get("time_range"),
                    "metadata": chunk.get("metadata") or {},
                }
            )
            citations.append(
                SourceCitation(
                    source_id=cid,
                    title=title,
                    source_type=stype,
                    snippet=content[:240],
                    untrusted_reference=(stype in {"web", "external_doc"}),
                )
            )

        out = FarmSemanticSearchOutput(
            farm_id=res.farm_id,
            plot_id=res.plot_id,
            embedding_model=res.embedding_model,
            embedding_version=res.embedding_version,
            chunks=chunks_out,
        )
        return ToolResult(
            tool_name=self.name,
            status="success" if chunks_out else "empty",
            reason_code=res.reason_code,
            data=out.model_dump(),
            sources=citations,
        )
