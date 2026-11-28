"""Configurable query embedder contract with strict ingestion compatibility checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol

DistanceMetric = Literal["cosine", "l2", "inner_product"]


@dataclass(frozen=True)
class EmbeddingConfig:
    """Embedding compatibility specification aligned with Backend ingestion."""

    model: str | None = None
    version: str | None = None
    dimensions: int | None = None
    distance: DistanceMetric = "cosine"
    normalize_l2: bool = True
    query_prefix: str = ""
    lowercase: bool = False

    def is_configured(self) -> bool:
        return bool(
            self.model
            and self.version
            and self.dimensions is not None
            and self.dimensions > 0
        )


class QueryEmbedderProtocol(Protocol):
    model_name: str
    model_version: str
    dimensions: int

    def embed_query(self, text: str) -> list[float]:
        """Embed preprocessed query text into a dense float vector matching Backend ingestion."""


def preprocess_query_text(text: str, config: EmbeddingConfig) -> str:
    """Apply deterministic query text normalization matching Backend preprocessing."""
    cleaned = " ".join(text.strip().split())
    if config.lowercase:
        cleaned = cleaned.lower()
    if config.query_prefix:
        return f"{config.query_prefix}{cleaned}"
    return cleaned


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return vec
    return [v / norm for v in vec]


def validate_embedder_compatibility(
    embedder: QueryEmbedderProtocol | None,
    config: EmbeddingConfig,
) -> tuple[bool, str | None, str | None]:
    """Verify embedder identity, version, and dimensions match Backend configuration."""
    if not config.is_configured():
        return (
            False,
            "embedding_model_not_configured",
            "Embedding compatibility configuration (model, version, dimensions) is not configured.",
        )
    if embedder is None:
        return (
            False,
            "embedding_model_not_configured",
            "Compatible query embedder instance is not configured.",
        )
    if embedder.model_name != config.model or embedder.model_version != config.version:
        return (
            False,
            "embedding_model_mismatch",
            f"Query embedder ({embedder.model_name}@{embedder.model_version}) does not match configured ingestion model ({config.model}@{config.version}).",
        )
    if embedder.dimensions != config.dimensions:
        return (
            False,
            "embedding_model_mismatch",
            f"Query embedder dimensions ({embedder.dimensions}) do not match configured dimensions ({config.dimensions}).",
        )
    return True, None, None
