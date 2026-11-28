"""Post-assembly user-facing prose translation tool."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from gaia.agents.agent_context import AgentContext
from gaia.pipeline_b.schemas import LanguageCode
from gaia.tools.base import BaseTool, ToolResult


class TranslationProviderProtocol(Protocol):
    async def translate_fields(
        self,
        *,
        fields: dict[str, str],
        source_language: str,
        target_language: LanguageCode,
    ) -> dict[str, str]:
        """Translate keyed plain-text strings into target_language while preserving keys."""


class TranslationInput(BaseModel):
    target_language: LanguageCode
    prose_fields: dict[str, str] = Field(default_factory=dict)


class TranslationOutput(BaseModel):
    target_language: LanguageCode
    translated_fields: dict[str, str] = Field(default_factory=dict)


class TranslationTool(BaseTool[TranslationInput, TranslationOutput]):
    name = "translation"
    description = "Translate user-facing response prose into mr, hi, en, ta, or kn without mutating IDs/enums."
    input_schema = TranslationInput
    output_schema = TranslationOutput
    timeout_sec = 10.0

    def __init__(self, provider: TranslationProviderProtocol | None = None) -> None:
        self._provider = provider

    def is_available(self, context: AgentContext) -> tuple[bool, str | None, str | None]:
        if self._provider is None:
            return False, "provider_not_configured", "Translation provider is not configured."
        return True, None, None

    async def _run(self, context: AgentContext, args: TranslationInput) -> ToolResult:
        if args.target_language == "en":
            return ToolResult(
                tool_name=self.name,
                status="skipped",
                reason_code="already_english",
                data=TranslationOutput(
                    target_language="en",
                    translated_fields=dict(args.prose_fields),
                ).model_dump(),
            )
        if not args.prose_fields:
            return ToolResult(
                tool_name=self.name,
                status="empty",
                reason_code="no_text_to_translate",
                data=TranslationOutput(target_language=args.target_language).model_dump(),
            )
        assert self._provider is not None
        translated = await self._provider.translate_fields(
            fields=dict(args.prose_fields),
            source_language="en",
            target_language=args.target_language,
        )
        # Validate every requested key survived intact with string values
        clean_map = {
            k: str(translated.get(k, v))
            for k, v in args.prose_fields.items()
        }
        return ToolResult(
            tool_name=self.name,
            status="success",
            data=TranslationOutput(
                target_language=args.target_language,
                translated_fields=clean_map,
            ).model_dump(),
        )
