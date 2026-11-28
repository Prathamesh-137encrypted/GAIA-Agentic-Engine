"""Generic configurable TextLLMProvider abstraction for Agent A (decoupled from VLM)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import httpx
from pydantic import BaseModel, Field


class TextMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class TextGenerationResponse(BaseModel):
    text: str
    model: str
    provider: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class TextLLMConfig:
    """Configuration for a configurable text LLM provider (never hardcodes credentials)."""

    provider: str = "none"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    timeout_sec: float = 20.0

    def is_configured(self) -> bool:
        mode = (self.provider or "none").strip().lower()
        if mode in {"", "none", "disabled"}:
            return False
        if not self.model:
            return False
        if mode == "openai_compatible":
            return bool(self.base_url and self.api_key)
        return True


class TextLLMProvider(ABC):
    """Abstract asynchronous text-only LLM interface consumed by Agent A."""

    provider_name: str = "none"
    model_id: str | None = None

    @abstractmethod
    def is_configured(self) -> tuple[bool, str | None]:
        """Return (ready, reason_code) describing whether a live provider is configured."""

    @abstractmethod
    async def generate_text(
        self,
        *,
        system_prompt: str,
        messages: list[TextMessage],
        response_format: Literal["text", "json"] = "text",
        max_tokens: int = 900,
        temperature: float = 0.1,
    ) -> TextGenerationResponse:
        """Generate grounded text or JSON strictly from the supplied prompt and messages."""


class OpenAICompatibleTextLLMProvider(TextLLMProvider):
    """Configurable OpenAI-compatible HTTP chat-completions adapter over httpx."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        timeout_sec: float = 20.0,
    ) -> None:
        self.model_id = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout_sec = max(1.0, float(timeout_sec))

    def is_configured(self) -> tuple[bool, str | None]:
        if not (self.model_id and self._base_url and self._api_key):
            return False, "text_llm_not_configured"
        return True, None

    async def generate_text(
        self,
        *,
        system_prompt: str,
        messages: list[TextMessage],
        response_format: Literal["text", "json"] = "text",
        max_tokens: int = 900,
        temperature: float = 0.1,
    ) -> TextGenerationResponse:
        assert self.model_id
        payload_messages = [{"role": "system", "content": system_prompt}]
        payload_messages.extend({"role": m.role, "content": m.content} for m in messages)
        body: dict[str, object] = {
            "model": self.model_id,
            "messages": payload_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format == "json":
            body["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(timeout=self._timeout_sec) as client:
            resp = await client.post(
                f"{self._base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
            )
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "")
        usage = data.get("usage") or {}
        return TextGenerationResponse(
            text=content,
            model=self.model_id,
            provider=self.provider_name,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )


def validate_text_llm_provider(
    provider: TextLLMProvider | None,
) -> tuple[bool, str, str | None, str | None]:
    """Return (ready, provider_name, model_id, reason_code) without leaking secrets."""
    if provider is None:
        return False, "none", None, "text_llm_not_configured"
    ok, reason = provider.is_configured()
    return ok, provider.provider_name, provider.model_id, (None if ok else (reason or "text_llm_not_configured"))
