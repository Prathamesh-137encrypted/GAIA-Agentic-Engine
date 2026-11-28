"""Provider-independent TextLLMProvider contract, normalized messages/tools, and OpenAI/llama.cpp adapter."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field

from gaia.tools.base import sanitize_text

CompletionStatus = Literal["completed", "tool_calls", "refusal", "error"]
RoutingMode = Literal["primary_with_fallback", "primary_only", "fallback_only", "none"]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", flags=re.IGNORECASE | re.DOTALL)


def strip_reasoning_tokens(raw_text: str | None) -> str:
    """Remove internal chain-of-thought blocks (e.g. <think>...</think>) from model output."""
    if not raw_text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", str(raw_text))
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def is_local_url(url: str | None) -> bool:
    """Return True strictly when a URL targets loopback localhost/127.0.0.1/::1."""
    if not url:
        return False
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").strip().lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Decode dict or JSON-string tool arguments safely into a JSON object dict."""
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        txt = raw_args.strip()
        if not txt:
            return {}
        try:
            decoded = json.loads(txt)
            if isinstance(decoded, dict):
                return decoded
        except json.JSONDecodeError:
            return {}
    return {}


class ToolDefinition(BaseModel):
    """Normalized function/tool declaration independent of LLM vendor SDK."""

    name: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=2000)
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolCallRequest(BaseModel):
    """Normalized tool invocation emitted by an LLM provider."""

    call_id: str = Field(default_factory=lambda: f"call_{uuid4().hex[:12]}")
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    thought_signature: str | None = None


class TextMessage(BaseModel):
    """Normalized multi-turn message supporting user, assistant, tool_calls, and tool responses."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(default="", max_length=24000)
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMUsage(BaseModel):
    """Normalized token usage counts reported by a provider where available."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class TextGenerationResponse(BaseModel):
    """Normalized LLM generation output returned by any TextLLMProvider or router."""

    text: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    model: str
    provider: str
    completion_status: CompletionStatus = "completed"
    usage: LLMUsage | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    attempted_providers: list[str] = Field(default_factory=list)


class TextLLMProviderError(RuntimeError):
    """Normalized error carrying failover eligibility and redacted operational context."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_error",
        retryable_with_fallback: bool = True,
        provider: str = "unknown",
        model: str | None = None,
        contains_farm_context: bool = False,
    ) -> None:
        clean_msg = sanitize_text(message, max_len=280)
        super().__init__(clean_msg)
        self.code = code
        self.retryable_with_fallback = retryable_with_fallback
        self.provider = provider
        self.model = model
        self.contains_farm_context = contains_farm_context


@dataclass(frozen=True)
class TextLLMConfig:
    """Configuration snapshot for a text LLM provider (never hardcodes credentials)."""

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
            if is_local_url(self.base_url):
                return bool(self.base_url)
            return bool(self.base_url and self.api_key)
        return True


class TextLLMProvider(ABC):
    """Abstract asynchronous text & tool-calling LLM interface consumed by Agent A."""

    provider_name: str = "none"
    model_id: str | None = None
    supports_tool_calling: bool = False
    is_cloud_provider: bool = False

    @abstractmethod
    def is_configured(self) -> tuple[bool, str | None]:
        """Return (ready, reason_code) describing whether a live provider is configured."""

    async def probe_health(self) -> tuple[bool, str | None]:
        """Lightweight runtime readiness check (overridden by local/remote HTTP adapters)."""
        return self.is_configured()

    def provider_status(self) -> dict[str, Any]:
        """Safe structured readiness metadata (never includes secrets)."""
        ok, reason = self.is_configured()
        return {
            "provider": self.provider_name,
            "model": self.model_id,
            "configured": ok,
            "available": ok,
            "reason": reason,
            "is_cloud": self.is_cloud_provider,
            "supports_tool_calling": self.supports_tool_calling,
        }

    async def generate_chat(
        self,
        *,
        system_prompt: str,
        messages: list[TextMessage],
        tools: list[ToolDefinition] | None = None,
        response_format: Literal["text", "json"] = "text",
        max_tokens: int = 900,
        temperature: float = 0.1,
        timeout_sec: float | None = None,
        contains_farm_context: bool = False,
    ) -> TextGenerationResponse:
        """Full normalized chat + tool-calling entrypoint (defaults cleanly to generate_text)."""
        return await self.generate_text(
            system_prompt=system_prompt,
            messages=messages,
            response_format=response_format,
            max_tokens=max_tokens,
            temperature=temperature,
        )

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
    """OpenAI-compatible / local llama.cpp HTTP chat-completions adapter over httpx."""

    supports_tool_calling = True

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout_sec: float = 90.0,
        provider_name: str = "openai_compatible",
        local_only: bool = False,
        require_api_key: bool | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.model_id = model.strip() if model else None
        self._base_url = base_url.strip().rstrip("/") if base_url else ""
        self._api_key = (api_key or "").strip() or None
        self._timeout_sec = max(1.0, float(timeout_sec))
        self._local_only = local_only
        self._is_local = is_local_url(self._base_url)
        self.is_cloud_provider = not self._is_local
        if require_api_key is None:
            self._require_api_key = not self._is_local and provider_name != "llamacpp"
        else:
            self._require_api_key = require_api_key
        self._transport = transport

    def _chat_url(self) -> str:
        if self._base_url.endswith("/chat/completions"):
            return self._base_url
        if self._base_url.endswith("/v1"):
            return f"{self._base_url}/chat/completions"
        return f"{self._base_url}/v1/chat/completions"

    def _models_url(self) -> str:
        if self._base_url.endswith("/v1"):
            return f"{self._base_url}/models"
        return f"{self._base_url}/v1/models"

    def is_configured(self) -> tuple[bool, str | None]:
        if not self.model_id or not self._base_url:
            return False, "text_llm_not_configured"
        if self._local_only and not self._is_local:
            return False, "remote_local_llm_disallowed"
        if self._require_api_key and not self._api_key:
            return False, "text_llm_api_key_missing"
        return True, None

    async def probe_health(self) -> tuple[bool, str | None]:
        ok, reason = self.is_configured()
        if not ok:
            return False, reason
        try:
            async with httpx.AsyncClient(timeout=2.5, transport=self._transport, trust_env=not self._is_local) as client:
                headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
                resp = await client.get(self._models_url(), headers=headers)
                if resp.status_code >= 500:
                    return False, "provider_server_error"
                if resp.status_code in {401, 403}:
                    return False, "auth_failed"
                if resp.status_code >= 400:
                    return False, "provider_unavailable"
                data = resp.json()
                models = data.get("data") or []
                if isinstance(models, list) and models and self.model_id:
                    ids = {str(m.get("id") or "") for m in models if isinstance(m, dict)}
                    aliases = {str(m.get("id") or "").split("\\")[-1].split("/")[-1] for m in models if isinstance(m, dict)}
                    target = self.model_id.split("\\")[-1].split("/")[-1]
                    if target not in aliases and self.model_id not in ids:
                        return False, "model_not_found"
                return True, None
        except httpx.TimeoutException:
            return False, "provider_timeout"
        except httpx.RequestError:
            return False, "provider_connection_failed"
        except Exception:
            return False, "provider_unavailable"

    async def generate_chat(
        self,
        *,
        system_prompt: str,
        messages: list[TextMessage],
        tools: list[ToolDefinition] | None = None,
        response_format: Literal["text", "json"] = "text",
        max_tokens: int = 900,
        temperature: float = 0.1,
        timeout_sec: float | None = None,
        contains_farm_context: bool = False,
    ) -> TextGenerationResponse:
        ok, reason = self.is_configured()
        if not ok or not self.model_id:
            raise TextLLMProviderError(
                f"{self.provider_name} is not configured ({reason}).",
                code=reason or "text_llm_not_configured",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )

        payload_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for m in messages:
            if m.role == "tool":
                payload_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.tool_call_id or f"call_{uuid4().hex[:8]}",
                        "content": m.content,
                    }
                )
            elif m.role == "assistant" and m.tool_calls:
                payload_messages.append(
                    {
                        "role": "assistant",
                        "content": m.content or "",
                        "tool_calls": [
                            {
                                "id": tc.call_id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for tc in m.tool_calls
                        ],
                    }
                )
            else:
                payload_messages.append({"role": m.role, "content": m.content})

        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": payload_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            body["tools"] = [t.to_openai_tool() for t in tools]
            body["tool_choice"] = "auto"
        elif response_format == "json":
            body["response_format"] = {"type": "json_object"}

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        eff_timeout = max(1.0, float(timeout_sec or self._timeout_sec))
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=eff_timeout, transport=self._transport, trust_env=not self._is_local) as client:
                resp = await client.post(self._chat_url(), headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise TextLLMProviderError(
                f"{self.provider_name} timed out after {eff_timeout:.1f}s.",
                code="provider_timeout",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            ) from exc
        except httpx.RequestError as exc:
            raise TextLLMProviderError(
                f"{self.provider_name} connection error: {type(exc).__name__}",
                code="provider_connection_failed",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            ) from exc

        if resp.status_code == 404:
            raise TextLLMProviderError(
                f"Model {self.model_id!r} not found on {self.provider_name}.",
                code="model_not_found",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )
        if resp.status_code in {401, 403}:
            raise TextLLMProviderError(
                f"Authentication rejected by {self.provider_name} (HTTP {resp.status_code}).",
                code="auth_failed",
                retryable_with_fallback=self._is_local,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )
        if resp.status_code == 400 or resp.status_code == 422:
            raise TextLLMProviderError(
                f"Invalid request to {self.provider_name}: {resp.text[:160]}",
                code="invalid_request",
                retryable_with_fallback=False,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )
        if resp.status_code >= 500 or resp.status_code == 429 or resp.status_code == 503:
            raise TextLLMProviderError(
                f"{self.provider_name} server error (HTTP {resp.status_code}).",
                code="provider_server_error",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )
        if resp.status_code >= 400:
            raise TextLLMProviderError(
                f"{self.provider_name} error (HTTP {resp.status_code}).",
                code="provider_unavailable",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise TextLLMProviderError(
                f"Malformed JSON payload from {self.provider_name}.",
                code="invalid_response",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            ) from exc

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise TextLLMProviderError(
                f"Empty choices returned by {self.provider_name}.",
                code="invalid_response",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )

        msg = choices[0].get("message") or {}
        content = strip_reasoning_tokens(str(msg.get("content") or ""))
        raw_calls = msg.get("tool_calls") or []
        parsed_calls: list[ToolCallRequest] = []
        for idx, tc in enumerate(raw_calls):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            fname = str(fn.get("name") or "").strip()
            if not fname:
                continue
            raw_arg_val = fn.get("arguments")
            parsed_calls.append(
                ToolCallRequest(
                    call_id=str(tc.get("id") or f"call_{idx}_{uuid4().hex[:6]}"),
                    name=fname,
                    arguments=parse_tool_arguments(raw_arg_val),
                    raw_arguments=raw_arg_val if isinstance(raw_arg_val, str) else json.dumps(raw_arg_val),
                )
            )

        if not content and not parsed_calls:
            raise TextLLMProviderError(
                f"Unusable empty completion returned by {self.provider_name}.",
                code="invalid_response",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )

        usage_raw = data.get("usage") or {}
        p_tok = usage_raw.get("prompt_tokens")
        c_tok = usage_raw.get("completion_tokens")
        t_tok = usage_raw.get("total_tokens")
        usage = (
            LLMUsage(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=t_tok)
            if (p_tok is not None or c_tok is not None or t_tok is not None)
            else None
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return TextGenerationResponse(
            text=content,
            tool_calls=parsed_calls,
            model=self.model_id,
            provider=self.provider_name,
            completion_status="tool_calls" if parsed_calls else "completed",
            usage=usage,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=latency_ms,
            attempted_providers=[self.provider_name],
        )

    async def generate_text(
        self,
        *,
        system_prompt: str,
        messages: list[TextMessage],
        response_format: Literal["text", "json"] = "text",
        max_tokens: int = 900,
        temperature: float = 0.1,
    ) -> TextGenerationResponse:
        return await self.generate_chat(
            system_prompt=system_prompt,
            messages=messages,
            response_format=response_format,
            max_tokens=max_tokens,
            temperature=temperature,
        )


def validate_text_llm_provider(
    provider: TextLLMProvider | None,
) -> tuple[bool, str, str | None, str | None]:
    """Return (ready, provider_name, model_id, reason_code) without leaking secrets."""
    if provider is None:
        return False, "none", None, "text_llm_not_configured"
    ok, reason = provider.is_configured()
    return ok, provider.provider_name, provider.model_id, (None if ok else (reason or "text_llm_not_configured"))
