"""Local Ollama TextLLMProvider adapter using `/api/chat` with tool calling and reasoning stripping."""

from __future__ import annotations

import json
import time
from typing import Any, Literal
from uuid import uuid4

import httpx

from gaia.providers.text_llm import (
    LLMUsage,
    TextGenerationResponse,
    TextLLMProvider,
    TextLLMProviderError,
    TextMessage,
    ToolCallRequest,
    ToolDefinition,
    is_local_url,
    parse_tool_arguments,
    strip_reasoning_tokens,
)


class OllamaTextLLMProvider(TextLLMProvider):
    """Local Ollama adapter over `POST http://127.0.0.1:11434/api/chat`."""

    provider_name = "ollama"
    supports_tool_calling = True
    is_cloud_provider = False

    def __init__(
        self,
        *,
        model: str = "qwen3:4b",
        base_url: str = "http://127.0.0.1:11434",
        timeout_sec: float = 90.0,
        keep_alive: str = "10m",
        local_only: bool = True,
        disable_thinking: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model_id = model.strip() if model else None
        self._base_url = base_url.strip().rstrip("/") if base_url else ""
        self._timeout_sec = max(1.0, float(timeout_sec))
        self._keep_alive = keep_alive.strip() if keep_alive else "10m"
        self._local_only = local_only
        self._disable_thinking = disable_thinking
        self._transport = transport

    def is_configured(self) -> tuple[bool, str | None]:
        if not self.model_id or not self._base_url:
            return False, "text_llm_not_configured"
        if self._local_only and not is_local_url(self._base_url):
            return False, "remote_ollama_disallowed"
        return True, None

    @staticmethod
    def _model_matches(target: str, available_names: set[str]) -> bool:
        if target in available_names:
            return True
        return bool(":" not in target and f"{target}:latest" in available_names)

    async def probe_health(self) -> tuple[bool, str | None]:
        ok, reason = self.is_configured()
        if not ok or not self.model_id:
            return False, reason
        try:
            async with httpx.AsyncClient(timeout=2.5, transport=self._transport, trust_env=not self._local_only) as client:
                resp = await client.get(f"{self._base_url}/api/tags")
                if resp.status_code >= 500:
                    return False, "provider_server_error"
                if resp.status_code >= 400:
                    return False, "provider_unavailable"
                data = resp.json()
                models = data.get("models") or []
                names: set[str] = set()
                if isinstance(models, list):
                    for item in models:
                        if isinstance(item, dict):
                            for key in ("name", "model"):
                                val = item.get(key)
                                if val:
                                    names.add(str(val))
                if not self._model_matches(self.model_id, names):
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
                f"Ollama provider unavailable ({reason}).",
                code=reason or "text_llm_not_configured",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )

        payload_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for m in messages:
            if m.role == "tool":
                entry: dict[str, Any] = {"role": "tool", "content": m.content}
                if m.name:
                    entry["tool_name"] = m.name
                payload_messages.append(entry)
            elif m.role == "assistant" and m.tool_calls:
                payload_messages.append(
                    {
                        "role": "assistant",
                        "content": m.content or "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "index": idx,
                                    "name": tc.name,
                                    "arguments": dict(tc.arguments),
                                },
                            }
                            for idx, tc in enumerate(m.tool_calls)
                        ],
                    }
                )
            else:
                payload_messages.append({"role": m.role, "content": m.content})

        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": payload_messages,
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if self._disable_thinking:
            body["think"] = False
        if tools:
            body["tools"] = [t.to_openai_tool() for t in tools]
        elif response_format == "json":
            body["format"] = "json"

        eff_timeout = max(1.0, float(timeout_sec or self._timeout_sec))
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=eff_timeout, transport=self._transport, trust_env=not self._local_only) as client:
                resp = await client.post(
                    f"{self._base_url}/api/chat",
                    headers={"Content-Type": "application/json"},
                    json=body,
                )
        except httpx.TimeoutException as exc:
            raise TextLLMProviderError(
                f"Ollama request timed out after {eff_timeout:.1f}s.",
                code="provider_timeout",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            ) from exc
        except httpx.RequestError as exc:
            raise TextLLMProviderError(
                f"Ollama connection failed ({type(exc).__name__}).",
                code="provider_connection_failed",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            ) from exc

        if resp.status_code == 404:
            raise TextLLMProviderError(
                f"Ollama model {self.model_id!r} not found.",
                code="model_not_found",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )
        if resp.status_code in {400, 422}:
            err_txt = resp.text[:160].lower()
            is_load_err = "not found" in err_txt or "pull" in err_txt or "loading" in err_txt
            raise TextLLMProviderError(
                f"Ollama rejected request (HTTP {resp.status_code}).",
                code="model_load_failed" if is_load_err else "invalid_request",
                retryable_with_fallback=is_load_err,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )
        if resp.status_code >= 500:
            raise TextLLMProviderError(
                f"Ollama server/model failure (HTTP {resp.status_code}).",
                code="model_load_failed",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )
        if resp.status_code >= 400:
            raise TextLLMProviderError(
                f"Ollama error (HTTP {resp.status_code}).",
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
                "Malformed JSON response from Ollama.",
                code="invalid_response",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            ) from exc

        if data.get("error"):
            err_lower = str(data["error"]).lower()
            code = "model_not_found" if "not found" in err_lower else "model_load_failed"
            raise TextLLMProviderError(
                f"Ollama error: {data['error']}",
                code=code,
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )

        msg = data.get("message")
        if not isinstance(msg, dict):
            raise TextLLMProviderError(
                "Missing 'message' object in Ollama response.",
                code="invalid_response",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )

        # Explicitly ignore any 'message.thinking' field and strip inline <think> tags
        content = strip_reasoning_tokens(str(msg.get("content") or ""))
        parsed_calls: list[ToolCallRequest] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            fname = str(fn.get("name") or "").strip()
            if not fname:
                continue
            raw_args = fn.get("arguments")
            parsed_calls.append(
                ToolCallRequest(
                    call_id=str(tc.get("id") or f"ollama_call_{idx}_{uuid4().hex[:6]}"),
                    name=fname,
                    arguments=parse_tool_arguments(raw_args),
                    raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {}),
                )
            )

        if not content and not parsed_calls:
            raise TextLLMProviderError(
                "Empty usable completion returned by Ollama.",
                code="invalid_response",
                retryable_with_fallback=True,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )

        p_tok = data.get("prompt_eval_count")
        c_tok = data.get("eval_count")
        t_tok = (p_tok or 0) + (c_tok or 0) if (p_tok is not None or c_tok is not None) else None
        usage = (
            LLMUsage(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=t_tok)
            if t_tok is not None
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
