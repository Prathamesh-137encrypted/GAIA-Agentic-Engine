"""Google Gemini TextLLMProvider adapter built on the official `google-genai` SDK."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from collections.abc import Callable
from typing import Any, Literal
from uuid import uuid4

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from gaia.providers.text_llm import (
    LLMUsage,
    TextGenerationResponse,
    TextLLMProvider,
    TextLLMProviderError,
    TextMessage,
    ToolCallRequest,
    ToolDefinition,
    parse_tool_arguments,
    strip_reasoning_tokens,
)


def _clean_json_schema(schema: Any) -> Any:
    """Recursively keep standard JSON Schema fields accepted cleanly by Gemini FunctionDeclaration."""
    if isinstance(schema, list):
        return [_clean_json_schema(v) for v in schema]
    if not isinstance(schema, dict):
        return schema
    cleaned: dict[str, Any] = {}
    for k, v in schema.items():
        if k in {"$schema"}:
            continue
        cleaned[k] = _clean_json_schema(v)
    return cleaned


class GeminiTextLLMProvider(TextLLMProvider):
    """Backup cloud TextLLMProvider using `google-genai` async API."""

    provider_name = "gemini"
    supports_tool_calling = True
    is_cloud_provider = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-3.8-flash",
        timeout_sec: float = 45.0,
        client_factory: Callable[[str, float], Any] | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip() or None
        self.model_id = model.strip() if model else None
        self._timeout_sec = max(1.0, float(timeout_sec))
        self._client_factory = client_factory or (
            lambda key, t_sec: genai.Client(
                api_key=key,
                http_options=genai_types.HttpOptions(timeout=max(1000, int(t_sec * 1000))),
            )
        )
        self._client: Any | None = None

    def is_configured(self) -> tuple[bool, str | None]:
        if not self._api_key:
            return False, "gemini_api_key_not_configured"
        if not self.model_id:
            return False, "gemini_model_not_configured"
        return True, None

    def key_present(self) -> bool:
        return bool(self._api_key)

    def _get_client(self, timeout_sec: float) -> Any:
        if self._client is None:
            assert self._api_key
            self._client = self._client_factory(self._api_key, timeout_sec)
        return self._client

    def provider_status(self) -> dict[str, Any]:
        status = super().provider_status()
        status["key_present"] = self.key_present()
        return status

    @staticmethod
    def _to_gemini_contents(messages: list[TextMessage]) -> list[genai_types.Content]:
        contents: list[genai_types.Content] = []
        for m in messages:
            if m.role == "system":
                continue
            if m.role == "tool":
                fn_name = (m.name or "tool").strip()
                parsed_resp: dict[str, Any]
                try:
                    decoded = json.loads(m.content) if m.content else {}
                    parsed_resp = decoded if isinstance(decoded, dict) else {"result": decoded}
                except ValueError:
                    parsed_resp = {"result": m.content}
                contents.append(
                    genai_types.Content(
                        role="user",
                        parts=[genai_types.Part.from_function_response(name=fn_name, response=parsed_resp)],
                    )
                )
            elif m.role == "assistant":
                parts: list[genai_types.Part] = []
                if m.content:
                    parts.append(genai_types.Part.from_text(text=m.content))
                for tc in m.tool_calls:
                    part_kw: dict[str, Any] = {
                        "function_call": genai_types.FunctionCall(name=tc.name, args=dict(tc.arguments))
                    }
                    if tc.thought_signature:
                        try:
                            part_kw["thought_signature"] = base64.b64decode(tc.thought_signature)
                        except ValueError:
                            pass
                    parts.append(genai_types.Part(**part_kw))
                if parts:
                    contents.append(genai_types.Content(role="model", parts=parts))
            else:
                contents.append(
                    genai_types.Content(
                        role="user",
                        parts=[genai_types.Part.from_text(text=m.content or "")],
                    )
                )
        return contents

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
                f"Gemini provider unavailable ({reason}).",
                code=reason or "gemini_api_key_not_configured",
                retryable_with_fallback=False,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )

        eff_timeout = max(1.0, float(timeout_sec or self._timeout_sec))
        contents = self._to_gemini_contents(messages)
        if not contents:
            contents = [genai_types.Content(role="user", parts=[genai_types.Part.from_text(text="Respond concisely.")])]

        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if tools:
            decls = [
                genai_types.FunctionDeclaration(
                    name=t.name,
                    description=t.description,
                    parameters_json_schema=_clean_json_schema(t.parameters),
                )
                for t in tools
            ]
            cfg_kwargs["tools"] = [genai_types.Tool(function_declarations=decls)]
        elif response_format == "json":
            cfg_kwargs["response_mime_type"] = "application/json"

        config = genai_types.GenerateContentConfig(**cfg_kwargs)
        client = self._get_client(eff_timeout)

        t0 = time.perf_counter()
        try:
            resp = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=self.model_id,
                    contents=contents,
                    config=config,
                ),
                timeout=eff_timeout,
            )
        except TimeoutError as exc:
            raise TextLLMProviderError(
                f"Gemini request timed out after {eff_timeout:.1f}s.",
                code="provider_timeout",
                retryable_with_fallback=False,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            ) from exc
        except genai_errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            err_msg = str(exc)
            low = err_msg.lower()
            if "safety" in low or "blocked" in low:
                err_code = "safety_refusal"
            elif status_code in {401, 403}:
                err_code = "auth_failed"
            elif status_code == 400:
                err_code = "invalid_request"
            elif status_code == 404:
                err_code = "model_not_found"
            elif status_code and int(status_code) >= 500:
                err_code = "provider_server_error"
            elif status_code == 429:
                err_code = "provider_rate_limited"
            else:
                err_code = "provider_unavailable"
            raise TextLLMProviderError(
                f"Gemini API error ({err_code}): {err_msg}",
                code=err_code,
                retryable_with_fallback=False,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            ) from exc
        except Exception as exc:
            raise TextLLMProviderError(
                f"Gemini execution error ({type(exc).__name__}): {exc}",
                code="provider_unavailable",
                retryable_with_fallback=False,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            ) from exc

        # Detect safety block / refusal cleanly
        pf = getattr(resp, "prompt_feedback", None)
        if pf is not None and getattr(pf, "block_reason", None):
            raise TextLLMProviderError(
                f"Gemini blocked request ({pf.block_reason}).",
                code="safety_refusal",
                retryable_with_fallback=False,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )

        candidates = getattr(resp, "candidates", None) or []
        if candidates:
            fin = str(getattr(candidates[0], "finish_reason", "") or "").upper()
            if "SAFETY" in fin or "PROHIBITED" in fin or "BLOCKLIST" in fin:
                raise TextLLMProviderError(
                    f"Gemini safety refusal ({fin}).",
                    code="safety_refusal",
                    retryable_with_fallback=False,
                    provider=self.provider_name,
                    model=self.model_id,
                    contains_farm_context=contains_farm_context,
                )

        parsed_calls: list[ToolCallRequest] = []
        raw_sigs: list[str | None] = []
        if candidates:
            cand_content = getattr(candidates[0], "content", None)
            for p in (getattr(cand_content, "parts", None) or []):
                if getattr(p, "function_call", None) is not None:
                    sig_bytes = getattr(p, "thought_signature", None)
                    raw_sigs.append(
                        base64.b64encode(sig_bytes).decode("ascii")
                        if isinstance(sig_bytes, (bytes, bytearray))
                        else None
                    )
        raw_fcs = getattr(resp, "function_calls", None) or []
        for idx, fc in enumerate(raw_fcs):
            fname = str(getattr(fc, "name", "") or "").strip()
            if not fname:
                continue
            args = parse_tool_arguments(getattr(fc, "args", None))
            call_id = str(getattr(fc, "id", None) or f"gemini_call_{idx}_{uuid4().hex[:6]}")
            parsed_calls.append(
                ToolCallRequest(
                    call_id=call_id,
                    name=fname,
                    arguments=args,
                    raw_arguments=json.dumps(args),
                    thought_signature=raw_sigs[idx] if idx < len(raw_sigs) else None,
                )
            )

        raw_text = ""
        try:
            raw_text = str(getattr(resp, "text", None) or "")
        except Exception:
            raw_text = ""
        text = strip_reasoning_tokens(raw_text)

        if not text and not parsed_calls:
            raise TextLLMProviderError(
                "Gemini returned an empty usable response.",
                code="invalid_response",
                retryable_with_fallback=False,
                provider=self.provider_name,
                model=self.model_id,
                contains_farm_context=contains_farm_context,
            )

        um = getattr(resp, "usage_metadata", None)
        p_tok = getattr(um, "prompt_token_count", None) if um is not None else None
        c_tok = getattr(um, "candidates_token_count", None) if um is not None else None
        t_tok = getattr(um, "total_token_count", None) if um is not None else None
        usage = (
            LLMUsage(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=t_tok)
            if (p_tok is not None or c_tok is not None or t_tok is not None)
            else None
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return TextGenerationResponse(
            text=text,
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
