"""Provider-independent TextLLMRouter handling local primary + automatic Gemini fallback and data policy."""

from __future__ import annotations

import logging
from typing import Any, Literal

from gaia.providers.text_llm import (
    CompletionStatus,
    LLMUsage,
    RoutingMode,
    TextGenerationResponse,
    TextLLMProvider,
    TextLLMProviderError,
    TextMessage,
    ToolDefinition,
)

log = logging.getLogger("gaia.providers.llm_router")

_NON_FALLBACKABLE_CODES = frozenset(
    {
        "invalid_request",
        "invalid_arguments",
        "unauthorized",
        "permission_denied",
        "safety_refusal",
        "fallback_blocked_farm_context",
    }
)


class FallbackTextLLMProvider(TextLLMProvider):
    """Routes LLM calls to a configured primary provider with policy-gated automatic failover."""

    supports_tool_calling = True

    def __init__(
        self,
        *,
        primary: TextLLMProvider | None = None,
        fallback: TextLLMProvider | None = None,
        routing_mode: RoutingMode = "primary_with_fallback",
        fallback_enabled: bool = True,
        allow_cloud_farm_context: bool = False,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.routing_mode: RoutingMode = routing_mode
        self.fallback_enabled = bool(fallback_enabled)
        self.allow_cloud_farm_context = bool(allow_cloud_farm_context)

        # Safe observability state (never stores secrets, prompts, DSNs, or farm telemetry)
        self.last_used_provider: str | None = None
        self.last_used_model: str | None = None
        self.last_fallback_used: bool = False
        self.last_fallback_reason: str | None = None
        self.last_latency_ms: float | None = None
        self.last_usage: LLMUsage | None = None
        self.last_completion_status: CompletionStatus | None = None

    @property
    def provider_name(self) -> str:  # type: ignore[override]
        if self.routing_mode == "fallback_only" and self.fallback is not None:
            return self.fallback.provider_name
        if self.primary is not None:
            return self.primary.provider_name
        if self.fallback is not None and self.fallback_enabled:
            return self.fallback.provider_name
        return "none"

    @property
    def model_id(self) -> str | None:  # type: ignore[override]
        if self.routing_mode == "fallback_only" and self.fallback is not None:
            return self.fallback.model_id
        if self.primary is not None:
            return self.primary.model_id
        if self.fallback is not None and self.fallback_enabled:
            return self.fallback.model_id
        return None

    @property
    def is_cloud_provider(self) -> bool:  # type: ignore[override]
        if self.routing_mode == "fallback_only" and self.fallback is not None:
            return self.fallback.is_cloud_provider
        return bool(self.primary and self.primary.is_cloud_provider)

    def _fallback_usable(self) -> bool:
        return bool(
            self.routing_mode in {"primary_with_fallback", "fallback_only"}
            and self.fallback_enabled
            and self.fallback is not None
            and self.fallback.is_configured()[0]
        )

    def is_configured(self) -> tuple[bool, str | None]:
        if self.routing_mode == "none":
            return False, "text_llm_not_configured"
        p_ok, p_reason = self.primary.is_configured() if self.primary is not None else (False, "text_llm_not_configured")
        f_ok, f_reason = (
            self.fallback.is_configured() if (self.fallback is not None and self.fallback_enabled) else (False, "fallback_disabled")
        )
        if self.routing_mode == "primary_only":
            return (True, None) if p_ok else (False, p_reason)
        if self.routing_mode == "fallback_only":
            return (True, None) if f_ok else (False, f_reason)
        if p_ok or f_ok:
            return True, None
        return False, p_reason or f_reason or "text_llm_not_configured"

    async def probe_health(self) -> tuple[bool, str | None]:
        snapshot = await self.probe_status()
        if snapshot["operational"]:
            return True, None
        return False, snapshot.get("reason") or "text_llm_not_configured"

    async def probe_status(self) -> dict[str, Any]:
        """Return full primary + fallback availability and last request metadata without secrets."""
        if self.routing_mode == "none":
            return {
                "configured": False,
                "operational": False,
                "degraded": False,
                "routing_mode": self.routing_mode,
                "provider": "none",
                "model": None,
                "reason": "text_llm_not_configured",
                "primary_configured": False,
                "primary_available": False,
                "primary_provider": "none",
                "primary_model": None,
                "primary_reason": "text_llm_not_configured",
                "fallback_configured": False,
                "fallback_available": False,
                "fallback_enabled": self.fallback_enabled,
                "fallback_provider": "none",
                "fallback_model": None,
                "gemini_key_present": False,
                "allow_cloud_farm_context": self.allow_cloud_farm_context,
                "last_used_provider": self.last_used_provider,
                "last_used_model": self.last_used_model,
                "last_fallback_used": self.last_fallback_used,
                "last_fallback_reason": self.last_fallback_reason,
            }

        p_cfg, p_cfg_reason = (
            self.primary.is_configured() if self.primary is not None else (False, "primary_not_configured")
        )
        if self.primary is not None and p_cfg and self.routing_mode != "fallback_only":
            p_avail, p_avail_reason = await self.primary.probe_health()
        else:
            p_avail, p_avail_reason = False, p_cfg_reason

        f_cfg, f_cfg_reason = (
            self.fallback.is_configured() if self.fallback is not None else (False, "fallback_not_configured")
        )
        if self.fallback is not None and self.fallback_enabled and f_cfg and self.routing_mode != "primary_only":
            f_avail, f_avail_reason = await self.fallback.probe_health()
        else:
            f_avail, f_avail_reason = False, ("fallback_disabled" if not self.fallback_enabled else f_cfg_reason)

        gem_key = bool(getattr(self.fallback, "key_present", lambda: False)()) if self.fallback is not None else False
        if self.routing_mode == "primary_only":
            operational = p_avail
            degraded = False
            top_reason = p_avail_reason if not operational else None
        elif self.routing_mode == "fallback_only":
            operational = f_avail
            degraded = operational
            top_reason = f_avail_reason if not operational else "fallback_only_mode"
        else:
            operational = p_avail or f_avail
            degraded = (not p_avail) and f_avail
            if p_avail:
                top_reason = None
            elif f_avail:
                top_reason = p_avail_reason or "primary_unavailable_using_fallback"
            else:
                top_reason = p_avail_reason or f_avail_reason

        return {
            "configured": bool(p_cfg or (self.fallback_enabled and f_cfg)),
            "operational": operational,
            "degraded": degraded,
            "routing_mode": self.routing_mode,
            "provider": self.provider_name,
            "model": self.model_id,
            "reason": top_reason,
            "primary_configured": p_cfg,
            "primary_available": p_avail,
            "primary_provider": self.primary.provider_name if self.primary else "none",
            "primary_model": self.primary.model_id if self.primary else None,
            "primary_reason": None if p_avail else p_avail_reason,
            "fallback_configured": f_cfg,
            "fallback_available": f_avail,
            "fallback_enabled": self.fallback_enabled,
            "fallback_provider": self.fallback.provider_name if self.fallback else "none",
            "fallback_model": self.fallback.model_id if self.fallback else None,
            "fallback_reason": None if f_avail else f_avail_reason,
            "gemini_key_present": gem_key,
            "allow_cloud_farm_context": self.allow_cloud_farm_context,
            "last_used_provider": self.last_used_provider,
            "last_used_model": self.last_used_model,
            "last_fallback_used": self.last_fallback_used,
            "last_fallback_reason": self.last_fallback_reason,
        }

    def _record_success(self, resp: TextGenerationResponse) -> None:
        self.last_used_provider = resp.provider
        self.last_used_model = resp.model
        self.last_fallback_used = resp.fallback_used
        self.last_fallback_reason = resp.fallback_reason
        self.last_latency_ms = resp.latency_ms
        self.last_usage = resp.usage
        self.last_completion_status = resp.completion_status
        log.info(
            "agent_a_llm_call",
            extra={
                "provider": resp.provider,
                "model": resp.model,
                "fallback_used": resp.fallback_used,
                "fallback_reason": resp.fallback_reason,
                "latency_ms": resp.latency_ms,
                "completion_status": resp.completion_status,
                "total_tokens": resp.usage.total_tokens if resp.usage else None,
            },
        )

    def _record_failure(self, exc: TextLLMProviderError) -> None:
        self.last_used_provider = exc.provider
        self.last_used_model = exc.model
        self.last_fallback_used = False
        self.last_fallback_reason = exc.code
        self.last_completion_status = "error"
        log.warning(
            "agent_a_llm_error",
            extra={
                "provider": exc.provider,
                "model": exc.model,
                "error_code": exc.code,
            },
        )

    def _check_cloud_farm_policy(self, target: TextLLMProvider, contains_farm_context: bool) -> None:
        if contains_farm_context and target.is_cloud_provider and not self.allow_cloud_farm_context:
            err = TextLLMProviderError(
                f"Cloud provider {target.provider_name!r} fallback blocked: farm context transfer is disabled "
                "(set GAIA_TEXT_LLM_GEMINI_ALLOW_FARM_CONTEXT=true to permit).",
                code="fallback_blocked_farm_context",
                retryable_with_fallback=False,
                provider=target.provider_name,
                model=target.model_id,
                contains_farm_context=True,
            )
            self._record_failure(err)
            raise err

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
        if self.routing_mode == "none":
            raise TextLLMProviderError(
                "Text LLM routing mode is disabled (none).",
                code="text_llm_not_configured",
                retryable_with_fallback=False,
                provider="none",
            )

        if self.routing_mode == "fallback_only":
            if self.fallback is None or not self.fallback_enabled or not self.fallback.is_configured()[0]:
                raise TextLLMProviderError(
                    "Fallback provider is not configured.",
                    code="gemini_api_key_not_configured",
                    retryable_with_fallback=False,
                    provider=self.fallback.provider_name if self.fallback else "none",
                )
            self._check_cloud_farm_policy(self.fallback, contains_farm_context)
            resp = await self.fallback.generate_chat(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                response_format=response_format,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_sec=timeout_sec,
                contains_farm_context=contains_farm_context,
            )
            resp = resp.model_copy(
                update={
                    "fallback_used": True,
                    "fallback_reason": "fallback_only_mode",
                    "attempted_providers": [self.fallback.provider_name],
                }
            )
            self._record_success(resp)
            return resp

        primary_err: TextLLMProviderError | None = None
        if self.primary is not None and self.primary.is_configured()[0]:
            try:
                resp = await self.primary.generate_chat(
                    system_prompt=system_prompt,
                    messages=messages,
                    tools=tools,
                    response_format=response_format,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout_sec=timeout_sec,
                    contains_farm_context=contains_farm_context,
                )
                resp = resp.model_copy(
                    update={
                        "fallback_used": False,
                        "fallback_reason": None,
                        "attempted_providers": [self.primary.provider_name],
                    }
                )
                self._record_success(resp)
                return resp
            except TextLLMProviderError as exc:
                primary_err = exc
                if not exc.retryable_with_fallback or exc.code in _NON_FALLBACKABLE_CODES:
                    self._record_failure(exc)
                    raise
            except Exception as exc:
                primary_err = TextLLMProviderError(
                    f"Primary provider failure ({type(exc).__name__}): {exc}",
                    code="provider_unavailable",
                    retryable_with_fallback=True,
                    provider=self.primary.provider_name,
                    model=self.primary.model_id,
                    contains_farm_context=contains_farm_context,
                )
        else:
            _, cfg_reason = (
                self.primary.is_configured() if self.primary is not None else (False, "primary_not_configured")
            )
            primary_err = TextLLMProviderError(
                f"Primary provider unavailable ({cfg_reason}).",
                code=cfg_reason or "primary_not_configured",
                retryable_with_fallback=True,
                provider=self.primary.provider_name if self.primary else "none",
                model=self.primary.model_id if self.primary else None,
                contains_farm_context=contains_farm_context,
            )

        assert primary_err is not None
        if self.routing_mode == "primary_only" or not self.fallback_enabled or self.fallback is None:
            self._record_failure(primary_err)
            raise primary_err

        f_ok, f_reason = self.fallback.is_configured()
        if not f_ok:
            # Record failover unavailability without masking the primary reason
            primary_err = TextLLMProviderError(
                f"Primary failed ({primary_err.code}) and fallback unavailable ({f_reason}).",
                code=primary_err.code,
                retryable_with_fallback=False,
                provider=primary_err.provider,
                model=primary_err.model,
                contains_farm_context=contains_farm_context,
            )
            self._record_failure(primary_err)
            raise primary_err

        self._check_cloud_farm_policy(self.fallback, contains_farm_context)

        attempted = [primary_err.provider, self.fallback.provider_name]
        try:
            fb_resp = await self.fallback.generate_chat(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                response_format=response_format,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_sec=timeout_sec,
                contains_farm_context=contains_farm_context,
            )
        except TextLLMProviderError as fb_exc:
            combined = TextLLMProviderError(
                f"Primary ({primary_err.code}) and fallback ({fb_exc.code}) failed: {fb_exc}",
                code=fb_exc.code,
                retryable_with_fallback=False,
                provider=fb_exc.provider,
                model=fb_exc.model,
                contains_farm_context=contains_farm_context,
            )
            self._record_failure(combined)
            raise combined from fb_exc

        fb_resp = fb_resp.model_copy(
            update={
                "fallback_used": True,
                "fallback_reason": primary_err.code,
                "attempted_providers": attempted,
            }
        )
        self._record_success(fb_resp)
        return fb_resp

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
