"""Mandatory Backend-to-Engine service authentication dependencies."""

from __future__ import annotations

import hmac
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request, status

from gaia.container import Container


@dataclass(frozen=True)
class ServiceCaller:
    caller_id: str = "gaia-backend"


def get_container(request: Request) -> Container:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise RuntimeError("Agentic Engine container is not initialized on app.state.container.")
    return container


def verify_service_caller(
    container: Container = Depends(get_container),
    authorization: str | None = Header(default=None),
    x_gaia_service_token: str | None = Header(default=None, alias="X-GAIA-Service-Token"),
    x_gaia_caller: str | None = Header(default=None, alias="X-GAIA-Caller"),
) -> ServiceCaller:
    """Enforce mandatory Backend-to-Engine service-to-service token verification."""
    expected = container.settings.service_auth_token
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service-to-service authentication token (GAIA_SERVICE_AUTH_TOKEN) is not configured.",
        )

    presented = x_gaia_service_token
    if not presented and authorization and authorization.lower().startswith("bearer "):
        presented = authorization[7:].strip()

    if not presented or not hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing service-to-service authentication credentials.",
        )

    caller = (x_gaia_caller or "gaia-backend").strip()[:64] or "gaia-backend"
    return ServiceCaller(caller_id=caller)
