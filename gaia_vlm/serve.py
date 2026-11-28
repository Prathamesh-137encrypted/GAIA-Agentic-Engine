"""Pure GAIA Agentic Engine FastAPI entrypoint (internal execution & operational routes only)."""

from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from gaia.api.agent_a import router as agent_a_router
from gaia.api.internal_agent_b import router as internal_agent_b_router
from gaia.api.operational import router as operational_router
from gaia.config import Settings
from gaia.container import Container


def create_app(
    container: Container | None = None,
    *,
    settings: Settings | None = None,
) -> FastAPI:
    """Create the stateless Agentic Engine FastAPI application."""
    app_container = container or Container.build(settings=settings)

    @asynccontextmanager
    async def lifespan(_fastapi_app: FastAPI):
        await app_container.startup()
        try:
            yield
        finally:
            await app_container.shutdown()

    fastapi_app = FastAPI(
        title="GAIA Agentic Engine",
        version="3.0.0",
        lifespan=lifespan,
    )
    fastapi_app.state.container = app_container
    fastapi_app.include_router(operational_router)
    fastapi_app.include_router(internal_agent_b_router)
    fastapi_app.include_router(agent_a_router)
    return fastapi_app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8010)
