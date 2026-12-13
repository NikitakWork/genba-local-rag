"""FastAPI application for GENBA - Japanese Industrial RAG system."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from genba.api.deps import lifespan
from genba.api.routes import router as api_router
from genba.config import get_settings

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title="GENBA",
        description="Japanese Industrial RAG - Evidence-grounded technical documentation retrieval",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS - safe defaults + Tauri / Vite desktop dev origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5177",
            "http://127.0.0.1:5177",
            "tauri://localhost",
            "http://tauri.localhost",
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    # Routes - router already has /api/v1 prefix
    app.include_router(api_router, tags=["genba"])

    # Health check at root level
    @app.get("/health")
    async def health_check():
        return {"status": "ok", "service": "genba", "version": "0.1.0"}

    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "genba.api.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )