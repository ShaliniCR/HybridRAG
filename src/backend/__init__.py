import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import config  # noqa: F401  (loads .env + logging)
from .routes import router

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    app = FastAPI(
        title="HybridRAG API",
        description="PDF Q&A: Gemini embeddings, MongoDB hybrid search, Anthropic answers.",
        version="2.0.0",
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
    )
    app.include_router(router)
    return app
