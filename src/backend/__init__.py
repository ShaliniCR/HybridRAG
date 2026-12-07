import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import config  # loads .env + logging
from .routes import router

logger = logging.getLogger(__name__)

# The built React app. Present after `npm run build` (the Docker image does this), absent in plain dev.
WEB_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def create_app() -> FastAPI:
    app = FastAPI(
        title="HybridRAG API",
        description="PDF Q&A: Gemini embeddings, MongoDB hybrid search, Anthropic answers.",
        version="2.0.0",
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
    )
    app.include_router(router, prefix="/api")
    for problem in config.problems():
        logger.error("SETUP PROBLEM: %s", problem)
    for warning in config.warnings():
        logger.warning("Setup warning: %s", warning)
    if WEB_DIST.is_dir():  # mounted last so /api/... always wins
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
        logger.info("Serving the web app from %s", WEB_DIST)
    return app
