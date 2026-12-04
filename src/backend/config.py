import logging
import os

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


class Config:
    def __init__(self):
        self.HOST = os.getenv("HOST", "0.0.0.0")
        self.PORT = int(os.getenv("PORT", 8000))
        self.MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 20 * 1024 * 1024))

        self.MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
        self.MONGODB_DB = os.getenv("MONGODB_DB", "hybridrag")

        self.ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
        self.ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

        self.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
        self.EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
        self.EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM") or os.getenv("EMBED_DIM", 768))

        self.CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
        self.CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))
        self.TOP_K = int(os.getenv("TOP_K", 5))

        # Vector search runs inside MongoDB (Atlas $vectorSearch). Falls back to in-app cosine if unavailable.
        self.USE_ATLAS_VECTOR = os.getenv("USE_ATLAS_VECTOR", "true").lower() == "true"
        self.VECTOR_INDEX = os.getenv("VECTOR_INDEX", "hrag_vector")


config = Config()
