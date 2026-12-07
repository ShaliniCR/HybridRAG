import logging
import os
from typing import List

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
        self.MONGODB_DB = os.getenv("MONGODB_DB", "hybrid_rag")

        self.ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
        self.ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

        self.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
        self.EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-2")
        self.EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM") or os.getenv("EMBED_DIM", 768))

        self.CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
        self.CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))
        self.TOP_K = int(os.getenv("TOP_K", 5))

        # Vector search runs inside MongoDB (Atlas $vectorSearch). Falls back to in-app cosine if unavailable.
        self.USE_ATLAS_VECTOR = os.getenv("USE_ATLAS_VECTOR", "true").lower() == "true"
        self.VECTOR_INDEX = os.getenv("VECTOR_INDEX", "hrag_vector")
        self.MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", 2000))

        # Strip accidental quotes/spaces pasted into .env or the Render dashboard.
        for name in ("MONGODB_URI", "MONGODB_DB", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "GEMINI_API_KEY", "EMBEDDING_MODEL"):
            setattr(self, name, str(getattr(self, name)).strip().strip('"').strip("'").strip())

    def problems(self) -> List[str]:
        """Human-readable setup mistakes. Empty list means the configuration looks right."""
        out: List[str] = []
        uri = self.MONGODB_URI
        if not uri.startswith(("mongodb://", "mongodb+srv://")):
            out.append("MONGODB_URI must start with mongodb+srv:// (Atlas) or mongodb://.")
        if "<db_password>" in uri or "<password>" in uri or "<user>" in uri or "<cluster>" in uri:
            out.append("MONGODB_URI still contains a placeholder like <db_password>: put your real database user's password in it.")
        if not self.ANTHROPIC_API_KEY or _is_placeholder(self.ANTHROPIC_API_KEY):
            out.append("ANTHROPIC_API_KEY is not set (get one at console.anthropic.com).")
        elif not self.ANTHROPIC_API_KEY.startswith("sk-ant-"):
            out.append("ANTHROPIC_API_KEY does not look like a Claude key (they start with sk-ant-).")
        if not self.GEMINI_API_KEY or _is_placeholder(self.GEMINI_API_KEY):
            out.append("GEMINI_API_KEY is not set (get one at aistudio.google.com).")
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            out.append("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return out

    def warnings(self) -> List[str]:
        """Settings that work but are probably not what the assignment expects."""
        out: List[str] = []
        if self.EMBEDDING_MODEL != RECOMMENDED_EMBEDDING_MODEL:
            out.append(
                f"EMBEDDING_MODEL is {self.EMBEDDING_MODEL}; the class uses {RECOMMENDED_EMBEDDING_MODEL}. "
                "Use the same model locally and on Render, or search results will be wrong."
            )
        if self.EMBEDDING_DIM != 768:
            out.append(f"EMBEDDING_DIM is {self.EMBEDDING_DIM}; the class uses 768.")
        return out


RECOMMENDED_EMBEDDING_MODEL = "gemini-embedding-2"


def _is_placeholder(value: str) -> bool:
    v = value.lower()
    return v.startswith("your_") or v in {"changeme", "xxx", "none", "null"} or "<" in v


config = Config()
