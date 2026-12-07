import logging
from typing import List

import numpy as np
from google import genai
from google.genai import types

from .config import config

logger = logging.getLogger(__name__)

_client = None


def _get_client():
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set (needed for embeddings)")
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def embed(texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
    """Embed texts with Gemini. Vectors are L2-normalised so dot product == cosine."""
    texts = [t if t and t.strip() else " " for t in texts]  # the API rejects empty strings
    client = _get_client()
    out: List[List[float]] = []
    for i in range(0, len(texts), 100):
        batch = texts[i:i + 100]
        res = client.models.embed_content(
            model=config.EMBEDDING_MODEL,
            # One Content per text. Newer models (gemini-embedding-2) treat a plain list of
            # strings as ONE multi-part input and return a single embedding.
            contents=[types.Content(parts=[types.Part(text=t)]) for t in batch],
            config=types.EmbedContentConfig(
                task_type=task_type, output_dimensionality=config.EMBEDDING_DIM
            ),
        )
        if len(res.embeddings) != len(batch):
            raise RuntimeError(f"Embedding API returned {len(res.embeddings)} vectors for {len(batch)} texts")
        for e in res.embeddings:
            v = np.asarray(e.values, dtype=np.float32)
            if v.shape[0] != config.EMBEDDING_DIM:
                raise RuntimeError(
                    f"{config.EMBEDDING_MODEL} returned {v.shape[0]} numbers per vector but EMBEDDING_DIM={config.EMBEDDING_DIM}."
                )
            n = np.linalg.norm(v)
            out.append((v / n if n else v).tolist())
    return out
