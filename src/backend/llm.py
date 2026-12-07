from typing import List

import anthropic

from .config import config

SYSTEM = (
    "You answer questions about the user's uploaded PDF documents using only the numbered "
    "context passages provided. Tables appear as markdown. Cite sources like [1] or [2]. "
    "If the context does not contain the answer, say so plainly rather than guessing."
)

_client = None


def _get_client():
    global _client
    if _client is None:
        if not config.ANTHROPIC_API_KEY:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        _client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY, max_retries=3, timeout=90)
    return _client


def build_prompt(query: str, passages: List[dict]) -> str:
    context = "\n\n".join(
        f"[{i}] ({p['filename']}, page {p['page']})\n{p['text']}"
        for i, p in enumerate(passages, start=1)
    )
    return f"Context:\n{context}\n\nQuestion: {query}"


def generate_answer(query: str, passages: List[dict]) -> dict:
    """One Claude call. Returns the answer plus exactly what was sent and received."""
    prompt = build_prompt(query, passages)
    msg = _get_client().messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=1500,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text")
    return {
        "text": text,
        "io": {
            "model": config.ANTHROPIC_MODEL,
            "system": SYSTEM,
            "prompt": prompt,
            "response": text,
            "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens,
        },
    }
