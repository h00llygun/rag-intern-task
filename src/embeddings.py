"""Local embeddings via sentence-transformers.

Wraps a single shared model so both ingestion and retrieval embed text the
same way (this matters: query and document embeddings must come from the same
model to be comparable). Runs locally on CPU, no API, no cost. The model
downloads once on first use (~90 MB) and is cached by sentence-transformers.
"""
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts):
    """Embed a list of strings -> list of float vectors (plain Python lists,
    which is what Chroma expects)."""
    model = _get_model()
    vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return [v.tolist() for v in vectors]


def embed_one(text):
    """Embed a single string -> one float vector."""
    return embed_texts([text])[0]
