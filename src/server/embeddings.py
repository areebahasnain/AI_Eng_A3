"""
Embeddings

`embed_passages` and `embed_query` turn text into vectors. E5 models need a
different marker on stored text ("passage: ") and on questions ("query: "),
so the two roles have two functions.

Default backend: intfloat/multilingual-e5-small (384 dimensions, real semantic
search). Set RAG_EMBEDDINGS=hash to use a tiny offline bag-of-words backend
instead. That backend exists ONLY so the automated tests can run without
downloading a model. It is lexical, not semantic, so never use it for results.
"""

import hashlib
import math
import os
import re

os.environ.setdefault("TQDM_DISABLE", "1")

E5_PASSAGE_PREFIX = "passage: "
E5_QUERY_PREFIX = "query: "

_model = None


def _backend() -> str:
    return os.environ.get("RAG_EMBEDDINGS", "e5").lower()


def _hash_embed(texts: list[str], dims: int = 256) -> list[list[float]]:
    """Offline test backend: hashed bag of words, L2-normalised."""
    vectors = []
    for text in texts:
        vec = [0.0] * dims
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) < 3:
                continue
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            vec[h % dims] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def _e5_embed(texts: list[str]) -> list[list[float]]:
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        from server.config import CONFIG
        _model = SentenceTransformer(CONFIG["embedding_model"])
    return _model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


def _embed(texts: list[str]) -> list[list[float]]:
    return _hash_embed(texts) if _backend() == "hash" else _e5_embed(texts)


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Vectors for text that will be stored."""
    return _embed([E5_PASSAGE_PREFIX + t for t in texts])


def embed_query(text: str) -> list[float]:
    """Vector for one question."""
    return _embed([E5_QUERY_PREFIX + text])[0]
