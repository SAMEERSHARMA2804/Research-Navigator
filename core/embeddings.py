"""Lightweight deterministic text embeddings for deployment.

HashingVectorizer maps every document and query into the same fixed-size feature
space without downloading a neural model or requiring a fitted vocabulary.
Vectors are L2-normalized, so the vector store's dot product is cosine similarity.
"""

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

_VECTOR_MODEL = HashingVectorizer(
    n_features=4096,
    alternate_sign=False,
    norm="l2",
    ngram_range=(1, 2),
    stop_words="english",
)


def embed(texts: list[str]) -> list[list[float]]:
    cleaned = [str(value or "") for value in texts]
    matrix = _VECTOR_MODEL.transform(cleaned)
    return [row.toarray().ravel().astype(np.float32).tolist() for row in matrix]


def embed_one(text: str) -> list[float]:
    return embed([text])[0]
