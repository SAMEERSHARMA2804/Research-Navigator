import json
import sqlite3
from dataclasses import dataclass

import numpy as np

from core.db import all_chunks_with_papers


@dataclass
class SemanticMatch:
    external_id: str
    title: str
    authors: str
    url: str | None
    chunk_text: str
    similarity: float  # cosine similarity in [0, 1]


def semantic_search(conn: sqlite3.Connection, query_embedding: list[float], limit: int = 25) -> list[SemanticMatch]:
    rows = all_chunks_with_papers(conn)
    if not rows:
        return []

    q = np.array(query_embedding, dtype=np.float32)
    matches = []
    for r in rows:
        vec = np.array(json.loads(r["embedding"]), dtype=np.float32)
        # Embeddings are pre-normalized at ingestion time, so dot product == cosine similarity.
        sim = float(np.dot(q, vec))
        matches.append(
            SemanticMatch(
                external_id=r["external_id"],
                title=r["title"],
                authors=r["authors"],
                url=r["url"],
                chunk_text=r["chunk_text"],
                similarity=max(0.0, sim),
            )
        )

    matches.sort(key=lambda m: m.similarity, reverse=True)
    return matches[:limit]
