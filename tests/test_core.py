import sys
from pathlib import Path
import sqlite3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.citation_graph import rerank_with_citation_graph
from core.embeddings import embed, embed_one


def test_embedding_is_deterministic_and_normalized():
    first = embed_one("retrieval augmented generation")
    second = embed_one("retrieval augmented generation")
    assert first == second
    assert len(first) == 4096
    assert abs(sum(value * value for value in first) - 1.0) < 1e-5


def test_empty_batch_returns_empty_embeddings():
    assert embed([]) == []


def test_citation_reranking_handles_no_candidates():
    conn = sqlite3.connect(":memory:")
    assert rerank_with_citation_graph(conn, [], alpha=0.7) == []
    conn.close()
