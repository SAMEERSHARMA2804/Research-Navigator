
  """
Citation-Weighted Retrieval — see README for the full rationale. Short version:
plain semantic search rewards phrasing similarity, not importance. Here we take the
semantic-search candidates, pull citation edges *among those candidates* from SQLite,
build a small directed graph, and run PageRank so frequently-cited papers in the
candidate set surface higher — blended with semantic similarity via `alpha`.

Degrades gracefully: no citation edges among candidates -> centrality is 0 for
everyone -> ranking falls back to pure semantic similarity.
"""

import sqlite3
from dataclasses import dataclass

import networkx as nx

from core.db import citation_edges_among
from core.vector_store import SemanticMatch


@dataclass
class RankedResult:
    external_id: str
    title: str
    authors: str
    url: str | None
    chunk_text: str
    semantic_score: float
    centrality_score: float
    final_score: float


def rerank_with_citation_graph(conn: sqlite3.Connection, matches: list[SemanticMatch], alpha: float) -> list[RankedResult]:
    if not matches:
        return []

    external_ids = {m.external_id for m in matches}
    edges = citation_edges_among(conn, external_ids)

    centrality: dict[str, float] = {eid: 0.0 for eid in external_ids}
    if edges:
        graph = nx.DiGraph()
        graph.add_nodes_from(external_ids)
        graph.add_edges_from(edges)
        try:
            pagerank_scores = nx.pagerank(graph)
        except nx.PowerIterationFailedConvergence:
            pagerank_scores = {eid: 0.0 for eid in external_ids}

        max_score = max(pagerank_scores.values()) if pagerank_scores else 0.0
        if max_score > 0:
            centrality = {eid: score / max_score for eid, score in pagerank_scores.items()}

    ranked = []
    for m in matches:
        c_score = centrality.get(m.external_id, 0.0)
        final = alpha * m.similarity + (1 - alpha) * c_score
        ranked.append(
            RankedResult(
                external_id=m.external_id,
                title=m.title,
                authors=m.authors,
                url=m.url,
                chunk_text=m.chunk_text,
                semantic_score=m.similarity,
                centrality_score=c_score,
                final_score=final,
            )
        )

    ranked.sort(key=lambda r: r.final_score, reverse=True)
    return ranked
