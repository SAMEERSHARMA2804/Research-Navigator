import sqlite3

from core.citation_graph import RankedResult, rerank_with_citation_graph
from core.config import DEFAULT_ALPHA
from core.db import get_trail_entries, insert_trail_entry
from core.embeddings import embed_one
from core.llm_client import generate_grounded_answer, synthesize_trail
from core.vector_store import semantic_search


def citation_weighted_search(conn: sqlite3.Connection, query: str, top_k: int, alpha: float | None) -> list[RankedResult]:
    alpha = DEFAULT_ALPHA if alpha is None else alpha
    query_embedding = embed_one(query)
    candidates = semantic_search(conn, query_embedding, limit=max(top_k * 4, 25))
    ranked = rerank_with_citation_graph(conn, candidates, alpha)
    return ranked[:top_k]


def log_trail_entries(conn: sqlite3.Connection, session_id: str, query: str, results: list[RankedResult]) -> None:
    for r in results:
        insert_trail_entry(conn, session_id, query, r.external_id, r.title, r.final_score)


def answer_chat(conn: sqlite3.Connection, session_id: str, message: str, top_k: int, alpha: float | None) -> tuple[str, list[RankedResult]]:
    results = citation_weighted_search(conn, message, top_k, alpha)
    log_trail_entries(conn, session_id, message, results)

    if not results:
        return (
            "No ingested papers match that yet — ingest some papers first (sidebar), "
            "or load the offline demo dataset.",
            [],
        )

    sources = [{"index": i + 1, "title": r.title, "chunk_text": r.chunk_text} for i, r in enumerate(results)]
    answer = generate_grounded_answer(message, sources)
    return answer, results


def export_trail(conn: sqlite3.Connection, session_id: str) -> str:
    rows = get_trail_entries(conn, session_id)
    if not rows:
        return "_No research trail yet for this session — ask a few questions first._"

    entries = [{"query": r["query"], "paper_title": r["paper_title"], "relevance_score": r["relevance_score"]} for r in rows]
    return synthesize_trail(entries)
