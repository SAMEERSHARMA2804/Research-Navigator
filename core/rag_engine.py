import sqlite3

from core.citation_graph import RankedResult, rerank_with_citation_graph
from core.config import ANTHROPIC_API_KEY, DEFAULT_ALPHA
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
    for result in results:
        insert_trail_entry(conn, session_id, query, result.external_id, result.title, result.final_score)


def answer_chat(conn: sqlite3.Connection, session_id: str, message: str, top_k: int, alpha: float | None) -> tuple[str, list[RankedResult]]:
    results = citation_weighted_search(conn, message, top_k, alpha)
    log_trail_entries(conn, session_id, message, results)
    if not results:
        return (
            "No ingested papers match that yet — ingest papers first (sidebar), or load the offline demo dataset.",
            [],
        )

    if ANTHROPIC_API_KEY:
        sources = [{"index": i + 1, "title": r.title, "chunk_text": r.chunk_text} for i, r in enumerate(results)]
        answer = generate_grounded_answer(message, sources)
    else:
        answer_lines = ["**Relevant retrieved excerpts** (LLM answer generation is disabled until an Anthropic API key is configured):"]
        for index, result in enumerate(results[:3], start=1):
            excerpt = " ".join(result.chunk_text.split())
            answer_lines.append(f"\n**[{index}] {result.title}**\n{excerpt[:700]}{'…' if len(excerpt) > 700 else ''}")
        answer = "\n".join(answer_lines)
    return answer, results


def export_trail(conn: sqlite3.Connection, session_id: str) -> str:
    rows = get_trail_entries(conn, session_id)
    if not rows:
        return "_No research trail yet for this session — ask a few questions first._"

    entries = [{"query": row["query"], "paper_title": row["paper_title"], "relevance_score": row["relevance_score"]} for row in rows]
    if ANTHROPIC_API_KEY:
        return synthesize_trail(entries)

    grouped = {}
    for entry in entries:
        grouped.setdefault(entry["query"], []).append(entry)
    lines = ["# Research session outline", "", "_Generated from retrieved papers; add an Anthropic API key for AI synthesis._"]
    for query, papers in grouped.items():
        lines.extend(["", f"## {query}"])
        for paper in papers:
            lines.append(f"- {paper['paper_title']} (relevance: {paper['relevance_score']:.3f})")
    return "\n".join(lines)
