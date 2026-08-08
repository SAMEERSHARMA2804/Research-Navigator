from anthropic import Anthropic

from core.config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL

_client: Anthropic | None = None


def get_client() -> Anthropic:
    global _client
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to .env before chatting or exporting a trail.")
    if _client is None:
        _client = Anthropic(api_key=ANTHROPIC_API_KEY)
    return _client


GROUNDED_ANSWER_SYSTEM_PROMPT = """You are Research Navigator, a research assistant that answers \
strictly using the provided source excerpts. Rules:
- Only make claims supported by the excerpts below. If the excerpts don't contain the answer, say so plainly.
- After each claim, cite the source using its bracketed number, e.g. [1].
- Do not invent paper titles, authors, or findings not present in the excerpts.
- Be concise and precise; prefer a direct answer over a long preamble."""


def generate_grounded_answer(question: str, sources: list[dict]) -> str:
    """sources: list of {index, title, chunk_text}"""
    context_block = "\n\n".join(f"[{s['index']}] {s['title']}\n{s['chunk_text']}" for s in sources)
    user_prompt = f"Source excerpts:\n\n{context_block}\n\nQuestion: {question}"

    client = get_client()
    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=1000,
        system=GROUNDED_ANSWER_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


TRAIL_SYSTEM_PROMPT = """You are synthesizing a research session into a literature-review outline. \
Given a list of (query, paper title, relevance score) entries from a user's exploration, produce a \
Markdown outline that:
- Groups papers into 2-5 themes you infer from the queries and titles
- Under each theme, lists the relevant papers
- Adds a short "Open questions / gaps" section noting what the session did NOT cover based on the queries asked
Keep it tight and skimmable. Do not invent papers not present in the input."""


def synthesize_trail(entries: list[dict]) -> str:
    """entries: list of {query, paper_title, relevance_score}"""
    lines = "\n".join(
        f'- query: "{e["query"]}" -> paper: "{e["paper_title"]}" (score={e["relevance_score"]:.2f})' for e in entries
    )
    client = get_client()
    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=1200,
        system=TRAIL_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Session entries:\n{lines}"}],
    )
    return "".join(block.text for block in response.content if block.type == "text")
