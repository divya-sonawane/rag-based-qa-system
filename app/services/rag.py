"""
RAG query pipeline: embed query → retrieve chunks → generate answer.
"""

import time
from typing import Optional

from app.core.config import settings
from app.core.vector_store import get_vector_store
from app.core.metrics import log_query, log_retrieval_failure, Timer
from app.services.embedder import embed_query
from app.models.schemas import QueryResponse, SourceChunk


_SYSTEM_PROMPT = """You are a precise question-answering assistant.
Answer the user's question based ONLY on the context passages provided below.
If the context does not contain enough information to answer the question,
say "I don't have enough information in the uploaded documents to answer that."

Rules:
- Be concise and factual.
- Do not hallucinate or add information not present in the context.
- If multiple passages are relevant, synthesise them into a coherent answer.
- Cite the source document name when helpful (e.g. "According to report.pdf…").
"""


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        src = chunk.get("filename", "unknown")
        page = chunk.get("page")
        page_str = f" (page {page})" if page else ""
        parts.append(f"[{i}] Source: {src}{page_str}\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)


async def answer_question(
    question: str,
    doc_ids: Optional[list[str]] = None,
    top_k: int = settings.TOP_K_RESULTS,
    include_sources: bool = True,
) -> QueryResponse:
    total_start = time.perf_counter()

    # 1. Embed the query
    with Timer() as retrieval_timer:
        q_emb = embed_query(question)
        vs = get_vector_store()
        chunks = vs.search(q_emb, top_k=top_k, doc_ids=doc_ids)

    retrieval_ms = retrieval_timer.ms

    # 2. Handle retrieval failures
    if not chunks:
        log_retrieval_failure(question, "no_chunks_above_threshold")
        return QueryResponse(
            question=question,
            answer=(
                "I could not find relevant information in the uploaded documents "
                "to answer your question. Please ensure you have uploaded the "
                "relevant documents and that your question matches their content."
            ),
            sources=[],
            retrieval_ms=retrieval_ms,
            llm_ms=0.0,
            total_ms=(time.perf_counter() - total_start) * 1000,
            num_chunks_used=0,
        )

    # 3. Build context and call LLM
    context = _build_context(chunks)
    user_message = f"Context:\n{context}\n\nQuestion: {question}"

    with Timer() as llm_timer:
        answer = await _call_llm(user_message)

    llm_ms = llm_timer.ms
    total_ms = (time.perf_counter() - total_start) * 1000

    # 4. Log metrics
    top_score = chunks[0]["score"] if chunks else 0.0
    log_query(
        query=question,
        top_score=top_score,
        num_chunks=len(chunks),
        retrieval_ms=retrieval_ms,
        llm_ms=llm_ms,
        total_ms=total_ms,
        answer_length=len(answer),
    )

    # 5. Build response
    sources = []
    if include_sources:
        for chunk in chunks:
            sources.append(
                SourceChunk(
                    doc_id=chunk["doc_id"],
                    filename=chunk.get("filename", "unknown"),
                    chunk_index=chunk.get("chunk_index", 0),
                    page=chunk.get("page"),
                    text_preview=chunk.get("text_preview", chunk.get("text", "")[:200]),
                    similarity_score=round(chunk["score"], 4),
                )
            )

    return QueryResponse(
        question=question,
        answer=answer,
        sources=sources,
        retrieval_ms=round(retrieval_ms, 2),
        llm_ms=round(llm_ms, 2),
        total_ms=round(total_ms, 2),
        num_chunks_used=len(chunks),
    )


async def _call_llm(user_message: str) -> str:
    """Call the Anthropic API and return the text response."""
    import httpx
    from app.core.config import settings

    headers = {
        "x-api-key": settings.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": settings.LLM_MODEL,
        "max_tokens": settings.LLM_MAX_TOKENS,
        "system": _SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": user_message}],
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        data = response.json()

    # Extract text from content blocks
    text_blocks = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
    return " ".join(text_blocks).strip()
