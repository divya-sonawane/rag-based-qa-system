"""
Query API — ask questions against ingested documents.
"""

from fastapi import APIRouter, HTTPException

from app.models.schemas import QueryRequest, QueryResponse
from app.services.ingestion import get_document
from app.services.rag import answer_question

router = APIRouter()


@router.post("/", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Ask a question against uploaded documents.

    - If `doc_ids` is provided, only those documents are searched.
    - `top_k` controls how many context chunks are fed to the LLM.
    - Set `include_sources` to false to omit source metadata from the response.
    """
    # Validate doc_ids if provided
    if request.doc_ids:
        for doc_id in request.doc_ids:
            doc = get_document(doc_id)
            if not doc:
                raise HTTPException(
                    status_code=404,
                    detail=f"Document '{doc_id}' not found",
                )
            if doc["status"] != "completed":
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Document '{doc_id}' has status '{doc['status']}'. "
                        "Wait for ingestion to complete before querying."
                    ),
                )

    result = await answer_question(
        question=request.question,
        doc_ids=request.doc_ids,
        top_k=request.top_k,
        include_sources=request.include_sources,
    )
    return result
