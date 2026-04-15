"""
Pydantic models for request validation and response serialisation.
"""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


# -------------------------------------------------------------------------
# Documents
# -------------------------------------------------------------------------

class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    status: DocumentStatus
    message: str


class DocumentStatusResponse(BaseModel):
    doc_id: str
    filename: str
    status: DocumentStatus
    num_chunks: Optional[int] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    completed_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentStatusResponse]
    total: int


class DocumentDeleteResponse(BaseModel):
    doc_id: str
    chunks_removed: int
    message: str


# -------------------------------------------------------------------------
# Query
# -------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The question to answer based on uploaded documents",
    )
    doc_ids: Optional[list[str]] = Field(
        default=None,
        description="Restrict retrieval to these document IDs. If None, searches all documents.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of context chunks to retrieve",
    )
    include_sources: bool = Field(
        default=True,
        description="Whether to include source chunk metadata in the response",
    )

    @field_validator("question")
    @classmethod
    def question_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be empty or whitespace")
        return v.strip()


class SourceChunk(BaseModel):
    doc_id: str
    filename: str
    chunk_index: int
    page: Optional[int] = None
    text_preview: str        # first 200 chars of the chunk
    similarity_score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceChunk]
    retrieval_ms: float
    llm_ms: float
    total_ms: float
    num_chunks_used: int


# -------------------------------------------------------------------------
# Health
# -------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    vector_store_size: int
    version: str = "1.0.0"
