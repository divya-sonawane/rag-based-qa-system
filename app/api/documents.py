"""
Documents API — upload, status, list, delete.
"""

import os
import shutil
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, BackgroundTasks

from app.core.config import settings
from app.core.vector_store import get_vector_store
from app.models.schemas import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
    DocumentStatus,
)
from app.services.ingestion import (
    enqueue_ingestion,
    get_document,
    list_documents,
    register_document,
)

router = APIRouter()

UPLOAD_DIR = Path("./data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/upload", response_model=DocumentUploadResponse, status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Upload a document for ingestion.

    Accepted formats: .pdf, .txt, .md
    Max size: controlled by MAX_DOCUMENT_SIZE_MB setting.

    Returns immediately with a doc_id.  Poll /documents/{doc_id}/status
    to track ingestion progress.
    """
    # Validate extension
    suffix = Path(file.filename).suffix.lower()
    if suffix not in settings.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. Accepted: {settings.SUPPORTED_EXTENSIONS}",
        )

    # Register document
    doc_id = register_document(file.filename)

    # Save to disk
    save_path = UPLOAD_DIR / f"{doc_id}{suffix}"
    with open(save_path, "wb") as f:
        content = await file.read()

    # Check size
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.MAX_DOCUMENT_SIZE_MB:
        os.remove(save_path)
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Max: {settings.MAX_DOCUMENT_SIZE_MB} MB",
        )

    with open(save_path, "wb") as f:
        f.write(content)

    # Enqueue background ingestion
    background_tasks.add_task(enqueue_ingestion, doc_id, save_path, file.filename)

    return DocumentUploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        status=DocumentStatus.PENDING,
        message="Document accepted for processing. Check status at /documents/{doc_id}/status",
    )


@router.get("/{doc_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(doc_id: str):
    """Get the current ingestion status of a document."""
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return DocumentStatusResponse(**doc)


@router.get("/", response_model=DocumentListResponse)
async def list_all_documents():
    """List all uploaded documents and their statuses."""
    docs = list_documents()
    return DocumentListResponse(
        documents=[DocumentStatusResponse(**d) for d in docs],
        total=len(docs),
    )


@router.delete("/{doc_id}", response_model=DocumentDeleteResponse)
async def delete_document(doc_id: str):
    """
    Delete a document and all its embeddings from the vector store.
    The source file is also removed from disk.
    """
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")

    # Remove from vector store
    vs = get_vector_store()
    removed = vs.delete_document(doc_id)
    vs.persist()

    # Remove file from disk
    for ext in settings.SUPPORTED_EXTENSIONS:
        path = UPLOAD_DIR / f"{doc_id}{ext}"
        if path.exists():
            path.unlink()

    return DocumentDeleteResponse(
        doc_id=doc_id,
        chunks_removed=removed,
        message=f"Document deleted. {removed} chunks removed from vector store.",
    )
