"""
RAG-Based Question Answering System
Main FastAPI application entry point
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.documents import router as documents_router
from app.api.query import router as query_router
from app.api.health import router as health_router
from app.core.config import settings
from app.core.rate_limiter import RateLimiter
from app.core.vector_store import get_vector_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources on startup/shutdown."""
    # Initialize vector store on startup
    vs = get_vector_store()
    vs.initialize()
    print(f"[startup] Vector store initialized. Index size: {vs.index_size()}")
    yield
    # Cleanup on shutdown
    vs.persist()
    print("[shutdown] Vector store persisted to disk.")


app = FastAPI(
    title="RAG Question Answering API",
    description="Upload documents and ask questions using Retrieval-Augmented Generation",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiter middleware
rate_limiter = RateLimiter(
    max_requests=settings.RATE_LIMIT_REQUESTS,
    window_seconds=settings.RATE_LIMIT_WINDOW,
)

app.middleware("http")(rate_limiter.middleware)

# Routers
app.include_router(health_router, prefix="/health", tags=["health"])
app.include_router(documents_router, prefix="/documents", tags=["documents"])
app.include_router(query_router, prefix="/query", tags=["query"])


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
