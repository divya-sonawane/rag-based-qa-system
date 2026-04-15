"""
Application configuration — all settings sourced from environment variables
with sensible defaults for local development.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # API
    APP_NAME: str = "RAG QA System"
    DEBUG: bool = False
    ALLOWED_ORIGINS: list[str] = ["*"]

    # Anthropic / LLM
    ANTHROPIC_API_KEY: str = ""
    LLM_MODEL: str = "claude-sonnet-4-20250514"
    LLM_MAX_TOKENS: int = 1024

    # Embeddings
    # Using sentence-transformers locally — no API key needed
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384

    # Chunking — see docs/design_decisions.md for rationale
    CHUNK_SIZE: int = 512          # tokens (approx 400 words)
    CHUNK_OVERLAP: int = 64        # ~12.5% overlap to preserve context at boundaries
    MIN_CHUNK_SIZE: int = 50       # discard tiny trailing chunks

    # Vector store
    VECTOR_STORE_PATH: str = "./data/faiss_index"
    TOP_K_RESULTS: int = 5
    SIMILARITY_THRESHOLD: float = 0.25  # cosine distance — below means not relevant

    # Rate limiting
    RATE_LIMIT_REQUESTS: int = 30
    RATE_LIMIT_WINDOW: int = 60    # seconds

    # Background jobs
    MAX_DOCUMENT_SIZE_MB: int = 20
    SUPPORTED_EXTENSIONS: list[str] = [".pdf", ".txt", ".md"]

    # Metrics
    METRICS_LOG_PATH: str = "./data/metrics.jsonl"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
