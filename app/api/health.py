from fastapi import APIRouter
from app.models.schemas import HealthResponse
from app.core.vector_store import get_vector_store

router = APIRouter()


@router.get("/", response_model=HealthResponse)
async def health_check():
    vs = get_vector_store()
    return HealthResponse(
        status="ok",
        vector_store_size=vs.index_size(),
    )
