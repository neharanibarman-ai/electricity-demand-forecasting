from fastapi import APIRouter
from backend.schemas.model import ModelInfoResponse
from backend.services.model_service import model_service

router = APIRouter(prefix="/model", tags=["Model"])


@router.get("/info", response_model=ModelInfoResponse)
def get_model_info() -> ModelInfoResponse:
    return ModelInfoResponse(**model_service.status().__dict__)
