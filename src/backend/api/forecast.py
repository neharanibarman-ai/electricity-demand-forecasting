from fastapi import APIRouter, HTTPException, status
from backend.schemas.forecast import ForecastRequest, ForecastResponse
from backend.services.forecasting import ForecastUnavailableError, generate_forecast

router = APIRouter(prefix="/forecast", tags=["Forecast"])


@router.post("/generate", response_model=ForecastResponse)
def create_forecast(request: ForecastRequest):
    try:
        return generate_forecast(request)
    except ForecastUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
