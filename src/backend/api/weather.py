from fastapi import APIRouter, HTTPException
from backend.services.weather_service import get_current_weather, get_hourly_forecast

router = APIRouter(prefix="/weather", tags=["Weather"])

@router.get("/current")
def current_weather():
    try:
        return get_current_weather()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Weather provider request failed: {exc}") from exc

@router.get("/forecast")
def weather_forecast(hours: int = 24):
    if hours < 1 or hours > 48:
        raise HTTPException(status_code=422, detail="hours must be between 1 and 48")
    try:
        return get_hourly_forecast(hours)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Weather provider request failed: {exc}") from exc
