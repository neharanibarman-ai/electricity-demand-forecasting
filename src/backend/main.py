from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.config import get_settings
from backend.api import forecast, health, model_info, weather
from backend.api import history


settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Backend for multi-horizon electricity demand forecasting. "
        "Weather endpoints use Open-Meteo; research model integration remains "
        "deferred until matched-seed experiments are complete."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix=settings.api_prefix)
app.include_router(model_info.router, prefix=settings.api_prefix)
app.include_router(forecast.router, prefix=settings.api_prefix)
app.include_router(weather.router, prefix=settings.api_prefix)
app.include_router(history.router, prefix=settings.api_prefix)
@app.get("/")
def root() -> dict:
    return {
        "message": "Electricity Demand Forecasting API",
        "docs": "/docs",
        "api_prefix": settings.api_prefix,
        "weather_provider": "Open-Meteo",
        "model_integration": "deferred_until_final_experiment_selection",
    }
