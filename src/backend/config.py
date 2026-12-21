"""Central application configuration. No research model is selected yet."""
from functools import lru_cache
from pathlib import Path
import os

BACKEND_DIR = Path(__file__).resolve().parent
SRC_DIR = BACKEND_DIR.parent
PROJECT_ROOT = SRC_DIR.parent


class Settings:
    app_name: str = os.getenv("APP_NAME", "Electricity Demand Forecasting API")
    app_version: str = os.getenv("APP_VERSION", "0.1.0")
    api_prefix: str = os.getenv("API_PREFIX", "/api")
    environment: str = os.getenv("ENVIRONMENT", "development")
    cors_origins: list[str] = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        if origin.strip()
    ]
    database_url: str | None = os.getenv("DATABASE_URL")
    # Intentionally unset until final experiments/model selection are complete.
    model_name: str | None = os.getenv("FORECAST_MODEL_NAME")
    model_version: str | None = os.getenv("FORECAST_MODEL_VERSION")


@lru_cache
def get_settings() -> Settings:
    return Settings()
