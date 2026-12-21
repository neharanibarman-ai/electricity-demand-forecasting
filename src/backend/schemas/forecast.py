from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    mode: Literal["historical_replay", "live"] = "historical_replay"
    origin_timestamp: datetime | None = Field(
        default=None,
        description="Forecast origin. Required by the eventual data adapter; timezone-aware values are recommended.",
    )
    horizon: int = Field(default=24, ge=1, le=24)


class ForecastPoint(BaseModel):
    timestamp: datetime
    predicted_demand: float


class ForecastResponse(BaseModel):
    status: Literal["completed"]
    mode: Literal["historical_replay", "live"]
    model_name: str
    model_version: str | None = None
    generated_at: datetime
    horizon: int
    forecasts: list[ForecastPoint]
