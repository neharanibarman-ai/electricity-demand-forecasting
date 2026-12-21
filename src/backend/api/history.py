from fastapi import APIRouter, HTTPException, Query
from datetime import date

from backend.services.inference_service import (
    InferenceError,
    run_historical_forecast,
)
from backend.services.history_service import (
    HistoryDataError,
    get_forecast_date_range,
    get_historical_window,
    get_history_summary,
    get_consumption_analytics,
    get_daily_weekly_patterns,
    get_seasonal_load_distribution,
        get_weather_load_analysis,
)
router = APIRouter(prefix="/history", tags=["Historical Research Data"])


def _handle_data_error(exc: Exception):
    raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/summary")
def history_summary():
    try:
        return get_history_summary()
    except HistoryDataError as exc:
        _handle_data_error(exc)


@router.get("/availability")
def history_availability():
    try:
        return get_forecast_date_range()
    except HistoryDataError as exc:
        _handle_data_error(exc)


@router.get("/window")
def history_window(
    origin: str = Query(
        ...,
        description="Exact hourly forecast-origin timestamp, e.g. 2010-06-15T12:00:00",
    )
):
    try:
        return get_historical_window(origin)
    except HistoryDataError as exc:
        _handle_data_error(exc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/forecast")
def history_forecast(
    origin: str = Query(
        ...,
        description="Exact hourly historical forecast-origin timestamp, e.g. 2010-06-15T12:00:00",
    )
):
    """Run E1_S42 inference for one retrospective 24-hour window."""
    try:
        return run_historical_forecast(origin)
    except (HistoryDataError, InferenceError) as exc:
        _handle_data_error(exc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@router.get("/consumption")
def history_consumption(
    start_date: date | None = Query(
        default=None,
        description="Inclusive start date, e.g. 2005-01-08",
    ),
    end_date: date | None = Query(
        default=None,
        description="Inclusive end date, e.g. 2011-12-01",
    ),
    aggregation: str = Query(
        default="daily",
        description="Historical data aggregation: hourly or daily",
        pattern="^(hourly|daily)$",
    ),
):
    """Return historical electricity consumption and descriptive statistics."""
    try:
        return get_consumption_analytics(
            start_date=start_date,
            end_date=end_date,
            aggregation=aggregation,
        )
    except HistoryDataError as exc:
        _handle_data_error(exc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@router.get("/patterns")
def history_patterns():
    """Return historical hourly and weekly electricity demand patterns."""
    try:
        return get_daily_weekly_patterns()
    except HistoryDataError as exc:
        _handle_data_error(exc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@router.get("/seasonal")
def history_seasonal():
    """Return historical monthly and seasonal electricity demand distributions."""
    try:
        return get_seasonal_load_distribution()
    except HistoryDataError as exc:
        _handle_data_error(exc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/weather-analysis")
def history_weather_analysis():
    """Return historical weather and electricity demand analysis."""
    try:
        return get_weather_load_analysis()
    except HistoryDataError as exc:
        _handle_data_error(exc)
