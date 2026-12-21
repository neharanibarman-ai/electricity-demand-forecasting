"""Read-only access to the processed GEFCom2014 research feature table.

This service deliberately exposes historical observations only. It does not
claim that historical target values are available for a live future forecast.
"""
from functools import lru_cache
from pathlib import Path
import pandas as pd
from datetime import date, timedelta
from backend.config import PROJECT_ROOT

FEATURE_FILE = PROJECT_ROOT / "dataset" / "processed" / "features.csv"
LOOKBACK = 168
HORIZON = 24

LOAD_FEATURES = [
    "LOAD", "load_lag_1", "load_lag_24", "load_lag_48", "load_lag_168",
    "load_rolling_mean_24", "load_rolling_std_24",
    "load_rolling_mean_168", "load_rolling_std_168",
]
TEMPORAL_FEATURES = [
    "hour", "day_of_week", "day_of_month", "day_of_year", "month",
    "week_of_year", "is_weekend", "hour_sin", "hour_cos", "dow_sin",
    "dow_cos", "month_sin", "month_cos",
]
WEATHER_FEATURES = [f"w{i}" for i in range(1, 26)]
E0_FEATURES = LOAD_FEATURES + TEMPORAL_FEATURES
E1_FEATURES = E0_FEATURES + WEATHER_FEATURES

class HistoryDataError(RuntimeError):
    pass

@lru_cache(maxsize=1)
def load_history() -> pd.DataFrame:
    if not FEATURE_FILE.exists():
        raise HistoryDataError(
            f"Processed feature dataset not found at {FEATURE_FILE}. "
            "Place features.csv in dataset/processed/."
        )
    try:
        frame = pd.read_csv(FEATURE_FILE, parse_dates=["DATETIME"])
    except Exception as exc:
        raise HistoryDataError(f"Could not read features.csv: {exc}") from exc

    required = ["DATETIME", "LOAD", "ZONEID", "SOURCE_TASK"] + E1_FEATURES
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise HistoryDataError(f"features.csv is missing required columns: {missing}")

    frame = frame.sort_values("DATETIME").reset_index(drop=True)
    if frame["DATETIME"].duplicated().any():
        raise HistoryDataError("features.csv contains duplicate DATETIME values.")
    if frame[required].isna().any().any():
        raise HistoryDataError("Required research columns contain missing values.")
    if frame["ZONEID"].nunique() != 1:
        raise HistoryDataError(
            "This prototype expects one continuous zone. Multiple ZONEID values found."
        )
    gaps = frame["DATETIME"].diff().dropna().ne(pd.Timedelta(hours=1)).sum()
    if gaps:
        raise HistoryDataError(
            f"Dataset is not hourly-continuous: {int(gaps)} non-hourly intervals found."
        )
    return frame

def get_history_summary() -> dict:
    frame = load_history()
    return {
        "dataset": "GEFCom2014 processed research features",
        "file": str(FEATURE_FILE),
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "start": frame["DATETIME"].iloc[0].isoformat(),
        "end": frame["DATETIME"].iloc[-1].isoformat(),
        "zone_id": int(frame["ZONEID"].iloc[0]),
        "source_tasks": sorted(int(x) for x in frame["SOURCE_TASK"].unique()),
        "missing_required_values": 0,
        "duplicate_timestamps": 0,
        "hourly_continuity": True,
        "lookback_hours": LOOKBACK,
        "forecast_horizon_hours": HORIZON,
        "experiments": {
            "E0": {"historical_feature_count": len(E0_FEATURES), "future_feature_count": len(TEMPORAL_FEATURES)},
            "E1": {"historical_feature_count": len(E1_FEATURES), "future_feature_count": len(TEMPORAL_FEATURES)},
        },
        "data_type": "historical_observations",
    }

def get_forecast_date_range() -> dict:
    frame = load_history()
    first_origin = LOOKBACK - 1
    last_origin = len(frame) - HORIZON - 1
    return {
        "first_origin": frame.iloc[first_origin]["DATETIME"].isoformat(),
        "last_origin": frame.iloc[last_origin]["DATETIME"].isoformat(),
        "valid_origins": int(last_origin - first_origin + 1),
        "lookback_hours": LOOKBACK,
        "horizon_hours": HORIZON,
        "note": "Each origin has 168 preceding/current hourly rows and 24 subsequent actual target rows. This is retrospective evaluation, not live future data.",
    }

def get_historical_window(origin: str) -> dict:
    frame = load_history()
    try:
        timestamp = pd.Timestamp(origin)
    except Exception as exc:
        raise ValueError("origin must be a valid ISO-8601 datetime.") from exc
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)

    matches = frame.index[frame["DATETIME"].eq(timestamp)].tolist()
    if not matches:
        raise ValueError(f"No exact hourly dataset row exists for origin {timestamp}.")
    idx = matches[0]
    if idx < LOOKBACK - 1 or idx + HORIZON >= len(frame):
        raise ValueError(
            "This timestamp does not have a complete 168-hour history and 24-hour actual target window."
        )

    history = frame.iloc[idx - LOOKBACK + 1: idx + 1]
    future = frame.iloc[idx + 1: idx + HORIZON + 1]
    return {
        "origin": frame.iloc[idx]["DATETIME"].isoformat(),
        "history": [
            {"time": row.DATETIME.isoformat(), "load": float(row.LOAD)}
            for row in history.itertuples()
        ],
        "actual": [
            {"time": row.DATETIME.isoformat(), "load": float(row.LOAD)}
            for row in future.itertuples()
        ],
        "history_count": int(len(history)),
        "actual_count": int(len(future)),
        "data_type": "historical_observations",
        "forecast_status": "model_not_connected",
        "note": "Actual values are exposed only because this is a historical backtest window. No model prediction is included by this endpoint.",
    }
def get_consumption_analytics(
    start_date: date | None = None,
    end_date: date | None = None,
    aggregation: str = "daily",
) -> dict:
    """
    Return historical electricity consumption for a selected date range.

    Hourly aggregation:
        One record per hourly observation.

    Daily aggregation:
        One record per day containing average, minimum and maximum load.

    Statistics are calculated from the original hourly observations,
    regardless of the selected chart aggregation.
    """
    frame = load_history()

    if aggregation not in {"hourly", "daily"}:
        raise ValueError("aggregation must be either 'hourly' or 'daily'.")

    dataset_start = frame["DATETIME"].min().date()
    dataset_end = frame["DATETIME"].max().date()

    selected_start = start_date or dataset_start
    selected_end = end_date or dataset_end

    if selected_start > selected_end:
        raise ValueError("start_date cannot be later than end_date.")

    if selected_start < dataset_start or selected_end > dataset_end:
        raise ValueError(
            f"Requested dates must be within the dataset coverage: "
            f"{dataset_start.isoformat()} to {dataset_end.isoformat()}."
        )

    start_timestamp = pd.Timestamp(selected_start)
    end_exclusive = pd.Timestamp(selected_end + timedelta(days=1))

    selected = frame.loc[
        (frame["DATETIME"] >= start_timestamp)
        & (frame["DATETIME"] < end_exclusive),
        ["DATETIME", "LOAD"],
    ].copy()

    if selected.empty:
        raise ValueError("No historical observations exist for the selected period.")

    # Statistics always use the original hourly observations.
    hourly_load = selected["LOAD"]

    if aggregation == "hourly":
        grouped = selected.copy()
        grouped["min_load"] = grouped["LOAD"]
        grouped["max_load"] = grouped["LOAD"]
        grouped["observations"] = 1

    else:
        grouped = (
            selected.set_index("DATETIME")["LOAD"]
            .resample("D")
            .agg(["mean", "min", "max", "count"])
            .dropna()
            .reset_index()
        )

        grouped = grouped.rename(
            columns={
                "mean": "LOAD",
                "min": "min_load",
                "max": "max_load",
                "count": "observations",
            }
        )

    series = [
        {
            "time": row.DATETIME.isoformat(),
            "load": float(row.LOAD),
            "min_load": float(row.min_load),
            "max_load": float(row.max_load),
            "observations": int(row.observations),
        }
        for row in grouped.itertuples(index=False)
    ]

    return {
        "dataset": "GEFCom2014 processed research features",
        "data_type": "historical_observations",
        "aggregation": aggregation,
        "period": {
            "start_date": selected_start.isoformat(),
            "end_date": selected_end.isoformat(),
            "dataset_start": dataset_start.isoformat(),
            "dataset_end": dataset_end.isoformat(),
        },
        "statistics": {
            "average_load": float(hourly_load.mean()),
            "minimum_load": float(hourly_load.min()),
            "maximum_load": float(hourly_load.max()),
            "observation_count": int(len(selected)),
            "data_points": int(len(series)),
        },
        "series": series,
        "note": (
            "Historical electricity consumption observations from GEFCom2014. "
            "Daily aggregation reports the mean, minimum and maximum of each "
            "day's hourly load values. This is historical research data, "
            "not a live electricity demand feed."
        ),
    }

def get_daily_weekly_patterns() -> dict:
    """
    Calculate average electricity demand by hour of day
    and day of week using historical hourly observations.
    """
    frame = load_history()

    selected = frame[["DATETIME", "LOAD"]].copy()

    # Hourly demand profile: 00:00 to 23:00
    selected["hour"] = selected["DATETIME"].dt.hour

    hourly = (
        selected.groupby("hour")["LOAD"]
        .agg(["mean", "min", "max", "count"])
        .reset_index()
        .sort_values("hour")
    )

    hourly_profile = [
        {
            "hour": int(row.hour),
            "label": f"{int(row.hour):02d}:00",
            "average_load": float(row.mean),
            "minimum_load": float(row.min),
            "maximum_load": float(row.max),
            "observations": int(row.count),
        }
        for row in hourly.itertuples(index=False)
    ]

    # Weekly demand profile: Monday to Sunday
    selected["day_of_week"] = selected["DATETIME"].dt.dayofweek

    weekly = (
        selected.groupby("day_of_week")["LOAD"]
        .agg(["mean", "min", "max", "count"])
        .reset_index()
        .sort_values("day_of_week")
    )

    weekday_names = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    weekly_profile = [
        {
            "day": weekday_names[int(row.day_of_week)],
            "day_index": int(row.day_of_week),
            "average_load": float(row.mean),
            "minimum_load": float(row.min),
            "maximum_load": float(row.max),
            "observations": int(row.count),
        }
        for row in weekly.itertuples(index=False)
    ]

    # Highest and lowest average demand periods
    peak_hour = max(hourly_profile, key=lambda x: x["average_load"])
    lowest_hour = min(hourly_profile, key=lambda x: x["average_load"])

    peak_day = max(weekly_profile, key=lambda x: x["average_load"])
    lowest_day = min(weekly_profile, key=lambda x: x["average_load"])

    return {
        "dataset": "GEFCom2014 processed research features",
        "data_type": "historical_demand_patterns",
        "period": {
            "start_date": frame["DATETIME"].min().date().isoformat(),
            "end_date": frame["DATETIME"].max().date().isoformat(),
        },
        "hourly_profile": hourly_profile,
        "weekly_profile": weekly_profile,
        "insights": {
            "peak_hour": peak_hour,
            "lowest_hour": lowest_hour,
            "peak_day": peak_day,
            "lowest_day": lowest_day,
        },
        "note": (
            "Hourly and weekly demand profiles are calculated using "
            "the mean of original historical hourly LOAD observations. "
            "These are historical patterns, not live demand estimates."
        ),
    }


def get_seasonal_load_distribution() -> dict:
    """
    Calculate monthly and seasonal electricity demand
    distributions from original historical hourly observations.
    """
    frame = load_history()

    selected = frame[["DATETIME", "LOAD"]].copy()

    # Month-wise demand distribution
    selected["month"] = selected["DATETIME"].dt.month

    monthly = (
        selected.groupby("month")["LOAD"]
        .agg(["mean", "min", "max", "count"])
        .reset_index()
        .sort_values("month")
    )

    month_names = [
        "January", "February", "March", "April",
        "May", "June", "July", "August",
        "September", "October", "November", "December",
    ]

    monthly_profile = [
        {
            "month": int(row.month),
            "month_name": month_names[int(row.month) - 1],
            "average_load": float(row.mean),
            "minimum_load": float(row.min),
            "maximum_load": float(row.max),
            "observations": int(row.count),
        }
        for row in monthly.itertuples(index=False)
    ]

    # Meteorological seasonal grouping
    season_mapping = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Spring",
        4: "Spring",
        5: "Spring",
        6: "Summer",
        7: "Summer",
        8: "Summer",
        9: "Autumn",
        10: "Autumn",
        11: "Autumn",
    }

    season_order = ["Winter", "Spring", "Summer", "Autumn"]

    selected["season"] = selected["month"].map(season_mapping)

    seasonal = (
        selected.groupby("season")["LOAD"]
        .agg(["mean", "min", "max", "count"])
        .reindex(season_order)
        .reset_index()
    )

    seasonal_profile = [
        {
            "season": row.season,
            "average_load": float(row.mean),
            "minimum_load": float(row.min),
            "maximum_load": float(row.max),
            "observations": int(row.count),
        }
        for row in seasonal.itertuples(index=False)
    ]

    peak_month = max(
        monthly_profile,
        key=lambda item: item["average_load"],
    )

    lowest_month = min(
        monthly_profile,
        key=lambda item: item["average_load"],
    )

    peak_season = max(
        seasonal_profile,
        key=lambda item: item["average_load"],
    )

    lowest_season = min(
        seasonal_profile,
        key=lambda item: item["average_load"],
    )

    return {
        "dataset": "GEFCom2014 processed research features",
        "data_type": "historical_seasonal_demand_distribution",
        "period": {
            "start_date": frame["DATETIME"].min().date().isoformat(),
            "end_date": frame["DATETIME"].max().date().isoformat(),
        },
        "monthly_profile": monthly_profile,
        "seasonal_profile": seasonal_profile,
        "insights": {
            "peak_month": peak_month,
            "lowest_month": lowest_month,
            "peak_season": peak_season,
            "lowest_season": lowest_season,
        },
        "note": (
            "Monthly and seasonal demand distributions are calculated "
            "from original historical hourly LOAD observations. "
            "Seasons follow meteorological month groupings: "
            "Winter (December-February), Spring (March-May), "
            "Summer (June-August), and Autumn (September-November). "
            "These are historical patterns, not live demand estimates."
        ),
    }


def get_weather_load_analysis() -> dict:
    """
    Analyse the relationship between historical weather variables
    and electricity demand using the complete GEFCom2014 dataset.

    Pearson and Spearman correlations use all valid observations.
    Scatter plot data uses a deterministic sample for efficient
    frontend rendering.
    """
    frame = load_history()

    required_columns = ["DATETIME", "LOAD"] + WEATHER_FEATURES
    missing_columns = [
        column for column in required_columns
        if column not in frame.columns
    ]

    if missing_columns:
        raise HistoryDataError(
            f"Required weather analysis columns are missing: {missing_columns}"
        )

    analysis_frame = frame[required_columns].copy()

    # Ensure all analysis variables are numeric.
    for column in ["LOAD"] + WEATHER_FEATURES:
        analysis_frame[column] = pd.to_numeric(
            analysis_frame[column],
            errors="coerce"
        )

    analysis_frame = analysis_frame.dropna(
        subset=["LOAD"] + WEATHER_FEATURES
    )

    if analysis_frame.empty:
        raise HistoryDataError(
            "No valid observations are available for weather-load analysis."
        )

    # Calculate Pearson and Spearman correlations using all observations.
    pearson = analysis_frame[WEATHER_FEATURES + ["LOAD"]].corr(
        method="pearson"
    )["LOAD"].drop("LOAD")

    spearman = analysis_frame[WEATHER_FEATURES + ["LOAD"]].corr(
        method="spearman"
    )["LOAD"].drop("LOAD")

    correlations = []

    for feature in WEATHER_FEATURES:
        correlations.append({
            "feature": feature,
            "pearson": round(float(pearson[feature]), 6),
            "spearman": round(float(spearman[feature]), 6),
        })

    correlations.sort(
        key=lambda item: abs(item["pearson"]),
        reverse=True
    )

    strongest_positive = max(
        correlations,
        key=lambda item: item["pearson"]
    )

    strongest_negative = min(
        correlations,
        key=lambda item: item["pearson"]
    )

    # Select the five strongest variables for scatter visualizations.
    scatter_features = [
        item["feature"] for item in correlations[:5]
    ]

    # Deterministic sample: same observations on every API request.
    scatter_frame = analysis_frame[
        ["DATETIME", "LOAD"] + scatter_features
    ]

    scatter_frame = scatter_frame.sample(
        n=min(500, len(scatter_frame)),
        random_state=42
    ).sort_values("DATETIME")

    scatter_data = []

    for _, row in scatter_frame.iterrows():
        point = {
            "timestamp": row["DATETIME"].isoformat(),
            "load": round(float(row["LOAD"]), 4),
        }

        for feature in scatter_features:
            point[feature] = round(float(row[feature]), 4)

        scatter_data.append(point)

    # Full 26-variable correlation matrix, including LOAD.
    correlation_matrix = analysis_frame[
        WEATHER_FEATURES + ["LOAD"]
    ].corr(method="pearson").round(4)

    return {
        "statistics": {
            "observation_count": int(len(analysis_frame)),
            "weather_variable_count": len(WEATHER_FEATURES),
            "scatter_sample_count": len(scatter_data),
            "correlation_method": "Pearson and Spearman",
        },
        "correlations": correlations,
        "strongest_positive": strongest_positive,
        "strongest_negative": strongest_negative,
        "scatter_features": scatter_features,
        "scatter_data": scatter_data,
        "correlation_matrix": {
            "columns": WEATHER_FEATURES + ["LOAD"],
            "values": correlation_matrix.values.tolist(),
        },
        "note": (
            "Correlations are calculated from original historical hourly "
            "observations. Pearson measures linear association; Spearman "
            "measures monotonic association. Correlation does not establish "
            "causation. Weather variables are identified by their original "
            "dataset column names because their physical metadata has not "
            "yet been verified."
        ),
    }


