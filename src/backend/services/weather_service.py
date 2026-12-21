"""Open-Meteo adapter for current and forecast weather.

Weather observations/forecasts are external inputs. They are not electricity
demand predictions and are not substituted for the GEFCom2014 research data.
"""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import httpx

LATITUDE = 26.1445
LONGITUDE = 91.7362
LOCATION = "Guwahati, Assam, India"
TIMEZONE = "Asia/Kolkata"
API_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    77: "Snow grains", 80: "Slight rain showers", 81: "Moderate rain showers",
    82: "Violent rain showers", 85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

def _fetch():
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "timezone": TIMEZONE,
        "current": ",".join([
            "temperature_2m", "relative_humidity_2m", "apparent_temperature",
            "is_day", "precipitation", "weather_code", "wind_speed_10m"
        ]),
        "hourly": ",".join([
            "temperature_2m", "relative_humidity_2m", "precipitation_probability",
            "precipitation", "wind_speed_10m", "weather_code"
        ]),
        "forecast_days": 2,
    }
    with httpx.Client(timeout=15.0) as client:
        response = client.get(API_URL, params=params)
        response.raise_for_status()
        return response.json()

def get_current_weather():
    payload = _fetch()
    current = payload.get("current") or {}
    code = current.get("weather_code")
    return {
        "location": LOCATION,
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "timezone": TIMEZONE,
        "source": "Open-Meteo",
        "source_url": "https://open-meteo.com/",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "observed_at": current.get("time"),
        "condition": WEATHER_CODES.get(code, "Unknown"),
        "temperature_c": current.get("temperature_2m"),
        "feels_like_c": current.get("apparent_temperature"),
        "humidity_percent": current.get("relative_humidity_2m"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "precipitation_mm": current.get("precipitation"),
        "weather_code": code,
        "is_day": current.get("is_day"),
    }

def get_hourly_forecast(hours: int = 24):
    payload = _fetch()
    hourly = payload.get("hourly") or {}
    times = hourly.get("time", [])
    now = datetime.now(ZoneInfo(TIMEZONE))
    start = next(
        (
            i for i, value in enumerate(times)
            if datetime.fromisoformat(value).replace(
                tzinfo=ZoneInfo(TIMEZONE)
            ) >= now
        ),
        0
    )
    result = []
    keys = {
        "temperature_c": "temperature_2m",
        "humidity_percent": "relative_humidity_2m",
        "precipitation_probability_percent": "precipitation_probability",
        "precipitation_mm": "precipitation",
        "wind_speed_kmh": "wind_speed_10m",
        "weather_code": "weather_code",
    }
    for i in range(start, min(start + hours, len(times))):
        point = {"time": times[i]}
        for output_key, source_key in keys.items():
            values = hourly.get(source_key, [])
            point[output_key] = values[i] if i < len(values) else None
        point["condition"] = WEATHER_CODES.get(point["weather_code"], "Unknown")
        result.append(point)
    return {
        "location": LOCATION,
        "timezone": TIMEZONE,
        "source": "Open-Meteo",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "hours_requested": hours,
        "forecast": result,
    }
