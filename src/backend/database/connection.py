"""Database configuration placeholder.

The API can start without PostgreSQL. Add an engine/session factory when the
forecast-history persistence requirements and DATABASE_URL are finalized.
"""
from backend.config import get_settings


def database_configured() -> bool:
    return bool(get_settings().database_url)
