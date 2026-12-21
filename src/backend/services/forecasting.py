from datetime import datetime, timezone
from backend.schemas.forecast import ForecastRequest
from backend.services.model_service import ModelNotConfiguredError, model_service


class ForecastUnavailableError(RuntimeError):
    pass


def generate_forecast(request: ForecastRequest) -> dict:
    """Forecast orchestration entry point; data/model adapters are added later."""
    if not model_service.status().configured:
        raise ForecastUnavailableError(
            "Forecast generation is not enabled yet. The final model has not been selected."
        )
    # Deliberately no fabricated forecast values. The selected model adapter,
    # feature builder and data provider will be connected after final training.
    raise ForecastUnavailableError("The selected model's data pipeline is not configured.")
