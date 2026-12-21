"""Model lifecycle abstraction.

Do not load E0/E1/E2/E3 checkpoints here yet. The final model and its exact
preprocessing artifacts will be selected after the remaining experiments.
"""
from dataclasses import dataclass
from typing import Any


@dataclass
class ModelStatus:
    configured: bool
    model_name: str | None
    model_version: str | None
    status: str
    message: str


class ModelNotConfiguredError(RuntimeError):
    pass


class ModelService:
    def __init__(self) -> None:
        self._model: Any | None = None
        self._preprocessor: Any | None = None
        self.model_name: str | None = None
        self.model_version: str | None = None

    def status(self) -> ModelStatus:
        if self._model is None:
            return ModelStatus(
                configured=False,
                model_name=None,
                model_version=None,
                status="awaiting_model_selection",
                message="No forecasting model is loaded. Model integration is intentionally deferred until final experiment selection.",
            )
        return ModelStatus(
            configured=True,
            model_name=self.model_name,
            model_version=self.model_version,
            status="ready",
            message="Forecasting model is loaded.",
        )

    def predict(self, *args: Any, **kwargs: Any) -> Any:
        if self._model is None:
            raise ModelNotConfiguredError(
                "Forecasting is unavailable until the final research model and its preprocessing artifacts are selected."
            )
        # The final model adapter will implement prediction after model selection.
        return self._model.predict(*args, **kwargs)


model_service = ModelService()
