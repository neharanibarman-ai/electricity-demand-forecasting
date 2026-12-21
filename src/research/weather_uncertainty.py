from __future__ import annotations

import numpy as np

DEFAULT_CORRELATION = 0.85
DEFAULT_HORIZON_GROWTH = 0.75

# Weather values are stored in Fahrenheit.
# Convert Celsius-based uncertainty scales to Fahrenheit differences.
FAHRENHEIT_PER_CELSIUS = 9.0 / 5.0


def generate_uncertain_weather(
    actual_weather: np.ndarray,
    error_level: float,
    seed: int = 42,
    correlation: float = DEFAULT_CORRELATION,
    horizon_growth: float = DEFAULT_HORIZON_GROWTH,
) -> np.ndarray:
    """
    Generate synthetic uncertain future weather.

    Parameters
    ----------
    actual_weather:
        Actual future weather in Fahrenheit, shape
        (horizon, weather_features).

    error_level:
        Base Gaussian error standard-deviation scale in Celsius.
        This is not a maximum absolute error bound.

    seed:
        Random seed for reproducibility.

    correlation:
        AR(1) correlation parameter, 0 <= correlation < 1.

    horizon_growth:
        Non-negative growth in the error multiplier across the horizon.
        A value of 0.75 increases the multiplier from 1.0 to 1.75.

    Returns
    -------
    np.ndarray
        Synthetic future weather in Fahrenheit.
    """
    actual_weather = np.asarray(actual_weather, dtype=np.float32)

    if actual_weather.ndim != 2:
        raise ValueError(
            "actual_weather must be a 2D array with shape "
            "(horizon, weather_features)."
        )

    if actual_weather.shape[0] < 1:
        raise ValueError(
            "actual_weather must contain at least one forecast hour."
        )

    if actual_weather.shape[1] < 1:
        raise ValueError(
            "actual_weather must contain at least one weather feature."
        )

    if not np.all(np.isfinite(actual_weather)):
        raise ValueError(
            "actual_weather contains NaN or infinite values."
        )

    if not np.isfinite(error_level) or error_level < 0:
        raise ValueError(
            "error_level must be finite and greater than or equal to 0."
        )

    if not np.isfinite(correlation) or not 0 <= correlation < 1:
        raise ValueError(
            "correlation must satisfy 0 <= correlation < 1."
        )

    if not np.isfinite(horizon_growth) or horizon_growth < 0:
        raise ValueError(
            "horizon_growth must be finite and greater than or equal to 0."
        )

    horizon, n_features = actual_weather.shape

    if error_level == 0:
        return actual_weather.copy()

    rng = np.random.default_rng(seed)

    # Horizon-dependent multiplier: 1.0 at the first hour and
    # 1.0 + horizon_growth at the final hour.
    if horizon > 1:
        normalized_horizon = (
            np.arange(horizon, dtype=np.float32) / (horizon - 1)
        )
    else:
        normalized_horizon = np.zeros(horizon, dtype=np.float32)

    horizon_scale = 1.0 + horizon_growth * normalized_horizon

    # Independent Gaussian innovations.
    innovations = rng.normal(
        loc=0.0,
        scale=1.0,
        size=(horizon, n_features),
    ).astype(np.float32)

    # AR(1) errors with unit marginal variance in expectation.
    correlated_errors = np.zeros(
        (horizon, n_features),
        dtype=np.float32,
    )
    correlated_errors[0] = innovations[0]

    innovation_scale = np.sqrt(1.0 - correlation**2)

    for t in range(1, horizon):
        correlated_errors[t] = (
            correlation * correlated_errors[t - 1]
            + innovation_scale * innovations[t]
        )

    # Convert the Celsius-based error scale to Fahrenheit differences.
    error_scale_f = error_level * FAHRENHEIT_PER_CELSIUS

    errors_f = (
        correlated_errors
        * error_scale_f
        * horizon_scale[:, None]
    )

    uncertain_weather = actual_weather + errors_f

    return uncertain_weather.astype(np.float32)


def calculate_weather_error(
    actual_weather: np.ndarray,
    uncertain_weather: np.ndarray,
) -> dict:
    """
    Calculate weather error statistics in Celsius.

    Input arrays are in Fahrenheit. Temperature differences are converted
    to Celsius by dividing by 1.8.
    """
    actual_weather = np.asarray(actual_weather, dtype=np.float32)
    uncertain_weather = np.asarray(uncertain_weather, dtype=np.float32)

    if actual_weather.shape != uncertain_weather.shape:
        raise ValueError(
            "actual_weather and uncertain_weather must have the same shape."
        )

    if not np.all(np.isfinite(actual_weather)):
        raise ValueError("actual_weather contains NaN or infinite values.")

    if not np.all(np.isfinite(uncertain_weather)):
        raise ValueError(
            "uncertain_weather contains NaN or infinite values."
        )

    # Convert Fahrenheit differences to Celsius differences.
    error_c = (
        uncertain_weather - actual_weather
    ) / FAHRENHEIT_PER_CELSIUS

    absolute_error_c = np.abs(error_c)

    return {
        "mae_celsius": float(np.mean(absolute_error_c)),
        "rmse_celsius": float(np.sqrt(np.mean(error_c**2))),
        "mean_error_celsius": float(np.mean(error_c)),
        "max_absolute_error_celsius": float(np.max(absolute_error_c)),
    }


if __name__ == "__main__":
    print("=" * 70)
    print("WEATHER UNCERTAINTY GENERATOR TEST")
    print("=" * 70)

    rng = np.random.default_rng(42)

    # Synthetic reference values; the generator treats them as Fahrenheit.
    actual = (
        20.0 + 5.0 * rng.random((24, 25))
    ).astype(np.float32)

    for level in (0.0, 0.5, 1.0, 2.0, 3.0):
        uncertain = generate_uncertain_weather(
            actual_weather=actual,
            error_level=level,
            seed=42,
        )

        stats = calculate_weather_error(actual, uncertain)

        print()
        print(f"Base error standard-deviation scale: {level:.1f} °C")
        print(f"MAE  : {stats['mae_celsius']:.4f} °C")
        print(f"RMSE : {stats['rmse_celsius']:.4f} °C")
        print(f"Mean : {stats['mean_error_celsius']:.4f} °C")
        print(
            f"Max absolute error: "
            f"{stats['max_absolute_error_celsius']:.4f} °C"
        )

    print()
    print("=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)