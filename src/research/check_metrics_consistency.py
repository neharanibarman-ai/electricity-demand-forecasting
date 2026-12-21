
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "research" / "lstm"

EXPERIMENTS = [
    "E0", "E1", "E2", "E3_U0",
    "E3_U0.5", "E3_U1", "E3_U2", "E3_U3"
]

def calculate(y, p):
    y = y.astype(float).ravel()
    p = p.astype(float).ravel()
    e = y - p
    denom = np.abs(y) + np.abs(p)
    valid = denom > 1e-12
    nonzero = np.abs(y) > 1e-12

    return {
        "mae": np.mean(np.abs(e)),
        "rmse": np.sqrt(np.mean(e ** 2)),
        "mape": (
            np.mean(np.abs(e[nonzero] / y[nonzero])) * 100
            if nonzero.any() else np.nan
        ),
        "smape": (
            np.mean(2 * np.abs(e[valid]) / denom[valid]) * 100
            if valid.any() else 0.0
        ),
        "r2": (
            1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)
            if np.sum((y - y.mean()) ** 2) > 1e-12 else np.nan
        ),
    }

def normalize_key(key):
    return "".join(c for c in key.lower() if c.isalnum())

aliases = {
    "mae": {"mae"},
    "rmse": {"rmse"},
    "mape": {"mape", "mapepercent"},
    "smape": {"smape", "smapepercent"},
    "r2": {"r2", "r_squared", "r2score"},
}

for exp in EXPERIMENTS:
    folder = BASE / exp
    with open(folder / "metrics.json", encoding="utf-8") as f:
        saved = json.load(f)

    y = np.load(folder / "y_true.npy", allow_pickle=False)
    p = np.load(folder / "y_pred.npy", allow_pickle=False)
    computed = calculate(y, p)

    overall = saved.get("overall_metrics", {})
    normalized = {normalize_key(k): v for k, v in overall.items()}

    print(f"\n{exp}")
    print("-" * 65)

    for metric, value in computed.items():
        matching = [
            v for k, v in normalized.items()
            if k in {normalize_key(a) for a in aliases[metric]}
        ]

        if not matching:
            print(f"{metric:8} computed={value:.6f} | saved metric not found")
            continue

        stored = float(matching[0])
        delta = abs(stored - value)
        status = "MATCH" if np.isclose(
            stored, value, rtol=1e-4, atol=1e-5
        ) else "CHECK"

        print(
            f"{metric:8} computed={value:.6f} "
            f"saved={stored:.6f} delta={delta:.6g} [{status}]"
        )
