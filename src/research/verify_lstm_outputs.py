
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "research" / "lstm"
MODELS = ROOT / "models" / "research"

EXPERIMENTS = [
    "E0", "E1", "E2",
    "E3_U0", "E3_U0.5", "E3_U1", "E3_U2", "E3_U3"
]

def verify_experiment(name):
    folder = RESULTS / name
    model_path = MODELS / name / "best_model.keras"

    print(f"\n{'=' * 65}")
    print(f"Experiment: {name}")
    print("=" * 65)

    if not folder.exists():
        print(f"ERROR: Results folder missing: {folder}")
        return None

    # Check the trained model
    print("Model:", "FOUND" if model_path.is_file() else "MISSING")

    # Check and load required files
    required = ["metrics.json", "y_true.npy", "y_pred.npy"]
    missing = [f for f in required if not (folder / f).is_file()]

    if missing:
        print("Missing files:", ", ".join(missing))
        return None

    try:
        with open(folder / "metrics.json", "r", encoding="utf-8") as f:
            metrics = json.load(f)

        y_true = np.load(folder / "y_true.npy", allow_pickle=False)
        y_pred = np.load(folder / "y_pred.npy", allow_pickle=False)

        print("Metrics JSON: VALID")
        print("y_true shape:", y_true.shape)
        print("y_pred shape:", y_pred.shape)
        print("Actual values finite:", np.isfinite(y_true).all())
        print("Predictions finite:", np.isfinite(y_pred).all())
        print("Metrics top-level keys:", list(metrics.keys()))

        if y_true.shape != y_pred.shape:
            print("ERROR: Actual and predicted shapes differ.")
        elif y_true.ndim != 2 or y_true.shape[1] != 24:
            print("WARNING: Expected arrays shaped (samples, 24).")
        elif not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
            print("ERROR: NaN or infinite values found.")
        else:
            print("Array checks: PASSED")

        return {
            "name": name,
            "y_true": y_true,
            "y_pred": y_pred,
            "metrics": metrics,
        }

    except Exception as exc:
        print(f"ERROR reading experiment: {exc}")
        return None


def main():
    print("LSTM EXPERIMENT OUTPUT VERIFICATION")
    print("Project root:", ROOT)

    results = {}
    for name in EXPERIMENTS:
        result = verify_experiment(name)
        if result is not None:
            results[name] = result

    print(f"\n{'=' * 65}")
    print("CROSS-EXPERIMENT CHECKS")
    print("=" * 65)

    # All experiments should evaluate the same held-out targets.
    available = [
        name for name in ["E2", "E3_U0"]
        if name in results
    ]

    if len(available) == 2:
        a = results["E2"]
        b = results["E3_U0"]

        print(
            "E2 and E3_U0 actual targets identical:",
            np.array_equal(a["y_true"], b["y_true"])
        )
        print(
            "E2 and E3_U0 predictions identical:",
            np.array_equal(a["y_pred"], b["y_pred"])
        )

        if a["y_true"].shape == b["y_true"].shape:
            print(
                "Maximum target difference:",
                float(np.max(np.abs(a["y_true"] - b["y_true"])))
            )
            print(
                "Maximum prediction difference:",
                float(np.max(np.abs(a["y_pred"] - b["y_pred"])))
            )
    else:
        print("Cannot compare E2 with E3_U0: one or both are unavailable.")

    valid_shapes = {
        name: item["y_true"].shape
        for name, item in results.items()
    }
    print("\nActual-target shapes by experiment:")
    for name, shape in valid_shapes.items():
        print(f"  {name}: {shape}")

    print("\nVerification complete.")


if __name__ == "__main__":
    main()
