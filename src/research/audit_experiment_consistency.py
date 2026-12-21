from pathlib import Path
import numpy as np

ROOT = Path("dataset/processed/research_corrected")
SPLITS = ("train", "validation", "test")
EXPERIMENTS = {
    "E0": ROOT / "E0",
    "E1": ROOT / "E1",
    "E2": ROOT / "E2",
    "E3_U0": ROOT / "E3" / "U0",
    "E3_U0.5": ROOT / "E3" / "U0.5",
    "E3_U1": ROOT / "E3" / "U1",
    "E3_U2": ROOT / "E3" / "U2",
    "E3_U3": ROOT / "E3" / "U3",
}

def load(exp, split, filename):
    path = EXPERIMENTS[exp] / split / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return np.load(path, mmap_mode="r")

def same(a, b):
    return a.shape == b.shape and np.allclose(
        a, b, rtol=1e-6, atol=1e-7, equal_nan=True
    )

failed = False

print("=" * 70)
print("TARGET CONSISTENCY")
print("=" * 70)

for split in SPLITS:
    reference = load("E2", split, "y.npy")
    for exp in EXPERIMENTS:
        targets = load(exp, split, "y.npy")
        ok = same(reference, targets)
        print(f"{split:10} E2 vs {exp:8} targets: {'PASS' if ok else 'FAIL'}")
        if not ok:
            failed = True
            if reference.shape == targets.shape:
                print("  Maximum absolute difference:",
                      float(np.max(np.abs(reference - targets))))
            else:
                print("  Shapes:", reference.shape, targets.shape)

print("\n" + "=" * 70)
print("E3 WEATHER-INPUT CONSISTENCY")
print("=" * 70)

for split in SPLITS:
    e2_history = load("E2", split, "X_history.npy")
    e2_future = load("E2", split, "X_future.npy")
    e2_y = load("E2", split, "y.npy")

    print(f"\n{split.upper()}")

    # E2 and E3 should use identical historical features.
    for exp in ("E3_U0", "E3_U0.5", "E3_U1", "E3_U2", "E3_U3"):
        history = load(exp, split, "X_history.npy")
        ok = same(e2_history, history)
        print(f"  E2 vs {exp:8} historical inputs: "
              f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            failed = True

        targets = load(exp, split, "y.npy")
        ok = same(e2_y, targets)
        if not ok:
            failed = True

    # Compare future inputs. E2 has 38 future features:
    # 13 calendar features followed by 25 weather features.
    # E3 has the same feature layout.
    e2_weather = e2_future[..., 13:]

    for exp in ("E3_U0", "E3_U0.5", "E3_U1", "E3_U2", "E3_U3"):
        future = load(exp, split, "X_future.npy")

        if future.shape != e2_future.shape:
            print(f"  E2 vs {exp:8} future shape: FAIL "
                  f"{e2_future.shape} vs {future.shape}")
            failed = True
            continue

        calendar_ok = same(e2_future[..., :13], future[..., :13])
        weather = future[..., 13:]
        max_diff = float(np.max(np.abs(e2_weather - weather)))
        mean_diff = float(np.mean(np.abs(e2_weather - weather)))

        if exp == "E3_U0":
            weather_ok = same(e2_weather, weather)
        else:
            weather_ok = not same(e2_weather, weather)

        print(
            f"  {exp:8} calendar={'PASS' if calendar_ok else 'FAIL'}, "
            f"weather={'PASS' if weather_ok else 'FAIL'}, "
            f"mean_abs_weather_diff={mean_diff:.8f}, "
            f"max_abs_weather_diff={max_diff:.8f}"
        )

        if not calendar_ok or not weather_ok:
            failed = True

print("\n" + "=" * 70)
print("FINAL RESULT:", "FAILURES FOUND" if failed else "ALL CHECKS PASSED")
print("=" * 70)
