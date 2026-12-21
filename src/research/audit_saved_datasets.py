import json
from pathlib import Path

import numpy as np

PROJECT = Path.cwd()
ROOTS = [
    PROJECT / "dataset" / "processed" / "research_corrected",
    PROJECT / "dataset" / "processed" / "research_e3_fixed",
]

SPLITS = {
    "train": 42111,
    "validation": 9042,
    "test": 9042,
}

EXPECTED_FEATURES = {
    "E0": (22, 13),
    "E1": (47, 13),
    "E2": (47, 38),
    "E3": (47, 38),
}


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def finite_in_chunks(array, chunk_size=128):
    for start in range(0, array.shape[0], chunk_size):
        if not np.isfinite(array[start:start + chunk_size]).all():
            return False
    return True


def arrays_equal_in_chunks(a, b, chunk_size=128):
    if a.shape != b.shape:
        return False

    for start in range(0, a.shape[0], chunk_size):
        if not np.allclose(
            a[start:start + chunk_size],
            b[start:start + chunk_size],
            rtol=0,
            atol=1e-7,
            equal_nan=False,
        ):
            return False

    return True


def read_array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def get_experiments(root):
    experiments = {}

    for name in ("E0", "E1", "E2"):
        path = root / name
        if path.is_dir():
            experiments[name] = path

    e3 = root / "E3"
    if e3.is_dir():
        for level in ("U0", "U0.5", "U1", "U2", "U3"):
            path = e3 / level
            if path.is_dir():
                experiments[f"E3_{level}"] = path

    return experiments


def audit_experiment(name, path):
    base_name = "E3" if name.startswith("E3_") else name
    history_features, future_features = EXPECTED_FEATURES[base_name]
    ok = True

    print(f"\n  {name}")

    for split, expected_n in SPLITS.items():
        folder = path / split
        try:
            xh = read_array(folder / "X_history.npy")
            xf = read_array(folder / "X_future.npy")
            y = read_array(folder / "y.npy")
            origins = load_json(folder / "forecast_origins.json")
            starts = load_json(folder / "target_start_times.json")
            ends = load_json(folder / "target_end_times.json")
        except Exception as exc:
            print(f"    FAIL {split}: cannot load files: {exc}")
            ok = False
            continue

        expected_shapes = (
            (expected_n, 168, history_features),
            (expected_n, 24, future_features),
            (expected_n, 24),
        )
        actual_shapes = (xh.shape, xf.shape, y.shape)

        shapes_ok = actual_shapes == expected_shapes
        finite_ok = all(
            finite_in_chunks(a) for a in (xh, xf, y)
        )

        timestamps_ok = (
            len(origins) == expected_n
            and len(starts) == expected_n
            and len(ends) == expected_n
        )

        chronology_ok = False
        if timestamps_ok:
            start_dates = np.asarray(starts, dtype="datetime64[ns]")
            end_dates = np.asarray(ends, dtype="datetime64[ns]")

            chronology_ok = (
                np.all(start_dates <= end_dates)
                and np.all(start_dates[1:] > start_dates[:-1])
                and np.all(end_dates[1:] > end_dates[:-1])
            )

        split_ok = shapes_ok and finite_ok and timestamps_ok and chronology_ok
        ok &= split_ok

        print(
            f"    {split:10} {'PASS' if split_ok else 'FAIL'} | "
            f"shapes={shapes_ok}, finite={finite_ok}, "
            f"timestamp_counts={timestamps_ok}, "
            f"chronology={chronology_ok}"
        )

    # Verify chronological separation using target windows.
    try:
        train_end = np.asarray(
            load_json(path / "train" / "target_end_times.json"),
            dtype="datetime64[ns]",
        )
        val_start = np.asarray(
            load_json(path / "validation" / "target_start_times.json"),
            dtype="datetime64[ns]",
        )
        val_end = np.asarray(
            load_json(path / "validation" / "target_end_times.json"),
            dtype="datetime64[ns]",
        )
        test_start = np.asarray(
            load_json(path / "test" / "target_start_times.json"),
            dtype="datetime64[ns]",
        )

        boundaries_ok = (
            train_end.max() < val_start.min()
            and val_end.max() < test_start.min()
        )
        print(f"    Split target boundaries: {'PASS' if boundaries_ok else 'FAIL'}")
        ok &= boundaries_ok
    except Exception as exc:
        print(f"    Split target boundaries: NOT CHECKED ({exc})")
        ok = False

    return ok


def compare_experiments(reference_name, reference_path, other_name, other_path):
    result = True

    for split in SPLITS:
        for filename in (
            "forecast_origins.json",
            "target_start_times.json",
            "target_end_times.json",
        ):
            a = load_json(reference_path / split / filename)
            b = load_json(other_path / split / filename)
            same = a == b
            if not same:
                print(f"    MISMATCH: {other_name} {split}/{filename}")
                result = False

        for filename in ("X_history.npy", "X_future.npy", "y.npy"):
            a = read_array(reference_path / split / filename)
            b = read_array(other_path / split / filename)
            same = arrays_equal_in_chunks(a, b)
            if not same:
                print(f"    MISMATCH: {other_name} {split}/{filename}")
                result = False

    print(
        f"  Compare {reference_name} vs {other_name}: "
        f"{'IDENTICAL' if result else 'DIFFERENCES FOUND'}"
    )
    return result


def main():
    all_results = {}

    for root in ROOTS:
        if not root.is_dir():
            print(f"\nSkipping missing directory: {root}")
            continue

        print(f"\n{'=' * 70}\nAUDITING: {root}\n{'=' * 70}")
        experiments = get_experiments(root)

        for name, path in experiments.items():
            all_results[(str(root), name)] = audit_experiment(name, path)

        # E2 and E3_U0 should have identical inputs and targets
        # if they were built with the same data/configuration.
        if "E2" in experiments and "E3_U0" in experiments:
            compare_experiments(
                "E2", experiments["E2"],
                "E3_U0", experiments["E3_U0"],
            )

    print(f"\n{'=' * 70}\nFINAL SUMMARY\n{'=' * 70}")
    for (root, name), passed in all_results.items():
        print(f"{'PASS' if passed else 'CHECK'} | {Path(root).name} | {name}")

    if all(all_results.values()) and all_results:
        print("\nAll structural checks passed.")
    else:
        print("\nSome checks failed or need investigation. No files were changed.")


if __name__ == "__main__":
    main()
