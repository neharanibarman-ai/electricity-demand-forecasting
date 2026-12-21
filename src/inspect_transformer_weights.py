import os
import zipfile
import tempfile
import h5py


# ============================================================
# PATH
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "models",
    "best_transformer.keras"
)


# ============================================================
# MAIN
# ============================================================

print("=" * 70)
print("TRANSFORMER WEIGHT STRUCTURE INSPECTION")
print("=" * 70)

print("\nCheckpoint:")
print(MODEL_PATH)


if not os.path.exists(MODEL_PATH):

    print("\nERROR: Checkpoint not found.")
    raise SystemExit(1)


# ============================================================
# EXTRACT WEIGHTS TEMPORARILY
# ============================================================

temp_dir = tempfile.mkdtemp(
    prefix="transformer_weights_"
)

print("\nTemporary extraction directory:")
print(temp_dir)


with zipfile.ZipFile(
    MODEL_PATH,
    "r"
) as z:

    z.extract(
        "model.weights.h5",
        temp_dir
    )


weights_path = os.path.join(
    temp_dir,
    "model.weights.h5"
)


# ============================================================
# OPEN HDF5
# ============================================================

print("\nWeights file:")
print(weights_path)

print("\n" + "=" * 70)
print("HDF5 STRUCTURE")
print("=" * 70)


def print_hdf5_structure(
    name,
    obj
):

    if isinstance(
        obj,
        h5py.Group
    ):

        print(
            f"\n[GROUP] {name}"
        )

    elif isinstance(
        obj,
        h5py.Dataset
    ):

        print(
            f"[DATASET] {name}"
        )

        print(
            f"          Shape : {obj.shape}"
        )

        print(
            f"          Dtype : {obj.dtype}"
        )


with h5py.File(
    weights_path,
    "r"
) as f:

    f.visititems(
        print_hdf5_structure
    )


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("WEIGHT SUMMARY")
print("=" * 70)


with h5py.File(
    weights_path,
    "r"
) as f:

    total_datasets = 0
    total_parameters = 0

    def count_datasets(
        name,
        obj
    ):

        nonlocal_values["datasets"] += (
            isinstance(
                obj,
                h5py.Dataset
            )
        )

        if isinstance(
            obj,
            h5py.Dataset
        ):

            nonlocal_values["parameters"] += (
                obj.size
            )


    nonlocal_values = {
        "datasets": 0,
        "parameters": 0
    }

    f.visititems(
        count_datasets
    )

    total_datasets = nonlocal_values[
        "datasets"
    ]

    total_parameters = nonlocal_values[
        "parameters"
    ]

    print(
        "\nNumber of weight datasets:",
        total_datasets
    )

    print(
        "Total stored parameters:",
        f"{total_parameters:,}"
    )


print("\n" + "=" * 70)
print("INSPECTION COMPLETED")
print("=" * 70)