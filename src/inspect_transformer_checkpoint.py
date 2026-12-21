import os
import zipfile


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "models",
    "best_transformer.keras"
)


print("=" * 70)
print("TRANSFORMER CHECKPOINT INSPECTION")
print("=" * 70)

print("\nCheckpoint:")
print(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    print("\nERROR: Checkpoint does not exist.")
    raise SystemExit(1)

file_size = os.path.getsize(MODEL_PATH)

print(
    f"\nFile size: {file_size / (1024 * 1024):.2f} MB"
)

print("\nOpening .keras archive...")

with zipfile.ZipFile(MODEL_PATH, "r") as z:

    files = z.namelist()

    print("\nFiles inside checkpoint:")
    print("-" * 70)

    for name in files:
        info = z.getinfo(name)

        print(
            f"{name:<45} "
            f"{info.file_size:,} bytes"
        )

    print("\n" + "=" * 70)
    print("CHECKPOINT STRUCTURE")
    print("=" * 70)

    print("\nTotal files:", len(files))

    for name in files:

        if (
            name.endswith(".weights.h5")
            or name.endswith(".h5")
            or "metadata" in name
            or "config" in name
        ):

            print(
                "\nFOUND:",
                name
            )

print("\n" + "=" * 70)
print("INSPECTION COMPLETED")
print("=" * 70)