"""
============================================================
DLBEA Master Dataset Builder

Author : Supriya Rao
============================================================
"""

from pathlib import Path
import pandas as pd

# ============================================================
# PATHS
# ============================================================

LOGMEL_ROOT = Path("datasets/logmel")

OUTPUT_CSV = Path("datasets/master_dataset.csv")

CLASSES = [
    "COPD",
    "Asthma",
    "Healthy"
]

# ============================================================
# BUILD MASTER DATASET
# ============================================================

rows = []

print("=" * 60)
print("DLBEA MASTER DATASET")
print("=" * 60)
print()

for label in CLASSES:

    folder = LOGMEL_ROOT / label

    files = sorted(folder.glob("*.npy"))

    print(label)
    print("Samples :", len(files))
    print()

    for file in files:

        rows.append({
            "feature_path": str(file.relative_to(LOGMEL_ROOT)),
            "label": label
        })

master = pd.DataFrame(rows)

master = master.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

OUTPUT_CSV.parent.mkdir(
    parents=True,
    exist_ok=True
)

master.to_csv(
    OUTPUT_CSV,
    index=False
)

print("=" * 60)
print("MASTER DATASET CREATED")
print("=" * 60)
print()

print(master["label"].value_counts())
print()

print("Total Samples :", len(master))
print()

print("Saved To")
print(OUTPUT_CSV)