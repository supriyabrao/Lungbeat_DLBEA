"""
============================================================
ARCE Framework

CLBM Validation

Author : Supriya Rao
============================================================
"""

import shutil
import pandas as pd

from pathlib import Path

from config import *

# ============================================================
# PATHS
# ============================================================

FEATURE_FILE = (
    DATASET_DIR
    / "canonical_model"
    / "canonical_features_scored.csv"
)

SOURCE_DIR = (
    DATASET_DIR
    / "canonical_lung_beats"
    / "icbhi"
)

OUTPUT_DIR = (
    DATASET_DIR
    / "clbm_validation"
)

NORMAL_DIR = OUTPUT_DIR / "canonical_beats"

OUTLIER_DIR = OUTPUT_DIR / "outlier_beats"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
NORMAL_DIR.mkdir(exist_ok=True)
OUTLIER_DIR.mkdir(exist_ok=True)

# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(FEATURE_FILE)

print("="*60)
print("CLBM Validation")
print("="*60)

print()

print("Total Beats :", len(df))

# ============================================================
# SPLIT
# ============================================================

normal = df[df["prediction"] == 1]

outlier = df[df["prediction"] == -1]

print()

print("Canonical Beats :", len(normal))
print("Outlier Beats   :", len(outlier))

# ============================================================
# COPY FILES
# ============================================================

print("\nCopying files...")

for f in normal["file"]:

    src = SOURCE_DIR / f

    if src.exists():

        shutil.copy(src, NORMAL_DIR / f)

for f in outlier["file"]:

    src = SOURCE_DIR / f

    if src.exists():

        shutil.copy(src, OUTLIER_DIR / f)

# ============================================================
# SAVE REPORTS
# ============================================================

normal.to_csv(

    OUTPUT_DIR / "canonical_beats.csv",

    index=False

)

outlier.to_csv(

    OUTPUT_DIR / "outlier_beats.csv",

    index=False

)

print()

print("Validation Completed")

print()

print("Canonical Folder")
print(NORMAL_DIR)

print()

print("Outlier Folder")
print(OUTLIER_DIR)

print()

print("="*60)

print("\nCanonical Beat Statistics\n")

print(

    normal[

        [

            "duration",

            "rms",

            "energy",

            "centroid",

            "bandwidth"

        ]

    ].describe()

)

print("\nOutlier Beat Statistics\n")

print(

    outlier[

        [

            "duration",

            "rms",

            "energy",

            "centroid",

            "bandwidth"

        ]

    ].describe()

)