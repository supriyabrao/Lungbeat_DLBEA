"""
============================================================
ARCE V5

Canonical Respiratory Profile Builder (CRP)

Creates the canonical respiratory statistics
from ICBHI respiratory cycles.

Author : Supriya Rao
============================================================
"""

import json
import pandas as pd

from pathlib import Path

from config import *

# ============================================================
# PATHS
# ============================================================

FEATURE_FILE = (
    DATASET_DIR
    / "canonical_features"
    / "canonical_features.csv"
)

OUTPUT_DIR = (
    DATASET_DIR
    / "canonical_profile"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "canonical_profile.json"
)

# ============================================================
# LOAD
# ============================================================

print("=" * 60)
print("Canonical Respiratory Profile")
print("=" * 60)

df = pd.read_csv(FEATURE_FILE)

print("\nTotal Respiratory Cycles :", len(df))

# Remove filename column
if "file" in df.columns:
    df = df.drop(columns=["file"])

# ============================================================
# BUILD PROFILE
# ============================================================

profile = {}

for feature in df.columns:

    profile[feature] = {

        "mean": float(df[feature].mean()),

        "std": float(df[feature].std()),

        "min": float(df[feature].min()),

        "q25": float(df[feature].quantile(0.25)),

        "median": float(df[feature].median()),

        "q75": float(df[feature].quantile(0.75)),

        "max": float(df[feature].max())

    }

# ============================================================
# SAVE
# ============================================================

with open(
    OUTPUT_FILE,
    "w"
) as f:

    json.dump(
        profile,
        f,
        indent=4
    )

print("\nProfile Saved")

print(OUTPUT_FILE)

print()

print("=" * 60)

print("\nExample\n")

for key in list(profile.keys())[:5]:

    print(key)

    print(profile[key])

    print()