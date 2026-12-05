"""
============================================================
ARCE V4

Build Canonical Beat Dataset

Author : Supriya Rao
============================================================
"""

import pandas as pd

from pathlib import Path

from sklearn.utils import shuffle

from config import *

# ============================================================
# FILES
# ============================================================

POSITIVE = (
    DATASET_DIR /
    "canonical_features" /
    "canonical_features.csv"
)

NEGATIVE = (
    DATASET_DIR /
    "hard_negative_features.csv"
)

OUTPUT = (
    DATASET_DIR /
    "beat_dataset.csv"
)

# ============================================================
# LOAD
# ============================================================

print("="*60)
print("Building Beat Dataset")
print("="*60)

positive = pd.read_csv(POSITIVE)

negative = pd.read_csv(NEGATIVE)

print()

print("Positive :", len(positive))
print("Negative :", len(negative))

# ============================================================
# LABELS
# ============================================================

positive["label"] = 1

negative["label"] = 0

# ============================================================
# BALANCE
# ============================================================

negative = negative.sample(

    n=len(positive),

    random_state=42

)

print()

print("Balanced Negative :", len(negative))

# ============================================================
# MERGE
# ============================================================

dataset = pd.concat(

    [

        positive,

        negative

    ],

    ignore_index=True

)

dataset = shuffle(

    dataset,

    random_state=42

)

dataset.to_csv(

    OUTPUT,

    index=False

)

print()

print("Dataset Saved")

print(OUTPUT)

print()

print("Total Samples :", len(dataset))

print()

print(dataset["label"].value_counts())

print()

print("="*60)