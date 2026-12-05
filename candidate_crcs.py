"""
============================================================
ARCE V5

Candidate CRCS Scoring

Author : Supriya Rao
============================================================
"""

import json
import math
import pandas as pd
from pathlib import Path

from config import *

# ============================================================
# PATHS
# ============================================================

PROFILE_FILE = DATASET_DIR / "canonical_profile" / "canonical_profile.json"

INPUT_FILE = Path("candidate_features.csv")

OUTPUT_FILE = Path("candidate_scores.csv")

# ============================================================
# LOAD
# ============================================================

print("=" * 60)
print("Candidate CRCS Scoring")
print("=" * 60)

with open(PROFILE_FILE, "r") as f:
    profile = json.load(f)

df = pd.read_csv(INPUT_FILE)

print("\nCandidates :", len(df))

# ============================================================
# FEATURE GROUPS
# ============================================================

TEMPORAL = [
    "duration",
    "rms",
    "energy",
    "peak",
    "crest_factor"
]

STATISTICAL = [
    "mean",
    "std",
    "zcr",
    "skewness",
    "kurtosis"
]

SPECTRAL = [
    "centroid",
    "bandwidth",
    "rolloff",
    "flatness",
    "contrast",
    "entropy"
]

CEPSTRAL = []

for i in range(1, 14):
    CEPSTRAL.append(f"mfcc_mean_{i}")
    CEPSTRAL.append(f"mfcc_std_{i}")

# ============================================================
# SIMILARITY
# ============================================================

def similarity(feature, value):

    if feature not in profile:
        return None

    if pd.isna(value):
        return None

    mean = profile[feature]["mean"]
    std = profile[feature]["std"]

    if std < 1e-8:
        return 100.0

    score = math.exp(
        -((value - mean) ** 2) /
        (2 * std * std)
    )

    return score * 100


# ============================================================
# GROUP SCORE
# ============================================================

def compute_group(row, group):

    scores = []

    for feature in group:

        if feature not in row.index:
            continue

        s = similarity(feature, row[feature])

        if s is not None:
            scores.append(s)

    if len(scores) == 0:
        return 0.0

    return sum(scores) / len(scores)


# ============================================================
# SCORE
# ============================================================

results = []

for _, row in df.iterrows():

    temporal = compute_group(row, TEMPORAL)

    statistical = compute_group(row, STATISTICAL)

    spectral = compute_group(row, SPECTRAL)

    cepstral = compute_group(row, CEPSTRAL)

    crcs = (
        0.25 * temporal +
        0.20 * statistical +
        0.25 * spectral +
        0.30 * cepstral
    )

    new_row = row.to_dict()

    new_row["temporal_score"] = round(temporal, 3)
    new_row["statistical_score"] = round(statistical, 3)
    new_row["spectral_score"] = round(spectral, 3)
    new_row["cepstral_score"] = round(cepstral, 3)
    new_row["crcs"] = round(crcs, 3)

    results.append(new_row)

# ============================================================
# SAVE
# ============================================================

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    by="crcs",
    ascending=False
)

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

print("\nSaved")

print(OUTPUT_FILE)

print("\nTop 10 Candidates\n")

print(
    result_df[
        [
            "candidate_id",
            "region_id",
            "start_time",
            "end_time",
            "crcs"
        ]
    ].head(10)
)

print("\nCRCS Statistics\n")

print(result_df["crcs"].describe())

print("\nDone.")

print("=" * 60)