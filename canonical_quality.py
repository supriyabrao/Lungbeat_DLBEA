"""
============================================================
ARCE Framework

Canonical Quality Assessment (CQA)

Author : Supriya Rao
============================================================
"""

import pandas as pd
import numpy as np

from pathlib import Path

from config import *

# ============================================================
# INPUT / OUTPUT
# ============================================================

PROFILE_CSV = (
    DATASET_DIR
    / "canonical_profile"
    / "canonical_profile.csv"
)

OUTPUT_DIR = (
    DATASET_DIR
    / "canonical_profile"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# FEATURES USED FOR QUALITY
# ============================================================

FEATURES = [

    "duration",

    "rms",

    "energy",

    "zcr",

    "centroid",

    "bandwidth",

    "rolloff"

]

# ============================================================
# COMPUTE QUALITY SCORE
# ============================================================

def compute_quality(df):

    means = {}

    stds = {}

    for feature in FEATURES:

        means[feature] = df[feature].mean()

        stds[feature] = df[feature].std()

    quality_scores = []

    for _, row in df.iterrows():

        total = 0

        for feature in FEATURES:

            z = abs(

                row[feature]

                -

                means[feature]

            ) / (

                stds[feature]

                +

                1e-8

            )

            total += z

        average_z = total / len(FEATURES)

        score = max(

            0,

            100 - average_z * 15

        )

        quality_scores.append(score)

    df["quality_score"] = quality_scores

    return df

# ============================================================
# SUMMARY
# ============================================================

def summarize(df):

    print("\n")

    print("=" * 60)

    print("Canonical Quality Statistics")

    print("=" * 60)

    print(df["quality_score"].describe())

    print()

    print("Excellent (>90):",

          (df["quality_score"] > 90).sum())

    print("Good (80-90):",

          ((df["quality_score"] >= 80) &
           (df["quality_score"] <= 90)).sum())

    print("Acceptable (60-80):",

          ((df["quality_score"] >= 60) &
           (df["quality_score"] < 80)).sum())

    print("Poor (<60):",

          (df["quality_score"] < 60).sum())

# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)

    print("Canonical Quality Assessment")

    print("=" * 60)

    df = pd.read_csv(PROFILE_CSV)

    df = compute_quality(df)

    output_csv = (

        OUTPUT_DIR

        / "canonical_profile_with_quality.csv"

    )

    df.to_csv(

        output_csv,

        index=False

    )

    summarize(df)

    print()

    print("Saved")

    print(output_csv)

    print()

if __name__ == "__main__":

    main()