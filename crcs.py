"""
============================================================
ARCE V5

Canonical Respiratory Cycle Score (CRCS)

Stage 1

Author : Supriya Rao
============================================================
"""

import json
import math

from config import *

# ============================================================
# LOAD PROFILE
# ============================================================

PROFILE_FILE = (
    DATASET_DIR
    / "canonical_profile"
    / "canonical_profile.json"
)

with open(PROFILE_FILE, "r") as f:
    profile = json.load(f)

# ============================================================
# FEATURE SCORE
# ============================================================

def feature_score(feature_name, value):

    mean = profile[feature_name]["mean"]
    std = profile[feature_name]["std"]

    if std < 1e-8:
        return 100.0

    similarity = math.exp(
        -((value - mean) ** 2) /
        (2 * (std ** 2))
    )

    return similarity * 100

# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("Canonical Respiratory Cycle Score")
    print("=" * 60)

    duration = 2.70

    score = feature_score(
        "duration",
        duration
    )

    print("\nDuration :", duration)

    print("Score :", round(score, 2))

    print("\n")

    duration = 7.50

    score = feature_score(
        "duration",
        duration
    )

    print("Duration :", duration)

    print("Score :", round(score, 2))