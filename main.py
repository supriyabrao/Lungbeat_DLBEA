"""
============================================================
ARCE V6

Main Program

Author : Supriya Rao
============================================================
"""

from pathlib import Path
import pandas as pd

from config import DATASET_DIR

from arce.pipeline import ARCE
from arce.filter_clbm import CLBM
from arce.crcs import load_profile


# ============================================================
# INPUT RECORDING
# ============================================================

AUDIO = r"C:\Users\supri\Desktop\obstructive_a\2\RespiratoryDatabase@TR\H002_L1.wav"

# ============================================================
# LOAD FEATURE COLUMNS
# ============================================================

REFERENCE = pd.read_csv(
    DATASET_DIR /
    "canonical_features" /
    "canonical_features.csv"
)

FEATURE_COLUMNS = list(
    REFERENCE.drop(columns=["file"]).columns
)

# ============================================================
# LOAD CLBM
# ============================================================

MODEL = DATASET_DIR / "canonical_model" / "clbm.pkl"

clbm = CLBM(
    MODEL,
    FEATURE_COLUMNS
)

# ============================================================
# LOAD CANONICAL PROFILE
# ============================================================

PROFILE = load_profile(
    DATASET_DIR /
    "canonical_profile" /
    "canonical_profile.json"
)

# ============================================================
# CREATE PIPELINE
# ============================================================

pipeline = ARCE(
    clbm,
    FEATURE_COLUMNS,
    PROFILE
)

# ============================================================
# RUN PIPELINE
# ============================================================

cycles = pipeline.run(AUDIO)

print()
print("=" * 60)
print("FINAL RESPIRATORY CYCLES")
print("=" * 60)

print(cycles.head())