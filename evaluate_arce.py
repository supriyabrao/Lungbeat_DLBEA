"""
============================================================
ARCE Evaluation Framework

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
# PATHS
# ============================================================

RESP_DB = Path(
    r"C:\Users\supri\Desktop\obstructive_a\2\RespiratoryDatabase@TR"
)

RESULT_DIR = Path("results")

CYCLE_DIR = RESULT_DIR / "cycles"

SUMMARY_DIR = RESULT_DIR / "summary"

CYCLE_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD MODEL
# ============================================================

reference = pd.read_csv(
    DATASET_DIR /
    "canonical_features" /
    "canonical_features.csv"
)

feature_columns = list(
    reference.drop(columns=["file"]).columns
)

clbm = CLBM(
    DATASET_DIR /
    "canonical_model" /
    "clbm.pkl",
    feature_columns
)

profile = load_profile(
    DATASET_DIR /
    "canonical_profile" /
    "canonical_profile.json"
)

pipeline = ARCE(
    clbm,
    feature_columns,
    profile
)

# ============================================================
# PROCESS
# ============================================================

summary = []

wav_files = sorted(
    RESP_DB.rglob("*.wav")
)

print()
print("Total Recordings :", len(wav_files))
print()

for wav in wav_files:

    print("Processing :", wav.name)

    cycles = pipeline.run(wav)

    cycles.to_csv(
        CYCLE_DIR /
        f"{wav.stem}_cycles.csv",
        index=False
    )

    summary.append({

        "recording": wav.name,

        "cycles": len(cycles),

        "mean_crcs":
        cycles["crcs"].mean()
        if len(cycles) else 0

    })

summary = pd.DataFrame(summary)

summary.to_csv(
    SUMMARY_DIR /
    "summary.csv",
    index=False
)

print()
print("=" * 60)
print("Evaluation Finished")
print("=" * 60)

print(summary.head())