"""
============================================================
Build ARCE Dataset

Author : Supriya Rao
============================================================
"""

import librosa
import pandas as pd

from pathlib import Path

from config import DATASET_DIR

from arce.pipeline import ARCE
from arce.filter_clbm import CLBM
from arce.crcs import load_profile
from arce.save_cycles import save_cycles


# ============================================================
# INPUT DATASET
# ============================================================

INPUT_DIR = Path(
    r"C:\Users\supri\Desktop\obstructive_a\test"
)

OUTPUT_DIR = Path(
    r"datasets/arce_cycles/COPD"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# LOAD CLBM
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
# PROCESS ALL RECORDINGS
# ============================================================

manifest = []

wav_files = sorted(
    INPUT_DIR.rglob("*.wav")
)

print("=" * 60)
print("Building ARCE Dataset")
print("=" * 60)
print()

print("Recordings :", len(wav_files))
print()

for wav in wav_files:

    print("-" * 60)
    print(wav.name)

    try:

        cycles = pipeline.run(wav)

        audio, sr = librosa.load(
            wav,
            sr=16000,
            mono=True
        )

        df = save_cycles(

            audio=audio,

            sr=sr,

            cycles=cycles,

            output_dir=OUTPUT_DIR,

            recording_name=wav.stem,

            label="COPD"

        )

        manifest.append(df)

    except Exception as e:

        print("ERROR :", wav.name)

        print(e)

# ============================================================
# FINAL MANIFEST
# ============================================================

if len(manifest) > 0:

    manifest = pd.concat(
        manifest,
        ignore_index=True
    )

    manifest.to_csv(

        OUTPUT_DIR /
        "dataset_manifest.csv",

        index=False

    )

    print()

    print("=" * 60)
    print("Finished")
    print("=" * 60)

    print()

    print("Respiratory Cycles :", len(manifest))

    print(manifest.head())