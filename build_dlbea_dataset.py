"""
============================================================
DLBEA Dataset Builder

Runs ARCE on an entire dataset and generates:
1. Respiratory Cycles
2. Log-Mel Features

Author : Supriya Rao
============================================================
"""

import argparse
import librosa
import pandas as pd

from pathlib import Path

from config import DATASET_DIR

from arce.pipeline import ARCE
from arce.filter_clbm import CLBM
from arce.crcs import load_profile
from arce.save_cycles import save_cycles

from dlbea.build_logmel_dataset import DatasetBuilder

# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--input",
    required=True,
    help="Folder containing WAV files"
)

parser.add_argument(
    "--class_name",
    required=True,
    help="COPD / Asthma / Healthy"
)

args = parser.parse_args()

INPUT_DIR = Path(args.input)
CLASS_NAME = args.class_name

# ============================================================
# OUTPUT FOLDERS
# ============================================================

CYCLE_DIR = Path("datasets/arce_cycles") / CLASS_NAME
LOGMEL_DIR = Path("datasets/logmel") / CLASS_NAME

CYCLE_DIR.mkdir(parents=True, exist_ok=True)
LOGMEL_DIR.mkdir(parents=True, exist_ok=True)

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

builder = DatasetBuilder()

# ============================================================
# FIND WAV FILES
# ============================================================

wav_files = sorted(INPUT_DIR.glob("*.wav"))

print("=" * 70)
print("DLBEA DATASET BUILDER")
print("=" * 70)

print()

print("Input Folder")
print(INPUT_DIR)

print()

print("Class :", CLASS_NAME)

print()

print("WAV Files Found :", len(wav_files))

print()

print("First 10 Files")

for wav in wav_files[:10]:
    print(wav.name)

print()

if len(wav_files) == 0:
    raise RuntimeError("No WAV files found.")

# ============================================================
# PROCESS RECORDINGS
# ============================================================

master_manifest = []

for index, wav in enumerate(wav_files, start=1):

    print("=" * 60)
    print(f"{index}/{len(wav_files)}")
    print(wav.name)

    try:

        cycles = pipeline.run(wav)

        if len(cycles) == 0:

            print("No respiratory cycles extracted")

            continue

        audio, sr = librosa.load(
            wav,
            sr=16000,
            mono=True
        )

        manifest = save_cycles(

            audio=audio,

            sr=sr,

            cycles=cycles,

            output_dir=CYCLE_DIR,

            recording_name=wav.stem,

            label=CLASS_NAME

        )

        master_manifest.append(manifest)

    except Exception as e:

        print("FAILED :", wav.name)
        print(e)

# ============================================================
# SAVE MASTER MANIFEST
# ============================================================

if len(master_manifest):

    master_manifest = pd.concat(
        master_manifest,
        ignore_index=True
    )

    master_manifest.to_csv(
        CYCLE_DIR /
        "dataset_manifest.csv",
        index=False
    )

# ============================================================
# BUILD LOG-MEL
# ============================================================

builder.build(

    input_dir=CYCLE_DIR,

    output_dir=LOGMEL_DIR,

    label=CLASS_NAME

)

print()

print("=" * 70)
print("DATASET BUILD COMPLETED")
print("=" * 70)

print()

print("Recordings Processed :", len(wav_files))

if len(master_manifest):
    print("Respiratory Cycles :", len(master_manifest))

print()

print("Cycles Folder")
print(CYCLE_DIR)

print()

print("LogMel Folder")
print(LOGMEL_DIR)

print("=" * 70)