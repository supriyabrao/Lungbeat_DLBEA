"""
============================================================
ARCE Framework

Canonical Lung Beat Generator

Author : Supriya Rao
============================================================
"""

import librosa
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm

from config import *

# ============================================================
# INPUT
# ============================================================

CYCLE_DIR = DATASET_DIR / "canonical_lung_beats" / "icbhi"

OUTPUT_DIR = DATASET_DIR / "canonical_profile"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

records = []

# ============================================================
# FEATURE EXTRACTION
# ============================================================

def compute_features(audio, sr):

    duration = len(audio) / sr

    rms = np.sqrt(np.mean(audio ** 2))

    energy = np.sum(audio ** 2)

    zcr = np.mean(
        librosa.feature.zero_crossing_rate(audio)
    )

    centroid = np.mean(
        librosa.feature.spectral_centroid(
            y=audio,
            sr=sr
        )
    )

    bandwidth = np.mean(
        librosa.feature.spectral_bandwidth(
            y=audio,
            sr=sr
        )
    )

    rolloff = np.mean(
        librosa.feature.spectral_rolloff(
            y=audio,
            sr=sr
        )
    )

    return {

        "duration": duration,

        "rms": rms,

        "energy": energy,

        "zcr": zcr,

        "centroid": centroid,

        "bandwidth": bandwidth,

        "rolloff": rolloff

    }

# ============================================================
# PROCESS
# ============================================================

def process():

    wav_files = sorted(

        CYCLE_DIR.glob("*.wav")

    )

    print("="*60)

    print("Canonical Lung Beat Generator")

    print("="*60)

    print()

    print("Cycles :", len(wav_files))

    print()

    for wav in tqdm(wav_files):

        audio, sr = librosa.load(

            wav,

            sr=TARGET_SAMPLE_RATE,

            mono=True

        )

        feat = compute_features(

            audio,

            sr

        )

        feat["file"] = wav.name

        records.append(feat)

    df = pd.DataFrame(records)

    csv_path = OUTPUT_DIR / "canonical_profile.csv"

    df.to_csv(

        csv_path,

        index=False

    )

    print()

    print("Saved :", csv_path)

    print()

    print("="*60)

    print("Canonical Lung Beat Statistics")

    print("="*60)

    print()

    print(df.describe())

# ============================================================

if __name__ == "__main__":

    process()