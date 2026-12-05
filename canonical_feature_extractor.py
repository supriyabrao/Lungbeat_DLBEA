
"""
============================================================
ARCE Framework

Canonical Feature Extractor

Author : Supriya Rao
============================================================
"""

import librosa
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm
from scipy.stats import skew
from scipy.stats import kurtosis

from config import *

# ============================================================
# PATHS
# ============================================================

CYCLE_DIR = DATASET_DIR / "canonical_lung_beats" / "icbhi"

OUTPUT_DIR = DATASET_DIR / "canonical_features"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

records = []
# ============================================================
# Spectral Entropy
# ============================================================

def spectral_entropy(audio):

    spectrum = np.abs(np.fft.rfft(audio))

    spectrum = spectrum + 1e-12

    spectrum = spectrum / np.sum(spectrum)

    entropy = -np.sum(
        spectrum * np.log2(spectrum)
    )

    return entropy
# ============================================================
# Feature Extraction
# ============================================================

def extract_features(audio, sr):

    features = {}

    # -----------------------------
    # Time Domain
    # -----------------------------

    features["duration"] = len(audio)/sr

    features["mean"] = np.mean(audio)

    features["std"] = np.std(audio)

    features["rms"] = np.sqrt(np.mean(audio**2))

    features["energy"] = np.sum(audio**2)

    features["peak"] = np.max(np.abs(audio))

    features["crest_factor"] = (

        features["peak"]

        /

        (features["rms"] + 1e-12)

    )

    features["zcr"] = np.mean(

        librosa.feature.zero_crossing_rate(audio)

    )

    features["skewness"] = skew(audio)

    features["kurtosis"] = kurtosis(audio)

    # -----------------------------
    # Frequency Domain
    # -----------------------------

    features["centroid"] = np.mean(

        librosa.feature.spectral_centroid(

            y=audio,

            sr=sr

        )

    )

    features["bandwidth"] = np.mean(

        librosa.feature.spectral_bandwidth(

            y=audio,

            sr=sr

        )

    )

    features["rolloff"] = np.mean(

        librosa.feature.spectral_rolloff(

            y=audio,

            sr=sr

        )

    )

    features["flatness"] = np.mean(

        librosa.feature.spectral_flatness(

            y=audio

        )

    )

    features["contrast"] = np.mean(

        librosa.feature.spectral_contrast(

            y=audio,

            sr=sr

        )

    )

    features["entropy"] = spectral_entropy(audio)

    # -----------------------------
    # MFCC
    # -----------------------------

    mfcc = librosa.feature.mfcc(

        y=audio,

        sr=sr,

        n_mfcc=13

    )

    for i in range(13):

        features[f"mfcc_mean_{i+1}"] = np.mean(mfcc[i])

        features[f"mfcc_std_{i+1}"] = np.std(mfcc[i])

    return features
# ============================================================
# Process Dataset
# ============================================================

def process():

    wav_files = sorted(

        CYCLE_DIR.glob("*.wav")

    )

    print("="*60)

    print("Canonical Feature Extraction")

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

        feat = extract_features(

            audio,

            sr

        )

        feat["file"] = wav.name

        records.append(feat)

    df = pd.DataFrame(records)

    csv_path = (

        OUTPUT_DIR

        /

        "canonical_features.csv"

    )

    df.to_csv(

        csv_path,

        index=False

    )

    print()

    print("Saved")

    print(csv_path)

    print()

    print(df.describe())
    # ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    process()