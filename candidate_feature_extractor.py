"""
============================================================
ARCE V5

Candidate Feature Extractor

Reads candidate_manifest.csv
Extracts 42 features for every candidate
using the ORIGINAL recording.

Author : Supriya Rao
============================================================
"""

import librosa
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import skew, kurtosis
from tqdm import tqdm

from config import *

# ============================================================
# INPUTS
# ============================================================

INPUT_RECORDING = Path(
    r"C:\Users\supri\Desktop\obstructive_a\2\RespiratoryDatabase@TR\H002_L1.wav"
)

MANIFEST = Path("candidate_manifest.csv")

OUTPUT = Path("candidate_features.csv")

TARGET_SR = 16000

# ============================================================
# LOAD RECORDING
# ============================================================

print("=" * 60)
print("Candidate Feature Extractor")
print("=" * 60)

audio, sr = librosa.load(
    INPUT_RECORDING,
    sr=TARGET_SR,
    mono=True
)

manifest = pd.read_csv(MANIFEST)

print()

print("Candidates :", len(manifest))

# ============================================================
# FEATURE FUNCTIONS
# ============================================================

def spectral_entropy(signal):

    spectrum = np.abs(np.fft.rfft(signal))

    spectrum += 1e-12

    spectrum /= np.sum(spectrum)

    return -np.sum(
        spectrum * np.log2(spectrum)
    )

# ------------------------------------------------------------

def extract_features(signal, sr):

    feat = {}

    feat["duration"] = len(signal)/sr

    feat["mean"] = np.mean(signal)

    feat["std"] = np.std(signal)

    feat["rms"] = np.sqrt(np.mean(signal**2))

    feat["energy"] = np.sum(signal**2)

    feat["peak"] = np.max(np.abs(signal))

    feat["crest_factor"] = (
        feat["peak"] /
        (feat["rms"] + 1e-12)
    )

    feat["zcr"] = np.mean(
        librosa.feature.zero_crossing_rate(signal)
    )

    feat["skewness"] = skew(signal)

    feat["kurtosis"] = kurtosis(signal)

    feat["centroid"] = np.mean(
        librosa.feature.spectral_centroid(
            y=signal,
            sr=sr
        )
    )

    feat["bandwidth"] = np.mean(
        librosa.feature.spectral_bandwidth(
            y=signal,
            sr=sr
        )
    )

    feat["rolloff"] = np.mean(
        librosa.feature.spectral_rolloff(
            y=signal,
            sr=sr
        )
    )

    feat["flatness"] = np.mean(
        librosa.feature.spectral_flatness(
            y=signal
        )
    )

    feat["contrast"] = np.mean(
        librosa.feature.spectral_contrast(
            y=signal,
            sr=sr
        )
    )

    feat["entropy"] = spectral_entropy(signal)

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=13
    )

    for i in range(13):

        feat[f"mfcc_mean_{i+1}"] = np.mean(mfcc[i])

        feat[f"mfcc_std_{i+1}"] = np.std(mfcc[i])

    return feat

# ============================================================
# PROCESS CANDIDATES
# ============================================================

records = []

for _, row in tqdm(manifest.iterrows(),
                   total=len(manifest)):

    start = int(row.start_time * sr)

    end = int(row.end_time * sr)

    segment = audio[start:end]

    features = extract_features(
        segment,
        sr
    )

    features["candidate_id"] = row.candidate_id

    features["region_id"] = row.region_id

    features["start_time"] = row.start_time

    features["end_time"] = row.end_time

    records.append(features)

# ============================================================
# SAVE
# ============================================================

df = pd.DataFrame(records)

cols = [

    "candidate_id",

    "region_id",

    "start_time",

    "end_time"

] + [

    c for c in df.columns

    if c not in [

        "candidate_id",

        "region_id",

        "start_time",

        "end_time"

    ]
]

df = df[cols]

df.to_csv(

    OUTPUT,

    index=False

)

print()

print("Saved")

print(OUTPUT)

print()

print(df.head())

print()

print("=" * 60)