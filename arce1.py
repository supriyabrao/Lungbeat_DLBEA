"""
============================================================
ARCE V3

Stage 2
Adaptive Respiratory Cycle Extraction using CLBM

Author : Supriya Rao
============================================================
"""

import os
import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from tqdm import tqdm
from pathlib import Path
from scipy.stats import skew, kurtosis

# ============================================================
# PATHS
# ============================================================

RESPIRATORY_DB = Path(
    r"C:\Users\supri\Desktop\obstructive_a\2\RespiratoryDatabase@TR"
)

OUTPUT_DIR = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\datasets\arce_candidates"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_FILE = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\datasets\canonical_model\clbm.pkl"
)

FEATURE_FILE = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\datasets\canonical_features\canonical_features.csv"
)

TARGET_SR = 16000

WINDOW_SIZES = [
    1.5,
    2.0,
    2.5,
    3.0,
    3.5
]

STRIDE = 0.5

# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading CLBM...")

model = joblib.load(MODEL_FILE)

reference = pd.read_csv(FEATURE_FILE)

FEATURE_COLUMNS = list(
    reference.drop(columns=["file"]).columns
)

print("Model Loaded Successfully")

# ============================================================
# Spectral Entropy
# ============================================================

def spectral_entropy(audio):

    spectrum = np.abs(np.fft.rfft(audio))

    spectrum += 1e-12

    spectrum /= np.sum(spectrum)

    return -np.sum(
        spectrum * np.log2(spectrum)
    )

# ============================================================
# Feature Extraction
# ============================================================

def extract_features(audio, sr):

    feat = {}

    feat["duration"] = len(audio) / sr
    feat["mean"] = np.mean(audio)
    feat["std"] = np.std(audio)
    feat["rms"] = np.sqrt(np.mean(audio ** 2))
    feat["energy"] = np.sum(audio ** 2)
    feat["peak"] = np.max(np.abs(audio))

    feat["crest_factor"] = (
        feat["peak"] /
        (feat["rms"] + 1e-12)
    )

    feat["zcr"] = np.mean(
        librosa.feature.zero_crossing_rate(audio)
    )

    feat["skewness"] = skew(audio)
    feat["kurtosis"] = kurtosis(audio)

    feat["centroid"] = np.mean(
        librosa.feature.spectral_centroid(
            y=audio,
            sr=sr
        )
    )

    feat["bandwidth"] = np.mean(
        librosa.feature.spectral_bandwidth(
            y=audio,
            sr=sr
        )
    )

    feat["rolloff"] = np.mean(
        librosa.feature.spectral_rolloff(
            y=audio,
            sr=sr
        )
    )

    feat["flatness"] = np.mean(
        librosa.feature.spectral_flatness(
            y=audio
        )
    )

    feat["contrast"] = np.mean(
        librosa.feature.spectral_contrast(
            y=audio,
            sr=sr
        )
    )

    feat["entropy"] = spectral_entropy(audio)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )

    for i in range(13):

        feat[f"mfcc_mean_{i+1}"] = np.mean(mfcc[i])
        feat[f"mfcc_std_{i+1}"] = np.std(mfcc[i])

    return feat

# ============================================================
# Candidate Generator
# ============================================================

def generate_candidates(audio, sr):

    candidates = []

    duration = len(audio) / sr

    for window in WINDOW_SIZES:

        start = 0.0

        while start + window <= duration:

            candidates.append(
                (
                    start,
                    start + window,
                    window
                )
            )

            start += STRIDE

    return candidates

# ============================================================
# MAIN
# ============================================================

wav_files = sorted(
    RESPIRATORY_DB.rglob("*.wav")
)

print("\n================================================")
print("ARCE Stage 2")
print("================================================")

print("\nRecordings Found :", len(wav_files))

wav = wav_files[0]

print("\nProcessing :", wav.name)

audio, sr = librosa.load(
    wav,
    sr=TARGET_SR,
    mono=True
)

candidates = generate_candidates(
    audio,
    sr
)

print("Candidates :", len(candidates))

save_folder = OUTPUT_DIR / wav.stem

save_folder.mkdir(
    exist_ok=True
)

records = []

accepted = 0

for idx, (start, end, window) in enumerate(tqdm(candidates)):

    s = int(start * sr)
    e = int(end * sr)

    beat = audio[s:e]

    features = extract_features(
        beat,
        sr
    )

    X = pd.DataFrame([features])

    X = X[FEATURE_COLUMNS]

    prediction = model.predict(X)[0]

    score = model.decision_function(X)[0]

    if prediction == 1:

        accepted += 1

        sf.write(
            save_folder / f"candidate_{idx:04d}.wav",
            beat,
            sr
        )

    records.append({

        "candidate": idx,

        "start": start,

        "end": end,

        "window": window,

        "prediction": prediction,

        "score": score

    })

manifest = pd.DataFrame(records)

manifest.to_csv(

    save_folder / "candidate_manifest.csv",

    index=False

)

print("\n================================================")

print("Total Candidates :", len(records))
print("Accepted :", accepted)
print("Rejected :", len(records)-accepted)

print("\nSaved To")
print(save_folder)

print("\nFinished")