"""
============================================================
ARCE V2

Test Respiratory Cycle Extraction

Author : Supriya Rao
============================================================
"""

import librosa
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from config import *

from signal_processing import (
    preprocess_audio,
    compute_envelope,
    smooth_envelope,
    compute_activity_mask,
    extract_regions,
    merge_regions,
    validate_cycle
)

# ============================================================
# Choose Sample File
# ============================================================

DISEASE_NAME = "COPD"        # Change if needed
FILE_INDEX = 0               # First recording


# ============================================================
# Load Sample
# ============================================================

disease_folder = PROCESSED_AUDIO_DIR / DISEASE_NAME

wav_files = sorted(disease_folder.glob("*.wav"))

if len(wav_files) == 0:
    raise FileNotFoundError(
        f"No WAV files found in {disease_folder}"
    )

sample_file = wav_files[FILE_INDEX]

print("=" * 70)
print("Testing File")
print(sample_file)
print("=" * 70)


# ============================================================
# Load Audio
# ============================================================

audio, sr = librosa.load(
    sample_file,
    sr=TARGET_SAMPLE_RATE,
    mono=True
)

print(f"Duration : {len(audio)/sr:.2f} sec")
print(f"Sample Rate : {sr}")


# ============================================================
# Preprocessing
# ============================================================

audio = preprocess_audio(audio, sr)


# ============================================================
# Envelope
# ============================================================

envelope = compute_envelope(audio)

envelope = smooth_envelope(envelope)


# ============================================================
# Activity Detection
# ============================================================

threshold = (
    np.mean(envelope)
    +
    ACTIVITY_THRESHOLD_FACTOR * np.std(envelope)
)

activity_mask = compute_activity_mask(envelope)

regions = extract_regions(activity_mask)

regions = merge_regions(regions, sr)


print("\nDetected Regions :", len(regions))


# ============================================================
# Validate Regions
# ============================================================

valid_regions = []

print("\nRegion Analysis")
print("-" * 60)

for i, (start, end) in enumerate(regions):

    duration = (end - start) / sr
    energy = np.mean(audio[start:end] ** 2)

    print(
        f"Region {i+1}: "
        f"Duration={duration:.3f}s  "
        f"Energy={energy:.6f}"
    )

    if validate_cycle(audio, start, end, sr):

        valid_regions.append((start, end))

# ============================================================
# Plot
# ============================================================

time = np.arange(len(audio)) / sr

plt.figure(figsize=(18, 8))

# ------------------------------------------------------------

plt.subplot(2,1,1)

plt.plot(
    time,
    audio,
    linewidth=0.8
)

for start, end in valid_regions:

    plt.axvspan(
        start/sr,
        end/sr,
        color="green",
        alpha=0.30
    )

plt.title("Respiratory Signal")

plt.xlabel("Time (seconds)")

plt.ylabel("Amplitude")


# ------------------------------------------------------------

plt.subplot(2,1,2)

plt.plot(
    time,
    envelope,
    color="blue",
    label="Envelope"
)

plt.axhline(
    threshold,
    color="red",
    linestyle="--",
    label="Threshold"
)

for start, end in valid_regions:

    plt.axvspan(
        start/sr,
        end/sr,
        color="green",
        alpha=0.30
    )

plt.title("ARCE Activity Detection")

plt.xlabel("Time (seconds)")

plt.ylabel("Envelope")

plt.legend()

plt.tight_layout()

plt.show()

print("\nFinished.")