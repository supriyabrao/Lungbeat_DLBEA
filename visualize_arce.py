"""
============================================================
ARCE V2

Respiratory Cycle Visualization

Author : Supriya Rao
============================================================
"""

import librosa
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

from config import *

from signal_processing import (
    preprocess_audio,
    compute_envelope,
    smooth_envelope,
    compute_activity_mask,
    extract_regions,
    merge_regions
)


# ============================================================
# Visualize One Recording
# ============================================================

def visualize_recording(audio_path):

    audio, sr = librosa.load(
        audio_path,
        sr=TARGET_SAMPLE_RATE,
        mono=True
    )

    audio = preprocess_audio(audio, sr)

    envelope = compute_envelope(audio)

    envelope = smooth_envelope(envelope)

    threshold = (
        np.mean(envelope)
        +
        ACTIVITY_THRESHOLD_FACTOR * np.std(envelope)
    )

    mask = compute_activity_mask(envelope)

    regions = extract_regions(mask)

    regions = merge_regions(
        regions,
        sr
    )

    time = np.arange(len(audio)) / sr

    plt.figure(figsize=(18,8))

    # -------------------------------------------------------
    # Waveform
    # -------------------------------------------------------

    plt.subplot(2,1,1)

    plt.plot(
        time,
        audio,
        linewidth=0.8
    )

    plt.title("Respiratory Signal")

    plt.xlabel("Time (seconds)")

    plt.ylabel("Amplitude")

    # -------------------------------------------------------
    # Envelope
    # -------------------------------------------------------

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
        label="Adaptive Threshold"
    )

    for start, end in regions:

        plt.axvspan(
            start/sr,
            end/sr,
            color="green",
            alpha=0.30
        )

    plt.title("Detected Respiratory Activity")

    plt.xlabel("Time (seconds)")

    plt.ylabel("Envelope")

    plt.legend()

    plt.tight_layout()

    plt.show()

    print("="*60)

    print("Detected Regions :", len(regions))

    for i, (start, end) in enumerate(regions):

        duration = (end-start)/sr

        print(
            f"Region {i+1}: "
            f"{start/sr:.2f}s "
            f"-> "
            f"{end/sr:.2f}s "
            f"({duration:.2f}s)"
        )

    print("="*60)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    disease_folder = next(PROCESSED_AUDIO_DIR.iterdir())

    sample_file = next(disease_folder.glob("*.wav"))

    print(sample_file)

    visualize_recording(sample_file)