"""
============================================================
Respiratory Cycle (Lung Beat) Extraction

LungBeat-DLBEA Framework

Author : Supriya Rao
============================================================
"""

import os

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from pathlib import Path
from tqdm import tqdm

from config import *

from signal_processing import (
    bandpass_filter,
    normalize_audio,
    compute_envelope,
    smooth_envelope,
    detect_respiratory_peaks,
    is_valid_cycle
)
# ============================================================
# Output Folder
# ============================================================

LUNG_BEAT_DIR.mkdir(

    parents=True,

    exist_ok=True

)
# ============================================================
# Load Audio
# ============================================================

def load_audio(audio_path):

    audio, sample_rate = librosa.load(

        audio_path,

        sr=TARGET_SAMPLE_RATE,

        mono=True

    )

    return audio, sample_rate
# ============================================================
# Audio Preprocessing
# ============================================================

def preprocess_audio(audio, sample_rate):

    filtered = bandpass_filter(

        audio,

        sample_rate

    )

    normalized = normalize_audio(

        filtered

    )

    return normalized
# ============================================================
# Respiratory Envelope
# ============================================================

def get_respiratory_envelope(audio):

    envelope = compute_envelope(audio)

    envelope = smooth_envelope(envelope)

    return envelope
# ============================================================
# Respiratory Peak Detection
# ============================================================

def detect_cycles(envelope, sample_rate):

    peaks, properties = detect_respiratory_peaks(

        envelope,

        sample_rate

    )

    return peaks
# ============================================================
# Respiratory Cycle Boundary Detection
# ============================================================

def find_cycle_boundaries(

    envelope,

    peaks,

    sample_rate

):

    cycles = []

    for peak in peaks:

        # ------------------------------
        # Left Boundary
        # ------------------------------

        left = peak

        while left > 1:

            if envelope[left] <= envelope[left-1]:

                break

            left -= 1

        # ------------------------------
        # Right Boundary
        # ------------------------------

        right = peak

        while right < len(envelope)-2:

            if envelope[right] <= envelope[right+1]:

                break

            right += 1

        duration = (right-left)/sample_rate

        if is_valid_cycle(duration):

            cycles.append(

                (left,right)

            )

    return cycles
# ============================================================
# Test
# ============================================================

if __name__ == "__main__":

    print("="*60)

    print("Respiratory Cycle Extraction Module")

    print("="*60)