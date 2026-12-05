"""
============================================================
Adaptive Respiratory Cycle Extraction (ARCE)

LungBeat-DLBEA Framework

Author : Supriya Rao
============================================================
"""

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
# ARCE Preprocessing
# ============================================================

def preprocess_audio(audio, sample_rate):

    audio = bandpass_filter(

        audio,

        sample_rate

    )

    audio = normalize_audio(

        audio

    )

    return audio
# ============================================================
# Respiratory Envelope
# ============================================================

def respiratory_envelope(audio):

    envelope = compute_envelope(audio)

    envelope = smooth_envelope(envelope)

    return envelope
# ============================================================
# Peak Detection
# ============================================================

def respiratory_peaks(envelope, sample_rate):

    peaks, properties = detect_respiratory_peaks(

        envelope,

        sample_rate

    )

    return peaks
# ============================================================
# Valley Detection
# ============================================================

def detect_valleys(envelope):

    valleys, _ = detect_respiratory_peaks(

        -envelope,

        TARGET_SAMPLE_RATE

    )

    return valleys
# ============================================================
# Respiratory Cycle Estimation
# ============================================================

def estimate_cycles(

    peaks,

    valleys
  
):

    cycles = []

    valleys = np.sort(valleys)

    for peak in peaks:

        left_candidates = valleys[valleys < peak]

        right_candidates = valleys[valleys > peak]

        if len(left_candidates) == 0:

            continue

        if len(right_candidates) == 0:

            continue

        left = left_candidates[-1]

        right = right_candidates[0]

        duration = (

            right-left

        ) / TARGET_SAMPLE_RATE

        if is_valid_cycle(duration):

            cycles.append(

                (

                    left,

                    right,

                    peak

                )

            )

    return cycles
# ============================================================
# Save Respiratory Cycle
# ============================================================

def save_cycle(

    audio,

    left,

    right,

    sample_rate,

    output_path

):

    cycle = audio[left:right]

    sf.write(

        output_path,

        cycle,

        sample_rate

    )
    # ============================================================
# Process One Recording
# ============================================================

def process_recording(

    audio_path,

    disease_name

):

    audio, sample_rate = load_audio(

        audio_path

    )

    audio = preprocess_audio(

        audio,

        sample_rate

    )

    envelope = respiratory_envelope(

        audio

    )

    peaks = respiratory_peaks(

        envelope,

        sample_rate

    )

    valleys = detect_valleys(

        envelope

    )
 
    cycles = estimate_cycles(

        peaks,

        valleys
           print("--------------------------------")
            print("File :", Path(audio_path).name)
            print("Peaks detected   :", len(peaks))
            print("Valleys detected :", len(valleys))
            print("Cycles estimated :", len(cycles))
            print("--------------------------------")

    )

    disease_folder = LUNG_BEAT_DIR / disease_name

    disease_folder.mkdir(

        parents=True,

        exist_ok=True

    )

    metadata = []

    for index, (left, right, peak) in enumerate(cycles):

        filename = (

            Path(audio_path).stem

            + f"_beat_{index:04d}.wav"

        )

        output_path = disease_folder / filename

        save_cycle(

            audio,

            left,

            right,

            sample_rate,

            output_path

        )

        metadata.append({

            "disease": disease_name,

            "original_file": Path(audio_path).name,

            "beat_file": filename,

            "start_sample": left,

            "end_sample": right,

            "duration_sec":

                (right-left)/sample_rate

        })

    return metadata
# ============================================================
# Process Complete Dataset
# ============================================================

def process_dataset():

    metadata = []

    diseases = [

        folder

        for folder in PROCESSED_AUDIO_DIR.iterdir()

        if folder.is_dir()

    ]

    for disease_folder in diseases:

        print(f"\nProcessing {disease_folder.name}")

        wav_files = list(

            disease_folder.glob("*.wav")

        )

        for wav_file in tqdm(wav_files):

            metadata.extend(

                process_recording(

                    wav_file,

                    disease_folder.name

                )

            )

    manifest = pd.DataFrame(metadata)

    manifest.to_csv(

        MANIFEST_DIR /

        "beat_manifest.csv",

        index=False

    )

    print("\nBeat extraction completed.")

    print(

        "Total Beats :", len(manifest)

    )
    # ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    print("="*60)

    print("ARCE")

    print("Adaptive Respiratory Cycle Extraction")

    print("="*60)

    process_dataset()

    print("\nFinished.")