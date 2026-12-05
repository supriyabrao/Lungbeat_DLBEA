
"""
============================================================
Normal Segmentation vs ARCE
LungBeat-DLBEA Framework
============================================================

Normal method: Fixed-window segmentation
Proposed method: Adaptive Respiratory Cycle Extraction

Both methods use the same resampled and preprocessed audio.
"""

import time
import re
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from config import TARGET_SAMPLE_RATE

from signal_processing import (
    bandpass_filter,
    normalize_audio,
    compute_envelope,
    smooth_envelope,
    detect_respiratory_peaks,
    is_valid_cycle,
)


# ============================================================
# DATASET PATHS
# ============================================================

DATASETS = {
    "Asthma_Detection_V2": Path(
        r"C:\Users\supri\Desktop\obstructive_a\1"
        r"\Asthma Detection Dataset Version 2"
    ),

    "RespiratoryDatabase_TR": Path(
        r"C:\Users\supri\Desktop\obstructive_a\2"
        r"\RespiratoryDatabase@TR"
    ),

    "ICBHI": Path(
        r"C:\Users\supri\Desktop\obstructive_a\3"
        r"\ICBHI_final_database\Respiratory_Sound_Database"
        r"\audio_and_txt_files"
    ),
}

OUTPUT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a"
    r"\normal_vs_arce_results"
)

WINDOW_SEC = 2.0
HOP_SEC = 1.0


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(audio_path):
    audio, sr = librosa.load(
        str(audio_path),
        sr=TARGET_SAMPLE_RATE,
        mono=True,
    )

    return audio.astype(np.float32), sr


# ============================================================
# COMMON PREPROCESSING
# ============================================================

def preprocess_audio(audio, sr):
    audio = bandpass_filter(audio, sr)
    audio = normalize_audio(audio)

    return np.asarray(audio, dtype=np.float32)


# ============================================================
# NORMAL FIXED-WINDOW SEGMENTATION
# ============================================================

def normal_segmentation(audio, sr):
    """
    Fixed 2-second windows with a 1-second hop.

    Windows are fixed-length where possible. A short recording
    is retained as one shorter segment. The final window is
    aligned to the recording end when necessary to preserve
    trailing audio.
    """

    window = int(WINDOW_SEC * sr)
    hop = int(HOP_SEC * sr)

    if window <= 0 or hop <= 0:
        raise ValueError("Invalid window or hop configuration.")

    n = len(audio)

    if n == 0:
        return []

    if n <= window:
        return [{
            "start": 0,
            "end": n,
            "score": None,
        }]

    starts = list(range(0, n - window + 1, hop))

    # Ensure the trailing portion is covered.
    final_start = n - window

    if starts[-1] + window < n:
        if final_start not in starts:
            starts.append(final_start)

    starts = sorted(set(starts))

    return [
        {
            "start": start,
            "end": min(start + window, n),
            "score": None,
        }
        for start in starts
    ]


# ============================================================
# ARCE RESPIRATORY ENVELOPE
# ============================================================

def respiratory_envelope(audio):
    envelope = compute_envelope(audio)
    envelope = smooth_envelope(envelope)

    return np.asarray(envelope)


# ============================================================
# ARCE PEAK AND VALLEY DETECTION
# ============================================================

def respiratory_peaks(envelope, sr):
    peaks, _ = detect_respiratory_peaks(envelope, sr)

    return np.asarray(peaks, dtype=int)


def detect_valleys(envelope, sr):
    valleys, _ = detect_respiratory_peaks(-envelope, sr)

    return np.asarray(valleys, dtype=int)


# ============================================================
# ARCE CYCLE ESTIMATION
# ============================================================

def estimate_cycles(peaks, valleys, sr):
    cycles = []
    valleys = np.sort(valleys)

    for peak in peaks:
        left_candidates = valleys[valleys < peak]
        right_candidates = valleys[valleys > peak]

        if len(left_candidates) == 0:
            continue

        if len(right_candidates) == 0:
            continue

        left = int(left_candidates[-1])
        right = int(right_candidates[0])

        duration = (right - left) / sr

        if is_valid_cycle(duration):
            cycles.append((left, right, int(peak)))

    # Remove exact duplicate boundaries.
    unique = {}
    for left, right, peak in cycles:
        unique[(left, right)] = (left, right, peak)

    return list(unique.values())


# ============================================================
# ARCE SEGMENTATION
# ============================================================

def arce_segmentation(audio, sr):
    envelope = respiratory_envelope(audio)

    peaks = respiratory_peaks(envelope, sr)
    valleys = detect_valleys(envelope, sr)

    cycles = estimate_cycles(peaks, valleys, sr)

    segments = []

    for left, right, peak in cycles:
        # Validate indices against the audio array.
        left = max(0, min(left, len(audio)))
        right = max(0, min(right, len(audio)))

        if right <= left:
            continue

        segments.append({
            "start": left,
            "end": right,
            "score": None,
            "peak": peak,
        })

    return segments, len(peaks), len(valleys)


# ============================================================
# SAVE SEGMENTS
# ============================================================

def save_segments(audio, sr, segments, output_dir, prefix):
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for index, segment in enumerate(segments, start=1):
        start = int(segment["start"])
        end = int(segment["end"])

        if not (0 <= start < end <= len(audio)):
            continue

        filename = f"{prefix}_segment_{index:05d}.wav"

        sf.write(
            str(output_dir / filename),
            audio[start:end],
            sr,
        )

        rows.append({
            "segment_id": index,
            "start_sample": start,
            "end_sample": end,
            "start_sec": start / sr,
            "end_sec": end / sr,
            "duration_sec": (end - start) / sr,
            "wav_file": filename,
        })

    return rows


# ============================================================
# PROCESS ONE RECORDING WITH BOTH METHODS
# ============================================================

def process_recording(dataset_name, dataset_root, wav_path):
    audio, sr = load_audio(wav_path)
    audio = preprocess_audio(audio, sr)

    recording_duration = len(audio) / sr

    # Use a relative path to avoid filename collisions.
    relative_path = wav_path.relative_to(dataset_root)

    safe_parts = [
        re.sub(r"[^A-Za-z0-9_.-]+", "_", part)
        for part in relative_path.with_suffix("").parts
    ]

    recording_id = "__".join(safe_parts)

    summary_rows = []
    segment_rows = []

    # --------------------------------------------------------
    # Method 1: Normal segmentation
    # --------------------------------------------------------

    start_time = time.perf_counter()

    normal_segments = normal_segmentation(audio, sr)

    normal_runtime = time.perf_counter() - start_time

    normal_dir = (
        OUTPUT_ROOT / dataset_name / "normal" / recording_id
    )

    normal_rows = save_segments(
        audio, sr, normal_segments, normal_dir, recording_id
    )

    segment_rows.extend([
        {
            "dataset": dataset_name,
            "recording": str(wav_path),
            "algorithm": "Normal_Fixed_Window",
            **row,
        }
        for row in normal_rows
    ])

    summary_rows.append({
        "dataset": dataset_name,
        "recording": str(wav_path),
        "algorithm": "Normal_Fixed_Window",
        "sample_rate": sr,
        "recording_duration_sec": recording_duration,
        "segment_count": len(normal_segments),
        "mean_segment_duration_sec": (
            np.mean([
                (s["end"] - s["start"]) / sr
                for s in normal_segments
            ]) if normal_segments else 0
        ),
        "runtime_sec": normal_runtime,
        "peaks_detected": np.nan,
        "valleys_detected": np.nan,
        "status": "success",
    })

    # --------------------------------------------------------
    # Method 2: ARCE
    # --------------------------------------------------------

    start_time = time.perf_counter()

    arce_segments, peak_count, valley_count = (
        arce_segmentation(audio, sr)
    )

    arce_runtime = time.perf_counter() - start_time

    arce_dir = (
        OUTPUT_ROOT / dataset_name / "arce" / recording_id
    )

    arce_rows = save_segments(
        audio, sr, arce_segments, arce_dir, recording_id
    )

    segment_rows.extend([
        {
            "dataset": dataset_name,
            "recording": str(wav_path),
            "algorithm": "ARCE",
            **row,
        }
        for row in arce_rows
    ])

    summary_rows.append({
        "dataset": dataset_name,
        "recording": str(wav_path),
        "algorithm": "ARCE",
        "sample_rate": sr,
        "recording_duration_sec": recording_duration,
        "segment_count": len(arce_segments),
        "mean_segment_duration_sec": (
            np.mean([
                (s["end"] - s["start"]) / sr
                for s in arce_segments
            ]) if arce_segments else 0
        ),
        "runtime_sec": arce_runtime,
        "peaks_detected": peak_count,
        "valleys_detected": valley_count,
        "status": "success",
    })

    print(
        f"{dataset_name} | {wav_path.name} | "
        f"Normal={len(normal_segments)} | "
        f"ARCE={len(arce_segments)}"
    )

    return summary_rows, segment_rows


# ============================================================
# RUN ALL DATASETS
# ============================================================

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    all_summary = []
    all_segments = []
    errors = []

    for dataset_name, dataset_root in DATASETS.items():
        print(f"\n{'=' * 60}")
        print(f"Dataset: {dataset_name}")
        print(f"Path: {dataset_root}")
        print(f"{'=' * 60}")

        if not dataset_root.exists():
            print("[MISSING DATASET PATH]")
            errors.append({
                "dataset": dataset_name,
                "recording": str(dataset_root),
                "error": "Dataset directory does not exist",
            })
            continue

        wav_files = sorted(
            p for p in dataset_root.rglob("*")
            if p.is_file() and p.suffix.lower() == ".wav"
        )

        print(f"WAV files found: {len(wav_files)}")

        for wav_path in wav_files:
            try:
                summary_rows, segment_rows = process_recording(
                    dataset_name, dataset_root, wav_path
                )

                all_summary.extend(summary_rows)
                all_segments.extend(segment_rows)

            except Exception as exc:
                print(f"[ERROR] {wav_path}: {exc}")

                errors.append({
                    "dataset": dataset_name,
                    "recording": str(wav_path),
                    "error": repr(exc),
                })

    # --------------------------------------------------------
    # Save detailed reports
    # --------------------------------------------------------

    summary_df = pd.DataFrame(all_summary)
    segments_df = pd.DataFrame(all_segments)
    errors_df = pd.DataFrame(errors)

    summary_df.to_csv(
        OUTPUT_ROOT / "recording_comparison.csv",
        index=False,
    )

    segments_df.to_csv(
        OUTPUT_ROOT / "segment_manifest.csv",
        index=False,
    )

    errors_df.to_csv(
        OUTPUT_ROOT / "processing_errors.csv",
        index=False,
    )

    # Dataset-wise aggregate report
    if not summary_df.empty:
        aggregate = (
            summary_df.groupby(["dataset", "algorithm"])
            .agg(
                recordings=("recording", "nunique"),
                total_segments=("segment_count", "sum"),
                mean_segments_per_recording=("segment_count", "mean"),
                mean_segment_duration_sec=(
                    "mean_segment_duration_sec", "mean"
                ),
                mean_runtime_sec=("runtime_sec", "mean"),
                total_runtime_sec=("runtime_sec", "sum"),
            )
            .reset_index()
        )

        aggregate.to_csv(
            OUTPUT_ROOT / "dataset_comparison.csv",
            index=False,
        )

        print("\nDATASET COMPARISON")
        print(aggregate.to_string(index=False))

    print("\nProcessing complete.")
    print(f"Output directory: {OUTPUT_ROOT}")
    print(f"Errors recorded: {len(errors)}")


if __name__ == "__main__":
    main()