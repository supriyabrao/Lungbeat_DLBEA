"""
============================================================
Normal Segmentation vs ARCE V2 — Diagnostic Run
LungBeat-DLBEA Framework
Author: Supriya Rao
============================================================

Normal method:
    Fixed 2-second windows with 1-second hop.

ARCE method:
    Hilbert envelope -> smoothing -> activity threshold -> regions
    -> merge nearby regions -> duration/energy validation.

This script processes the three configured datasets and writes:
    recording_comparison.csv
    segment_manifest.csv
    processing_errors.csv\n    arce_candidate_diagnostics.csv
    dataset_comparison.csv

NOTE:
    ARCE currently extracts envelope-activity regions. This script
    does not claim that every region is a physiologically complete
    inspiration-expiration cycle; that requires validation against
    annotations or expert review.
"""

import re
import time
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
    compute_activity_mask,
    extract_regions,
    merge_regions,
    validate_cycle_detailed,
    cycle_energy,
    cycle_rms,
    cycle_duration,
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
# AUDIO LOADING AND COMMON PREPROCESSING
# ============================================================

def load_audio(audio_path):
    """Load mono audio resampled to TARGET_SAMPLE_RATE."""
    audio, sr = librosa.load(
        str(audio_path),
        sr=TARGET_SAMPLE_RATE,
        mono=True,
    )
    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("Audio file is empty.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains NaN or infinite values.")

    return audio, int(sr)


def preprocess_audio(audio, sr):
    """Apply the same band-pass filtering and normalization to both methods."""
    audio = bandpass_filter(audio, sr)
    audio = normalize_audio(audio)
    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("Audio is empty after preprocessing.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Preprocessed audio contains invalid values.")

    return audio


# ============================================================
# NORMAL FIXED-WINDOW SEGMENTATION
# ============================================================

def normal_segmentation(audio, sr):
    """
    Fixed windows with a 1-second hop.
    A short recording becomes one shorter segment.
    The last full window is aligned to the recording end if needed.
    """
    window = int(round(WINDOW_SEC * sr))
    hop = int(round(HOP_SEC * sr))

    if window <= 0 or hop <= 0:
        raise ValueError("Invalid fixed-window configuration.")

    n = len(audio)
    if n == 0:
        return []
    if n <= window:
        return [{"start": 0, "end": n, "score": None}]

    starts = list(range(0, n - window + 1, hop))
    final_start = n - window

    if starts[-1] + window < n and final_start not in starts:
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
# ARCE ENVELOPE AND SEGMENTATION
# ============================================================

def respiratory_envelope(audio):
    """Compute and smooth the Hilbert envelope."""
    envelope = np.asarray(compute_envelope(audio), dtype=np.float64)
    smoothed = np.asarray(smooth_envelope(envelope), dtype=np.float64)

    if smoothed.shape != envelope.shape:
        raise ValueError("Smoothed envelope length does not match audio.")

    return smoothed


def arce_segmentation(audio, sr, dataset_name, recording_path):
    """
    Detect activity regions, merge candidates, and record the exact
    validation outcome for every merged candidate.

    Returns:
        accepted_segments, initial_region_count, merged_region_count,
        candidate_diagnostic_rows
    """
    envelope = respiratory_envelope(audio)
    activity_mask = compute_activity_mask(envelope)
    regions = extract_regions(activity_mask)
    merged_regions = merge_regions(regions, sr)

    segments = []
    diagnostic_rows = []

    for candidate_index, (start, end) in enumerate(merged_regions, start=1):
        start = max(0, min(int(start), len(audio)))
        end = max(0, min(int(end), len(audio)))

        accepted, reason, metrics = validate_cycle_detailed(
            audio, start, end, sr
        )

        diagnostic_rows.append({
            "dataset": dataset_name,
            "recording": str(recording_path),
            "candidate_id": candidate_index,
            "start_sample": start,
            "end_sample": end,
            "start_sec": start / float(sr),
            "end_sec": end / float(sr),
            "duration_sec": metrics.get("duration_sec", np.nan),
            "energy": metrics.get("energy", np.nan),
            "rms": metrics.get("rms", np.nan),
            "accepted": bool(accepted),
            "rejection_reason": reason,
        })

        if not accepted:
            continue

        duration = float(metrics["duration_sec"])
        segment_audio = audio[start:end]

        segments.append({
            "start": start,
            "end": end,
            "score": None,
            "duration_sec": duration,
            "energy": float(cycle_energy(segment_audio)),
            "rms": float(cycle_rms(segment_audio)),
        })

    return segments, len(regions), len(merged_regions), diagnostic_rows


# ============================================================
# SAVE SEGMENTS AND MANIFEST
# ============================================================

def save_segments(audio, sr, segments, output_dir, prefix):
    """Save segments as WAV and return rows for the segment manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for index, segment in enumerate(segments, start=1):
        start = int(segment["start"])
        end = int(segment["end"])

        if not (0 <= start < end <= len(audio)):
            continue

        duration = (end - start) / float(sr)
        filename = f"{prefix}_segment_{index:05d}.wav"

        sf.write(str(output_dir / filename), audio[start:end], sr)

        rows.append({
            "segment_id": index,
            "start_sample": start,
            "end_sample": end,
            "start_sec": start / float(sr),
            "end_sec": end / float(sr),
            "duration_sec": duration,
            "wav_file": filename,
            "energy": segment.get("energy", np.nan),
            "rms": segment.get("rms", np.nan),
        })

    return rows


# ============================================================
# PROCESS ONE RECORDING
# ============================================================

def process_recording(dataset_name, dataset_root, wav_path):
    audio, sr = load_audio(wav_path)
    audio = preprocess_audio(audio, sr)
    recording_duration = len(audio) / float(sr)

    relative_path = wav_path.relative_to(dataset_root)
    safe_parts = [
        re.sub(r"[^A-Za-z0-9_.-]+", "_", part)
        for part in relative_path.with_suffix("").parts
    ]
    recording_id = "__".join(safe_parts)

    summary_rows = []
    segment_rows = []
    candidate_rows = []

    # Normal fixed-window segmentation
    start_time = time.perf_counter()
    normal_segments = normal_segmentation(audio, sr)
    normal_runtime = time.perf_counter() - start_time

    normal_dir = OUTPUT_ROOT / dataset_name / "normal" / recording_id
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

    normal_durations = [
        (s["end"] - s["start"]) / float(sr) for s in normal_segments
    ]
    summary_rows.append({
        "dataset": dataset_name,
        "recording": str(wav_path),
        "algorithm": "Normal_Fixed_Window",
        "sample_rate": sr,
        "recording_duration_sec": recording_duration,
        "segment_count": len(normal_segments),
        "mean_segment_duration_sec": (
            float(np.mean(normal_durations)) if normal_durations else np.nan
        ),
        "runtime_sec": normal_runtime,
        "activity_regions_detected": np.nan,
        "merged_regions": np.nan,
        "status": "success",
    })

    # ARCE extraction
    start_time = time.perf_counter()
    (
        arce_segments,
        region_count,
        merged_count,
        candidate_rows,
    ) = arce_segmentation(
        audio, sr, dataset_name, wav_path
    )
    arce_runtime = time.perf_counter() - start_time

    arce_dir = OUTPUT_ROOT / dataset_name / "arce" / recording_id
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

    arce_durations = [
        (s["end"] - s["start"]) / float(sr) for s in arce_segments
    ]
    summary_rows.append({
        "dataset": dataset_name,
        "recording": str(wav_path),
        "algorithm": "ARCE",
        "sample_rate": sr,
        "recording_duration_sec": recording_duration,
        "segment_count": len(arce_segments),
        # NaN is used for recordings with zero accepted segments.
        "mean_segment_duration_sec": (
            float(np.mean(arce_durations)) if arce_durations else np.nan
        ),
        "runtime_sec": arce_runtime,
        "activity_regions_detected": region_count,
        "merged_regions": merged_count,
        "status": "success",
    })

    print(
        f"{dataset_name} | {wav_path.name} | "
        f"Normal={len(normal_segments)} | ARCE={len(arce_segments)}"
    )

    return summary_rows, segment_rows, candidate_rows


# ============================================================
# BATCH PROCESS ALL DATASETS
# ============================================================

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    all_summary = []
    all_segments = []
    all_candidates = []
    errors = []

    for dataset_name, dataset_root in DATASETS.items():
        print(f"\n{'=' * 60}")
        print(f"Dataset: {dataset_name}")
        print(f"Path: {dataset_root}")
        print(f"{'=' * 60}")

        if not dataset_root.exists():
            message = "Dataset directory does not exist"
            print(f"[MISSING DATASET PATH] {dataset_root}")
            errors.append({
                "dataset": dataset_name,
                "recording": str(dataset_root),
                "error": message,
            })
            continue

        wav_files = sorted(
            path for path in dataset_root.rglob("*")
            if path.is_file() and path.suffix.lower() == ".wav"
        )
        print(f"WAV files found: {len(wav_files)}")

        for wav_path in wav_files:
            try:
                summary_rows, segment_rows, candidate_rows = process_recording(
                    dataset_name, dataset_root, wav_path
                )
                all_summary.extend(summary_rows)
                all_segments.extend(segment_rows)
                all_candidates.extend(candidate_rows)
            except Exception as exc:
                print(f"[ERROR] {wav_path}: {exc}")
                errors.append({
                    "dataset": dataset_name,
                    "recording": str(wav_path),
                    "error": repr(exc),
                })

    summary_df = pd.DataFrame(all_summary)
    segments_df = pd.DataFrame(all_segments)
    errors_df = pd.DataFrame(errors)
    candidates_df = pd.DataFrame(all_candidates)

    summary_df.to_csv(
        OUTPUT_ROOT / "recording_comparison.csv", index=False
    )
    segments_df.to_csv(
        OUTPUT_ROOT / "segment_manifest.csv", index=False
    )
    errors_df.to_csv(
        OUTPUT_ROOT / "processing_errors.csv", index=False
    )
    candidates_df.to_csv(
        OUTPUT_ROOT / "arce_candidate_diagnostics.csv", index=False
    )

    if not candidates_df.empty:
        print("\\nARCE CANDIDATE VALIDATION REASONS")
        print(
            candidates_df.groupby(
                ["dataset", "rejection_reason"]
            ).size().rename("candidate_count").reset_index().to_string(index=False)
        )
        print(
            "\\nCandidate diagnostics saved to: "
            f"{OUTPUT_ROOT / 'arce_candidate_diagnostics.csv'}"
        )

    if not summary_df.empty:
        # Recording-level counts and runtimes.
        aggregate = (
            summary_df.groupby(["dataset", "algorithm"])
            .agg(
                recordings=("recording", "nunique"),
                total_segments=("segment_count", "sum"),
                mean_segments_per_recording=("segment_count", "mean"),
                recordings_with_segments=(
                    "segment_count", lambda x: int((x > 0).sum())
                ),
                recordings_without_segments=(
                    "segment_count", lambda x: int((x == 0).sum())
                ),
                mean_runtime_sec=("runtime_sec", "mean"),
                total_runtime_sec=("runtime_sec", "sum"),
            )
            .reset_index()
        )

        # Segment-weighted duration metrics from actual manifest rows.
        if not segments_df.empty:
            duration_stats = (
                segments_df.groupby(["dataset", "algorithm"])
                .agg(
                    mean_segment_duration_sec=("duration_sec", "mean"),
                    median_segment_duration_sec=("duration_sec", "median"),
                    min_segment_duration_sec=("duration_sec", "min"),
                    max_segment_duration_sec=("duration_sec", "max"),
                )
                .reset_index()
            )
            aggregate = aggregate.merge(
                duration_stats,
                on=["dataset", "algorithm"],
                how="left",
            )

        aggregate.to_csv(
            OUTPUT_ROOT / "dataset_comparison.csv", index=False
        )

        print("\nDATASET COMPARISON")
        print(aggregate.to_string(index=False))

        # Verify saved ARCE manifest durations against the configured minimum.
        if not segments_df.empty:
            arce_manifest = segments_df[
                segments_df["algorithm"] == "ARCE"
            ]
            if not arce_manifest.empty:
                below_minimum = arce_manifest[
                    arce_manifest["duration_sec"] < 0.80
                ]
                print(
                    "\nARCE duration audit: "
                    f"{len(below_minimum)} saved segment(s) below 0.80 s."
                )
                if not below_minimum.empty:
                    print(below_minimum[
                        ["dataset", "recording", "wav_file", "duration_sec"]
                    ].head(20).to_string(index=False))

    print("\nProcessing complete.")
    print(f"Output directory: {OUTPUT_ROOT}")
    print(f"Errors recorded: {len(errors)}")


if __name__ == "__main__":
    main()
