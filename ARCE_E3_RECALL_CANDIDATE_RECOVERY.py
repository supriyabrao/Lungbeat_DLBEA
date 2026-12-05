"""
LungBeat-DLBEA: E3 recall-oriented candidate recovery experiment
==================================================
Purpose:
  1. Reproduce the current ARCE V2 detector as a frozen baseline.
  2. Test E3: use global high/low hysteresis to recover weaker candidate regions
     around high-threshold seeds. Keep merging, duration and energy filters
     unchanged so the candidate-recovery effect is isolated.
  3. Compare frozen ARCE, E2, the previously evaluated valley detector, and
     fixed windows against ICBHI annotations at IoU >= 0.30 and >= 0.50.
  4. Save results to a NEW output folder; do not overwrite baseline results.

Important:
  - The reference .txt files are used ONLY for evaluation, never to create
    predicted boundaries.
  - No configuration file or previous result is modified.
  - E3 is an experiment, not a validated improvement. Do not claim improvement
    unless full-dataset results support it.
  - E3 uses the frozen ARCE threshold as the high seed and a predeclared lower global threshold.
    Do not tune parameters on the held-out test set.
  - This remains cycle-interval matching against ICBHI annotations; it does not
    by itself prove exhaustive silence/noise rejection.
  - Output is saved in a new subfolder.

Run:
  cd C:\\Users\\supri\\Desktop\\obstructive_a\\LungBeat_DLBEA
  python ARCE_E3_RECALL_CANDIDATE_RECOVERY.py
"""

from __future__ import annotations

import importlib.util
import sys
import time
import warnings
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert, savgol_filter, find_peaks
from scipy.ndimage import median_filter, percentile_filter


# --------------------------- PATHS ---------------------------------
PROJECT_DIR = Path(r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA")
CONFIG_PATH = PROJECT_DIR / "config.py"
ICBHI_DIR = Path(
    r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database"
    r"\Respiratory_Sound_Database\audio_and_txt_files"
)
OUTPUT_DIR = Path(
    r"C:\Users\supri\Desktop\obstructive_a\normal_vs_arce_final_results"
    r"\ARCE_E3_recall_candidate_recovery_experiment"
)

# ---------------- FROZEN EVALUATION SETTINGS -----------------------
FIXED_WINDOW_SEC = 2.0
FIXED_HOP_SEC = 1.0

# One alternative algorithm's fixed, predeclared settings:
# Smooth the amplitude envelope at 2 Hz, then detect troughs separated by
# at least 0.5 s. Candidate cycle intervals are consecutive troughs.
# ICBHI cycle durations are variable; use a broad 0.2–16 s validity range
# rather than the previous 0.8–6 s rejection limits.
VALLEY_SMOOTH_CUTOFF_HZ = 2.0
VALLEY_MIN_DISTANCE_SEC = 0.5
VALLEY_PROMINENCE_STD_FRACTION = 0.10
VALLEY_MIN_DURATION_SEC = 0.2
VALLEY_MAX_DURATION_SEC = 16.0

# E3 parameters: global high/low hysteresis, declared before full-dataset evaluation.
# The high threshold is the frozen ARCE threshold. The lower threshold is
# deliberately more permissive; a low-threshold region is retained only when
# it contains a high-threshold seed. Existing duration/energy filters remain.
E3_LOW_THRESHOLD_STD_FACTOR = 0.05
# -------------------------------------------------------------------


def load_project_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Project config.py not found: {CONFIG_PATH}\n"
            "Edit PROJECT_DIR at the top of this script if your folder differs."
        )
    spec = importlib.util.spec_from_file_location("lungbeat_final_config", CONFIG_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CFG = load_project_config()
TARGET_SR = int(CFG.TARGET_SAMPLE_RATE)
LOWCUT = float(CFG.LOWCUT_FREQ)
HIGHCUT = float(CFG.HIGHCUT_FREQ)
FILTER_ORDER = int(CFG.FILTER_ORDER)
SMOOTH_WINDOW = int(CFG.SMOOTHING_WINDOW)
SMOOTH_POLY = int(CFG.SMOOTHING_POLYORDER)
ACTIVITY_FACTOR = float(CFG.ACTIVITY_THRESHOLD_FACTOR)
MERGE_GAP_SEC = float(CFG.MERGE_GAP_DURATION)
OLD_MIN_DURATION = float(CFG.MIN_CYCLE_DURATION)
OLD_MAX_DURATION = float(CFG.MAX_CYCLE_DURATION)
OLD_MIN_ENERGY = float(CFG.MIN_CYCLE_ENERGY)


def preprocess(path: Path):
    audio, sr = librosa.load(str(path), sr=TARGET_SR, mono=True)
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size == 0:
        raise ValueError("Empty audio")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains NaN/Inf")
    if not (0 < LOWCUT < HIGHCUT < sr / 2):
        raise ValueError(f"Invalid bandpass limits for sr={sr}: {LOWCUT}, {HIGHCUT}")
    audio = audio - np.mean(audio)
    b, a = butter(
        FILTER_ORDER,
        [LOWCUT / (sr / 2), HIGHCUT / (sr / 2)],
        btype="band",
    )
    if len(audio) <= 3 * max(len(a), len(b)):
        raise ValueError("Recording too short for zero-phase filtering")
    audio = filtfilt(b, a, audio)
    peak = np.max(np.abs(audio))
    if np.isfinite(peak) and peak > 0:
        audio = audio / peak
    return audio, int(sr)


def safe_savgol(x):
    n = len(x)
    if n < 3 or SMOOTH_WINDOW < 3:
        return x.copy()
    win = min(SMOOTH_WINDOW, n if n % 2 else n - 1)
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return x.copy()
    poly = min(SMOOTH_POLY, win - 1)
    return savgol_filter(x, window_length=win, polyorder=poly)


def regions_from_mask(mask):
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def merge_regions(regions, sr, gap_sec):
    if not regions:
        return []
    gap = int(round(gap_sec * sr))
    ordered = sorted((int(s), int(e)) for s, e in regions if e > s)
    if not ordered:
        return []
    merged = []
    s0, e0 = ordered[0]
    for s, e in ordered[1:]:
        if s - e0 <= gap:
            e0 = max(e0, e)
        else:
            merged.append((s0, e0))
            s0, e0 = s, e
    merged.append((s0, e0))
    return merged


def arce_frozen(audio, sr):
    """Exact conceptual baseline: Hilbert envelope -> SG -> global threshold
    -> merge -> fixed duration/energy validation."""
    env = safe_savgol(np.abs(hilbert(audio)))
    threshold = float(np.mean(env) + ACTIVITY_FACTOR * np.std(env))
    raw = regions_from_mask(env >= threshold)
    merged = merge_regions(raw, sr, MERGE_GAP_SEC)
    preds = []
    for s, e in merged:
        duration = (e - s) / sr
        energy = float(np.mean(audio[s:e] ** 2)) if e > s else 0.0
        if (
            OLD_MIN_DURATION <= duration <= OLD_MAX_DURATION
            and energy >= OLD_MIN_ENERGY
        ):
            preds.append((s / sr, e / sr))
    return preds, len(raw), len(merged)


def arce_e3_recall_candidate_recovery(audio, sr):
    """E3: recall-oriented global hysteresis candidate recovery.

    Use the frozen ARCE threshold as a high-threshold seed and a lower global
    envelope threshold to recover weaker connected activity around those seeds.
    A low-threshold connected region is retained only if it contains at least
    one high-threshold seed. Merge and duration/energy validation are unchanged.

    This is a candidate-generation hypothesis, not a validated improvement.
    """
    env = safe_savgol(np.abs(hilbert(audio)))
    mean_env = float(np.mean(env))
    std_env = float(np.std(env))
    high_threshold = mean_env + ACTIVITY_FACTOR * std_env
    low_threshold = mean_env + E3_LOW_THRESHOLD_STD_FACTOR * std_env
    # Ensure the continuation threshold cannot exceed the seed threshold.
    low_threshold = min(low_threshold, high_threshold)

    high_mask = env >= high_threshold
    low_mask = env >= low_threshold
    low_regions = regions_from_mask(low_mask)
    raw = []
    for s, e in low_regions:
        if np.any(high_mask[s:e]):
            raw.append((s, e))

    merged = merge_regions(raw, sr, MERGE_GAP_SEC)
    preds = []
    for s, e in merged:
        duration = (e - s) / sr
        energy = float(np.mean(audio[s:e] ** 2)) if e > s else 0.0
        if OLD_MIN_DURATION <= duration <= OLD_MAX_DURATION and energy >= OLD_MIN_ENERGY:
            preds.append((s / sr, e / sr))
    return preds, len(raw), len(merged)


def arce_valley_final(audio, sr):
    """Single alternative: slow envelope + local valley boundaries.

    The annotation file is not consulted. Boundary hypotheses are obtained
    from minima in the smoothed Hilbert envelope. Durations outside the broad
    ICBHI range are discarded; no absolute amplitude/energy gate is applied.
    """
    env = np.abs(hilbert(audio))
    cutoff = min(VALLEY_SMOOTH_CUTOFF_HZ, 0.45 * sr)
    b, a = butter(2, cutoff / (sr / 2), btype="low")
    smooth = filtfilt(b, a, env)

    scale = float(np.std(smooth))
    prominence = max(np.finfo(float).eps, VALLEY_PROMINENCE_STD_FRACTION * scale)
    valleys, _ = find_peaks(
        -smooth,
        distance=max(1, int(round(VALLEY_MIN_DISTANCE_SEC * sr))),
        prominence=prominence,
    )

    # Recording edges are included as possible outer cycle boundaries.
    boundaries = np.unique(np.r_[0, valleys, len(audio)]).astype(int)
    preds = []
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        duration = (e - s) / sr
        if VALLEY_MIN_DURATION_SEC <= duration <= VALLEY_MAX_DURATION_SEC:
            preds.append((s / sr, e / sr))
    return preds, len(valleys), len(boundaries) - 1


def fixed_windows(audio, sr):
    win = max(1, int(round(FIXED_WINDOW_SEC * sr)))
    hop = max(1, int(round(FIXED_HOP_SEC * sr)))
    n = len(audio)
    if n <= win:
        return [(0.0, n / sr)]
    starts = list(range(0, n - win + 1, hop))
    last = n - win
    if starts and starts[-1] + win < n and last not in starts:
        starts.append(last)
    return [(s / sr, min(s + win, n) / sr) for s in sorted(set(starts))]


def read_refs(path: Path):
    """Read ICBHI annotation start/end times; never used for prediction."""
    if not path.exists():
        return []
    refs = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 2:
                continue
            try:
                s, e = float(p[0]), float(p[1])
            except ValueError:
                continue
            if np.isfinite(s) and np.isfinite(e) and 0 <= s < e:
                refs.append((s, e))
    return refs


def interval_iou(a, b):
    intersection = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return intersection / union if union > 0 else 0.0


def score_intervals(refs, preds, threshold):
    """Deterministic one-to-one matching, highest IoU first."""
    pairs = []
    for ri, ref in enumerate(refs):
        for pi, pred in enumerate(preds):
            value = interval_iou(ref, pred)
            if value >= threshold:
                pairs.append((value, ri, pi))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_r, used_p = set(), set()
    matched_ious = []
    for value, ri, pi in pairs:
        if ri not in used_r and pi not in used_p:
            used_r.add(ri)
            used_p.add(pi)
            matched_ious.append(value)
    tp = len(matched_ious)
    fp = len(preds) - tp
    fn = len(refs) - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "TP": tp, "FP": fp, "FN": fn,
        "precision": precision, "recall": recall, "F1": f1,
        "mean_matched_IoU": float(np.mean(matched_ious)) if matched_ious else np.nan,
    }


def main():
    if not ICBHI_DIR.exists():
        raise FileNotFoundError(
            f"ICBHI directory not found: {ICBHI_DIR}\n"
            "Edit ICBHI_DIR at the top of this script if your folder differs."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    wavs = sorted(p for p in ICBHI_DIR.rglob("*.wav") if p.is_file())
    if not wavs:
        raise RuntimeError(f"No .wav files found under {ICBHI_DIR}")

    print("=" * 76)
    print("LUNGBEAT-DLBEA: E3 RECALL-ORIENTED CANDIDATE RECOVERY EXPERIMENT")
    print(f"Recordings found: {len(wavs)}")
    print(f"Config: {CONFIG_PATH}")
    print(f"Output: {OUTPUT_DIR}")
    print("Reference annotation files are used only for evaluation.")
    print("=" * 76)

    recording_rows, metric_rows, segment_rows, error_rows = [], [], [], []
    alg_names = ("ARCE_frozen", "ARCE_E3_recall_candidate_recovery", "ARCE_valley_final", "Fixed_window_reference")

    for index, wav in enumerate(wavs, 1):
        try:
            audio, sr = preprocess(wav)
            ann_path = wav.with_suffix(".txt")
            refs = read_refs(ann_path)
            if not refs:
                # Skip recordings without readable reference cycles for metric scoring.
                error_rows.append({
                    "recording": wav.name,
                    "error": "No readable ICBHI reference annotation (.txt)",
                })
                continue

            t0 = time.perf_counter()
            old_preds, raw_count, merged_count = arce_frozen(audio, sr)
            old_runtime = time.perf_counter() - t0

            t0 = time.perf_counter()
            e3_preds, e3_raw, e3_merged = arce_e3_recall_candidate_recovery(audio, sr)
            e3_runtime = time.perf_counter() - t0

            t0 = time.perf_counter()
            valley_preds, valley_raw, valley_count = arce_valley_final(audio, sr)
            valley_runtime = time.perf_counter() - t0

            t0 = time.perf_counter()
            win_preds = fixed_windows(audio, sr)
            win_runtime = time.perf_counter() - t0

            pred_map = {
                "ARCE_frozen": (old_preds, old_runtime),
                "ARCE_E3_recall_candidate_recovery": (e3_preds, e3_runtime),
                "ARCE_valley_final": (valley_preds, valley_runtime),
                "Fixed_window_reference": (win_preds, win_runtime),
            }
            recording_rows.append({
                "recording": wav.name,
                "duration_sec": len(audio) / sr,
                "reference_cycles": len(refs),
                "frozen_raw_regions": raw_count,
                "frozen_merged_regions": merged_count,
                "e3_raw_regions": e3_raw,
                "e3_merged_regions": e3_merged,
                "e3_predicted_segments": len(e3_preds),
                "valley_count": valley_raw,
                "valley_candidate_intervals": valley_count,
                "frozen_predicted_segments": len(old_preds),
                "valley_predicted_segments": len(valley_preds),
                "fixed_window_segments": len(win_preds),
            })

            for alg, (preds, runtime) in pred_map.items():
                for threshold in (0.30, 0.50):
                    metrics = score_intervals(refs, preds, threshold)
                    metric_rows.append({
                        "recording": wav.name,
                        "algorithm": alg,
                        "IoU_threshold": threshold,
                        "reference_cycles": len(refs),
                        "predicted_segments": len(preds),
                        **metrics,
                        "runtime_sec": runtime,
                    })
                for seg_idx, (s, e) in enumerate(preds, 1):
                    segment_rows.append({
                        "recording": wav.name,
                        "algorithm": alg,
                        "segment_id": seg_idx,
                        "start_sec": s,
                        "end_sec": e,
                        "duration_sec": e - s,
                    })

            if index % 50 == 0 or index == len(wavs):
                print(f"Processed {index}/{len(wavs)} recordings")

        except Exception as exc:
            error_rows.append({"recording": wav.name, "error": repr(exc)})
            print(f"ERROR {wav.name}: {exc}")

    rec_df = pd.DataFrame(recording_rows)
    metric_df = pd.DataFrame(metric_rows)
    seg_df = pd.DataFrame(segment_rows)
    err_df = pd.DataFrame(error_rows)

    rec_df.to_csv(OUTPUT_DIR / "per_recording_counts.csv", index=False)
    metric_df.to_csv(OUTPUT_DIR / "per_recording_metrics.csv", index=False)
    seg_df.to_csv(OUTPUT_DIR / "predicted_segments.csv", index=False)
    err_df.to_csv(OUTPUT_DIR / "processing_errors.csv", index=False)

    if not metric_df.empty:
        aggregate = (
            metric_df.groupby(["algorithm", "IoU_threshold"], as_index=False)
            .agg(
                recordings=("recording", "nunique"),
                reference_cycles=("reference_cycles", "sum"),
                predicted_segments=("predicted_segments", "sum"),
                TP=("TP", "sum"),
                FP=("FP", "sum"),
                FN=("FN", "sum"),
                mean_recording_precision=("precision", "mean"),
                mean_recording_recall=("recall", "mean"),
                mean_recording_F1=("F1", "mean"),
                mean_runtime_sec=("runtime_sec", "mean"),
            )
        )
        aggregate["micro_precision"] = aggregate["TP"] / (
            aggregate["TP"] + aggregate["FP"]
        ).replace(0, np.nan)
        aggregate["micro_recall"] = aggregate["TP"] / (
            aggregate["TP"] + aggregate["FN"]
        ).replace(0, np.nan)
        denom = aggregate["micro_precision"] + aggregate["micro_recall"]
        aggregate["micro_F1"] = np.where(
            denom > 0,
            2 * aggregate["micro_precision"] * aggregate["micro_recall"] / denom,
            0.0,
        )
        aggregate.to_csv(OUTPUT_DIR / "aggregate_metrics.csv", index=False)
        print("\nAGGREGATE RESULTS (micro metrics are the primary summary)")
        print(aggregate.to_string(index=False))
    else:
        print("No evaluation metrics were produced. Check the annotation path.")

    print(f"\nProcessing errors / skipped recordings: {len(err_df)}")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print("\nInterpretation rule:")
    print("- E3 uses the frozen ARCE threshold as a high seed and a lower global threshold for candidate recovery; merging and validation remain frozen.")
    print("- Do not claim E3 improves activity detection unless full-dataset metrics support it.")
    print("- Cycle annotations do not provide exhaustive silence/noise labels; use separate manually labelled clips for silence rejection.")
    print("- Fixed windows are only a segmentation reference, not a like-for-like cycle detector.")
    print("- Keep the frozen baseline results; this script writes only to a new folder.")


if __name__ == "__main__":
    main()
