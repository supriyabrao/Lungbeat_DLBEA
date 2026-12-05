"""
LungBeat-DLBEA: ARCE-HA Hybrid Activity Detection experiment (v2)
=================================================================

Compares:
  1. Frozen original ARCE                      (unchanged)
  2. ARCE-HA: hybrid multi-feature activity candidate generation w/ hysteresis
  3. Valley-based reference detector           (unchanged)
  4. Fixed-window segmentation reference       (unchanged)

ARCE-HA is an EXPERIMENTAL candidate, not a validated improvement.
ICBHI annotations are used only for evaluation, never to create boundaries.

What changed vs v1 (detection logic is intended to be equivalent)
-----------------------------------------------------------------
- frame_features(): fully vectorised (sliding windows + batched FFT) instead of
  a per-frame Python loop.
- Hysteresis: one shared, vectorised helper (scipy.ndimage.label); the old
  unused hysteresis_mask() and the duplicated inline loop are gone.
- Frame mask -> sample regions directly (no per-frame sample_mask fill, and no
  binary_closing, which can shave region edges at array borders). The ~50 ms
  hole closure is now an explicit region merge.
- Removed unused constants (MIN_FEATURE_SUPPORT, MAX_GAP_SEC) so the declared
  settings match what is actually executed.
- Optional multiprocessing (--workers), quick test runs (--limit), CLI paths.
- Patient-level paired bootstrap CIs for micro-F1 differences (ICBHI has
  several recordings per patient, so recordings are not independent).
- run_settings.json snapshot (settings, config values, script hash, versions).

Important
---------
1. Do not claim improvement unless full-dataset metrics (with CIs) support it.
2. Cycle-level IoU does not prove silence/noise rejection; that needs a
   manually labelled activity/silence subset.
3. Keep the frozen baseline unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import scipy
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import label
from scipy.signal import butter, filtfilt, find_peaks, hilbert, savgol_filter

# --------------------------- PATHS ---------------------------------
PROJECT_DIR = Path(r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA")
# Override with the LUNGBEAT_CONFIG environment variable if needed.
CONFIG_PATH = Path(os.environ.get("LUNGBEAT_CONFIG", PROJECT_DIR / "config.py"))
ICBHI_DIR = Path(
    r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database"
    r"\Respiratory_Sound_Database\audio_and_txt_files"
)
OUTPUT_DIR = Path(
    r"C:\Users\supri\Desktop\obstructive_a\normal_vs_arce_final_results"
    r"\ARCE_HA_hybrid_activity_experiment"
)

# Frozen reference settings
FIXED_WINDOW_SEC = 2.0
FIXED_HOP_SEC = 1.0
VALLEY_SMOOTH_CUTOFF_HZ = 2.0
VALLEY_MIN_DISTANCE_SEC = 0.5
VALLEY_PROMINENCE_STD_FRACTION = 0.10
VALLEY_MIN_DURATION_SEC = 0.2
VALLEY_MAX_DURATION_SEC = 16.0

# ARCE-HA experiment settings (declared before evaluation)
FRAME_SEC = 0.025
HOP_SEC = 0.010
NOISE_QUANTILE = 0.20
NOISE_POOL_MAX_QUANTILE = 0.60
HIGH_SIGMA_MULTIPLIER = 4.0
LOW_SIGMA_MULTIPLIER = 2.0
SHORT_HOLE_CLOSE_SEC = 0.05  # closes holes shorter than ~50 ms before the frozen merge

IOU_THRESHOLDS = (0.30, 0.50)
ALGORITHMS = ("ARCE_frozen", "ARCE_HA_hybrid", "ARCE_valley_final", "Fixed_window_reference")
BOOTSTRAP_PAIRS = (
    ("ARCE_HA_hybrid", "ARCE_frozen"),
    ("ARCE_HA_hybrid", "ARCE_valley_final"),
)
# -------------------------------------------------------------------


def load_project_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Project config.py not found: {CONFIG_PATH}")
    spec = importlib.util.spec_from_file_location("lungbeat_ha_config", CONFIG_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load config: {CONFIG_PATH}")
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
MIN_DURATION = float(CFG.MIN_CYCLE_DURATION)
MAX_DURATION = float(CFG.MAX_CYCLE_DURATION)
MIN_ENERGY = float(CFG.MIN_CYCLE_ENERGY)


# ----------------------- shared utilities ---------------------------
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
    b, a = butter(FILTER_ORDER, [LOWCUT / (sr / 2), HIGHCUT / (sr / 2)], btype="band")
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
    return savgol_filter(x, window_length=win, polyorder=min(SMOOTH_POLY, win - 1))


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


def validate_regions(regions, audio, sr):
    preds = []
    for s, e in regions:
        if e <= s:
            continue
        duration = (e - s) / sr
        energy = float(np.mean(audio[s:e] ** 2))
        if MIN_DURATION <= duration <= MAX_DURATION and energy >= MIN_ENERGY:
            preds.append((s / sr, e / sr))
    return preds


# ------------------- frozen / reference detectors -------------------
# These three functions are intentionally unchanged from v1.
def arce_frozen(audio, sr):
    env = safe_savgol(np.abs(hilbert(audio)))
    threshold = float(np.mean(env) + ACTIVITY_FACTOR * np.std(env))
    raw = regions_from_mask(env >= threshold)
    merged = merge_regions(raw, sr, MERGE_GAP_SEC)
    return validate_regions(merged, audio, sr), len(raw), len(merged)


def arce_valley_final(audio, sr):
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
    boundaries = np.unique(np.r_[0, valleys, len(audio)]).astype(int)
    preds = []
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        duration = (e - s) / sr
        if VALLEY_MIN_DURATION_SEC <= duration <= VALLEY_MAX_DURATION_SEC:
            preds.append((s / sr, e / sr))
    return preds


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


# ----------------------------- ARCE-HA ------------------------------
def robust_floor_threshold(x):
    """Robust global background estimate from lower-distribution values."""
    x = np.asarray(x, dtype=np.float64)
    q0 = float(np.quantile(x, NOISE_QUANTILE))
    pool_cut = float(np.quantile(x, NOISE_POOL_MAX_QUANTILE))
    pool = x[x <= pool_cut]
    if pool.size < 8:
        pool = x
    med = float(np.median(pool))
    mad = float(np.median(np.abs(pool - med)))
    sigma = 1.4826 * mad
    # Numerical safeguard only; does not set an absolute signal threshold.
    sigma = max(sigma, np.finfo(float).eps * max(1.0, abs(med)))
    floor = min(q0, med)
    return floor + LOW_SIGMA_MULTIPLIER * sigma, floor + HIGH_SIGMA_MULTIPLIER * sigma


def frame_features(audio, sr):
    """Vectorised frame-level Hilbert-envelope mean, RMS and positive spectral flux."""
    frame = max(8, int(round(FRAME_SEC * sr)))
    hop = max(1, int(round(HOP_SEC * sr)))
    if len(audio) < frame:
        audio = np.pad(audio, (0, frame - len(audio)))
    env = np.abs(hilbert(audio))

    chunks = sliding_window_view(audio, frame)[::hop]
    env_chunks = sliding_window_view(env, frame)[::hop]
    n_frames = chunks.shape[0]
    starts = np.arange(n_frames, dtype=int) * hop

    env_feat = env_chunks.mean(axis=1)
    rms_feat = np.sqrt(np.mean(chunks ** 2, axis=1) + 1e-15)

    spec = np.abs(np.fft.rfft(chunks * np.hanning(frame), axis=1))
    spec /= spec.sum(axis=1, keepdims=True) + 1e-12
    flux_feat = np.zeros(n_frames)
    if n_frames > 1:
        flux_feat[1:] = np.maximum(np.diff(spec, axis=0), 0.0).sum(axis=1)
    return starts, env_feat, rms_feat, flux_feat, frame, hop


def hysteresis_mask(seed, continuation):
    """Keep continuation runs that contain at least one seed frame."""
    seed = np.asarray(seed, dtype=bool)
    continuation = np.asarray(continuation, dtype=bool)
    labels, _ = label(continuation)
    kept = np.unique(labels[seed & continuation])
    kept = kept[kept > 0]
    if kept.size == 0:
        return np.zeros_like(continuation, dtype=bool)
    return np.isin(labels, kept)


def arce_ha(audio, sr):
    """
    Hybrid candidate generation:
    - robust lower-distribution noise floors for envelope, RMS and spectral flux;
    - high-threshold seeds on envelope OR RMS;
    - low-threshold continuation on envelope OR RMS;
    - spectral flux can support continuation but cannot seed activity alone;
    - close ~50 ms holes, merge with the frozen gap, apply frozen validation.
    """
    starts, env, rms, flux, frame, _ = frame_features(audio, sr)
    env_low, env_high = robust_floor_threshold(env)
    rms_low, rms_high = robust_floor_threshold(rms)
    flux_low, flux_high = robust_floor_threshold(flux)

    seed = (env >= env_high) | (rms >= rms_high)
    continuation = (
        (env >= env_low)
        | (rms >= rms_low)
        | ((flux >= flux_high) & ((env >= env_low * 0.8) | (rms >= rms_low * 0.8)))
    )
    frame_mask = hysteresis_mask(seed, continuation)

    # Frame runs -> sample regions directly (frames overlap, so a run spans
    # from the first frame start to the last frame end).
    n = len(audio)
    frame_runs = regions_from_mask(frame_mask)
    sample_regions = [(int(starts[s]), min(n, int(starts[e - 1]) + frame)) for s, e in frame_runs]

    raw = merge_regions(sample_regions, sr, SHORT_HOLE_CLOSE_SEC)
    merged = merge_regions(raw, sr, MERGE_GAP_SEC)
    preds = validate_regions(merged, audio, sr)
    diagnostics = {
        "ha_env_low": env_low, "ha_env_high": env_high,
        "ha_rms_low": rms_low, "ha_rms_high": rms_high,
        "ha_flux_low": flux_low, "ha_flux_high": flux_high,
        "ha_frame_candidates": int(frame_mask.sum()),
        "ha_raw_regions": len(raw), "ha_merged_regions": len(merged),
    }
    return preds, diagnostics


# --------------------------- evaluation -----------------------------
def read_refs(path: Path):
    refs = []
    if not path.exists():
        return refs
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
    """Greedy one-to-one matching by descending IoU."""
    pairs = []
    for ri, ref in enumerate(refs):
        for pi, pred in enumerate(preds):
            value = interval_iou(ref, pred)
            if value >= threshold:
                pairs.append((value, ri, pi))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_r, used_p = set(), set()
    ious = []
    for value, ri, pi in pairs:
        if ri not in used_r and pi not in used_p:
            used_r.add(ri)
            used_p.add(pi)
            ious.append(value)
    tp = len(ious)
    fp, fn = len(preds) - tp, len(refs) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "TP": tp, "FP": fp, "FN": fn,
        "precision": precision, "recall": recall, "F1": f1,
        "mean_matched_IoU": float(np.mean(ious)) if ious else np.nan,
    }


def patient_id(wav_name: str) -> str:
    """ICBHI names look like 101_1b1_Al_sc_Meditron.wav; the first token is the patient."""
    return wav_name.split("_")[0]


def process_recording(wav_str: str) -> dict:
    """Run every algorithm on one recording. Returns rows (picklable, worker-safe)."""
    wav = Path(wav_str)
    out = {"recording": None, "metrics": [], "segments": [], "error": None}
    try:
        audio, sr = preprocess(wav)
        refs = read_refs(wav.with_suffix(".txt"))
        if not refs:
            out["error"] = {"recording": wav.name, "error": "No readable reference annotation"}
            return out

        timed = {}
        t0 = time.perf_counter()
        frozen, frozen_raw, frozen_merged = arce_frozen(audio, sr)
        timed["ARCE_frozen"] = (frozen, time.perf_counter() - t0)

        t0 = time.perf_counter()
        ha, ha_diag = arce_ha(audio, sr)
        timed["ARCE_HA_hybrid"] = (ha, time.perf_counter() - t0)

        t0 = time.perf_counter()
        valley = arce_valley_final(audio, sr)
        timed["ARCE_valley_final"] = (valley, time.perf_counter() - t0)

        t0 = time.perf_counter()
        windows = fixed_windows(audio, sr)
        timed["Fixed_window_reference"] = (windows, time.perf_counter() - t0)

        out["recording"] = {
            "recording": wav.name,
            "patient": patient_id(wav.name),
            "duration_sec": len(audio) / sr,
            "reference_cycles": len(refs),
            "frozen_raw_regions": frozen_raw,
            "frozen_merged_regions": frozen_merged,
            "ha_predicted_segments": len(ha),
            **ha_diag,
            "valley_predicted_segments": len(valley),
            "fixed_window_segments": len(windows),
        }
        for alg, (preds, runtime) in timed.items():
            for threshold in IOU_THRESHOLDS:
                out["metrics"].append({
                    "recording": wav.name, "patient": patient_id(wav.name),
                    "algorithm": alg, "IoU_threshold": threshold,
                    "reference_cycles": len(refs), "predicted_segments": len(preds),
                    **score_intervals(refs, preds, threshold), "runtime_sec": runtime,
                })
            for seg_idx, (s, e) in enumerate(preds, 1):
                out["segments"].append({
                    "recording": wav.name, "algorithm": alg, "segment_id": seg_idx,
                    "start_sec": s, "end_sec": e, "duration_sec": e - s,
                })
    except Exception as exc:  # keep the batch running; log per-file failures
        out["error"] = {"recording": wav.name, "error": repr(exc)}
    return out


def build_aggregate(metric_df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        metric_df.groupby(["algorithm", "IoU_threshold"], as_index=False)
        .agg(
            recordings=("recording", "nunique"),
            reference_cycles=("reference_cycles", "sum"),
            predicted_segments=("predicted_segments", "sum"),
            TP=("TP", "sum"), FP=("FP", "sum"), FN=("FN", "sum"),
            mean_recording_precision=("precision", "mean"),
            mean_recording_recall=("recall", "mean"),
            mean_recording_F1=("F1", "mean"),
            mean_matched_IoU=("mean_matched_IoU", "mean"),
            mean_runtime_sec=("runtime_sec", "mean"),
        )
    )
    agg["micro_precision"] = agg["TP"] / (agg["TP"] + agg["FP"]).replace(0, np.nan)
    agg["micro_recall"] = agg["TP"] / (agg["TP"] + agg["FN"]).replace(0, np.nan)
    denom = agg["micro_precision"] + agg["micro_recall"]
    agg["micro_F1"] = np.where(
        denom > 0, 2 * agg["micro_precision"] * agg["micro_recall"] / denom, 0.0
    )
    agg["pred_to_ref_ratio"] = agg["predicted_segments"] / agg["reference_cycles"]
    return agg


def _micro_f1(tp, fp, fn):
    denom = 2.0 * tp + fp + fn
    return np.divide(2.0 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)


def paired_patient_bootstrap(metric_df: pd.DataFrame, n_boot: int, seed: int = 0) -> pd.DataFrame:
    """
    Paired bootstrap over PATIENTS (ICBHI has multiple recordings per patient)
    for the difference in micro-F1. The same resamples are used for every
    algorithm, so the differences are paired.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for thr, sub in metric_df.groupby("IoU_threshold"):
        patients = np.sort(sub["patient"].unique())
        n = len(patients)
        idx = rng.integers(0, n, size=(n_boot, n))
        per = sub.groupby(["patient", "algorithm"])[["TP", "FP", "FN"]].sum()
        point, boot = {}, {}
        for alg in sub["algorithm"].unique():
            arr = per.xs(alg, level="algorithm").reindex(patients).fillna(0).to_numpy(dtype=float)
            tot = arr.sum(axis=0)
            point[alg] = float(_micro_f1(tot[0], tot[1], tot[2]))
            resampled = arr[idx].sum(axis=1)  # (n_boot, 3)
            boot[alg] = _micro_f1(resampled[:, 0], resampled[:, 1], resampled[:, 2])
        for a, b in BOOTSTRAP_PAIRS:
            if a not in boot or b not in boot:
                continue
            delta = boot[a] - boot[b]
            rows.append({
                "IoU_threshold": thr, "algorithm_A": a, "algorithm_B": b,
                "patients": n, "n_boot": n_boot,
                "micro_F1_A": point[a], "micro_F1_B": point[b],
                "delta_A_minus_B": point[a] - point[b],
                "delta_CI95_low": float(np.percentile(delta, 2.5)),
                "delta_CI95_high": float(np.percentile(delta, 97.5)),
                "fraction_boot_delta_gt_0": float(np.mean(delta > 0)),
            })
    return pd.DataFrame(rows)


def write_run_settings(output_dir: Path, args, n_recordings: int):
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    settings = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "script_sha256": script_hash,
        "config_path": str(CONFIG_PATH),
        "project_config": {
            "TARGET_SAMPLE_RATE": TARGET_SR, "LOWCUT_FREQ": LOWCUT, "HIGHCUT_FREQ": HIGHCUT,
            "FILTER_ORDER": FILTER_ORDER, "SMOOTHING_WINDOW": SMOOTH_WINDOW,
            "SMOOTHING_POLYORDER": SMOOTH_POLY, "ACTIVITY_THRESHOLD_FACTOR": ACTIVITY_FACTOR,
            "MERGE_GAP_DURATION": MERGE_GAP_SEC, "MIN_CYCLE_DURATION": MIN_DURATION,
            "MAX_CYCLE_DURATION": MAX_DURATION, "MIN_CYCLE_ENERGY": MIN_ENERGY,
        },
        "arce_ha": {
            "FRAME_SEC": FRAME_SEC, "HOP_SEC": HOP_SEC, "NOISE_QUANTILE": NOISE_QUANTILE,
            "NOISE_POOL_MAX_QUANTILE": NOISE_POOL_MAX_QUANTILE,
            "HIGH_SIGMA_MULTIPLIER": HIGH_SIGMA_MULTIPLIER,
            "LOW_SIGMA_MULTIPLIER": LOW_SIGMA_MULTIPLIER,
            "SHORT_HOLE_CLOSE_SEC": SHORT_HOLE_CLOSE_SEC,
        },
        "run": {
            "recordings": n_recordings, "workers": args.workers,
            "limit": args.limit, "n_boot": args.n_boot, "bootstrap_seed": args.seed,
        },
        "versions": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "scipy": scipy.__version__, "pandas": pd.__version__, "librosa": librosa.__version__,
        },
    }
    (output_dir / "run_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="ARCE-HA hybrid activity detection experiment")
    p.add_argument("--icbhi-dir", type=Path, default=ICBHI_DIR)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--workers", type=int, default=1,
                   help="Parallel processes. Use 1 for clean runtime comparisons.")
    p.add_argument("--limit", type=int, default=None, help="Only process the first N recordings (smoke test).")
    p.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples (0 disables).")
    p.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed.")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.icbhi_dir.exists():
        raise FileNotFoundError(f"ICBHI directory not found: {args.icbhi_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted(p for p in args.icbhi_dir.rglob("*.wav") if p.is_file())
    if args.limit:
        wavs = wavs[: args.limit]
    if not wavs:
        raise RuntimeError(f"No .wav files found under {args.icbhi_dir}")

    print("=" * 76)
    print("LUNGBEAT-DLBEA: ARCE-HA HYBRID ACTIVITY DETECTION EXPERIMENT")
    print(f"Recordings: {len(wavs)} | workers: {args.workers}")
    print(f"Config: {CONFIG_PATH}")
    print(f"Output: {args.output_dir}")
    print("Reference annotations are used only for evaluation.")
    print("=" * 76)

    write_run_settings(args.output_dir, args, len(wavs))

    wav_strs = [str(w) for w in wavs]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = pool.map(process_recording, wav_strs, chunksize=4)
            results = _with_progress(results, len(wavs))
    else:
        results = _with_progress(map(process_recording, wav_strs), len(wavs))

    recording_rows, metric_rows, segment_rows, error_rows = [], [], [], []
    for res in results:
        if res["error"]:
            error_rows.append(res["error"])
            print(f"ERROR {res['error']['recording']}: {res['error']['error']}")
        if res["recording"]:
            recording_rows.append(res["recording"])
            metric_rows.extend(res["metrics"])
            segment_rows.extend(res["segments"])

    metric_df = pd.DataFrame(metric_rows)
    pd.DataFrame(recording_rows).to_csv(args.output_dir / "per_recording_counts.csv", index=False)
    metric_df.to_csv(args.output_dir / "per_recording_metrics.csv", index=False)
    pd.DataFrame(segment_rows).to_csv(args.output_dir / "predicted_segments.csv", index=False)
    pd.DataFrame(error_rows).to_csv(args.output_dir / "processing_errors.csv", index=False)

    if not metric_df.empty:
        aggregate = build_aggregate(metric_df)
        aggregate.to_csv(args.output_dir / "aggregate_metrics.csv", index=False)
        print("\nAGGREGATE RESULTS (micro metrics are the primary summary)")
        print(aggregate.to_string(index=False))

        if args.n_boot > 0:
            boot = paired_patient_bootstrap(metric_df, args.n_boot, args.seed)
            boot.to_csv(args.output_dir / "bootstrap_comparison.csv", index=False)
            print("\nPAIRED PATIENT-LEVEL BOOTSTRAP (delta micro-F1, A minus B)")
            print(boot.to_string(index=False))

    print(f"\nProcessing errors / skipped recordings: {len(error_rows)}")
    print(f"All outputs saved to: {args.output_dir}")
    print("ARCE-HA is experimental; do not claim improvement unless the results support it.")
    print("A CI excluding 0 on cycle IoU still does not validate silence/noise rejection.")
    print("Fixed windows are a reference, not a like-for-like cycle detector.")


def _with_progress(iterable, total, every=50):
    for i, item in enumerate(iterable, 1):
        if i % every == 0 or i == total:
            print(f"Processed {i}/{total} recordings", flush=True)
        yield item


if __name__ == "__main__":
    main()
