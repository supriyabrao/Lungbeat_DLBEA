"""
One-correction ARCE comparison on the 10 diagnostic ICBHI recordings.

Frozen baseline: current config, including MERGE_GAP_DURATION = 0.30 s.
Single correction tested: reduce only the merge gap to 0.05 s to limit
the severe over-merging observed in the diagnostic CSVs.

This script does not edit config.py or overwrite prior results.
Run from the LungBeat_DLBEA project folder.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
from scipy.signal import butter, filtfilt, hilbert, savgol_filter

# Load config.py explicitly from this script's project folder.
# This prevents Python from accidentally importing a config.py from another project.
import importlib.util
import sys

PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "config.py"
if not CONFIG_PATH.is_file():
    raise FileNotFoundError(
        f"Expected config.py beside this script, but it was not found: {CONFIG_PATH}"
    )

_config_spec = importlib.util.spec_from_file_location("config", CONFIG_PATH)
if _config_spec is None or _config_spec.loader is None:
    raise ImportError(f"Could not load project config from: {CONFIG_PATH}")
_config = importlib.util.module_from_spec(_config_spec)
sys.modules["config"] = _config
_config_spec.loader.exec_module(_config)

TARGET_SAMPLE_RATE = _config.TARGET_SAMPLE_RATE
LOWCUT_FREQ = _config.LOWCUT_FREQ
HIGHCUT_FREQ = _config.HIGHCUT_FREQ
FILTER_ORDER = _config.FILTER_ORDER
SMOOTHING_WINDOW = _config.SMOOTHING_WINDOW
SMOOTHING_POLYORDER = _config.SMOOTHING_POLYORDER
ACTIVITY_THRESHOLD_FACTOR = _config.ACTIVITY_THRESHOLD_FACTOR
MERGE_GAP_DURATION = _config.MERGE_GAP_DURATION
MIN_CYCLE_DURATION = _config.MIN_CYCLE_DURATION
MAX_CYCLE_DURATION = _config.MAX_CYCLE_DURATION
MIN_CYCLE_ENERGY = _config.MIN_CYCLE_ENERGY

ICBHI_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database"
    r"\Respiratory_Sound_Database\audio_and_txt_files"
)
OUTPUT_DIR = Path(
    r"C:\Users\supri\Desktop\obstructive_a\normal_vs_arce_final_results"
) / "one_correction_comparison"

# Single correction; all other settings remain unchanged.
CORRECTED_MERGE_GAP_SEC = 0.05

SAMPLE_FILES = [
    "101_1b1_Al_sc_Meditron.wav",
    "101_1b1_Pr_sc_Meditron.wav",
    "102_1b1_Ar_sc_Meditron.wav",
    "103_2b2_Ar_mc_LittC2SE.wav",
    "104_1b1_Lr_sc_Litt3200.wav",
    "107_2b3_Tc_mc_AKGC417L.wav",
    "107_2b4_Tc_mc_AKGC417L.wav",
    "107_3p2_Ll_mc_AKGC417L.wav",
    "108_1b1_Al_sc_Meditron.wav",
    "109_1b1_Ll_sc_Litt3200.wav",
]
WINDOW_SEC, HOP_SEC = 2.0, 1.0

def load_audio(path):
    x, sr = librosa.load(str(path), sr=TARGET_SAMPLE_RATE, mono=True)
    if not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("Empty or non-finite audio")
    x = x - np.mean(x)
    if not (0 < LOWCUT_FREQ < HIGHCUT_FREQ < sr / 2):
        raise ValueError(f"Invalid filter settings for sr={sr}")
    b, a = butter(FILTER_ORDER,
                  [LOWCUT_FREQ / (sr / 2), HIGHCUT_FREQ / (sr / 2)],
                  btype="band")
    if len(x) <= 3 * max(len(a), len(b)):
        raise ValueError("Audio too short for filtering")
    x = filtfilt(b, a, x)
    peak = np.max(np.abs(x))
    if np.isfinite(peak) and peak > 0:
        x = x / peak
    return x, int(sr)

def smooth_envelope(env):
    n = len(env)
    if n < 3 or SMOOTHING_WINDOW < 3:
        return env.copy()
    win = min(int(SMOOTHING_WINDOW), n if n % 2 else n - 1)
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return env.copy()
    return savgol_filter(env, window_length=win,
                         polyorder=min(int(SMOOTHING_POLYORDER), win - 1))

def regions_from_mask(mask):
    if not len(mask):
        return []
    d = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(np.int8))
    return [(int(s), int(e)) for s, e in zip(np.flatnonzero(d == 1),
                                              np.flatnonzero(d == -1))]

def merge_regions(regions, sr, gap_sec):
    if not regions:
        return []
    gap = max(0, int(round(gap_sec * sr)))
    ordered = sorted((int(s), int(e)) for s, e in regions if int(e) > int(s))
    if not ordered:
        return []
    out = []
    s0, e0 = ordered[0]
    for s, e in ordered[1:]:
        if s - e0 <= gap:
            e0 = max(e0, e)
        else:
            out.append((s0, e0))
            s0, e0 = s, e
    out.append((s0, e0))
    return out

def segment_arce(x, sr, gap_sec):
    env = smooth_envelope(np.abs(hilbert(np.asarray(x, dtype=np.float64))))
    threshold = float(np.mean(env) + ACTIVITY_THRESHOLD_FACTOR * np.std(env))
    raw = regions_from_mask(env >= threshold)
    merged = merge_regions(raw, sr, gap_sec)
    accepted, diag = [], []
    for idx, (s, e) in enumerate(merged, 1):
        dur = (e - s) / sr
        energy = float(np.mean(np.square(x[s:e]))) if e > s else np.nan
        if not np.isfinite(energy):
            reason = "nonfinite_energy"
        elif dur < MIN_CYCLE_DURATION:
            reason = "too_short"
        elif dur > MAX_CYCLE_DURATION:
            reason = "too_long"
        elif energy < MIN_CYCLE_ENERGY:
            reason = "low_energy"
        else:
            reason = "accepted"
            accepted.append((s / sr, e / sr))
        diag.append({"candidate_id": idx, "start_sec": s/sr, "end_sec": e/sr,
                     "duration_sec": dur, "energy": energy,
                     "rejection_reason": reason, "accepted": reason == "accepted"})
    return accepted, len(raw), len(merged), diag

def fixed_windows(n_samples, sr):
    win, hop = int(round(WINDOW_SEC * sr)), int(round(HOP_SEC * sr))
    if n_samples <= 0:
        return []
    if n_samples <= win:
        return [(0.0, n_samples / sr)]
    starts = list(range(0, n_samples - win + 1, hop))
    last = n_samples - win
    if starts[-1] + win < n_samples and last not in starts:
        starts.append(last)
    return [(s/sr, min(s+win, n_samples)/sr) for s in sorted(set(starts))]

def read_refs(path):
    try:
        df = pd.read_csv(path, sep=r"\s+", header=None, comment="#", engine="python")
    except Exception:
        return []
    refs = []
    if df.shape[1] < 2:
        return refs
    for _, row in df.iterrows():
        try:
            s, e = float(row.iloc[0]), float(row.iloc[1])
            if np.isfinite(s) and np.isfinite(e) and e > s:
                refs.append((s, e))
        except Exception:
            pass
    return refs

def interval_iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0

def evaluate(refs, preds, threshold):
    pairs = []
    for i, ref in enumerate(refs):
        for j, pred in enumerate(preds):
            v = interval_iou(ref, pred)
            if v >= threshold:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_r, used_p = set(), set()
    for _, i, j in pairs:
        if i not in used_r and j not in used_p:
            used_r.add(i); used_p.add(j)
    tp = len(used_r)
    fp = len(preds) - tp
    fn = len(refs) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"reference_cycles": len(refs), "predicted_segments": len(preds),
            "TP": tp, "FP": fp, "FN": fn, "precision": precision,
            "recall": recall, "F1": f1}

def main():
    if not ICBHI_ROOT.exists():
        raise FileNotFoundError(f"ICBHI folder not found: {ICBHI_ROOT}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    found = {p.name: p for p in ICBHI_ROOT.rglob("*")
             if p.is_file() and p.suffix.lower() == ".wav"}
    metric_rows, recording_rows, candidate_rows = [], [], []
    for name in SAMPLE_FILES:
        wav = found.get(name)
        if wav is None:
            print(f"SKIP: file not found: {name}")
            continue
        try:
            x, sr = load_audio(wav)
            refs = read_refs(wav.with_suffix(".txt"))
            base, base_raw, base_merged, base_diag = segment_arce(x, sr, MERGE_GAP_DURATION)
            corr, corr_raw, corr_merged, corr_diag = segment_arce(x, sr, CORRECTED_MERGE_GAP_SEC)
            fixed = fixed_windows(len(x), sr)
            recording_rows.append({
                "recording": name, "reference_cycles": len(refs),
                "baseline_merge_gap_sec": MERGE_GAP_DURATION,
                "baseline_raw_regions": base_raw, "baseline_merged_regions": base_merged,
                "baseline_accepted_segments": len(base),
                "corrected_merge_gap_sec": CORRECTED_MERGE_GAP_SEC,
                "corrected_raw_regions": corr_raw, "corrected_merged_regions": corr_merged,
                "corrected_accepted_segments": len(corr),
                "fixed_window_segments": len(fixed),
            })
            for alg, preds, diags in [
                ("ARCE_frozen_baseline", base, base_diag),
                ("ARCE_one_correction_gap_0.05s", corr, corr_diag),
                ("Normal_Fixed_Window_baseline", fixed, []),
            ]:
                for thr in (0.30, 0.50):
                    metric_rows.append({
                        "recording": name, "algorithm": alg, "IoU_threshold": thr,
                        **evaluate(refs, preds, thr)
                    })
                for d in diags:
                    candidate_rows.append({"recording": name, "algorithm": alg, **d})
            print(f"{name}: baseline={len(base)} accepted; corrected={len(corr)} accepted; refs={len(refs)}")
        except Exception as exc:
            print(f"ERROR {name}: {exc}")
    rec = pd.DataFrame(recording_rows)
    met = pd.DataFrame(metric_rows)
    cand = pd.DataFrame(candidate_rows)
    rec.to_csv(OUTPUT_DIR / "per_recording_counts.csv", index=False)
    met.to_csv(OUTPUT_DIR / "per_recording_metrics.csv", index=False)
    cand.to_csv(OUTPUT_DIR / "candidate_details.csv", index=False)
    if not met.empty:
        agg = met.groupby(["algorithm", "IoU_threshold"], as_index=False).agg(
            reference_cycles=("reference_cycles", "sum"),
            predicted_segments=("predicted_segments", "sum"),
            TP=("TP", "sum"), FP=("FP", "sum"), FN=("FN", "sum"))
        agg["precision"] = agg["TP"] / (agg["TP"] + agg["FP"]).replace(0, np.nan)
        agg["recall"] = agg["TP"] / (agg["TP"] + agg["FN"]).replace(0, np.nan)
        agg["F1"] = 2 * agg["precision"] * agg["recall"] / (agg["precision"] + agg["recall"])
        agg.to_csv(OUTPUT_DIR / "aggregate_comparison.csv", index=False)
        print("\nAGGREGATE COMPARISON (micro-aggregated counts)")
        print(agg.to_string(index=False))
    print(f"\nOutputs saved to: {OUTPUT_DIR}")
    print("Only merge gap was changed for the corrected variant; config.py and prior results remain untouched.")

if __name__ == "__main__":
    main()
