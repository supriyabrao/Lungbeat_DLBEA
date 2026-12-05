"""
ARCE failure-case diagnostic only.
Does NOT change config.py, tune thresholds, or overwrite existing ARCE results.
Run from the LungBeat_DLBEA project folder:
python ARCE_FAILURE_CASE_DIAGNOSTIC.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
from scipy.signal import butter, filtfilt, hilbert, savgol_filter

from config import (
    TARGET_SAMPLE_RATE, LOWCUT_FREQ, HIGHCUT_FREQ, FILTER_ORDER,
    SMOOTHING_WINDOW, SMOOTHING_POLYORDER, ACTIVITY_THRESHOLD_FACTOR,
    MERGE_GAP_DURATION, MIN_CYCLE_DURATION, MAX_CYCLE_DURATION,
    MIN_CYCLE_ENERGY,
)

ICBHI_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database"
    r"\Respiratory_Sound_Database\audio_and_txt_files"
)
OUTPUT_DIR = Path(
    r"C:\Users\supri\Desktop\obstructive_a\normal_vs_arce_final_results"
) / "failure_case_diagnostic"

# Small, representative sample previously reported as having reference cycles
# but zero accepted ARCE segments. The script skips any file not found.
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

def load_audio(path):
    x, sr = librosa.load(str(path), sr=TARGET_SAMPLE_RATE, mono=True)
    if not len(x):
        raise ValueError("Empty audio")
    if not np.all(np.isfinite(x)):
        raise ValueError("Audio contains NaN/Inf")
    x = x - np.mean(x)
    if not (0 < LOWCUT_FREQ < HIGHCUT_FREQ < sr / 2):
        raise ValueError(f"Invalid filter frequencies for sr={sr}")
    b, a = butter(
        FILTER_ORDER,
        [LOWCUT_FREQ / (sr / 2), HIGHCUT_FREQ / (sr / 2)],
        btype="band",
    )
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
    poly = min(int(SMOOTHING_POLYORDER), win - 1)
    return savgol_filter(env, window_length=win, polyorder=poly)

def regions_from_mask(mask):
    mask = np.asarray(mask, dtype=bool)
    if not mask.size:
        return []
    d = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]

def merge_regions(regions, sr):
    if not regions:
        return []
    gap = max(0, int(round(MERGE_GAP_DURATION * sr)))
    ordered = sorted((int(s), int(e)) for s, e in regions if e > s)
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

def read_annotations(path):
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

def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0

def validate(x, s, e, sr):
    dur = (e - s) / sr
    seg = x[s:e]
    energy = float(np.mean(seg ** 2)) if len(seg) else np.nan
    if s < 0 or e > len(x) or e <= s:
        reason = "invalid_bounds"
    elif not np.isfinite(energy):
        reason = "nonfinite_energy"
    elif dur < MIN_CYCLE_DURATION:
        reason = "too_short"
    elif dur > MAX_CYCLE_DURATION:
        reason = "too_long"
    elif energy < MIN_CYCLE_ENERGY:
        reason = "low_energy"
    else:
        reason = "accepted"
    return reason, dur, energy

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    if not ICBHI_ROOT.exists():
        raise FileNotFoundError(
            f"ICBHI folder not found: {ICBHI_ROOT}\n"
            "Edit ICBHI_ROOT at the top of this script to your actual folder."
        )
    found = {p.name: p for p in ICBHI_ROOT.rglob("*.wav")}
    for name in SAMPLE_FILES:
        wav = found.get(name)
        if wav is None:
            print(f"SKIP (not found): {name}")
            continue
        try:
            x, sr = load_audio(wav)
            env = smooth_envelope(np.abs(hilbert(x)))
            threshold = float(np.mean(env) + ACTIVITY_THRESHOLD_FACTOR * np.std(env))
            raw = regions_from_mask(env >= threshold)
            merged = merge_regions(raw, sr)
            refs = read_annotations(wav.with_suffix(".txt"))
            accepted_count = 0
            for ci, (s, e) in enumerate(merged, 1):
                reason, dur, energy = validate(x, s, e, sr)
                accepted = reason == "accepted"
                accepted_count += int(accepted)
                cand = (s / sr, e / sr)
                max_iou = max((iou(cand, ref) for ref in refs), default=np.nan)
                overlap_refs = sum(iou(cand, ref) > 0 for ref in refs)
                rows.append({
                    "recording": name, "candidate_id": ci,
                    "start_sec": s / sr, "end_sec": e / sr,
                    "duration_sec": dur, "energy": energy,
                    "accepted": accepted, "rejection_reason": reason,
                    "reference_cycles_in_file": len(refs),
                    "max_IoU_with_any_reference": max_iou,
                    "reference_cycles_with_any_overlap": overlap_refs,
                    "activity_threshold": threshold,
                    "raw_region_count": len(raw), "merged_region_count": len(merged),
                })
            if not merged:
                rows.append({
                    "recording": name, "candidate_id": np.nan,
                    "start_sec": np.nan, "end_sec": np.nan,
                    "duration_sec": np.nan, "energy": np.nan,
                    "accepted": False, "rejection_reason": "no_merged_candidates",
                    "reference_cycles_in_file": len(refs),
                    "max_IoU_with_any_reference": np.nan,
                    "reference_cycles_with_any_overlap": 0,
                    "activity_threshold": threshold,
                    "raw_region_count": len(raw), "merged_region_count": 0,
                })
            summary.append({
                "recording": name, "duration_sec": len(x) / sr,
                "reference_cycles": len(refs), "raw_regions": len(raw),
                "merged_regions": len(merged), "accepted_segments": accepted_count,
                "activity_threshold": threshold,
                "accepted_candidate_fraction": accepted_count / len(merged) if merged else 0.0,
            })
            print(
                f"{name}: refs={len(refs)}, raw={len(raw)}, merged={len(merged)}, "
                f"accepted={accepted_count}"
            )
        except Exception as exc:
            print(f"ERROR {name}: {exc}")
            summary.append({"recording": name, "error": repr(exc)})
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "arce_failure_case_candidates.csv", index=False)
    pd.DataFrame(summary).to_csv(OUTPUT_DIR / "arce_failure_case_summary.csv", index=False)
    print(f"\nDiagnostic complete. New files saved in:\n{OUTPUT_DIR}")
    print("No config values or original result files were changed.")

if __name__ == "__main__":
    main()
