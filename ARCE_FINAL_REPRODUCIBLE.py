"""ARCE final reproducible diagnostic pipeline for LungBeat_DLBEA.

This is a consolidated, reproducible implementation of the current ARCE
activity-region detector plus a fixed-window baseline and ICBHI annotation
boundary evaluation. It does NOT claim that activity regions are necessarily
physiologically complete respiratory cycles; validate with reference labels.

Requires the project's config.py and packages: numpy, scipy, pandas, librosa,
soundfile. Run from the project folder so config.py is imported correctly.
"""
from __future__ import annotations
import re, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from scipy.signal import butter, filtfilt, hilbert, savgol_filter
from config import (TARGET_SAMPLE_RATE, LOWCUT_FREQ, HIGHCUT_FREQ, FILTER_ORDER,
                    SMOOTHING_WINDOW, SMOOTHING_POLYORDER,
                    ACTIVITY_THRESHOLD_FACTOR, MERGE_GAP_DURATION,
                    MIN_CYCLE_DURATION, MAX_CYCLE_DURATION, MIN_CYCLE_ENERGY)

DATASETS = {
    "Asthma_Detection_V2": Path(r"C:\Users\supri\Desktop\obstructive_a\1\Asthma Detection Dataset Version 2"),
    "RespiratoryDatabase_TR": Path(r"C:\Users\supri\Desktop\obstructive_a\2\RespiratoryDatabase@TR"),
    "ICBHI": Path(r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database\Respiratory_Sound_Database\audio_and_txt_files"),
}
OUTPUT_ROOT = Path(r"C:\Users\supri\Desktop\obstructive_a\normal_vs_arce_final_results")
WINDOW_SEC, HOP_SEC = 2.0, 1.0


def bandpass(audio, sr):
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1: raise ValueError("Audio must be mono (1-D).")
    if x.size == 0: return x
    if not (0 < LOWCUT_FREQ < HIGHCUT_FREQ < sr/2):
        raise ValueError(f"Invalid band-pass settings for sr={sr}: {LOWCUT_FREQ}, {HIGHCUT_FREQ}")
    x = x - np.mean(x)
    b, a = butter(FILTER_ORDER, [LOWCUT_FREQ/(sr/2), HIGHCUT_FREQ/(sr/2)], btype="band")
    # scipy's default filtfilt pad length is 3*max(len(a),len(b)); fail clearly for short clips.
    if len(x) <= 3 * max(len(a), len(b)):
        raise ValueError(f"Audio too short for filtering ({len(x)} samples).")
    y = filtfilt(b, a, x)
    peak = np.max(np.abs(y))
    return y / peak if np.isfinite(peak) and peak > 0 else y


def smooth_envelope(env):
    n = len(env)
    if n < 3 or SMOOTHING_WINDOW < 3: return env.copy()
    win = min(int(SMOOTHING_WINDOW), n if n % 2 else n-1)
    if win % 2 == 0: win -= 1
    if win < 3: return env.copy()
    poly = min(int(SMOOTHING_POLYORDER), win-1)
    if poly < 0: raise ValueError("SMOOTHING_POLYORDER must be nonnegative")
    return savgol_filter(env, window_length=win, polyorder=poly)


def regions_from_mask(mask):
    """Return half-open [start,end) activity intervals, including final-sample runs."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.size: return []
    d = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def merge_regions(regions, sr):
    if not regions: return []
    gap = max(0, int(round(MERGE_GAP_DURATION * sr)))
    ordered = sorted((int(s), int(e)) for s, e in regions if int(e) > int(s))
    if not ordered: return []
    out, s0, e0 = [], *ordered[0]
    for s, e in ordered[1:]:
        if s - e0 <= gap: e0 = max(e0, e)
        else: out.append((s0, e0)); s0, e0 = s, e
    out.append((s0, e0))
    return out


def validate_candidate(audio, s, e, sr):
    if sr <= 0 or s < 0 or e > len(audio) or e <= s:
        return False, "invalid_bounds", np.nan, np.nan
    dur = (e-s)/sr
    seg = audio[s:e]
    energy = float(np.mean(np.square(seg))) if len(seg) else np.nan
    if not np.isfinite(energy): return False, "nonfinite_energy", dur, energy
    if dur < MIN_CYCLE_DURATION: return False, "too_short", dur, energy
    if dur > MAX_CYCLE_DURATION: return False, "too_long", dur, energy
    if energy < MIN_CYCLE_ENERGY: return False, "low_energy", dur, energy
    return True, "accepted", dur, energy


def arce_segments(audio, sr, dataset, recording):
    env = np.abs(hilbert(np.asarray(audio, dtype=np.float64)))
    env = smooth_envelope(env)
    threshold = float(np.mean(env) + ACTIVITY_THRESHOLD_FACTOR*np.std(env))
    mask = env >= threshold
    raw_regions = regions_from_mask(mask)
    merged = merge_regions(raw_regions, sr)
    accepted, diagnostics = [], []
    for i, (s, e) in enumerate(merged, 1):
        ok, reason, dur, energy = validate_candidate(audio, s, e, sr)
        diagnostics.append({"dataset":dataset,"recording":str(recording),"candidate_id":i,
                            "start_sample":s,"end_sample":e,"start_sec":s/sr,"end_sec":e/sr,
                            "duration_sec":dur,"energy":energy,"accepted":ok,"rejection_reason":reason})
        if ok: accepted.append({"start":s,"end":e,"duration_sec":dur,"energy":energy})
    return accepted, len(raw_regions), len(merged), diagnostics


def fixed_windows(audio, sr):
    win, hop = int(round(WINDOW_SEC*sr)), int(round(HOP_SEC*sr))
    n = len(audio)
    if n == 0: return []
    if n <= win: return [{"start":0,"end":n,"duration_sec":n/sr}]
    starts = list(range(0, n-win+1, hop))
    last = n-win
    if starts[-1] + win < n and last not in starts: starts.append(last)
    return [{"start":s,"end":min(s+win,n),"duration_sec":(min(s+win,n)-s)/sr} for s in sorted(set(starts))]


def load_audio(path):
    x, sr = librosa.load(str(path), sr=TARGET_SAMPLE_RATE, mono=True)
    if not len(x): raise ValueError("Empty audio")
    if not np.all(np.isfinite(x)): raise ValueError("NaN/Inf in audio")
    return bandpass(x, int(sr)), int(sr)


def iou(a, b):
    inter = max(0.0, min(a[1], b[1])-max(a[0], b[0]))
    union = max(a[1], b[1])-min(a[0], b[0])
    return inter/union if union > 0 else 0.0


def read_annotations(txt_path):
    try: df = pd.read_csv(txt_path, sep=r"\s+", header=None, comment="#", engine="python")
    except Exception: return []
    if df.shape[1] < 2: return []
    out=[]
    for _, r in df.iterrows():
        try:
            s,e=float(r.iloc[0]),float(r.iloc[1])
            if np.isfinite(s) and np.isfinite(e) and e>s: out.append((s,e))
        except Exception: pass
    return out


def match_intervals(refs, preds, threshold):
    """One-to-one greedy matching in descending IoU; deterministic, transparent protocol."""
    pairs=[]
    for i,r in enumerate(refs):
        for j,p in enumerate(preds):
            v=iou(r,p)
            if v >= threshold: pairs.append((v,i,j))
    pairs.sort(reverse=True)
    used_r, used_p, matches=set(),set(),[]
    for v,i,j in pairs:
        if i not in used_r and j not in used_p:
            used_r.add(i); used_p.add(j); matches.append((i,j,v))
    tp=len(matches); fp=len(preds)-tp; fn=len(refs)-tp
    precision=tp/(tp+fp) if tp+fp else 0.0
    recall=tp/(tp+fn) if tp+fn else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {"TP":tp,"FP":fp,"FN":fn,"precision":precision,"recall":recall,"F1":f1,
            "mean_matched_IoU":float(np.mean([m[2] for m in matches])) if matches else np.nan}, matches


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rec_rows, seg_rows, diag_rows, err_rows, eval_rows = [], [], [], [], []
    print("ARCE FINAL REPRODUCIBLE RUN")
    print(f"Config: threshold={ACTIVITY_THRESHOLD_FACTOR}, smooth={SMOOTHING_WINDOW}, merge_gap={MERGE_GAP_DURATION}, duration={MIN_CYCLE_DURATION}-{MAX_CYCLE_DURATION}, energy={MIN_CYCLE_ENERGY}")
    for ds, root in DATASETS.items():
        print(f"\nDataset: {ds} | {root}")
        if not root.exists():
            err_rows.append({"dataset":ds,"recording":str(root),"error":"Dataset path not found"}); print("  MISSING PATH"); continue
        wavs=sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower()==".wav")
        print(f"WAV files: {len(wavs)}")
        for k, wav in enumerate(wavs,1):
            try:
                audio,sr=load_audio(wav)
                # Time only segmentation functions; shared file loading/filtering excluded from both.
                t=time.perf_counter(); normal=fixed_windows(audio,sr); normal_t=time.perf_counter()-t
                t=time.perf_counter(); arce,nraw,nmerge,diags=arce_segments(audio,sr,ds,wav); arce_t=time.perf_counter()-t
                diag_rows.extend(diags)
                for alg, segs, rt in [("Normal_Fixed_Window",normal,normal_t),("ARCE",arce,arce_t)]:
                    rec_rows.append({"dataset":ds,"recording":str(wav),"algorithm":alg,"segment_count":len(segs),"runtime_sec":rt,"recording_duration_sec":len(audio)/sr,"raw_regions":nraw if alg=="ARCE" else np.nan,"merged_regions":nmerge if alg=="ARCE" else np.nan})
                    for ix,seg in enumerate(segs,1):
                        seg_rows.append({"dataset":ds,"recording":str(wav),"algorithm":alg,"segment_id":ix,
                                         "start_sec":seg["start"]/sr,"end_sec":seg["end"]/sr,
                                         "duration_sec":(seg["end"]-seg["start"])/sr,"energy":seg.get("energy",np.nan)})
                # Reference cycle evaluation where a matching ICBHI .txt exists.
                if ds == "ICBHI":
                    ann=wav.with_suffix(".txt")
                    if ann.exists():
                        refs=read_annotations(ann)
                        for alg,segs in [("ARCE",arce),("Normal_Fixed_Window",normal)]:
                            preds=[(s["start"]/sr,s["end"]/sr) for s in segs]
                            for thr in (0.30,0.50):
                                metrics,_=match_intervals(refs,preds,thr)
                                eval_rows.append({"dataset":ds,"recording":str(wav),"algorithm":alg,"IoU_threshold":thr,"reference_cycles":len(refs),"predicted_segments":len(preds),**metrics})
                if k % 100 == 0: print(f"  processed {k}/{len(wavs)}")
            except Exception as e:
                err_rows.append({"dataset":ds,"recording":str(wav),"error":repr(e)})
                print(f"  ERROR {wav.name}: {e}")
    rec=pd.DataFrame(rec_rows); seg=pd.DataFrame(seg_rows); diag=pd.DataFrame(diag_rows); errors=pd.DataFrame(err_rows); ev=pd.DataFrame(eval_rows)
    rec.to_csv(OUTPUT_ROOT/"recording_comparison.csv",index=False)
    seg.to_csv(OUTPUT_ROOT/"segment_manifest.csv",index=False)
    diag.to_csv(OUTPUT_ROOT/"arce_candidate_diagnostics.csv",index=False)
    errors.to_csv(OUTPUT_ROOT/"processing_errors.csv",index=False)
    ev.to_csv(OUTPUT_ROOT/"ICBHI_reference_evaluation_per_recording.csv",index=False)
    if not rec.empty:
        # Correct aggregation: exactly one recording-level row per recording and algorithm.
        summary=rec.groupby(["dataset","algorithm"],as_index=False).agg(
            recordings=("recording","nunique"), total_segments=("segment_count","sum"),
            mean_segments_per_recording=("segment_count","mean"),
            recordings_with_segments=("segment_count",lambda s:int((s>0).sum())),
            recordings_without_segments=("segment_count",lambda s:int((s==0).sum())),
            mean_runtime_sec=("runtime_sec","mean"),total_runtime_sec=("runtime_sec","sum"))
        if not seg.empty:
            dur=seg.groupby(["dataset","algorithm"],as_index=False).agg(mean_segment_duration_sec=("duration_sec","mean"),median_segment_duration_sec=("duration_sec","median"),min_segment_duration_sec=("duration_sec","min"),max_segment_duration_sec=("duration_sec","max"))
            summary=summary.merge(dur,on=["dataset","algorithm"],how="left")
        summary.to_csv(OUTPUT_ROOT/"dataset_comparison.csv",index=False)
        print("\nDATASET SUMMARY\n",summary.to_string(index=False))
    if not diag.empty:
        reasons=diag.groupby(["dataset","rejection_reason"]).size().rename("candidate_count").reset_index()
        reasons.to_csv(OUTPUT_ROOT/"candidate_reason_summary.csv",index=False)
        print("\nCANDIDATE REASONS\n",reasons.to_string(index=False))
    if not ev.empty:
        overall=ev.groupby(["algorithm","IoU_threshold"],as_index=False).agg(reference_cycles=("reference_cycles","sum"),predicted_segments=("predicted_segments","sum"),TP=("TP","sum"),FP=("FP","sum"),FN=("FN","sum"))
        overall["precision"]=overall.TP/(overall.TP+overall.FP).replace(0,np.nan)
        overall["recall"]=overall.TP/(overall.TP+overall.FN).replace(0,np.nan)
        overall["F1"]=2*overall.precision*overall.recall/(overall.precision+overall.recall)
        overall.to_csv(OUTPUT_ROOT/"ICBHI_reference_evaluation_summary.csv",index=False)
        print("\nICBHI REFERENCE EVALUATION (aggregate counts; see CSV for per-recording results)\n",overall.to_string(index=False))
    print(f"\nFinished. Outputs: {OUTPUT_ROOT}\nProcessing errors: {len(errors)}")
    print("Research note: fixed windows are a segmentation baseline, not an equivalent respiratory-cycle detector. Report this distinction and use reference annotations for cycle-boundary claims.")

if __name__ == "__main__": main()
