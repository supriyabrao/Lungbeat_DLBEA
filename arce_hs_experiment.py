"""
LungBeat-DLBEA: ARCE-HS (Activity-gated, Period-aware Valley Split)
===================================================================

Problem this addresses (from the 920-recording results)
-------------------------------------------------------
- Fixed-window / valley segmentation OVER-segments: ~19,000 segments for 6,898
  reference cycles, tiles silence and noise, and gets its recall by brute force.
- ARCE / ARCE-HA UNDER-segment: ~0.44 segments per reference cycle, because
  back-to-back breaths form one continuous activity region.

ARCE-HS keeps the strengths of each:
  Stage 1  ACTIVITY GATE   ARCE-HA candidate regions (before the max-duration
                           check, so merged multi-breath regions survive to be
                           split) decide WHERE there is respiratory sound, so
                           silence/noise is never segmented (fixes over-segmentation
                           and the precision problem of segmentation).
  Stage 2  PERIOD ESTIMATE The breathing period T of the recording is estimated
                           from the autocorrelation of the smoothed envelope.
  Stage 3  PERIOD-AWARE    Only regions longer than trigger_factor * T are split.
           VALLEY SPLIT    Valleys must be at least period_frac * T apart (so the
                           inspiration/expiration double hump is not split into
                           halves) and at least depth_frac deep relative to the
                           REGION's own envelope level (local, not global).
  Stage 4  FRAGMENT MERGE  Fragments shorter than min_fragment_sec are merged
                           across the shallowest valley (fixes over-splitting).
  Stage 5  FROZEN VALIDATION  Same duration/energy validation as the baseline.

New parameters (all in HSParams): cutoff_hz, decim_hz, period_min_sec,
period_max_sec, min_acf, fallback_period_sec, period_frac, min_split_dist_sec,
trigger_factor, depth_frac, min_fragment_sec.

Evaluation hygiene
------------------
- Annotations are used only for scoring.
- Patients are split deterministically into dev / test halves. The optional
  --sweep tunes ONLY on dev patients; report test-split numbers.
- Extra diagnostics: merged_pred_rate (predictions covering >=2 reference
  cycles) and fragmented_ref_rate (reference cycles cut into >=2 predictions)
  show whether the under/over-segmentation problem is actually fixed.
- Ablation ARCE_HS_no_period (fixed fallback period instead of the estimate).

Keep this file next to arce_ha_experiment.py (it imports the frozen baseline,
ARCE-HA, scoring and bootstrap code from there). Nothing is overwritten:
results go to a new folder.

ARCE-HS is experimental. Do not claim improvement unless the TEST-split metrics
and bootstrap intervals support it. Cycle IoU does not validate silence/noise
rejection; that still needs manually labelled activity/silence clips.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, hilbert

import arce_ha_experiment as base  # frozen baseline, ARCE-HA, scoring, bootstrap

OUTPUT_DIR = base.OUTPUT_DIR.parent / "ARCE_HS_activity_gated_valley_split"

ALG_HS = "ARCE_HS"
ALG_HS_NOPERIOD = "ARCE_HS_no_period"
ALGORITHMS = (
    "ARCE_frozen", "ARCE_HA_hybrid", ALG_HS, ALG_HS_NOPERIOD,
    "ARCE_valley_final", "Fixed_window_reference",
)
PAIRS = (
    (ALG_HS, "ARCE_frozen"),
    (ALG_HS, "ARCE_HA_hybrid"),
    (ALG_HS, ALG_HS_NOPERIOD),
    (ALG_HS, "ARCE_valley_final"),
    (ALG_HS, "Fixed_window_reference"),
)
base.BOOTSTRAP_PAIRS = PAIRS  # used by base.paired_patient_bootstrap


@dataclass(frozen=True)
class HSParams:
    # envelope used for period estimation and valley search
    cutoff_hz: float = 3.0
    decim_hz: float = 20.0
    # breathing-period estimation (autocorrelation)
    period_min_sec: float = 1.0
    period_max_sec: float = 6.0
    min_acf: float = 0.15
    fallback_period_sec: float = 3.0   # used if no reliable period is found
    # splitting
    period_frac: float = 0.6           # min valley spacing = period_frac * T
    min_split_dist_sec: float = 0.5    # absolute floor on valley spacing
    trigger_factor: float = 1.3        # only split regions >= trigger_factor * T
    depth_frac: float = 0.25           # valley prominence / region 90th-pct envelope
    min_fragment_sec: float = 0.8      # shorter fragments are merged away


@dataclass
class Prep:
    sd: np.ndarray          # decimated, low-passed Hilbert envelope
    fs: float               # decimated rate
    period: float | None    # estimated breathing period (s) or None


# ------------------------- algorithm ---------------------------------
def prepare(audio, sr, p: HSParams) -> Prep:
    env = np.abs(hilbert(audio))
    cutoff = min(p.cutoff_hz, 0.45 * sr)
    b, a = butter(2, cutoff / (sr / 2), btype="low")
    smooth = filtfilt(b, a, env)
    k = max(1, int(round(sr / p.decim_hz)))
    sd = smooth[::k].copy()
    fs = sr / k
    return Prep(sd=sd, fs=fs, period=estimate_period(sd, fs, p))


def estimate_period(sd, fs, p: HSParams):
    """Dominant breathing period from the envelope autocorrelation (or None)."""
    n = len(sd)
    max_lag = min(p.period_max_sec, 0.4 * n / fs)
    lo, hi = int(round(p.period_min_sec * fs)), int(round(max_lag * fs))
    if hi - lo < 3:
        return None
    x = sd - sd.mean()
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, nfft)
    acf = np.fft.irfft(f * np.conj(f), nfft)[:n]
    if not np.isfinite(acf[0]) or acf[0] <= 0:
        return None
    acf = acf / acf[0]
    seg = acf[lo:hi + 1]
    peaks, _ = find_peaks(seg)
    if peaks.size == 0:
        return None
    vals = seg[peaks]
    m = float(vals.max())
    if m < p.min_acf:
        return None
    # strongest peak; the (biased) ACF decays with lag, which favours T over 2T
    return (lo + int(peaks[int(np.argmax(vals))])) / fs


def split_valleys(seg, fs, min_dist_sec, depth_frac, min_frag_sec):
    """Internal split indices for one activity region (after fragment merging)."""
    if len(seg) < 3:
        return []
    level = float(np.quantile(seg, 0.9))
    if not np.isfinite(level) or level <= 0:
        return []
    valleys, _ = find_peaks(
        -seg,
        distance=max(1, int(round(min_dist_sec * fs))),
        prominence=max(np.finfo(float).eps, depth_frac * level),
    )
    bounds = [0] + valleys.tolist() + [len(seg)]
    vals = [float(seg[v]) for v in valleys]  # vals[j-1] belongs to bounds[j]
    while len(bounds) > 2:
        durs = np.diff(bounds) / fs
        i = int(np.argmin(durs))
        if durs[i] >= min_frag_sec:
            break
        last = len(durs) - 1
        if i == 0:
            drop = 1
        elif i == last:
            drop = i
        else:  # merge across the shallower valley (higher envelope value)
            drop = i if vals[i - 1] >= vals[i] else i + 1
        del bounds[drop]
        del vals[drop - 1]
    return bounds[1:-1]


def activity_regions(audio, sr):
    """
    ARCE-HA candidate regions (seconds) BEFORE the max-duration check.

    base.arce_ha() drops any merged region longer than MAX_CYCLE_DURATION. A long
    region that merges several breaths is precisely what ARCE-HS must split, so
    the gate here applies only the frozen MIN duration and MIN energy checks.
    The final max-duration check is applied to the split fragments.
    Detection logic is identical to base.arce_ha() up to that point.
    """
    starts, env, rms, flux, frame, _ = base.frame_features(audio, sr)
    env_low, env_high = base.robust_floor_threshold(env)
    rms_low, rms_high = base.robust_floor_threshold(rms)
    _, flux_high = base.robust_floor_threshold(flux)
    seed = (env >= env_high) | (rms >= rms_high)
    continuation = (
        (env >= env_low) | (rms >= rms_low)
        | ((flux >= flux_high) & ((env >= env_low * 0.8) | (rms >= rms_low * 0.8)))
    )
    frame_mask = base.hysteresis_mask(seed, continuation)
    n = len(audio)
    sample_regions = [(int(starts[a]), min(n, int(starts[b - 1]) + frame))
                      for a, b in base.regions_from_mask(frame_mask)]
    raw = base.merge_regions(sample_regions, sr, base.SHORT_HOLE_CLOSE_SEC)
    merged = base.merge_regions(raw, sr, base.MERGE_GAP_SEC)
    gate = []
    for a, b in merged:
        if b > a and (b - a) / sr >= base.MIN_DURATION and float(np.mean(audio[a:b] ** 2)) >= base.MIN_ENERGY:
            gate.append((a / sr, b / sr))
    return gate


def arce_hs(audio, sr, activity, prep: Prep, p: HSParams, use_period=True):
    T = prep.period if (use_period and prep.period) else p.fallback_period_sec
    min_dist = max(p.min_split_dist_sec, p.period_frac * T)
    trigger = p.trigger_factor * T
    n_samples, n_idx = len(audio), len(prep.sd)
    regions = []
    for a0, a1 in activity:
        keep = [(a0, a1)]
        if a1 - a0 >= trigger:
            s = int(np.clip(round(a0 * prep.fs), 0, n_idx))
            e = int(np.clip(round(a1 * prep.fs), 0, n_idx))
            cuts = split_valleys(prep.sd[s:e], prep.fs, min_dist, p.depth_frac, p.min_fragment_sec)
            if cuts:
                times = [a0] + [(s + c) / prep.fs for c in cuts] + [a1]
                keep = list(zip(times[:-1], times[1:]))
        for t0, t1 in keep:
            s0 = int(np.clip(round(t0 * sr), 0, n_samples))
            s1 = int(np.clip(round(t1 * sr), 0, n_samples))
            regions.append((s0, s1))
    return base.validate_regions(regions, audio, sr)


# ----------------------- evaluation helpers --------------------------
def split_of(patient: str) -> str:
    """Deterministic patient-level dev/test split."""
    return "dev" if int(hashlib.md5(patient.encode()).hexdigest(), 16) % 2 == 0 else "test"


def _inter(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def boundary_diagnostics(refs, preds, cover=0.5):
    """merged: predictions covering >=cover of >=2 refs. fragmented: refs holding >=2 predictions."""
    merged = sum(
        1 for pr in preds
        if sum(1 for r in refs if _inter(pr, r) / max(r[1] - r[0], 1e-9) >= cover) >= 2
    )
    fragmented = sum(
        1 for r in refs
        if sum(1 for pr in preds if _inter(pr, r) / max(pr[1] - pr[0], 1e-9) >= cover) >= 2
    )
    return merged, fragmented


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    agg = base.build_aggregate(df)
    extra = (df.groupby(["algorithm", "IoU_threshold"], as_index=False)
             [["n_merged_preds", "n_fragmented_refs"]].sum())
    agg = agg.merge(extra, on=["algorithm", "IoU_threshold"])
    agg["merged_pred_rate"] = agg["n_merged_preds"] / agg["predicted_segments"].replace(0, np.nan)
    agg["fragmented_ref_rate"] = agg["n_fragmented_refs"] / agg["reference_cycles"]
    return agg


def process_recording(job) -> dict:
    wav_str, params_dict = job
    p = HSParams(**params_dict)
    wav = Path(wav_str)
    out = {"recording": None, "metrics": [], "segments": [], "error": None}
    try:
        audio, sr = base.preprocess(wav)
        refs = base.read_refs(wav.with_suffix(".txt"))
        if not refs:
            out["error"] = {"recording": wav.name, "error": "No readable reference annotation"}
            return out
        pid = base.patient_id(wav.name)
        timed = {}

        t0 = time.perf_counter()
        frozen, _, _ = base.arce_frozen(audio, sr)
        timed["ARCE_frozen"] = (frozen, time.perf_counter() - t0)

        t0 = time.perf_counter()
        ha, _ = base.arce_ha(audio, sr)
        t_ha = time.perf_counter() - t0
        timed["ARCE_HA_hybrid"] = (ha, t_ha)

        t0 = time.perf_counter()
        prep = prepare(audio, sr, p)
        gate = activity_regions(audio, sr)
        t_prep = time.perf_counter() - t0
        for name, use_period in ((ALG_HS, True), (ALG_HS_NOPERIOD, False)):
            t0 = time.perf_counter()
            preds = arce_hs(audio, sr, gate, prep, p, use_period)
            # HS runtime includes the activity gate (ARCE-HA) and the envelope prep
            timed[name] = (preds, t_ha + t_prep + time.perf_counter() - t0)

        t0 = time.perf_counter()
        timed["ARCE_valley_final"] = (base.arce_valley_final(audio, sr), time.perf_counter() - t0)
        t0 = time.perf_counter()
        timed["Fixed_window_reference"] = (base.fixed_windows(audio, sr), time.perf_counter() - t0)

        out["recording"] = {
            "recording": wav.name, "patient": pid, "split": split_of(pid),
            "duration_sec": len(audio) / sr, "reference_cycles": len(refs),
            "estimated_period_sec": prep.period,
            "gate_regions": len(gate),
            "gate_regions_over_max_duration": sum(1 for a, b in gate if b - a > base.MAX_DURATION),
            "ha_segments": len(ha), "hs_segments": len(timed[ALG_HS][0]),
            "hs_no_period_segments": len(timed[ALG_HS_NOPERIOD][0]),
        }
        for alg, (preds, runtime) in timed.items():
            merged, fragmented = boundary_diagnostics(refs, preds)
            for thr in base.IOU_THRESHOLDS:
                out["metrics"].append({
                    "recording": wav.name, "patient": pid, "split": split_of(pid),
                    "algorithm": alg, "IoU_threshold": thr,
                    "reference_cycles": len(refs), "predicted_segments": len(preds),
                    **base.score_intervals(refs, preds, thr), "runtime_sec": runtime,
                    "n_merged_preds": merged, "n_fragmented_refs": fragmented,
                })
            for i, (s, e) in enumerate(preds, 1):
                out["segments"].append({
                    "recording": wav.name, "algorithm": alg, "segment_id": i,
                    "start_sec": s, "end_sec": e, "duration_sec": e - s,
                })
    except Exception as exc:
        out["error"] = {"recording": wav.name, "error": repr(exc)}
    return out


# ------------------------------ sweep --------------------------------
SWEEP_GRID = {
    "depth_frac": (0.15, 0.25, 0.35),
    "period_frac": (0.5, 0.6, 0.7),
    "min_fragment_sec": (0.6, 0.8, 1.0),
}


def run_sweep(wavs, out_dir: Path, base_params: HSParams) -> HSParams:
    """Grid search on DEV patients only. The test split is never touched."""
    dev = [w for w in wavs if split_of(base.patient_id(w.name)) == "dev"]
    print(f"Sweep: caching {len(dev)} dev recordings ...", flush=True)
    cache = []
    for w in dev:
        try:
            audio, sr = base.preprocess(w)
            refs = base.read_refs(w.with_suffix(".txt"))
            if not refs:
                continue
            gate = activity_regions(audio, sr)
            cache.append((audio.astype(np.float32), sr, refs, gate, prepare(audio, sr, base_params)))
        except Exception as exc:
            print(f"  sweep skip {w.name}: {exc!r}")

    keys = list(SWEEP_GRID)
    rows = []
    for combo in itertools.product(*SWEEP_GRID.values()):
        p = replace(base_params, **dict(zip(keys, combo)))
        tot = {thr: np.zeros(3) for thr in base.IOU_THRESHOLDS}
        n_pred = n_ref = 0
        for audio, sr, refs, gate, prep in cache:
            preds = arce_hs(audio, sr, gate, prep, p, use_period=True)
            n_pred += len(preds)
            n_ref += len(refs)
            for thr in base.IOU_THRESHOLDS:
                m = base.score_intervals(refs, preds, thr)
                tot[thr] += (m["TP"], m["FP"], m["FN"])
        f1 = {thr: float(2 * t[0] / (2 * t[0] + t[1] + t[2])) if t.sum() else 0.0 for thr, t in tot.items()}
        rows.append({**dict(zip(keys, combo)), **{f"micro_F1_IoU{thr}": v for thr, v in f1.items()},
                     "objective": float(np.mean(list(f1.values()))),
                     "pred_to_ref_ratio": n_pred / max(n_ref, 1)})
    sweep = pd.DataFrame(rows).sort_values("objective", ascending=False)
    sweep.to_csv(out_dir / "sweep_results_dev_only.csv", index=False)
    print("\nTop sweep settings (DEV patients only):")
    print(sweep.head(5).to_string(index=False))
    best = sweep.iloc[0]
    return replace(base_params, **{k: float(best[k]) for k in keys})


# ------------------------------ main ---------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="ARCE-HS experiment")
    ap.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true", help="Tune depth/period/fragment params on DEV patients only.")
    return ap.parse_args()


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

    params = HSParams()
    print("=" * 76)
    print("LUNGBEAT-DLBEA: ARCE-HS (activity-gated, period-aware valley split)")
    print(f"Recordings: {len(wavs)} | workers: {args.workers} | sweep: {args.sweep}")
    print(f"Output: {args.output_dir}")
    print("=" * 76)

    if args.sweep:
        params = run_sweep(wavs, args.output_dir, params)
    print("\nHSParams used:", json.dumps(asdict(params)))

    settings = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "hs_params": asdict(params), "swept": args.sweep,
        "sweep_grid": SWEEP_GRID if args.sweep else None,
        "recordings": len(wavs), "split_rule": "md5(patient_id) % 2 -> dev/test",
        "arce_ha_config": str(base.CONFIG_PATH),
    }
    (args.output_dir / "run_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    jobs = [(str(w), asdict(params)) for w in wavs]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(base._with_progress(pool.map(process_recording, jobs, chunksize=4), len(jobs)))
    else:
        results = list(base._with_progress(map(process_recording, jobs), len(jobs)))

    rec_rows, metric_rows, seg_rows, err_rows = [], [], [], []
    for r in results:
        if r["error"]:
            err_rows.append(r["error"])
            print(f"ERROR {r['error']['recording']}: {r['error']['error']}")
        if r["recording"]:
            rec_rows.append(r["recording"])
            metric_rows.extend(r["metrics"])
            seg_rows.extend(r["segments"])

    out = args.output_dir
    mdf = pd.DataFrame(metric_rows)
    pd.DataFrame(rec_rows).to_csv(out / "per_recording_counts.csv", index=False)
    mdf.to_csv(out / "per_recording_metrics.csv", index=False)
    pd.DataFrame(seg_rows).to_csv(out / "predicted_segments.csv", index=False)
    pd.DataFrame(err_rows).to_csv(out / "processing_errors.csv", index=False)

    if mdf.empty:
        print("No results produced.")
        return

    subsets = {"all": mdf, "dev": mdf[mdf["split"] == "dev"], "test": mdf[mdf["split"] == "test"]}
    agg_parts, boot_parts = [], []
    for name, sub in subsets.items():
        if sub.empty:
            continue
        agg_parts.append(aggregate(sub).assign(split=name))
        if args.n_boot > 0 and name in ("all", "test"):
            boot_parts.append(base.paired_patient_bootstrap(sub, args.n_boot, args.seed).assign(split=name))
    agg = pd.concat(agg_parts, ignore_index=True)
    agg.to_csv(out / "aggregate_metrics_by_split.csv", index=False)

    cols = ["algorithm", "IoU_threshold", "predicted_segments", "micro_precision", "micro_recall",
            "micro_F1", "pred_to_ref_ratio", "merged_pred_rate", "fragmented_ref_rate"]
    for name in ("test", "all"):
        part = agg[agg["split"] == name]
        if not part.empty:
            print(f"\nAGGREGATE ({name.upper()} split; report the TEST numbers)")
            print(part[cols].round(4).to_string(index=False))
    if boot_parts:
        boot = pd.concat(boot_parts, ignore_index=True)
        boot.to_csv(out / "bootstrap_comparison.csv", index=False)
        print("\nPAIRED PATIENT-LEVEL BOOTSTRAP (delta micro-F1, A minus B)")
        print(boot.round(4).to_string(index=False))

    print(f"\nProcessing errors: {len(err_rows)} | outputs: {out}")
    print("ARCE-HS is experimental; claim improvement only if TEST-split metrics + CIs support it.")
    print("Look at merged_pred_rate / fragmented_ref_rate: they show whether the segmentation")
    print("problem (merging or fragmenting cycles) is actually fixed, not just F1.")


if __name__ == "__main__":
    main()
