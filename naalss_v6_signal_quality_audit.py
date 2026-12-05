#!/usr/bin/env python3
"""NAALSS v6: activity segmentation + whole-recording signal-integrity audit.

This version deliberately preserves the v3 event detector while adding evidence
needed for the next research iteration: per-event acoustic features and plots
showing candidates/episodes against the waveform and log-RMS envelope.

Outputs:
  naalss_candidate_manifest.csv
  naalss_episode_manifest.csv
  candidate_features.csv
  recording_diagnostics.csv
  fixed_window_manifest.csv
  processing_errors.csv
  audit_plots/<recording>_audit.png
  run_summary.json

Candidate intervals are activity proposals, not verified respiratory cycles.
Do not claim cycle-level accuracy until reference boundaries are available.

Dependencies: numpy, scipy, soundfile, pandas, matplotlib
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
from scipy.ndimage import median_filter, binary_closing

EPS = 1e-12
VERSION = "NAALSS_v6_signal_quality_audit"


def to_mono(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        x = x / (peak + EPS)
    return x


def merge_intervals(intervals, max_gap_s):
    if not intervals:
        return []
    intervals = sorted((float(a), float(b)) for a, b in intervals if b > a)
    out = [list(intervals[0])]
    for a, b in intervals[1:]:
        if a - out[-1][1] <= max_gap_s:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def fixed_windows(duration_s, window_s=1.0, overlap=0.0):
    if duration_s <= 0:
        return []
    step = max(0.01, window_s * (1.0 - overlap))
    starts = np.arange(0.0, duration_s, step)
    return [(float(s), float(min(duration_s, s + window_s)))
            for s in starts if min(duration_s, s + window_s) - s >= 0.05]


def frame_features(x, sr, frame_ms=25.0, hop_ms=10.0,
                   low_hz=80.0, high_hz=1800.0):
    duration = len(x) / float(sr) if sr else 0.0
    if sr <= 0 or len(x) < max(32, int(sr * 0.10)):
        return None, {"duration_s": duration, "reason": "recording_too_short"}
    nyq = sr / 2.0
    lo = max(20.0, min(float(low_hz), nyq * 0.40))
    hi = min(float(high_hz), nyq * 0.95)
    if hi > lo * 1.15 and len(x) > 64:
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
        try:
            xf = signal.sosfiltfilt(sos, x)
        except ValueError:
            xf = signal.sosfilt(sos, x)
    else:
        xf = x.copy()
    frame = max(16, int(round(sr * frame_ms / 1000.0)))
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    if len(xf) < frame:
        xf = np.pad(xf, (0, frame - len(xf)))
    starts = np.arange(0, max(1, len(xf) - frame + 1), hop, dtype=int)
    win = np.hanning(frame)
    rms = np.empty(len(starts), dtype=float)
    flux = np.zeros(len(starts), dtype=float)
    prev = None
    for k, start in enumerate(starts):
        z = xf[start:start + frame]
        if len(z) < frame:
            z = np.pad(z, (0, frame - len(z)))
        rms[k] = np.sqrt(np.mean(z * z) + EPS)
        spec = np.abs(np.fft.rfft(z * win))
        log_spec = np.log1p(spec)
        if prev is not None:
            flux[k] = float(np.mean(np.maximum(log_spec - prev, 0.0)))
        prev = log_spec
    feats = (xf, starts, frame, hop, np.log(rms + EPS), flux, duration)
    return feats, {"reason": "ok"}


def detect_activity_events(x, sr, min_duration=0.08, max_duration=2.5,
                           frame_ms=25.0, hop_ms=10.0, merge_gap=0.06,
                           threshold_scale=1.7, pad_s=0.02):
    feats, base_diag = frame_features(x, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    if feats is None:
        return [], None, base_diag
    xf, starts, frame, hop, log_rms, flux, duration = feats
    hop_s = hop / float(sr)
    smooth_n = max(3, int(round(0.05 / hop_s)) | 1)
    smooth = median_filter(log_rms, size=smooth_n, mode="nearest")
    local_n = max(9, int(round(0.80 / hop_s)) | 1)
    local_floor = median_filter(smooth, size=local_n, mode="nearest")
    local_dev = median_filter(np.abs(smooth - local_floor), size=local_n, mode="nearest")
    local_scale = np.maximum(1.4826 * local_dev, 0.08)
    global_med = float(np.median(smooth))
    global_mad = max(float(1.4826 * np.median(np.abs(smooth - global_med))), 0.08)
    q20, q85 = np.quantile(smooth, [0.20, 0.85])
    global_guard = float(max(global_med + 0.45 * global_mad,
                             q20 + 0.08 * max(0.0, q85 - q20)))
    high_thr = np.maximum(local_floor + threshold_scale * local_scale, global_guard)
    low_thr = np.maximum(local_floor + 0.70 * local_scale, global_guard - 0.50 * global_mad)
    fmed = float(np.median(flux))
    fmad = max(float(1.4826 * np.median(np.abs(flux - fmed))), EPS)
    flux_active = flux > fmed + 2.5 * fmad
    seed = smooth >= high_thr
    support = (smooth >= low_thr) | (flux_active & (smooth >= low_thr - 0.20 * local_scale))
    active = np.zeros(len(seed), dtype=bool)
    i = 0
    while i < len(seed):
        if not seed[i]:
            i += 1
            continue
        left = i
        while left > 0 and support[left - 1]:
            left -= 1
        right = i + 1
        while right < len(seed) and support[right]:
            right += 1
        active[left:right] = True
        i = right
    close_n = max(1, int(round(max(0.0, merge_gap) / hop_s)))
    if close_n > 1:
        active = binary_closing(active, structure=np.ones(close_n, dtype=bool))
    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    starts_i = np.flatnonzero(edges == 1)
    ends_i = np.flatnonzero(edges == -1)
    raw, rejected_short = [], 0
    for a, b in zip(starts_i, ends_i):
        st = max(0.0, starts[a] / sr - pad_s)
        en_idx = min(b - 1, len(starts) - 1)
        en = min(duration, (starts[en_idx] + frame) / sr + pad_s)
        if en <= st:
            continue
        if en - st < min_duration:
            rejected_short += 1
            continue
        raw.append((float(st), float(en)))
    raw = merge_intervals(raw, 0.005)
    candidates = []
    for st, en in raw:
        cur = st
        while en - cur > max_duration:
            candidates.append((cur, cur + max_duration))
            cur += max_duration
        if en - cur >= min_duration:
            candidates.append((cur, en))
        elif en > cur:
            rejected_short += 1
    diag = {
        "duration_s": float(duration), "n_frames": int(len(starts)),
        "threshold_log_rms": float(np.median(high_thr)),
        "median_log_rms": global_med, "mad_log_rms": global_mad,
        "candidate_count": len(candidates), "rejected_short_count": int(rejected_short),
        "reason": "ok" if candidates else "no_candidates", "algorithm_version": VERSION,
        "frame_hop_s": round(hop_s, 6),
    }
    plot_data = {"filtered": xf, "starts": starts, "frame": frame, "hop": hop,
                 "smooth_log_rms": smooth, "high_threshold": high_thr,
                 "low_threshold": low_thr, "flux": flux}
    return candidates, plot_data, diag


def _spectrum_features(seg, sr):
    """Compute robust spectrum descriptors without injecting an arbitrary PSD floor."""
    seg = np.asarray(seg, dtype=np.float64)
    if seg.size < 16 or sr <= 0:
        return {
            "spectral_centroid_hz": float("nan"),
            "spectral_bandwidth_hz": float("nan"),
            "spectral_flatness": float("nan"),
            "power_0_80": float("nan"),
            "power_80_500": float("nan"),
            "power_500_1500": float("nan"),
            "power_1500_nyquist": float("nan"),
        }
    nperseg = min(seg.size, max(64, int(round(sr * 0.04))))
    freqs, psd = signal.welch(seg, fs=sr, nperseg=nperseg, detrend="constant")
    psd = np.maximum(np.nan_to_num(psd, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    total = float(np.sum(psd))
    if not np.isfinite(total) or total <= np.finfo(float).tiny:
        centroid = bandwidth = flatness = float("nan")
    else:
        centroid = float(np.sum(freqs * psd) / total)
        bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd) / total))
        # Tiny floor used only inside the logarithm, not for band power or centroid.
        log_floor = np.finfo(float).tiny
        flatness = float(np.exp(np.mean(np.log(np.maximum(psd, log_floor)))) /
                         max(float(np.mean(psd)), log_floor))
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else float(sr)
    nyq = float(sr) / 2.0

    def band_power(low, high):
        mask = (freqs >= low) & (freqs < high)
        if not np.any(mask):
            return 0.0
        return float(np.sum(psd[mask]) * df)

    return {
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_flatness": flatness,
        "power_0_80": band_power(0.0, min(80.0, nyq)),
        "power_80_500": band_power(80.0, min(500.0, nyq)),
        "power_500_1500": band_power(500.0, min(1500.0, nyq)),
        "power_1500_nyquist": band_power(1500.0, nyq + 1e-9),
    }


def event_features(x, sr, start_s, end_s, plot_data, diag):
    """Report raw and detector-bandpassed features separately.

    Event boundaries are detected from the band-passed signal. To keep descriptors
    consistent with the detector, the primary spectral fields use that same
    band-passed signal. Raw-spectrum fields are retained to reveal low-frequency
    contamination rather than silently mixing the two representations.
    """
    left = max(0, min(len(x), int(round(start_s * sr))))
    right = max(left + 1, min(len(x), int(round(end_s * sr))))
    raw_seg = np.asarray(x[left:right], dtype=np.float64)
    filtered_source = np.asarray(plot_data.get("filtered", x), dtype=np.float64)
    filt_seg = filtered_source[left:right]
    if not raw_seg.size or not filt_seg.size:
        return {}

    raw_rms = float(np.sqrt(np.mean(raw_seg * raw_seg) + EPS))
    filtered_rms = float(np.sqrt(np.mean(filt_seg * filt_seg) + EPS))
    peak = float(np.max(np.abs(raw_seg)))
    crest = peak / (raw_rms + EPS)
    zcr_raw = float(np.mean(np.abs(np.diff(np.signbit(raw_seg))))) if len(raw_seg) > 1 else 0.0
    zcr_filtered = float(np.mean(np.abs(np.diff(np.signbit(filt_seg))))) if len(filt_seg) > 1 else 0.0

    raw_spec = _spectrum_features(raw_seg, sr)
    filt_spec = _spectrum_features(filt_seg, sr)
    frame_times = (plot_data["starts"] + plot_data["frame"] / 2.0) / sr
    inside = (frame_times >= start_s) & (frame_times <= end_s)
    event_log_rms = (float(np.median(plot_data["smooth_log_rms"][inside]))
                     if np.any(inside) else float("nan"))
    med_log = float(diag.get("median_log_rms", np.nan))
    contrast_db = (float((event_log_rms - med_log) * 20.0 / np.log(10.0))
                   if np.isfinite(event_log_rms) and np.isfinite(med_log) else float("nan"))
    flux = plot_data["flux"][inside] if np.any(inside) else np.array([])

    raw_total = raw_spec["power_0_80"] + raw_spec["power_80_500"] + raw_spec["power_500_1500"] + raw_spec["power_1500_nyquist"]
    raw_low_fraction = (raw_spec["power_0_80"] / raw_total) if raw_total > np.finfo(float).tiny else float("nan")
    return {
        "rms": raw_rms,
        "rms_dbfs": 20.0 * float(np.log10(raw_rms + EPS)),
        "bandpass_rms": filtered_rms,
        "bandpass_rms_dbfs": 20.0 * float(np.log10(filtered_rms + EPS)),
        "peak_abs": peak,
        "crest_factor": crest,
        "zero_crossing_rate": zcr_raw,
        "bandpass_zero_crossing_rate": zcr_filtered,
        # Primary descriptors now match the filtered signal used for segmentation.
        "spectral_centroid_hz": filt_spec["spectral_centroid_hz"],
        "spectral_bandwidth_hz": filt_spec["spectral_bandwidth_hz"],
        "spectral_flatness": filt_spec["spectral_flatness"],
        "power_0_80": filt_spec["power_0_80"],
        "power_80_500": filt_spec["power_80_500"],
        "power_500_1500": filt_spec["power_500_1500"],
        "power_1500_nyquist": filt_spec["power_1500_nyquist"],
        # Raw signal descriptors are explicitly labelled for comparison.
        "raw_spectral_centroid_hz": raw_spec["spectral_centroid_hz"],
        "raw_spectral_bandwidth_hz": raw_spec["spectral_bandwidth_hz"],
        "raw_spectral_flatness": raw_spec["spectral_flatness"],
        "raw_power_0_80": raw_spec["power_0_80"],
        "raw_power_80_500": raw_spec["power_80_500"],
        "raw_power_500_1500": raw_spec["power_500_1500"],
        "raw_power_1500_nyquist": raw_spec["power_1500_nyquist"],
        "raw_power_fraction_below_80_hz": raw_low_fraction,
        "energy_contrast_vs_recording_median_db": contrast_db,
        "mean_spectral_flux": float(np.mean(flux)) if flux.size else float("nan"),
    }



def signal_quality_features(x, sr, filtered):
    """Whole-recording spectral and amplitude diagnostics.

    Unlike event-level PSDs, these statistics use the complete waveform to reduce
    short-window boundary leakage. They are QC indicators, not a noise classifier.
    """
    x = np.asarray(x, dtype=np.float64)
    filtered = np.asarray(filtered, dtype=np.float64)
    if x.size == 0 or sr <= 0:
        return {"signal_quality_flag": "invalid_audio"}

    def rms(z):
        return float(np.sqrt(np.mean(np.square(z)) + EPS)) if z.size else float("nan")

    raw_rms = rms(x)
    ac = x - float(np.mean(x))
    ac_rms = rms(ac)
    filtered_rms = rms(filtered)
    dc_ratio = abs(float(np.mean(x))) / (raw_rms + EPS)
    clip_fraction = float(np.mean(np.abs(x) >= 0.999)) if x.size else 0.0
    nyq = float(sr) / 2.0

    def whole_spectrum(z):
        z = np.asarray(z, dtype=np.float64)
        if z.size < 32:
            return None
        nperseg = min(z.size, max(256, int(round(sr * 0.5))))
        freqs, psd = signal.welch(
            z, fs=sr, window="hann", nperseg=nperseg,
            noverlap=nperseg // 2, detrend="constant",
            scaling="density", average="mean"
        )
        psd = np.maximum(np.nan_to_num(psd, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else float(sr)
        band_edges = [
            ("0_80", 0.0, min(80.0, nyq)),
            ("80_500", 80.0, min(500.0, nyq)),
            ("500_1500", 500.0, min(1500.0, nyq)),
            ("1500_nyquist", 1500.0, nyq + 1e-9),
        ]
        powers = {}
        for label, lo, hi in band_edges:
            mask = (freqs >= lo) & (freqs < hi)
            powers[label] = float(np.sum(psd[mask]) * df) if np.any(mask) else 0.0
        total = sum(powers.values())
        if total <= np.finfo(float).tiny:
            fractions = {k: float("nan") for k in powers}
        else:
            fractions = {k: v / total for k, v in powers.items()}
        target = (freqs >= 20.0) & (freqs <= min(1800.0, nyq))
        peak_hz = float(freqs[target][np.argmax(psd[target])]) if np.any(target) else float("nan")
        return {
            **{f"power_{k}": v for k, v in powers.items()},
            **{f"power_fraction_{k}": v for k, v in fractions.items()},
            "spectral_centroid_hz": float(np.sum(freqs * psd) / (np.sum(psd) + EPS)),
            "dominant_frequency_20_1800_hz": peak_hz,
        }

    raw_spec = whole_spectrum(ac)
    filtered_spec = whole_spectrum(filtered)
    raw_spec = raw_spec or {}
    filtered_spec = filtered_spec or {}

    raw_low_frac = raw_spec.get("power_fraction_0_80", float("nan"))
    filtered_low_frac = filtered_spec.get("power_fraction_0_80", float("nan"))
    flags = []
    if np.isfinite(raw_low_frac) and raw_low_frac >= 0.80:
        flags.append("raw_signal_low_frequency_dominant")
    if np.isfinite(filtered_low_frac) and filtered_low_frac >= 0.15:
        flags.append("check_filtered_low_band_residual")
    if dc_ratio >= 0.05:
        flags.append("large_dc_offset")
    if clip_fraction >= 0.001:
        flags.append("possible_clipping")
    if not flags:
        flags.append("no_basic_qc_flag")
    attenuation_db = 20.0 * np.log10((filtered_rms + EPS) / (ac_rms + EPS))
    return {
        "mean_amplitude": float(np.mean(x)),
        "raw_rms": raw_rms,
        "ac_rms_after_mean_removal": ac_rms,
        "filtered_rms": filtered_rms,
        "dc_offset_to_raw_rms_ratio": dc_ratio,
        "clipped_sample_fraction": clip_fraction,
        "filtered_to_ac_rms_db": float(attenuation_db),
        **{f"raw_{k}": v for k, v in raw_spec.items()},
        **{f"filtered_{k}": v for k, v in filtered_spec.items()},
        "signal_quality_flag": ";".join(flags),
    }


def save_audit_plot(plot_path, x, sr, candidates, episodes, plot_data, rel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    duration = len(x) / float(sr)
    # Use raw waveform at at most ~50k points so plots stay small and legible.
    stride = max(1, int(np.ceil(len(x) / 50000)))
    tx = np.arange(0, len(x), stride) / float(sr)
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2.1, 1.4, 0.8]})
    axes[0].plot(tx, x[::stride], linewidth=0.45)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(f"NAALSS v5 audit: {rel}")
    axes[0].grid(True, alpha=0.2)
    frame_times = (plot_data["starts"] + plot_data["frame"] / 2.0) / sr
    log_db = plot_data["smooth_log_rms"] * (20.0 / np.log(10.0))
    high_db = plot_data["high_threshold"] * (20.0 / np.log(10.0))
    low_db = plot_data["low_threshold"] * (20.0 / np.log(10.0))
    axes[1].plot(frame_times, log_db, label="smoothed log-RMS (dB scale)", linewidth=1.0)
    axes[1].plot(frame_times, high_db, label="activation threshold", linewidth=0.8)
    axes[1].plot(frame_times, low_db, label="deactivation threshold", linewidth=0.8)
    axes[1].set_ylabel("Envelope / threshold")
    axes[1].legend(loc="upper right", fontsize=8, ncol=3)
    axes[1].grid(True, alpha=0.2)
    # Interval lanes: candidate and episode intervals are separate visual rows.
    axes[2].set_ylim(-0.2, 2.2)
    for st, en in candidates:
        axes[2].plot([st, en], [1.5, 1.5], linewidth=5, solid_capstyle="butt")
    for st, en in episodes:
        axes[2].plot([st, en], [0.5, 0.5], linewidth=5, solid_capstyle="butt")
    axes[2].set_yticks([0.5, 1.5], labels=["Episodes", "Candidates"])
    axes[2].set_xlabel("Time (s)")
    axes[2].set_xlim(0, duration)
    axes[2].grid(True, axis="x", alpha=0.2)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=130)
    plt.close(fig)


def write_clips(out_dir, prefix, recording_rel, x, sr, intervals, rows, method):
    rel = Path(recording_rel)
    for idx, (st, en) in enumerate(intervals, 1):
        s0 = max(0, min(len(x), int(round(st * sr))))
        s1 = max(s0, min(len(x), int(round(en * sr))))
        dest = out_dir / "audio_segments" / prefix / rel.parent / rel.stem / f"{rel.stem}_{prefix}_{idx:04d}.wav"
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), x[s0:s1], sr)
        rows.append({"recording": recording_rel, "segment_id": idx,
                     "start_s": round(st, 6), "end_s": round(en, 6),
                     "duration_s": round(en-st, 6), "method": method})


def main():
    ap = argparse.ArgumentParser(description="NAALSS v6 whole-recording signal-integrity audit and candidate feature review")
    ap.add_argument("--input", required=True, help="Folder containing source WAV recordings")
    ap.add_argument("--output", required=True, help="Output folder")
    ap.add_argument("--recursive", action="store_true", help="Search recursively")
    ap.add_argument("--limit", type=int, default=0, help="Max recordings; 0 means all")
    ap.add_argument("--min-duration", type=float, default=0.08, help="Minimum candidate duration (s)")
    ap.add_argument("--max-duration", type=float, default=2.5, help="Maximum candidate duration (s)")
    ap.add_argument("--event-merge-gap", type=float, default=0.06, help="Close tiny activity-mask gaps (s)")
    ap.add_argument("--episode-merge-gap", type=float, default=0.25, help="Merge candidates into episodes when gap is <= this (s)")
    ap.add_argument("--fixed-window", type=float, default=1.0, help="Fixed window length (s)")
    ap.add_argument("--fixed-overlap", type=float, default=0.0, help="Fixed-window overlap [0,1)")
    ap.add_argument("--no-plots", action="store_true", help="Skip audit PNGs")
    ap.add_argument("--no-clips", action="store_true", help="Do not write individual segment WAV files")
    args = ap.parse_args()
    if args.min_duration <= 0 or args.max_duration < args.min_duration:
        raise SystemExit("Require 0 < --min-duration <= --max-duration")
    if args.event_merge_gap < 0 or args.episode_merge_gap < 0:
        raise SystemExit("Merge gaps must be >= 0")
    if args.fixed_window <= 0 or not 0 <= args.fixed_overlap < 1:
        raise SystemExit("Require --fixed-window > 0 and --fixed-overlap in [0,1)")
    inp = Path(args.input).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    if not inp.exists() or not inp.is_dir():
        raise SystemExit(f"Input folder does not exist or is not a directory: {inp}")
    out.mkdir(parents=True, exist_ok=True)
    source_iter = inp.rglob("*") if args.recursive else inp.glob("*")
    files = sorted(p for p in source_iter if p.is_file() and p.suffix.lower() == ".wav" and out not in p.parents)
    if args.limit > 0:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"No WAV recordings found in {inp}; use --recursive if needed")

    diagnostics, cand_rows, episode_rows, fixed_rows, feature_rows, signal_quality_rows, errors, plot_warnings = [], [], [], [], [], [], [], []
    for idx, path in enumerate(files, 1):
        try:
            x, sr = sf.read(str(path), always_2d=False)
            x = to_mono(x)
            if sr <= 0 or len(x) == 0:
                raise ValueError("empty audio or invalid sample rate")
            duration = len(x) / float(sr)
            rel = str(path.relative_to(inp))
            candidates, plot_data, diag = detect_activity_events(
                x, sr, min_duration=args.min_duration, max_duration=args.max_duration,
                merge_gap=args.event_merge_gap)
            if plot_data is None:
                raise ValueError(diag.get("reason", "could not extract frame features"))
            quality_row = {
                "recording": rel,
                "sample_rate_hz": int(sr),
                "duration_s": round(duration, 6),
                **signal_quality_features(x, sr, plot_data["filtered"]),
            }
            signal_quality_rows.append(quality_row)
            episodes = merge_intervals(candidates, args.episode_merge_gap)
            fixed = fixed_windows(duration, args.fixed_window, args.fixed_overlap)
            diag_row = {
                "recording": rel, "sample_rate_hz": int(sr), "duration_s": round(duration, 6),
                "candidate_segments": len(candidates), "merged_episodes": len(episodes), "fixed_windows": len(fixed),
                "median_candidate_duration_s": round(float(np.median([b-a for a,b in candidates])), 6) if candidates else np.nan,
                "median_episode_duration_s": round(float(np.median([b-a for a,b in episodes])), 6) if episodes else np.nan,
                "median_inter_candidate_gap_s": round(float(np.median([candidates[i+1][0]-candidates[i][1] for i in range(len(candidates)-1)])), 6) if len(candidates)>1 else np.nan,
                **diag,
            }
            diagnostics.append(diag_row)
            for layer, intervals, rows, label in [
                ("candidate", candidates, cand_rows, "NAALSS_v6_candidate_activity"),
                ("episode", episodes, episode_rows, "NAALSS_v6_merged_activity_episode")]:
                for j, (st, en) in enumerate(intervals, 1):
                    row = {"recording": rel, "segment_id": j, "start_s": round(st, 6),
                           "end_s": round(en, 6), "duration_s": round(en-st, 6), "method": label}
                    rows.append(row)
                    if layer == "candidate":
                        feature_rows.append({**row, **event_features(x, sr, st, en, plot_data, diag)})
            for j, (st, en) in enumerate(fixed, 1):
                fixed_rows.append({"recording": rel, "segment_id": j, "start_s": round(st, 6),
                                   "end_s": round(en, 6), "duration_s": round(en-st, 6), "method": "fixed_window"})
            relpath = Path(rel)
            safe_stem = relpath.with_suffix("")
            plot_path = out / "audit_plots" / safe_stem.parent / f"{safe_stem.name}_audit.png"
            if not args.no_plots:
                try:
                    save_audit_plot(plot_path, x, sr, candidates, episodes, plot_data, rel)
                except Exception as plot_exc:
                    # Plot failures must not invalidate successful audio processing.
                    plot_warnings.append({"recording": rel, "warning": repr(plot_exc)})
            if not args.no_clips:
                write_clips(out, "candidate", rel, x, sr, candidates, [], "NAALSS_v6_candidate_activity")
                write_clips(out, "episode", rel, x, sr, episodes, [], "NAALSS_v6_merged_activity_episode")
            if idx % 25 == 0:
                print(f"Processed {idx}/{len(files)} recordings...")
        except Exception as exc:
            errors.append({"recording": str(path), "error": repr(exc)})

    pd.DataFrame(diagnostics).to_csv(out / "recording_diagnostics.csv", index=False)
    manifest_cols = ["recording", "segment_id", "start_s", "end_s", "duration_s", "method"]
    pd.DataFrame(cand_rows, columns=manifest_cols).to_csv(out / "naalss_candidate_manifest.csv", index=False)
    pd.DataFrame(episode_rows, columns=manifest_cols).to_csv(out / "naalss_episode_manifest.csv", index=False)
    pd.DataFrame(fixed_rows, columns=manifest_cols).to_csv(out / "fixed_window_manifest.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(out / "candidate_features.csv", index=False)
    pd.DataFrame(signal_quality_rows).to_csv(out / "signal_quality.csv", index=False)
    pd.DataFrame(errors, columns=["recording", "error"]).to_csv(out / "processing_errors.csv", index=False)
    pd.DataFrame(plot_warnings, columns=["recording", "warning"]).to_csv(out / "plot_warnings.csv", index=False)
    summary = {
        "algorithm_version": VERSION, "input": str(inp), "output": str(out),
        "recordings_found": len(files), "recordings_processed": len(diagnostics), "errors": len(errors),
        "candidate_activity_segments": len(cand_rows), "merged_activity_episodes": len(episode_rows),
        "fixed_windows": len(fixed_rows), "fixed_window_s": args.fixed_window,
        "fixed_overlap": args.fixed_overlap, "min_duration_s": args.min_duration,
        "event_merge_gap_s": args.event_merge_gap, "episode_merge_gap_s": args.episode_merge_gap,
        "plots_written": (int(len(diagnostics)) - len(plot_warnings)) if not args.no_plots else 0,
        "plot_warnings": len(plot_warnings),
        "candidate_features_written": len(feature_rows),
        "signal_quality_rows_written": len(signal_quality_rows),
        "note": "Whole-recording signal-integrity metrics are QC flags only, not a validated noise classifier. Candidate activity intervals are not verified respiratory cycles; reference annotations are required for accuracy claims."
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nResults saved to: {out}")

if __name__ == "__main__":
    main()
