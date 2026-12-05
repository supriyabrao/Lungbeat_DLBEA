#!/usr/bin/env python3
"""NAALSS v7: adaptive activity segmentation that is benchmarked against fixed windows.

What changed relative to v6 (the thresholding core is kept; the post-processing is new):

  1. Valley splitting: merged activity regions are split at deep envelope valleys
     (--split-depth-db), so back-to-back inspiration/expiration bursts become separate
     candidates instead of one blob.
  2. Valley-aware max-duration cuts: overlong events are cut at the quietest point near the
     limit, not at an arbitrary multiple of max_duration.
  3. Optional boundary refinement (--boundary-level, OFF by default): snaps start/end to where
     the envelope crosses a fraction of the event's own peak-above-floor level.
  4. Per-candidate SNR (peak vs local floor) is always reported; dropping weak candidates is
     optional (--min-snr-db, OFF by default).
  5. Respiratory periodicity estimate per recording (envelope autocorrelation), reported as a
     diagnostic only.
  6. Fixed-window comparison, two ways:
       - reference-free: fraction of fixed windows that straddle an activity boundary
         ("mixed" windows) and the fraction of fixed-window time that is inactive.
       - reference-based (--reference CSV): event-level P/R/F1, boundary error, and frame-level
         F1 for NAALSS vs fixed windows. Fixed windows are given ORACLE gating (any window that
         overlaps a reference event counts as a positive), which is generous to the baseline.
  7. Vectorised/chunked frame features (much faster than the v6 per-frame loop).

Reference CSV columns: recording,start_s,end_s  (recording = path relative to --input, or file name)

Outputs: naalss_candidate_manifest.csv, naalss_episode_manifest.csv, candidate_features.csv,
recording_diagnostics.csv, signal_quality.csv, fixed_window_manifest.csv, processing_errors.csv,
plot_warnings.csv, audit_plots/, run_summary.json, and with --reference:
evaluation_summary.json, evaluation_per_recording.csv.

Candidate intervals are activity proposals, not verified respiratory cycles. Do not claim
cycle-level accuracy, or superiority over fixed windows, without reference annotations.

Dependencies: numpy, scipy, soundfile, pandas, matplotlib
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
from scipy.ndimage import median_filter, binary_closing, label

EPS = 1e-12
VERSION = "NAALSS_v7_adaptive_boundaries"
NEPER_TO_DB = 20.0 / np.log(10.0)  # log_rms is natural-log amplitude


# ----------------------------------------------------------------------------- utilities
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


def overlap_s(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def covered_fraction(win, intervals):
    """Fraction of `win` covered by the union of (sorted, non-overlapping) intervals."""
    length = win[1] - win[0]
    if length <= 0:
        return 0.0
    return min(1.0, sum(overlap_s(win, iv) for iv in intervals) / length)


# ----------------------------------------------------------------------------- frame features
def frame_features(x, sr, frame_ms=25.0, hop_ms=10.0, low_hz=80.0, high_hz=1800.0, chunk=2048):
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
    view = np.lib.stride_tricks.sliding_window_view(xf, frame)
    rms = np.empty(len(starts))
    flux = np.zeros(len(starts))
    prev_last = None
    for c0 in range(0, len(starts), chunk):
        idx = starts[c0:c0 + chunk]
        z = view[idx]
        rms[c0:c0 + len(idx)] = np.sqrt(np.mean(z * z, axis=1) + EPS)
        log_spec = np.log1p(np.abs(np.fft.rfft(z * win, axis=1)))
        d = np.empty(len(idx))
        if prev_last is not None:
            d[0] = np.mean(np.maximum(log_spec[0] - prev_last, 0.0))
        else:
            d[0] = 0.0
        if len(idx) > 1:
            d[1:] = np.mean(np.maximum(log_spec[1:] - log_spec[:-1], 0.0), axis=1)
        flux[c0:c0 + len(idx)] = d
        prev_last = log_spec[-1]
    return (xf, starts, frame, hop, np.log(rms + EPS), flux, duration), {"reason": "ok"}


# ----------------------------------------------------------------------------- detector
def _split_at_valleys(smooth, a, b, min_dist, depth_neper):
    """Split frame range [a,b) at deep envelope valleys. Returns list of (a,b)."""
    seg = smooth[a:b]
    if len(seg) < 2 * min_dist:
        return [(a, b)]
    peaks, _ = signal.find_peaks(seg, prominence=depth_neper, distance=max(1, min_dist))
    if len(peaks) < 2:
        return [(a, b)]
    cuts = []
    for p, q in zip(peaks[:-1], peaks[1:]):
        cuts.append(a + p + int(np.argmin(seg[p:q + 1])))
    edges = [a] + cuts + [b]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]


def _cap_duration(smooth, a, b, max_frames):
    """Cut overlong ranges at the quietest frame in the last 40% before the limit."""
    out = []
    while b - a > max_frames:
        lo = a + int(0.6 * max_frames)
        hi = a + max_frames
        cut = lo + int(np.argmin(smooth[lo:hi]))
        out.append((a, cut))
        a = cut
    out.append((a, b))
    return out


def detect_activity_events(x, sr, min_duration=0.08, max_duration=2.5, frame_ms=25.0,
                           hop_ms=10.0, merge_gap=0.06, threshold_scale=1.7, pad_s=0.01,
                           split_depth_db=6.0, split_min_dist_s=0.15, boundary_level=0.0,
                           max_boundary_shift_s=0.10, min_snr_db=0.0):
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
    global_guard = float(max(global_med + 0.45 * global_mad, q20 + 0.08 * max(0.0, q85 - q20)))
    high_thr = np.maximum(local_floor + threshold_scale * local_scale, global_guard)
    low_thr = np.maximum(local_floor + 0.70 * local_scale, global_guard - 0.50 * global_mad)
    fmed = float(np.median(flux))
    fmad = max(float(1.4826 * np.median(np.abs(flux - fmed))), EPS)
    flux_active = flux > fmed + 2.5 * fmad
    seed = smooth >= high_thr
    support = (smooth >= low_thr) | (flux_active & (smooth >= low_thr - 0.20 * local_scale))
    # Hysteresis: keep every contiguous support region that contains at least one seed frame.
    lab, n_lab = label(support | seed)
    active = np.zeros(len(seed), dtype=bool)
    if n_lab:
        keep = np.unique(lab[seed & (lab > 0)])
        active = np.isin(lab, keep[keep > 0])
    close_n = max(1, int(round(max(0.0, merge_gap) / hop_s)))
    if close_n > 1:
        active = binary_closing(active, structure=np.ones(close_n, dtype=bool))

    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    reg_a, reg_b = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)

    # ---- v7: valley splitting + valley-aware duration cap (frame-index ranges [a,b))
    min_dist = max(1, int(round(split_min_dist_s / hop_s)))
    depth = max(0.0, split_depth_db) / NEPER_TO_DB
    max_frames = max(2, int(round(max_duration / hop_s)))
    ranges = []
    for a, b in zip(reg_a, reg_b):
        pieces = _split_at_valleys(smooth, a, b, min_dist, depth) if depth > 0 else [(a, b)]
        for pa, pb in pieces:
            ranges.extend(_cap_duration(smooth, pa, pb, max_frames))
    ranges.sort()

    # ---- v7: boundary refinement relative to each event's own peak-above-floor level
    max_shift = int(round(max_boundary_shift_s / hop_s))
    refined = []
    n = len(smooth)
    for k, (a, b) in enumerate(ranges):
        lo_lim = refined[-1][1] if refined else 0
        hi_lim = ranges[k + 1][0] if k + 1 < len(ranges) else n
        peak = float(np.percentile(smooth[a:b], 90))
        floor = float(np.median(local_floor[a:b]))
        level = floor + boundary_level * max(0.0, peak - floor)
        a2, b2 = a, b
        if boundary_level <= 0:  # refinement off: keep hysteresis boundaries
            refined.append((a2, b2, peak, floor))
            continue
        while a2 < b2 - 1 and smooth[a2] < level:
            a2 += 1
        while b2 - 1 > a2 and smooth[b2 - 1] < level:
            b2 -= 1
        s = 0
        while a2 > lo_lim and s < max_shift and smooth[a2 - 1] >= level:
            a2 -= 1; s += 1
        s = 0
        while b2 < hi_lim and s < max_shift and smooth[b2] >= level:
            b2 += 1; s += 1
        refined.append((a2, max(b2, a2 + 1), peak, floor))

    candidates, snrs, rejected_short, rejected_snr = [], [], 0, 0
    half = frame / 2.0
    for a, b, peak, floor in refined:
        st = max(0.0, (starts[a] + half) / sr - pad_s)
        en = min(duration, (starts[min(b, len(starts)) - 1] + half) / sr + hop_s + pad_s)
        if en - st < min_duration:
            rejected_short += 1
            continue
        snr_db = (peak - floor) * NEPER_TO_DB
        if snr_db < min_snr_db:
            rejected_snr += 1
            continue
        candidates.append((float(st), float(en)))
        snrs.append(float(snr_db))

    diag = {
        "duration_s": float(duration), "n_frames": int(len(starts)),
        "threshold_log_rms": float(np.median(high_thr)),
        "median_log_rms": global_med, "mad_log_rms": global_mad,
        "candidate_count": len(candidates), "rejected_short_count": int(rejected_short),
        "rejected_low_snr_count": int(rejected_snr),
        "reason": "ok" if candidates else "no_candidates", "algorithm_version": VERSION,
        "frame_hop_s": round(hop_s, 6), "candidate_snr_db": snrs,
    }
    plot_data = {"filtered": xf, "starts": starts, "frame": frame, "hop": hop,
                 "smooth_log_rms": smooth, "high_threshold": high_thr,
                 "low_threshold": low_thr, "flux": flux}
    return candidates, plot_data, diag


def estimate_periodicity(smooth_log_rms, hop_s, period_range=(1.0, 8.0)):
    """Dominant envelope period via autocorrelation. Diagnostic only, not a cycle detector."""
    e = np.asarray(smooth_log_rms, dtype=float)
    e = e - np.mean(e)
    n = len(e)
    lag_lo = int(round(period_range[0] / hop_s))
    lag_hi = min(int(round(period_range[1] / hop_s)), n // 2)
    if n < 8 or lag_hi <= lag_lo + 2 or np.allclose(e, 0):
        return {"envelope_period_s": float("nan"), "breaths_per_min_estimate": float("nan"),
                "periodicity_strength": float("nan")}
    f = np.fft.rfft(e, n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / (ac[0] + EPS)
    seg = ac[lag_lo:lag_hi + 1]
    pk, _ = signal.find_peaks(seg)
    if not len(pk):
        return {"envelope_period_s": float("nan"), "breaths_per_min_estimate": float("nan"),
                "periodicity_strength": float(np.max(seg))}
    best = pk[np.argmax(seg[pk])]
    period = (lag_lo + best) * hop_s
    return {"envelope_period_s": float(period), "breaths_per_min_estimate": float(60.0 / period),
            "periodicity_strength": float(seg[best])}


# ----------------------------------------------------------------------------- feature blocks
def _spectrum_features(seg, sr):
    """Robust spectrum descriptors without an arbitrary PSD floor."""
    seg = np.asarray(seg, dtype=np.float64)
    if seg.size < 16 or sr <= 0:
        return {k: float("nan") for k in ["spectral_centroid_hz", "spectral_bandwidth_hz",
                "spectral_flatness", "power_0_80", "power_80_500", "power_500_1500",
                "power_1500_nyquist"]}
    nperseg = min(seg.size, max(64, int(round(sr * 0.04))))
    freqs, psd = signal.welch(seg, fs=sr, nperseg=nperseg, detrend="constant")
    psd = np.maximum(np.nan_to_num(psd, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    total = float(np.sum(psd))
    if not np.isfinite(total) or total <= np.finfo(float).tiny:
        centroid = bandwidth = flatness = float("nan")
    else:
        centroid = float(np.sum(freqs * psd) / total)
        bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd) / total))
        log_floor = np.finfo(float).tiny
        flatness = float(np.exp(np.mean(np.log(np.maximum(psd, log_floor)))) /
                         max(float(np.mean(psd)), log_floor))
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else float(sr)
    nyq = float(sr) / 2.0

    def band_power(low, high):
        mask = (freqs >= low) & (freqs < high)
        return float(np.sum(psd[mask]) * df) if np.any(mask) else 0.0

    return {"spectral_centroid_hz": centroid, "spectral_bandwidth_hz": bandwidth,
            "spectral_flatness": flatness,
            "power_0_80": band_power(0.0, min(80.0, nyq)),
            "power_80_500": band_power(80.0, min(500.0, nyq)),
            "power_500_1500": band_power(500.0, min(1500.0, nyq)),
            "power_1500_nyquist": band_power(1500.0, nyq + 1e-9)}


def event_features(x, sr, start_s, end_s, plot_data, diag, snr_db=float("nan")):
    """Primary spectral fields use the band-passed signal (same as the detector); raw-signal
    fields are kept with a raw_ prefix to expose low-frequency contamination."""
    left = max(0, min(len(x), int(round(start_s * sr))))
    right = max(left + 1, min(len(x), int(round(end_s * sr))))
    raw_seg = np.asarray(x[left:right], dtype=np.float64)
    filt_seg = np.asarray(plot_data.get("filtered", x), dtype=np.float64)[left:right]
    if not raw_seg.size or not filt_seg.size:
        return {}
    raw_rms = float(np.sqrt(np.mean(raw_seg * raw_seg) + EPS))
    filtered_rms = float(np.sqrt(np.mean(filt_seg * filt_seg) + EPS))
    peak = float(np.max(np.abs(raw_seg)))
    zc = lambda s: float(np.mean(np.abs(np.diff(np.signbit(s))))) if len(s) > 1 else 0.0
    raw_spec, filt_spec = _spectrum_features(raw_seg, sr), _spectrum_features(filt_seg, sr)
    frame_times = (plot_data["starts"] + plot_data["frame"] / 2.0) / sr
    inside = (frame_times >= start_s) & (frame_times <= end_s)
    event_log_rms = float(np.median(plot_data["smooth_log_rms"][inside])) if np.any(inside) else float("nan")
    med_log = float(diag.get("median_log_rms", np.nan))
    contrast_db = (float((event_log_rms - med_log) * NEPER_TO_DB)
                   if np.isfinite(event_log_rms) and np.isfinite(med_log) else float("nan"))
    flux = plot_data["flux"][inside] if np.any(inside) else np.array([])
    raw_total = sum(raw_spec[k] for k in ["power_0_80", "power_80_500", "power_500_1500", "power_1500_nyquist"])
    raw_low_fraction = (raw_spec["power_0_80"] / raw_total) if raw_total > np.finfo(float).tiny else float("nan")
    row = {"snr_db": snr_db, "rms": raw_rms, "rms_dbfs": 20.0 * float(np.log10(raw_rms + EPS)),
           "bandpass_rms": filtered_rms,
           "bandpass_rms_dbfs": 20.0 * float(np.log10(filtered_rms + EPS)),
           "peak_abs": peak, "crest_factor": peak / (raw_rms + EPS),
           "zero_crossing_rate": zc(raw_seg), "bandpass_zero_crossing_rate": zc(filt_seg)}
    row.update({k: v for k, v in filt_spec.items()})
    row.update({f"raw_{k}": v for k, v in raw_spec.items()})
    row["raw_power_fraction_below_80_hz"] = raw_low_fraction
    row["energy_contrast_vs_recording_median_db"] = contrast_db
    row["mean_spectral_flux"] = float(np.mean(flux)) if flux.size else float("nan")
    return row


def signal_quality_features(x, sr, filtered):
    """Whole-recording QC indicators (not a noise classifier)."""
    x = np.asarray(x, dtype=np.float64)
    filtered = np.asarray(filtered, dtype=np.float64)
    if x.size == 0 or sr <= 0:
        return {"signal_quality_flag": "invalid_audio"}
    rms = lambda z: float(np.sqrt(np.mean(np.square(z)) + EPS)) if z.size else float("nan")
    raw_rms = rms(x)
    ac = x - float(np.mean(x))
    ac_rms, filtered_rms = rms(ac), rms(filtered)
    dc_ratio = abs(float(np.mean(x))) / (raw_rms + EPS)
    clip_fraction = float(np.mean(np.abs(x) >= 0.999))
    nyq = float(sr) / 2.0

    def whole_spectrum(z):
        if z.size < 32:
            return None
        nperseg = min(z.size, max(256, int(round(sr * 0.5))))
        freqs, psd = signal.welch(z, fs=sr, window="hann", nperseg=nperseg,
                                  noverlap=nperseg // 2, detrend="constant",
                                  scaling="density", average="mean")
        psd = np.maximum(np.nan_to_num(psd, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else float(sr)
        bands = [("0_80", 0.0, min(80.0, nyq)), ("80_500", 80.0, min(500.0, nyq)),
                 ("500_1500", 500.0, min(1500.0, nyq)), ("1500_nyquist", 1500.0, nyq + 1e-9)]
        powers = {}
        for label_, lo, hi in bands:
            m = (freqs >= lo) & (freqs < hi)
            powers[label_] = float(np.sum(psd[m]) * df) if np.any(m) else 0.0
        total = sum(powers.values())
        fr = ({k: float("nan") for k in powers} if total <= np.finfo(float).tiny
              else {k: v / total for k, v in powers.items()})
        tgt = (freqs >= 20.0) & (freqs <= min(1800.0, nyq))
        return {**{f"power_{k}": v for k, v in powers.items()},
                **{f"power_fraction_{k}": v for k, v in fr.items()},
                "spectral_centroid_hz": float(np.sum(freqs * psd) / (np.sum(psd) + EPS)),
                "dominant_frequency_20_1800_hz": float(freqs[tgt][np.argmax(psd[tgt])]) if np.any(tgt) else float("nan")}

    raw_spec = whole_spectrum(ac) or {}
    filtered_spec = whole_spectrum(filtered) or {}
    raw_low = raw_spec.get("power_fraction_0_80", float("nan"))
    filt_low = filtered_spec.get("power_fraction_0_80", float("nan"))
    flags = []
    if np.isfinite(raw_low) and raw_low >= 0.80:
        flags.append("raw_signal_low_frequency_dominant")
    if np.isfinite(filt_low) and filt_low >= 0.15:
        flags.append("check_filtered_low_band_residual")
    if dc_ratio >= 0.05:
        flags.append("large_dc_offset")
    if clip_fraction >= 0.001:
        flags.append("possible_clipping")
    if not flags:
        flags.append("no_basic_qc_flag")
    return {"mean_amplitude": float(np.mean(x)), "raw_rms": raw_rms,
            "ac_rms_after_mean_removal": ac_rms, "filtered_rms": filtered_rms,
            "dc_offset_to_raw_rms_ratio": dc_ratio, "clipped_sample_fraction": clip_fraction,
            "filtered_to_ac_rms_db": float(20.0 * np.log10((filtered_rms + EPS) / (ac_rms + EPS))),
            **{f"raw_{k}": v for k, v in raw_spec.items()},
            **{f"filtered_{k}": v for k, v in filtered_spec.items()},
            "signal_quality_flag": ";".join(flags)}


# ----------------------------------------------------------------------------- evaluation
def match_events(pred, ref, iou_thr):
    """Greedy one-to-one matching by IoU. Returns tp, fp, fn, start_errs, end_errs."""
    pairs = []
    for i, p in enumerate(pred):
        for j, r in enumerate(ref):
            inter = overlap_s(p, r)
            if inter > 0:
                iou = inter / ((p[1] - p[0]) + (r[1] - r[0]) - inter)
                if iou >= iou_thr:
                    pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_p, used_r, se, ee = set(), set(), [], []
    for iou, i, j in pairs:
        if i in used_p or j in used_r:
            continue
        used_p.add(i); used_r.add(j)
        se.append(abs(pred[i][0] - ref[j][0])); ee.append(abs(pred[i][1] - ref[j][1]))
    tp = len(used_p)
    return tp, len(pred) - tp, len(ref) - tp, se, ee


def frame_mask(intervals, duration, res=0.01):
    n = int(np.ceil(duration / res))
    m = np.zeros(n, dtype=bool)
    for a, b in intervals:
        m[int(a / res):int(np.ceil(b / res))] = True
    return m


def oracle_gate(windows, ref):
    """Generous baseline: keep every fixed window overlapping a reference event by >= 50 ms."""
    return [w for w in windows if any(overlap_s(w, r) >= 0.05 for r in ref)]


def run_evaluation(ref_df, per_rec, out):
    ref_df = ref_df.rename(columns={"start": "start_s", "end": "end_s"})
    need = {"recording", "start_s", "end_s"}
    if not need.issubset(ref_df.columns):
        raise SystemExit(f"--reference CSV needs columns {sorted(need)}; has {list(ref_df.columns)}")
    ref_map = {}
    for rec, g in ref_df.groupby("recording"):
        iv = sorted((float(a), float(b)) for a, b in zip(g.start_s, g.end_s) if b > a)
        ref_map[str(rec)] = iv
        ref_map.setdefault(Path(str(rec)).name, iv)
    methods = ["naalss_candidate", "naalss_episode", "fixed_oracle_gated"]
    iou_levels = [0.3, 0.5]
    acc = {m: {t: [0, 0, 0] for t in iou_levels} for m in methods}
    errs = {m: ([], []) for m in methods}
    fr_acc = {m: [0, 0, 0] for m in methods}
    rows, skipped = [], []
    for rel, d in per_rec.items():
        ref = ref_map.get(rel) or ref_map.get(Path(rel).name)
        if ref is None:
            skipped.append(rel)
            continue
        preds = {"naalss_candidate": d["candidates"], "naalss_episode": d["episodes"],
                 "fixed_oracle_gated": oracle_gate(d["fixed"], ref)}
        rm = frame_mask(ref, d["duration"])
        for m in methods:
            row = {"recording": rel, "method": m, "n_pred": len(preds[m]), "n_ref": len(ref)}
            for t in iou_levels:
                tp, fp, fn, se, ee = match_events(preds[m], ref, t)
                for k, v in enumerate((tp, fp, fn)):
                    acc[m][t][k] += v
                row[f"tp@{t}"], row[f"fp@{t}"], row[f"fn@{t}"] = tp, fp, fn
                if t == 0.5:
                    errs[m][0].extend(se); errs[m][1].extend(ee)
            pm = frame_mask(preds[m], d["duration"])
            k = min(len(pm), len(rm))
            ftp = int(np.sum(pm[:k] & rm[:k])); ffp = int(np.sum(pm[:k] & ~rm[:k])); ffn = int(np.sum(~pm[:k] & rm[:k]))
            fr_acc[m][0] += ftp; fr_acc[m][1] += ffp; fr_acc[m][2] += ffn
            rows.append(row)
    prf = lambda tp, fp, fn: {
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")}
    summary = {"recordings_evaluated": len({r["recording"] for r in rows}),
               "recordings_without_reference": skipped,
               "baseline_note": "fixed windows are oracle-gated (generous): only windows overlapping a reference event are kept",
               "methods": {}}
    for m in methods:
        se, ee = errs[m]
        summary["methods"][m] = {
            **{f"event_{k}@iou{t}": v for t in iou_levels for k, v in prf(*acc[m][t]).items()},
            "frame_level_10ms": prf(*fr_acc[m]),
            "median_start_error_s_at_iou0.5": float(np.median(se)) if se else float("nan"),
            "median_end_error_s_at_iou0.5": float(np.median(ee)) if ee else float("nan"),
            "matched_events_at_iou0.5": len(se)}
    pd.DataFrame(rows).to_csv(out / "evaluation_per_recording.csv", index=False)
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ----------------------------------------------------------------------------- plots / clips
def save_audit_plot(plot_path, x, sr, candidates, episodes, plot_data, rel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    duration = len(x) / float(sr)
    stride = max(1, int(np.ceil(len(x) / 50000)))
    tx = np.arange(0, len(x), stride) / float(sr)
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2.1, 1.4, 0.8]})
    axes[0].plot(tx, x[::stride], linewidth=0.45)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(f"{VERSION} audit: {rel}")
    axes[0].grid(True, alpha=0.2)
    ft = (plot_data["starts"] + plot_data["frame"] / 2.0) / sr
    axes[1].plot(ft, plot_data["smooth_log_rms"] * NEPER_TO_DB, label="smoothed log-RMS (dB)", linewidth=1.0)
    axes[1].plot(ft, plot_data["high_threshold"] * NEPER_TO_DB, label="activation threshold", linewidth=0.8)
    axes[1].plot(ft, plot_data["low_threshold"] * NEPER_TO_DB, label="deactivation threshold", linewidth=0.8)
    axes[1].set_ylabel("Envelope / threshold")
    axes[1].legend(loc="upper right", fontsize=8, ncol=3)
    axes[1].grid(True, alpha=0.2)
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


def write_clips(out_dir, prefix, recording_rel, x, sr, intervals):
    rel = Path(recording_rel)
    for idx, (st, en) in enumerate(intervals, 1):
        s0 = max(0, min(len(x), int(round(st * sr))))
        s1 = max(s0, min(len(x), int(round(en * sr))))
        dest = out_dir / "audio_segments" / prefix / rel.parent / rel.stem / f"{rel.stem}_{prefix}_{idx:04d}.wav"
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), x[s0:s1], sr)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="NAALSS v7 adaptive segmentation with fixed-window benchmarking")
    ap.add_argument("--input", required=True, help="Folder containing source WAV recordings")
    ap.add_argument("--output", required=True, help="Output folder")
    ap.add_argument("--reference", default="", help="CSV of reference events: recording,start_s,end_s")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="Max recordings; 0 means all")
    ap.add_argument("--min-duration", type=float, default=0.08)
    ap.add_argument("--max-duration", type=float, default=2.5)
    ap.add_argument("--event-merge-gap", type=float, default=0.06)
    ap.add_argument("--episode-merge-gap", type=float, default=0.25)
    ap.add_argument("--split-depth-db", type=float, default=6.0, help="Valley depth to split an event; 0 disables")
    ap.add_argument("--boundary-level", type=float, default=0.0, help="0 = off (default). Otherwise snap boundaries to floor + this*(peak-floor), 0..1; tune on reference data")
    ap.add_argument("--min-snr-db", type=float, default=0.0, help="Drop candidates with peak-over-floor below this; 0 disables (default)")
    ap.add_argument("--period-range", type=float, nargs=2, default=[1.0, 8.0], metavar=("MIN_S", "MAX_S"))
    ap.add_argument("--fixed-window", type=float, default=1.0)
    ap.add_argument("--fixed-overlap", type=float, default=0.0)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-clips", action="store_true")
    args = ap.parse_args()
    if args.min_duration <= 0 or args.max_duration < args.min_duration:
        raise SystemExit("Require 0 < --min-duration <= --max-duration")
    if args.event_merge_gap < 0 or args.episode_merge_gap < 0:
        raise SystemExit("Merge gaps must be >= 0")
    if args.fixed_window <= 0 or not 0 <= args.fixed_overlap < 1:
        raise SystemExit("Require --fixed-window > 0 and --fixed-overlap in [0,1)")
    if not 0 <= args.boundary_level < 1:
        raise SystemExit("Require --boundary-level in [0,1)")
    inp = Path(args.input).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    if not inp.is_dir():
        raise SystemExit(f"Input folder does not exist or is not a directory: {inp}")
    out.mkdir(parents=True, exist_ok=True)
    it = inp.rglob("*") if args.recursive else inp.glob("*")
    files = sorted(p for p in it if p.is_file() and p.suffix.lower() == ".wav" and out not in p.parents)
    if args.limit > 0:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"No WAV recordings found in {inp}; use --recursive if needed")

    diagnostics, cand_rows, episode_rows, fixed_rows = [], [], [], []
    feature_rows, quality_rows, errors, plot_warnings = [], [], [], []
    per_rec = {}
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
                merge_gap=args.event_merge_gap, split_depth_db=args.split_depth_db,
                boundary_level=args.boundary_level, min_snr_db=args.min_snr_db)
            if plot_data is None:
                raise ValueError(diag.get("reason", "could not extract frame features"))
            snrs = diag.pop("candidate_snr_db")
            quality_rows.append({"recording": rel, "sample_rate_hz": int(sr), "duration_s": round(duration, 6),
                                 **signal_quality_features(x, sr, plot_data["filtered"])})
            episodes = merge_intervals(candidates, args.episode_merge_gap)
            fixed = fixed_windows(duration, args.fixed_window, args.fixed_overlap)
            per_rec[rel] = {"candidates": candidates, "episodes": episodes, "fixed": fixed, "duration": duration}
            fracs = [covered_fraction(w, episodes) for w in fixed]
            period = estimate_periodicity(plot_data["smooth_log_rms"], diag["frame_hop_s"], tuple(args.period_range))
            gaps = [candidates[i + 1][0] - candidates[i][1] for i in range(len(candidates) - 1)]
            diagnostics.append({
                "recording": rel, "sample_rate_hz": int(sr), "duration_s": round(duration, 6),
                "candidate_segments": len(candidates), "merged_episodes": len(episodes),
                "fixed_windows": len(fixed),
                "median_candidate_duration_s": round(float(np.median([b - a for a, b in candidates])), 6) if candidates else np.nan,
                "median_episode_duration_s": round(float(np.median([b - a for a, b in episodes])), 6) if episodes else np.nan,
                "median_inter_candidate_gap_s": round(float(np.median(gaps)), 6) if gaps else np.nan,
                "median_candidate_snr_db": round(float(np.median(snrs)), 3) if snrs else np.nan,
                "fixed_window_mixed_fraction": round(float(np.mean([0.10 < f < 0.90 for f in fracs])), 4) if fracs else np.nan,
                "fixed_window_inactive_fraction": round(float(np.mean([f <= 0.10 for f in fracs])), 4) if fracs else np.nan,
                **period, **diag})
            for layer, intervals, rows, label_ in [
                    ("candidate", candidates, cand_rows, "NAALSS_v7_candidate_activity"),
                    ("episode", episodes, episode_rows, "NAALSS_v7_merged_activity_episode")]:
                for j, (st, en) in enumerate(intervals, 1):
                    row = {"recording": rel, "segment_id": j, "start_s": round(st, 6),
                           "end_s": round(en, 6), "duration_s": round(en - st, 6), "method": label_}
                    rows.append(row)
                    if layer == "candidate":
                        feature_rows.append({**row, **event_features(x, sr, st, en, plot_data, diag, snrs[j - 1])})
            for j, (st, en) in enumerate(fixed, 1):
                fixed_rows.append({"recording": rel, "segment_id": j, "start_s": round(st, 6),
                                   "end_s": round(en, 6), "duration_s": round(en - st, 6), "method": "fixed_window"})
            if not args.no_plots:
                sp = Path(rel).with_suffix("")
                try:
                    save_audit_plot(out / "audit_plots" / sp.parent / f"{sp.name}_audit.png",
                                    x, sr, candidates, episodes, plot_data, rel)
                except Exception as plot_exc:
                    plot_warnings.append({"recording": rel, "warning": repr(plot_exc)})
            if not args.no_clips:
                write_clips(out, "candidate", rel, x, sr, candidates)
                write_clips(out, "episode", rel, x, sr, episodes)
            if idx % 25 == 0:
                print(f"Processed {idx}/{len(files)} recordings...")
        except Exception as exc:
            errors.append({"recording": str(path), "error": repr(exc)})

    cols = ["recording", "segment_id", "start_s", "end_s", "duration_s", "method"]
    pd.DataFrame(diagnostics).to_csv(out / "recording_diagnostics.csv", index=False)
    pd.DataFrame(cand_rows, columns=cols).to_csv(out / "naalss_candidate_manifest.csv", index=False)
    pd.DataFrame(episode_rows, columns=cols).to_csv(out / "naalss_episode_manifest.csv", index=False)
    pd.DataFrame(fixed_rows, columns=cols).to_csv(out / "fixed_window_manifest.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(out / "candidate_features.csv", index=False)
    pd.DataFrame(quality_rows).to_csv(out / "signal_quality.csv", index=False)
    pd.DataFrame(errors, columns=["recording", "error"]).to_csv(out / "processing_errors.csv", index=False)
    pd.DataFrame(plot_warnings, columns=["recording", "warning"]).to_csv(out / "plot_warnings.csv", index=False)

    evaluation = None
    if args.reference:
        evaluation = run_evaluation(pd.read_csv(args.reference), per_rec, out)
    summary = {
        "algorithm_version": VERSION, "input": str(inp), "output": str(out),
        "recordings_found": len(files), "recordings_processed": len(diagnostics), "errors": len(errors),
        "candidate_activity_segments": len(cand_rows), "merged_activity_episodes": len(episode_rows),
        "fixed_windows": len(fixed_rows), "fixed_window_s": args.fixed_window,
        "fixed_overlap": args.fixed_overlap, "min_duration_s": args.min_duration,
        "event_merge_gap_s": args.event_merge_gap, "episode_merge_gap_s": args.episode_merge_gap,
        "split_depth_db": args.split_depth_db, "boundary_level": args.boundary_level,
        "min_snr_db": args.min_snr_db,
        "plots_written": (len(diagnostics) - len(plot_warnings)) if not args.no_plots else 0,
        "plot_warnings": len(plot_warnings), "candidate_features_written": len(feature_rows),
        "signal_quality_rows_written": len(quality_rows),
        "evaluation": evaluation if evaluation else "no --reference supplied; superiority over fixed windows is NOT established",
        "note": "Candidate intervals are activity proposals, not verified respiratory cycles. "
                "QC metrics are flags only. Reference annotations are required for accuracy claims."}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nResults saved to: {out}")


if __name__ == "__main__":
    main()
