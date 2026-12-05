#!/usr/bin/env python3
"""NAALSS v3: dual-layer adaptive lung-sound activity segmentation.

Exports (1) fine-grained candidate activity intervals, (2) a second layer that
merges nearby candidates into broader activity episodes, and (3) fixed windows
as a descriptive baseline. These are activity intervals, not validated complete
respiratory cycles. Reference annotations are required for accuracy claims.

Dependencies: numpy, scipy, soundfile, pandas
Install: python -m pip install numpy scipy soundfile pandas
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
from scipy.ndimage import median_filter, binary_closing

EPS = 1e-12
VERSION = "NAALSS_v3_dual_layer"


def to_mono(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size and np.max(np.abs(x)) > 1.0:
        x = x / (np.max(np.abs(x)) + EPS)
    return x


def merge_intervals(intervals, max_gap_s):
    """Merge sorted intervals when the inter-interval gap <= max_gap_s."""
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


def adaptive_candidates(x, sr, min_duration=0.10, max_duration=2.5,
                        event_merge_gap=0.06, pad_s=0.02,
                        frame_ms=25.0, hop_ms=10.0,
                        low_hz=80.0, high_hz=1800.0,
                        threshold_scale=1.7):
    """Detect adaptive activity candidates using robust local log-RMS thresholds.

    Spectral flux is supporting evidence only. This deliberately returns activity
    candidates, not asserted respiratory cycles.
    """
    x = to_mono(x)
    duration = len(x) / float(sr) if sr else 0.0
    diag = {
        "duration_s": duration, "n_frames": 0, "threshold_log_rms": None,
        "median_log_rms": None, "mad_log_rms": None,
        "candidate_count": 0, "rejected_short_count": 0,
        "reason": "recording_too_short", "algorithm_version": VERSION,
    }
    if sr <= 0 or len(x) < max(32, int(sr * 0.10)):
        return [], diag

    nyq = sr / 2.0
    lo = max(20.0, min(low_hz, nyq * 0.40))
    hi = min(high_hz, nyq * 0.95)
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
    for k, s in enumerate(starts):
        z = xf[s:s + frame]
        if len(z) < frame:
            z = np.pad(z, (0, frame - len(z)))
        rms[k] = np.sqrt(np.mean(z * z) + EPS)
        spec = np.abs(np.fft.rfft(z * win))
        log_spec = np.log1p(spec)
        if prev is not None:
            flux[k] = float(np.mean(np.maximum(log_spec - prev, 0.0)))
        prev = log_spec

    logr = np.log(rms + EPS)
    hop_s = hop / float(sr)
    smooth_n = max(3, int(round(0.05 / hop_s)) | 1)
    smooth = median_filter(logr, size=smooth_n, mode="nearest")
    local_n = max(9, int(round(0.80 / hop_s)) | 1)
    local_floor = median_filter(smooth, size=local_n, mode="nearest")
    local_dev = median_filter(np.abs(smooth - local_floor), size=local_n, mode="nearest")
    local_mad = np.maximum(1.4826 * local_dev, 0.08)
    global_med = float(np.median(smooth))
    global_mad = max(float(1.4826 * np.median(np.abs(smooth - global_med))), 0.08)
    q20, q85 = np.quantile(smooth, [0.20, 0.85])
    global_guard = max(global_med + 0.45 * global_mad,
                       q20 + 0.08 * max(0.0, q85 - q20))
    high_thr = np.maximum(local_floor + threshold_scale * local_mad, global_guard)
    low_thr = np.maximum(local_floor + 0.70 * local_mad, global_guard - 0.50 * global_mad)

    fmed = float(np.median(flux))
    fmad = max(float(1.4826 * np.median(np.abs(flux - fmed))), EPS)
    flux_active = flux > fmed + 2.5 * fmad
    seed = smooth >= high_thr
    support = (smooth >= low_thr) | (flux_active & (smooth >= low_thr - 0.20 * local_mad))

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

    close_n = max(1, int(round(event_merge_gap / hop_s)))
    active = binary_closing(active, structure=np.ones(close_n, dtype=bool))
    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    starts_i = np.flatnonzero(edges == 1)
    ends_i = np.flatnonzero(edges == -1)
    raw = []
    rejected_short = 0
    for a, b in zip(starts_i, ends_i):
        st = max(0.0, starts[a] / sr - pad_s)
        en = min(duration, (starts[min(b - 1, len(starts) - 1)] + frame) / sr + pad_s)
        if en <= st:
            continue
        if en - st < min_duration:
            rejected_short += 1
            continue
        raw.append((st, en))

    # Merge padded/overlapping intervals and cap exceptionally long candidate spans.
    raw = merge_intervals(raw, max_gap_s=0.005)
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
    diag.update({
        "n_frames": int(len(starts)),
        "threshold_log_rms": float(np.median(high_thr)),
        "median_log_rms": global_med,
        "mad_log_rms": global_mad,
        "candidate_count": len(candidates),
        "rejected_short_count": int(rejected_short),
        "reason": "ok" if candidates else "no_candidates",
    })
    return candidates, diag


def write_clips(out_dir, prefix, recording_rel, x, sr, intervals, rows, method):
    rel = Path(recording_rel)
    for idx, (st, en) in enumerate(intervals, 1):
        s0 = max(0, min(len(x), int(round(st * sr))))
        s1 = max(s0, min(len(x), int(round(en * sr))))
        dest = out_dir / prefix / rel.parent / rel.stem / f"{rel.stem}_{prefix}_{idx:04d}.wav"
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), x[s0:s1], sr)
        rows.append({
            "recording": recording_rel, "segment_id": idx,
            "start_s": round(st, 6), "end_s": round(en, 6),
            "duration_s": round(en - st, 6), "method": method,
        })


def main():
    ap = argparse.ArgumentParser(description="NAALSS v3 dual-layer adaptive lung-sound activity segmentation")
    ap.add_argument("--input", required=True, help="Folder containing source WAV recordings")
    ap.add_argument("--output", required=True, help="Output folder")
    ap.add_argument("--recursive", action="store_true", help="Search input folder recursively")
    ap.add_argument("--limit", type=int, default=0, help="Max recordings; 0 means all")
    ap.add_argument("--min-duration", type=float, default=0.10, help="Minimum candidate duration (s)")
    ap.add_argument("--max-duration", type=float, default=2.5, help="Maximum candidate duration before splitting (s)")
    ap.add_argument("--event-merge-gap", type=float, default=0.06, help="Gap closing for fine activity candidates (s)")
    ap.add_argument("--episode-merge-gap", type=float, default=0.25, help="Merge candidates into broader episodes when gap is <= this value (s)")
    ap.add_argument("--fixed-window", type=float, default=1.0, help="Fixed baseline window (s)")
    ap.add_argument("--fixed-overlap", type=float, default=0.0, help="Fixed baseline overlap [0,1)")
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
    files = sorted(p for p in (inp.rglob("*") if args.recursive else inp.glob("*"))
                   if p.is_file() and p.suffix.lower() == ".wav" and out not in p.parents)
    if args.limit > 0:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"No WAV recordings found in {inp}; check --input and --recursive")

    diagnostics, candidate_rows, episode_rows, fixed_rows, errors = [], [], [], [], []
    for idx, path in enumerate(files, 1):
        try:
            sig, sr = sf.read(str(path), always_2d=False)
            sig = to_mono(sig)
            duration = len(sig) / float(sr)
            rel = str(path.relative_to(inp))
            candidates, diag = adaptive_candidates(
                sig, sr, min_duration=args.min_duration, max_duration=args.max_duration,
                event_merge_gap=args.event_merge_gap)
            episodes = merge_intervals(candidates, args.episode_merge_gap)
            fixed = fixed_windows(duration, args.fixed_window, args.fixed_overlap)
            diagnostics.append({
                "recording": rel, "sample_rate_hz": int(sr), "duration_s": round(duration, 6),
                "candidate_segments": len(candidates), "merged_episodes": len(episodes),
                "fixed_windows": len(fixed),
                "median_candidate_duration_s": round(float(np.median([b-a for a,b in candidates])), 6) if candidates else None,
                "median_episode_duration_s": round(float(np.median([b-a for a,b in episodes])), 6) if episodes else None,
                **diag,
            })
            write_clips(out, "candidate_activity_segments", rel, sig, sr, candidates, candidate_rows, "NAALSS_v3_candidate_activity")
            write_clips(out, "merged_activity_episodes", rel, sig, sr, episodes, episode_rows, "NAALSS_v3_merged_activity_episode")
            for j, (st, en) in enumerate(fixed, 1):
                fixed_rows.append({"recording": rel, "segment_id": j, "start_s": round(st, 6),
                                   "end_s": round(en, 6), "duration_s": round(en-st, 6), "method": "fixed_window"})
            if idx % 25 == 0:
                print(f"Processed {idx}/{len(files)} recordings...")
        except Exception as e:
            errors.append({"recording": str(path), "error": repr(e)})

    pd.DataFrame(diagnostics).to_csv(out / "recording_diagnostics.csv", index=False)
    cols = ["recording", "segment_id", "start_s", "end_s", "duration_s", "method"]
    pd.DataFrame(candidate_rows, columns=cols).to_csv(out / "naalss_candidate_manifest.csv", index=False)
    pd.DataFrame(episode_rows, columns=cols).to_csv(out / "naalss_episode_manifest.csv", index=False)
    pd.DataFrame(fixed_rows, columns=cols).to_csv(out / "fixed_window_manifest.csv", index=False)
    pd.DataFrame(errors, columns=["recording", "error"]).to_csv(out / "processing_errors.csv", index=False)
    summary = {
        "algorithm_version": VERSION, "input": str(inp), "output": str(out),
        "recordings_found": len(files), "recordings_processed": len(diagnostics), "errors": len(errors),
        "candidate_activity_segments": len(candidate_rows), "merged_activity_episodes": len(episode_rows),
        "fixed_windows": len(fixed_rows), "fixed_window_s": args.fixed_window,
        "fixed_overlap": args.fixed_overlap, "min_duration_s": args.min_duration,
        "event_merge_gap_s": args.event_merge_gap, "episode_merge_gap_s": args.episode_merge_gap,
        "note": "Dual-layer adaptive activity segmentation. Candidate/episode intervals are not validated respiratory cycles; reference annotations are needed for accuracy claims."
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nResults saved to: {out}")


if __name__ == "__main__":
    main()
