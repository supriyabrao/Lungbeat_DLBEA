#!/usr/bin/env python3
"""
Noise-Aware Adaptive Lung-Sound Segmentation (NAALSS) — research prototype
========================================================================

Purpose
-------
A reproducible baseline for:
  1) reading WAV lung-sound recordings,
  2) conservative spectral-gate denoising,
  3) detecting candidate respiratory-sound activity with adaptive thresholds,
  4) merging short gaps and rejecting implausible candidates,
  5) exporting denoised WAVs, candidate segments, and recording-level diagnostics.

Important scientific limitation
-------------------------------
This detects candidate lung-sound activity intervals. It does NOT prove that each
interval is a complete inspiration-expiration respiratory cycle. Cycle-level
claims require expert/reference boundaries and evaluation against a fixed-window
baseline using the same recordings and splits.

Dependencies
------------
pip install numpy scipy soundfile pandas

Example
-------
python naalss.py --input "D:/lung_audio" --output "D:/naalss_out" --recursive

Optional:
  --band-low 80 --band-high 2000
  --min-duration 0.35 --max-duration 5.0 --merge-gap 0.20
  --no-denoise

Expected output
---------------
output/
  denoised/*.wav
  segments/*.wav
  segment_manifest.csv
  recording_diagnostics.csv

The original recordings are never overwritten.
"""
from __future__ import annotations

import argparse
import math
import warnings
import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
from scipy.ndimage import median_filter, binary_closing, binary_opening


@dataclass
class Config:
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    band_low_hz: float = 80.0
    band_high_hz: float = 2000.0
    denoise: bool = True
    noise_quantile: float = 0.20
    spectral_floor: float = 0.08
    spectral_strength: float = 1.0
    min_duration_s: float = 0.35
    max_duration_s: float = 5.0
    merge_gap_s: float = 0.20
    min_snr_db: float = -4.0
    threshold_mad_scale: float = 2.5
    threshold_floor_ratio: float = 1.35
    closing_gap_s: float = 0.10
    opening_duration_s: float = 0.04
    padding_s: float = 0.05


def mono_float(x: np.ndarray) -> np.ndarray:
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    x = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    peak = np.max(np.abs(x)) if x.size else 0.0
    if peak > 1.0:
        x = x / peak
    return x


def robust_mad(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)))


def frame_signal(x: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    n_frames = 1 + int(np.ceil(max(0, len(x) - frame_len) / hop))
    total = (n_frames - 1) * hop + frame_len
    if total > len(x):
        x = np.pad(x, (0, total - len(x)))
    shape = (n_frames, frame_len)
    strides = (x.strides[0] * hop, x.strides[0])
    return np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides).copy()


def spectral_gate_denoise(x: np.ndarray, sr: int, cfg: Config) -> tuple[np.ndarray, dict]:
    """Conservative STFT magnitude gate using low-energy frames as noise proxies."""
    if len(x) < max(64, int(0.05 * sr)):
        return x.copy(), {"noise_estimation": "too_short", "estimated_noise_rms": np.nan}

    nperseg = min(max(256, int(round(cfg.frame_ms * sr / 1000))), len(x))
    # Keep nperseg valid for scipy when the recording is short.
    noverlap = min(nperseg - 1, int(round(nperseg * 0.75)))
    f, t, Z = signal.stft(
        x, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap,
        boundary="zeros", padded=True
    )
    mag = np.abs(Z)
    frame_energy = np.mean(mag ** 2, axis=0)
    if frame_energy.size == 0:
        return x.copy(), {"noise_estimation": "empty_stft", "estimated_noise_rms": np.nan}

    cutoff = np.quantile(frame_energy, cfg.noise_quantile)
    noise_frames = frame_energy <= cutoff
    if np.sum(noise_frames) < 2:
        noise_frames[np.argsort(frame_energy)[:max(1, min(3, len(frame_energy)))]] = True
    noise_mag = np.median(mag[:, noise_frames], axis=1, keepdims=True)
    # Frequency-dependent gain. Floor prevents over-suppression of weak crackles/wheezes.
    gain = np.maximum(
        cfg.spectral_floor,
        1.0 - cfg.spectral_strength * noise_mag / (mag + 1e-10)
    )
    # Smooth gain across frequency/time to reduce musical-noise artefacts.
    gain = median_filter(gain, size=(3, 3), mode="nearest")
    Z_clean = Z * gain
    _, y = signal.istft(
        Z_clean, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap,
        input_onesided=True, boundary=True
    )
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    y = y[:len(x)]
    # Avoid arbitrary loudness normalization; only prevent numeric runaway.
    peak = np.max(np.abs(y)) if y.size else 0
    if peak > 1.0:
        y = y / peak
    noise_rms = float(np.sqrt(np.mean(noise_mag ** 2)))
    return y.astype(np.float32), {
        "noise_estimation": "lowest_energy_frames_proxy",
        "estimated_noise_rms": noise_rms
    }


def bandpass_signal(x: np.ndarray, sr: int, low: float, high: float) -> np.ndarray:
    nyq = sr / 2.0
    lo = max(1.0, low)
    hi = min(high, nyq * 0.95)
    if hi <= lo or len(x) < 32:
        return x.copy()
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    try:
        return signal.sosfiltfilt(sos, x)
    except ValueError:
        return signal.sosfilt(sos, x)


def compute_features(x: np.ndarray, sr: int, cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    frame_len = max(64, int(round(cfg.frame_ms * sr / 1000)))
    hop = max(16, int(round(cfg.hop_ms * sr / 1000)))
    frames = frame_signal(x, frame_len, hop)
    win = np.hanning(frame_len)
    windowed = frames * win[None, :]
    rms = np.sqrt(np.mean(windowed ** 2, axis=1) + 1e-12)
    spec = np.abs(np.fft.rfft(windowed, axis=1))
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
    band = (freqs >= cfg.band_low_hz) & (freqs <= min(cfg.band_high_hz, sr * 0.48))
    if np.any(band):
        band_energy = np.sqrt(np.mean(spec[:, band] ** 2, axis=1) + 1e-12)
    else:
        band_energy = rms.copy()
    # Spectral flux: positive frame-to-frame spectral change, normalized.
    spec_norm = spec / (np.sum(spec, axis=1, keepdims=True) + 1e-10)
    diff = np.diff(spec_norm, axis=0, prepend=spec_norm[:1])
    flux = np.sqrt(np.sum(np.maximum(diff, 0.0) ** 2, axis=1))
    # Combine robustly after per-recording log transform.
    feat = 0.65 * np.log(rms + 1e-10) + 0.25 * np.log(band_energy + 1e-10)
    flux_scaled = np.log1p(flux / (np.median(flux) + 1e-10))
    feat = feat + 0.10 * (flux_scaled - np.median(flux_scaled))
    return feat, rms, flux, hop / float(sr), hop


def intervals_from_mask(mask: np.ndarray, hop_s: float, n_samples: int, sr: int) -> list[tuple[int, int]]:
    idx = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    intervals = []
    for a, b in zip(idx[::2], idx[1::2]):
        s = max(0, int(round(a * hop_s * sr)))
        e = min(n_samples, int(round(b * hop_s * sr)))
        if e > s:
            intervals.append((s, e))
    return intervals


def merge_intervals(intervals: list[tuple[int, int]], max_gap_samples: int) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals = sorted(intervals)
    out = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s - out[-1][1] <= max_gap_samples:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(int(s), int(e)) for s, e in out]


def detect_candidates(x: np.ndarray, sr: int, cfg: Config) -> tuple[list[dict], dict]:
    filtered = bandpass_signal(x, sr, cfg.band_low_hz, cfg.band_high_hz)
    feat, rms, flux, hop_s, hop = compute_features(filtered, sr, cfg)
    # Smooth features over ~50 ms without smearing long boundaries.
    smooth_width = max(1, int(round(0.05 / hop_s)))
    feat_s = median_filter(feat, size=smooth_width, mode="nearest")
    # Estimate quiet/noise distribution from the lower-energy feature tail.
    q = np.quantile(feat_s, 0.30)
    quiet = feat_s <= q
    quiet_values = feat_s[quiet]
    base = float(np.median(quiet_values)) if quiet_values.size else float(np.median(feat_s))
    spread = robust_mad(quiet_values if quiet_values.size else feat_s)
    # Robust threshold plus a floor based on the noise proxy.
    thr = max(base + cfg.threshold_mad_scale * max(spread, 1e-6),
              base + math.log(cfg.threshold_floor_ratio))
    mask = feat_s > thr
    close_n = max(1, int(round(cfg.closing_gap_s / hop_s)))
    open_n = max(1, int(round(cfg.opening_duration_s / hop_s)))
    if close_n > 1:
        mask = binary_closing(mask, structure=np.ones(close_n, dtype=bool))
    if open_n > 1:
        mask = binary_opening(mask, structure=np.ones(open_n, dtype=bool))
    raw_intervals = intervals_from_mask(mask, hop_s, len(x), sr)
    pad = int(round(cfg.padding_s * sr))
    raw_intervals = [(max(0, s - pad), min(len(x), e + pad)) for s, e in raw_intervals]
    merged = merge_intervals(raw_intervals, int(round(cfg.merge_gap_s * sr)))

    candidates = []
    for i, (s, e) in enumerate(merged, start=1):
        dur = (e - s) / sr
        if dur < cfg.min_duration_s or dur > cfg.max_duration_s:
            continue
        seg = x[s:e]
        seg_rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
        outside = np.concatenate([x[max(0, s - int(sr)):s], x[e:min(len(x), e + int(sr))]])
        noise_rms = float(np.sqrt(np.mean(outside ** 2) + 1e-12)) if outside.size else float(np.sqrt(np.mean(x ** 2) + 1e-12))
        snr_proxy = float(20 * np.log10((seg_rms + 1e-10) / (noise_rms + 1e-10)))
        # This is a local contrast proxy, not a calibrated physical SNR.
        if snr_proxy < cfg.min_snr_db:
            continue
        candidates.append({
            "candidate_id": i, "start_sample": s, "end_sample": e,
            "start_sec": s / sr, "end_sec": e / sr, "duration_sec": dur,
            "segment_rms": seg_rms, "local_contrast_db_proxy": snr_proxy
        })

    diag = {
        "threshold_feature": thr,
        "quiet_feature_median": base,
        "quiet_feature_robust_sd": spread,
        "frames": int(len(feat)),
        "raw_activity_intervals": int(len(raw_intervals)),
        "merged_activity_intervals": int(len(merged)),
        "accepted_candidates": int(len(candidates)),
        "candidate_rejection_note": "Duration and local-contrast filters; inspect diagnostics and listen to samples."
    }
    return candidates, diag


def safe_stem(path: Path) -> str:
    # Short, deterministic ID avoids Windows path-length failures and name collisions.
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
    stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in path.stem)[:48]
    return f"{stem}_{digest}"


def process_file(path: Path, root: Path, out_dir: Path, cfg: Config) -> tuple[list[dict], dict]:
    rel = path.relative_to(root)
    rid = str(rel.with_suffix("")).replace("\\", "/")
    # Keep output paths short on Windows; preserve the source path in the CSV instead.
    rid_safe = safe_stem(path)
    try:
        x0, sr = sf.read(str(path), always_2d=False, dtype="float32")
        x = mono_float(x0)
        if x.size == 0 or sr <= 0:
            raise ValueError("Empty audio or invalid sample rate")
        duration = len(x) / sr
        peak = float(np.max(np.abs(x)))
        clipped_fraction = float(np.mean(np.abs(x) >= 0.999)) if peak > 0 else 0.0

        if cfg.denoise:
            x_proc, den_diag = spectral_gate_denoise(x, sr, cfg)
        else:
            x_proc, den_diag = x.astype(np.float32), {
                "noise_estimation": "disabled", "estimated_noise_rms": np.nan
            }

        # Export denoised signal without modifying source file.
        den_path = out_dir / "denoised" / (rid_safe + "_denoised.wav")
        den_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(den_path), x_proc, sr)

        candidates, seg_diag = detect_candidates(x_proc, sr, cfg)
        rows = []
        for j, c in enumerate(candidates, start=1):
            seg = x_proc[c["start_sample"]:c["end_sample"]]
            seg_path = out_dir / "segments" / rid_safe / f"segment_{j:04d}.wav"
            seg_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(seg_path), seg, sr)
            rows.append({
                "recording_id": rid, "source_path": str(rel).replace("\\", "/"),
                "sample_rate_hz": sr, "recording_duration_sec": duration,
                **c, "segment_path": str(seg_path.relative_to(out_dir)).replace("\\", "/"),
                "denoised_path": str(den_path.relative_to(out_dir)).replace("\\", "/")
            })
        diag = {
            "recording_id": rid, "source_path": str(rel).replace("\\", "/"),
            "status": "ok", "sample_rate_hz": sr, "duration_sec": duration,
            "channels_original": int(x0.shape[1]) if np.asarray(x0).ndim == 2 else 1,
            "peak_amplitude": peak, "clipped_fraction": clipped_fraction,
            "input_rms": float(np.sqrt(np.mean(x ** 2) + 1e-12)),
            "processed_rms": float(np.sqrt(np.mean(x_proc ** 2) + 1e-12)),
            **den_diag, **seg_diag,
            "denoised_path": str(den_path.relative_to(out_dir)).replace("\\", "/")
        }
        return rows, diag
    except Exception as exc:
        return [], {
            "recording_id": rid, "source_path": str(rel).replace("\\", "/"),
            "status": "error", "error": f"{type(exc).__name__}: {exc}"
        }


def main():
    ap = argparse.ArgumentParser(description="Noise-aware adaptive lung-sound activity segmentation research prototype.")
    ap.add_argument("--input", required=True, help="Input directory containing WAV files.")
    ap.add_argument("--output", required=True, help="Output directory; original recordings are not modified.")
    ap.add_argument("--recursive", action="store_true", help="Search input directory recursively.")
    ap.add_argument("--no-denoise", action="store_true", help="Disable spectral-gate denoising ablation.")
    ap.add_argument("--band-low", type=float, default=80.0)
    ap.add_argument("--band-high", type=float, default=2000.0)
    ap.add_argument("--min-duration", type=float, default=0.35)
    ap.add_argument("--max-duration", type=float, default=5.0)
    ap.add_argument("--merge-gap", type=float, default=0.20)
    ap.add_argument("--min-snr-db", type=float, default=-4.0)
    ap.add_argument("--spectral-floor", type=float, default=0.08)
    ap.add_argument("--limit", type=int, default=0,
                    help="Process only the first N WAV files (0 = all); use for pilot testing.")
    ap.add_argument("--fast-no-denoise", action="store_true",
                    help="Alias for a quick diagnostic run without denoising.")
    args = ap.parse_args()

    root = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"Input directory does not exist or is not a directory: {root}")
    if out_dir == root or root in out_dir.parents:
        warnings.warn("Output is inside the input directory. Use a separate output directory to avoid reprocessing generated files.")

    cfg = Config(
        denoise=not (args.no_denoise or args.fast_no_denoise),
        band_low_hz=args.band_low, band_high_hz=args.band_high,
        min_duration_s=args.min_duration, max_duration_s=args.max_duration,
        merge_gap_s=args.merge_gap, min_snr_db=args.min_snr_db,
        spectral_floor=args.spectral_floor
    )
    patterns = root.rglob("*") if args.recursive else root.glob("*")
    files = sorted(p for p in patterns if p.is_file() and p.suffix.lower() == ".wav"
                   and out_dir not in p.parents)
    if not files:
        raise SystemExit(f"No WAV files found in {root}. Add --recursive if recordings are in subfolders.")
    if args.limit > 0:
        files = files[:args.limit]

    print(f"Input WAV files selected: {len(files)}")
    print(f"Denoising enabled: {cfg.denoise}")
    print(f"Output directory: {out_dir}")
    all_segments, all_diag = [], []
    for i, path in enumerate(files, start=1):
        seg_rows, diag = process_file(path, root, out_dir, cfg)
        all_segments.extend(seg_rows)
        all_diag.append(diag)
        print(f"[{i}/{len(files)}] {diag.get('status')} | {diag.get('recording_id')} | candidates={diag.get('accepted_candidates', 0)}")
        if diag.get("status") == "error":
            print(f"    ERROR DETAIL: {diag.get('error', 'No exception detail captured')}")

    out_dir.mkdir(parents=True, exist_ok=True)
    seg_cols = [
        "recording_id", "source_path", "sample_rate_hz", "recording_duration_sec",
        "candidate_id", "start_sample", "end_sample", "start_sec", "end_sec",
        "duration_sec", "segment_rms", "local_contrast_db_proxy", "segment_path", "denoised_path"
    ]
    pd.DataFrame(all_segments, columns=seg_cols).to_csv(out_dir / "segment_manifest.csv", index=False)
    pd.DataFrame(all_diag).to_csv(out_dir / "recording_diagnostics.csv", index=False)
    pd.Series(asdict(cfg)).to_json(out_dir / "config.json", indent=2)
    print("\nFinished.")
    print(f"Recordings processed: {len(all_diag)}")
    print(f"Accepted candidate segments: {len(all_segments)}")
    print(f"Output directory: {out_dir}")
    print("Review samples and diagnostics before treating candidates as respiratory cycles.")


if __name__ == "__main__":
    main()
