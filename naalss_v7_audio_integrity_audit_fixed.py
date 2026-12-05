#!/usr/bin/env python3
"""NAALSS v7: source-audio integrity and spectrum audit (diagnostic only).

This script does NOT perform segmentation or alter recordings. It records WAV
metadata, computes whole-recording spectral power by frequency band with a
higher-resolution Welch estimate, and saves waveform/PSD plots for inspection.

Dependencies: numpy, scipy, soundfile, pandas, matplotlib
"""
from __future__ import annotations
import argparse
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
from scipy.integrate import trapezoid

EPS = 1e-15
VERSION = "NAALSS_v7_source_audio_integrity_audit"


def band_power(freqs, psd, lo, hi):
    mask = (freqs >= lo) & (freqs < hi)
    if not np.any(mask):
        return 0.0
    if np.sum(mask) == 1:
        return float(psd[mask][0] * (freqs[1] - freqs[0]))
    return float(trapezoid(psd[mask], freqs[mask]))


def spectral_stats(x, sr):
    """Welch spectrum with 2-second windows where possible (higher resolution)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 32 or sr <= 0:
        return {}
    ac = x - np.mean(x)
    nperseg = min(len(ac), max(256, int(round(sr * 2.0))))
    noverlap = nperseg // 2
    freqs, psd = signal.welch(
        ac, fs=sr, window="hann", nperseg=nperseg,
        noverlap=noverlap, detrend="constant", scaling="density"
    )
    psd = np.nan_to_num(psd, nan=0.0, posinf=0.0, neginf=0.0)
    psd = np.maximum(psd, 0.0)
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else float(sr)
    nyq = sr / 2.0
    bands = [
        ("0_20", 0.0, min(20.0, nyq)),
        ("20_80", 20.0, min(80.0, nyq)),
        ("80_250", 80.0, min(250.0, nyq)),
        ("250_500", 250.0, min(500.0, nyq)),
        ("500_1500", 500.0, min(1500.0, nyq)),
        ("1500_nyquist", 1500.0, nyq + df * 0.5),
    ]
    powers = {name: band_power(freqs, psd, lo, hi) for name, lo, hi in bands}
    total = float(sum(powers.values()))
    out = {
        "welch_nperseg": int(nperseg),
        "frequency_resolution_hz": df,
        "spectral_centroid_hz": float(np.sum(freqs * psd) / (np.sum(psd) + EPS)),
        "dominant_frequency_5_1800_hz": float("nan"),
    }
    target = (freqs >= 5.0) & (freqs <= min(1800.0, nyq))
    if np.any(target):
        out["dominant_frequency_5_1800_hz"] = float(freqs[target][np.argmax(psd[target])])
    for name, power in powers.items():
        out[f"power_{name}"] = power
        out[f"power_fraction_{name}"] = power / total if total > EPS else float("nan")
    # Diagnose narrow, low-frequency peaks in an explicitly labelled way.
    low = (freqs >= 5.0) & (freqs < min(80.0, nyq))
    high = (freqs >= 80.0) & (freqs < min(1500.0, nyq))
    out["dominant_peak_5_80_hz"] = (
        float(freqs[low][np.argmax(psd[low])]) if np.any(low) else float("nan")
    )
    out["dominant_peak_80_1500_hz"] = (
        float(freqs[high][np.argmax(psd[high])]) if np.any(high) else float("nan")
    )
    return out, freqs, psd


def analyze_file(path: Path, root: Path, output: Path):
    info = sf.info(str(path))
    audio, sr = sf.read(str(path), dtype="float64", always_2d=True)
    n_samples, channels = audio.shape
    mono = np.mean(audio, axis=1)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    duration = n_samples / float(sr) if sr else 0.0
    raw_rms = float(np.sqrt(np.mean(mono * mono) + EPS))
    mean_amp = float(np.mean(mono))
    ac = mono - mean_amp
    ac_rms = float(np.sqrt(np.mean(ac * ac) + EPS))
    peak_abs = float(np.max(np.abs(mono))) if mono.size else 0.0
    clip_frac = float(np.mean(np.abs(mono) >= 0.999)) if mono.size else 0.0
    stats = spectral_stats(mono, sr)
    if stats:
        bandstats, freqs, psd = stats
    else:
        bandstats, freqs, psd = {}, np.array([]), np.array([])

    # Show the exact effect of the detector's 80-Hz high-pass boundary.
    nyq = sr / 2.0
    hi = min(1800.0, nyq * 0.90)
    filt_stats = {}
    filtered = mono.copy()
    if sr > 0 and hi > 90.0 and len(mono) > 64:
        try:
            sos = signal.butter(4, [80.0, hi], btype="bandpass", fs=sr, output="sos")
            filtered = signal.sosfiltfilt(sos, ac)
            filtered_rms = float(np.sqrt(np.mean(filtered * filtered) + EPS))
            filt_stats["filtered_rms_80_to_upper_hz"] = filtered_rms
            filt_stats["filtered_to_ac_rms_db"] = float(
                20.0 * np.log10((filtered_rms + EPS) / (ac_rms + EPS))
            )
        except Exception as exc:
            filt_stats["filter_error"] = repr(exc)
            filtered_rms = float("nan")
    else:
        filt_stats["filter_error"] = "not enough samples or invalid filter frequencies"
        filtered_rms = float("nan")

    if bandstats:
        lowfrac = bandstats.get("power_fraction_0_20", 0) + bandstats.get("power_fraction_20_80", 0)
        midfrac = sum(bandstats.get(f"power_fraction_{b}", 0) for b in
                      ["80_250", "250_500", "500_1500", "1500_nyquist"])
    else:
        lowfrac, midfrac = float("nan"), float("nan")
    flags = []
    if np.isfinite(lowfrac) and lowfrac >= 0.80:
        flags.append("raw_power_below_80_hz_ge_80pct")
    if np.isfinite(bandstats.get("dominant_frequency_5_1800_hz", np.nan)) and bandstats["dominant_frequency_5_1800_hz"] < 80:
        flags.append("dominant_frequency_below_80_hz")
    if np.isfinite(filt_stats.get("filtered_to_ac_rms_db", np.nan)) and filt_stats["filtered_to_ac_rms_db"] < -15:
        flags.append("80hz_bandpass_attenuates_rms_over_15db")
    if clip_frac >= 0.001:
        flags.append("possible_clipping")
    if not flags:
        flags.append("no_basic_audit_flag")

    rel = str(path.relative_to(root))
    row = {
        "recording": rel,
        "file_format": info.format,
        "subtype": info.subtype,
        "channels": int(channels),
        "sample_rate_hz": int(sr),
        "frames": int(n_samples),
        "duration_s": duration,
        "mean_amplitude": mean_amp,
        "raw_rms": raw_rms,
        "ac_rms_after_mean_removal": ac_rms,
        "peak_abs": peak_abs,
        "clipped_sample_fraction": clip_frac,
        "signal_quality_flags": ";".join(flags),
        **bandstats,
        **filt_stats,
    }

    # Plots: waveform, high-resolution PSD, and spectrogram.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rel_stem = Path(rel).with_suffix("")
    safe_name = "__".join(rel_stem.parts).replace(" ", "_")
    plot_path = output / "spectrum_plots" / f"{safe_name}_spectrum.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    stride = max(1, int(np.ceil(len(mono) / 50000)))
    t = np.arange(0, len(mono), stride) / float(sr)
    fig, axes = plt.subplots(3, 1, figsize=(13, 10))
    axes[0].plot(t, mono[::stride], linewidth=0.45)
    axes[0].set_title(f"{rel} | {sr} Hz | {duration:.3f} s | {info.format}/{info.subtype}")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.2)
    if freqs.size:
        axes[1].plot(freqs, 10 * np.log10(psd + EPS), linewidth=0.75)
        axes[1].set_xlim(0, min(1800, sr / 2))
        axes[1].set_xlabel("Frequency (Hz)")
        axes[1].set_ylabel("PSD (dB/Hz)")
        axes[1].grid(True, alpha=0.2)
        for cutoff in (20, 80, 250, 500):
            if cutoff < sr / 2:
                axes[1].axvline(cutoff, linestyle="--", linewidth=0.7, alpha=0.6)
    axes[2].specgram(mono, NFFT=min(1024, max(128, 2**int(np.floor(np.log2(max(128, min(len(mono), 1024))))))),
                     Fs=sr, noverlap=None, cmap="viridis")
    axes[2].set_ylim(0, min(1800, sr / 2))
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=130)
    plt.close(fig)
    row["spectrum_plot"] = str(Path("spectrum_plots") / plot_path.name)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Folder containing source WAV files")
    ap.add_argument("--output", required=True, help="Output folder")
    ap.add_argument("--recursive", action="store_true", help="Search subfolders")
    ap.add_argument("--limit", type=int, default=10, help="Maximum files to analyze; use 0 for all")
    args = ap.parse_args()
    root = Path(args.input).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"Input folder does not exist or is not a directory: {root}")
    out.mkdir(parents=True, exist_ok=True)
    iterator = root.rglob("*") if args.recursive else root.iterdir()
    files = sorted(p for p in iterator if p.is_file() and p.suffix.lower() in {".wav", ".wave"})
    if args.limit > 0:
        files = files[:args.limit]
    rows, errors = [], []
    plots_written = 0
    for i, path in enumerate(files, 1):
        try:
            rows.append(analyze_file(path, root, out))
            plots_written += 1
        except Exception as exc:
            errors.append({"recording": str(path), "error": repr(exc), "traceback": traceback.format_exc(limit=2)})
        if i % 25 == 0:
            print(f"Audited {i}/{len(files)} files...", flush=True)
    pd.DataFrame(rows).to_csv(out / "source_audio_audit.csv", index=False)
    pd.DataFrame(errors, columns=["recording", "error", "traceback"]).to_csv(out / "processing_errors.csv", index=False)
    if rows:
        df = pd.DataFrame(rows)
        low = df.get("power_fraction_0_20", pd.Series(dtype=float)).fillna(0) + df.get("power_fraction_20_80", pd.Series(dtype=float)).fillna(0)
        summary = {
            "algorithm_version": VERSION,
            "input": str(root),
            "output": str(out),
            "files_found_and_selected": len(files),
            "files_analyzed": len(rows),
            "errors": len(errors),
            "plots_written": plots_written,
            "median_raw_power_fraction_below_80_hz": float(np.median(low)) if len(low) else None,
            "files_with_raw_power_below_80_hz_ge_80pct": int(np.sum(low >= 0.80)) if len(low) else 0,
            "median_raw_dominant_frequency_hz": float(df["dominant_frequency_5_1800_hz"].median()) if "dominant_frequency_5_1800_hz" in df else None,
            "median_filter_rms_attenuation_db": float(df["filtered_to_ac_rms_db"].median()) if "filtered_to_ac_rms_db" in df else None,
            "note": "Diagnostic audit only. Flags are not a validated noise classifier and do not establish that the recordings are invalid."
        }
    else:
        summary = {
            "algorithm_version": VERSION, "input": str(root), "output": str(out),
            "files_found_and_selected": len(files), "files_analyzed": 0,
            "errors": len(errors), "plots_written": plots_written,
            "note": "No audio files were successfully analyzed."
        }
    with open(out / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Results saved to: {out}")


if __name__ == "__main__":
    main()
