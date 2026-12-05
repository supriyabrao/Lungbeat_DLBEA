#!/usr/bin/env python3
"""Q-CAST: Quality-Conditioned Adaptive Cycle Segmentation and Temporal uncertainty.

Research prototype for supervised respiratory-cycle boundary detection.

Training data:
  * ICBHI-style: each WAV has a same-stem TXT file whose first two columns are
    cycle start/end seconds (optional columns 3/4 are crackle/wheeze labels).
  * Or CSV annotations with one row per cycle and columns recording,start_sec,end_sec;
    optional patient_id. `recording` may be a filename or path relative to data-root.

Outputs in train mode:
  qcast_model.pt, training_history.csv, test_predictions.csv,
  benchmark_summary.json, test_recording_metrics.csv.

Outputs in predict mode:
  predictions.csv (one detected cycle per row).

Dependencies: numpy, scipy, pandas, soundfile, torch.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy import signal
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.signal import resample_poly
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

VERSION = "Q-CAST-1.0.0-quality-gated-calibrated"
EPS = 1e-8


@dataclass
class Record:
    path: Path
    relative: str
    patient_id: str
    cycles: list[tuple[float, float]]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_patient_id(path: Path) -> str:
    """ICBHI uses the first underscore-delimited filename token as patient ID."""
    token = path.stem.split("_")[0]
    return token if token else path.parent.name


def normalize_recording_key(value: Any) -> str:
    s = str(value).strip().replace("\\", "/")
    return s.lower()


def find_wavs(root: Path, recursive: bool = True) -> list[Path]:
    it = root.rglob("*") if recursive else root.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in {".wav", ".wave"})


def parse_sidecar(txt: Path) -> list[tuple[float, float]]:
    cycles: list[tuple[float, float]] = []
    try:
        arr = np.loadtxt(txt, dtype=float, ndmin=2)
        if arr.size == 0:
            return cycles
        for row in arr:
            if len(row) >= 2 and np.isfinite(row[0]) and np.isfinite(row[1]):
                a, b = float(row[0]), float(row[1])
                if a >= 0 and b > a:
                    cycles.append((a, b))
    except (ValueError, OSError):
        # Tolerate tab- or comma-separated four-column annotation files.
        try:
            df = pd.read_csv(txt, sep=r"[\s,;]+", header=None, engine="python", comment="#")
            for _, row in df.iterrows():
                a, b = float(row.iloc[0]), float(row.iloc[1])
                if np.isfinite(a) and np.isfinite(b) and a >= 0 and b > a:
                    cycles.append((a, b))
        except Exception:
            return []
    return sorted(cycles)


def load_records(root: Path, annotations_csv: Path | None, recursive: bool, max_recordings: int = 0,
                 require_annotations: bool = True) -> list[Record]:
    wavs = find_wavs(root, recursive=recursive)
    if max_recordings > 0:
        wavs = wavs[:max_recordings]
    if not wavs:
        raise ValueError(f"No WAV files found under: {root}")

    if annotations_csv is None:
        records: list[Record] = []
        for wav in wavs:
            sidecar = wav.with_suffix(".txt")
            if not sidecar.exists():
                continue
            cycles = parse_sidecar(sidecar)
            records.append(Record(wav, str(wav.relative_to(root)), infer_patient_id(wav), cycles))
        if require_annotations and not records:
            raise ValueError(
                "No paired .txt annotation files found. For training, use annotated WAV/TXT data "
                "such as ICBHI, or provide --annotations-csv. The Asthma Detection Dataset can be "
                "used for prediction after training, but disease labels alone are not cycle boundaries."
            )
        return records

    ann = pd.read_csv(annotations_csv)
    aliases = {c.lower().strip(): c for c in ann.columns}
    def choose(names: list[str], required: bool = True) -> str | None:
        for n in names:
            if n in aliases:
                return aliases[n]
        if required:
            raise ValueError(f"Annotation CSV must include one of these columns: {names}. Found {list(ann.columns)}")
        return None
    rec_col = choose(["recording", "file", "filename", "wav", "wav_path", "path", "audio"])
    start_col = choose(["start_sec", "start", "start_time", "cycle_start"])
    end_col = choose(["end_sec", "end", "end_time", "cycle_end"])
    patient_col = choose(["patient_id", "subject_id", "subject", "patient"], required=False)

    lookup: dict[str, Path] = {}
    basename_map: dict[str, list[Path]] = {}
    for w in wavs:
        rel = str(w.relative_to(root)).replace("\\", "/")
        lookup[normalize_recording_key(rel)] = w
        lookup[normalize_recording_key(str(w))] = w
        basename_map.setdefault(w.name.lower(), []).append(w)
        basename_map.setdefault(w.stem.lower(), []).append(w)
    cycles_by_path: dict[Path, list[tuple[float, float]]] = {}
    patient_by_path: dict[Path, str] = {}
    for _, row in ann.iterrows():
        key = normalize_recording_key(row[rec_col])
        wav = lookup.get(key)
        if wav is None:
            # Paths from annotation exports are often absolute on another machine.
            base = Path(str(row[rec_col]).replace("\\", "/")).name.lower()
            stem = Path(base).stem.lower()
            matches = basename_map.get(base) or basename_map.get(stem) or []
            if len(matches) == 1:
                wav = matches[0]
            elif len(matches) > 1:
                # Prefer suffix-relative match if annotation path contains a relative path.
                suffix_matches = [p for p in matches if normalize_recording_key(str(p.relative_to(root))).endswith(key)]
                if len(suffix_matches) == 1:
                    wav = suffix_matches[0]
                else:
                    raise ValueError(f"Ambiguous recording filename in annotations CSV: {row[rec_col]}")
        if wav is None:
            continue
        if wav not in cycles_by_path:
            cycles_by_path[wav] = []
            patient_by_path[wav] = str(row[patient_col]) if patient_col and pd.notna(row[patient_col]) else infer_patient_id(wav)
        a, b = row[start_col], row[end_col]
        # An empty pair can represent an explicitly reviewed recording with no cycles.
        if pd.isna(a) or pd.isna(b):
            continue
        a, b = float(a), float(b)
        if a >= 0 and b > a:
            cycles_by_path[wav].append((a, b))
    records = []
    for wav, cycles in cycles_by_path.items():
        rel = str(wav.relative_to(root))
        records.append(Record(wav, rel, patient_by_path.get(wav, infer_patient_id(wav)), sorted(cycles)))
    if require_annotations and not records:
        raise ValueError("No annotation CSV rows matched any WAV file. Check the recording column and paths.")
    return sorted(records, key=lambda r: r.relative)


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 20.0, fmax: float | None = None) -> np.ndarray:
    fmax = float(fmax or sr / 2)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        left = max(0, min(left, fb.shape[1] - 1))
        center = max(left + 1, min(center, fb.shape[1] - 1))
        right = max(center + 1, min(right, fb.shape[1]))
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / max(1, right - center)
    return fb


def read_mono_resampled(path: Path, target_sr: int) -> tuple[np.ndarray, int, int]:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    source_channels = int(x.shape[1])
    x = np.mean(x, axis=1).astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
    return x, target_sr, source_channels


def extract_features(path: Path, target_sr: int = 4000, n_mels: int = 64,
                     frame_ms: float = 50.0, hop_ms: float = 10.0, n_fft: int = 512) -> tuple[np.ndarray, float, int]:
    """Feature frames: log-mel plus local signal-quality descriptors.

    Quality descriptors are weak acoustic proxies, not medically validated quality labels.
    No hard 80-Hz high-pass is imposed: potentially meaningful low-frequency signal is retained.
    """
    x, sr, channels = read_mono_resampled(path, target_sr)
    frame = max(64, int(round(frame_ms * sr / 1000.0)))
    hop = max(1, int(round(hop_ms * sr / 1000.0)))
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    noverlap = frame - hop
    freqs, times, z = signal.stft(x, fs=sr, window="hann", nperseg=frame,
                                  noverlap=noverlap, nfft=n_fft,
                                  boundary="zeros", padded=True)
    power = np.abs(z).astype(np.float32) ** 2
    fb = mel_filterbank(sr, n_fft, n_mels)
    mel = fb @ power
    logmel = np.log(mel + 1e-10)
    # Scalar robust normalization maintains within-record spectral shape while stabilizing levels.
    med = float(np.median(logmel))
    scale = float(np.std(logmel))
    scale = max(scale, 1e-3)
    logmel = np.clip((logmel - med) / scale, -6.0, 6.0).astype(np.float32)

    # Match each STFT frame to a centered time-domain window for RMS/clipping descriptors.
    half = frame // 2
    padded = np.pad(x, (half, half + frame % 2), mode="constant")
    frame_view = np.lib.stride_tricks.sliding_window_view(padded, frame)[::hop]
    if len(frame_view) > power.shape[1]:
        frame_view = frame_view[:power.shape[1]]
    elif len(frame_view) < power.shape[1]:
        # This should only happen at short-signal boundaries; pad descriptor sequence safely.
        missing = power.shape[1] - len(frame_view)
        frame_view = np.pad(frame_view, ((0, missing), (0, 0)))
    rms = np.sqrt(np.mean(frame_view.astype(np.float32) ** 2, axis=1) + 1e-10)
    log_rms = np.log(rms + 1e-8)
    log_rms = (log_rms - np.median(log_rms)) / max(float(np.std(log_rms)), 0.25)
    clip_fraction = np.mean(np.abs(frame_view) >= 0.999, axis=1).astype(np.float32)
    power_sum = power.sum(axis=0) + 1e-10
    low_mask = freqs < 80.0
    low_ratio = power[low_mask].sum(axis=0) / power_sum if np.any(low_mask) else np.zeros(power.shape[1])
    flatness = np.exp(np.mean(np.log(power + 1e-10), axis=0)) / (np.mean(power + 1e-10, axis=0) + 1e-10)
    normalized_spec = power / power_sum[None, :]
    flux = np.zeros(power.shape[1], dtype=np.float32)
    if power.shape[1] > 1:
        flux[1:] = np.sqrt(np.sum(np.maximum(normalized_spec[:, 1:] - normalized_spec[:, :-1], 0) ** 2, axis=0))
    flux = (flux - float(np.median(flux))) / max(float(np.std(flux)), 1e-3)
    quality = np.vstack([
        np.clip(log_rms, -5, 5),
        np.clip(flatness, 0, 1),
        np.clip(low_ratio, 0, 1),
        np.clip(clip_fraction, 0, 1),
        np.clip(flux, -5, 5),
    ]).astype(np.float32)
    features = np.concatenate([logmel, quality], axis=0).T  # [T, n_mels+5]
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0), len(x) / sr, channels


def targets_for_cycles(n_frames: int, cycles: list[tuple[float, float]], hop_s: float,
                       boundary_sigma_s: float = 0.03) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = np.arange(n_frames, dtype=np.float32) * hop_s
    activity = np.zeros(n_frames, dtype=np.float32)
    starts = np.zeros(n_frames, dtype=np.float32)
    ends = np.zeros(n_frames, dtype=np.float32)
    sigma = max(boundary_sigma_s, hop_s)
    for a, b in cycles:
        if b <= a:
            continue
        idx = (centers >= a) & (centers <= b)
        activity[idx] = 1.0
        starts = np.maximum(starts, np.exp(-0.5 * ((centers - a) / sigma) ** 2).astype(np.float32))
        ends = np.maximum(ends, np.exp(-0.5 * ((centers - b) / sigma) ** 2).astype(np.float32))
    return activity, starts, ends


def split_by_patient(records: list[Record], seed: int, train_fraction: float = 0.70,
                     val_fraction: float = 0.15,
                     excluded_patient_ids: set[str] | None = None
                     ) -> tuple[list[Record], list[Record], list[Record], list[Record]]:
    excluded_patient_ids = excluded_patient_ids or set()
    excluded = [r for r in records if r.patient_id in excluded_patient_ids]
    eligible = [r for r in records if r.patient_id not in excluded_patient_ids]
    patients = sorted({r.patient_id for r in eligible})
    if len(patients) < 10:
        raise ValueError(
            f"Only {len(patients)} eligible patients remain after exclusions. "
            "Need at least 10 for a useful patient-independent split."
        )
    rng = random.Random(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_train = max(1, int(round(n * train_fraction)))
    n_val = max(1, int(round(n * val_fraction)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    train_ids = set(patients[:n_train])
    val_ids = set(patients[n_train:n_train + n_val])
    test_ids = set(patients[n_train + n_val:])
    train = [r for r in eligible if r.patient_id in train_ids]
    val = [r for r in eligible if r.patient_id in val_ids]
    test = [r for r in eligible if r.patient_id in test_ids]
    return train, val, test, excluded


class ChunkDataset(Dataset):
    def __init__(self, records: list[Record], target_sr: int, chunk_frames: int,
                 hop_ms: float = 10.0, n_mels: int = 64, training: bool = False,
                 max_recordings: int = 0):
        self.records = records
        self.chunk_frames = chunk_frames
        self.n_mels = n_mels
        self.training = training
        self.data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Record, float, int]] = []
        self.indices: list[tuple[int, int]] = []
        selected = records[:max_recordings] if max_recordings > 0 else records
        errors = []
        for rec in selected:
            try:
                feat, duration, channels = extract_features(rec.path, target_sr=target_sr, n_mels=n_mels, hop_ms=hop_ms)
                act, st, en = targets_for_cycles(feat.shape[0], rec.cycles, hop_ms / 1000.0)
                ri = len(self.data)
                self.data.append((feat, act, st, en, rec, duration, channels))
                stride = max(1, chunk_frames // 2)
                starts = list(range(0, max(1, feat.shape[0]), stride))
                for s in starts:
                    # Keep all chunks for background as well as annotated-cycle learning.
                    self.indices.append((ri, s))
            except Exception as e:
                errors.append({"recording": rec.relative, "error": repr(e)})
        self.load_errors = errors
        if not self.data:
            raise RuntimeError("No recordings could be featurized; inspect processing_errors.csv or input files.")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        ri, start = self.indices[idx]
        feat, act, st, en, rec, duration, channels = self.data[ri]
        stop = start + self.chunk_frames
        f = feat[start:stop]
        a = act[start:stop]
        s = st[start:stop]
        e = en[start:stop]
        pad = self.chunk_frames - len(f)
        if pad > 0:
            f = np.pad(f, ((0, pad), (0, 0)))
            a = np.pad(a, (0, pad))
            s = np.pad(s, (0, pad))
            e = np.pad(e, (0, pad))
        f = f.copy()
        # Modest feature-space augmentation; it does not replace real noise augmentation.
        if self.training:
            if random.random() < 0.45:
                f[:, :self.n_mels] += np.random.normal(0, 0.035, size=f[:, :self.n_mels].shape).astype(np.float32)
            if random.random() < 0.25:
                width = random.randint(4, min(24, self.chunk_frames))
                begin = random.randint(0, max(0, self.chunk_frames - width))
                f[begin:begin + width, :self.n_mels] = 0.0
            if random.random() < 0.20:
                width = random.randint(2, 8)
                begin = random.randint(0, max(0, self.n_mels - width))
                f[:, begin:begin + min(width, self.n_mels)] = 0.0
        return (torch.from_numpy(f.astype(np.float32)),
                torch.from_numpy(a.astype(np.float32)),
                torch.from_numpy(s.astype(np.float32)),
                torch.from_numpy(e.astype(np.float32)))


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation),
            nn.GroupNorm(num_groups=math.gcd(8, channels), num_channels=channels),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GroupNorm(num_groups=math.gcd(8, channels), num_channels=channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class QCAST(nn.Module):
    """Quality-gated multi-resolution encoder with temporal cycle/boundary heads.

    First n_mels channels are log-mel features; final five channels are acoustic
    quality descriptors (RMS, flatness, low-band ratio, clipping, spectral flux).
    """
    def __init__(self, n_mels: int = 64, channels: int = 64, dropout: float = 0.25):
        super().__init__()
        self.n_mels = n_mels
        self.mel_proj = nn.Conv1d(n_mels, channels, kernel_size=1)
        self.quality_proj = nn.Sequential(
            nn.Conv1d(5, channels, kernel_size=1),
            nn.GroupNorm(num_groups=math.gcd(8, channels), num_channels=channels),
            nn.GELU(),
        )
        self.quality_gate = nn.Sequential(
            nn.Conv1d(5, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.fusion_norm = nn.GroupNorm(num_groups=math.gcd(8, channels), num_channels=channels)
        self.temporal = nn.Sequential(*[
            ResidualDilatedBlock(channels, d, dropout=dropout) for d in (1, 2, 4, 8)
        ])
        self.context = nn.GRU(input_size=channels, hidden_size=48, num_layers=1,
                              batch_first=True, bidirectional=True, dropout=0.0)
        self.head = nn.Sequential(
            nn.Linear(96, 96), nn.GELU(), nn.Dropout(dropout), nn.Linear(96, 5)
        )

    def forward(self, x):
        # x: [B,T,n_mels+5]. Quality descriptors explicitly modulate acoustic features.
        mel = x[..., :self.n_mels].transpose(1, 2)
        quality = x[..., self.n_mels:].transpose(1, 2)
        m = self.mel_proj(mel)
        q = self.quality_proj(quality)
        gate = self.quality_gate(quality)
        h = self.fusion_norm(m * (0.5 + gate) + q)
        h = F.gelu(h)
        h = self.temporal(h).transpose(1, 2)
        h, _ = self.context(h)
        out = self.head(h)
        # cycle activity, start-boundary heatmap, end-boundary heatmap, two log-variances.
        return out[..., :3], out[..., 3:].clamp(-1.0, 2.0)


def focal_bce_logits(logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.65,
                     gamma: float = 2.0, pos_weight: float = 1.0) -> torch.Tensor:
    """Focal BCE for imbalanced framewise activity/boundary targets."""
    pw = torch.tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pw)
    probability = torch.sigmoid(logits)
    p_t = target * probability + (1.0 - target) * (1.0 - probability)
    alpha_t = target * alpha + (1.0 - target) * (1.0 - alpha)
    return (alpha_t * (1.0 - p_t).pow(gamma) * bce).mean()


def heteroscedastic_focal(logits: torch.Tensor, target: torch.Tensor, log_var: torch.Tensor,
                          alpha: float = 0.85, gamma: float = 2.0,
                          pos_weight: float = 5.0) -> torch.Tensor:
    s = torch.clamp(log_var, min=-1.0, max=2.0)
    # Uncertainty affects the per-frame error before reduction; retain a mild regularizer.
    pw = torch.tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pw)
    probability = torch.sigmoid(logits)
    p_t = target * probability + (1.0 - target) * (1.0 - probability)
    alpha_t = target * alpha + (1.0 - target) * (1.0 - alpha)
    focal = alpha_t * (1.0 - p_t).pow(gamma) * bce
    weighted = (torch.exp(-s) * focal + 0.5 * s) * (0.35 + 4.65 * target)
    return weighted.mean() + 0.005 * (s ** 2).mean()


def model_loss(outputs, targets):
    logits, log_vars = outputs
    activity, start, end = targets
    act_loss = focal_bce_logits(logits[..., 0], activity, alpha=0.60, gamma=1.5, pos_weight=2.0)
    start_loss = heteroscedastic_focal(logits[..., 1], start, log_vars[..., 0],
                                       alpha=0.90, gamma=2.0, pos_weight=5.0)
    end_loss = heteroscedastic_focal(logits[..., 2], end, log_vars[..., 1],
                                     alpha=0.90, gamma=2.0, pos_weight=5.0)
    total = act_loss + 1.0 * start_loss + 1.0 * end_loss
    return total, {
        "activity_loss": float(act_loss.detach().cpu()),
        "start_loss": float(start_loss.detach().cpu()),
        "end_loss": float(end_loss.detach().cpu()),
    }


def batched_model_outputs(model: nn.Module, features: np.ndarray, device: torch.device,
                          chunk_frames: int = 512) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    t, f = features.shape
    stride = max(1, chunk_frames // 2)
    accum_logits = np.zeros((t, 3), dtype=np.float32)
    accum_lv = np.zeros((t, 2), dtype=np.float32)
    weights = np.zeros(t, dtype=np.float32)
    starts = list(range(0, max(1, t), stride))
    with torch.no_grad():
        for s in starts:
            e = min(t, s + chunk_frames)
            chunk = features[s:e]
            valid = len(chunk)
            if valid < chunk_frames:
                chunk = np.pad(chunk, ((0, chunk_frames - valid), (0, 0)))
            inp = torch.from_numpy(chunk[None].astype(np.float32)).to(device)
            logits, logv = model(inp)
            logits = logits[0, :valid].cpu().numpy()
            logv = logv[0, :valid].cpu().numpy()
            # triangular blending suppresses window-edge artefacts but never gives zero weight
            ramp = np.minimum(np.arange(valid) + 1, np.arange(valid)[::-1] + 1).astype(np.float32)
            ramp = np.maximum(ramp, 1.0)
            accum_logits[s:e] += logits * ramp[:, None]
            accum_lv[s:e] += logv * ramp[:, None]
            weights[s:e] += ramp
    weights = np.maximum(weights, 1e-6)
    return accum_logits / weights[:, None], accum_lv / weights[:, None]


def merge_boolean_gaps(mask: np.ndarray, max_gap_frames: int) -> np.ndarray:
    if max_gap_frames <= 0 or not mask.any():
        return mask.copy()
    out = mask.copy()
    idx = np.flatnonzero(out)
    for left, right in zip(idx[:-1], idx[1:]):
        if right - left - 1 <= max_gap_frames:
            out[left:right + 1] = True
    return out


def spans_from_mask(mask: np.ndarray) -> list[tuple[int, int]]:
    if len(mask) == 0 or not mask.any():
        return []
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)  # exclusive
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def decode_cycles(logits: np.ndarray, log_vars: np.ndarray, hop_s: float,
                  min_duration_s: float = 0.25, max_duration_s: float = 5.0,
                  activity_threshold: float = 0.5, boundary_threshold: float = 0.25,
                  gap_s: float = 0.10) -> list[dict[str, float]]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    p_act, p_start, p_end = probs.T
    smooth_w = max(1, int(round(0.03 / hop_s)))
    if smooth_w > 1:
        kernel = np.ones(smooth_w, dtype=np.float32) / smooth_w
        p_act = np.convolve(p_act, kernel, mode="same")
    min_frames = max(1, int(round(min_duration_s / hop_s)))
    max_frames = max(min_frames + 1, int(round(max_duration_s / hop_s)))
    distance = max(1, int(round(0.20 / hop_s)))
    starts, _ = find_peaks(p_start, height=boundary_threshold, distance=distance, prominence=0.05)
    ends, _ = find_peaks(p_end, height=boundary_threshold, distance=distance, prominence=0.05)
    active = merge_boolean_gaps(p_act >= activity_threshold, int(round(gap_s / hop_s)))
    spans = spans_from_mask(active)
    used_ends: set[int] = set()
    events: list[dict[str, float]] = []
    for sp_start, sp_end in spans:
        if sp_end - sp_start < min_frames:
            continue
        local_starts = [int(p) for p in starts if sp_start - distance <= p < sp_end]
        local_ends = [int(p) for p in ends if sp_start < p <= sp_end + distance]
        if not local_starts:
            local_starts = [sp_start]
        # pair each start with the first unused plausible end after it
        local_starts = sorted(set(local_starts))
        for j, st in enumerate(local_starts):
            next_st = local_starts[j + 1] if j + 1 < len(local_starts) else sp_end
            valid_ends = [en for en in local_ends if en not in used_ends and st + min_frames <= en <= min(st + max_frames, next_st + distance)]
            if valid_ends:
                en = min(valid_ends, key=lambda q: (q - st) + 0.15 * (1.0 - p_end[q]))
                used_ends.add(en)
            else:
                en = min(sp_end, st + max_frames)
                if en - st < min_frames:
                    continue
            st_ref = max(sp_start, min(st, sp_end - min_frames))
            en_ref = max(st_ref + min_frames, min(en, sp_end))
            if en_ref - st_ref < min_frames:
                continue
            confidence = float(np.mean(p_act[st_ref:en_ref]))
            unc = float(np.mean(np.exp(log_vars[st_ref:en_ref, :].mean(axis=1))))
            events.append({"start_sec": st_ref * hop_s, "end_sec": en_ref * hop_s,
                           "duration_sec": (en_ref - st_ref) * hop_s,
                           "activity_confidence": confidence,
                           "boundary_uncertainty_proxy": unc,
                           "start_confidence": float(p_start[st_ref]),
                           "end_confidence": float(p_end[min(en_ref - 1, len(p_end) - 1)])})
    # Remove near-duplicate intervals if two neighbouring start peaks yield near-identical cycles.
    events.sort(key=lambda x: x["start_sec"])
    dedup: list[dict[str, float]] = []
    for ev in events:
        if dedup and ev["start_sec"] - dedup[-1]["start_sec"] < 0.10 and interval_iou(
            (ev["start_sec"], ev["end_sec"]), (dedup[-1]["start_sec"], dedup[-1]["end_sec"])) > 0.75:
            if ev["activity_confidence"] > dedup[-1]["activity_confidence"]:
                dedup[-1] = ev
        else:
            dedup.append(ev)
    return dedup


def interval_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def fixed_windows(duration_s: float, window_s: float = 1.0, overlap: float = 0.0) -> list[tuple[float, float]]:
    step = window_s * (1.0 - overlap)
    if step <= 0:
        raise ValueError("Fixed-window step must be positive; overlap must be below 1.")
    out = []
    start = 0.0
    while start < duration_s - 1e-9:
        out.append((start, min(duration_s, start + window_s)))
        start += step
    return out


def event_metrics(pred: list[tuple[float, float]], truth: list[tuple[float, float]], iou_threshold: float = 0.5) -> dict[str, float | int]:
    if not pred and not truth:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0,
                "mean_matched_iou": float("nan"), "mean_start_abs_error_ms": float("nan"), "mean_end_abs_error_ms": float("nan")}
    if not pred or not truth:
        return {"tp": 0, "fp": len(pred), "fn": len(truth), "precision": 0.0,
                "recall": 0.0, "f1": 0.0, "mean_matched_iou": float("nan"),
                "mean_start_abs_error_ms": float("nan"), "mean_end_abs_error_ms": float("nan")}
    ious = np.array([[interval_iou(p, g) for g in truth] for p in pred], dtype=np.float64)
    # Hungarian cost maximizes the number of IoU-qualified one-to-one matches first.
    cost = np.where(ious >= iou_threshold, ious - 2.0, ious)
    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if ious[i, j] >= iou_threshold]
    tp = len(pairs); fp = len(pred) - tp; fn = len(truth) - tp
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    miou = float(np.mean([ious[i, j] for i, j in pairs])) if pairs else float("nan")
    sa = float(np.mean([abs(pred[i][0] - truth[j][0]) * 1000 for i, j in pairs])) if pairs else float("nan")
    ea = float(np.mean([abs(pred[i][1] - truth[j][1]) * 1000 for i, j in pairs])) if pairs else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
            "mean_matched_iou": miou, "mean_start_abs_error_ms": sa, "mean_end_abs_error_ms": ea}


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[QCAST, dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = QCAST(n_mels=cfg["n_mels"], channels=cfg["channels"], dropout=cfg["dropout"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, cfg


def predict_one(model: QCAST, rec: Record, cfg: dict[str, Any], device: torch.device,
                chunk_frames: int, min_duration_s: float, max_duration_s: float,
                activity_threshold: float, boundary_threshold: float, gap_s: float) -> tuple[list[dict[str, float]], float, int]:
    feat, duration, channels = extract_features(rec.path, target_sr=cfg["target_sr"], n_mels=cfg["n_mels"],
                                                hop_ms=cfg["hop_ms"], frame_ms=cfg["frame_ms"], n_fft=cfg["n_fft"])
    logits, log_vars = batched_model_outputs(model, feat, device, chunk_frames=chunk_frames)
    events = decode_cycles(logits, log_vars, cfg["hop_ms"] / 1000.0, min_duration_s=min_duration_s,
                           max_duration_s=max_duration_s, activity_threshold=activity_threshold,
                           boundary_threshold=boundary_threshold, gap_s=gap_s)
    return events, duration, channels



def fbeta_score(precision: float, recall: float, beta: float = 0.5) -> float:
    b2 = beta * beta
    den = b2 * precision + recall
    return float((1.0 + b2) * precision * recall / den) if den > 0 else 0.0


def prepare_eval_cache(model: nn.Module, dataset: ChunkDataset, device: torch.device,
                       chunk_frames: int, hop_s: float) -> list[dict[str, Any]]:
    """Cache validation logits once so decoder calibration does not rerun the network."""
    cache: list[dict[str, Any]] = []
    for feat, _act, _st, _en, rec, duration, channels in dataset.data:
        logits, log_vars = batched_model_outputs(model, feat, device, chunk_frames=chunk_frames)
        truth = [(max(0.0, a), min(duration, b)) for a, b in rec.cycles
                 if min(duration, b) > max(0.0, a)]
        cache.append({"record": rec, "duration": duration, "channels": channels,
                      "truth": truth, "logits": logits, "log_vars": log_vars, "hop_s": hop_s})
    return cache


def metrics_for_cache(cache: list[dict[str, Any]], method: str,
                      decoder: dict[str, float] | None = None,
                      window_s: float = 1.0, overlap: float = 0.0,
                      iou_threshold: float = 0.5) -> tuple[dict[str, float], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for item in cache:
        if method == "qcast":
            assert decoder is not None
            events = decode_cycles(
                item["logits"], item["log_vars"], item["hop_s"],
                min_duration_s=decoder["min_duration_s"],
                max_duration_s=decoder["max_duration_s"],
                activity_threshold=decoder["activity_threshold"],
                boundary_threshold=decoder["boundary_threshold"],
                gap_s=decoder["gap_s"],
            )
            pred = [(e["start_sec"], e["end_sec"]) for e in events]
        else:
            pred = fixed_windows(item["duration"], window_s=window_s, overlap=overlap)
        m = event_metrics(pred, item["truth"], iou_threshold)
        row = {"patient_id": item["record"].patient_id, "recording": item["record"].relative,
               **m}
        rows.append(row)
    if not rows:
        return {"macro_f05": 0.0, "macro_f1": 0.0, "macro_precision": 0.0,
                "macro_recall": 0.0, "macro_iou": float("nan"), "macro_boundary_error_ms": float("nan")}, rows
    df = pd.DataFrame(rows)
    # Patient-macro selection prevents subjects with many microphone/chest-location
    # recordings from dominating validation calibration.
    patient_metrics = []
    for patient, group in df.groupby("patient_id"):
        tp = int(pd.to_numeric(group["tp"], errors="coerce").fillna(0).sum())
        fp = int(pd.to_numeric(group["fp"], errors="coerce").fillna(0).sum())
        fn = int(pd.to_numeric(group["fn"], errors="coerce").fillna(0).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
        iou_vals = pd.to_numeric(group["mean_matched_iou"], errors="coerce").to_numpy(dtype=float)
        start_vals = pd.to_numeric(group["mean_start_abs_error_ms"], errors="coerce").to_numpy(dtype=float)
        end_vals = pd.to_numeric(group["mean_end_abs_error_ms"], errors="coerce").to_numpy(dtype=float)
        patient_metrics.append({
            "precision": precision, "recall": recall, "f1": f1,
            "f05": fbeta_score(precision, recall, 0.5),
            "iou": float(np.nanmean(iou_vals)) if np.isfinite(iou_vals).any() else float("nan"),
            "boundary": float(np.nanmean(np.r_[start_vals, end_vals])) if (np.isfinite(start_vals).any() or np.isfinite(end_vals).any()) else float("nan")
        })
    pm = pd.DataFrame(patient_metrics)
    return {
        "macro_f05": float(pm["f05"].mean()),
        "macro_f1": float(pm["f1"].mean()),
        "macro_precision": float(pm["precision"].mean()),
        "macro_recall": float(pm["recall"].mean()),
        "macro_iou": float(pm["iou"].mean()) if pm["iou"].notna().any() else float("nan"),
        "macro_boundary_error_ms": float(pm["boundary"].mean()) if pm["boundary"].notna().any() else float("nan"),
    }, rows


def calibrate_qcast_decoder(cache: list[dict[str, Any]], max_duration_s: float,
                            iou_threshold: float) -> tuple[dict[str, float], pd.DataFrame]:
    # Thresholds are selected ONLY on validation patients.
    grid = []
    for act in (0.35, 0.45, 0.55, 0.65):
        for boundary in (0.15, 0.25, 0.35, 0.45):
            for gap in (0.05, 0.10, 0.20):
                for min_dur in (0.20, 0.30, 0.40):
                    cfg = {"activity_threshold": act, "boundary_threshold": boundary,
                           "gap_s": gap, "min_duration_s": min_dur,
                           "max_duration_s": max_duration_s}
                    m, _ = metrics_for_cache(cache, "qcast", decoder=cfg, iou_threshold=iou_threshold)
                    grid.append({**cfg, **m})
    table = pd.DataFrame(grid).sort_values(
        ["macro_f05", "macro_f1", "macro_precision", "macro_iou"],
        ascending=[False, False, False, False], na_position="last"
    ).reset_index(drop=True)
    best_row = table.iloc[0]
    best = {k: float(best_row[k]) for k in
            ("activity_threshold", "boundary_threshold", "gap_s", "min_duration_s", "max_duration_s")}
    return best, table


def calibrate_fixed_baseline(cache: list[dict[str, Any]], iou_threshold: float
                             ) -> tuple[dict[str, float], pd.DataFrame]:
    # A single 1-s/no-overlap baseline is weak for multi-second cycles. Select the
    # best fixed window size/overlap on validation, then freeze it for test.
    grid = []
    for window_s in (0.75, 1.0, 1.5, 2.0, 2.5, 2.7, 3.0, 3.5, 4.0, 5.0, 6.0):
        for overlap in (0.0, 0.25, 0.50):
            m, _ = metrics_for_cache(cache, "fixed", window_s=window_s,
                                     overlap=overlap, iou_threshold=iou_threshold)
            grid.append({"window_s": window_s, "overlap": overlap, **m})
    table = pd.DataFrame(grid).sort_values(
        ["macro_f05", "macro_f1", "macro_precision", "macro_iou"],
        ascending=[False, False, False, False], na_position="last"
    ).reset_index(drop=True)
    best_row = table.iloc[0]
    return {"window_s": float(best_row["window_s"]),
            "overlap": float(best_row["overlap"])}, table


def aggregate_test_metrics(rows: list[dict[str, Any]], prefix: str) -> dict[str, float | int]:
    df = pd.DataFrame(rows)
    cols = [f"{prefix}_{x}" for x in ("tp", "fp", "fn", "precision", "recall", "f1", "mean_matched_iou",
                                       "mean_start_abs_error_ms", "mean_end_abs_error_ms")]
    if df.empty:
        return {}
    tp = int(pd.to_numeric(df[f"{prefix}_tp"], errors="coerce").fillna(0).sum())
    fp = int(pd.to_numeric(df[f"{prefix}_fp"], errors="coerce").fillna(0).sum())
    fn = int(pd.to_numeric(df[f"{prefix}_fn"], errors="coerce").fillna(0).sum())
    micro_p = tp / max(1, tp + fp)
    micro_r = tp / max(1, tp + fn)
    micro_f1 = 2 * micro_p * micro_r / max(1e-12, micro_p + micro_r)
    patient_rows = []
    for patient, g in df.groupby("patient_id"):
        ptp = int(pd.to_numeric(g[f"{prefix}_tp"], errors="coerce").fillna(0).sum())
        pfp = int(pd.to_numeric(g[f"{prefix}_fp"], errors="coerce").fillna(0).sum())
        pfn = int(pd.to_numeric(g[f"{prefix}_fn"], errors="coerce").fillna(0).sum())
        pp = ptp / max(1, ptp + pfp); pr = ptp / max(1, ptp + pfn)
        patient_rows.append({"patient_id": patient, "f1": 2 * pp * pr / max(1e-12, pp + pr)})
    rec_macro = {c: float(pd.to_numeric(df[f"{prefix}_{c}"], errors="coerce").mean())
                 for c in ("precision", "recall", "f1", "mean_matched_iou",
                           "mean_start_abs_error_ms", "mean_end_abs_error_ms")}
    return {"tp": tp, "fp": fp, "fn": fn, "micro_precision": micro_p,
            "micro_recall": micro_r, "micro_f1": micro_f1,
            "macro_recording_precision": rec_macro["precision"],
            "macro_recording_recall": rec_macro["recall"],
            "macro_recording_f1": rec_macro["f1"],
            "macro_recording_iou": rec_macro["mean_matched_iou"],
            "macro_recording_start_error_ms": rec_macro["mean_start_abs_error_ms"],
            "macro_recording_end_error_ms": rec_macro["mean_end_abs_error_ms"],
            "macro_patient_f1": float(np.mean([x["f1"] for x in patient_rows])) if patient_rows else 0.0}


def patient_bootstrap_f1_difference(rows: list[dict[str, Any]], n_boot: int = 1000,
                                    seed: int = 7301) -> dict[str, float]:
    df = pd.DataFrame(rows)
    if df.empty:
        return {"delta_micro_f1": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    agg = df.groupby("patient_id")[["qcast_tp", "qcast_fp", "qcast_fn", "fixed_best_tp", "fixed_best_fp", "fixed_best_fn"]].sum()
    patients = agg.index.to_list()
    def f1_counts(vals, prefix):
        tp = vals[f"{prefix}_tp"].sum(); fp = vals[f"{prefix}_fp"].sum(); fn = vals[f"{prefix}_fn"].sum()
        p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
        return 2*p*r/max(1e-12,p+r)
    delta = f1_counts(agg, "qcast") - f1_counts(agg, "fixed_best")
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(patients), size=len(patients))
        boot = agg.iloc[ix]
        samples.append(f1_counts(boot, "qcast") - f1_counts(boot, "fixed_best"))
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {"delta_micro_f1": float(delta), "ci95_low": float(lo), "ci95_high": float(hi),
            "bootstrap_replicates": int(n_boot), "bootstrap_unit": "patient"}

def training_loop(model: QCAST, train_ds: ChunkDataset, val_ds: ChunkDataset,
                  device: torch.device, epochs: int, batch_size: int, lr: float,
                  output_dir: Path, num_workers: int = 0,
                  early_stopping_patience: int = 6,
                  min_duration_s: float = 0.2, max_duration_s: float = 16.0,
                  hop_s: float = 0.01) -> tuple[QCAST, list[dict[str, float]]]:
    # Equalize recording contribution: every recording has the same total sampling weight,
    # regardless of its duration or number of overlapping chunks.
    chunk_counts: dict[int, int] = {}
    for rec_index, _ in train_ds.indices:
        chunk_counts[rec_index] = chunk_counts.get(rec_index, 0) + 1
    sample_weights = [1.0 / max(1, chunk_counts[ri]) for ri, _ in train_ds.indices]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_dl = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
                          pin_memory=(device.type == "cuda"), drop_last=False)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=(device.type == "cuda"), drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_val_loss = float("inf")
    best_val_f05 = -1.0
    best_val_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    best_path = output_dir / "qcast_best_state.pt"
    history = []
    for epoch in range(1, epochs + 1):
        model.train(); train_total = 0.0; train_n = 0
        for xb, act, st, en in train_dl:
            xb, act, st, en = xb.to(device), act.to(device), st.to(device), en.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                outs = model(xb)
                loss, _ = model_loss(outs, (act, st, en))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer); scaler.update()
            train_total += float(loss.detach().cpu()); train_n += 1
        model.eval(); val_total = 0.0; val_n = 0
        with torch.no_grad():
            for xb, act, st, en in val_dl:
                xb, act, st, en = xb.to(device), act.to(device), st.to(device), en.to(device)
                with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    loss, _ = model_loss(model(xb), (act, st, en))
                val_total += float(loss.detach().cpu()); val_n += 1
        tr = train_total / max(1, train_n); va = val_total / max(1, val_n)
        scheduler.step(va)
        # Select checkpoints using a cycle-level validation metric, not framewise BCE alone.
        # Thresholds are intentionally fixed during epoch selection; the full decoder grid is
        # calibrated only once after the best epoch is restored.
        val_cache = prepare_eval_cache(model, val_ds, device, train_ds.chunk_frames, hop_s)
        monitor_cfg = {"activity_threshold": 0.50, "boundary_threshold": 0.25,
                       "gap_s": 0.10, "min_duration_s": min_duration_s,
                       "max_duration_s": max_duration_s}
        val_score, _ = metrics_for_cache(val_cache, "qcast", decoder=monitor_cfg, iou_threshold=0.5)
        val_f05 = float(val_score["macro_f05"])
        val_f1 = float(val_score["macro_f1"])
        row = {"epoch": epoch, "train_loss": tr, "validation_loss": va,
               "validation_macro_f05": val_f05, "validation_macro_f1": val_f1,
               "validation_macro_precision": float(val_score["macro_precision"]),
               "validation_macro_recall": float(val_score["macro_recall"]),
               "learning_rate": float(optimizer.param_groups[0]["lr"])}
        history.append(row)
        print(f"Epoch {epoch:03d}/{epochs}: train_loss={tr:.4f} val_loss={va:.4f} "
              f"val_F0.5={val_f05:.4f} val_F1={val_f1:.4f} lr={row['learning_rate']:.2e}", flush=True)
        improved = (val_f05 > best_val_f05 + 1e-5) or (
            abs(val_f05 - best_val_f05) <= 1e-5 and val_f1 > best_val_f1 + 1e-5
        )
        if improved:
            best_val_loss = va
            best_val_f05 = val_f05
            best_val_f1 = val_f1
            best_epoch = epoch
            stale_epochs = 0
            torch.save(model.state_dict(), best_path)
        else:
            stale_epochs += 1
        if stale_epochs >= max(1, early_stopping_patience):
            print(
                f"Early stopping at epoch {epoch}; best validation F0.5={best_val_f05:.4f}, "
                f"F1={best_val_f1:.4f} at epoch {best_epoch}.",
                flush=True
            )
            break
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    (output_dir / "training_selection.json").write_text(
        json.dumps({"selection_metric": "validation macro F0.5; tie-break validation macro F1",
                    "best_epoch": best_epoch, "best_validation_loss_at_selected_epoch": best_val_loss,
                    "best_validation_macro_f05": best_val_f05, "best_validation_macro_f1": best_val_f1,
                    "epochs_completed": len(history), "early_stopping_patience": early_stopping_patience,
                    "epoch_selection_thresholds": {"activity": 0.50, "boundary": 0.25,
                                                    "gap_s": 0.10, "min_duration_s": min_duration_s,
                                                    "max_duration_s": max_duration_s}}, indent=2),
        encoding="utf-8"
    )
    return model, history


def train(args) -> None:
    out = Path(args.output_dir).expanduser().resolve(); out.mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root).expanduser().resolve()
    records = load_records(root, Path(args.annotations_csv) if args.annotations_csv else None,
                           recursive=args.recursive, max_recordings=args.max_recordings,
                           require_annotations=True)
    records = [r for r in records if r.cycles]
    if len(records) < 20:
        raise ValueError("Fewer than 20 annotated recordings remain. Provide a larger set of cycle boundary annotations.")
    excluded_ids = {x.strip() for x in (args.exclude_patients or "").split(",") if x.strip()}
    train_recs, val_recs, test_recs, excluded_recs = split_by_patient(
        records, args.seed, excluded_patient_ids=excluded_ids
    )
    split_report = {
        "train_recordings": len(train_recs), "validation_recordings": len(val_recs),
        "test_recordings": len(test_recs), "excluded_recordings": len(excluded_recs),
        "train_patients": len({r.patient_id for r in train_recs}),
        "validation_patients": len({r.patient_id for r in val_recs}),
        "test_patients": len({r.patient_id for r in test_recs}),
        "excluded_patients_requested": sorted(excluded_ids),
        "excluded_patients_found": sorted({r.patient_id for r in excluded_recs}),
        "patient_overlap": bool(({r.patient_id for r in train_recs} & {r.patient_id for r in val_recs}) or
                                 ({r.patient_id for r in train_recs} & {r.patient_id for r in test_recs}) or
                                 ({r.patient_id for r in val_recs} & {r.patient_id for r in test_recs}) or
                                 ({r.patient_id for r in excluded_recs} &
                                  ({r.patient_id for r in train_recs} | {r.patient_id for r in val_recs} | {r.patient_id for r in test_recs})))
    }
    print("Patient-wise split:", json.dumps(split_report), flush=True)
    split_rows = []
    for label, group in (("train", train_recs), ("validation", val_recs), ("test", test_recs), ("excluded_prior_test", excluded_recs)):
        split_rows.extend({"patient_id": r.patient_id, "recording": r.relative, "split": label} for r in group)
    pd.DataFrame(split_rows).to_csv(out / "split_manifest.csv", index=False)
    if split_report["patient_overlap"]:
        raise RuntimeError("Patient overlap detected across train/validation/test/excluded splits.")

    train_durations = np.array([b - a for r in train_recs for a, b in r.cycles if b > a], dtype=float)
    # ICBHI cycles are variable-length; do not silently truncate all cycles at 5 seconds.
    max_duration_s = float(min(16.0, max(5.0, np.quantile(train_durations, 0.995) * 1.10)))
    min_duration_s = float(max(0.20, min(0.50, np.quantile(train_durations, 0.01) * 0.80)))
    cfg = {"target_sr": args.target_sr, "n_mels": args.n_mels, "frame_ms": args.frame_ms,
           "hop_ms": args.hop_ms, "n_fft": args.n_fft, "channels": args.channels,
           "dropout": args.dropout, "chunk_frames": args.chunk_frames,
           "min_duration_s": min_duration_s, "max_duration_s": max_duration_s,
           "window_seconds": args.fixed_window, "fixed_overlap": args.fixed_overlap}
    print("Training-cycle duration prior:", json.dumps({
        "n_cycles": int(len(train_durations)), "p01_s": float(np.quantile(train_durations, 0.01)),
        "median_s": float(np.median(train_durations)), "p99_s": float(np.quantile(train_durations, 0.99)),
        "decoder_max_duration_s": max_duration_s
    }), flush=True)
    print("Precomputing train/validation features...", flush=True)
    train_ds = ChunkDataset(train_recs, args.target_sr, args.chunk_frames, args.hop_ms,
                            args.n_mels, training=True)
    val_ds = ChunkDataset(val_recs, args.target_sr, args.chunk_frames, args.hop_ms,
                          args.n_mels, training=False)
    errors = train_ds.load_errors + val_ds.load_errors
    if errors:
        pd.DataFrame(errors).to_csv(out / "feature_load_errors.csv", index=False)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    model = QCAST(n_mels=args.n_mels, channels=args.channels, dropout=args.dropout).to(device)
    print(f"Training on {device}; train chunks={len(train_ds)}, val chunks={len(val_ds)}", flush=True)
    model, history = training_loop(model, train_ds, val_ds, device, args.epochs,
                                   args.batch_size, args.lr, out, args.num_workers,
                                   args.early_stopping_patience, min_duration_s,
                                   max_duration_s, args.hop_ms / 1000.0)
    history_df = pd.DataFrame(history)
    selection = json.loads((out / "training_selection.json").read_text(encoding="utf-8"))
    best_epoch = int(selection["best_epoch"])
    best_validation_loss = float(selection["best_validation_loss_at_selected_epoch"])
    best_validation_f05 = float(selection["best_validation_macro_f05"])
    best_validation_f1 = float(selection["best_validation_macro_f1"])

    print("Preparing validation predictions for decoder calibration...", flush=True)
    val_cache = prepare_eval_cache(model, val_ds, device, args.chunk_frames, args.hop_ms / 1000.0)
    decoder_cfg, decoder_grid = calibrate_qcast_decoder(val_cache, max_duration_s, args.iou_threshold)
    decoder_grid.to_csv(out / "validation_decoder_search.csv", index=False)
    fixed_cfg, fixed_grid = calibrate_fixed_baseline(val_cache, args.iou_threshold)
    fixed_grid.to_csv(out / "validation_fixed_baseline_search.csv", index=False)
    (out / "validation_calibration.json").write_text(json.dumps({
        "qcast_decoder": decoder_cfg, "fixed_window_baseline": fixed_cfg,
        "selection_metric": "validation macro F0.5, tie-break macro F1, precision, IoU",
        "test_data_used_for_selection": False
    }, indent=2), encoding="utf-8")
    print("Validation-selected Q-CAST decoder:", json.dumps(decoder_cfg), flush=True)
    print("Validation-selected fixed baseline:", json.dumps(fixed_cfg), flush=True)
    cfg["decoder_config"] = decoder_cfg
    cfg["fixed_baseline_config"] = fixed_cfg
    checkpoint = out / "qcast_model.pt"
    torch.save({"model_state": model.state_dict(), "config": cfg, "version": VERSION,
                "seed": args.seed, "split": split_report,
                "best_epoch": best_epoch, "best_validation_loss": best_validation_loss}, checkpoint)

    # Test cohort is never used to tune thresholds, decoder settings, or fixed-window settings.
    print("Evaluating the untouched held-out test patients...", flush=True)
    test_cache = []
    test_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    test_feature_errors = []
    for i, rec in enumerate(test_recs, 1):
        try:
            feat, duration, channels = extract_features(rec.path, target_sr=args.target_sr,
                n_mels=args.n_mels, hop_ms=args.hop_ms, frame_ms=args.frame_ms, n_fft=args.n_fft)
            logits, log_vars = batched_model_outputs(model, feat, device, chunk_frames=args.chunk_frames)
            truth = [(max(0.0, a), min(duration, b)) for a, b in rec.cycles
                     if min(duration, b) > max(0.0, a)]
            item = {"record": rec, "duration": duration, "channels": channels,
                    "truth": truth, "logits": logits, "log_vars": log_vars}
            test_cache.append(item)
            q_events = decode_cycles(logits, log_vars, args.hop_ms / 1000.0,
                min_duration_s=decoder_cfg["min_duration_s"],
                max_duration_s=decoder_cfg["max_duration_s"],
                activity_threshold=decoder_cfg["activity_threshold"],
                boundary_threshold=decoder_cfg["boundary_threshold"], gap_s=decoder_cfg["gap_s"])
            q_intervals = [(e["start_sec"], e["end_sec"]) for e in q_events]
            f_best = fixed_windows(duration, fixed_cfg["window_s"], fixed_cfg["overlap"])
            f_1s = fixed_windows(duration, 1.0, 0.0)
            qm = event_metrics(q_intervals, truth, args.iou_threshold)
            fm = event_metrics(f_best, truth, args.iou_threshold)
            f1m = event_metrics(f_1s, truth, args.iou_threshold)
            row = {"recording": rec.relative, "patient_id": rec.patient_id, "duration_s": duration,
                   "reference_cycles": len(truth), "qcast_cycles": len(q_intervals),
                   "fixed_best_windows": len(f_best), "fixed_1s_windows": len(f_1s),
                   **{f"qcast_{k}": v for k, v in qm.items()},
                   **{f"fixed_best_{k}": v for k, v in fm.items()},
                   **{f"fixed_1s_{k}": v for k, v in f1m.items()}}
            test_rows.append(row)
            for j, ev in enumerate(q_events, 1):
                pred_rows.append({"recording": rec.relative, "patient_id": rec.patient_id,
                                  "prediction_id": j, **ev, "method": "Q-CAST"})
            print(f"Test {i}/{len(test_recs)}: {rec.relative} QCAST={len(q_intervals)} "
                  f"fixed_best={len(f_best)} reference={len(truth)}", flush=True)
        except Exception as exc:
            test_feature_errors.append({"recording": rec.relative, "error": repr(exc),
                                         "traceback": traceback.format_exc(limit=3)})
    pd.DataFrame(test_rows).to_csv(out / "test_recording_metrics.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(out / "test_predictions.csv", index=False)
    pd.DataFrame(test_feature_errors).to_csv(out / "test_errors.csv", index=False)

    summary: dict[str, Any] = {
        "algorithm": VERSION, "checkpoint": str(checkpoint), "device": str(device),
        "split": split_report, "best_epoch_by_validation_loss": best_epoch,
        "best_validation_loss_at_selected_epoch": best_validation_loss,
        "best_validation_macro_f05_at_selected_epoch": best_validation_f05,
        "best_validation_macro_f1_at_selected_epoch": best_validation_f1,
        "decoder_calibrated_on_validation_only": decoder_cfg,
        "fixed_window_baseline_selected_on_validation_only": fixed_cfg,
        "n_test_recordings_evaluated": len(test_rows),
        "n_test_recordings_with_errors": len(test_feature_errors),
        "test_patients": sorted({r.patient_id for r in test_recs}),
        "previously_reported_test_patients_excluded_from_all_splits": sorted(excluded_ids),
        "test_iou_threshold": args.iou_threshold,
        "claims_caveat": "This is a research prototype. Compare only with the validation-selected fixed-window baseline; no superiority claim is warranted unless patient-cluster confidence intervals and external validation support it."
    }
    if test_rows:
        summary["qcast_test"] = aggregate_test_metrics(test_rows, "qcast")
        summary["fixed_best_test"] = aggregate_test_metrics(test_rows, "fixed_best")
        summary["fixed_1s_test"] = aggregate_test_metrics(test_rows, "fixed_1s")
        summary["qcast_vs_validation_selected_fixed_patient_bootstrap"] = patient_bootstrap_f1_difference(test_rows)
        summary["test_recording_macro_delta_f1_qcast_minus_fixed_best"] = (
            summary["qcast_test"]["macro_recording_f1"] - summary["fixed_best_test"]["macro_recording_f1"]
        )
    (out / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved Q-CAST checkpoint and benchmark to: {out}")


def predict(args) -> None:
    out = Path(args.output_dir).expanduser().resolve(); out.mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root).expanduser().resolve()
    wavs = find_wavs(root, recursive=args.recursive)
    if args.max_recordings > 0:
        wavs = wavs[:args.max_recordings]
    if not wavs:
        raise ValueError(f"No WAV files found under: {root}")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    model, cfg = load_model(Path(args.checkpoint).expanduser().resolve(), device)
    dc = cfg.get("decoder_config", {})
    min_d = float(dc.get("min_duration_s", args.min_duration))
    max_d = float(dc.get("max_duration_s", args.max_duration))
    act_t = float(dc.get("activity_threshold", args.activity_threshold))
    bnd_t = float(dc.get("boundary_threshold", args.boundary_threshold))
    gap_s = float(dc.get("gap_s", args.gap_seconds))
    rows = []; errors = []
    for i, wav in enumerate(wavs, 1):
        rec = Record(wav, str(wav.relative_to(root)), infer_patient_id(wav), [])
        try:
            events, duration, channels = predict_one(model, rec, cfg, device, args.chunk_frames or cfg["chunk_frames"],
                                                     min_d, max_d, act_t, bnd_t, gap_s)
            for j, ev in enumerate(events, 1):
                rows.append({"recording": rec.relative, "prediction_id": j, **ev,
                             "source_sample_rate_hz": int(sf.info(str(wav)).samplerate),
                             "source_channels": channels, "algorithm": VERSION})
        except Exception as e:
            errors.append({"recording": rec.relative, "error": repr(e), "traceback": traceback.format_exc(limit=3)})
        if i % 25 == 0 or i == len(wavs):
            print(f"Predicted {i}/{len(wavs)} recordings; errors={len(errors)}", flush=True)
    pd.DataFrame(rows, columns=["recording", "prediction_id", "start_sec", "end_sec", "duration_sec",
                                "activity_confidence", "boundary_uncertainty_proxy", "start_confidence", "end_confidence",
                                "source_sample_rate_hz", "source_channels", "algorithm"]).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(errors, columns=["recording", "error", "traceback"]).to_csv(out / "prediction_errors.csv", index=False)
    summary = {"algorithm": VERSION, "mode": "predict", "recordings_found": len(wavs),
               "recordings_with_errors": len(errors), "cycle_intervals_predicted": len(rows),
               "checkpoint": str(Path(args.checkpoint).resolve()), "decoder_config_from_validation": dc,
               "note": "Predictions are not verified without expert reference boundaries. The uncertainty score is model-derived, not a calibrated clinical probability."}
    (out / "prediction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2)); print(f"Saved predictions to: {out}")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["train", "predict"], default="train")
    p.add_argument("--data-root", required=True, help="Folder containing WAV files (and TXT/CSV annotations for training)")
    p.add_argument("--output-dir", required=True, help="Output directory")
    p.add_argument("--annotations-csv", default=None, help="Optional CSV: recording,start_sec,end_sec[,patient_id]")
    p.add_argument("--checkpoint", default=None, help="Trained qcast_model.pt for --mode predict")
    p.add_argument("--recursive", action="store_true", help="Search subfolders for WAV files")
    p.add_argument("--max-recordings", type=int, default=0, help="Optional debugging limit; 0 means all")
    p.add_argument("--target-sr", type=int, default=4000)
    p.add_argument("--n-mels", type=int, default=64)
    p.add_argument("--frame-ms", type=float, default=50.0)
    p.add_argument("--hop-ms", type=float, default=10.0)
    p.add_argument("--n-fft", type=int, default=512)
    p.add_argument("--chunk-frames", type=int, default=1024)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--early-stopping-patience", type=int, default=6,
                   help="Stop after this many validation epochs without improvement.")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seed", type=int, default=7301)
    p.add_argument("--exclude-patients", default="",
                   help="Comma-separated patient IDs to exclude from every split (e.g. previously exposed test patients).")
    p.add_argument("--min-duration", type=float, default=0.25)
    p.add_argument("--max-duration", type=float, default=16.0)
    p.add_argument("--activity-threshold", type=float, default=0.50)
    p.add_argument("--boundary-threshold", type=float, default=0.25)
    p.add_argument("--gap-seconds", type=float, default=0.10)
    p.add_argument("--fixed-window", type=float, default=1.0)
    p.add_argument("--fixed-overlap", type=float, default=0.0)
    p.add_argument("--iou-threshold", type=float, default=0.50)
    return p


def main():
    args = build_parser().parse_args()
    if args.mode == "predict" and not args.checkpoint:
        raise SystemExit("--checkpoint is required when --mode predict")
    if args.target_sr < 2000 or args.target_sr > 48000:
        raise SystemExit("--target-sr must be between 2000 and 48000 Hz")
    if args.mode == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise
