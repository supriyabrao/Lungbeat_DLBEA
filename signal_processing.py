"""
============================================================
ARCE V2 — Diagnostic Signal Processing Module
============================================================

Compatible with the project's config.py.

Improvements:
1. Consistent half-open [start, end) sample intervals.
2. Correct final-region endpoint in extract_regions().
3. Safe smoothing for short recordings.
4. Input and filter validation.
5. Candidate-level validation reasons for diagnostic analysis.

This module does not change configured thresholds.
"""

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, savgol_filter

from config import (
    LOWCUT_FREQ,
    HIGHCUT_FREQ,
    FILTER_ORDER,
    SMOOTHING_WINDOW,
    SMOOTHING_POLYORDER,
    ACTIVITY_THRESHOLD_FACTOR,
    MERGE_GAP_DURATION,
    MIN_CYCLE_DURATION,
    MAX_CYCLE_DURATION,
    MIN_CYCLE_ENERGY,
)


def remove_dc(audio):
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size == 0:
        return audio
    return audio - np.mean(audio)


def normalize_audio(audio):
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size == 0:
        return audio
    maximum = np.max(np.abs(audio))
    if maximum == 0 or not np.isfinite(maximum):
        return audio
    return audio / maximum


def bandpass_filter(audio, sample_rate):
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 1:
        raise ValueError("Audio must be a one-dimensional mono signal.")
    if audio.size == 0:
        return audio
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if not (0 < LOWCUT_FREQ < HIGHCUT_FREQ < sample_rate / 2):
        raise ValueError(
            "Band-pass frequencies must satisfy "
            "0 < LOWCUT_FREQ < HIGHCUT_FREQ < Nyquist frequency. "
            f"Got low={LOWCUT_FREQ}, high={HIGHCUT_FREQ}, "
            f"Nyquist={sample_rate / 2}."
        )

    b, a = butter(
        FILTER_ORDER,
        [LOWCUT_FREQ / (sample_rate / 2),
         HIGHCUT_FREQ / (sample_rate / 2)],
        btype="band",
    )

    # filtfilt requires more samples than its internal padding length.
    padlen = 3 * max(len(a), len(b))
    if audio.size <= padlen:
        raise ValueError(
            f"Audio too short for zero-phase filtering: "
            f"{audio.size} samples (need more than {padlen})."
        )

    return filtfilt(b, a, audio)


def preprocess_audio(audio, sample_rate):
    audio = remove_dc(audio)
    audio = bandpass_filter(audio, sample_rate)
    return normalize_audio(audio)


def compute_envelope(audio):
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size == 0:
        return audio
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains NaN or infinite values.")
    return np.abs(hilbert(audio))


def smooth_envelope(envelope):
    envelope = np.asarray(envelope, dtype=np.float64)
    n = envelope.size

    if n < 3:
        return envelope.copy()

    requested_window = int(SMOOTHING_WINDOW)
    polyorder = int(SMOOTHING_POLYORDER)

    if requested_window < 3:
        return envelope.copy()

    window = min(requested_window, n if n % 2 == 1 else n - 1)

    if window % 2 == 0:
        window -= 1

    if window < 3:
        return envelope.copy()

    polyorder = min(polyorder, window - 1)

    if polyorder < 0:
        raise ValueError("SMOOTHING_POLYORDER cannot be negative.")

    return savgol_filter(
        envelope,
        window_length=window,
        polyorder=polyorder,
    )


def compute_activity_mask(envelope):
    envelope = np.asarray(envelope, dtype=np.float64)

    if envelope.size == 0:
        return np.zeros(0, dtype=np.uint8)
    if not np.all(np.isfinite(envelope)):
        raise ValueError("Envelope contains NaN or infinite values.")

    threshold = (
        np.mean(envelope)
        + ACTIVITY_THRESHOLD_FACTOR * np.std(envelope)
    )

    return (envelope >= threshold).astype(np.uint8)


def extract_regions(mask):
    """
    Return activity regions as half-open intervals [start, end).
    A region ending at the final sample has end == len(mask).
    """
    mask = np.asarray(mask).astype(bool)
    if mask.size == 0:
        return []

    padded = np.concatenate(([False], mask, [False]))
    transitions = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)

    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def merge_regions(regions, sample_rate):
    if not regions:
        return []

    gap = max(0, int(round(MERGE_GAP_DURATION * sample_rate)))
    ordered = sorted((int(s), int(e)) for s, e in regions if int(e) > int(s))

    if not ordered:
        return []

    merged = []
    current_start, current_end = ordered[0]

    for start, end in ordered[1:]:
        if start - current_end <= gap:
            current_end = max(current_end, end)
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end

    merged.append((current_start, current_end))
    return merged


def validate_cycle_detailed(audio, start, end, sample_rate):
    """
    Return (accepted: bool, reason: str, metrics: dict).

    The reason is one of:
      accepted, invalid_bounds, too_short, too_long, low_energy,
      nonfinite_energy
    """
    audio = np.asarray(audio, dtype=np.float64)
    start, end = int(start), int(end)

    if sample_rate <= 0 or start < 0 or end > len(audio) or end <= start:
        return False, "invalid_bounds", {
            "duration_sec": np.nan,
            "energy": np.nan,
            "rms": np.nan,
        }

    duration = (end - start) / float(sample_rate)
    cycle = audio[start:end]
    energy = float(np.mean(cycle ** 2))
    rms = float(np.sqrt(energy))

    metrics = {
        "duration_sec": duration,
        "energy": energy,
        "rms": rms,
    }

    if not np.isfinite(energy):
        return False, "nonfinite_energy", metrics
    if duration < MIN_CYCLE_DURATION:
        return False, "too_short", metrics
    if duration > MAX_CYCLE_DURATION:
        return False, "too_long", metrics
    if energy < MIN_CYCLE_ENERGY:
        return False, "low_energy", metrics

    return True, "accepted", metrics


def validate_cycle(audio, start, end, sample_rate):
    accepted, _, _ = validate_cycle_detailed(
        audio, start, end, sample_rate
    )
    return accepted


def cycle_energy(cycle):
    cycle = np.asarray(cycle, dtype=np.float64)
    if cycle.size == 0:
        return 0.0
    return float(np.mean(cycle ** 2))


def cycle_rms(cycle):
    return float(np.sqrt(cycle_energy(cycle)))


def cycle_duration(start, end, sample_rate):
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    return (int(end) - int(start)) / float(sample_rate)


if __name__ == "__main__":
    print("=" * 60)
    print("ARCE V2 Diagnostic Signal Processing Module Loaded")
    print(f"Duration limits: {MIN_CYCLE_DURATION}–{MAX_CYCLE_DURATION} sec")
    print(f"Minimum energy: {MIN_CYCLE_ENERGY}")
    print("=" * 60)
