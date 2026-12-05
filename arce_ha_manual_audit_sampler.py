#!/usr/bin/env python3
"""
Blinded manual-audit clip sampler for LungBeat-DLBEA / ARCE-HA.

Samples fixed-length windows from:
  - reference-cycle regions (windows centered on annotated respiratory cycles)
  - inter-cycle gaps (windows kept away from annotated cycle boundaries)

The exported labels_template.csv intentionally omits source/group information.
Keep clip_key.csv hidden until listening labels have been completed.

Example:
python arce_ha_manual_audit_sampler.py ^
  --icbhi-dir "C:\\Users\\supri\\Desktop\\obstructive_a\\3\\ICBHI_final_database\\Respiratory_Sound_Database\\audio_and_txt_files" ^
  --out-dir "C:\\Users\\supri\\Desktop\\obstructive_a\\LungBeat_DLBEA\\ARCE_HA_manual_audit" ^
  --n-gap 60 --n-cycle 60 --clip-sec 2.0 --seed 2026
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile


DEFAULT_ICBHI = Path(
    r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database"
    r"\Respiratory_Sound_Database\audio_and_txt_files"
)
DEFAULT_OUT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\ARCE_HA_manual_audit"
)


def read_wav(path: Path):
    sr, data = wavfile.read(str(path))
    if data.ndim > 1:
        data = data.mean(axis=1)
    return int(sr), data


def read_refs(txt_path: Path):
    """Read ICBHI annotation rows: start, end, crackle, wheeze."""
    refs = []
    try:
        for line in txt_path.read_text(encoding="utf-8-sig").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                start, end = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            if end > start >= 0:
                refs.append((start, end))
    except OSError:
        return []
    return sorted(refs)


def patient_id(filename: str) -> str:
    # ICBHI recording names normally begin with the patient number.
    return Path(filename).name.split("_")[0]


def cycle_windows(refs, duration, clip_sec, min_cycle_sec):
    """Choose clip windows centered on sufficiently long reference cycles."""
    windows = []
    for start, end in refs:
        if end - start < min_cycle_sec:
            continue
        center = (start + end) / 2.0
        t0 = center - clip_sec / 2.0
        t1 = t0 + clip_sec
        if t0 >= 0 and t1 <= duration:
            windows.append((t0, t1))
    return windows


def gap_windows(refs, duration, min_gap_sec, clip_sec, boundary_margin_sec):
    """Choose windows fully inside inter-cycle gaps, with boundary margins."""
    if duration <= 0:
        return []
    intervals = []
    cursor = 0.0
    for start, end in sorted(refs):
        start = max(0.0, min(duration, start))
        end = max(0.0, min(duration, end))
        if start > cursor:
            intervals.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < duration:
        intervals.append((cursor, duration))

    windows = []
    for gap_start, gap_end in intervals:
        safe_start = gap_start + boundary_margin_sec
        safe_end = gap_end - boundary_margin_sec
        safe_len = safe_end - safe_start
        if safe_len < max(min_gap_sec, clip_sec):
            continue
        # Candidate is centered in the safe gap, so it cannot overlap reference cycles.
        center = (safe_start + safe_end) / 2.0
        t0 = center - clip_sec / 2.0
        t1 = t0 + clip_sec
        if t0 >= safe_start and t1 <= safe_end:
            windows.append((t0, t1))
    return windows


def write_instructions(path: Path):
    text = """BLINDED MANUAL AUDIT — INSTRUCTIONS

Purpose
Listen to each clip and label whether audible respiratory activity is present.
The clip IDs are randomized. Do not open clip_key.csv until all labels are complete.

For each clip, fill in labels_template.csv:
- activity_label: activity / no_activity / uncertain
- sound_type: normal_breathing / adventitious / mixed / non_respiratory_noise / silence / uncertain
- quality: clear / noisy_but_usable / unusable
- notes: optional brief observation

Guidance
1. Use headphones at a comfortable, safe volume.
2. Judge what is audible, not what you expect from the file name or algorithm.
3. "No activity" means no convincing respiratory sound is audible in the clip; do not use it just because the clip is quiet.
4. "Non-respiratory noise" includes obvious handling, rubbing, clipping, or unrelated background noise without convincing respiratory sound.
5. Use "uncertain" when the evidence is ambiguous. Use "unusable" for severe distortion or extremely poor audio.
6. If possible, have a second listener independently label a subset and report agreement.
7. After labels are locked, open clip_key.csv to compare the blinded labels with the sampled group (reference-cycle window vs inter-cycle gap).

Important limitation
The "cycle" and "gap" groups are selected from the dataset's reference annotations. They are sampling strata, not ground-truth labels of audible activity. An inter-cycle gap may still contain breath sounds, and a reference-cycle window may be noisy or hard to hear.
"""
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icbhi-dir", type=Path, default=DEFAULT_ICBHI)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-gap", type=int, default=60)
    parser.add_argument("--n-cycle", type=int, default=60)
    parser.add_argument("--clip-sec", type=float, default=2.0)
    parser.add_argument("--min-gap-sec", type=float, default=2.5)
    parser.add_argument("--min-cycle-sec", type=float, default=0.15)
    parser.add_argument("--boundary-margin-sec", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.n_gap < 0 or args.n_cycle < 0 or args.clip_sec <= 0:
        parser.error("n-gap/n-cycle must be nonnegative and clip-sec must be positive.")
    if not args.icbhi_dir.exists():
        parser.error(f"ICBHI directory not found: {args.icbhi_dir}")

    rng = random.Random(args.seed)
    gap_pool, cycle_pool = [], []
    txts = sorted(args.icbhi_dir.rglob("*.txt"))
    if not txts:
        parser.error(f"No .txt annotation files found under: {args.icbhi_dir}")

    for txt in txts:
        wav = txt.with_suffix(".wav")
        if not wav.exists():
            continue
        refs = read_refs(txt)
        if not refs:
            continue
        try:
            sr, data = read_wav(wav)
        except Exception as exc:
            print(f"Skipping unreadable WAV {wav.name}: {exc}")
            continue
        duration = len(data) / sr if sr else 0.0
        if duration <= 0:
            continue

        g = gap_windows(
            refs, duration, args.min_gap_sec, args.clip_sec,
            args.boundary_margin_sec
        )
        c = cycle_windows(refs, duration, args.clip_sec, args.min_cycle_sec)

        # Keep at most one candidate per recording per group to reduce recording-level clustering.
        if g:
            gap_pool.append((wav, rng.choice(g)))
        if c:
            cycle_pool.append((wav, rng.choice(c)))

    rng.shuffle(gap_pool)
    rng.shuffle(cycle_pool)
    chosen = [("gap", w, win) for w, win in gap_pool[:args.n_gap]]
    chosen += [("cycle", w, win) for w, win in cycle_pool[:args.n_cycle]]
    rng.shuffle(chosen)

    if not chosen:
        parser.error("No usable windows found. Check annotations and clip/gap duration settings.")

    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    key_rows = []
    label_rows = []

    for i, (source, wav, (t0, t1)) in enumerate(chosen, start=1):
        sr, data = read_wav(wav)
        s0 = max(0, int(round(t0 * sr)))
        s1 = min(len(data), int(round(t1 * sr)))
        if s1 <= s0:
            continue
        clip_id = f"clip_{i:03d}"
        clip_data = data[s0:s1]
        wavfile.write(str(clips_dir / f"{clip_id}.wav"), sr, clip_data)
        key_rows.append({
            "clip_id": clip_id,
            "recording": wav.name,
            "patient": patient_id(wav.name),
            "start_sec": s0 / sr,
            "end_sec": s1 / sr,
            "source_group": source,
            "sample_rate": sr,
            "clip_samples": len(clip_data),
        })
        label_rows.append({
            "clip_id": clip_id,
            "activity_label": "",
            "sound_type": "",
            "quality": "",
            "notes": "",
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(key_rows).to_csv(args.out_dir / "clip_key.csv", index=False)
    pd.DataFrame(label_rows).to_csv(args.out_dir / "labels_template.csv", index=False)
    write_instructions(args.out_dir / "LABELLING_INSTRUCTIONS.txt")
    (args.out_dir / "SAMPLING_SETTINGS.txt").write_text(
        f"seed={args.seed}\nclip_sec={args.clip_sec}\n"
        f"requested_gap={args.n_gap}\nrequested_cycle={args.n_cycle}\n"
        f"min_gap_sec={args.min_gap_sec}\nmin_cycle_sec={args.min_cycle_sec}\n"
        f"boundary_margin_sec={args.boundary_margin_sec}\n"
        f"available_gap_recordings={len(gap_pool)}\n"
        f"available_cycle_recordings={len(cycle_pool)}\n"
        f"written_clips={len(key_rows)}\n",
        encoding="utf-8",
    )

    n_gap = sum(r["source_group"] == "gap" for r in key_rows)
    n_cycle = sum(r["source_group"] == "cycle" for r in key_rows)
    print(f"Available gap recordings: {len(gap_pool)}; written gap clips: {n_gap}")
    print(f"Available cycle recordings: {len(cycle_pool)}; written cycle clips: {n_cycle}")
    print(f"Wrote {len(key_rows)} clips to: {clips_dir}")
    print(f"Fill labels in: {args.out_dir / 'labels_template.csv'}")
    print(f"Read first: {args.out_dir / 'LABELLING_INSTRUCTIONS.txt'}")
    print("Keep clip_key.csv hidden until labels are complete.")


if __name__ == "__main__":
    main()
