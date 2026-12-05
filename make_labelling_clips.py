"""
Step 1 of 3: make short audio clips for you to label (breathing vs noise).

What it does
------------
Cuts short windows out of the ICBHI recordings and saves them as WAV files
with RANDOM ids (clip_001.wav, ...), so you listen "blind":

  * "gap" windows   - taken from stretches that the ICBHI annotators did NOT
                      mark as a breathing cycle (candidate silence / noise).
                      They are only CANDIDATES: some will turn out to contain
                      unannotated breathing. That is expected and fine.
  * "cycle" windows - taken from inside annotated cycles (breathing control).

The two kinds are mixed together and shuffled. Which kind each clip came from
is stored in clip_key.csv. DO NOT OPEN clip_key.csv until you have finished
labelling, otherwise you will be biased.

Files written to the output folder
----------------------------------
  clips/clip_001.wav ...        listen to these
  labels_template.csv           fill in the 'label' column
  clip_key.csv                  hidden key (open only after labelling)
  LABELLING_INSTRUCTIONS.txt    the rules for labelling

Usage
-----
  python make_labelling_clips.py --n-gap 100 --n-cycle 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.io import wavfile

import arce_ha_experiment as base

OUT_DEFAULT = base.OUTPUT_DIR.parent / "silence_labelling_set"

INSTRUCTIONS = """\
LABELLING INSTRUCTIONS
======================
Listen to each clip in the clips folder (use headphones, same volume for all).
Open labels_template.csv and type ONE of these words in the 'label' column:

  breathing   you can hear breath sounds (in or out), even if faint or noisy
  noise       NO breath sounds: only silence, room/background noise, rubbing or
              handling noise, speech, or heartbeat
  unsure      you cannot decide (these clips are left out of the analysis)

Rules
-----
* Decide from what you HEAR in the clip. Do not guess from how it looks.
* Do NOT open clip_key.csv until you have labelled every clip.
* A cough or other loud single event with no breathing around it -> unsure.
* Label all clips in one sitting if you can; do not change labels afterwards
  because of what the results show.
* Optional but valuable: label again a random 20 clips a few days later and
  check how often you agree with yourself.
"""


def read_wav(path: Path):
    try:
        sr, data = wavfile.read(str(path))
    except Exception:
        import librosa
        y, sr = librosa.load(str(path), sr=None, mono=True)
        data = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    if data.ndim > 1:
        data = data.mean(axis=1).astype(data.dtype)
    return int(sr), data


def union(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def gap_windows(refs, dur, min_gap, clip_len):
    covered = union(refs)
    edges = [(0.0, covered[0][0])]
    edges += [(covered[i][1], covered[i + 1][0]) for i in range(len(covered) - 1)]
    edges += [(covered[-1][1], dur)]
    out = []
    for a, b in edges:
        if b - a >= min_gap:
            length = min(clip_len, b - a)
            mid = (a + b) / 2
            out.append((mid - length / 2, mid + length / 2))
    return out


def cycle_windows(refs, min_cycle, clip_len):
    out = []
    for a, b in refs:
        if b - a >= min_cycle:
            length = min(clip_len, b - a)
            mid = (a + b) / 2
            out.append((mid - length / 2, mid + length / 2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--n-gap", type=int, default=100, help="candidate silence/noise clips")
    ap.add_argument("--n-cycle", type=int, default=60, help="breathing control clips")
    ap.add_argument("--clip-sec", type=float, default=3.0)
    ap.add_argument("--min-gap-sec", type=float, default=1.5)
    ap.add_argument("--min-cycle-sec", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    txts = sorted(args.icbhi_dir.rglob("*.txt"))
    rng.shuffle(txts)

    gap_pool, cycle_pool = [], []
    for txt in txts:
        wav = txt.with_suffix(".wav")
        refs = base.read_refs(txt)
        if not refs or not wav.exists():
            continue
        sr, data = read_wav(wav)
        dur = len(data) / sr
        g = gap_windows(refs, dur, args.min_gap_sec, args.clip_sec)
        c = cycle_windows(refs, args.min_cycle_sec, args.clip_sec)
        if g:
            gap_pool.append((wav, g[int(rng.integers(len(g)))]))
        if c:
            cycle_pool.append((wav, c[int(rng.integers(len(c)))]))

    print(f"Recordings with a usable gap window: {len(gap_pool)} | with a usable cycle window: {len(cycle_pool)}")
    if len(gap_pool) < args.n_gap:
        print(f"NOTE: only {len(gap_pool)} gap candidates exist; using all of them.")
    chosen = [("gap", w, win) for w, win in gap_pool[: args.n_gap]]
    chosen += [("cycle", w, win) for w, win in cycle_pool[: args.n_cycle]]
    order = rng.permutation(len(chosen))
    chosen = [chosen[i] for i in order]

    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    key_rows = []
    for i, (source, wav, (t0, t1)) in enumerate(chosen, 1):
        sr, data = read_wav(wav)
        s0, s1 = max(0, int(round(t0 * sr))), min(len(data), int(round(t1 * sr)))
        clip_id = f"clip_{i:03d}"
        wavfile.write(str(clips_dir / f"{clip_id}.wav"), sr, data[s0:s1])
        key_rows.append({"clip_id": clip_id, "recording": wav.name, "patient": base.patient_id(wav.name),
                         "start_sec": s0 / sr, "end_sec": s1 / sr, "source": source})

    pd.DataFrame(key_rows).to_csv(args.out_dir / "clip_key.csv", index=False)
    pd.DataFrame({"clip_id": [r["clip_id"] for r in key_rows], "label": "", "notes": ""}) \
        .to_csv(args.out_dir / "labels_template.csv", index=False)
    (args.out_dir / "LABELLING_INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")

    print(f"\nWrote {len(key_rows)} clips to: {clips_dir}")
    print(f"Label them in:  {args.out_dir / 'labels_template.csv'}")
    print("Read LABELLING_INSTRUCTIONS.txt first. Do NOT open clip_key.csv until you are done.")


if __name__ == "__main__":
    main()
