"""
Are undetected cycles QUIET, or just missed by the thresholding logic?

For every reference cycle (outcome taken from the saved predictions of one
algorithm) this measures, on the project-preprocessed audio:

  snr_db          cycle level (75th pct frame RMS inside the cycle) relative to
                  the recording's noise floor (20th pct frame RMS), in dB
  rel_to_peak_db  the same cycle level relative to the recording's loudest
                  sounds (99th pct frame RMS), in dB (<= 0 usually)

Reading the result:
  - undetected cycles have much LOWER snr_db / rel_to_peak_db than matched ones
      -> genuinely quiet cycles: need a local/adaptive or more sensitive method
  - undetected cycles look about as loud as matched ones
      -> the thresholding logic is failing: fixable without new features
  - undetected cycles mostly sit in recordings where SOME cycles were matched
      -> loud-vs-quiet breaths within one recording (global threshold problem)
  - undetected cycles mostly sit in recordings with ZERO matches
      -> whole recordings fail (noise floor / normalisation problem)

Keep this file in the same folder as diagnose_misses.py and
arce_ha_experiment.py.

Usage:
  python diagnose_snr.py [--algorithm ARCE_HS] [--segments <csv>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import arce_ha_experiment as base
from diagnose_misses import DEFAULT_SEGMENTS, ICBHI_DIR, classify, read_refs


def db(x, ref):
    return 20.0 * np.log10((x + 1e-12) / (ref + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS)
    ap.add_argument("--icbhi-dir", type=Path, default=ICBHI_DIR)
    ap.add_argument("--algorithm", default="ARCE_HS")
    ap.add_argument("--match-iou", type=float, default=0.30)
    args = ap.parse_args()

    seg = pd.read_csv(args.segments)
    sa = seg[seg["algorithm"] == args.algorithm]
    if sa.empty:
        raise SystemExit(f"No segments for algorithm {args.algorithm!r} in {args.segments}")
    by_rec = {r: list(zip(g["start_sec"], g["end_sec"])) for r, g in sa.groupby("recording")}
    txt = sorted(args.icbhi_dir.rglob("*.txt"))

    rows = []
    for i, path in enumerate(txt, 1):
        refs = read_refs(path)
        wav_path = path.with_suffix(".wav")
        if not refs or not wav_path.exists():
            continue
        try:
            audio, sr = base.preprocess(wav_path)
        except Exception as exc:
            print(f"skip {wav_path.name}: {exc!r}")
            continue
        starts, _, rms, _, frame, _ = base.frame_features(audio, sr)
        centers = (starts + frame / 2) / sr
        floor = float(np.quantile(rms, 0.20))
        top = float(np.quantile(rms, 0.99))
        preds = by_rec.get(wav_path.name, [])
        cls = [classify(preds, r, args.match_iou) for r in refs]
        n_matched = sum(c["category"] == "matched" for c in cls)
        for r, c in zip(refs, cls):
            m = (centers >= r[0]) & (centers <= r[1])
            if not m.any():
                continue
            level = float(np.quantile(rms[m], 0.75))
            rows.append({
                "recording": wav_path.name, "category": c["category"],
                "snr_db": db(level, floor), "rel_to_peak_db": db(level, top),
                "rec_n_refs": len(refs), "rec_n_pred": len(preds), "rec_n_matched": n_matched,
            })
        if i % 100 == 0:
            print(f"Analysed {i}/{len(txt)} recordings", flush=True)

    df = pd.DataFrame(rows)
    out = args.segments.parent / f"snr_diagnosis_{args.algorithm}.csv"
    df.to_csv(out, index=False)

    q = lambda s, p: s.quantile(p)
    summary = (df.groupby("category")
               .agg(cycles=("snr_db", "size"),
                    snr_db_p25=("snr_db", lambda s: q(s, .25)),
                    snr_db_median=("snr_db", "median"),
                    snr_db_p75=("snr_db", lambda s: q(s, .75)),
                    rel_peak_db_p25=("rel_to_peak_db", lambda s: q(s, .25)),
                    rel_peak_db_median=("rel_to_peak_db", "median"),
                    rel_peak_db_p75=("rel_to_peak_db", lambda s: q(s, .75)))
               .round(1))
    print(f"\nCycle level by outcome ({args.algorithm}, match = IoU >= {args.match_iou})")
    print(summary.to_string())

    und = df[df["category"] == "undetected"]
    if len(und):
        where = pd.Series({
            "recording has 0 predictions": (und["rec_n_pred"] == 0).mean(),
            "recording has predictions but 0 matches": ((und["rec_n_pred"] > 0) & (und["rec_n_matched"] == 0)).mean(),
            "recording has >=1 matched cycle": (und["rec_n_matched"] > 0).mean(),
        }) * 100
        print("\nWhere do the undetected cycles live? (% of undetected cycles)")
        print(where.round(1).to_string())
        print("\nUndetected cycles that are still well above the noise floor (% of undetected):")
        for thr in (3, 6, 10):
            print(f"  snr_db >= {thr:>2}: {100 * (und['snr_db'] >= thr).mean():.1f}%")
        matched = df[df["category"] == "matched"]
        if len(matched):
            lo = matched["snr_db"].quantile(0.25)
            print(f"\nMatched-cycle 25th-percentile snr_db = {lo:.1f} dB; "
                  f"{100 * (und['snr_db'] >= lo).mean():.1f}% of undetected cycles are at least that loud.")
    print(f"\nPer-cycle table: {out}")


if __name__ == "__main__":
    main()
