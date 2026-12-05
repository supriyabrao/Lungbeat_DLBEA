"""
Why are reference cycles unmatched?  (no detection is re-run)

Reads predicted_segments.csv written by arce_hs_experiment.py /
arce_ha_experiment.py and the ICBHI annotation .txt files, then classifies
every reference cycle, per algorithm:

  matched        best IoU >= match_iou
  undetected     < 10% of the cycle is covered by any prediction
  under_covered  10%..60% covered   -> prediction is only part of the cycle
  over_extended  >= 60% covered but IoU still low -> prediction much longer
                 than the cycle (or boundaries badly shifted)

Usage:
  python diagnose_misses.py --segments <folder>/predicted_segments.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ICBHI_DIR = Path(
    r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database"
    r"\Respiratory_Sound_Database\audio_and_txt_files"
)
DEFAULT_SEGMENTS = Path(
    r"C:\Users\supri\Desktop\obstructive_a\normal_vs_arce_final_results"
    r"\ARCE_HS_activity_gated_valley_split\predicted_segments.csv"
)


def read_refs(path: Path):
    refs = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 2:
                continue
            try:
                s, e = float(p[0]), float(p[1])
            except ValueError:
                continue
            if np.isfinite(s) and np.isfinite(e) and 0 <= s < e:
                refs.append((s, e))
    return refs


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def coverage(preds, ref):
    """Fraction of the reference cycle covered by the union of predictions."""
    covered, cur = 0.0, ref[0]
    for s, e in sorted(preds):
        s, e = max(s, cur), min(e, ref[1])
        if e > s:
            covered += e - s
            cur = e
    return covered / (ref[1] - ref[0])


def classify(preds, ref, match_iou):
    best = max((iou(ref, p) for p in preds), default=0.0)
    cov = coverage(preds, ref)
    if best >= match_iou:
        cat = "matched"
    elif cov < 0.10:
        cat = "undetected"
    elif cov < 0.60:
        cat = "under_covered"
    else:
        cat = "over_extended"
    overlapping = [p for p in preds if min(p[1], ref[1]) > max(p[0], ref[0])]
    best_pred = max(preds, key=lambda p: iou(ref, p)) if preds else None
    return {
        "category": cat, "best_iou": best, "coverage": cov,
        "ref_dur": ref[1] - ref[0], "n_overlapping": len(overlapping),
        "best_pred_dur": (best_pred[1] - best_pred[0]) if (best_pred and best > 0) else np.nan,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS)
    ap.add_argument("--icbhi-dir", type=Path, default=ICBHI_DIR)
    ap.add_argument("--match-iou", type=float, default=0.30)
    ap.add_argument("--algorithms", nargs="*",
                    default=["ARCE_frozen", "ARCE_HA_hybrid", "ARCE_HS"])
    args = ap.parse_args()

    seg = pd.read_csv(args.segments)
    txt = {p.stem: p for p in args.icbhi_dir.rglob("*.txt")}
    rows = []
    for alg in args.algorithms:
        sa = seg[seg["algorithm"] == alg]
        if sa.empty:
            print(f"(no segments for {alg}; skipped)")
            continue
        by_rec = {r: list(zip(g["start_sec"], g["end_sec"])) for r, g in sa.groupby("recording")}
        for stem, path in txt.items():
            wav = stem + ".wav"
            for ref in read_refs(path):
                rows.append({"algorithm": alg, "recording": wav,
                             **classify(by_rec.get(wav, []), ref, args.match_iou)})
    df = pd.DataFrame(rows)
    out = args.segments.parent / "miss_diagnosis_per_cycle.csv"
    df.to_csv(out, index=False)

    share = (df.groupby(["algorithm", "category"]).size()
             .unstack(fill_value=0))
    share = share.reindex(columns=["matched", "undetected", "under_covered", "over_extended"], fill_value=0)
    pct = (share.div(share.sum(axis=1), axis=0) * 100).round(1)
    print(f"\nShare of reference cycles by outcome (match = IoU >= {args.match_iou}), %")
    print(pct.to_string())

    miss = df[df["category"] != "matched"]
    det = (miss.groupby(["algorithm", "category"])
           .agg(cycles=("ref_dur", "size"), median_ref_dur=("ref_dur", "median"),
                median_best_pred_dur=("best_pred_dur", "median"),
                median_coverage=("coverage", "median"))
           .round(2))
    print("\nUnmatched cycles: durations (s) and coverage")
    print(det.to_string())
    print(f"\nPer-cycle table: {out}")


if __name__ == "__main__":
    main()
