"""
Fixed-window segmentation vs ARCE-HS2, compared fairly.

Why this exists
---------------
The default comparison favours fixed windows because they tile the whole
recording: several windows can overlap one reference cycle and each counts as
a "hit". This script removes that advantage in three ways:

  1. ONE-TO-ONE matching: each reference cycle can be matched by at most one
     prediction and vice versa (greedy by highest IoU). Extra windows over the
     same cycle count as false positives.
  2. Fixed_tuned: non-overlapping windows whose length is chosen on DEV
     patients only, then evaluated on everyone (report TEST).
  3. Fixed_countmatched: per recording, the same NUMBER of equal-length tiles
     as HS2 produced, so the comparison is not driven by segment count.

Plus the original Fixed_window_reference for context, and a paired
patient-level bootstrap (HS2 minus each fixed baseline).

Inputs (all written by arce_hs2_experiment.py; no audio is reprocessed)
  predicted_segments.csv, per_recording_counts.csv

Usage
-----
  python compare_fixed_vs_hs2.py
  python compare_fixed_vs_hs2.py --hs2-dir "C:/path/to/ARCE_HS2_relative_energy_gate"
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

HS2_MODULE = "arce_hs2_experiment"   # <- change if your file has another name
h2 = importlib.import_module(HS2_MODULE)
base = h2.base

HS2 = "ARCE_HS2"
FIXED_REF = "Fixed_window_reference"
THRESHOLDS = (0.3, 0.5)
LENGTH_GRID = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)


# ----------------------------- helpers -------------------------------
def tile(dur, length):
    """Non-overlapping windows of `length` seconds covering [0, dur]."""
    starts = np.arange(0.0, dur, length)
    return [(float(s), float(min(s + length, dur))) for s in starts if min(s + length, dur) - s > 0.2]


def tile_n(dur, n):
    """n equal tiles covering [0, dur]."""
    n = max(int(n), 1)
    edges = np.linspace(0.0, dur, n + 1)
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def match_counts(refs, preds, thr):
    """One-to-one greedy matching by IoU. Returns (TP, FP, FN)."""
    if not refs or not preds:
        return 0, len(preds), len(refs)
    r = np.asarray(refs, float)
    p = np.asarray(preds, float)
    inter = np.clip(np.minimum(r[:, None, 1], p[None, :, 1]) - np.maximum(r[:, None, 0], p[None, :, 0]), 0, None)
    union = (r[:, 1] - r[:, 0])[:, None] + (p[:, 1] - p[:, 0])[None, :] - inter
    iou = inter / np.maximum(union, 1e-9)
    ri, pi = np.where(iou >= thr)
    order = np.argsort(-iou[ri, pi])
    used_r, used_p, tp = set(), set(), 0
    for k in order:
        a, b = ri[k], pi[k]
        if a in used_r or b in used_p:
            continue
        used_r.add(a)
        used_p.add(b)
        tp += 1
    return tp, len(preds) - tp, len(refs) - tp


def micro_f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 0.0


def add_rows(rows, rec, method, preds, refs):
    for thr in THRESHOLDS:
        tp, fp, fn = match_counts(refs, preds, thr)
        rows.append({"recording": rec["recording"], "patient": rec["patient"], "split": rec["split"],
                     "method": method, "thr": thr, "TP": tp, "FP": fp, "FN": fn,
                     "n_pred": len(preds), "n_ref": len(refs)})


def summarise(df, label):
    g = df.groupby(["method", "thr"])[["TP", "FP", "FN", "n_pred", "n_ref"]].sum().reset_index()
    g["precision"] = g["TP"] / (g["TP"] + g["FP"]).clip(lower=1)
    g["recall"] = g["TP"] / (g["TP"] + g["FN"]).clip(lower=1)
    g["F1"] = [micro_f1(a, b, c) for a, b, c in zip(g["TP"], g["FP"], g["FN"])]
    g["pred_per_ref"] = g["n_pred"] / g["n_ref"].clip(lower=1)
    g["subset"] = label
    return g


def paired_bootstrap(df, a, b, thr, n_boot, rng):
    sub = df[df["thr"] == thr]
    pa = sub[sub["method"] == a].groupby("patient")[["TP", "FP", "FN"]].sum()
    pb = sub[sub["method"] == b].groupby("patient")[["TP", "FP", "FN"]].sum().loc[pa.index]
    A, B = pa.to_numpy(float), pb.to_numpy(float)
    f_a, f_b = micro_f1(*A.sum(0)), micro_f1(*B.sum(0))
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(A), len(A))
        deltas.append(micro_f1(*A[idx].sum(0)) - micro_f1(*B[idx].sum(0)))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"A": a, "B": b, "thr": thr, "patients": len(A), "F1_A": f_a, "F1_B": f_b,
            "delta": f_a - f_b, "CI95_low": lo, "CI95_high": hi}


# ------------------------------- main --------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hs2-dir", type=Path, default=h2.OUTPUT_DIR)
    ap.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    segs = pd.read_csv(args.hs2_dir / "predicted_segments.csv")
    recs = pd.read_csv(args.hs2_dir / "per_recording_counts.csv")
    wav_by_name = {p.name: p for p in args.icbhi_dir.rglob("*.wav")}

    refs_by_rec = {}
    for name in recs["recording"]:
        refs_by_rec[name] = [tuple(x) for x in base.read_refs(wav_by_name[name].with_suffix(".txt"))]

    pred_by = {(alg, rec): g[["start_sec", "end_sec"]].to_numpy().tolist()
               for (alg, rec), g in segs.groupby(["algorithm", "recording"])}

    ref_fixed = segs[segs["algorithm"] == FIXED_REF]
    if len(ref_fixed):
        print(f"Existing fixed baseline: median window {ref_fixed['duration_sec'].median():.2f}s")

    # ---- tune window length on DEV only (one-to-one F1, mean over thresholds)
    dev = recs[recs["split"] == "dev"]
    sweep = []
    for L in LENGTH_GRID:
        tot = {thr: np.zeros(3) for thr in THRESHOLDS}
        for rec in dev.itertuples():
            preds = tile(rec.duration_sec, L)
            for thr in THRESHOLDS:
                tot[thr] += match_counts(refs_by_rec[rec.recording], preds, thr)
        sweep.append({"length_sec": L, **{f"F1_IoU{t}": micro_f1(*v) for t, v in tot.items()}})
    sweep = pd.DataFrame(sweep)
    sweep["objective"] = sweep[[f"F1_IoU{t}" for t in THRESHOLDS]].mean(axis=1)
    best_L = float(sweep.sort_values("objective", ascending=False).iloc[0]["length_sec"])
    print("\nWindow-length sweep (DEV patients only):")
    print(sweep.round(4).to_string(index=False))
    print(f"Chosen length: {best_L}s")
    sweep.to_csv(args.hs2_dir / "fixed_window_sweep_dev.csv", index=False)

    # ---- evaluate every method on every recording
    rows = []
    for rec in recs.to_dict("records"):
        refs = refs_by_rec[rec["recording"]]
        hs2_preds = pred_by.get((HS2, rec["recording"]), [])
        add_rows(rows, rec, HS2, hs2_preds, refs)
        add_rows(rows, rec, FIXED_REF, pred_by.get((FIXED_REF, rec["recording"]), []), refs)
        add_rows(rows, rec, f"Fixed_tuned_{best_L:g}s", tile(rec["duration_sec"], best_L), refs)
        add_rows(rows, rec, "Fixed_countmatched", tile_n(rec["duration_sec"], len(hs2_preds)), refs)
    df = pd.DataFrame(rows)
    df.to_csv(args.hs2_dir / "fixed_vs_hs2_per_recording.csv", index=False)

    tuned = f"Fixed_tuned_{best_L:g}s"
    out_parts = []
    for label, sub in (("test", df[df["split"] == "test"]), ("all", df)):
        s = summarise(sub, label)
        out_parts.append(s)
        print(f"\nONE-TO-ONE MATCHING ({label.upper()} split)")
        print(s[["method", "thr", "n_pred", "precision", "recall", "F1", "pred_per_ref"]]
              .round(4).sort_values(["thr", "F1"], ascending=[True, False]).to_string(index=False))
    pd.concat(out_parts).to_csv(args.hs2_dir / "fixed_vs_hs2_summary.csv", index=False)

    boot = []
    for label, sub in (("test", df[df["split"] == "test"]), ("all", df)):
        for other in (FIXED_REF, tuned, "Fixed_countmatched"):
            for thr in THRESHOLDS:
                boot.append({**paired_bootstrap(sub, HS2, other, thr, args.n_boot, rng), "subset": label})
    boot = pd.DataFrame(boot)
    boot.to_csv(args.hs2_dir / "fixed_vs_hs2_bootstrap.csv", index=False)
    print("\nPAIRED PATIENT-LEVEL BOOTSTRAP (delta one-to-one micro-F1, HS2 minus fixed)")
    print(boot.round(4).to_string(index=False))

    print("\nHow to read it:")
    print("  CI above 0 -> HS2 better | CI below 0 -> fixed better | CI spans 0 -> no difference")
    print("  Fixed_countmatched removes the segment-count advantage; if HS2 still wins, the gain is real.")
    print("  This still scores only against ICBHI-annotated cycles. Fixed windows tile silence too,")
    print("  so also run analyse_labels.py to compare false activation on labelled noise clips.")
    print(f"Outputs in: {args.hs2_dir}")


if __name__ == "__main__":
    main()
