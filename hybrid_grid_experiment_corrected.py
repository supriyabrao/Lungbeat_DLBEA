"""
Hybrid_grid: a segmentation algorithm built on top of fixed windows.

Idea
----
ICBHI cycles are ~3 s and nearly back to back, so a tuned fixed grid is a strong
baseline. This method keeps the grid but fixes its two weaknesses:

  1. GATE   : only tile regions where the signal is >= snr dB above the
              recording's own noise floor (so silence/noise gets no segments).
  2. FIT    : inside each active region, use n = round(duration / L) EQUAL tiles
              (tile length adapts instead of leaving a ragged remainder).
  3. SNAP   : move each internal boundary to the lowest-energy point within
              +/- snap seconds (breaths are separated by energy dips).

Search space includes snr=None (no gate) and snap=0 (no snapping), so on DEV the
method can never be worse than a plain grid; any gain must come from the parts.

Tuning uses DEV patients only; report TEST numbers.

Outputs (in the HS2 output folder)
  hybrid_search_dev.csv, hybrid_summary.csv, hybrid_bootstrap.csv,
  hybrid_best_params.json,
  predicted_segments_with_hybrid.csv   <- feed this to analyse_labels.py

Usage
-----
  python hybrid_grid_experiment.py
"""
from __future__ import annotations

import argparse
import importlib
import itertools
import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

# Add both project folders so the HS2 module and comparison helpers can be imported.
PROJECT_DIR = Path(r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA")
FRAMEWORK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(1, str(FRAMEWORK_DIR))

import numpy as np
import pandas as pd

HS2_MODULE = "arce_hs2_experiment"
h2 = importlib.import_module(HS2_MODULE)   # <- change if your file has another name
base, hs = h2.base, h2.hs

from compare_fixed_vs_hs2 import (THRESHOLDS, add_rows, match_counts, micro_f1,  # noqa: E402
                                  paired_bootstrap, summarise, tile)

HYB = "Hybrid_grid"
GRID = {
    "L": (2.5, 3.0, 3.5),
    "snr": (None, 0.0, 2.0, 4.0, 6.0),
    "snap": (0.0, 0.3, 0.5),
    "pad": (0.0, 0.3),
}


@dataclass(frozen=True)
class HParams:
    L: float = 3.0
    snr: float | None = 4.0       # None = no gate
    snap: float = 0.3
    pad: float = 0.0
    hole: float = 0.5             # close dips shorter than this inside a region
    min_region: float = 1.0
    min_tile: float = 0.8


# ----------------------------- algorithm -----------------------------
def prepare_rec(wav, hp):
    audio, sr = base.preprocess(wav)
    refs = [tuple(x) for x in base.read_refs(wav.with_suffix(".txt"))]
    if not refs:
        return None
    ctx = h2.build_ctx(audio, sr, hp)
    hop = float(np.median(np.diff(ctx.centers))) if len(ctx.centers) > 1 else 0.01
    k = max(1, int(round(0.3 / hop)))
    sm = np.convolve(ctx.rms, np.ones(k) / k, mode="same")
    pid = base.patient_id(wav.name)
    return {"recording": wav.name, "patient": pid, "split": hs.split_of(pid), "dur": len(audio) / sr,
            "refs": refs, "centers": ctx.centers, "sm": sm, "floor": ctx.floor, "hop": hop}


def active_regions(rec, p: HParams):
    dur = rec["dur"]
    if p.snr is None:
        return [(0.0, dur)]
    mask = rec["sm"] >= rec["floor"] * 10 ** (p.snr / 20)
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    regs = [(max(0.0, rec["centers"][s] - rec["hop"] / 2), min(dur, rec["centers"][e - 1] + rec["hop"] / 2))
            for s, e in zip(edges[::2], edges[1::2])]
    out = []
    for a, b in regs:                       # close short dips, then pad
        if out and a - out[-1][1] < p.hole:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    out = [(max(0.0, a - p.pad), min(dur, b + p.pad)) for a, b in out]
    merged = []
    for a, b in out:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if b - a >= p.min_region]


def fill_region(rec, a, b, p: HParams):
    n = max(1, int(round((b - a) / p.L)))
    edges = np.linspace(a, b, n + 1)
    if p.snap > 0 and n > 1:
        snapped = edges.copy()
        for i in range(1, n):
            m = (rec["centers"] >= edges[i] - p.snap) & (rec["centers"] <= edges[i] + p.snap)
            if m.any():
                snapped[i] = rec["centers"][m][np.argmin(rec["sm"][m])]
        if np.all(np.diff(snapped) >= p.min_tile):
            edges = snapped
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def hybrid(rec, p: HParams):
    out = []
    for a, b in active_regions(rec, p):
        out.extend(fill_region(rec, a, b, p))
    return out


# ------------------------------- tuning ------------------------------
def objective(recs, p):
    tot = {t: np.zeros(3) for t in THRESHOLDS}
    for rec in recs:
        preds = hybrid(rec, p)
        for t in THRESHOLDS:
            tot[t] += match_counts(rec["refs"], preds, t)
    f1 = {t: micro_f1(*v) for t, v in tot.items()}
    return float(np.mean(list(f1.values()))), f1


def segments_df(method, rec, preds):
    return [{"recording": rec["recording"], "algorithm": method, "segment_id": i, "start_sec": s,
             "end_sec": e, "duration_sec": e - s} for i, (s, e) in enumerate(preds, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hs2-dir", type=Path, default=h2.OUTPUT_DIR)
    ap.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
    ap.add_argument("--fixed-len", type=float, default=3.0, help="tuned fixed-window length from the previous run")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = args.hs2_dir
    out.mkdir(parents=True, exist_ok=True)

    wavs = sorted(p for p in args.icbhi_dir.rglob("*.wav") if p.is_file())
    if args.limit:
        wavs = wavs[: args.limit]
    hp = hs.HSParams()
    recs = []
    for i, w in enumerate(wavs, 1):
        try:
            r = prepare_rec(w, hp)
            if r:
                recs.append(r)
        except Exception as exc:
            print(f"skip {w.name}: {exc!r}")
        if i % 100 == 0:
            print(f"  prepared {i}/{len(wavs)}", flush=True)
    dev = [r for r in recs if r["split"] == "dev"]
    print(f"Prepared {len(recs)} recordings ({len(dev)} dev).")

    # ---- DEV-only search
    rows = []
    for combo in itertools.product(*GRID.values()):
        p = replace(HParams(), **dict(zip(GRID, combo)))
        obj, f1 = objective(dev, p)
        rows.append({**dict(zip(GRID, combo)), **{f"F1_IoU{t}": v for t, v in f1.items()}, "objective": obj})
    search = pd.DataFrame(rows).sort_values("objective", ascending=False)
    search.to_csv(out / "hybrid_search_dev.csv", index=False)
    print("\nTop settings (DEV only):")
    print(search.head(8).round(4).to_string(index=False))
    b = search.iloc[0]
    best = replace(HParams(), L=float(b["L"]), snr=None if pd.isna(b["snr"]) else float(b["snr"]),
                   snap=float(b["snap"]), pad=float(b["pad"]))
    (out / "hybrid_best_params.json").write_text(json.dumps(asdict(best), indent=2))
    print("Chosen:", asdict(best))

    # ---- evaluate best + ablations + fixed baseline (+ HS2 if available)
    fixed_name = f"Fixed_tuned_{args.fixed_len:g}s"
    variants = {
        HYB: best,
        "Hybrid_nogate": replace(best, snr=None),
        "Hybrid_nosnap": replace(best, snap=0.0),
    }
    seg_path = out / "predicted_segments.csv"
    hs2_segs = pd.read_csv(seg_path) if seg_path.exists() else None
    hs2_by = {}
    if hs2_segs is not None:
        hs2_by = {r: g[["start_sec", "end_sec"]].to_numpy().tolist()
                  for (a, r), g in hs2_segs.groupby(["algorithm", "recording"]) if a == h2.ALG_HS2}

    rows, seg_rows = [], []
    for rec in recs:
        meta = {"recording": rec["recording"], "patient": rec["patient"], "split": rec["split"]}
        for name, p in variants.items():
            preds = hybrid(rec, p)
            add_rows(rows, meta, name, preds, rec["refs"])
            if name == HYB:
                seg_rows += segments_df(name, rec, preds)
        fx = tile(rec["dur"], args.fixed_len)
        add_rows(rows, meta, fixed_name, fx, rec["refs"])
        seg_rows += segments_df(fixed_name, rec, fx)
        if hs2_by:
            add_rows(rows, meta, h2.ALG_HS2, hs2_by.get(rec["recording"], []), rec["refs"])
    df = pd.DataFrame(rows)

    parts = []
    for label, sub in (("test", df[df["split"] == "test"]), ("all", df)):
        s = summarise(sub, label)
        parts.append(s)
        print(f"\nONE-TO-ONE MATCHING ({label.upper()} split)")
        print(s[["method", "thr", "n_pred", "precision", "recall", "F1", "pred_per_ref"]]
              .round(4).sort_values(["thr", "F1"], ascending=[True, False]).to_string(index=False))
    pd.concat(parts).to_csv(out / "hybrid_summary.csv", index=False)

    boot = []
    others = [fixed_name, "Hybrid_nogate", "Hybrid_nosnap"] + ([h2.ALG_HS2] if hs2_by else [])
    for label, sub in (("test", df[df["split"] == "test"]), ("all", df)):
        for o in others:
            for t in THRESHOLDS:
                boot.append({**paired_bootstrap(sub, HYB, o, t, args.n_boot, rng), "subset": label})
    boot = pd.DataFrame(boot)
    boot.to_csv(out / "hybrid_bootstrap.csv", index=False)
    print("\nPAIRED PATIENT-LEVEL BOOTSTRAP (delta one-to-one micro-F1, Hybrid_grid minus other)")
    print(boot.round(4).to_string(index=False))

    # ---- activity footprint: how much of each recording gets segments
    cov_h = np.mean([sum(e - s for s, e in hybrid(r, best)) / r["dur"] for r in recs])
    cov_f = np.mean([sum(e - s for s, e in tile(r["dur"], args.fixed_len)) / r["dur"] for r in recs])
    cov_r = np.mean([sum(e - s for s, e in r["refs"]) / r["dur"] for r in recs])
    print(f"\nMean share of recording covered: hybrid {cov_h:.2f} | fixed {cov_f:.2f} | reference cycles {cov_r:.2f}")

    # ---- segments file for analyse_labels.py
    segs = pd.DataFrame(seg_rows)
    if hs2_segs is not None:
        segs = pd.concat([hs2_segs[hs2_segs["algorithm"].isin([h2.ALG_HS2, "ARCE_frozen"])], segs], ignore_index=True)
    segs.to_csv(out / "predicted_segments_with_hybrid.csv", index=False)

    print("\nHow to read it:")
    print("  Hybrid vs Fixed CI above 0 -> the gate+snap genuinely improves on a tuned grid.")
    print("  CI spans 0 -> no F1 gain; the benefit (if any) is noise rejection -> run analyse_labels.py:")
    print(f"    python analyse_labels.py --labels labels_template.csv --key clip_key.csv "
          f"--segments \"{out / 'predicted_segments_with_hybrid.csv'}\"")
    print("  Hybrid vs Hybrid_nogate / Hybrid_nosnap shows which part earns its keep.")
    print("  Tuned on DEV only. Quote TEST numbers.")


if __name__ == "__main__":
    main()
