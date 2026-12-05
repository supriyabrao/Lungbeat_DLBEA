"""
Step 2: join your blind labels to the clip key and test noise rejection.

Inputs
------
  --labels    labels_template.csv (filled in)
  --key       clip_key.csv
  --segments  predicted_segments.csv (from the ARCE-HS2 run)

Reports, per algorithm
----------------------
  false_activation_rate : share of 'noise' clips where the algorithm predicts a segment
  detection_rate        : share of 'breathing' clips where it predicts a segment
  (95% CIs from a patient-level bootstrap)
A clip counts as "hit" if predictions cover >= --min-cover of its duration
(also reported with any overlap at all, --min-cover 0).

Also reports how many 'gap' clips you labelled breathing, i.e. how much
unannotated breathing sits in the ICBHI gaps.

Usage
-----
  python analyse_labels.py --labels labels_template.csv --key clip_key.csv \
      --segments path/to/predicted_segments.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

VALID = {"breathing", "noise", "unsure"}


def coverage(t0, t1, segs):
    """Fraction of [t0, t1] covered by the union of segs (array of [start, end])."""
    if len(segs) == 0:
        return 0.0
    clipped = sorted((max(a, t0), min(b, t1)) for a, b in segs if b > t0 and a < t1)
    total, cur_s, cur_e = 0.0, None, None
    for a, b in clipped:
        if cur_e is None or a > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = a, b
        else:
            cur_e = max(cur_e, b)
    if cur_e is not None:
        total += cur_e - cur_s
    return total / max(t1 - t0, 1e-9)


def boot_ci(df, col, n_boot, rng):
    """Patient-level bootstrap CI for the mean of a 0/1 column."""
    groups = {p: g[col].to_numpy() for p, g in df.groupby("patient")}
    pats = list(groups)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(pats), len(pats), replace=True)
        arr = np.concatenate([groups[pats[i]] for i in pick])
        vals.append(arr.mean())
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--segments", type=Path, required=True)
    ap.add_argument("--min-cover", type=float, default=0.25)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("label_analysis.csv"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    lab = pd.read_csv(args.labels)
    lab["label"] = lab["label"].fillna("").astype(str).str.strip().str.lower()
    bad = lab[~lab["label"].isin(VALID)]
    if len(bad):
        print(f"WARNING: {len(bad)} clips have a missing/invalid label and are excluded.")
    key = pd.read_csv(args.key)
    df = lab.merge(key, on="clip_id", how="inner")
    print(f"Labelled clips: {(df['label'].isin(VALID)).sum()} | unsure: {(df['label'] == 'unsure').sum()}")

    print("\nLabel x source (rows: your label, cols: where the clip came from)")
    print(pd.crosstab(df["label"], df["source"]).to_string())
    gap = df[(df["source"] == "gap") & df["label"].isin({"breathing", "noise"})]
    if len(gap):
        k = int((gap["label"] == "breathing").sum())
        print(f"\nGap clips labelled breathing: {k}/{len(gap)} ({100 * k / len(gap):.1f}%)"
              " -> unannotated breathing inside ICBHI gaps")
    cyc = df[(df["source"] == "cycle") & df["label"].isin({"breathing", "noise"})]
    if len(cyc):
        k = int((cyc["label"] == "noise").sum())
        print(f"Cycle clips labelled noise:   {k}/{len(cyc)} ({100 * k / len(cyc):.1f}%)"
              " -> annotated cycles with no audible breathing")

    df = df[df["label"].isin({"breathing", "noise"})].copy()
    segs = pd.read_csv(args.segments)
    algs = sorted(segs["algorithm"].unique())
    by_alg_rec = {k: g[["start_sec", "end_sec"]].to_numpy() for k, g in segs.groupby(["algorithm", "recording"])}

    rows = []
    for alg in algs:
        cov = np.array([coverage(r.start_sec, r.end_sec, by_alg_rec.get((alg, r.recording), []))
                        for r in df.itertuples()])
        df[f"cov_{alg}"] = cov
        for tag, thr in (("cover", args.min_cover), ("any", 1e-9)):
            df["hit"] = (cov >= thr).astype(int)
            for label, name in (("noise", "false_activation_rate"), ("breathing", "detection_rate")):
                sub = df[df["label"] == label]
                if sub.empty:
                    continue
                lo, hi = boot_ci(sub, "hit", args.n_boot, rng)
                rows.append({"algorithm": alg, "rule": tag, "metric": name, "n": len(sub),
                             "value": sub["hit"].mean(), "ci_lo": lo, "ci_hi": hi})
    res = pd.DataFrame(rows)
    res.to_csv(args.out, index=False)
    for tag in ("cover", "any"):
        title = f">= {args.min_cover:.0%} of clip covered" if tag == "cover" else "any overlap"
        print(f"\nRule: {title}")
        piv = res[res["rule"] == tag].pivot(index="algorithm", columns="metric", values="value")
        print(piv.round(3).to_string())
    print(f"\nFull table with CIs: {args.out}")
    print("Reading it: a good gate has high detection_rate and LOW false_activation_rate.")
    print("Compare ARCE_HS2 vs ARCE_HS and ARCE_HA_rel; if HS2 raises false activation a lot, the gate is too permissive.")


if __name__ == "__main__":
    main()
