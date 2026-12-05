"""
Why do some recordings get ZERO ARCE-HS predictions?  (no detection is re-run)

Reads per_recording_counts.csv written by arce_hs_experiment.py and splits the
zero-prediction recordings into mutually exclusive causes:

  no_gate_regions       the activity gate found no region at all
  all_gate_over_max     every gate region was longer than the frozen max
                        duration, and splitting did not rescue any of them
  gate_but_all_rejected the gate found regions within limits (or splitting
                        produced fragments) but frozen validation rejected all

Usage:
  python diagnose_zero_recordings.py [--counts <per_recording_counts.csv>]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_COUNTS = Path(
    r"C:\Users\supri\Desktop\obstructive_a\normal_vs_arce_final_results"
    r"\ARCE_HS_activity_gated_valley_split\per_recording_counts.csv"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", type=Path, default=DEFAULT_COUNTS)
    args = ap.parse_args()

    df = pd.read_csv(args.counts)
    need = {"hs_segments", "gate_regions", "gate_regions_over_max_duration",
            "duration_sec", "reference_cycles"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"Columns missing from {args.counts.name}: {sorted(missing)}. "
                         "Use the file written by arce_hs_experiment.py.")

    zero = df[df["hs_segments"] == 0].copy()
    total_cycles = df["reference_cycles"].sum()
    print(f"Recordings: {len(df)} | with zero ARCE-HS predictions: {len(zero)} "
          f"({100 * len(zero) / len(df):.1f}%)")
    print(f"Reference cycles inside them: {zero['reference_cycles'].sum()} "
          f"({100 * zero['reference_cycles'].sum() / total_cycles:.1f}% of all cycles)")

    g, o = zero["gate_regions"], zero["gate_regions_over_max_duration"]
    cause = np.select(
        [g == 0, (g > 0) & (o == g)],
        ["no_gate_regions", "all_gate_over_max"],
        default="gate_but_all_rejected",
    )
    zero["cause"] = cause
    by = zero.groupby("cause").agg(
        recordings=("cause", "size"),
        ref_cycles=("reference_cycles", "sum"),
        median_duration_sec=("duration_sec", "median"),
    )
    by["pct_of_zero_recordings"] = (100 * by["recordings"] / len(zero)).round(1)
    by["pct_of_all_cycles"] = (100 * by["ref_cycles"] / total_cycles).round(1)
    print("\nCauses of zero predictions")
    print(by.round(1).to_string())

    ok = df[df["hs_segments"] > 0]
    print("\nRecording length (s), quartiles")
    for name, sub in (("zero-prediction", zero), ("with predictions", ok)):
        if len(sub):
            q = sub["duration_sec"].quantile([.25, .5, .75]).round(1).tolist()
            print(f"  {name:<18} p25/median/p75 = {q}   n={len(sub)}")

    if "estimated_period_sec" in df.columns:
        print("\nBreathing-period estimate found (share of recordings)")
        for name, sub in (("zero-prediction", zero), ("with predictions", ok)):
            if len(sub):
                print(f"  {name:<18} {100 * sub['estimated_period_sec'].notna().mean():.1f}%")

    if "ha_segments" in df.columns:
        both = (zero["ha_segments"] == 0).mean() * 100 if len(zero) else float("nan")
        print(f"\nOf the zero-prediction recordings, {both:.1f}% also have zero ARCE-HA predictions.")
    if "gate_regions_over_max_duration" in df.columns:
        n_over = int((df["gate_regions_over_max_duration"] > 0).sum())
        print(f"Recordings whose gate has >=1 region over the max duration: {n_over} "
              f"({100 * n_over / len(df):.1f}%)")


if __name__ == "__main__":
    main()
