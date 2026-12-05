"""
At which stage does the activity gate kill a recording?

Re-runs ONLY the ARCE-HA gate stages on (a) every recording with zero ARCE-HS
predictions and (b) an equally sized random sample of recordings that did get
predictions, and records where each one dies:

  no_seed_frames       no frame exceeded the high threshold
  fail_duration        regions exist, but none is >= MIN_CYCLE_DURATION
  fail_energy          some region is long enough, but every one has
                       mean-square energy < MIN_CYCLE_ENERGY (absolute!)
  passes_gate          at least one region survives (expected for group b)

It also reports the recording's crest factor (peak / RMS, dB). Audio is
peak-normalised, so a high crest factor means one transient squashes the
breathing and the absolute energy limit can reject it.

The 'rescue' table shows how many zero-prediction recordings would pass the
energy check at a lower MIN_CYCLE_ENERGY. That is a SENSITIVITY check, not a
recommendation: it says nothing about precision.

The detection logic mirrors arce_hs_experiment.activity_regions() but keeps
the per-stage numbers. Keep this file with arce_ha_experiment.py.

Usage:
  python diagnose_gate_failure.py [--counts <per_recording_counts.csv>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import arce_ha_experiment as base

DEFAULT_COUNTS = Path(
    r"C:\Users\supri\Desktop\obstructive_a\normal_vs_arce_final_results"
    r"\ARCE_HS_activity_gated_valley_split\per_recording_counts.csv"
)


def stage_stats(audio, sr):
    starts, env, rms, flux, frame, _ = base.frame_features(audio, sr)
    env_low, env_high = base.robust_floor_threshold(env)
    rms_low, rms_high = base.robust_floor_threshold(rms)
    _, flux_high = base.robust_floor_threshold(flux)
    seed = (env >= env_high) | (rms >= rms_high)
    cont = ((env >= env_low) | (rms >= rms_low)
            | ((flux >= flux_high) & ((env >= env_low * 0.8) | (rms >= rms_low * 0.8))))
    frame_mask = base.hysteresis_mask(seed, cont)
    n = len(audio)
    regs = [(int(starts[a]), min(n, int(starts[b - 1]) + frame))
            for a, b in base.regions_from_mask(frame_mask)]
    merged = base.merge_regions(base.merge_regions(regs, sr, base.SHORT_HOLE_CLOSE_SEC), sr, base.MERGE_GAP_SEC)
    durs = np.array([(b - a) / sr for a, b in merged])
    ener = np.array([float(np.mean(audio[a:b] ** 2)) for a, b in merged])
    dur_ok = durs >= base.MIN_DURATION if len(merged) else np.array([], bool)
    max_e_dur_ok = float(ener[dur_ok].max()) if dur_ok.any() else np.nan
    if not seed.any():
        stage = "no_seed_frames"
    elif not len(merged) or not dur_ok.any():
        stage = "fail_duration"
    elif (ener[dur_ok] >= base.MIN_ENERGY).any():
        stage = "passes_gate"
    else:
        stage = "fail_energy"
    rms_all = float(np.sqrt(np.mean(audio ** 2)))
    return {
        "stage": stage, "n_merged_regions": len(merged),
        "max_energy_duration_ok": max_e_dur_ok,
        "energy_ratio": max_e_dur_ok / base.MIN_ENERGY if np.isfinite(max_e_dur_ok) else np.nan,
        "crest_db": 20 * np.log10((np.max(np.abs(audio)) + 1e-12) / (rms_all + 1e-12)),
        "audio_rms": rms_all,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", type=Path, default=DEFAULT_COUNTS)
    ap.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.counts)
    zero = df[df["hs_segments"] == 0]["recording"].tolist()
    ok = df[df["hs_segments"] > 0]["recording"]
    sample = ok.sample(n=min(len(zero), len(ok)), random_state=args.seed).tolist()
    wavs = {p.name: p for p in args.icbhi_dir.rglob("*.wav")}

    print(f"Config: MIN_CYCLE_ENERGY={base.MIN_ENERGY:g}  MIN_CYCLE_DURATION={base.MIN_DURATION:g}s  "
          f"MAX_CYCLE_DURATION={base.MAX_DURATION:g}s  MERGE_GAP={base.MERGE_GAP_SEC:g}s")
    print(f"Analysing {len(zero)} zero-prediction + {len(sample)} sampled working recordings ...\n")

    rows = []
    for group, names in (("zero_prediction", zero), ("working_sample", sample)):
        for i, name in enumerate(names, 1):
            try:
                audio, sr = base.preprocess(wavs[name])
                rows.append({"recording": name, "group": group, **stage_stats(audio, sr)})
            except Exception as exc:
                print(f"skip {name}: {exc!r}")
            if i % 100 == 0:
                print(f"  {group}: {i}/{len(names)}", flush=True)
    res = pd.DataFrame(rows)
    out = args.counts.parent / "gate_failure_stages.csv"
    res.to_csv(out, index=False)

    tab = pd.crosstab(res["group"], res["stage"])
    print("\nStage at which recordings die (counts)")
    print(tab.to_string())

    z = res[res["group"] == "zero_prediction"]
    w = res[res["group"] == "working_sample"]
    print("\nCrest factor, peak/RMS in dB (higher = one transient dominates), quartiles")
    for name, sub in (("zero_prediction", z), ("working_sample", w)):
        print(f"  {name:<16} {sub['crest_db'].quantile([.25, .5, .75]).round(1).tolist()}")
    print("\nOverall audio RMS after peak normalisation, median")
    print(f"  zero_prediction {z['audio_rms'].median():.4f} | working_sample {w['audio_rms'].median():.4f}")

    fe = z[z["stage"] == "fail_energy"]
    if len(fe):
        print(f"\nfail_energy recordings: best region energy / MIN_CYCLE_ENERGY, quartiles "
              f"{fe['energy_ratio'].quantile([.25, .5, .75]).round(3).tolist()}")
    print("\nSensitivity: zero-prediction recordings whose best region would pass the energy "
          "check at a lower limit")
    for factor in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):
        n_pass = int((z["energy_ratio"] >= factor).sum())
        print(f"  MIN_CYCLE_ENERGY x {factor:<5}: {n_pass:>3} of {len(z)} would pass")
    print(f"\nPer-recording table: {out}")


if __name__ == "__main__":
    main()
