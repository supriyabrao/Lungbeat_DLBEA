"""
Loss funnel for ARCE-HS2: at which stage do reference cycles stop being covered?

For each recording it counts reference cycles overlapped (>= --min-ref-frac of the
reference cycle's duration) by the regions that survive each stage:

  1 candidates      raw ARCE-HA merged candidate regions (no filter)
  2 duration        after the min-duration filter
  3 gate            after the relative-energy gate
  4 split           after the valley split (before final validation)
  5 final           after validate_rel (min/max duration + relative energy) = ARCE_HS2 output

It also counts regions lost to MAX_DURATION at the final step, and recordings
with zero surviving regions per stage.
 ,
Put this file next to arce_hs2_experiment.py (set HS2_MODULE below if yours is
named differently).

Usage
-----
  python funnel_diagnostic.py --limit 100
  python funnel_diagnostic.py --use-period
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

HS2_MODULE = "arce_hs2_experiment"   # <- change if your HS2 file has another name

h2 = importlib.import_module(HS2_MODULE)
base, hs = h2.base, h2.hs

STAGES = ["1_candidates", "2_duration", "3_gate", "4_split", "5_final"]


def n_covered(refs, regions, min_frac):
    k = 0
    for s, e in refs:
        dur = max(e - s, 1e-9)
        ov = sum(max(0.0, min(e, b) - max(s, a)) for a, b in regions)
        if ov / dur >= min_frac:
            k += 1
    return k


def run_one(wav, hp, rp, use_period, min_frac):
    audio, sr = base.preprocess(wav)
    refs = base.read_refs(wav.with_suffix(".txt"))
    if not refs:
        return None
    ctx = h2.build_ctx(audio, sr, hp)
    cand = ctx.candidates
    dur = [(a, b) for a, b in cand if b - a >= rp.min_region_sec]
    gated = h2.gate(ctx, rp)
    split = h2.split_regions(gated, ctx, hp, use_period)
    final = h2.validate_rel(split, ctx, rp)
    stage_regions = dict(zip(STAGES, [cand, dur, gated, split, final]))

    row = {"recording": wav.name, "patient": base.patient_id(wav.name),
           "split": hs.split_of(base.patient_id(wav.name)), "reference_cycles": len(refs)}
    for st, regs in stage_regions.items():
        row[f"covered_{st}"] = n_covered(refs, regs, min_frac)
        row[f"nregions_{st}"] = len(regs)
    # regions in the split output that final validation drops, and why
    row["lost_too_long"] = sum(1 for a, b in split if b - a > base.MAX_DURATION)
    row["lost_too_short"] = sum(1 for a, b in split if b - a < rp.min_region_sec)
    row["lost_low_snr"] = sum(1 for a, b in split
                              if rp.min_region_sec <= b - a <= base.MAX_DURATION
                              and h2.level_db(ctx, a, b) < rp.min_snr_db)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
    ap.add_argument("--out-dir", type=Path, default=h2.OUTPUT_DIR)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min-ref-frac", type=float, default=0.3,
                    help="share of a reference cycle that must be overlapped to count as covered")
    ap.add_argument("--use-period", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hp, rp = hs.HSParams(), h2.RelParams()
    wavs = sorted(p for p in args.icbhi_dir.rglob("*.wav") if p.is_file())
    if args.limit:
        wavs = wavs[: args.limit]

    rows = []
    for i, w in enumerate(wavs, 1):
        try:
            r = run_one(w, hp, rp, args.use_period, args.min_ref_frac)
            if r:
                rows.append(r)
        except Exception as exc:
            print(f"skip {w.name}: {exc!r}")
        if i % 100 == 0:
            print(f"  {i}/{len(wavs)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "funnel_per_recording.csv", index=False)

    def summarise(sub, label):
        total = sub["reference_cycles"].sum()
        print(f"\nFUNNEL ({label}): {len(sub)} recordings, {total} reference cycles")
        prev = None
        for st in STAGES:
            cov = sub[f"covered_{st}"].sum()
            zero = int((sub[f"nregions_{st}"] == 0).sum())
            drop = "" if prev is None else f"  (lost {prev - cov} vs previous stage)"
            print(f"  {st:<14} covered {cov:>5} ({100 * cov / total:5.1f}%) | "
                  f"zero-region recordings {zero:>4}{drop}")
            prev = cov
        print(f"  split-output regions dropped at final: too_long={sub['lost_too_long'].sum()} "
              f"too_short={sub['lost_too_short'].sum()} low_snr={sub['lost_low_snr'].sum()}")

    summarise(df, "all")
    for s in ("dev", "test"):
        part = df[df["split"] == s]
        if not part.empty:
            summarise(part, s)

    print("\nHow to read it:")
    print("  big drop at 1_candidates -> the ARCE-HA candidate generator misses cycles; tune that, not the gate")
    print("  big drop at 3_gate       -> min_snr_db too strict (or noisy recordings)")
    print("  big drop at 5_final      -> too_long (needs the equal-interval fallback) or low_snr after split")
    print(f"Per-recording table: {args.out_dir / 'funnel_per_recording.csv'}")


if __name__ == "__main__":
    main()
