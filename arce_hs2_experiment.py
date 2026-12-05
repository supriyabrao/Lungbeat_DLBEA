"""
LungBeat-DLBEA: ARCE-HS2 (relative energy gate + valley split)
==============================================================

Evidence behind this version (920 ICBHI recordings)
---------------------------------------------------
- ~54% of reference cycles are never covered by any ARCE / ARCE-HA / ARCE-HS
  prediction; 197 recordings (21%, 26% of all cycles) get ZERO predictions.
- 178 of those 197 die at the frozen MIN_CYCLE_ENERGY check (0.005). That check
  is an ABSOLUTE mean-square limit on PEAK-NORMALISED audio, so one loud
  transient (higher crest factor in the failing recordings: 29 vs 21 dB)
  squashes the breathing under the limit. The best region in a failing
  recording sits at a median 0.57x the limit, i.e. narrowly below it.
- The breathing-period estimate gave no benefit (ARCE_HS vs ARCE_HS_no_period),
  so HS2 uses a fixed fallback period by default (--use-period re-enables it).

What HS2 changes
----------------
1. The absolute energy limit is replaced by a SCALE-FREE test: a region (and
   each split fragment) must have level >= min_snr_db above the recording's own
   noise floor, where
       level = 75th percentile of frame RMS inside the region
       floor = 20th percentile of frame RMS of the recording
   (the same measure used in diagnose_snr.py).
2. Everything else matches ARCE-HS: ARCE-HA candidate regions, valley split of
   long regions, fragment merge, frozen min duration / max duration.

Algorithms compared
-------------------
  ARCE_frozen, ARCE_HA_hybrid, ARCE_HS (absolute energy, previous version),
  ARCE_HA_rel (ARCE-HA + relative energy, NO split),   <- isolates the gate
  ARCE_HS2   (relative energy + split),                <- full proposal
  ARCE_valley_final, Fixed_window_reference.
Bootstrap pairs isolate each effect:
  HA_rel vs HA / frozen -> effect of the relative energy gate alone;
  HS2 vs HA_rel         -> effect of splitting on top of it.

Cautions
--------
- The relative gate is more permissive, so more noise-only activity can pass.
  Cycle-level F1 will show precision losses, but silence/noise rejection still
  needs manually labelled activity/silence clips.
- --sweep tunes ONLY on dev patients; report test-split numbers.
- Keep this file with arce_ha_experiment.py and arce_hs_experiment.py.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import arce_ha_experiment as base
import arce_hs_experiment as hs

OUTPUT_DIR = base.OUTPUT_DIR.parent / "ARCE_HS2_relative_energy_gate"

ALG_HS_ABS = "ARCE_HS"
ALG_HA_REL = "ARCE_HA_rel"
ALG_HS2 = "ARCE_HS2"
ALGORITHMS = (
    "ARCE_frozen", "ARCE_HA_hybrid", ALG_HS_ABS, ALG_HA_REL, ALG_HS2,
    "ARCE_valley_final", "Fixed_window_reference",
)
PAIRS = (
    (ALG_HS2, "ARCE_frozen"),
    (ALG_HS2, "ARCE_HA_hybrid"),
    (ALG_HS2, ALG_HS_ABS),
    (ALG_HS2, ALG_HA_REL),            # effect of splitting
    (ALG_HA_REL, "ARCE_HA_hybrid"),   # effect of the relative energy gate alone
    (ALG_HA_REL, "ARCE_frozen"),
    (ALG_HS2, "ARCE_valley_final"),
    (ALG_HS2, "Fixed_window_reference"),
)
base.BOOTSTRAP_PAIRS = PAIRS


@dataclass(frozen=True)
class RelParams:
    min_snr_db: float = 6.0                 # region/fragment level above noise floor
    min_region_sec: float = base.MIN_DURATION  # same as frozen MIN_CYCLE_DURATION


@dataclass
class Ctx:
    rms: np.ndarray
    centers: np.ndarray
    floor: float
    candidates: list        # merged ARCE-HA candidate regions in seconds (no energy/duration filter)
    prep: hs.Prep


# ------------------------- algorithm ---------------------------------
def build_ctx(audio, sr, hp: hs.HSParams) -> Ctx:
    """ARCE-HA candidate regions + the frame features the relative gate needs."""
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
    return Ctx(
        rms=rms,
        centers=(starts + frame / 2) / sr,
        floor=float(np.quantile(rms, base.NOISE_QUANTILE)),
        candidates=[(a / sr, b / sr) for a, b in merged if b > a],
        prep=hs.prepare(audio, sr, hp),
    )


def level_db(ctx: Ctx, t0, t1) -> float:
    m = (ctx.centers >= t0) & (ctx.centers <= t1)
    if not m.any():
        return -np.inf
    return float(20 * np.log10((np.quantile(ctx.rms[m], 0.75) + 1e-12) / (ctx.floor + 1e-12)))


def gate(ctx: Ctx, rp: RelParams):
    return [(a, b) for a, b in ctx.candidates
            if b - a >= rp.min_region_sec and level_db(ctx, a, b) >= rp.min_snr_db]


def validate_rel(regions, ctx: Ctx, rp: RelParams):
    """Frozen duration limits + RELATIVE energy test (replaces absolute MIN_CYCLE_ENERGY)."""
    return [(a, b) for a, b in regions
            if rp.min_region_sec <= b - a <= base.MAX_DURATION and level_db(ctx, a, b) >= rp.min_snr_db]


def split_regions(activity, ctx: Ctx, hp: hs.HSParams, use_period: bool):
    """Valley split (same logic as hs.arce_hs) returning regions in seconds, unvalidated."""
    prep = ctx.prep
    T = prep.period if (use_period and prep.period) else hp.fallback_period_sec
    min_dist = max(hp.min_split_dist_sec, hp.period_frac * T)
    trigger = hp.trigger_factor * T
    n_idx = len(prep.sd)
    out = []
    for a0, a1 in activity:
        keep = [(a0, a1)]
        if a1 - a0 >= trigger:
            s = int(np.clip(round(a0 * prep.fs), 0, n_idx))
            e = int(np.clip(round(a1 * prep.fs), 0, n_idx))
            cuts = hs.split_valleys(prep.sd[s:e], prep.fs, min_dist, hp.depth_frac, hp.min_fragment_sec)
            if cuts:
                times = [a0] + [(s + c) / prep.fs for c in cuts] + [a1]
                keep = list(zip(times[:-1], times[1:]))
        out.extend(keep)
    return out


def arce_ha_rel(ctx, rp):
    return validate_rel(ctx.candidates, ctx, rp)


def arce_hs2(ctx, hp, rp, use_period=False):
    return validate_rel(split_regions(gate(ctx, rp), ctx, hp, use_period), ctx, rp)


# ------------------------- evaluation --------------------------------
def process_recording(job) -> dict:
    wav_str, hp_dict, rp_dict, use_period = job
    hp, rp = hs.HSParams(**hp_dict), RelParams(**rp_dict)
    wav = Path(wav_str)
    out = {"recording": None, "metrics": [], "segments": [], "error": None}
    try:
        audio, sr = base.preprocess(wav)
        refs = base.read_refs(wav.with_suffix(".txt"))
        if not refs:
            out["error"] = {"recording": wav.name, "error": "No readable reference annotation"}
            return out
        pid = base.patient_id(wav.name)
        timed = {}

        t0 = time.perf_counter()
        timed["ARCE_frozen"] = (base.arce_frozen(audio, sr)[0], time.perf_counter() - t0)

        t0 = time.perf_counter()
        ha, _ = base.arce_ha(audio, sr)
        timed["ARCE_HA_hybrid"] = (ha, time.perf_counter() - t0)

        t0 = time.perf_counter()
        prep_abs = hs.prepare(audio, sr, hp)
        gate_abs = hs.activity_regions(audio, sr)
        timed[ALG_HS_ABS] = (hs.arce_hs(audio, sr, gate_abs, prep_abs, hp, use_period=True),
                             time.perf_counter() - t0)

        t0 = time.perf_counter()
        ctx = build_ctx(audio, sr, hp)
        timed[ALG_HA_REL] = (arce_ha_rel(ctx, rp), time.perf_counter() - t0)
        timed[ALG_HS2] = (arce_hs2(ctx, hp, rp, use_period), time.perf_counter() - t0)

        t0 = time.perf_counter()
        timed["ARCE_valley_final"] = (base.arce_valley_final(audio, sr), time.perf_counter() - t0)
        t0 = time.perf_counter()
        timed["Fixed_window_reference"] = (base.fixed_windows(audio, sr), time.perf_counter() - t0)

        out["recording"] = {
            "recording": wav.name, "patient": pid, "split": hs.split_of(pid),
            "duration_sec": len(audio) / sr, "reference_cycles": len(refs),
            "crest_db": float(20 * np.log10((np.max(np.abs(audio)) + 1e-12)
                                            / (np.sqrt(np.mean(audio ** 2)) + 1e-12))),
            "candidate_regions": len(ctx.candidates),
            **{f"n_pred_{alg}": len(timed[alg][0]) for alg in ALGORITHMS},
        }
        for alg, (preds, runtime) in timed.items():
            merged, fragmented = hs.boundary_diagnostics(refs, preds)
            for thr in base.IOU_THRESHOLDS:
                out["metrics"].append({
                    "recording": wav.name, "patient": pid, "split": hs.split_of(pid),
                    "algorithm": alg, "IoU_threshold": thr,
                    "reference_cycles": len(refs), "predicted_segments": len(preds),
                    **base.score_intervals(refs, preds, thr), "runtime_sec": runtime,
                    "n_merged_preds": merged, "n_fragmented_refs": fragmented,
                })
            for i, (s, e) in enumerate(preds, 1):
                out["segments"].append({
                    "recording": wav.name, "algorithm": alg, "segment_id": i,
                    "start_sec": s, "end_sec": e, "duration_sec": e - s,
                })
    except Exception as exc:
        out["error"] = {"recording": wav.name, "error": repr(exc)}
    return out


# ------------------------------ sweep --------------------------------
SWEEP_GRID = {
    "min_snr_db": (2.0, 4.0, 6.0, 8.0),
    "depth_frac": (0.15, 0.25, 0.35),
    "min_fragment_sec": (0.6, 0.8, 1.0),
}


def run_sweep(wavs, out_dir: Path, hp0: hs.HSParams, rp0: RelParams, use_period: bool):
    """Grid search on DEV patients only; the test split is never touched."""
    dev = [w for w in wavs if hs.split_of(base.patient_id(w.name)) == "dev"]
    print(f"Sweep: caching {len(dev)} dev recordings ...", flush=True)
    cache = []
    for w in dev:
        try:
            audio, sr = base.preprocess(w)
            refs = base.read_refs(w.with_suffix(".txt"))
            if refs:
                cache.append((build_ctx(audio, sr, hp0), refs))
        except Exception as exc:
            print(f"  sweep skip {w.name}: {exc!r}")
    rows = []
    for combo in itertools.product(*SWEEP_GRID.values()):
        kv = dict(zip(SWEEP_GRID, combo))
        rp = replace(rp0, min_snr_db=kv["min_snr_db"])
        hp = replace(hp0, depth_frac=kv["depth_frac"], min_fragment_sec=kv["min_fragment_sec"])
        tot = {thr: np.zeros(3) for thr in base.IOU_THRESHOLDS}
        n_pred = n_ref = 0
        for ctx, refs in cache:
            preds = arce_hs2(ctx, hp, rp, use_period)
            n_pred += len(preds)
            n_ref += len(refs)
            for thr in base.IOU_THRESHOLDS:
                m = base.score_intervals(refs, preds, thr)
                tot[thr] += (m["TP"], m["FP"], m["FN"])
        f1 = {thr: float(2 * t[0] / (2 * t[0] + t[1] + t[2])) if t.sum() else 0.0 for thr, t in tot.items()}
        rows.append({**kv, **{f"micro_F1_IoU{thr}": v for thr, v in f1.items()},
                     "objective": float(np.mean(list(f1.values()))),
                     "pred_to_ref_ratio": n_pred / max(n_ref, 1)})
    sweep = pd.DataFrame(rows).sort_values("objective", ascending=False)
    sweep.to_csv(out_dir / "sweep_results_dev_only.csv", index=False)
    print("\nTop sweep settings (DEV patients only):")
    print(sweep.head(6).to_string(index=False))
    best = sweep.iloc[0]
    return (replace(hp0, depth_frac=float(best["depth_frac"]), min_fragment_sec=float(best["min_fragment_sec"])),
            replace(rp0, min_snr_db=float(best["min_snr_db"])))


# ------------------------------ main ---------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="ARCE-HS2 experiment")
    ap.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true", help="Tune min_snr_db / depth / fragment on DEV patients only.")
    ap.add_argument("--use-period", action="store_true", help="Use the autocorrelation period estimate in HS2.")
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.icbhi_dir.exists():
        raise FileNotFoundError(f"ICBHI directory not found: {args.icbhi_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted(p for p in args.icbhi_dir.rglob("*.wav") if p.is_file())
    if args.limit:
        wavs = wavs[: args.limit]
    if not wavs:
        raise RuntimeError(f"No .wav files found under {args.icbhi_dir}")

    hp, rp = hs.HSParams(), RelParams()
    print("=" * 76)
    print("LUNGBEAT-DLBEA: ARCE-HS2 (relative energy gate + valley split)")
    print(f"Recordings: {len(wavs)} | workers: {args.workers} | sweep: {args.sweep} | use_period: {args.use_period}")
    print(f"Frozen config: MIN_ENERGY={base.MIN_ENERGY:g} (replaced in HS2 by min_snr_db) "
          f"MIN_DURATION={base.MIN_DURATION:g}s MAX_DURATION={base.MAX_DURATION:g}s")
    print(f"Output: {args.output_dir}")
    print("=" * 76)

    if args.sweep:
        hp, rp = run_sweep(wavs, args.output_dir, hp, rp, args.use_period)
    print("\nParameters used:", json.dumps({"HSParams": asdict(hp), "RelParams": asdict(rp)}))

    (args.output_dir / "run_settings.json").write_text(json.dumps({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "hs_params": asdict(hp), "rel_params": asdict(rp), "use_period": args.use_period,
        "swept": args.sweep, "sweep_grid": SWEEP_GRID if args.sweep else None,
        "recordings": len(wavs), "split_rule": "md5(patient_id) % 2 -> dev/test",
        "frozen_min_energy_replaced": base.MIN_ENERGY,
    }, indent=2), encoding="utf-8")

    jobs = [(str(w), asdict(hp), asdict(rp), args.use_period) for w in wavs]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(base._with_progress(pool.map(process_recording, jobs, chunksize=4), len(jobs)))
    else:
        results = list(base._with_progress(map(process_recording, jobs), len(jobs)))

    rec_rows, metric_rows, seg_rows, err_rows = [], [], [], []
    for r in results:
        if r["error"]:
            err_rows.append(r["error"])
            print(f"ERROR {r['error']['recording']}: {r['error']['error']}")
        if r["recording"]:
            rec_rows.append(r["recording"])
            metric_rows.extend(r["metrics"])
            seg_rows.extend(r["segments"])

    out = args.output_dir
    rec_df, mdf = pd.DataFrame(rec_rows), pd.DataFrame(metric_rows)
    rec_df.to_csv(out / "per_recording_counts.csv", index=False)
    mdf.to_csv(out / "per_recording_metrics.csv", index=False)
    pd.DataFrame(seg_rows).to_csv(out / "predicted_segments.csv", index=False)
    pd.DataFrame(err_rows).to_csv(out / "processing_errors.csv", index=False)
    if mdf.empty:
        print("No results produced.")
        return

    subsets = {"all": mdf, "dev": mdf[mdf["split"] == "dev"], "test": mdf[mdf["split"] == "test"]}
    agg_parts, boot_parts = [], []
    for name, sub in subsets.items():
        if sub.empty:
            continue
        agg_parts.append(hs.aggregate(sub).assign(split=name))
        if args.n_boot > 0 and name in ("all", "test"):
            boot_parts.append(base.paired_patient_bootstrap(sub, args.n_boot, args.seed).assign(split=name))
    agg = pd.concat(agg_parts, ignore_index=True)
    agg.to_csv(out / "aggregate_metrics_by_split.csv", index=False)

    cols = ["algorithm", "IoU_threshold", "predicted_segments", "micro_precision", "micro_recall",
            "micro_F1", "pred_to_ref_ratio", "merged_pred_rate", "fragmented_ref_rate"]
    for name in ("test", "all"):
        part = agg[agg["split"] == name]
        if not part.empty:
            print(f"\nAGGREGATE ({name.upper()} split; report the TEST numbers)")
            print(part[cols].round(4).to_string(index=False))

    print("\nRecordings with ZERO predictions (the failure this version targets)")
    total_cycles = rec_df["reference_cycles"].sum()
    for alg in ALGORITHMS[:5]:
        z = rec_df[rec_df[f"n_pred_{alg}"] == 0]
        print(f"  {alg:<16} {len(z):>4} recordings ({100 * len(z) / len(rec_df):.1f}%), "
              f"{z['reference_cycles'].sum():>5} cycles ({100 * z['reference_cycles'].sum() / total_cycles:.1f}%)")

    if boot_parts:
        boot = pd.concat(boot_parts, ignore_index=True)
        boot.to_csv(out / "bootstrap_comparison.csv", index=False)
        print("\nPAIRED PATIENT-LEVEL BOOTSTRAP (delta micro-F1, A minus B)")
        print(boot.round(4).to_string(index=False))

    print(f"\nProcessing errors: {len(err_rows)} | outputs: {out}")
    print("ARCE-HS2 is experimental; claim improvement only if TEST-split metrics + CIs support it.")
    print("A permissive relative gate can admit noise-only activity: check precision, and validate")
    print("silence/noise rejection on manually labelled activity/silence clips.")
    print(f"Next: python diagnose_misses.py --segments {out / 'predicted_segments.csv'} "
          "--algorithms ARCE_HS ARCE_HS2")


if __name__ == "__main__":
    main()
