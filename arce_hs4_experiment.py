"""
ARCE-HS4 = ARCE-HS3 (sweep2 settings) + refinement (rhythm filter, split/merge, end snapping).

Put this file next to arce_hs3_experiment.py and hs4_refine.py. It patches the HS3 script
at runtime, so the HS3 file is not edited.

Usage
  python arce_hs4_experiment.py                      # run with default refine settings
  python arce_hs4_experiment.py --sweep4             # tune refine params on DEV only, then run
  python arce_hs4_experiment.py --noise-dir D:\\noise_clips   # false segs/min on noise clips
All HS3 flags (--workers, --n-boot, --limit, ...) still work.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import arce_ha_experiment as base
import arce_hs_experiment as hs
import arce_hs2_experiment as h2
import arce_hs3_experiment as h3
import hs4_refine as r4

ALG_HS4 = "ARCE_HS4"
ALGORITHMS = h3.ALGORITHMS + (ALG_HS4,)
PAIRS = (
    (ALG_HS4, h3.ALG_HS3),
    (ALG_HS4, "Fixed_window_reference"),
    (ALG_HS4, h3.ALG_HS2),
    (h3.ALG_HS3, "Fixed_window_reference"),
)


@dataclass(frozen=True)
class HS4Params(h3.HS3Params):
    # defaults = sweep2 winner (dev-selected)
    rescue_min_region_sec: float = 1.2
    ext_max_sec: float = 2.0
    ext_drop_db: float = 14.0
    # refinement
    do_rhythm: bool = True
    rhythm_tol: float = 0.35
    do_split_merge: bool = True
    split_ratio: float = 1.8
    do_snap: bool = True
    snap_win_sec: float = 0.5


# --------------------------------------------------------------- algorithm
def hs3_with_flags(ctx3, hp, rp, hp3, regs0=None):
    """Same as h3.arce_hs3 (rescue + extend) but also returns a rescued flag per region."""
    regs0 = regs0 if regs0 is not None else h2.arce_hs2(ctx3.base, hp, rp, False)
    tagged = [(r, False) for r in regs0]
    if hp3.rescue:
        tagged += [(r, True) for r in h3.rescue_regions(ctx3, regs0, hp, hp3)]
    tagged.sort(key=lambda t: t[0])
    regs = [t[0] for t in tagged]
    flags = [t[1] for t in tagged]
    if hp3.ext_max_sec > 0:
        regs = h3.extend_regions(ctx3, regs, hp3)   # preserves order
    return regs, flags


def refine_ctx(ctx3, regs, flags, p):
    """Run hs4_refine steps using HS3's own smoothed dB level as the envelope."""
    env = np.asarray(ctx3.lv_db, dtype=float)
    fs = 1.0 / ctx3.hop
    t0 = float(ctx3.base.centers[0])
    segs = [(s - t0, e - t0) for s, e in regs]
    period = r4.estimate_period(env, fs)
    if p.do_rhythm:
        segs = r4.rhythm_filter(segs, flags, period, p.rhythm_tol)
    if p.do_split_merge:
        segs = r4.split_merge(segs, env, fs, period, split_ratio=p.split_ratio)
    if p.do_snap:
        segs = r4.snap_ends(segs, env, fs, win_sec=p.snap_win_sec)
    return [(max(0.0, s + t0), min(ctx3.duration, e + t0)) for s, e in segs]


# ------------------------------------------------------------- per recording
def process_recording4(job) -> dict:
    wav_str, hp_d, rp_d, hp3_d = job
    hp, rp, hp3 = hs.HSParams(**hp_d), h2.RelParams(**rp_d), HS4Params(**hp3_d)
    wav = Path(wav_str)
    out = {"recording": None, "metrics": [], "segments": [], "pairs": [], "error": None}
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
        ctx3 = h3.build_ctx3(audio, sr, hp, hp3)
        t_ctx = time.perf_counter() - t0
        for name, ur, ue in ((h3.ALG_HS2, False, False), (h3.ALG_RESCUE, True, False),
                             (h3.ALG_EXTEND, False, True), (h3.ALG_HS3, True, True)):
            t1 = time.perf_counter()
            preds = h3.arce_hs3(ctx3, hp, rp, hp3, use_rescue=ur, use_extend=ue)
            timed[name] = (preds, t_ctx + time.perf_counter() - t1)

        t1 = time.perf_counter()
        regs, flags = hs3_with_flags(ctx3, hp, rp, hp3)
        timed[ALG_HS4] = (refine_ctx(ctx3, regs, flags, hp3), t_ctx + time.perf_counter() - t1)

        t0 = time.perf_counter()
        timed["ARCE_valley_final"] = (base.arce_valley_final(audio, sr), time.perf_counter() - t0)
        t0 = time.perf_counter()
        timed["Fixed_window_reference"] = (base.fixed_windows(audio, sr), time.perf_counter() - t0)

        out["recording"] = {
            "recording": wav.name, "patient": pid, "split": hs.split_of(pid),
            "duration_sec": len(audio) / sr, "reference_cycles": len(refs),
            "relaxed_candidates": len(ctx3.relaxed),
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
            for ri, pi, v in h3.matched_pairs(refs, preds, 0.30):
                out["pairs"].append({
                    "recording": wav.name, "split": hs.split_of(pid), "algorithm": alg, "IoU": v,
                    "start_err": preds[pi][0] - refs[ri][0], "end_err": preds[pi][1] - refs[ri][1],
                })
            for i, (s, e) in enumerate(preds, 1):
                out["segments"].append({
                    "recording": wav.name, "algorithm": alg, "segment_id": i,
                    "start_sec": s, "end_sec": e, "duration_sec": e - s,
                })
    except Exception as exc:
        out["error"] = {"recording": wav.name, "error": repr(exc)}
    return out


# --------------------------------------------------------- DEV-only sweep
def run_sweep4(wavs, out_dir: Path, hp, rp, hp3_0: HS4Params) -> HS4Params:
    """Tune refine params on DEV patients only. Row 'all off' = plain HS3 for reference."""
    dev = [w for w in wavs if hs.split_of(base.patient_id(w.name)) == "dev"]
    print(f"Sweep4: caching {len(dev)} dev recordings ...", flush=True)
    cache = []
    for w in dev:
        try:
            audio, sr = base.preprocess(w)
            refs = base.read_refs(w.with_suffix(".txt"))
            if refs:
                ctx3 = h3.build_ctx3(audio, sr, hp, hp3_0)
                regs, flags = hs3_with_flags(ctx3, hp, rp, hp3_0)
                cache.append((ctx3, refs, regs, flags))
        except Exception as exc:
            print(f"  sweep4 skip {w.name}: {exc!r}")

    combos = set()
    for snap, win, rh, tol, sm, ratio in itertools.product(
            (False, True), (0.3, 0.5, 0.8), (False, True), (0.25, 0.4),
            (False, True), (1.6, 1.8, 2.2)):
        combos.add(replace(
            hp3_0, do_snap=snap, snap_win_sec=win if snap else 0.5,
            do_rhythm=rh, rhythm_tol=tol if rh else 0.35,
            do_split_merge=sm, split_ratio=ratio if sm else 1.8))
    combos = sorted(combos, key=lambda c: (c.do_snap, c.do_rhythm, c.do_split_merge,
                                           c.snap_win_sec, c.rhythm_tol, c.split_ratio))
    print(f"Sweep4: {len(combos)} settings x {len(cache)} recordings", flush=True)

    rows = []
    for c in combos:
        tot = {t: np.zeros(3) for t in base.IOU_THRESHOLDS}
        n_pred = n_ref = within1 = 0
        for ctx3, refs, regs, flags in cache:
            preds = refine_ctx(ctx3, regs, flags, c)
            n_pred += len(preds)
            n_ref += len(refs)
            within1 += int(abs(len(preds) - len(refs)) <= 1)
            for t in base.IOU_THRESHOLDS:
                m = base.score_intervals(refs, preds, t)
                tot[t] += (m["TP"], m["FP"], m["FN"])
        f1 = {t: float(2 * v[0] / (2 * v[0] + v[1] + v[2])) if v.sum() else 0.0 for t, v in tot.items()}
        rows.append({"do_snap": c.do_snap, "snap_win_sec": c.snap_win_sec,
                     "do_rhythm": c.do_rhythm, "rhythm_tol": c.rhythm_tol,
                     "do_split_merge": c.do_split_merge, "split_ratio": c.split_ratio,
                     **{f"micro_F1_IoU{t}": v for t, v in f1.items()},
                     "objective": float(np.mean(list(f1.values()))),
                     "segs_per_cycle": n_pred / max(n_ref, 1),
                     "within_1_cycle_%": 100 * within1 / max(len(cache), 1)})
    sw = pd.DataFrame(rows).sort_values("objective", ascending=False)
    sw.to_csv(out_dir / "sweep4_results_dev_only.csv", index=False)
    print("\nTop refine settings (DEV only):")
    print(sw.head(8).round(4).to_string(index=False))
    off = sw[(~sw.do_snap) & (~sw.do_rhythm) & (~sw.do_split_merge)]
    if not off.empty:
        print("\nAll refinement OFF (= plain HS3) on dev:", round(float(off['objective'].iloc[0]), 4))
    b = sw.iloc[0]
    best = replace(hp3_0, do_snap=bool(b.do_snap), snap_win_sec=float(b.snap_win_sec),
                   do_rhythm=bool(b.do_rhythm), rhythm_tol=float(b.rhythm_tol),
                   do_split_merge=bool(b.do_split_merge), split_ratio=float(b.split_ratio))
    if not (best.do_snap or best.do_rhythm or best.do_split_merge):
        print("NOTE: dev sweep rejected all refinement steps, so HS4 will equal HS3.")
    return best


# -------------------------------------------------------- noise validation
def noise_validation(noise_dir: Path, out_dir: Path, hp, rp, hp3):
    """False segments per minute on clips that contain NO breathing."""
    rows = []
    for w in sorted(noise_dir.rglob("*.wav")):
        try:
            audio, sr = base.preprocess(w)
            dur = len(audio) / sr
            ctx3 = h3.build_ctx3(audio, sr, hp, hp3)
            regs0 = h2.arce_hs2(ctx3.base, hp, rp, False)
            regs3, flags = hs3_with_flags(ctx3, hp, rp, hp3, regs0=regs0)
            preds = {h3.ALG_HS2: regs0, h3.ALG_HS3: regs3,
                     ALG_HS4: refine_ctx(ctx3, regs3, flags, hp3),
                     "Fixed_window_reference": base.fixed_windows(audio, sr)}
            for alg, p in preds.items():
                rows.append({"clip": w.name, "algorithm": alg, "duration_sec": dur, "n_segments": len(p)})
        except Exception as exc:
            print(f"  noise skip {w.name}: {exc!r}")
    if not rows:
        print("Noise validation: no clips processed.")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "noise_validation_per_clip.csv", index=False)
    g = df.groupby("algorithm").agg(n_segments=("n_segments", "sum"), total_sec=("duration_sec", "sum"))
    g["false_segs_per_min"] = 60 * g["n_segments"] / g["total_sec"]
    g.to_csv(out_dir / "noise_validation_summary.csv")
    print("\nNOISE-ONLY CLIPS: false segments per minute (lower is better; fixed window is a ceiling by design)")
    print(g.round(3).to_string())


# -------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--sweep4", action="store_true")
    ap.add_argument("--noise-dir", type=Path, default=None)
    mine, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    # patch the HS3 script so its main() runs the HS4 pipeline
    h3.OUTPUT_DIR = base.OUTPUT_DIR.parent / "ARCE_HS4_refine"
    h3.ALGORITHMS = ALGORITHMS
    base.BOOTSTRAP_PAIRS = PAIRS
    h3.process_recording = process_recording4

    chosen = HS4Params()
    if mine.sweep4 or mine.noise_dir:
        a, _ = argparse.ArgumentParser(add_help=False), None
        a.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
        a.add_argument("--output-dir", type=Path, default=h3.OUTPUT_DIR)
        a.add_argument("--min-snr-db", type=float, default=6.0)
        known, _ = a.parse_known_args(rest)
        known.output_dir.mkdir(parents=True, exist_ok=True)
        hp, rp = hs.HSParams(), h2.RelParams(min_snr_db=known.min_snr_db)
        if mine.sweep4:
            wavs = sorted(p for p in known.icbhi_dir.rglob("*.wav") if p.is_file())
            chosen = run_sweep4(wavs, known.output_dir, hp, rp, chosen)
        if mine.noise_dir:
            noise_validation(mine.noise_dir, known.output_dir, hp, rp, chosen)

    h3.HS3Params = lambda: chosen     # h3.main() calls HS3Params() with no arguments
    h3.main()
