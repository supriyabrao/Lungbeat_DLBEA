"""
LungBeat-DLBEA: ARCE-HS3 (HS2 + gap rescue + boundary extension)
================================================================

Where HS2 stands (test split, default settings)
-----------------------------------------------
- Beats the frozen baseline clearly (F1 +0.115 at IoU 0.3, +0.069 at IoU 0.5).
- Beats fixed-window segmentation at IoU 0.3 (borderline on test, clear on all
  patients) but still LOSES at IoU 0.5 (0.249 vs 0.399).
- Why: at IoU 0.5 a 2 s window tiled across the whole recording matches most
  cycles by sheer coverage (recall 0.79), whereas HS2 finds ~half the cycles
  (recall 0.22 at IoU 0.5) and its boundaries are loose (precision 0.62 at
  IoU 0.3 drops to 0.29 at IoU 0.5).

Two weaknesses, two additions (each can be switched off and is ablated)
-----------------------------------------------------------------------
1. GAP RESCUE (targets missed cycles inside recordings that otherwise work).
   After HS2, look only inside the gaps between detected regions and re-run
   the ARCE-HA hysteresis with RELAXED thresholds. A rescued region must still
   pass a relative level test (rescue_snr_db above the noise floor), the valley
   split and the duration limits, and it must stay rescue_guard_sec away from
   existing regions so it cannot become a fragment of a cycle that was found.
2. BOUNDARY EXTENSION (targets under-covered cycles and loose boundaries).
   Each region grows outward, frame by frame, while the smoothed level stays
   above max(ext_floor_db, region_peak - ext_drop_db), by at most ext_max_sec,
   never past half the gap to its neighbour, and never beyond the frozen max
   duration. Detected regions typically cover only the loudest part of a cycle.

The sweep (dev patients only) may choose rescue OFF or ext_max_sec = 0; if it
does, HS3 simply equals HS2 and that is a legitimate finding.

Extra metrics, because F1 alone rewards tiling
----------------------------------------------
- count error per recording (|predicted segments - reference cycles|) and the
  share of recordings within +/-1 cycle: what matters if segments are counted
  (e.g. breathing rate);
- boundary error of matched cycles (median absolute and signed start/end
  error at IoU 0.3);
- segments per reference cycle.
These are reported IN ADDITION to F1, not instead of it. F1 at IoU 0.5 may
still favour tiling; the scorecard shows both views side by side.

Cautions
--------
- Do not claim it beats fixed windows unless TEST-split numbers and bootstrap
  intervals say so, per metric and per IoU threshold.
- Relaxed thresholds can admit noise-only activity. Cycle metrics cannot show
  this (ICBHI is almost all breathing); use labelled noise clips.
- Keep this file with arce_ha_experiment.py, arce_hs_experiment.py and
  arce_hs2_experiment.py. Results go to a new folder.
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
import arce_hs2_experiment as h2

OUTPUT_DIR = base.OUTPUT_DIR.parent / "ARCE_HS3_rescue_extend"

ALG_HS2 = "ARCE_HS2"
ALG_RESCUE = "ARCE_HS3_rescue"
ALG_EXTEND = "ARCE_HS3_extend"
ALG_HS3 = "ARCE_HS3"
ALGORITHMS = (
    "ARCE_frozen", ALG_HS2, ALG_RESCUE, ALG_EXTEND, ALG_HS3,
    "ARCE_valley_final", "Fixed_window_reference",
)
PAIRS = (
    (ALG_HS3, "Fixed_window_reference"),
    (ALG_HS3, ALG_HS2),
    (ALG_HS3, "ARCE_frozen"),
    (ALG_RESCUE, ALG_HS2),   # effect of rescue alone
    (ALG_EXTEND, ALG_HS2),   # effect of extension alone
    (ALG_HS3, ALG_RESCUE),
    (ALG_HS3, ALG_EXTEND),
    (ALG_HS3, "ARCE_valley_final"),
)
base.BOOTSTRAP_PAIRS = PAIRS


@dataclass(frozen=True)
class HS3Params:
    # gap rescue
    rescue: bool = True
    rescue_high_mult: float = 2.5     # relaxed seed threshold (frozen HA uses 4.0)
    rescue_low_mult: float = 1.25     # relaxed continuation threshold (frozen HA uses 2.0)
    rescue_snr_db: float = 3.0        # level a rescued region must reach above the floor
    rescue_min_gap_sec: float = 1.0   # only search gaps at least this long (after guard)
    rescue_guard_sec: float = 0.3     # keep rescued regions this far from existing ones
    rescue_min_region_sec: float = 0.8  # rescued regions shorter than this are dropped (blips)
    # boundary extension
    ext_max_sec: float = 0.5
    ext_floor_db: float = 2.0
    ext_drop_db: float = 8.0
    ext_end_extra_sec: float = 0.0    # extra extension allowed on the END side only
    smooth_sec: float = 0.3


@dataclass
class Ctx3:
    base: h2.Ctx
    relaxed: list           # relaxed ARCE-HA candidate regions (seconds)
    lv_db: np.ndarray       # smoothed frame level in dB above the noise floor
    hop: float
    duration: float


# ------------------------- algorithm ---------------------------------
def floor_sigma(x):
    """Same robust floor/sigma as base.robust_floor_threshold, returned separately."""
    x = np.asarray(x, dtype=np.float64)
    q0 = float(np.quantile(x, base.NOISE_QUANTILE))
    cut = float(np.quantile(x, base.NOISE_POOL_MAX_QUANTILE))
    pool = x[x <= cut]
    if pool.size < 8:
        pool = x
    med = float(np.median(pool))
    mad = float(np.median(np.abs(pool - med)))
    sigma = max(1.4826 * mad, np.finfo(float).eps * max(1.0, abs(med)))
    return min(q0, med), sigma


def build_ctx3(audio, sr, hp: hs.HSParams, hp3: HS3Params) -> Ctx3:
    c = h2.build_ctx(audio, sr, hp)
    starts, env, rms, flux, frame, _ = base.frame_features(audio, sr)

    def thr(x):
        f, s = floor_sigma(x)
        return f + hp3.rescue_low_mult * s, f + hp3.rescue_high_mult * s

    env_low, env_high = thr(env)
    rms_low, rms_high = thr(rms)
    _, flux_high = thr(flux)
    seed = (env >= env_high) | (rms >= rms_high)
    cont = ((env >= env_low) | (rms >= rms_low)
            | ((flux >= flux_high) & ((env >= env_low * 0.8) | (rms >= rms_low * 0.8))))
    mask = base.hysteresis_mask(seed, cont)
    n = len(audio)
    regs = [(int(starts[a]), min(n, int(starts[b - 1]) + frame)) for a, b in base.regions_from_mask(mask)]
    merged = base.merge_regions(base.merge_regions(regs, sr, base.SHORT_HOLE_CLOSE_SEC), sr, base.MERGE_GAP_SEC)

    hop = float(np.median(np.diff(c.centers))) if len(c.centers) > 1 else base.HOP_SEC
    k = max(1, int(round(hp3.smooth_sec / hop)))
    smooth = np.convolve(c.rms, np.ones(k) / k, mode="same")
    lv = 20 * np.log10((smooth + 1e-12) / (c.floor + 1e-12))
    return Ctx3(base=c, relaxed=[(a / sr, b / sr) for a, b in merged if b > a],
                lv_db=lv, hop=hop, duration=n / sr)


def gaps_of(regions, duration, min_gap, guard):
    """Gaps between regions, shrunk by `guard` next to existing regions."""
    pts = sorted(regions)
    gaps, prev, first = [], 0.0, True
    for a, b in pts:
        g0 = prev if first else prev + guard
        g1 = a - guard
        if g1 - g0 >= min_gap:
            gaps.append((g0, g1))
        prev, first = max(prev, b), False
    g0 = prev if first else prev + guard
    if duration - g0 >= min_gap:
        gaps.append((g0, duration))
    return gaps


def rescue_regions(ctx3: Ctx3, regions, hp: hs.HSParams, hp3: HS3Params):
    gaps = gaps_of(regions, ctx3.duration, hp3.rescue_min_gap_sec, hp3.rescue_guard_sec)
    if not gaps:
        return []
    rp = h2.RelParams(min_snr_db=hp3.rescue_snr_db,
                      min_region_sec=max(base.MIN_DURATION, hp3.rescue_min_region_sec))
    pieces = []
    for a, b in ctx3.relaxed:
        for g0, g1 in gaps:
            s, e = max(a, g0), min(b, g1)
            if e - s > 0:
                pieces.append((s, e))
    pieces = [(s, e) for s, e in pieces
              if e - s >= rp.min_region_sec and h2.level_db(ctx3.base, s, e) >= rp.min_snr_db]
    return h2.validate_rel(h2.split_regions(pieces, ctx3.base, hp, False), ctx3.base, rp)


def extend_regions(ctx3: Ctx3, regions, hp3: HS3Params):
    regs = sorted(regions)
    c, lv = ctx3.base.centers, ctx3.lv_db
    out = []
    for i, (t0, t1) in enumerate(regs):
        i0 = int(np.searchsorted(c, t0))
        i1 = int(np.searchsorted(c, t1, side="right"))
        inside = lv[i0:i1]
        peak = float(inside.max()) if inside.size else hp3.ext_floor_db
        thr = max(hp3.ext_floor_db, peak - hp3.ext_drop_db)

        left_lim = t0 - hp3.ext_max_sec
        if i > 0:
            left_lim = max(left_lim, t0 - (t0 - regs[i - 1][1]) / 2)
        else:
            left_lim = max(left_lim, 0.0)
        right_lim = t1 + hp3.ext_max_sec + hp3.ext_end_extra_sec
        if i + 1 < len(regs):
            right_lim = min(right_lim, t1 + (regs[i + 1][0] - t1) / 2)
        else:
            right_lim = min(right_lim, ctx3.duration)

        nt0, j = t0, i0 - 1
        while j >= 0 and c[j] >= left_lim and lv[j] >= thr:
            nt0, j = float(c[j]), j - 1
        nt1, j = t1, i1
        while j < len(c) and c[j] <= right_lim and lv[j] >= thr:
            nt1, j = float(c[j]), j + 1
        out.append((nt0, nt1) if nt1 - nt0 <= base.MAX_DURATION else (t0, t1))
    return out


def arce_hs3(ctx3, hp, rp, hp3, use_rescue=True, use_extend=True, regs0=None):
    regs = regs0 if regs0 is not None else h2.arce_hs2(ctx3.base, hp, rp, False)
    if use_rescue and hp3.rescue:
        regs = sorted(regs + rescue_regions(ctx3, regs, hp, hp3))
    if use_extend and hp3.ext_max_sec > 0:
        regs = extend_regions(ctx3, regs, hp3)
    return regs


# ------------------------- evaluation --------------------------------
def matched_pairs(refs, preds, thr):
    cand = []
    for ri, r in enumerate(refs):
        for pi, p in enumerate(preds):
            v = base.interval_iou(r, p)
            if v >= thr:
                cand.append((v, ri, pi))
    cand.sort(key=lambda x: (-x[0], x[1], x[2]))
    ur, up, out = set(), set(), []
    for v, ri, pi in cand:
        if ri not in ur and pi not in up:
            ur.add(ri)
            up.add(pi)
            out.append((ri, pi, v))
    return out


def process_recording(job) -> dict:
    wav_str, hp_d, rp_d, hp3_d = job
    hp, rp, hp3 = hs.HSParams(**hp_d), h2.RelParams(**rp_d), HS3Params(**hp3_d)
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
        ctx3 = build_ctx3(audio, sr, hp, hp3)
        t_ctx = time.perf_counter() - t0
        for name, ur, ue in ((ALG_HS2, False, False), (ALG_RESCUE, True, False),
                             (ALG_EXTEND, False, True), (ALG_HS3, True, True)):
            t1 = time.perf_counter()
            preds = arce_hs3(ctx3, hp, rp, hp3, use_rescue=ur, use_extend=ue)
            timed[name] = (preds, t_ctx + time.perf_counter() - t1)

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
            for ri, pi, v in matched_pairs(refs, preds, 0.30):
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


def scorecard(agg, rec_df, pairs_df, split):
    """One row per algorithm combining F1, count and boundary views for one split."""
    a = agg[agg["split"] == split]
    r = rec_df if split == "all" else rec_df[rec_df["split"] == split]
    p = pairs_df if split == "all" else pairs_df[pairs_df["split"] == split]
    rows = []
    for alg in ALGORITHMS:
        a3 = a[(a["algorithm"] == alg) & (a["IoU_threshold"] == 0.3)]
        a5 = a[(a["algorithm"] == alg) & (a["IoU_threshold"] == 0.5)]
        if a3.empty or a5.empty:
            continue
        diff = (r[f"n_pred_{alg}"] - r["reference_cycles"]).abs()
        pp = p[p["algorithm"] == alg]
        rows.append({
            "algorithm": alg,
            "F1@0.3": a3["micro_F1"].iloc[0], "F1@0.5": a5["micro_F1"].iloc[0],
            "prec@0.5": a5["micro_precision"].iloc[0], "recall@0.5": a5["micro_recall"].iloc[0],
            "segs_per_cycle": a3["pred_to_ref_ratio"].iloc[0],
            "count_MAE": diff.mean(), "within_1_cycle_%": 100 * (diff <= 1).mean(),
            "med|start_err|s": pp["start_err"].abs().median() if len(pp) else np.nan,
            "med|end_err|s": pp["end_err"].abs().median() if len(pp) else np.nan,
        })
    return pd.DataFrame(rows)


# ------------------------------ sweep --------------------------------
# The first sweep picked the LARGEST extension values on offer (ext_max 1.0, ext_drop 10),
# so the grid is widened to bracket the optimum. 'Off' options stay in the grid on purpose.
RESCUE_SNR_OPTIONS = (3.0, 4.5)
RESCUE_MIN_REGION_OPTIONS = (0.8, 1.2, 1.6)   # drops short rescued blips (over-count control)
EXT_MAX_OPTIONS = (0.0, 1.0, 1.5, 2.0)
EXT_DROP_OPTIONS = (10.0, 14.0)
EXT_END_EXTRA_OPTIONS = (0.0, 0.5)


def run_sweep(wavs, out_dir: Path, hp, rp, hp3_0: HS3Params, max_seg_ratio):
    """
    Tune on DEV patients only. Selection rule, declared before looking at results:
    best mean F1 (IoU 0.3 and 0.5) among settings whose dev segments-per-cycle is
    <= max_seg_ratio (so over-counting is controlled); if none qualify, best overall.
    """
    dev = [w for w in wavs if hs.split_of(base.patient_id(w.name)) == "dev"]
    print(f"Sweep: caching {len(dev)} dev recordings ...", flush=True)
    cache = []
    for w in dev:
        try:
            audio, sr = base.preprocess(w)
            refs = base.read_refs(w.with_suffix(".txt"))
            if refs:
                ctx3 = build_ctx3(audio, sr, hp, hp3_0)
                cache.append((ctx3, refs, h2.arce_hs2(ctx3.base, hp, rp, False)))
        except Exception as exc:
            print(f"  sweep skip {w.name}: {exc!r}")

    combos = []
    for ext_max in EXT_MAX_OPTIONS:
        ext_opts = [(10.0, 0.0)] if ext_max == 0.0 else list(itertools.product(EXT_DROP_OPTIONS, EXT_END_EXTRA_OPTIONS))
        for ext_drop, end_extra in ext_opts:
            combos.append((False, hp3_0.rescue_snr_db, hp3_0.rescue_min_region_sec, ext_max, ext_drop, end_extra))
            for rs, rmin in itertools.product(RESCUE_SNR_OPTIONS, RESCUE_MIN_REGION_OPTIONS):
                combos.append((True, rs, rmin, ext_max, ext_drop, end_extra))
    print(f"Sweep: {len(combos)} settings x {len(cache)} recordings", flush=True)

    rows = []
    for res_on, rs, rmin, ext_max, ext_drop, end_extra in combos:
        hp3 = replace(hp3_0, rescue=res_on, rescue_snr_db=rs, rescue_min_region_sec=rmin,
                      ext_max_sec=ext_max, ext_drop_db=ext_drop, ext_end_extra_sec=end_extra)
        tot = {thr: np.zeros(3) for thr in base.IOU_THRESHOLDS}
        n_pred = n_ref = within1 = 0
        for ctx3, refs, regs0 in cache:
            preds = arce_hs3(ctx3, hp, rp, hp3, True, True, regs0=regs0)
            n_pred += len(preds)
            n_ref += len(refs)
            within1 += int(abs(len(preds) - len(refs)) <= 1)
            for thr in base.IOU_THRESHOLDS:
                m = base.score_intervals(refs, preds, thr)
                tot[thr] += (m["TP"], m["FP"], m["FN"])
        f1 = {thr: float(2 * t[0] / (2 * t[0] + t[1] + t[2])) if t.sum() else 0.0 for thr, t in tot.items()}
        rows.append({"rescue": res_on, "rescue_snr_db": rs if res_on else np.nan,
                     "rescue_min_region_sec": rmin if res_on else np.nan,
                     "ext_max_sec": ext_max, "ext_drop_db": ext_drop if ext_max else np.nan,
                     "ext_end_extra_sec": end_extra if ext_max else np.nan,
                     **{f"micro_F1_IoU{thr}": v for thr, v in f1.items()},
                     "objective": float(np.mean(list(f1.values()))),
                     "segs_per_cycle": n_pred / max(n_ref, 1),
                     "within_1_cycle_%": 100 * within1 / max(len(cache), 1)})
    sweep = pd.DataFrame(rows).sort_values("objective", ascending=False)
    sweep.to_csv(out_dir / "sweep_results_dev_only.csv", index=False)
    ok = sweep[sweep["segs_per_cycle"] <= max_seg_ratio] if max_seg_ratio else sweep
    note = ""
    if ok.empty:
        ok, note = sweep, f"NOTE: no setting had dev segs_per_cycle <= {max_seg_ratio}; using best overall."
    print(f"\nTop settings overall (DEV patients only):")
    print(sweep.head(6).round(4).to_string(index=False))
    print(f"\nTop settings with dev segs_per_cycle <= {max_seg_ratio} (selection pool):")
    print(ok.head(6).round(4).to_string(index=False))
    if note:
        print(note)
    b = ok.iloc[0]
    best = replace(hp3_0, rescue=bool(b["rescue"]),
                   rescue_snr_db=float(b["rescue_snr_db"]) if b["rescue"] else hp3_0.rescue_snr_db,
                   rescue_min_region_sec=float(b["rescue_min_region_sec"]) if b["rescue"] else hp3_0.rescue_min_region_sec,
                   ext_max_sec=float(b["ext_max_sec"]),
                   ext_drop_db=float(b["ext_drop_db"]) if b["ext_max_sec"] else hp3_0.ext_drop_db,
                   ext_end_extra_sec=float(b["ext_end_extra_sec"]) if b["ext_max_sec"] else 0.0)
    if not best.rescue and best.ext_max_sec == 0.0:
        print("\nNOTE: the sweep rejected BOTH additions on dev patients, so HS3 will equal HS2.")
    return best


# ------------------------------ main ---------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="ARCE-HS3 experiment")
    ap.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-snr-db", type=float, default=6.0, help="HS2 relative gate (kept at the conservative 6 dB).")
    ap.add_argument("--sweep", action="store_true", help="Tune rescue/extension on DEV patients only.")
    ap.add_argument("--max-seg-ratio", type=float, default=1.05,
                    help="Selection rule: max dev segments-per-cycle (0 disables the limit).")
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

    hp, rp, hp3 = hs.HSParams(), h2.RelParams(min_snr_db=args.min_snr_db), HS3Params()
    print("=" * 76)
    print("LUNGBEAT-DLBEA: ARCE-HS3 (HS2 + gap rescue + boundary extension)")
    print(f"Recordings: {len(wavs)} | workers: {args.workers} | sweep: {args.sweep} | HS2 min_snr_db: {args.min_snr_db}")
    print(f"Output: {args.output_dir}")
    print("=" * 76)
    if args.sweep:
        hp3 = run_sweep(wavs, args.output_dir, hp, rp, hp3, args.max_seg_ratio or None)
    print("\nParameters used:", json.dumps({"HSParams": asdict(hp), "RelParams": asdict(rp), "HS3Params": asdict(hp3)}))

    (args.output_dir / "run_settings.json").write_text(json.dumps({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "hs_params": asdict(hp), "rel_params": asdict(rp), "hs3_params": asdict(hp3),
        "swept": args.sweep, "recordings": len(wavs), "split_rule": "md5(patient_id) % 2 -> dev/test",
    }, indent=2), encoding="utf-8")

    jobs = [(str(w), asdict(hp), asdict(rp), asdict(hp3)) for w in wavs]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(base._with_progress(pool.map(process_recording, jobs, chunksize=4), len(jobs)))
    else:
        results = list(base._with_progress(map(process_recording, jobs), len(jobs)))

    rec_rows, metric_rows, seg_rows, pair_rows, err_rows = [], [], [], [], []
    for r in results:
        if r["error"]:
            err_rows.append(r["error"])
            print(f"ERROR {r['error']['recording']}: {r['error']['error']}")
        if r["recording"]:
            rec_rows.append(r["recording"])
            metric_rows.extend(r["metrics"])
            seg_rows.extend(r["segments"])
            pair_rows.extend(r["pairs"])

    out = args.output_dir
    rec_df, mdf, pairs_df = pd.DataFrame(rec_rows), pd.DataFrame(metric_rows), pd.DataFrame(pair_rows)
    rec_df.to_csv(out / "per_recording_counts.csv", index=False)
    mdf.to_csv(out / "per_recording_metrics.csv", index=False)
    pairs_df.to_csv(out / "matched_pairs_iou0.3.csv", index=False)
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

    for name in ("test", "all"):
        if name in set(agg["split"]):
            sc = scorecard(agg, rec_df, pairs_df, name)
            sc.to_csv(out / f"scorecard_{name}.csv", index=False)
            print(f"\nSCORECARD ({name.upper()} split; report TEST). "
                  "count_MAE and boundary errors are extra views; F1 favours tiling.")
            print(sc.round(3).to_string(index=False))

    if boot_parts:
        boot = pd.concat(boot_parts, ignore_index=True)
        boot.to_csv(out / "bootstrap_comparison.csv", index=False)
        print("\nPAIRED PATIENT-LEVEL BOOTSTRAP (delta micro-F1, A minus B)")
        print(boot.round(4).to_string(index=False))

    print(f"\nProcessing errors: {len(err_rows)} | outputs: {out}")
    print("Claim an improvement only where TEST-split numbers AND intervals support it, metric by metric.")
    print("Rescue/extension can admit noise-only activity: validate with labelled noise clips.")


if __name__ == "__main__":
    main()