"""
arce_hs_final.py - FINAL evaluation of ARCE-HS-final against tuned fixed segmentation.

Protocol (one procedure for every method, no TEST set is reused)
  * Patient-grouped K-fold cross-validation over ALL patients (default 5 folds, md5-based, deterministic).
  * For each fold, every tunable method is tuned ONLY on the other folds with the same objective
    (mean micro-F1 at the IoU thresholds) and the same constraint (segments per cycle <= --max-seg-ratio):
        - ARCE-HS-final : coordinate search over the onset-chain parameters, then the rhythm/coverage gates
                          chosen under a noise constraint (max over noise types <= --max-noise-rate false
                          segments/min on TRAINING-fold noise clips).
        - Fixed windows : window/hop grid (constrained and free variants) and a period-matched variant.
  * The held-out fold is then scored once. Out-of-fold predictions are pooled over all patients and compared
    with a paired patient-level bootstrap.
  * Reference methods with fixed settings (HS2, HS3 = sweep2 settings, HS5 = earlier dev-selected settings).
    Their settings came from the old dev split, which overlaps these folds: that can only favour THEM.
  * Noise: false segments/min on phase-randomised real recordings, synthetic white/pink/brown noise and
    optional real noise clips (--noise-dir), always scored with parameters tuned on the OTHER folds.

Method: see hs_final_core.py (Ellis-style dynamic programming over detected onsets with a breathing-period
prior, gap filling, break handling, and rhythm/coverage gates).

Usage (keep with arce_*_experiment.py, arce_fair_eval.py, arce_hs5_experiment.py, hs_final_core.py)
  python arce_hs_final.py --limit 60 --folds 3                      # smoke test
  python arce_hs_final.py --workers 4 | Tee-Object -FilePath final_report.txt
  python arce_hs_final.py --workers 4 --noise-dir D:\\noise_clips
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import arce_ha_experiment as base
import arce_hs_experiment as hs
import arce_hs2_experiment as h2
import arce_hs3_experiment as h3
import arce_fair_eval as fe
import arce_hs5_experiment as h5
import hs_final_core_improved as core

P3 = fe.FairParams()                     # HS3 with the sweep2 settings
HS5_FIXED = SimpleNamespace(anchor_min=1, use_full_active=True, gap_fill=2.5, period_mode="fixed3",
                            period_scale=1.0, edge_snap_sec=2.0, snap_win=0.0)

A_HS2, A_HS3, A_HS5, A_FINAL = "ARCE_HS2", "ARCE_HS3", "ARCE_HS5", "ARCE_HS_final"
FW_C, FW_F, FW_P = fe.FW_C, fe.FW_F, fe.FW_P
ALGS = (A_HS2, A_HS3, A_HS5, FW_C, FW_F, FW_P, A_FINAL)
COMPARE = ((A_FINAL, FW_C), (A_FINAL, FW_F), (A_FINAL, FW_P), (A_FINAL, A_HS5), (A_FINAL, A_HS3),
           (A_FINAL, A_HS2))

OPTIONS_A = {
    "period_mode": ["fixed3", "acf"], "period_scale": [0.8, 0.9, 1.0, 1.1, 1.2],
    "cand_mode": ["rescue", "full"], "lam": [0.5, 1.0, 2.0, 4.0], "miss_pen": [0.2, 0.5, 1.0],
    "brk": [0.5, 1.0, 2.0], "sigma": [0.25, 0.35, 0.5], "edge_snap_sec": [0.0, 1.0, 2.0],
    "end_blend": [1.0, 0.7, 0.4], "tail_frac": [0.0, 0.6, 0.8, 1.0],
}
GATE_GRID = [(a, g, c) for a in (1, 2) for g in (0.0, 0.1, 0.15, 0.2, 0.3, 0.4) for c in (0.0, 0.1, 0.2)]
FIXED_WINS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
FIXED_HOP_RATIOS = (0.5, 0.75, 1.0)
PM_SCALES = (0.6, 0.8, 1.0, 1.2, 1.4)


# -------------------------------------------------------------- helpers
def fold_of(key, k):
    return int(hashlib.md5(("cv|" + str(key)).encode()).hexdigest(), 16) % k


def f1_from(tp, fp, fn):
    d = 2 * tp + fp + fn
    return float(2 * tp / d) if d > 0 else 0.0


def make_recs(ctx3, hp, rp):
    strict = h2.arce_hs2(ctx3.base, hp, rp, False)
    full = h3.arce_hs3(ctx3, hp, rp, P3, True, True, regs0=strict)
    resc = h3.arce_hs3(ctx3, hp, rp, P3, True, False, regs0=strict)
    rec7 = core.build_rec(strict, resc, full, ctx3.lv_db, ctx3.hop, float(ctx3.base.centers[0]),
                          float(ctx3.duration))
    rec5 = h5.make_rec(ctx3, hp, rp, P3)
    return rec5, rec7


def build_entry(job):
    wav_str, hp_d, rp_d = job
    hp, rp = hs.HSParams(**hp_d), h2.RelParams(**rp_d)
    wav = Path(wav_str)
    try:
        audio, sr = base.preprocess(wav)
        refs = base.read_refs(wav.with_suffix(".txt"))
        if not refs:
            return {"error": {"recording": wav.name, "error": "No readable reference annotation"}}
        ctx3 = h3.build_ctx3(audio, sr, hp, P3)
        rec5, rec7 = make_recs(ctx3, hp, rp)
        return {"error": None, "name": wav.name, "pid": str(base.patient_id(wav.name)), "refs": refs,
                "dur": float(len(audio) / sr), "rec5": rec5, "rec7": rec7}
    except Exception as exc:
        return {"error": {"recording": wav.name, "error": repr(exc)}}


def build_noise(wavs, hp, rp, k, n_surr, n_synth, noise_dir, seed):
    rng = np.random.default_rng(seed)
    pool, stds, sr0 = [], [], None
    step = max(1, len(wavs) // max(n_surr, 1))
    for w in wavs[::step][:n_surr]:
        try:
            audio, sr = base.preprocess(w)
            sr0 = sr0 or sr
            stds.append(float(np.std(audio)))
            x = fe.phase_randomise(audio, rng)
            rec5, rec7 = make_recs(h3.build_ctx3(x, sr, hp, P3), hp, rp)
            pool.append({"kind": "surrogate", "name": w.name, "fold": fold_of(base.patient_id(w.name), k),
                         "dur": len(x) / sr, "rec5": rec5, "rec7": rec7})
        except Exception as exc:
            print(f"  noise skip {w.name}: {exc!r}")
    if sr0:
        level, n = (float(np.median(stds)) if stds else 0.05), int(30 * sr0)
        for kind, alpha in (("white", 0.0), ("pink", 1.0), ("brown", 2.0)):
            for i in range(n_synth):
                x = level * fe.coloured_noise(n, alpha, rng)
                rec5, rec7 = make_recs(h3.build_ctx3(x, sr0, hp, P3), hp, rp)
                pool.append({"kind": kind, "name": f"{kind}_{i}", "fold": i % k, "dur": n / sr0,
                             "rec5": rec5, "rec7": rec7})
    if noise_dir:
        for i, w in enumerate(sorted(Path(noise_dir).rglob("*.wav"))):
            try:
                audio, sr = base.preprocess(w)
                rec5, rec7 = make_recs(h3.build_ctx3(audio, sr, hp, P3), hp, rp)
                pool.append({"kind": "real", "name": w.name, "fold": i % k, "dur": len(audio) / sr,
                             "rec5": rec5, "rec7": rec7})
            except Exception as exc:
                print(f"  noise skip {w.name}: {exc!r}")
    return pool


def score_entries(entries, fn):
    thrs = base.IOU_THRESHOLDS
    tot = {t: np.zeros(3) for t in thrs}
    n_pred = n_ref = 0
    for e in entries:
        preds = fn(e)
        n_pred += len(preds)
        n_ref += len(e["refs"])
        for t in thrs:
            m = base.score_intervals(e["refs"], preds, t)
            tot[t] += (m["TP"], m["FP"], m["FN"])
    return float(np.mean([f1_from(*tot[t]) for t in thrs])), n_pred / max(n_ref, 1)


def noise_rates(noise, fn):
    out = {}
    for kind in sorted({n["kind"] for n in noise}):
        sub = [n for n in noise if n["kind"] == kind]
        out[kind] = 60.0 * sum(len(fn(n)) for n in sub) / max(sum(n["dur"] for n in sub), 1e-9)
    return out


# --------------------------------------------------------- tuning (one fold)
def tune_fold(train, noise_train, args):
    ratio = args.max_seg_ratio or 1e9
    sub = train[:: max(1, args.train_subsample)]
    info = {}

    # fixed-window baselines: same objective and constraint
    rows = []
    for win in FIXED_WINS:
        for hr in FIXED_HOP_RATIOS:
            obj, r = score_entries(sub, lambda e, w=win, h=win * hr: core.fixed_tiles(e["dur"], w, h))
            rows.append((obj, r, win, win * hr))
    ok = [x for x in rows if x[1] <= ratio] or rows
    fc = max(ok, key=lambda x: x[0])
    ff = max(rows, key=lambda x: x[0])
    pm_rows = []
    for sc in PM_SCALES:
        obj, r = score_entries(sub, lambda e, s=sc: core.period_tiles(e["dur"], e["rec7"]["p_acf"], s))
        pm_rows.append((obj, r, sc))
    pm = max([x for x in pm_rows if x[1] <= ratio] or pm_rows, key=lambda x: x[0])
    info["fixed_constrained"] = {"win": fc[2], "hop": fc[3], "dev_obj": round(fc[0], 4)}
    info["fixed_free"] = {"win": ff[2], "hop": ff[3], "dev_obj": round(ff[0], 4)}
    info["period_matched"] = {"scale": pm[2], "dev_obj": round(pm[0], 4)}

    # HS-final stage A: onset-chain parameters (gates off)
    def eval_a(d):
        prm = core.FinalParams(**d)
        obj, r = score_entries(sub, lambda e: core.hs7(e["rec7"], prm))
        return obj if r <= ratio else -1.0 - r

    best_d, best_s, n_eval = core.coordinate_search(OPTIONS_A, asdict(core.FinalParams()), eval_a)
    info["stageA"] = {"params": {k: best_d[k] for k in OPTIONS_A}, "dev_obj": round(best_s, 4),
                      "evaluations": n_eval}

    # stage B: gates chosen under the noise constraint (max over noise types)
    cands = []
    for a, g, c in GATE_GRID:
        d = dict(best_d, anchor_min=a, acf_gate=g, min_cov=c)
        prm = core.FinalParams(**d)
        obj, r = score_entries(sub, lambda e: core.hs7(e["rec7"], prm))
        rates = noise_rates(noise_train, lambda n: core.hs7(n["rec7"], prm)) if noise_train else {}
        cands.append((obj, r, max(rates.values()) if rates else 0.0, d, rates))
    # Separate the segmentation objective from the noise constraint.  The old fallback
    # selected the lowest-noise gate setting when *no* setting was feasible, even if
    # that setting destroyed recall.  That silently optimized the wrong objective.
    seg_feas = [x for x in cands if x[1] <= ratio]
    noise_feas = [x for x in seg_feas if x[2] <= args.max_noise_rate]
    note = ""
    if not noise_train:
        note = "no noise clips: gates chosen on segmentation objective only"
        chosen = max(seg_feas or cands, key=lambda x: x[0])
    elif noise_feas:
        chosen = max(noise_feas, key=lambda x: x[0])
        note = "noise and segment-ratio constraints satisfied"
    else:
        # No feasible operating point exists. Prioritize held-out segmentation quality
        # among settings satisfying the segment-count constraint, but explicitly report
        # that the noise constraint is violated; do not claim noise-constrained success.
        chosen = max(seg_feas or cands, key=lambda x: x[0])
        note = ("NO setting met the noise constraint; selected best segmentation objective "
                "subject to segment-ratio constraint" if seg_feas else
                "NO setting met both constraints; selected best segmentation objective; "
                "segment-ratio and/or noise constraint violated")
    info["stageB"] = {"gates": {k: chosen[3][k] for k in ("anchor_min", "acf_gate", "min_cov")},
                      "dev_obj": round(chosen[0], 4), "dev_seg_ratio": round(chosen[1], 4),
                      "dev_noise_max_per_min": round(chosen[2], 3),
                      "dev_noise_by_type": {k: round(v, 3) for k, v in chosen[4].items()},
                      "n_gate_candidates": len(cands), "n_segment_ratio_feasible": len(seg_feas),
                      "n_noise_feasible": len(noise_feas), "note": note}
    # Save the complete gate frontier for later diagnostics instead of retaining only
    # the selected gate triplet in the report.
    info["stageB"]["top_gate_candidates"] = [
        {"dev_obj": round(x[0], 4), "dev_seg_ratio": round(x[1], 4),
         "dev_noise_max_per_min": round(x[2], 3),
         "gates": {k: x[3][k] for k in ("anchor_min", "acf_gate", "min_cov")}}
        for x in sorted(cands, key=lambda z: (z[2], -z[0]))[:10]
    ]
    return {"final": core.FinalParams(**chosen[3]), "fc": (fc[2], fc[3]), "ff": (ff[2], ff[3]),
            "pm": pm[2], "info": info}


def predict_all(e, t):
    rec5, rec7, dur = e["rec5"], e["rec7"], e["dur"]
    return {
        A_HS2: list(rec7["strict"]),
        A_HS3: [(c[0], c[1]) for c in rec7["cand_full"]],
        A_HS5: h5.hs5(rec5, HS5_FIXED),
        FW_C: core.fixed_tiles(dur, *t["fc"]),
        FW_F: core.fixed_tiles(dur, *t["ff"]),
        FW_P: core.period_tiles(dur, rec7["p_acf"], t["pm"]),
        A_FINAL: core.hs7(rec7, t["final"]),
    }


# ------------------------------------------------------------- statistics
def boot_delta(A, B, idx):
    def f1(X):
        s = X[idx].sum(axis=1)
        return 2 * s[:, 0] / np.maximum(2 * s[:, 0] + s[:, 1] + s[:, 2], 1e-12)
    pa, pb = A.sum(0), B.sum(0)
    point = f1_from(*pa) - f1_from(*pb)
    d = f1(A) - f1(B)
    return point, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def verdict(lo, hi):
    return "BETTER" if lo > 0 else ("WORSE" if hi < 0 else "no significant difference")


# -------------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(description="ARCE-HS-final nested cross-validation")
    ap.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
    ap.add_argument("--output-dir", type=Path, default=base.OUTPUT_DIR.parent / "ARCE_HS_final")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-snr-db", type=float, default=6.0)
    ap.add_argument("--train-subsample", type=int, default=1, help="use every n-th training recording when tuning")
    ap.add_argument("--max-seg-ratio", type=float, default=1.05)
    ap.add_argument("--max-noise-rate", type=float, default=1.0)
    ap.add_argument("--n-surr", type=int, default=60)
    ap.add_argument("--n-synth", type=int, default=10)
    ap.add_argument("--noise-dir", type=Path, default=None)
    ap.add_argument("--skip-noise", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.icbhi_dir.exists():
        raise FileNotFoundError(f"ICBHI directory not found: {args.icbhi_dir}")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    wavs = sorted(p for p in args.icbhi_dir.rglob("*.wav") if p.is_file())
    if args.limit:
        wavs = wavs[: args.limit]
    hp, rp = hs.HSParams(), h2.RelParams(min_snr_db=args.min_snr_db)
    k = args.folds
    print("=" * 78)
    print("ARCE-HS-final: patient-grouped nested cross-validation (all methods tuned the same way)")
    print(f"Recordings: {len(wavs)} | folds: {k} | workers: {args.workers} | seg-ratio <= {args.max_seg_ratio} "
          f"| noise <= {args.max_noise_rate}/min | output: {out}")
    print("=" * 78, flush=True)

    jobs = [(str(w), asdict(hp), asdict(rp)) for w in wavs]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            built = list(base._with_progress(pool.map(build_entry, jobs, chunksize=4), len(jobs)))
    else:
        built = list(base._with_progress(map(build_entry, jobs), len(jobs)))
    errs = [b["error"] for b in built if b["error"]]
    entries = [b for b in built if not b["error"]]
    for e in entries:
        e["fold"] = fold_of(e["pid"], k)
    print(f"\nUsable recordings: {len(entries)} | errors: {len(errs)} | patients: "
          f"{len({e['pid'] for e in entries})}")

    noise = []
    if not args.skip_noise:
        print("Building noise clips ...", flush=True)
        noise = build_noise(wavs, hp, rp, k, args.n_surr, args.n_synth, args.noise_dir, args.seed)
        print(f"Noise clips: {len(noise)} ({sorted({n['kind'] for n in noise})})", flush=True)

    rows, tuned_all, noise_rows = [], {}, []
    for f in range(k):
        train = [e for e in entries if e["fold"] != f]
        test = [e for e in entries if e["fold"] == f]
        if not test or not train:
            continue
        print(f"\n--- fold {f}: tune on {len(train)} recordings, test on {len(test)} ---", flush=True)
        t = tune_fold(train, [n for n in noise if n["fold"] != f], args)
        tuned_all[f] = {**t["info"], "final_params": asdict(t["final"])}
        print(json.dumps(t["info"], indent=1))
        for e in test:
            for alg, preds in predict_all(e, t).items():
                r = {"fold": f, "recording": e["name"], "patient": e["pid"], "algorithm": alg,
                     "n_ref": len(e["refs"]), "n_pred": len(preds)}
                for thr in base.IOU_THRESHOLDS:
                    m = base.score_intervals(e["refs"], preds, thr)
                    r.update({f"TP{thr}": m["TP"], f"FP{thr}": m["FP"], f"FN{thr}": m["FN"]})
                pr = h3.matched_pairs(e["refs"], preds, 0.30)
                r["start_abs"] = [abs(preds[pi][0] - e["refs"][ri][0]) for ri, pi, _ in pr]
                r["end_abs"] = [abs(preds[pi][1] - e["refs"][ri][1]) for ri, pi, _ in pr]
                rows.append(r)
        for n in [n for n in noise if n["fold"] == f]:
            for alg, preds in predict_all(n, t).items():
                noise_rows.append({"fold": f, "kind": n["kind"], "clip": n["name"], "algorithm": alg,
                                   "segs_per_min": 60 * len(preds) / n["dur"], "n": len(preds)})

    df = pd.DataFrame(rows)
    (out / "selected_params_per_fold.json").write_text(json.dumps(tuned_all, indent=1, default=str))
    df.drop(columns=["start_abs", "end_abs"]).to_csv(out / "oof_per_recording.csv", index=False)
    if df.empty:
        print("No results.")
        return

    thrs = base.IOU_THRESHOLDS
    card = []
    for alg in ALGS:
        d = df[df.algorithm == alg]
        diff = (d["n_pred"] - d["n_ref"]).abs()
        row = {"algorithm": alg}
        for thr in thrs:
            tp, fp, fn = d[f"TP{thr}"].sum(), d[f"FP{thr}"].sum(), d[f"FN{thr}"].sum()
            row[f"F1@{thr}"] = f1_from(tp, fp, fn)
            if thr == 0.5:
                row["prec@0.5"] = tp / max(tp + fp, 1)
                row["recall@0.5"] = tp / max(tp + fn, 1)
        sa = np.concatenate([np.asarray(x) for x in d["start_abs"]]) if len(d) else np.array([])
        ea = np.concatenate([np.asarray(x) for x in d["end_abs"]]) if len(d) else np.array([])
        row.update({"segs_per_cycle": d["n_pred"].sum() / max(d["n_ref"].sum(), 1),
                    "count_MAE": diff.mean(), "within_1_cycle_%": 100 * (diff <= 1).mean(),
                    "med|start_err|s": np.median(sa) if sa.size else np.nan,
                    "med|end_err|s": np.median(ea) if ea.size else np.nan})
        card.append(row)
    card = pd.DataFrame(card)
    card.to_csv(out / "oof_scorecard.csv", index=False)
    print("\nOUT-OF-FOLD SCORECARD (all patients, every method tuned on training folds only)")
    print(card.round(3).to_string(index=False))

    pats = sorted(df["patient"].unique())
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(pats), (args.n_boot, len(pats)))
    arr = {}
    for alg in ALGS:
        for thr in thrs:
            g = df[df.algorithm == alg].groupby("patient")[[f"TP{thr}", f"FP{thr}", f"FN{thr}"]].sum()
            arr[(alg, thr)] = g.reindex(pats).fillna(0).to_numpy(dtype=float)
    brow = []
    for a, b in COMPARE:
        for thr in thrs:
            point, lo, hi = boot_delta(arr[(a, thr)], arr[(b, thr)], idx)
            brow.append({"IoU": thr, "A": a, "B": b, "patients": len(pats), "delta_F1_A_minus_B": point,
                         "ci95_low": lo, "ci95_high": hi, "verdict": verdict(lo, hi)})
    bdf = pd.DataFrame(brow)
    bdf.to_csv(out / "oof_bootstrap.csv", index=False)
    print("\nPAIRED PATIENT-LEVEL BOOTSTRAP (out-of-fold; delta micro-F1 = A minus B)")
    print(bdf.round(4).to_string(index=False))

    pf = []
    for f in sorted(df["fold"].unique()):
        r = {"fold": f}
        for alg in (A_FINAL, FW_C, FW_P, A_HS5):
            d = df[(df.fold == f) & (df.algorithm == alg)]
            r[f"{alg} F1@0.5"] = f1_from(d["TP0.5"].sum(), d["FP0.5"].sum(), d["FN0.5"].sum())
        pf.append(r)
    pf = pd.DataFrame(pf)
    pf.to_csv(out / "per_fold_f1.csv", index=False)
    print("\nPER-FOLD F1@0.5 (stability; is the ranking the same in every fold?)")
    print(pf.round(3).to_string(index=False))

    if noise_rows:
        nd = pd.DataFrame(noise_rows)
        nd.to_csv(out / "noise_per_clip.csv", index=False)
        summ = []
        for (kind, alg), g in nd[nd.algorithm.isin([A_HS2, A_HS3, A_HS5, A_FINAL, FW_C, FW_P])].groupby(
                ["kind", "algorithm"]):
            lo, hi = fe.boot_ci(g["segs_per_min"], rng)
            summ.append({"noise_type": kind, "algorithm": alg, "clips": len(g),
                         "false_segs_per_min": g["segs_per_min"].mean(), "ci95_low": lo, "ci95_high": hi,
                         "clips_with_any_%": 100 * (g["n"] > 0).mean()})
        sdf = pd.DataFrame(summ)
        sdf.to_csv(out / "noise_summary.csv", index=False)
        print("\nNOISE-ONLY CLIPS (each clip scored with parameters tuned on the OTHER folds)")
        print(sdf.round(3).to_string(index=False))

    print("\nHow to read this:")
    print("  * Claim 'better than fixed segmentation' only for rows whose verdict is BETTER (CI above zero),")
    print("    separately for IoU 0.3 and 0.5 and for each fixed variant (constrained, free, period-matched).")
    print("  * Report the per-fold table: a method that wins overall but loses in most folds is not robust.")
    print("  * HS2/HS3/HS5 use settings chosen on the old dev split; that can only flatter them.")
    print(f"Processing errors: {len(errs)} | outputs: {out}")


if __name__ == "__main__":
    main()
