"""
ARCE-HS6 = HS5 gated tiling + ONSET-ANCHORED cuts + COVERAGE GUARD.

Changes from HS5 (everything else is the same, and HS5 stays in the scorecard for comparison)
  1. Onset anchoring: after cutting an active span into round(length/period) equal tiles,
     each internal cut snaps to the nearest detected region start (cand_mode='starts') or start/end
     ('both') within +/- snap_tol seconds. HS3's start boundaries are accurate (~0.28 s median error)
     while valley snapping did not help, so this uses a detector whose accuracy was measured.
  2. Coverage guard: the recording is gated out unless the strict HS2 regions cover at least
     min_cov of its duration. A lone weak detection in noise covers little; real breathing covers
     much more. This targets the brown-noise failure (HS5: 14.8 false segs/min).

Selection rule (declared before looking at results), DEV patients only:
  segs_per_cycle <= --max-seg-ratio (1.05)
  false segs/min on DEV phase-randomised noise <= --max-noise-rate (1.0)
  false segs/min on DEV synthetic white/pink/brown <= --max-synth-rate (1.0)
  then best mean micro-F1 (IoU 0.3 and 0.5). If nothing satisfies all three, the script says so and
  picks the lowest synthetic-noise setting that meets the other two.

Keep next to arce_hs5_experiment.py, arce_fair_eval.py, arce_hs3_experiment.py, hs4_refine.py.
  python arce_hs6_experiment.py --limit 30 --workers 1
  python arce_hs6_experiment.py --workers 4 | Tee-Object -FilePath hs6_report.txt
Flags: --retune-baselines --skip-noise --noise-dir DIR --max-seg-ratio --max-noise-rate --max-synth-rate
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
import arce_fair_eval as fe
import arce_hs5_experiment as h5

ALG_HS6 = "ARCE_HS6"
ALGORITHMS = h5.ALGORITHMS + (ALG_HS6,)
PAIRS = (
    (ALG_HS6, fe.FW_C), (ALG_HS6, fe.FW_F), (ALG_HS6, fe.FW_P),
    (ALG_HS6, h5.ALG_HS5), (ALG_HS6, h3.ALG_HS3), (ALG_HS6, "Fixed_window_reference"),
    (h5.ALG_HS5, fe.FW_C),
)

# HS5 as selected on DEV in the previous run (kept so HS5 remains a fixed reference)
HS5_BEST = dict(anchor_min=1, use_full_active=True, gap_fill=2.5, period_mode="fixed3",
                period_scale=1.0, edge_snap_sec=2.0, snap_win=0.0)


@dataclass(frozen=True)
class Hs6Params(h5.Hs5Params):
    # baselines as tuned on DEV in the previous run (skip re-tuning; --retune-baselines to redo)
    fw_win: float = 3.0
    fw_hop: float = 3.0
    fwu_win: float = 3.0
    fwu_hop: float = 2.25
    pm_scale: float = 1.2
    # HS6 additions
    min_cov: float = 0.0
    snap_tol: float = 0.0
    cand_mode: str = "starts"       # starts | both


# ------------------------------------------------------------- algorithm
def onset_snap(cuts, cand, tol, min_frag=0.8):
    if tol <= 0 or len(cand) == 0:
        return cuts
    cand = np.asarray(cand, dtype=float)
    for k in range(1, len(cuts) - 1):
        t = float(cand[int(np.argmin(np.abs(cand - cuts[k])))])
        if abs(t - cuts[k]) <= tol and cuts[k - 1] + min_frag < t < cuts[k + 1] - min_frag:
            cuts[k] = t
    return cuts


def hs6(rec, prm):
    strict = rec["strict"]
    if len(strict) < prm.anchor_min:
        return []                                              # gate 1: no confirmed breathing
    if sum(e - s for s, e in strict) < prm.min_cov * rec["duration"]:
        return []                                              # gate 2: too little coverage (noise)
    P = {"anchor": rec["p_anchor"], "acf": rec["p_acf"]}.get(prm.period_mode, 3.0)
    P = float(np.clip(P * prm.period_scale, 1.5, 6.0))
    act = sorted(rec["full"])
    if not act:
        return []
    spans, (cs, ce) = [], act[0]
    for a, b in act[1:]:
        if a - ce <= prm.gap_fill * P:
            ce = max(ce, b)
        else:
            spans.append((cs, ce))
            cs, ce = a, b
    spans.append((cs, ce))
    cand = [s for s, _ in act] + ([e for _, e in act] if prm.cand_mode == "both" else [])
    out = []
    for s, e in spans:
        if s <= prm.edge_snap_sec:
            s = 0.0
        if rec["duration"] - e <= prm.edge_snap_sec:
            e = rec["duration"]
        L = e - s
        if L < 0.5:
            continue
        n = max(1, int(round(L / P)))
        cuts = onset_snap([s + k * L / n for k in range(n + 1)], cand, prm.snap_tol)
        out += list(zip(cuts[:-1], cuts[1:]))
    return out


# ------------------------------------------------------------ per recording
def process_recording7(job) -> dict:
    wav_str, hp_d, rp_d, hp3_d = job
    hp, rp, p = hs.HSParams(**hp_d), h2.RelParams(**rp_d), Hs6Params(**hp3_d)
    wav = Path(wav_str)
    out = {"recording": None, "metrics": [], "segments": [], "pairs": [], "error": None}
    try:
        audio, sr = base.preprocess(wav)
        refs = base.read_refs(wav.with_suffix(".txt"))
        if not refs:
            out["error"] = {"recording": wav.name, "error": "No readable reference annotation"}
            return out
        pid = base.patient_id(wav.name)
        timed, ctx3 = fe.run_all(audio, sr, hp, rp, p)
        t0 = time.perf_counter()
        rec = h5.make_rec(ctx3, hp, rp, p)
        t_rec = time.perf_counter() - t0
        base_t = timed[h3.ALG_HS3][1]
        t0 = time.perf_counter()
        timed[h5.ALG_HS5] = (h5.hs5(rec, replace(p, **HS5_BEST)), base_t + t_rec + time.perf_counter() - t0)
        t0 = time.perf_counter()
        timed[ALG_HS6] = (hs6(rec, p), base_t + t_rec + time.perf_counter() - t0)
        out["recording"] = {
            "recording": wav.name, "patient": pid, "split": hs.split_of(pid),
            "duration_sec": len(audio) / sr, "reference_cycles": len(refs),
            "relaxed_candidates": len(ctx3.relaxed),
            **{f"n_pred_{a}": len(timed[a][0]) for a in ALGORITHMS},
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
                out["segments"].append({"recording": wav.name, "algorithm": alg, "segment_id": i,
                                        "start_sec": s, "end_sec": e, "duration_sec": e - s})
    except Exception as exc:
        out["error"] = {"recording": wav.name, "error": repr(exc)}
    return out


# --------------------------------------------- DEV sweep with noise constraints
def run_sweep6(wavs, out_dir: Path, hp, rp, p0: Hs6Params, max_seg_ratio, max_noise_rate,
               max_synth_rate, n_noise, n_synth, seed):
    dev = [w for w in wavs if hs.split_of(base.patient_id(w.name)) == "dev"]
    print(f"HS6 sweep: caching {len(dev)} dev recordings ...", flush=True)
    rng = np.random.default_rng(seed)
    cache, sur, stds, sr0 = [], [], [], None
    for w in dev:
        try:
            audio, sr = base.preprocess(w)
            refs = base.read_refs(w.with_suffix(".txt"))
            if not refs:
                continue
            sr0 = sr0 or sr
            stds.append(float(np.std(audio)))
            cache.append((h5.make_rec(h3.build_ctx3(audio, sr, hp, p0), hp, rp, p0), refs))
            if len(sur) < n_noise:
                x = fe.phase_randomise(audio, rng)
                sur.append((h5.make_rec(h3.build_ctx3(x, sr, hp, p0), hp, rp, p0), len(x) / sr))
        except Exception as exc:
            print(f"  sweep skip {w.name}: {exc!r}")
    synth = []
    if sr0:
        level, n = float(np.median(stds)), int(30 * sr0)
        for alpha in (0.0, 1.0, 2.0):
            for _ in range(n_synth):
                x = level * fe.coloured_noise(n, alpha, rng)
                synth.append((h5.make_rec(h3.build_ctx3(x, sr0, hp, p0), hp, rp, p0), n / sr0))

    grid = []
    for am, mc, gf, pm, ps, es, tol, cm in itertools.product(
            (1, 2), (0.0, 0.1, 0.2, 0.3), (1.5, 2.5), ("fixed3", "acf"), (0.9, 1.0, 1.1),
            (1.0, 2.0), (0.0, 0.4, 0.8), ("starts", "both")):
        if tol == 0.0 and cm == "both":
            continue
        grid.append(replace(p0, anchor_min=am, min_cov=mc, gap_fill=gf, period_mode=pm, period_scale=ps,
                            edge_snap_sec=es, snap_win=0.0, use_full_active=True, snap_tol=tol, cand_mode=cm))
    print(f"HS6 sweep: {len(grid)} settings x {len(cache)} recordings + {len(sur)} surrogate + "
          f"{len(synth)} synthetic noise clips", flush=True)

    def rate(clips, prm):
        return 60.0 * sum(len(hs6(r, prm)) for r, _ in clips) / max(sum(d for _, d in clips), 1e-9)

    rows = []
    for prm in grid:
        tot = {t: np.zeros(3) for t in base.IOU_THRESHOLDS}
        n_pred = n_ref = 0
        for rec, refs in cache:
            preds = hs6(rec, prm)
            n_pred += len(preds)
            n_ref += len(refs)
            for t in base.IOU_THRESHOLDS:
                m = base.score_intervals(refs, preds, t)
                tot[t] += (m["TP"], m["FP"], m["FN"])
        f1 = {t: float(2 * v[0] / (2 * v[0] + v[1] + v[2])) if v.sum() else 0.0 for t, v in tot.items()}
        rows.append({"anchor_min": prm.anchor_min, "min_cov": prm.min_cov, "gap_fill": prm.gap_fill,
                     "period_mode": prm.period_mode, "period_scale": prm.period_scale,
                     "edge_snap_sec": prm.edge_snap_sec, "snap_tol": prm.snap_tol, "cand_mode": prm.cand_mode,
                     **{f"micro_F1_IoU{t}": v for t, v in f1.items()},
                     "objective": float(np.mean(list(f1.values()))),
                     "segs_per_cycle": n_pred / max(n_ref, 1),
                     "noise_surrogate_per_min": rate(sur, prm), "noise_synthetic_per_min": rate(synth, prm)})
    df = pd.DataFrame(rows).sort_values("objective", ascending=False)
    df.to_csv(out_dir / "hs6_sweep_dev_only.csv", index=False)

    seg_ok = (df.segs_per_cycle <= max_seg_ratio) if max_seg_ratio else (df.segs_per_cycle >= 0)
    ok = df[seg_ok & (df.noise_surrogate_per_min <= max_noise_rate)
            & (df.noise_synthetic_per_min <= max_synth_rate)]
    note = ""
    if ok.empty:
        pool = df[seg_ok & (df.noise_surrogate_per_min <= max_noise_rate)]
        pool = pool if not pool.empty else df
        ok = pool.sort_values(["noise_synthetic_per_min", "objective"], ascending=[True, False])
        note = ("NOTE: no setting met all three constraints; picked the lowest synthetic-noise setting "
                "that meets the other two.")
    print("\nTop HS6 settings, no constraints (DEV):")
    print(df.head(5).round(4).to_string(index=False))
    print("\nTop HS6 settings meeting all constraints (DEV):")
    print(ok.head(8).round(4).to_string(index=False))
    if note:
        print(note)
    b = ok.iloc[0]
    return replace(p0, anchor_min=int(b.anchor_min), min_cov=float(b.min_cov), gap_fill=float(b.gap_fill),
                   period_mode=str(b.period_mode), period_scale=float(b.period_scale),
                   edge_snap_sec=float(b.edge_snap_sec), snap_win=0.0, use_full_active=True,
                   snap_tol=float(b.snap_tol), cand_mode=str(b.cand_mode))


# ------------------------------------------------------- noise validation
def noise_eval7(wavs, out_dir, hp, rp, p, n_surr, n_synth, noise_dir, seed):
    rng = np.random.default_rng(seed + 1)
    test = [w for w in wavs if hs.split_of(base.patient_id(w.name)) == "test"][:n_surr]
    clips, stds, sr0 = [], [], None
    for w in test:
        try:
            a, sr = base.preprocess(w)
            sr0 = sr0 or sr
            stds.append(float(np.std(a)))
            clips.append(("phase_randomised_real_TEST", w.name, fe.phase_randomise(a, rng), sr))
        except Exception as exc:
            print(f"  noise skip {w.name}: {exc!r}")
    if sr0:
        level, n = (float(np.median(stds)) if stds else 0.05), int(30 * sr0)
        for kind, alpha in (("white", 0.0), ("pink", 1.0), ("brown", 2.0)):
            for i in range(n_synth):
                clips.append((f"synthetic_{kind}", f"{kind}_{i}", level * fe.coloured_noise(n, alpha, rng), sr0))
    if noise_dir:
        for w in sorted(Path(noise_dir).rglob("*.wav")):
            try:
                a, sr = base.preprocess(w)
                clips.append(("real_noise_clips", w.name, a, sr))
            except Exception as exc:
                print(f"  noise skip {w.name}: {exc!r}")
    print(f"\nNoise validation: {len(clips)} clips ...", flush=True)
    rows = []
    for src, name, a, sr in clips:
        try:
            timed, ctx3 = fe.run_all(a, sr, hp, rp, p)
            rec = h5.make_rec(ctx3, hp, rp, p)
            timed[h5.ALG_HS5] = (h5.hs5(rec, replace(p, **HS5_BEST)), 0.0)
            timed[ALG_HS6] = (hs6(rec, p), 0.0)
            dur = len(a) / sr
            for alg, (preds, _) in timed.items():
                rows.append({"source": src, "clip": name, "algorithm": alg, "n_segments": len(preds),
                             "segs_per_min": 60 * len(preds) / dur})
        except Exception as exc:
            print(f"  noise error {name}: {exc!r}")
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "noise_validation_per_clip.csv", index=False)
    keep = ["ARCE_frozen", h3.ALG_HS2, h3.ALG_HS3, h5.ALG_HS5, ALG_HS6, fe.FW_C]
    summ = []
    for (src, alg), g in df[df.algorithm.isin(keep)].groupby(["source", "algorithm"]):
        lo, hi = fe.boot_ci(g["segs_per_min"], rng)
        summ.append({"source": src, "algorithm": alg, "clips": len(g),
                     "false_segs_per_min": g["segs_per_min"].mean(), "ci95_low": lo, "ci95_high": hi,
                     "clips_with_any_%": 100 * (g["n_segments"] > 0).mean()})
    sdf = pd.DataFrame(summ)
    sdf["algorithm"] = pd.Categorical(sdf["algorithm"], keep, ordered=True)
    sdf = sdf.sort_values(["source", "algorithm"])
    sdf.to_csv(out_dir / "noise_validation_summary.csv", index=False)
    print("\nNOISE-ONLY CLIPS (surrogates from TEST patients; synthetic clips regenerated with a new seed):")
    print(sdf.round(3).to_string(index=False))


# -------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--retune-baselines", action="store_true")
    ap.add_argument("--skip-noise", action="store_true")
    ap.add_argument("--noise-dir", type=Path, default=None)
    ap.add_argument("--n-noise-sur", type=int, default=40)
    ap.add_argument("--n-surrogate", type=int, default=60)
    ap.add_argument("--n-synth", type=int, default=10)
    ap.add_argument("--n-synth-dev", type=int, default=6)
    ap.add_argument("--max-seg-ratio", type=float, default=1.05)
    ap.add_argument("--max-noise-rate", type=float, default=1.0)
    ap.add_argument("--max-synth-rate", type=float, default=1.0)
    mine, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    h3.OUTPUT_DIR = base.OUTPUT_DIR.parent / "ARCE_HS6"
    h3.ALGORITHMS = ALGORITHMS
    base.BOOTSTRAP_PAIRS = PAIRS
    h3.process_recording = process_recording7

    a = argparse.ArgumentParser(add_help=False)
    a.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
    a.add_argument("--output-dir", type=Path, default=h3.OUTPUT_DIR)
    a.add_argument("--min-snr-db", type=float, default=6.0)
    a.add_argument("--limit", type=int, default=None)
    a.add_argument("--seed", type=int, default=0)
    known, _ = a.parse_known_args(rest)
    known.output_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted(q for q in known.icbhi_dir.rglob("*.wav") if q.is_file())
    if known.limit:
        wavs = wavs[: known.limit]
    hp, rp = hs.HSParams(), h2.RelParams(min_snr_db=known.min_snr_db)

    chosen = Hs6Params()
    if mine.retune_baselines:
        chosen = fe.tune_baselines(wavs, known.output_dir, chosen, mine.max_seg_ratio or None)
    chosen = run_sweep6(wavs, known.output_dir, hp, rp, chosen, mine.max_seg_ratio or None,
                        mine.max_noise_rate, mine.max_synth_rate, mine.n_noise_sur, mine.n_synth_dev,
                        known.seed)
    print("\nSelected HS6 parameters:", chosen)
    h3.HS3Params = lambda: chosen            # h3.main() calls HS3Params() with no arguments
    h3.main()
    if not mine.skip_noise:
        noise_eval7(wavs, known.output_dir, hp, rp, chosen, mine.n_surrogate, mine.n_synth,
                    mine.noise_dir, known.seed)
