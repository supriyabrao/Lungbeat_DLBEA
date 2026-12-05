"""
ARCE-HS5 = ARCE-gated adaptive tiling.

Why: on ICBHI, cycles tile most of each recording (~3 s each), so a tuned fixed window scores
very well (TEST F1@0.5 about 0.58) but cannot reject noise (about 20 false segments/min) and cannot
follow the recording's own breathing rate. HS3 rejects noise better but places cycles poorly.

HS5 per recording
  1. GATE   : if the conservative HS2 stage finds fewer than `anchor_min` regions -> output nothing
              (this is what keeps noise-only clips empty).
  2. ACTIVE : take HS3 regions (or HS2+extension only) as the active mask.
  3. SPANS  : merge active regions whose gap is <= gap_fill * period into spans; optionally snap
              span ends to the recording edges (edge_snap_sec).
  4. TILE   : cut each span into round(length / period) equal cycles, with the period estimated
              per recording; snap internal cut points to the nearest envelope valley (snap_win).

Everything is tuned on DEV patients only, under two constraints stated before looking at results:
  segs_per_cycle <= --max-seg-ratio (default 1.05, same rule as HS3 and the constrained fixed window)
  false segs/min on DEV phase-randomised noise <= --max-noise-rate (default 1.0)

Usage (keep next to arce_fair_eval.py, arce_hs3_experiment.py, hs4_refine.py)
  python arce_hs5_experiment.py --limit 30 --workers 1
  python arce_hs5_experiment.py --workers 4 | Tee-Object -FilePath hs5_report.txt
Flags: --max-noise-rate 1.0 --n-noise-sur 40 --skip-noise --noise-dir DIR --max-seg-ratio 1.05
"""
from __future__ import annotations

import argparse
import itertools
import sys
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
import hs4_refine as r4

ALG_HS5 = "ARCE_HS5"
ALGORITHMS = fe.ALGORITHMS + (ALG_HS5,)
PAIRS = (
    (ALG_HS5, fe.FW_C), (ALG_HS5, fe.FW_F), (ALG_HS5, fe.FW_P),
    (ALG_HS5, "Fixed_window_reference"), (ALG_HS5, h3.ALG_HS3), (ALG_HS5, h3.ALG_HS2),
    (h3.ALG_HS3, fe.FW_C),
)


@dataclass(frozen=True)
class Hs5Params(fe.FairParams):
    anchor_min: int = 1
    use_full_active: bool = True
    gap_fill: float = 1.5
    period_mode: str = "anchor"      # anchor | acf | fixed3
    period_scale: float = 1.0
    edge_snap_sec: float = 1.0
    snap_win: float = 0.4


# ------------------------------------------------------------- algorithm
def make_rec(ctx3, hp, rp, p):
    """Everything HS5 needs from one recording (cached during the sweep)."""
    strict = h2.arce_hs2(ctx3.base, hp, rp, False)
    full = h3.arce_hs3(ctx3, hp, rp, p, True, True, regs0=strict)
    sext = h3.arce_hs3(ctx3, hp, rp, p, False, True, regs0=strict)
    lv = np.asarray(ctx3.lv_db, dtype=float)
    fs = 1.0 / ctx3.hop
    p_acf = float(r4.estimate_period(lv, fs))
    durs = [e - s for s, e in strict]
    p_anchor = float(np.clip(np.median(durs), 1.5, 5.0)) if durs else p_acf
    return {"strict": strict, "full": full, "sext": sext, "lv": lv, "fs": fs,
            "c0": float(ctx3.base.centers[0]), "duration": float(ctx3.duration),
            "p_acf": p_acf, "p_anchor": p_anchor}


def _snap_cut(t, lv, fs, c0, win, lo, hi):
    if win <= 0 or len(lv) < 3:
        return t
    a = max(0, int(round((t - win - c0) * fs)))
    b = min(len(lv) - 1, int(round((t + win - c0) * fs)))
    if b <= a:
        return t
    tt = c0 + (a + int(np.argmin(lv[a:b + 1]))) / fs
    return tt if lo < tt < hi else t


def tile_span(s, e, period, rec, snap_win, min_frag=0.8):
    L = e - s
    n = max(1, int(round(L / period)))
    cuts = [s + k * L / n for k in range(n + 1)]
    for k in range(1, n):
        cuts[k] = _snap_cut(cuts[k], rec["lv"], rec["fs"], rec["c0"], snap_win,
                            cuts[k - 1] + min_frag, cuts[k + 1] - min_frag)
    return [(cuts[k], cuts[k + 1]) for k in range(n)]


def hs5(rec, prm):
    if len(rec["strict"]) < prm.anchor_min:
        return []                                     # gate: no confirmed breathing
    P = {"anchor": rec["p_anchor"], "acf": rec["p_acf"]}.get(prm.period_mode, 3.0)
    P = float(np.clip(P * prm.period_scale, 1.5, 6.0))
    act = sorted(rec["full"] if prm.use_full_active else rec["sext"])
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
    out = []
    for s, e in spans:
        if s <= prm.edge_snap_sec:
            s = 0.0
        if rec["duration"] - e <= prm.edge_snap_sec:
            e = rec["duration"]
        if e - s >= 0.5:
            out += tile_span(s, e, P, rec, prm.snap_win)
    return out


# ------------------------------------------------------------ per recording
def process_recording6(job) -> dict:
    wav_str, hp_d, rp_d, hp3_d = job
    hp, rp, p = hs.HSParams(**hp_d), h2.RelParams(**rp_d), Hs5Params(**hp3_d)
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
        import time
        t0 = time.perf_counter()
        timed[ALG_HS5] = (hs5(make_rec(ctx3, hp, rp, p), p), timed[h3.ALG_HS3][1] + time.perf_counter() - t0)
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


# --------------------------------------------- DEV sweep with noise constraint
def run_sweep5(wavs, out_dir: Path, hp, rp, p0: Hs5Params, max_seg_ratio, max_noise_rate,
               n_noise, seed):
    dev = [w for w in wavs if hs.split_of(base.patient_id(w.name)) == "dev"]
    print(f"HS5 sweep: caching {len(dev)} dev recordings ...", flush=True)
    cache, noise = [], []
    rng = np.random.default_rng(seed)
    for i, w in enumerate(dev):
        try:
            audio, sr = base.preprocess(w)
            refs = base.read_refs(w.with_suffix(".txt"))
            if not refs:
                continue
            cache.append((make_rec(h3.build_ctx3(audio, sr, hp, p0), hp, rp, p0), refs))
            if len(noise) < n_noise:
                sur = fe.phase_randomise(audio, rng)
                noise.append((make_rec(h3.build_ctx3(sur, sr, hp, p0), hp, rp, p0), len(sur) / sr))
        except Exception as exc:
            print(f"  sweep skip {w.name}: {exc!r}")

    grid = list(itertools.product(
        (1, 2), (True, False), (1.0, 1.5, 2.5), ("anchor", "acf", "fixed3"),
        (0.9, 1.0, 1.1), (0.0, 1.0, 2.0), (0.0, 0.4)))
    print(f"HS5 sweep: {len(grid)} settings x {len(cache)} recordings + {len(noise)} noise clips", flush=True)

    rows = []
    for am, uf, gf, pm, ps, es, sw in grid:
        prm = replace(p0, anchor_min=am, use_full_active=uf, gap_fill=gf, period_mode=pm,
                      period_scale=ps, edge_snap_sec=es, snap_win=sw)
        tot = {t: np.zeros(3) for t in base.IOU_THRESHOLDS}
        n_pred = n_ref = 0
        for rec, refs in cache:
            preds = hs5(rec, prm)
            n_pred += len(preds)
            n_ref += len(refs)
            for t in base.IOU_THRESHOLDS:
                m = base.score_intervals(refs, preds, t)
                tot[t] += (m["TP"], m["FP"], m["FN"])
        f1 = {t: float(2 * v[0] / (2 * v[0] + v[1] + v[2])) if v.sum() else 0.0 for t, v in tot.items()}
        nseg = sum(len(hs5(r, prm)) for r, _ in noise)
        nmin = sum(d for _, d in noise) / 60.0
        rows.append({"anchor_min": am, "use_full_active": uf, "gap_fill": gf, "period_mode": pm,
                     "period_scale": ps, "edge_snap_sec": es, "snap_win": sw,
                     **{f"micro_F1_IoU{t}": v for t, v in f1.items()},
                     "objective": float(np.mean(list(f1.values()))),
                     "segs_per_cycle": n_pred / max(n_ref, 1),
                     "noise_segs_per_min": nseg / max(nmin, 1e-9)})
    df = pd.DataFrame(rows).sort_values("objective", ascending=False)
    df.to_csv(out_dir / "hs5_sweep_dev_only.csv", index=False)

    ok = df[(df.segs_per_cycle <= max_seg_ratio if max_seg_ratio else True)
            & (df.noise_segs_per_min <= max_noise_rate)]
    note = ""
    if ok.empty:
        ok = df.sort_values(["noise_segs_per_min", "objective"], ascending=[True, False])
        note = "NOTE: no setting met both constraints; picked the lowest-noise setting."
    print("\nTop HS5 settings, no constraints (DEV):")
    print(df.head(5).round(4).to_string(index=False))
    print(f"\nTop HS5 settings meeting segs_per_cycle <= {max_seg_ratio} and noise <= {max_noise_rate}/min (DEV):")
    print(ok.head(8).round(4).to_string(index=False))
    if note:
        print(note)
    b = ok.iloc[0]
    return replace(p0, anchor_min=int(b.anchor_min), use_full_active=bool(b.use_full_active),
                   gap_fill=float(b.gap_fill), period_mode=str(b.period_mode),
                   period_scale=float(b.period_scale), edge_snap_sec=float(b.edge_snap_sec),
                   snap_win=float(b.snap_win))


# ------------------------------------------------------- noise validation
def noise_eval6(wavs, out_dir, hp, rp, p, n_surr, n_synth, noise_dir, seed):
    rng = np.random.default_rng(seed + 1)
    # use TEST patients for surrogates so noise validation is not on the tuning clips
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
    rows = []
    print(f"\nNoise validation: {len(clips)} clips ...", flush=True)
    for src, name, a, sr in clips:
        try:
            timed, ctx3 = fe.run_all(a, sr, hp, rp, p)
            timed[ALG_HS5] = (hs5(make_rec(ctx3, hp, rp, p), p), 0.0)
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
    keep = ["ARCE_frozen", h3.ALG_HS2, h3.ALG_HS3, ALG_HS5, fe.FW_C, fe.FW_P]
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
    print("\nNOISE-ONLY CLIPS (surrogates built from TEST patients, not used for tuning):")
    print(sdf.round(3).to_string(index=False))


# -------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--skip-noise", action="store_true")
    ap.add_argument("--noise-dir", type=Path, default=None)
    ap.add_argument("--n-noise-sur", type=int, default=40)
    ap.add_argument("--n-surrogate", type=int, default=60)
    ap.add_argument("--n-synth", type=int, default=10)
    ap.add_argument("--max-seg-ratio", type=float, default=1.05)
    ap.add_argument("--max-noise-rate", type=float, default=1.0)
    mine, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    h3.OUTPUT_DIR = base.OUTPUT_DIR.parent / "ARCE_HS5"
    h3.ALGORITHMS = ALGORITHMS
    base.BOOTSTRAP_PAIRS = PAIRS
    h3.process_recording = process_recording6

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

    chosen = fe.tune_baselines(wavs, known.output_dir, Hs5Params(), mine.max_seg_ratio or None)
    chosen = run_sweep5(wavs, known.output_dir, hp, rp, chosen, mine.max_seg_ratio or None,
                        mine.max_noise_rate, mine.n_noise_sur, known.seed)
    print("\nSelected HS5 parameters:", chosen)
    h3.HS3Params = lambda: chosen            # h3.main() calls HS3Params() with no arguments
    h3.main()
    if not mine.skip_noise:
        noise_eval6(wavs, known.output_dir, hp, rp, chosen, mine.n_surrogate, mine.n_synth,
                    mine.noise_dir, known.seed)
