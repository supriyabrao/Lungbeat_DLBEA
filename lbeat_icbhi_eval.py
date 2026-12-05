#!/usr/bin/env python3
"""
icbhi_eval.py - evaluate LungBeat against fixed-window segmentation on ICBHI 2017.

Setup (same folder): lbeat_engine.py
Install:  pip install numpy scipy scikit-learn

Usage:
  python lbeat_icbhi_eval.py --data "C:\\path\\to\\ICBHI_final_database"
  python lbeat_icbhi_eval.py --data "..." --max-files 40            # quick test
  python lbeat_icbhi_eval.py --data "..." --jobs 4 --denoise phase  # parallel + denoising
  python lbeat_icbhi_eval.py --data "..." --cache results.pkl       # reuse extracted features

Dataset layout expected: pairs  <name>.wav  +  <name>.txt, where each txt line is
    start_time  end_time  crackle(0/1)  wheeze(0/1)
and the filename starts with the patient id (e.g. 101_1b1_Al_sc_Meditron.wav).

What it reports
  1. Segmentation: how well LungBeat's breath boundaries match the annotated
     respiratory cycles, versus fixed 2/5/8 s windows (boundary distance and
     the % of annotated cycles cut by a window boundary).
  2. Classification (normal / crackle / wheeze / both), patient-wise
     cross-validation, SAME classifier for every method, reported as the
     ICBHI score = (Sensitivity + Specificity) / 2:
        - Fixed 2 s / 5 s / 8 s windows
        - LungBeat segments + generic features   (isolates the segmentation effect)
        - LungBeat segments + phase-aware features (full LungBeat)
        - Annotated cycles (oracle reference, uses the expert boundaries)
"""
import argparse
import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from math import gcd

import numpy as np
from scipy import signal
from scipy.io import wavfile

import lbeat_engine as lb

BANDS = np.geomspace(100, 1800, 9)          # 8 log-spaced bands
FIXED = (2.0, 5.0, 8.0)
BEAT_KEYS = ["duration", "t_insp", "t_exp", "ie_ratio", "crackles_early_insp",
             "crackles_mid_insp", "crackles_late_insp", "crackles_exp",
             "wheeze_dur", "wheeze_freq", "event_density"]
METHODS = ["Fixed 2 s", "Fixed 5 s", "Fixed 8 s", "LungBeat segs + generic feats",
           "LungBeat full (phase-aware)", "Annotated cycles (oracle)"]


# ------------------------------------------------------------------ I/O ------
def load_wav(path):
    sr, x = wavfile.read(path)
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(1)
    x -= x.mean()
    x /= x.std() + 1e-12
    if sr != lb.FS:
        g = gcd(lb.FS, sr)
        x = signal.resample_poly(x, lb.FS // g, sr // g)
    return x


def load_ann(path):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 4:
                rows.append((float(p[0]), float(p[1]), int(float(p[2])), int(float(p[3]))))
    return np.array(rows).reshape(-1, 4)


# ------------------------------------------------------------ features -------
def logbands(x):
    f, _, S = signal.spectrogram(x, lb.FS, window="hann", nperseg=lb.NPER,
                                 noverlap=lb.NPER - lb.HOP, mode="psd")
    return np.stack([np.log10(S[(f >= lo) & (f < hi)].sum(0) + 1e-12)
                     for lo, hi in zip(BANDS[:-1], BANDS[1:])], 1)


def generic(t0, t1, ctx):
    tt = ctx["tt"]
    m = (tt >= t0) & (tt < t1)
    if m.sum() < 5:
        return None
    B, wdb, env = ctx["B"][m], ctx["wdb"][m], ctx["env"][m]
    d = t1 - t0
    n_c = ((ctx["crk_all"] >= t0) & (ctx["crk_all"] < t1)).sum()
    return np.concatenate([B.mean(0), B.std(0), B.max(0),
                           [d, n_c / d, (wdb > lb.Cfg.wz_thr).mean(), wdb.max(),
                            env.mean(), env.std()]])


def lungbeat_feats(b, out, ctx, g):
    v = lb.beat_vectors([b], out["crackles"], out["wheezes"])[0]
    per = []
    for ph in (0, 2):                     # per-phase spectra: inspiration / expiration
        m = (ctx["tt"] >= b["onset"]) & (ctx["tt"] < b["end"]) & (out["labels"] == ph)
        per.append(ctx["B"][m].mean(0) if m.sum() >= 2 else np.full(len(BANDS) - 1, np.nan))
    return np.concatenate([g, [v[k] for k in BEAT_KEYS], *per])


def seg_label(t0, t1, ann, min_ov=0.2):
    """0 normal, 1 crackle, 2 wheeze, 3 both; None if segment is not annotated."""
    c = w = 0
    covered = False
    for s, e, cr, wh in ann:
        if min(e, t1) - max(s, t0) >= min_ov:
            covered = True
            c |= int(cr)
            w |= int(wh)
    return (c + 2 * w) if covered else None


# ----------------------------------------------------------- per file --------
def process_file(args):
    wav, mode = args
    try:
        ann = load_ann(wav[:-4] + ".txt")
        x = load_wav(wav)
        if len(ann) == 0 or len(x) < 8 * lb.FS:
            return None
        if mode == "none":
            fr = lb.frontend(x)
            xin = x
        else:
            xd = lb.denoise(x)
            fr = lb.frontend(xd, x_crk=x) if mode == "phase" else lb.frontend(xd)
            xin = xd
        out = lb.run_lungbeat(xin, lb.Cfg(), True, True, fr)
        ctx = dict(tt=fr["tt"], B=logbands(x), wdb=fr["wdb"], env=fr["env"],
                   crk_all=fr["ct"][fr["cs"] > lb.Cfg.crk_thr])
        dur = len(x) / lb.FS
        pid = int(os.path.basename(wav).split("_")[0])
        rows = {m: [] for m in METHODS}

        def add(method, t0, t1, extra=None):
            y = seg_label(t0, t1, ann)
            g = generic(t0, t1, ctx)
            if y is None or g is None:
                return
            rows[method].append((g if extra is None else extra(g), y))

        for L, name in zip(FIXED, METHODS[:3]):
            for t0 in np.arange(0, dur - L + 1e-9, L):
                add(name, t0, t0 + L)
        for b in out["breaths"]:
            add(METHODS[3], b["onset"], b["end"])
            add(METHODS[4], b["onset"], b["end"], lambda g, b=b: lungbeat_feats(b, out, ctx, g))
        for s, e, _, _ in ann:
            add(METHODS[5], s, e)

        # ---- segmentation metrics vs annotated cycles
        starts, ends = ann[:, 0], ann[:, 1]
        on = np.array([b["onset"] for b in out["breaths"]])
        bd = np.array([[b["onset"], b["exp_start"]] for b in out["breaths"]]).ravel()
        seg = dict(n_cycles=len(ann), n_breaths=len(on),
                   n_refined=sum(b.get('refined', False) for b in out['breaths']))
        seg["lb_err_onset"] = [np.min(np.abs(on - s)) for s in starts] if len(on) else []
        seg["lb_err_anyb"] = [np.min(np.abs(bd - s)) for s in starts] if len(bd) else []
        es = np.array([b["exp_start"] for b in out["breaths"]])
        seg["lb_err_exps"] = [np.min(np.abs(es - s)) for s in starts] if len(es) else []
        seg["med_on"] = float(np.median(seg["lb_err_onset"])) if len(on) else np.nan
        seg["med_es"] = float(np.median(seg["lb_err_exps"])) if len(es) else np.nan
        # null model: same boundaries, annotated starts shifted by a random offset
        rng = np.random.default_rng(pid)
        Tm = float(np.median([b["end"] - b["onset"] for b in out["breaths"]])) if len(on) else 3.0
        sh = starts + rng.uniform(0, Tm, size=len(starts))
        seg["null_onset"] = [np.min(np.abs(on - s)) for s in sh] if len(on) else []
        seg["null_anyb"] = [np.min(np.abs(bd - s)) for s in sh] if len(bd) else []
        cov = []
        for s, e in zip(starts, ends):
            ov = sum(max(0, min(e, b["end"]) - max(s, b["onset"])) for b in out["breaths"])
            cov.append(ov / max(e - s, 1e-6))
        seg["lb_cov"] = cov
        for L in FIXED:
            seg[f"fx{L}_dist"] = list(np.abs(starts - np.round(starts / L) * L))
            seg[f"fx{L}_cut"] = list(np.floor(starts / L) != np.floor((ends - 1e-6) / L))
        return dict(file=os.path.basename(wav), pid=pid, rows=rows, seg=seg)
    except Exception as ex:                                  # keep going on bad files
        print(f"  [skip] {os.path.basename(wav)}: {ex}", file=sys.stderr)
        return None


# ----------------------------------------------------------- reporting -------
def report_segmentation(results):
    S = [r["seg"] for r in results]
    cat = lambda k: np.concatenate([np.asarray(s[k], float) for s in S])
    print("\n=== SEGMENTATION vs annotated respiratory cycles ===")
    print(f"recordings: {len(S)}, annotated cycles: {sum(s['n_cycles'] for s in S)}, "
          f"LungBeat breaths: {sum(s['n_breaths'] for s in S)} "
          f"({sum(s['n_refined'] for s in S)} snapped to envelope valleys, rest from tracker phase)")
    for key, lab in (("lb_err_onset", "LungBeat breath onset  -> annotated cycle start"),
                     ("lb_err_exps", "LungBeat insp->exp point -> annotated cycle start"),
                     ("lb_err_anyb", "LungBeat any boundary    -> annotated cycle start"),
                     ("null_onset", "NULL (random shift)  onset   -> annotated cycle start"),
                     ("null_anyb", "NULL (random shift)  any bnd -> annotated cycle start")):
        e = cat(key)
        print(f"{lab}: median {np.median(e)*1000:5.0f} ms | within 0.3 s {np.mean(e<0.3)*100:4.0f}% "
              f"| within 0.5 s {np.mean(e<0.5)*100:4.0f}%")
    mo = np.array([x["med_on"] for x in S])
    me = np.array([x["med_es"] for x in S])
    ok = ~(np.isnan(mo) | np.isnan(me))
    mo, me = mo[ok], me[ok]
    a_on, a_es = mo < 0.35, me < 0.35
    print("\nPER-RECORDING ORIENTATION CHECK (median error < 0.35 s counts as aligned):")
    print(f"  aligned via breath onset only:        {np.mean(a_on & ~a_es)*100:4.0f}% of recordings")
    print(f"  aligned via insp->exp point only:     {np.mean(~a_on & a_es)*100:4.0f}% of recordings")
    print(f"  aligned via both (short cycles):      {np.mean(a_on & a_es)*100:4.0f}% of recordings")
    print(f"  aligned via neither:                  {np.mean(~a_on & ~a_es)*100:4.0f}% of recordings")
    print("  (if the first two are both large, the tracker locks onto opposite phases in different recordings)\n")
    print(f"annotated cycles >=50% covered by a LungBeat breath: {np.mean(cat('lb_cov')>=0.5)*100:.0f}%")
    for L in FIXED:
        d, c = cat(f"fx{L}_dist"), cat(f"fx{L}_cut")
        print(f"Fixed {L:.0f} s windows: median boundary->cycle-start {np.median(d)*1000:5.0f} ms | "
              f"within 0.3 s {np.mean(d<0.3)*100:4.0f}% | annotated cycles cut by a boundary {np.mean(c)*100:4.0f}%")


def icbhi_score(y, p):
    sp = np.mean(p[y == 0] == 0) if (y == 0).any() else np.nan
    ab = y > 0
    se = np.mean(p[ab] == y[ab]) if ab.any() else np.nan
    return se, sp, (se + sp) / 2


def report_classification(results, seed=0):
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.model_selection import GroupKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline
    except ImportError:
        print("\n(scikit-learn missing: pip install scikit-learn to get classification results)")
        return
    print("\n=== CLASSIFICATION (4 classes, patient-wise 5-fold CV, same Random Forest) ===")
    print(f"{'method':32s} {'segments':>8s} {'Se':>6s} {'Sp':>6s} {'ICBHI score':>11s}")
    for m in METHODS:
        X, y, g = [], [], []
        for r in results:
            for feat, lab in r["rows"][m]:
                X.append(feat)
                y.append(lab)
                g.append(r["pid"])
        if len(y) < 50 or len(set(g)) < 5:
            print(f"{m:32s} too few segments ({len(y)})")
            continue
        X, y, g = np.array(X), np.array(y), np.array(g)
        clf = make_pipeline(SimpleImputer(strategy="median"),
                            RandomForestClassifier(300, class_weight="balanced_subsample",
                                                   random_state=seed, n_jobs=-1))
        p = cross_val_predict(clf, X, y, groups=g, cv=GroupKFold(5))
        se, sp, sc = icbhi_score(y, p)
        print(f"{m:32s} {len(y):8d} {se:6.3f} {sp:6.3f} {sc:11.3f}")
    print("\nNote: fixed windows and LungBeat breaths are scored against the same expert labels")
    print("(a segment is abnormal if it overlaps an abnormal annotated cycle by >= 0.2 s).")


def main():
    print("using LungBeat module:", lb.__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database\Respiratory_Sound_Database\audio_and_txt_files", help="folder with ICBHI .wav/.txt files")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--denoise", choices=["none", "phase", "all"], default="none")
    ap.add_argument("--cache", default="")
    a = ap.parse_args()

    if a.cache and os.path.exists(a.cache):
        results = pickle.load(open(a.cache, "rb"))
        print(f"loaded {len(results)} cached recordings from {a.cache}")
    else:
        wavs = sorted(w for w in glob.glob(os.path.join(a.data, "*.wav"))
                      if os.path.exists(w[:-4] + ".txt"))
        if a.max_files:
            rng = np.random.default_rng(0)
            wavs = sorted(rng.choice(wavs, min(a.max_files, len(wavs)), replace=False))
        print(f"{len(wavs)} recordings, denoise={a.denoise}, jobs={a.jobs}")
        if not wavs:
            sys.exit("No .wav/.txt pairs found - check --data")
        jobs = [(w, a.denoise) for w in wavs]
        results = []
        if a.jobs > 1:
            with ProcessPoolExecutor(a.jobs) as ex:
                for i, r in enumerate(ex.map(process_file, jobs), 1):
                    results.append(r)
                    if i % 20 == 0:
                        print(f"  {i}/{len(jobs)}")
        else:
            for i, j in enumerate(jobs, 1):
                results.append(process_file(j))
                if i % 20 == 0:
                    print(f"  {i}/{len(jobs)}")
        results = [r for r in results if r]
        if not results:
            sys.exit('No recording could be processed - see [skip] messages above')
        if a.cache:
            pickle.dump(results, open(a.cache, "wb"))
    report_segmentation(results)
    report_classification(results)


if __name__ == "__main__":
    main()
