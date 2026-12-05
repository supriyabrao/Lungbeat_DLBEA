#!/usr/bin/env python3
"""DASS: Discriminative Adaptive Segment Selection, benchmarked against fixed segmentation.

Problem with fixed windows: every window gets equal say, although most windows of a lung
recording are rumble, heart sound or noise. DASS learns which windows carry class evidence,
using only recording-level labels (multiple-instance learning style), then pools only those.

Pipeline (all learning happens inside the training patients of each fold):
  1. Preprocess: mono, high-pass (default 100 Hz, removes rumble/heart), per-recording scale normalisation.
  2. Dense candidate windows (default 0.5 s, hop 0.125 s) with spectral + tonal (wheeze-oriented) +
     recording-relative energy features.
  3. Window classifier trained with recording labels. Honest per-window confidence for training windows
     comes from an inner patient-wise CV. Per recording, only the top fraction of windows by
     p(true class) is kept; the final classifier is retrained on those selected windows.
  4. Test time (no labels): score every window, keep the top fraction by confidence, average their
     probabilities -> recording prediction.

Methods compared with the same features, classifier family, folds and recording-level metrics:
  fixed_1s         non-overlapping 1 s windows, uniform pooling
  whole_recording  one window = whole recording
  dense_stats      recording-level statistics (mean/std/max/p90) of dense-window features -> one classifier row per recording
  dense_uniform    dense windows, all used for training, uniform pooling (isolates the value of selection)
  dass_train_sel   selection at training only, uniform pooling at test
  dass             selection at training and confidence-top-fraction pooling at test

Labels: folder directly containing each WAV (or --label-from filename). Patient: 'P<digits>' in the file name.
A claim of superiority requires the patient-cluster bootstrap CI of the difference to exclude zero.

Dependencies: numpy, scipy, pandas, soundfile, scikit-learn
"""
from __future__ import annotations
import argparse, json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

EPS = 1e-12
METHODS = ["fixed_1s", "whole_recording", "dense_uniform", "dense_stats", "dass_train_sel", "dass"]
BANDS = [100, 200, 300, 450, 700, 1000, 1500, 2000, 1e9]


def preprocess(x, sr, hp):
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = x - x.mean()
    if hp > 0 and hp < sr / 2 * 0.9 and len(x) > 64:
        sos = signal.butter(4, hp, btype="highpass", fs=sr, output="sos")
        try:
            x = signal.sosfiltfilt(sos, x)
        except ValueError:
            x = signal.sosfilt(sos, x)
    scale = 1.4826 * np.median(np.abs(x - np.median(x))) + EPS
    return x / scale


def win_features(z, sr, ref_rms):
    n = len(z)
    rms = float(np.sqrt(np.mean(z * z) + EPS))
    p = np.abs(np.fft.rfft(z * np.hanning(n))) ** 2
    f = np.fft.rfftfreq(n, 1.0 / sr)
    tot = float(p.sum()) + EPS
    bands = [float(p[(f >= lo) & (f < hi)].sum()) for lo, hi in zip(BANDS[:-1], BANDS[1:])]
    btot = sum(bands) + EPS
    cen = float((f * p).sum() / tot)
    bw = float(np.sqrt((((f - cen) ** 2) * p).sum() / tot))
    cum = np.cumsum(p) / tot
    roll = float(f[min(len(f) - 1, int(np.searchsorted(cum, 0.85)))])
    flat = float(np.exp(np.mean(np.log(p + 1e-20))) / (np.mean(p) + 1e-20))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(z)))))
    m = (f >= 100) & (f <= min(1000, sr / 2))
    if m.sum() > 3:
        pb = p[m]
        k = int(np.argmax(pb))
        prom = 10 * np.log10((pb[k] + EPS) / (np.median(pb) + EPS))
        peak_f = float(f[m][k])
        lo, hi = max(0, k - 12), min(len(pb), k + 13)
        peak_frac = float(pb[lo:hi].sum() / (pb.sum() + EPS))
    else:
        prom, peak_f, peak_frac = 0.0, 0.0, 0.0
    return [20 * np.log10(rms), 20 * np.log10(rms / ref_rms), np.max(np.abs(z)) / rms, zcr, cen, bw, roll,
            flat, prom, peak_f, peak_frac] + [np.log10(b / btot + 1e-6) for b in bands]


def windows(n, sr, win_s, hop_s, min_s):
    w, h = int(round(win_s * sr)), max(1, int(round(hop_s * sr)))
    st = list(range(0, max(1, n - w + 1), h)) if n >= w else []
    out = [(s, s + w) for s in st]
    if not out and n >= int(min_s * sr):
        out = [(0, n)]
    return out


def featurize(path, args):
    x, sr = sf.read(str(path), always_2d=False)
    x = preprocess(x, sr, args.highpass)
    n = len(x)
    if n < int(0.1 * sr):
        raise ValueError("too short")
    hop_n = int(0.05 * sr)
    ref = np.median([np.sqrt(np.mean(x[i:i + hop_n * 5] ** 2) + EPS) for i in range(0, max(1, n - hop_n * 5), hop_n * 5)] or [1.0])
    ref = max(float(ref), 1e-6)

    def feats(ivs):
        return np.array([win_features(x[a:b], sr, ref) for a, b in ivs]) if ivs else np.zeros((0, 19))

    return {"dense": feats(windows(n, sr, args.win, args.hop, 0.1)),
            "fixed_1s": feats(windows(n, sr, 1.0, 1.0, 0.5)),
            "whole_recording": feats([(0, n)])}


def rec_stats(F):
    F = np.nan_to_num(F)
    if not len(F):
        return np.zeros(19 * 4)
    return np.concatenate([F.mean(0), F.std(0), F.max(0), np.percentile(F, 90, axis=0)])


def new_rf(seed, trees):
    return RandomForestClassifier(n_estimators=trees, class_weight="balanced_subsample",
                                  min_samples_leaf=3, n_jobs=-1, random_state=seed)


def stack(feats_by_rec, idx, recs, y):
    X, Y, R = [], [], []
    for i in idx:
        F = feats_by_rec[recs[i]]
        if len(F):
            X.append(F); Y += [y[i]] * len(F); R += [i] * len(F)
    if not X:
        return np.zeros((0, 19)), np.array([]), np.array([])
    return np.nan_to_num(np.vstack(X)), np.array(Y), np.array(R)


def proba_full(clf, X, K):
    pr = clf.predict_proba(X)
    full = np.zeros((len(X), K)); full[:, clf.classes_] = pr
    return full


def select_windows(dense, recs, y, groups, tr, K, seed, args):
    """Keep, per training recording, the top fraction of windows by honest p(true class)."""
    X, Y, R = stack(dense, tr, recs, y)
    p_true = np.zeros(len(Y))
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    tr = np.asarray(tr)
    for a, b in inner.split(np.zeros(len(tr)), y[tr], groups[tr]):
        ia, ib = set(tr[a]), set(tr[b])
        ma = np.array([r in ia for r in R]); mb = np.array([r in ib for r in R])
        if len(set(Y[ma])) < 2 or not mb.any():
            p_true[mb] = 1.0 / K
            continue
        clf = new_rf(seed, args.inner_trees).fit(X[ma], Y[ma])
        p_true[mb] = proba_full(clf, X[mb], K)[np.arange(mb.sum()), Y[mb]]
    keep = np.zeros(len(Y), dtype=bool)
    for r in np.unique(R):
        ix = np.flatnonzero(R == r)
        k = max(args.min_windows, int(np.ceil(args.keep_train * len(ix))))
        keep[ix[np.argsort(-p_true[ix])[:k]]] = True
    return X[keep], Y[keep]


def boot_diff(y, preds, groups, a, b, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    d = []
    for _ in range(n_boot):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])
        d.append(balanced_accuracy_score(y[s], preds[a][s]) - balanced_accuracy_score(y[s], preds[b][s]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(np.mean(d)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--label-from", choices=["folder", "filename"], default="folder")
    ap.add_argument("--patient-regex", default=r"(P\d+)")
    ap.add_argument("--highpass", type=float, default=100.0)
    ap.add_argument("--win", type=float, default=0.5)
    ap.add_argument("--hop", type=float, default=0.125)
    ap.add_argument("--keep-train", type=float, default=0.5, help="fraction of windows kept per training recording")
    ap.add_argument("--keep-test", type=float, default=0.5, help="fraction of most-confident windows pooled at test")
    ap.add_argument("--min-windows", type=int, default=3)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--inner-trees", type=int, default=100)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.input).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".wav" and out not in p.parents)
    if args.limit > 0:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"No WAV files under {root}")

    rows, feats = [], {m: {} for m in ["dense", "fixed_1s", "whole_recording"]}
    for k, p in enumerate(files, 1):
        try:
            f = featurize(p, args)
        except Exception as e:
            print(f"skip {p.name}: {e!r}"); continue
        label = p.parent.name if args.label_from == "folder" else re.split(r"[_\d]", p.stem)[0]
        m = re.match(args.patient_regex, p.stem)
        rid = str(p.relative_to(root))
        rows.append({"rec": rid, "label": label, "group": f"{label}|{m.group(1) if m else p.stem}"})
        for key in feats:
            feats[key][rid] = f[key]
        if k % 100 == 0:
            print(f"features: {k}/{len(files)}")
    recs_df = pd.DataFrame(rows)
    classes = sorted(recs_df.label.unique())
    if len(classes) < 2:
        raise SystemExit(f"Need >= 2 classes, found {classes}")
    K = len(classes)
    y = recs_df.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
    groups = recs_df.group.to_numpy()
    recs = recs_df.rec.tolist()
    print("\nClasses (recordings / patients):")
    for c in classes:
        s = recs_df[recs_df.label == c]
        print(f"  {c}: {len(s)} / {s.group.nunique()}")

    warnings.filterwarnings("ignore")
    per_seed = {m: [] for m in METHODS}
    seed0 = {}
    for seed in range(args.seeds):
        cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=seed)
        preds = {m: np.zeros(len(recs), dtype=int) for m in METHODS}
        for tr, te in cv.split(np.zeros(len(recs)), y, groups):
            majority = int(np.bincount(y[tr], minlength=K).argmax())
            # baselines and dense_uniform
            models = {}
            for m, key in [("fixed_1s", "fixed_1s"), ("whole_recording", "whole_recording"), ("dense_uniform", "dense")]:
                X, Y, _ = stack(feats[key], tr, recs, y)
                models[m] = new_rf(seed, args.trees).fit(X, Y) if len(set(Y)) > 1 else None
            Xst = np.array([rec_stats(feats["dense"][recs[i]]) for i in tr])
            stat_clf = new_rf(seed, args.trees).fit(Xst, y[tr]) if len(set(y[tr])) > 1 else None
            Xs, Ys = select_windows(feats["dense"], recs, y, groups, tr, K, seed, args)
            sel = new_rf(seed, args.trees).fit(Xs, Ys) if len(set(Ys)) > 1 else None
            for i in te:
                for m, key in [("fixed_1s", "fixed_1s"), ("whole_recording", "whole_recording"), ("dense_uniform", "dense")]:
                    F = np.nan_to_num(feats[key][recs[i]])
                    preds[m][i] = majority if (models[m] is None or not len(F)) else int(proba_full(models[m], F, K).mean(0).argmax())
                D = np.nan_to_num(feats["dense"][recs[i]])
                preds["dense_stats"][i] = majority if stat_clf is None else int(proba_full(stat_clf, rec_stats(D)[None, :], K)[0].argmax())
                if sel is None or not len(D):
                    preds["dass_train_sel"][i] = preds["dass"][i] = majority
                    continue
                P = proba_full(sel, D, K)
                preds["dass_train_sel"][i] = int(P.mean(0).argmax())
                conf = P.max(axis=1)
                k = max(1, int(np.ceil(args.keep_test * len(P))))
                preds["dass"][i] = int(P[np.argsort(-conf)[:k]].mean(0).argmax())
        for m in METHODS:
            per_seed[m].append((balanced_accuracy_score(y, preds[m]), f1_score(y, preds[m], average="macro")))
        if seed == 0:
            seed0 = preds
        print(f"seed {seed} done")

    summary = {"classes": classes, "recordings": len(recs), "patients": int(recs_df.group.nunique()),
               "chance_balanced_accuracy": 1.0 / K, "methods": {}, "bootstrap_diffs": {}}
    print("\nRecording-level balanced accuracy / macro-F1, patient-wise CV (mean +/- sd over seeds):")
    for m in METHODS:
        a = np.array(per_seed[m])
        summary["methods"][m] = {"balanced_accuracy": float(a[:, 0].mean()), "bal_acc_sd": float(a[:, 0].std()),
                                 "macro_f1": float(a[:, 1].mean()), "macro_f1_sd": float(a[:, 1].std())}
        print(f"  {m:16s} {a[:,0].mean():.3f}+/-{a[:,0].std():.3f}   {a[:,1].mean():.3f}+/-{a[:,1].std():.3f}")
    print(f"  (chance = {1.0/K:.3f})\n\nPatient-cluster bootstrap, balanced-accuracy difference (seed 0):")
    for a_, b_ in [("dense_stats", "fixed_1s"), ("dense_stats", "whole_recording"), ("dense_stats", "dense_uniform"), ("dass", "fixed_1s")]:
        d, lo, hi = boot_diff(y, seed0, groups, a_, b_, args.bootstrap)
        summary["bootstrap_diffs"][f"{a_}_minus_{b_}"] = {"diff": d, "ci95": [lo, hi], "ci_excludes_zero": bool(lo > 0 or hi < 0)}
        print(f"  {a_} - {b_}: {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]" + ("  <- excludes 0" if lo > 0 or hi < 0 else ""))
    pd.DataFrame({**recs_df.to_dict("list"), **{f"pred_{m}": [classes[i] for i in seed0[m]] for m in METHODS}}).to_csv(out / "oof_predictions_seed0.csv", index=False)
    (out / "dass_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
