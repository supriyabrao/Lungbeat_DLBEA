#!/usr/bin/env python3
"""Three learning paradigms for lung-sound segmentation/selection, benchmarked against fixed windows.

Uses the feature extraction in dass.py (keep both files in the same folder).

Paradigms
  Unsupervised   : MiniBatchKMeans on dense-window features (NO labels) learns acoustic prototypes;
                   each recording becomes a histogram over prototypes ("bag of acoustic words").
  Supervised     : RandomForest on recording-level features
                     dense_stats  = mean/std/max/p90 of window features
                     unsup_boaw   = prototype histogram only
                     hybrid       = dense_stats + prototype histogram
  Reinforcement  : REINFORCE learns a window-selection policy (which windows to keep) from reward =
                   log p(true class) of a classifier on the pooled selected windows. Policy and
                   classifier are fit only on training patients of each fold.

Baselines with identical folds/metrics: fixed_1s (non-overlapping 1 s windows, uniform vote) and
whole_recording. Patient-wise StratifiedGroupKFold; patient-cluster bootstrap CIs.
Only a CI that excludes 0 supports a claim of being better than fixed windows.

Dependencies: numpy, scipy, pandas, soundfile, scikit-learn, dass.py
"""
from __future__ import annotations
import argparse, json, re, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dass  # noqa: E402

METHODS = ["fixed_1s", "whole_recording", "dense_stats", "unsup_boaw", "hybrid", "rl_select"]


def boaw(F, km, sc):
    if not len(F):
        return np.zeros(km.n_clusters)
    lab = km.predict(sc.transform(np.nan_to_num(F)))
    return np.bincount(lab, minlength=km.n_clusters) / len(lab)


def pool(Z, m):
    """Mean+max over selected windows (Z standardized windows, m boolean mask)."""
    S = Z[m] if m.any() else Z
    return np.concatenate([S.mean(0), S.max(0)])


class RLSelector:
    """Bernoulli window-selection policy trained with REINFORCE; classifier is multinomial LR."""

    def __init__(self, n_feat, n_cls, epochs=40, lr=0.05, seed=0):
        self.rng = np.random.default_rng(seed)
        self.w = np.zeros(n_feat)
        self.b = 0.0
        self.K, self.epochs, self.lr = n_cls, epochs, lr
        self.clf = None

    def probs(self, Z):
        return 1.0 / (1.0 + np.exp(-np.clip(Z @ self.w + self.b, -20, 20)))

    def fit(self, Zs, y):
        n = len(Zs)
        baseline = 0.0
        for ep in range(self.epochs):
            P = [self.probs(Z) for Z in Zs]
            M = [self.rng.random(len(p)) < p for p in P]
            X = np.array([pool(Z, m) for Z, m in zip(Zs, M)])
            if len(set(y)) < 2:
                return self
            clf = LogisticRegression(C=0.3, max_iter=300).fit(X, y)
            pt = clf.predict_proba(X)[np.arange(n), np.searchsorted(clf.classes_, y)]
            r = np.log(pt + 1e-6)
            baseline = r.mean() if ep == 0 else 0.9 * baseline + 0.1 * r.mean()
            gw, gb = np.zeros_like(self.w), 0.0
            for Z, p, m, ri in zip(Zs, P, M, r):
                d = (m.astype(float) - p)
                gw += (ri - baseline) * (Z.T @ d) / len(p)
                gb += (ri - baseline) * d.sum() / len(p)
            self.w += self.lr * gw / n * 10
            self.b += self.lr * gb / n * 10
        P = [self.probs(Z) for Z in Zs]
        X = np.array([pool(Z, p > 0.5) for Z, p in zip(Zs, P)])
        self.clf = LogisticRegression(C=0.3, max_iter=300).fit(X, y)
        return self

    def predict(self, Z):
        p = self.probs(Z)
        m = p > 0.5
        if not m.any():
            m = p >= np.sort(p)[max(0, len(p) - max(3, len(p) // 4))]
        pr = self.clf.predict_proba(pool(Z, m)[None, :])[0]
        full = np.zeros(self.K); full[self.clf.classes_] = pr
        return int(full.argmax())

def boot_all_seeds(y, all_preds, groups, a_, b_, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    def ba(sel, m):
        return np.mean([balanced_accuracy_score(y[sel], P[m][sel]) for P in all_preds])
    allv = np.arange(len(y))
    d0 = ba(allv, a_) - ba(allv, b_)          # observed difference over all seeds
    ds = []
    for _ in range(n_boot):
        gs = rng.choice(ug, len(ug), replace=True)
        sel = np.concatenate([idx[g] for g in gs])
        ds.append(ba(sel, a_) - ba(sel, b_))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return float(d0), float(lo), float(hi)
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--label-from", choices=["folder", "filename"], default="folder")
    ap.add_argument("--patient-regex", default=r"(P\d+)")
    ap.add_argument("--highpass", type=float, default=100.0)
    ap.add_argument("--win", type=float, default=0.5)
    ap.add_argument("--hop", type=float, default=0.125)
    ap.add_argument("--clusters", type=int, default=20)
    ap.add_argument("--rl-epochs", type=int, default=40)
    ap.add_argument("--trees", type=int, default=300)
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
    rows, feats = [], {k: {} for k in ["dense", "fixed_1s", "whole_recording"]}
    for k, p in enumerate(files, 1):
        try:
            f = dass.featurize(p, args)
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
    df = pd.DataFrame(rows)
    classes = sorted(df.label.unique())
    if len(classes) < 2:
        raise SystemExit(f"Need >= 2 classes, found {classes}")
    K = len(classes)
    y = df.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
    groups, recs = df.group.to_numpy(), df.rec.tolist()
    print("\nClasses (recordings / patients):")
    for c in classes:
        s = df[df.label == c]
        print(f"  {c}: {len(s)} / {s.group.nunique()}")

    warnings.filterwarnings("ignore")
    per_seed = {m: [] for m in METHODS}
    seed0 = {}
    all_preds = []
    for seed in range(args.seeds):
        cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=seed)
        preds = {m: np.zeros(len(recs), dtype=int) for m in METHODS}
        for tr, te in cv.split(np.zeros(len(recs)), y, groups):
            maj = int(np.bincount(y[tr], minlength=K).argmax())
            # baselines
            for m, key in [("fixed_1s", "fixed_1s"), ("whole_recording", "whole_recording")]:
                X, Y, _ = dass.stack(feats[key], tr, recs, y)
                mdl = dass.new_rf(seed, args.trees).fit(X, Y) if len(set(Y)) > 1 else None
                for i in te:
                    F = np.nan_to_num(feats[key][recs[i]])
                    preds[m][i] = maj if (mdl is None or not len(F)) else int(dass.proba_full(mdl, F, K).mean(0).argmax())
            # unsupervised prototypes (no labels used)
            Xw, _, _ = dass.stack(feats["dense"], tr, recs, y)
            sc = StandardScaler().fit(Xw)
            km = MiniBatchKMeans(n_clusters=args.clusters, random_state=seed, n_init=3, batch_size=2048).fit(sc.transform(Xw))
            H = {i: boaw(feats["dense"][recs[i]], km, sc) for i in list(tr) + list(te)}
            S = {i: dass.rec_stats(feats["dense"][recs[i]]) for i in list(tr) + list(te)}
            for m, fn in [("dense_stats", lambda i: S[i]), ("unsup_boaw", lambda i: H[i]),
                          ("hybrid", lambda i: np.concatenate([S[i], H[i]]))]:
                mdl = dass.new_rf(seed, args.trees).fit(np.array([fn(i) for i in tr]), y[tr]) if len(set(y[tr])) > 1 else None
                for i in te:
                    preds[m][i] = maj if mdl is None else int(dass.proba_full(mdl, fn(i)[None, :], K)[0].argmax())
            # reinforcement-learned window selection
            Zs_tr = [sc.transform(np.nan_to_num(feats["dense"][recs[i]])) for i in tr if len(feats["dense"][recs[i]])]
            y_tr = np.array([y[i] for i in tr if len(feats["dense"][recs[i]])])
            rl = RLSelector(Xw.shape[1], K, epochs=args.rl_epochs, seed=seed).fit(Zs_tr, y_tr) if len(set(y_tr)) > 1 else None
            for i in te:
                F = feats["dense"][recs[i]]
                preds["rl_select"][i] = maj if (rl is None or rl.clf is None or not len(F)) else rl.predict(sc.transform(np.nan_to_num(F)))
        for m in METHODS:
            all_preds.append({m: p.copy() for m, p in preds.items()})
            per_seed[m].append((balanced_accuracy_score(y, preds[m]), f1_score(y, preds[m], average="macro")))
        if seed == 0:
            seed0 = preds
        print(f"seed {seed} done")

    summary = {"classes": classes, "recordings": len(recs), "patients": int(df.group.nunique()),
               "chance_balanced_accuracy": 1.0 / K, "methods": {}, "bootstrap_diffs": {}}
    print("\nRecording-level balanced accuracy / macro-F1, patient-wise CV (mean +/- sd over seeds):")
    for m in METHODS:
        a = np.array(per_seed[m])
        summary["methods"][m] = {"balanced_accuracy": float(a[:, 0].mean()), "bal_acc_sd": float(a[:, 0].std()),
                                 "macro_f1": float(a[:, 1].mean()), "macro_f1_sd": float(a[:, 1].std())}
        print(f"  {m:16s} {a[:,0].mean():.3f}+/-{a[:,0].std():.3f}   {a[:,1].mean():.3f}+/-{a[:,1].std():.3f}")
    print(f"  (chance = {1.0/K:.3f})\n\nPatient-cluster bootstrap, balanced-accuracy difference (seed 0):")
    for a_ in ["dense_stats", "unsup_boaw", "hybrid", "rl_select"]:
        for b_ in ["fixed_1s", "whole_recording"]:
            d, lo, hi = boot_all_seeds(y, all_preds, groups, a_, b_, args.bootstrap)
            summary["bootstrap_diffs"][f"{a_}_minus_{b_}"] = {"diff": d, "ci95": [lo, hi], "ci_excludes_zero": bool(lo > 0 or hi < 0)}
            print(f"  {a_} - {b_}: {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]" + ("  <- excludes 0" if lo > 0 or hi < 0 else ""))
    pd.DataFrame({**df.to_dict("list"), **{f"pred_{m}": [classes[i] for i in seed0[m]] for m in METHODS}}).to_csv(out / "oof_predictions_seed0.csv", index=False)
    (out / "ai_hybrid_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
