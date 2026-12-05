#!/usr/bin/env python3
"""
lbeat_diagnosis_test.py - do LungBeat's phase features help detect obstructive
disease (COPD / asthma) compared with fixed-window features?

It reuses the cache written by lbeat_icbhi_eval.py (no recomputation):
    python lbeat_icbhi_eval.py --jobs 4 --cache results_v3.pkl     (once)
    python lbeat_diagnosis_test.py --cache results_v3.pkl

Task: one decision per recording, obstructive (COPD or asthma) vs everything
else, patient-wise cross-validation (a patient never appears in train and test),
repeated 5 x with different splits. Segment features are aggregated over each
recording (mean and std), then the same Random Forest is used for every method.

CONFOUND WARNING: in ICBHI, COPD patients are mostly adults while many other
diagnoses are children, so breathing rate or recording device can "diagnose"
age. By default the test is restricted to ADULTS (needs demographic_info.txt).
Use --all-ages to see the confounded version.

Also reported: a DEVICE-ONLY baseline (no audio, just which stethoscope / chest
location) - if it scores like the audio features, the audio features are
probably learning the recording setup, not the disease. Patient-level AUC has a
bootstrap 95% CI over patients, and LungBeat vs fixed windows is a paired
bootstrap difference.
"""
import argparse
import csv
import glob
import os
import pickle
import re
import sys

import numpy as np

DEFAULT_DATA = r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database\Respiratory_Sound_Database\audio_and_txt_files"
OBSTRUCTIVE = {"copd", "asthma"}
# column layout of the 57-d LungBeat feature vector
G, BEAT = 30, slice(30, 41)
INSP, EXP = slice(41, 49), slice(49, 57)


def find_file(names, start):
    base = os.path.abspath(start)
    for _ in range(4):
        for n in names:
            hits = glob.glob(os.path.join(base, "**", n), recursive=True)
            if hits:
                return hits[0]
        base = os.path.dirname(base)
    return None


def load_diagnosis(path):
    d = {}
    with open(path, newline="") as f:
        for line in f:
            p = [x for x in re.split(r"[,\s]+", line.strip()) if x]
            if len(p) >= 2 and p[0].isdigit():
                d[int(p[0])] = p[1].strip().lower()
    return d


def load_ages(path):
    ages = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and p[0].isdigit():
                try:
                    ages[int(p[0])] = float(p[1])
                except ValueError:
                    pass
    return ages


def agg(mat):
    mat = np.asarray(mat, float)
    with np.errstate(all="ignore"):
        return np.concatenate([np.nanmean(mat, 0), np.nanstd(mat, 0)])


def phase_only(v):
    return np.concatenate([v[BEAT], v[INSP] - v[EXP]])


FEATURE_SETS = [
    ("Fixed 2 s windows",                 "Fixed 2 s",                      None),
    ("Fixed 5 s windows",                 "Fixed 5 s",                      None),
    ("LungBeat breaths, generic feats",   "LungBeat segs + generic feats",  None),
    ("LungBeat phase-aware (all)",        "LungBeat full (phase-aware)",    None),
    ("LungBeat phase features only",      "LungBeat full (phase-aware)",    phase_only),
]


def setup_tokens(fname):
    """ICBHI names: <pid>_<rec>_<location>_<mode>_<device>.wav"""
    p = os.path.splitext(fname)[0].split("_")
    return (p[4] if len(p) > 4 else "?"), (p[2] if len(p) > 2 else "?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="results_v3.pkl")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--diag", default="")
    ap.add_argument("--demo", default="")
    ap.add_argument("--all-ages", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()

    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.pipeline import make_pipeline
    except ImportError:
        sys.exit("pip install scikit-learn")

    results = pickle.load(open(a.cache, "rb"))
    diag_path = a.diag or find_file(["patient_diagnosis.csv", "ICBHI_Challenge_diagnosis.txt"], a.data)
    if not diag_path:
        sys.exit("Could not find patient_diagnosis.csv - pass --diag <path>")
    diag = load_diagnosis(diag_path)
    print("diagnosis file:", diag_path)

    ages = {}
    if not a.all_ages:
        demo_path = a.demo or find_file(["demographic_info.txt"], a.data)
        if demo_path:
            ages = load_ages(demo_path)
            print("demographics file:", demo_path)
        else:
            print("WARNING: demographic_info.txt not found -> cannot restrict to adults (pass --demo).")

    keep = [r for r in results if r["pid"] in diag]
    if ages:
        keep = [r for r in keep if ages.get(r["pid"], 0) >= 18]
    from collections import Counter
    pid_y = {r["pid"]: int(diag[r["pid"]] in OBSTRUCTIVE) for r in keep}
    n_pos = sum(v == 1 for v in pid_y.values())
    n_neg = sum(v == 0 for v in pid_y.values())
    print(f"\n{'adults only' if ages else 'ALL AGES (confounded)'}: {len(keep)} recordings | "
          f"obstructive patients {n_pos}, other patients {n_neg}")
    print("diagnoses (patients):", dict(Counter(diag[p] for p in pid_y)))
    if min(n_pos, n_neg) < 5:
        sys.exit("Too few patients in one class for patient-wise cross-validation. "
                 "Try --all-ages (confounded) or a larger cache.")

    # ---- build feature matrices (one row per recording)
    sets = {}
    for name, method, tf in FEATURE_SETS:
        rows = []
        for r in keep:
            segs = [f for f, _ in r["rows"][method]]
            if len(segs) < 2:
                continue
            segs = [tf(x) for x in segs] if tf else segs
            rows.append((r["pid"], agg(segs)))
        sets[name] = rows
    devs = sorted({setup_tokens(r["file"])[0] for r in keep})
    locs = sorted({setup_tokens(r["file"])[1] for r in keep})
    sets["Device only (NO audio)"] = [(r["pid"], np.eye(len(devs))[devs.index(setup_tokens(r["file"])[0])]) for r in keep]
    sets["Device + chest location only (NO audio)"] = [
        (r["pid"], np.concatenate([np.eye(len(devs))[devs.index(setup_tokens(r["file"])[0])],
                                   np.eye(len(locs))[locs.index(setup_tokens(r["file"])[1])]])) for r in keep]

    # ---- cross-validated predictions
    pat_prob, rec_auc = {}, {}
    for name, rows in sets.items():
        g = np.array([p for p, _ in rows])
        X = np.array([f for _, f in rows])
        y = np.array([pid_y[p] for p in g])
        P = np.full((a.reps, len(y)), np.nan)
        aucs = []
        for rep in range(a.reps):
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=rep)
            for tr, te in cv.split(X, y, g):
                if len(set(y[tr])) < 2:
                    continue
                clf = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                    RandomForestClassifier(300, class_weight="balanced_subsample",
                                                           random_state=rep, n_jobs=-1))
                clf.fit(X[tr], y[tr])
                P[rep, te] = clf.predict_proba(X[te])[:, 1]
            ok = ~np.isnan(P[rep])
            if ok.sum() and len(set(y[ok])) == 2:
                aucs.append(roc_auc_score(y[ok], P[rep, ok]))
        rec_auc[name] = (len(y), np.mean(aucs))
        pm = np.nanmean(P, 0)
        d = {}
        for p_, v in zip(g, pm):
            d.setdefault(p_, []).append(v)
        pat_prob[name] = {p_: float(np.nanmean(v)) for p_, v in d.items()}

    common = sorted(set.intersection(*[set(d) for d in pat_prob.values()]))
    yy = np.array([pid_y[p] for p in common])
    PP = {n: np.array([d[p] for p in common]) for n, d in pat_prob.items()}
    rng = np.random.default_rng(0)
    idxs = [rng.integers(0, len(common), len(common)) for _ in range(a.boot)]
    idxs = [i for i in idxs if len(set(yy[i])) == 2]

    print(f"\n{'features':40s} {'rec. AUC':>9s} {'patient-level AUC (95% CI over patients)':>44s}")
    for n in sets:
        pa = roc_auc_score(yy, PP[n])
        ci = np.percentile([roc_auc_score(yy[i], PP[n][i]) for i in idxs], [2.5, 97.5])
        print(f"{n:40s} {rec_auc[n][1]:9.3f} {pa:14.3f}   [{ci[0]:.3f}, {ci[1]:.3f}]")
    print(f"({len(common)} patients: {int(yy.sum())} obstructive, {int((1-yy).sum())} other)")

    print("\nPaired difference in patient-level AUC (A - B), 95% CI over patients:")
    pairs = [("LungBeat breaths, generic feats", "Fixed 5 s windows"),
             ("LungBeat phase-aware (all)", "Fixed 5 s windows"),
             ("LungBeat phase-aware (all)", "LungBeat breaths, generic feats"),
             ("Fixed 5 s windows", "Device only (NO audio)"),
             ("LungBeat phase features only", "Device only (NO audio)")]
    for A, B in pairs:
        diffs = [roc_auc_score(yy[i], PP[A][i]) - roc_auc_score(yy[i], PP[B][i]) for i in idxs]
        d0 = roc_auc_score(yy, PP[A]) - roc_auc_score(yy, PP[B])
        ci = np.percentile(diffs, [2.5, 97.5])
        verdict = "no clear difference" if ci[0] <= 0 <= ci[1] else ("A better" if d0 > 0 else "B better")
        print(f"  {A:34s} - {B:30s} {d0:+.3f}  [{ci[0]:+.3f}, {ci[1]:+.3f}]  {verdict}")
    print("\nIf 'Device only' scores close to the audio features, the audio models are")
    print("largely reading the recording setup, so their AUC is not evidence of disease detection.")


if __name__ == "__main__":
    main()
