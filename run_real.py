"""
LungBeat vs fixed-window segmentation on real datasets.

  ICBHI (wav + txt cycle annotations + diagnosis file):
    python run_real.py --dataset icbhi --root "C:\\...\\audio_and_txt_files" ^
           --diag "C:\\...\\ICBHI_Challenge_diagnosis.txt"

  Folder-labelled (asthma / Bronchial / copd / healthy / pneumonia):
    python run_real.py --dataset folders --root "C:\\...\\Asthma Detection Dataset Version 2"

  RespiratoryDatabase@TR (labels from filename prefix, e.g. H002_L1):
    python run_real.py --dataset tr --root "C:\\...\\RespiratoryDatabase@TR"
    (add --label-map "H:healthy,C:copd" once you know the prefixes)

Features are cached in <dataset>_cache.pkl so re-runs are fast (--no-cache to redo).
"""
import argparse, os, re, pickle, warnings
from collections import Counter
import numpy as np
from scipy.io import wavfile
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight
import lungbeat as lb

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg"}
FIXED_WINDOWS = (2.5, 5.0, 8.0)


# ------------------------------------------------------------------ audio io
def read_audio(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        try:
            fs, x = wavfile.read(path)
            x = x.astype(float)
            return (x.mean(axis=1) if x.ndim > 1 else x), fs
        except Exception:
            pass
    try:                                    # 24-bit wav, mp3, flac ...
        import soundfile as sf
        x, fs = sf.read(path)
        return (x.mean(axis=1) if x.ndim > 1 else x), fs
    except Exception:
        pass
    import librosa
    x, fs = librosa.load(path, sr=None, mono=True)
    return x, fs


def find_audio(root):
    out = []
    for d, _, files in os.walk(root):
        for f in files:
            if os.path.splitext(f)[1].lower() in AUDIO_EXT:
                out.append(os.path.join(d, f))
    return sorted(out)


# ------------------------------------------------------------------ loaders
def load_icbhi(root, diag_path):
    diag = {}
    if diag_path:
        if not os.path.isfile(diag_path):
            raise SystemExit(f"--diag must be a FILE (patient_diagnosis.csv or "
                             f"ICBHI_Challenge_diagnosis.txt), got: {diag_path}")
        with open(diag_path) as f:
            for line in f:
                p = [t for t in re.split(r"[,\s]+", line.strip()) if t]
                if len(p) >= 2 and p[0].isdigit():   # skips any header row
                    diag[p[0]] = p[1]
        print(f"diagnosis file: {len(diag)} patients, "
              f"classes: {dict(Counter(diag.values()))}")
    else:
        print("No --diag given: running segmentation + event checks only.")
    recs = []
    for path in find_audio(root):
        stem = os.path.splitext(os.path.basename(path))[0]
        pid = stem.split("_")[0]
        txt = os.path.splitext(path)[0] + ".txt"
        cycles = np.loadtxt(txt, ndmin=2) if os.path.exists(txt) else np.zeros((0, 4))
        if diag_path and pid not in diag:
            continue
        recs.append(dict(path=path, label=diag.get(pid, "unknown"), group=pid,
                         cycles=cycles))
    return recs


def load_folders(root):
    recs = []
    for path in find_audio(root):
        rel = os.path.relpath(path, root).split(os.sep)
        if len(rel) < 2:
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        # No patient ID known: each file is its own group.  If your filenames
        # carry a patient ID, change `group` here to avoid leakage.
        recs.append(dict(path=path, label=rel[0].lower(), group=stem, cycles=None))
    warnings.warn("folders dataset: no patient IDs, so train/test may share "
                  "patients (optimistic scores). Group by patient if you can.")
    return recs


def load_tr(root, label_map):
    recs = []
    for path in find_audio(root):
        stem = os.path.splitext(os.path.basename(path))[0]
        m = re.match(r"^([A-Za-z]+)(\d+)", stem)
        if not m:
            continue
        prefix = m.group(1).upper()
        label = label_map.get(prefix, prefix)
        recs.append(dict(path=path, label=label, group=m.group(0).upper(), cycles=None))
    print("TR filename prefixes found:", dict(Counter(r["label"] for r in recs)))
    return recs


# ------------------------------------------------------- per-record features
def process_record(rec):
    x, fs = read_audio(rec["path"])
    beats, dbg = lb.lungbeat(x, fs)
    out = dict(path=rec["path"], label=rec["label"], group=rec["group"],
               dur=len(dbg["x"]) / lb.FS, n_beats=len(beats),
               f_lb=lb.recording_features(beats),
               f_fx={w: lb.fixed_window_features(x, fs, win=w) for w in FIXED_WINDOWS},
               beats=[(b.t_start, b.t_end) for b in beats])
    if rec["cycles"] is not None and len(rec["cycles"]):
        xp = dbg["x"]
        crack = lb.detect_crackles(xp, lb.FS) / lb.FS
        wheeze = lb.detect_wheezes(xp, lb.FS)
        flags = []
        for s, e, c, w in rec["cycles"]:
            dc = int(np.any((crack >= s) & (crack < e)))
            dw = int(any(t0 < e and t1 > s for t0, t1, _ in wheeze))
            flags.append((int(c), int(w), dc, dw))
        out["cycle_flags"] = np.array(flags)
        out["gt_cycles"] = [(s, e) for s, e, _, _ in rec["cycles"]]
    return out


# ------------------------------------------------------- segmentation metric
def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def match(pred, gt, thr=0.5):
    used, tp, errs = set(), 0, []
    for g in gt:
        best, bj = 0.0, -1
        for j, p in enumerate(pred):
            if j in used:
                continue
            v = iou(p, g)
            if v > best:
                best, bj = v, j
        if best >= thr:
            tp += 1; used.add(bj)
            errs.append(abs(pred[bj][0] - g[0]))
    return tp, errs


def segmentation_report(results):
    rows = [r for r in results if "gt_cycles" in r]
    if not rows:
        return
    print("\n=== Breath-cycle segmentation vs ICBHI expert cycles (IoU >= 0.5) ===")

    def run(name, getter):
        TP = NP = NG = 0; errs = []
        for r in rows:
            pred = getter(r); gt = r["gt_cycles"]
            tp, e = match(pred, gt)
            TP += tp; NP += len(pred); NG += len(gt); errs += e
        P = TP / max(NP, 1); R = TP / max(NG, 1)
        F = 2 * P * R / max(P + R, 1e-9)
        print(f"{name:20s} precision={P:.3f} recall={R:.3f} F1={F:.3f}  "
              f"onset err={1000 * np.mean(errs) if errs else float('nan'):.0f} ms")

    run("LungBeat", lambda r: r["beats"])
    for w in FIXED_WINDOWS:
        run(f"Fixed {w}s", lambda r, w=w: [(s, s + w) for s in
                                           np.arange(0, r["dur"] - w + 1e-9, w)])


def event_report(results):
    rows = [r["cycle_flags"] for r in results if "cycle_flags" in r]
    if not rows:
        return
    F = np.vstack(rows)
    print("\n=== Event detectors vs ICBHI cycle flags (per annotated cycle) ===")
    for name, gi, di in (("crackle", 0, 2), ("wheeze", 1, 3)):
        g, d = F[:, gi] == 1, F[:, di] == 1
        se = np.sum(g & d) / max(g.sum(), 1)
        sp = np.sum(~g & ~d) / max((~g).sum(), 1)
        print(f"{name:8s} sensitivity={se:.3f} specificity={sp:.3f} "
              f"ICBHI-score={(se + sp) / 2:.3f}  (n_cycles={len(g)}, positives={g.sum()})")


# ----------------------------------------------------------- classification
def cv_eval(X, y, groups, name, classes, seed=0):
    skf = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    pred = np.empty(len(y), dtype=object)
    for tr, te in skf.split(X, y, groups):
        clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=seed)
        clf.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
        pred[te] = clf.predict(X[te])
    print(f"{name:20s} acc={accuracy_score(y, pred):.3f}  "
          f"balanced-acc={balanced_accuracy_score(y, pred):.3f}  "
          f"macro-F1={f1_score(y, pred, average='macro'):.3f}")
    return pred


def classification_report(results, min_groups=5):
    ok = [r for r in results if r["n_beats"] > 0 or True]
    y = np.array([r["label"] for r in ok]); g = np.array([r["group"] for r in ok])
    cnt = {c: len(set(g[y == c])) for c in set(y)}
    keep = [c for c, n in cnt.items() if n >= min_groups]
    dropped = {c: n for c, n in cnt.items() if n < min_groups}
    if dropped:
        print(f"Dropping classes with < {min_groups} subjects: {dropped}")
    m = np.isin(y, keep)
    y, g = y[m], g[m]
    ok = [r for r, k in zip(ok, m) if k]
    classes = sorted(set(y))
    print(f"\n=== Recording-level classification, subject-grouped 5-fold CV ===")
    print("recordings per class:", dict(Counter(y)),
          "| subjects per class:", {c: cnt[c] for c in classes})
    print(f"LungBeat found >=2 breath cycles in "
          f"{np.mean([r['n_beats'] >= 2 for r in ok]) * 100:.0f}% of recordings")
    X_lb = np.array([r["f_lb"] for r in ok])
    p = cv_eval(X_lb, y, g, "LungBeat", classes)
    for w in FIXED_WINDOWS:
        X = np.array([r["f_fx"][w] for r in ok])
        cv_eval(X, y, g, f"Fixed {w}s", classes)
    print("\nLungBeat confusion matrix (rows=true, cols=pred):", classes)
    print(confusion_matrix(y, p, labels=classes))


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["icbhi", "folders", "tr"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--diag", help="ICBHI_Challenge_diagnosis.txt (icbhi only)")
    ap.add_argument("--label-map", default="", help='e.g. "H:healthy,C:copd"')
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    if a.dataset == "icbhi":
        recs = load_icbhi(a.root, a.diag)
    elif a.dataset == "folders":
        recs = load_folders(a.root)
    else:
        lm = dict(kv.split(":") for kv in a.label_map.split(",") if ":" in kv)
        recs = load_tr(a.root, {k.upper(): v for k, v in lm.items()})
    if a.max_files:
        rng = np.random.default_rng(0)
        recs = [recs[i] for i in rng.permutation(len(recs))[:a.max_files]]
    print(f"{len(recs)} recordings found")
    if not recs:
        print("Nothing loaded. Check --root, file extensions and (icbhi) --diag.")
        return

    cache = f"{a.dataset}_cache.pkl"
    results = None
    if os.path.exists(cache) and not a.no_cache:
        with open(cache, "rb") as f:
            results = pickle.load(f)
        if len(results) != len(recs):
            results = None
    if results is None:
        results = []
        for i, r in enumerate(recs):
            try:
                results.append(process_record(r))
            except Exception as ex:
                print(f"  skipped {os.path.basename(r['path'])}: {ex}")
            if (i + 1) % 20 == 0:
                print(f"  processed {i + 1}/{len(recs)}")
        with open(cache, "wb") as f:
            pickle.dump(results, f)

    segmentation_report(results)
    event_report(results)
    if len(set(r["label"] for r in results)) > 1:
        classification_report(results)
    else:
        print("\n(No diagnosis labels, so classification was skipped.)")


if __name__ == "__main__":
    main()
