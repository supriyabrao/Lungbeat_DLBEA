"""
Synthetic benchmark: LungBeat vs fixed-window segmentation.

Usage:  python evaluate.py            (synthetic data, no downloads)
For ICBHI 2017, replace `make_dataset` with a loader that returns
(list of (signal, fs)), labels  -- everything else stays the same.
"""
import numpy as np
from scipy import signal
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import lungbeat as lb

FS = 4000
CLASSES = ["normal", "early-insp crackle", "late-insp crackle",
           "exp wheeze", "insp wheeze"]


def synth_recording(cls, rng, dur=20.0):
    n = int(dur * FS)
    rate = rng.uniform(12, 22) / 60.0            # breaths / s
    ie = rng.uniform(0.6, 1.0)                   # insp / exp duration ratio
    x = np.zeros(n)
    truth = []                                   # (t_start, t_mid, t_end)
    noise = signal.sosfiltfilt(
        signal.butter(4, [100, 900], "band", fs=FS, output="sos"),
        rng.standard_normal(n))
    env = np.full(n, 0.03)
    t = rng.uniform(0.2, 1.0)
    events = []
    while True:
        cyc = (1 / rate) * rng.uniform(0.85, 1.15)
        ti = cyc * ie / (1 + ie); te = cyc - ti
        if t + cyc > dur - 0.1: break
        truth.append((t, t + ti, t + cyc))
        a = rng.uniform(0.8, 1.2)
        i0, i1, i2 = int(t * FS), int((t + ti) * FS), int((t + cyc) * FS)
        env[i0:i1] += a * 1.0 * np.sin(np.linspace(0, np.pi, i1 - i0)) ** 1.2
        env[i1:i2] += a * 0.45 * np.sin(np.linspace(0, np.pi, i2 - i1)) ** 1.2
        # events
        if cls in (1, 2):
            lo, hi = (0.0, 0.4) if cls == 1 else (0.6, 1.0)
            for _ in range(rng.integers(3, 7)):
                events.append(("c", t + ti * rng.uniform(lo, hi)))
        if cls in (3, 4):
            if rng.random() < 0.9:
                d = rng.uniform(0.2, 0.4)
                if cls == 3:
                    s = t + ti + (te - d) * rng.uniform(0.1, 0.8)
                else:
                    s = t + (ti - d) * rng.uniform(0.1, 0.8)
                events.append(("w", s, d, rng.uniform(300, 700)))
        t += cyc
    x += noise * env
    x += 0.1 * np.sin(2 * np.pi * 40 * np.arange(n) / FS)      # rumble
    for ev in events:
        if ev[0] == "c":
            k = int(ev[1] * FS); L = int(0.008 * FS)
            tt = np.arange(L) / FS
            burst = np.sin(2 * np.pi * rng.uniform(450, 800) * tt) * np.exp(-tt / 0.0025)
            x[k:k + L] += 3.2 * burst[: len(x[k:k + L])]
        else:
            k = int(ev[1] * FS); L = int(ev[2] * FS)
            tt = np.arange(L) / FS
            tone = np.sin(2 * np.pi * ev[3] * tt) * np.hanning(L)
            x[k:k + L] += 0.55 * tone[: len(x[k:k + L])]
    x /= np.max(np.abs(x))
    return x, truth


def make_dataset(per_class=24, seed=0):
    rng = np.random.default_rng(seed)
    X, y, truths = [], [], []
    for c in range(len(CLASSES)):
        for _ in range(per_class):
            s, tr = synth_recording(c, rng)
            X.append((s, FS)); y.append(c); truths.append(tr)
    return X, np.array(y), truths


def boundary_error(beats, truth):
    """Mean abs error (ms) between detected and true insp->exp transition."""
    if not beats: return np.nan
    tm_true = np.array([t[1] for t in truth])
    errs = [np.min(np.abs(tm_true - b.t_mid)) for b in beats]
    return 1000 * float(np.mean(errs))


def cv_score(F, y, name):
    clf = GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=0)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    pred = cross_val_predict(clf, F, y, cv=cv)
    print(f"{name:28s} acc={accuracy_score(y, pred):.3f}  "
          f"macro-F1={f1_score(y, pred, average='macro'):.3f}")
    return pred


def main():
    X, y, truths = make_dataset()
    print(f"{len(X)} synthetic recordings, {len(CLASSES)} classes\n")

    F_lb, errs, n_beats = [], [], []
    for (s, fs), tr in zip(X, truths):
        beats, _ = lb.lungbeat(s, fs)
        F_lb.append(lb.recording_features(beats))
        errs.append(boundary_error(beats, tr)); n_beats.append(len(beats))
    F_lb = np.array(F_lb)
    print(f"LungBeat: mean beats/recording = {np.mean(n_beats):.1f}, "
          f"insp/exp boundary error = {np.nanmean(errs):.0f} ms\n")

    print("5-class task (phase-aware: early/late insp, exp/insp wheeze)")
    pred_lb = cv_score(F_lb, y, "LungBeat")
    for w in (2.5, 5.0, 8.0):
        F_fx = np.array([lb.fixed_window_features(s, fs, win=w) for s, fs in X])
        cv_score(F_fx, y, f"Fixed window {w}s")

    # coarse 3-class: normal / crackle / wheeze
    y3 = np.array([0, 1, 1, 2, 2])[y]
    print("\n3-class task (normal / crackle / wheeze, phase-agnostic)")
    cv_score(F_lb, y3, "LungBeat")
    for w in (2.5, 5.0, 8.0):
        F_fx = np.array([lb.fixed_window_features(s, fs, win=w) for s, fs in X])
        cv_score(F_fx, y3, f"Fixed window {w}s")

    print("\nLungBeat 5-class confusion matrix:")
    print(confusion_matrix(y, pred_lb))


if __name__ == "__main__":
    main()
