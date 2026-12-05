"""
Tune the crackle / wheeze detector thresholds on ICBHI, honestly.

  python tune_events.py --root "<...>\\audio_and_txt_files" [--max-files 200]

* Patients are split in two halves (A / B).  Thresholds are chosen on A and
  scored on B, then the roles are swapped, so reported scores are never on the
  data used to pick the thresholds.
* Score = ICBHI score = (sensitivity + specificity) / 2, per annotated cycle.
* Tracks are cached in tune_cache.pkl, so changing the grid is instant.
"""
import argparse, os, pickle, itertools
import numpy as np
import lungbeat as lb
from run_real import find_audio, read_audio

K_GRID = [10, 20, 30, 50, 80, 120, 200, 400]
NMIN_GRID = [1, 2, 3]
THR_GRID = [2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]
DUR_GRID = [0.10, 0.20, 0.30]
DEFAULT = dict(k=30, nmin=1, thr=3.5, dur=0.10)


def build_tracks(root, max_files):
    tracks = []
    paths = find_audio(root)
    if max_files:
        rng = np.random.default_rng(0)
        paths = [paths[i] for i in rng.permutation(len(paths))[:max_files]]
    for i, path in enumerate(paths):
        txt = os.path.splitext(path)[0] + ".txt"
        if not os.path.exists(txt):
            continue
        cyc = np.loadtxt(txt, ndmin=2)
        if len(cyc) == 0:
            continue
        try:
            x, fs = read_audio(path)
            xp = lb.preprocess(x, fs)
            env, cand, ratio = lb.crackle_track(xp, lb.FS)
            kept = lb.crackles_from_track(env, cand, ratio, lb.FS, k=0.0)
            rmap = dict(zip(cand, ratio))
            c_t = kept / lb.FS
            c_r = np.array([rmap[p] for p in kept])
            wt = lb.wheeze_track(xp, lb.FS)
        except Exception as ex:
            print(f"  skipped {os.path.basename(path)}: {ex}")
            continue
        pid = os.path.basename(path).split("_")[0]
        tracks.append(dict(pid=pid, cyc=cyc, c_t=c_t, c_r=c_r, wt=wt))
        if (i + 1) % 25 == 0:
            print(f"  tracks {i + 1}/{len(paths)}")
    return tracks


def crackle_pred(tr, k, nmin):
    sel = tr["c_t"][tr["c_r"] >= k]
    return np.array([np.sum((sel >= s) & (sel < e)) >= nmin
                     for s, e, _, _ in tr["cyc"]])


def wheeze_pred(tr, thr, dur):
    t, rf, pr, dt = tr["wt"]
    ev = lb.wheezes_from_track(t, rf, pr, dt, thr=thr, min_dur=dur)
    return np.array([any(a < e and b > s for a, b, _ in ev)
                     for s, e, _, _ in tr["cyc"]])


def score(tracks, kind, **p):
    G, D = [], []
    for tr in tracks:
        col = 2 if kind == "crackle" else 3
        G.append(tr["cyc"][:, col] > 0)
        D.append(crackle_pred(tr, p["k"], p["nmin"]) if kind == "crackle"
                 else wheeze_pred(tr, p["thr"], p["dur"]))
    g, d = np.concatenate(G), np.concatenate(D)
    se = np.sum(g & d) / max(g.sum(), 1)
    sp = np.sum(~g & ~d) / max((~g).sum(), 1)
    return se, sp, (se + sp) / 2


def tune(train, test, kind):
    grid = ([dict(k=k, nmin=n) for k, n in itertools.product(K_GRID, NMIN_GRID)]
            if kind == "crackle" else
            [dict(thr=t, dur=d) for t, d in itertools.product(THR_GRID, DUR_GRID)])
    res = sorted(((score(train, kind, **{**DEFAULT, **p})[2], p) for p in grid),
                 key=lambda r: -r[0])
    best = {**DEFAULT, **res[0][1]}
    return best, res[0][0], score(test, kind, **best), score(test, kind, **DEFAULT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    cache = "tune_cache.pkl"
    if os.path.exists(cache) and not a.no_cache:
        tracks = pickle.load(open(cache, "rb"))
        print(f"loaded {len(tracks)} cached recordings")
    else:
        tracks = build_tracks(a.root, a.max_files)
        pickle.dump(tracks, open(cache, "wb"))
    pids = sorted(set(t["pid"] for t in tracks))
    half = {p: i % 2 for i, p in enumerate(pids)}
    A = [t for t in tracks if half[t["pid"]] == 0]
    B = [t for t in tracks if half[t["pid"]] == 1]
    print(f"{len(tracks)} recordings, {len(pids)} patients "
          f"(split A={len(A)} / B={len(B)} recordings)\n")

    for kind in ("crackle", "wheeze"):
        print(f"=== {kind} detector ===")
        for name, tr_, te_ in (("tune A -> test B", A, B), ("tune B -> test A", B, A)):
            best, s_tr, s_te, s_def = tune(tr_, te_, kind)
            keys = ("k", "nmin") if kind == "crackle" else ("thr", "dur")
            print(f"{name}: chosen {({k: best[k] for k in keys})}  "
                  f"train score={s_tr:.3f}")
            print(f"    TEST tuned:   se={s_te[0]:.3f} sp={s_te[1]:.3f} "
                  f"ICBHI-score={s_te[2]:.3f}")
            print(f"    TEST default: se={s_def[0]:.3f} sp={s_def[1]:.3f} "
                  f"ICBHI-score={s_def[2]:.3f}")
        print()
    print("If the tuned TEST scores are near 0.5-0.6 the detector cannot separate "
          "annotated cycles on this data, and thresholds alone won't fix it.")


if __name__ == "__main__":
    main()
