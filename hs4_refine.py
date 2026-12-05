"""
hs4_refine.py - post-processing for ARCE-HS3 output.

Segments are lists of (start_sec, end_sec). Call refine() on the HS3 result.
Every step is switchable so you can ablate it and report each on the TEST split.

Steps
  1. snap_ends        : move each end to the nearest deep envelope valley
                        (targets the 0.76 s median end error)
  2. rhythm_filter    : drop rescued segments that do not fit the breathing
                        rhythm (limits noise admitted by rescue)
  3. split_merge      : count-consistency pass using the estimated period
  4. noise_fp_per_min : false segments per minute on noise-only clips
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks


# ----------------------------------------------------------------- envelope
def envelope(x, fs, cutoff_hz=3.0, decim_hz=20.0):
    """Rectified, low-passed, decimated envelope. Returns (env, env_fs)."""
    x = np.asarray(x, dtype=float)
    sos = butter(2, cutoff_hz, fs=fs, output="sos")
    env = sosfiltfilt(sos, np.abs(x))
    dec = max(1, int(round(fs / decim_hz)))
    return env[::dec], fs / dec


def estimate_period(env, env_fs, pmin=1.0, pmax=6.0, fallback=3.0, min_acf=0.15):
    """Dominant breathing period (s) from the envelope autocorrelation."""
    e = env - env.mean()
    if len(e) < int(2 * pmin * env_fs) or np.allclose(e, 0):
        return fallback
    acf = np.correlate(e, e, mode="full")[len(e) - 1:]
    acf = acf / (acf[0] + 1e-12)
    lo, hi = int(pmin * env_fs), min(int(pmax * env_fs), len(acf) - 1)
    if hi <= lo:
        return fallback
    k = lo + int(np.argmax(acf[lo:hi]))
    return k / env_fs if acf[k] >= min_acf else fallback


# ------------------------------------------------------- 1. end snapping
def snap_ends(segs, env, env_fs, win_sec=0.5, dist_penalty=0.5,
              min_len_sec=0.8, min_depth_frac=0.15):
    """
    Move each segment end to a local envelope minimum within +/- win_sec.
    Candidate score = normalised envelope value + dist_penalty * normalised
    distance, so deep valleys win but far ones are discouraged.
    A valley counts only if it is at least min_depth_frac of the envelope
    range below the local maximum, which avoids snapping to ripple.
    """
    if not segs:
        return []
    rng = env.max() - env.min() + 1e-12
    valleys, _ = find_peaks(-env)
    vt = valleys / env_fs
    segs = sorted(segs)
    out = []
    for i, (s, e) in enumerate(segs):
        limit = segs[i + 1][0] - 0.05 if i + 1 < len(segs) else len(env) / env_fs
        cand = valleys[(vt >= e - win_sec) & (vt <= min(e + win_sec, limit))]
        best, best_score = e, np.inf
        for v in cand:
            t = v / env_fs
            a, b = max(0, v - int(win_sec * env_fs)), v + int(win_sec * env_fs)
            depth = (env[a:b].max() - env[v]) / rng
            if depth < min_depth_frac:
                continue
            score = (env[v] - env.min()) / rng + dist_penalty * abs(t - e) / win_sec
            if score < best_score:
                best, best_score = t, score
        if best - s >= min_len_sec:
            e = best
        out.append((s, e))
    return out


# --------------------------------------------- 2. rhythm filter for rescue
def rhythm_filter(segs, rescued_flags, period, tol=0.35):
    """
    Keep a rescued segment only if its centre sits roughly an integer number
    of periods (>=1) from the nearest NON-rescued segment centre.
    segs and rescued_flags are parallel lists. Non-rescued segments pass.
    If you do not track which segments were rescued, pass all False and
    skip this step.
    """
    anchors = [(s + e) / 2 for (s, e), r in zip(segs, rescued_flags) if not r]
    if not anchors:
        return list(segs)
    keep = []
    for (s, e), r in zip(segs, rescued_flags):
        if not r:
            keep.append((s, e))
            continue
        c = (s + e) / 2
        d = min(abs(c - a) for a in anchors) / period
        n = max(1, round(d))
        if abs(d - n) <= tol:
            keep.append((s, e))
    return keep


# ------------------------------------------------------ 3. split and merge
def _valley_near(env, env_fs, t, half_win):
    a = max(0, int((t - half_win) * env_fs))
    b = min(len(env), int((t + half_win) * env_fs) + 1)
    if b - a < 3:
        return t
    return (a + int(np.argmin(env[a:b]))) / env_fs


def split_merge(segs, env, env_fs, period, split_ratio=1.8, merge_ratio=1.3,
                max_gap_sec=0.3, min_frag_sec=0.8):
    """Split segments much longer than one period; merge tiny adjacent ones."""
    out = []
    for s, e in sorted(segs):
        n = int(round((e - s) / period))
        if (e - s) > split_ratio * period and n >= 2:
            cuts = [s]
            for k in range(1, n):
                t = s + k * (e - s) / n
                v = _valley_near(env, env_fs, t, 0.25 * period)
                cuts.append(v if v - cuts[-1] >= min_frag_sec else t)
            cuts.append(e)
            out.extend(zip(cuts[:-1], cuts[1:]))
        else:
            out.append((s, e))

    merged = []
    for s, e in out:
        if merged:
            ps, pe = merged[-1]
            short = (pe - ps) < 0.5 * period or (e - s) < 0.5 * period
            if short and (s - pe) <= max_gap_sec and (e - ps) <= merge_ratio * period:
                merged[-1] = (ps, e)
                continue
        merged.append((s, e))
    return merged


# ----------------------------------------------------------------- pipeline
def refine(x, fs, segs, rescued_flags=None, do_snap=True, do_rhythm=True,
           do_split_merge=True):
    env, env_fs = envelope(x, fs)
    period = estimate_period(env, env_fs)
    segs = sorted(segs)
    if do_rhythm and rescued_flags is not None:
        segs = rhythm_filter(segs, rescued_flags, period)
    if do_split_merge:
        segs = split_merge(segs, env, env_fs, period)
    if do_snap:
        segs = snap_ends(segs, env, env_fs)
    return segs


# ------------------------------------------------------ 4. noise validation
def noise_fp_per_min(segment_fn, noise_clips):
    """
    segment_fn(x, fs) -> list of (start, end)   (your full HS3 pipeline)
    noise_clips: iterable of (x, fs) with NO breathing in them.
    Returns false segments per minute. Run for HS2, HS3, HS3+refine and the
    fixed window so the numbers are comparable.
    """
    n_seg, total_sec = 0, 0.0
    for x, fs in noise_clips:
        n_seg += len(segment_fn(x, fs))
        total_sec += len(x) / fs
    return 60.0 * n_seg / max(total_sec, 1e-9)


# ------------------------------------------------------------------- usage
if __name__ == "__main__":
    # Wire-in example (replace with your own loader and HS3 call):
    #   segs, rescued = run_hs3(x, fs)            # HS3 output + rescue flags
    #   new = refine(x, fs, segs, rescued)
    # Then score `new` with your existing evaluator and add it to the
    # scorecard as "ARCE_HS4". Ablate with do_snap / do_rhythm /
    # do_split_merge = False to see which step helps.
    pass
