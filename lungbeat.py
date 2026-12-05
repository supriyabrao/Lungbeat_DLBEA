"""
LungBeat: treat each breath like a heartbeat.

Pipeline
  1. preprocess            band-pass 100-2000 Hz (heart-sound suppression optional)
  2. breath wave           Hilbert envelope -> low-pass 2 Hz   (ECG analogue)
  3. breath-peak detector  adaptive dual threshold + refractory period + search-back
                           (Pan-Tompkins analogue)
  4. phase labelling       strict-alternation 2-state Viterbi (Insp <-> Exp)
  5. event detection       crackles (TKEO bursts) and wheezes (spectral ridges)
  6. beat template         time-warp each breath to a fixed phase grid
"""
from dataclasses import dataclass, field
import numpy as np
from scipy import signal

FS = 4000  # working sample rate


# ----------------------------------------------------------------- utilities
def resample_to(x, fs, target=FS):
    if fs == target:
        return x.astype(float)
    g = np.gcd(int(fs), int(target))
    return signal.resample_poly(x, target // g, fs // g).astype(float)


def bandpass(x, lo, hi, fs, order=4):
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def highpass(x, fc, fs, order=4):
    sos = signal.butter(order, fc, btype="high", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def tkeo(x):
    y = np.zeros_like(x)
    y[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    return y


# ------------------------------------------------------------ 1. preprocess
def preprocess(x, fs):
    x = resample_to(x, fs)
    x = x - np.mean(x)
    x = bandpass(x, 100, 1800, FS)
    return x / (np.std(x) + 1e-12)


# ---------------------------------------------------------- 2. breath wave
def breath_wave(x, fs=FS, cutoff=1.5):
    """Smooth respiratory 'ECG-like' waveform from the Hilbert envelope."""
    env = np.abs(signal.hilbert(x))
    # decimate to 100 Hz for stability, low-pass, return at 100 Hz
    env100 = signal.resample_poly(env, 1, fs // 100)
    # heart sounds are ~50-100 ms impulses at ~1-2 Hz; a 0.3 s median removes
    # them but keeps the ~1-2 s breath humps
    from scipy.ndimage import median_filter
    env100 = median_filter(env100, size=31, mode="nearest")
    sos = signal.butter(3, cutoff, btype="low", fs=100, output="sos")
    w = signal.sosfiltfilt(sos, env100)
    return w, 100


def estimate_breath_period(w, fs_w, lo=1.2, hi=8.0):
    """Autocorrelation estimate of the breathing period (seconds)."""
    w0 = w - w.mean()
    ac = signal.correlate(w0, w0, mode="full")[len(w0) - 1:]
    ac /= ac[0] + 1e-12
    a, b = int(lo * fs_w), min(int(hi * fs_w), len(ac) - 1)
    if b <= a:
        return 4.0
    pk, _ = signal.find_peaks(ac[a:b])
    if len(pk) == 0:
        return 4.0
    best = pk[np.argmax(ac[a:b][pk])] + a
    return best / fs_w


# ------------------------------------------------ 3. adaptive peak detector
def detect_breath_peaks(w, fs_w, half_period):
    """
    Dual adaptive thresholds (signal / noise level, Pan-Tompkins style) with
    refractory period and search-back.  `half_period` is the expected
    distance between consecutive phase humps (insp -> exp), seconds.
    """
    refractory = int(0.45 * half_period * fs_w)
    cand, _ = signal.find_peaks(w, distance=max(refractory, 1))
    if len(cand) == 0:
        return np.array([], int)

    # initialise from first few seconds
    init = w[: int(min(len(w), 8 * fs_w))]
    spki = 0.6 * np.max(init)
    npki = 0.2 * np.median(init)
    thr = npki + 0.25 * (spki - npki)

    peaks, rr = [], []
    for c in cand:
        v = w[c]
        if v > thr:
            if peaks and (c - peaks[-1]) < refractory:
                if v > w[peaks[-1]]:      # keep the larger of two close peaks
                    peaks[-1] = c
                continue
            # search-back: missed a shallow hump in a long gap?
            if peaks:
                gap = c - peaks[-1]
                if gap > 1.7 * half_period * fs_w:
                    lo, hi = peaks[-1] + refractory, c - refractory
                    seg = [p for p in cand if lo < p < hi and w[p] > 0.5 * thr]
                    if seg:
                        m = seg[int(np.argmax(w[seg]))]
                        peaks.append(m)
                        spki = 0.25 * w[m] + 0.75 * spki
            peaks.append(c)
            spki = 0.125 * v + 0.875 * spki
        else:
            npki = 0.125 * v + 0.875 * npki
        thr = npki + 0.25 * (spki - npki)
    return np.array(sorted(set(peaks)), int)


def phase_boundaries(w, peaks):
    """Boundaries = minima of the breath wave between consecutive humps."""
    b = []
    for a, c in zip(peaks[:-1], peaks[1:]):
        b.append(a + int(np.argmin(w[a:c + 1])))
    return np.array(b, int)


# --------------------------------------------------------- 4. phase labels
def _hump_features(x, fs, w, fs_w, peaks, bounds):
    """Per-hump: duration, energy, spectral centroid."""
    edges = np.concatenate([[max(0, peaks[0] - int(0.8 * fs_w))], bounds,
                            [min(len(w) - 1, peaks[-1] + int(0.8 * fs_w))]])
    feats = []
    for i in range(len(peaks)):
        s, e = edges[i], edges[i + 1]
        dur = (e - s) / fs_w
        seg = x[int(s * fs / fs_w): int(e * fs / fs_w)]
        if len(seg) < 64:
            feats.append([dur, 0.0, 0.0]); continue
        f, p = signal.welch(seg, fs, nperseg=min(512, len(seg)))
        cen = np.sum(f * p) / (np.sum(p) + 1e-12)
        feats.append([dur, np.log(np.mean(seg ** 2) + 1e-12), cen])
    return np.array(feats), edges


def label_phases(feats):
    """
    2-state HMM with strict alternation I,E,I,E,... (transition prob 1).
    Emission score: inspiration louder, higher centroid, shorter than expiration.
    Strict alternation leaves two hypotheses (start with I or E); Viterbi
    reduces to choosing the likelier one.
    """
    if len(feats) == 0:
        return np.array([], int)
    z = (feats - feats.mean(0)) / (feats.std(0) + 1e-9)
    # score_I(i) high when loud, high-centroid, short
    s = 1.0 * z[:, 1] + 0.7 * z[:, 2] - 0.5 * z[:, 0]
    n = len(s)
    alt = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    ll_startI = np.sum(alt * s)
    ll_startE = -ll_startI
    start_insp = ll_startI >= ll_startE
    labels = np.arange(n) % 2          # 0 = I when start_insp
    return labels if start_insp else 1 - labels   # 0 = Insp, 1 = Exp


# ------------------------------------------------------- 5. event detection
def crackle_track(x, fs, min_gap=0.015, win=0.5):
    """Expensive part, threshold-free: TKEO envelope, candidate peaks and each
    peak's ratio to the LOCAL median envelope (so loud inspiration does not
    trigger false crackles).  Reusable for threshold tuning."""
    from scipy.ndimage import median_filter
    h = highpass(x, 250, fs)
    e = np.maximum(tkeo(h), 0)
    env = signal.sosfiltfilt(signal.butter(2, 400, "low", fs=fs, output="sos"), e)
    env = np.maximum(env, 0)
    dec = 4
    local = median_filter(env[::dec], size=max(3, int(win * fs / dec)), mode="nearest")
    local = np.repeat(local, dec)[: len(env)]
    local = np.pad(local, (0, len(env) - len(local)), mode="edge")
    cand, _ = signal.find_peaks(env, distance=int(min_gap * fs))
    ratio = env[cand] / (local[cand] + 1e-12)
    return env, cand, ratio


def crackles_from_track(env, cand, ratio, fs, k=30.0, max_width=0.020):
    keep = []
    for p, rt in zip(cand, ratio):
        if rt < k:
            continue
        half = env[p] * 0.5
        l = p
        while l > 0 and env[l] > half and p - l < fs * 0.03: l -= 1
        r = p
        while r < len(env) - 1 and env[r] > half and r - p < fs * 0.03: r += 1
        if (r - l) / fs < max_width:
            keep.append(p)
    return np.array(keep, int)


def detect_crackles(x, fs, min_gap=0.015, k=30.0, win=0.5):
    env, cand, ratio = crackle_track(x, fs, min_gap, win)
    return crackles_from_track(env, cand, ratio, fs, k)


def wheeze_track(x, fs, band=(100, 1000), nper=512, hop=64, smooth_hz=150, avg=4):
    """
    Per-frame tonal prominence: the strongest bin's height above the LOCAL
    spectral baseline (median over `smooth_hz`), after averaging `avg` frames.
    Whitening matters: breath sounds fall steeply with frequency, so without it
    the lowest bin always 'looks' tonal.
    """
    from scipy.ndimage import median_filter, uniform_filter1d
    f, t, S = signal.spectrogram(x, fs, nperseg=nper, noverlap=nper - hop)
    m = (f >= band[0]) & (f <= band[1])
    fb = f[m]
    Sb = np.log(uniform_filter1d(S[m], avg, axis=1) + 1e-20)
    size = int(smooth_hz / (fb[1] - fb[0])) | 1
    white = Sb - median_filter(Sb, size=(size, 1), mode="nearest")
    idx = np.argmax(white, axis=0)
    prom = white[idx, np.arange(white.shape[1])]
    return t, fb[idx], prom, hop / fs


def wheezes_from_track(t, ridge_f, prom, dt, thr=3.5, min_dur=0.100, max_df=60):
    """Persistent tonal ridge (frequency drift < max_df Hz/frame) >= min_dur."""
    tonal = prom > thr
    min_frames = max(2, int(min_dur / dt))
    events, start = [], None
    for i in range(len(t) + 1):
        ok = i < len(t) and tonal[i] and (
            start is None or abs(ridge_f[i] - ridge_f[i - 1]) < max_df)
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - start >= min_frames:
                events.append((t[start], t[i - 1], float(np.median(ridge_f[start:i]))))
            start = i if (i < len(t) and tonal[i]) else None
    return events


def detect_wheezes(x, fs, min_dur=0.100, band=(100, 1000), thr=3.5):
    t, rf, pr, dt = wheeze_track(x, fs, band)
    return wheezes_from_track(t, rf, pr, dt, thr, min_dur)


# ---------------------------------------------------------- 6. beat object
@dataclass
class Beat:
    t_start: float
    t_mid: float
    t_end: float
    crackle_times: list = field(default_factory=list)   # absolute seconds
    wheezes: list = field(default_factory=list)         # (t0, t1, freq)

    @property
    def insp_dur(self): return self.t_mid - self.t_start
    @property
    def exp_dur(self): return self.t_end - self.t_mid


N_BINS = 5   # phase bins per phase


def beat_template(beat):
    """Time-warped, fixed-length descriptor of one breath."""
    ph_i = np.zeros(N_BINS); ph_e = np.zeros(N_BINS)
    for tc in beat.crackle_times:
        if beat.t_start <= tc < beat.t_mid:
            ph_i[min(N_BINS - 1, int(N_BINS * (tc - beat.t_start) / beat.insp_dur))] += 1
        elif beat.t_mid <= tc < beat.t_end:
            ph_e[min(N_BINS - 1, int(N_BINS * (tc - beat.t_mid) / beat.exp_dur))] += 1
    wi = we = 0.0; wf = []
    for t0, t1, fq in beat.wheezes:
        wi += max(0, min(t1, beat.t_mid) - max(t0, beat.t_start))
        we += max(0, min(t1, beat.t_end) - max(t0, beat.t_mid))
        wf.append(fq)
    return np.concatenate([
        ph_i, ph_e,
        [wi / max(beat.insp_dur, 1e-3), we / max(beat.exp_dur, 1e-3),
         np.mean(wf) if wf else 0.0,
         beat.insp_dur / max(beat.exp_dur, 1e-3), beat.t_end - beat.t_start]])


def recording_features(beats):
    """Aggregate per-beat templates + breath-rate variability (HRV analogue)."""
    if not beats:
        return np.zeros(2 * (2 * N_BINS + 5))
    T = np.array([beat_template(b) for b in beats])
    cyc = np.array([b.t_end - b.t_start for b in beats])
    brv = np.std(cyc) / (np.mean(cyc) + 1e-9)
    f = np.concatenate([T.mean(0), T.max(0)])
    f[-1] = brv
    return f


# --------------------------------------------------------------- top level
def lungbeat(x, fs):
    """Run the full pipeline. Returns (beats, debug dict)."""
    xp = preprocess(x, fs)
    w, fw = breath_wave(xp)
    period = estimate_breath_period(w, fw)
    peaks = detect_breath_peaks(w, fw, period / 2)
    dbg = dict(x=xp, w=w, fw=fw, period=period, peaks=peaks, beats=[])
    if len(peaks) < 3:
        return [], dbg
    bounds = phase_boundaries(w, peaks)
    feats, edges = _hump_features(xp, FS, w, fw, peaks, bounds)
    labels = label_phases(feats)
    dbg.update(bounds=bounds, labels=labels, edges=edges)

    crack = detect_crackles(xp, FS) / FS
    wheeze = detect_wheezes(xp, FS)
    dbg.update(crackles=crack, wheezes=wheeze)

    # a beat = an inspiration hump followed by its expiration hump
    beats = []
    for i in range(len(peaks) - 1):
        if labels[i] == 0 and labels[i + 1] == 1:
            ts, tm, te = edges[i] / fw, edges[i + 1] / fw, edges[i + 2] / fw
            b = Beat(ts, tm, te)
            b.crackle_times = [c for c in crack if ts <= c < te]
            b.wheezes = [wz for wz in wheeze if wz[0] < te and wz[1] > ts]
            beats.append(b)
    dbg["beats"] = beats
    return beats, dbg


# ------------------------------------------------ fixed-segmentation baseline
def fixed_window_features(x, fs, win=2.5, hop=None):
    """Baseline: same event detectors, but windows cut blindly at fixed length."""
    xp = preprocess(x, fs)
    hop = hop or win
    crack = detect_crackles(xp, FS) / FS
    wheeze = detect_wheezes(xp, FS)
    rows = []
    for s in np.arange(0, len(xp) / FS - win + 1e-9, hop):
        e = s + win
        cc = [c for c in crack if s <= c < e]
        ww = [w for w in wheeze if w[0] < e and w[1] > s]
        wd = sum(min(w[1], e) - max(w[0], s) for w in ww) / win
        wf = np.mean([w[2] for w in ww]) if ww else 0.0
        seg = xp[int(s * FS): int(e * FS)]
        rows.append([len(cc), wd, wf, np.log(np.mean(seg ** 2) + 1e-12)])
    rows = np.array(rows) if rows else np.zeros((1, 4))
    return np.concatenate([rows.mean(0), rows.max(0)])
