#!/usr/bin/env python3
"""
LungBeat: phase-locked respiratory cycle tracking (prototype).

Idea: treat breathing like a heartbeat. Track a hidden breath phase with a
template-matching phase-locked loop, gate crackle/wheeze detection by phase,
and feed detected events back to correct the phase. Output is one
"beat vector" per breath instead of arbitrary fixed windows.

Phase states: 0 = inspiration, 1 = inspiratory pause,
              2 = expiration,  3 = expiratory pause.

Run:  python lungbeat.py            (benchmark vs fixed windows)
      python lungbeat.py --plot     (also saves lungbeat_demo.png)

Requires: numpy, scipy (matplotlib only for --plot).
NOTE: evaluated on SYNTHETIC audio only. Validate on ICBHI 2017 before
making any claims.
"""
import sys
from dataclasses import dataclass
import numpy as np
from scipy import signal, ndimage

FS = 4000            # sample rate (Hz)
HOP = 80             # frame hop in samples (20 ms)
NPER = 512           # STFT window (128 ms)
DT = HOP / FS        # frame period (s)


# ----------------------------------------------------------------------------
# 1. Synthetic lung-sound generator (with ground truth)
# ----------------------------------------------------------------------------
def _bandnoise(rng, n, lo, hi):
    sos = signal.butter(4, [lo, hi], "bandpass", fs=FS, output="sos")
    w = signal.sosfilt(sos, rng.standard_normal(n))
    return w / w.std()


def synth_lung(duration=60.0, seed=0, rate_bpm=16.0, snr_db=15.0,
               crackle_per_breath=0.0, wheeze_prob=0.0, heart=True, hard=False):
    rng = np.random.default_rng(seed)
    n = int(duration * FS)
    t = np.arange(n) / FS
    n_insp = _bandnoise(rng, n, 150, 900)   # inspiration: higher band
    n_exp = _bandnoise(rng, n, 100, 450)    # expiration: lower band
    x = np.zeros(n)
    labels = np.full(n, 3, dtype=np.int8)
    breaths, crackles, wheezes = [], [], []

    f0 = 60.0 / rate_bpm
    tb = rng.uniform(0.2, 1.0)
    while True:
        period = f0 * (1 + 0.25 * np.sin(2 * np.pi * tb / 37 + seed)) + rng.normal(0, 0.08)
        period = max(period, 1.2)
        if tb + period > duration:
            break
        fi = rng.uniform(0.38, 0.52)
        p_i = rng.uniform(0.03, 0.07) * period
        p_e = rng.uniform(0.06, 0.12) * period
        amp_b, exp_r = 1.0, 0.65
        if hard:                      # irregular loudness, ambiguous I/E loudness, tiny pauses
            amp_b, exp_r = rng.uniform(0.4, 1.4), rng.uniform(0.5, 1.3)
            p_i, p_e = rng.uniform(0.0, 0.02) * period, rng.uniform(0.0, 0.04) * period
        act = period - p_i - p_e
        ti, te = fi * act, (1 - fi) * act
        a0, a1 = tb, tb + ti
        b0, b1 = a1 + p_i, a1 + p_i + te
        i0, i1, j0, j1, k1 = (int(v * FS) for v in (a0, a1, b0, b1, tb + period))
        u = np.linspace(0, 1, i1 - i0, endpoint=False)
        x[i0:i1] = amp_b * n_insp[i0:i1] * np.sin(np.pi * u)
        u = np.linspace(0, 1, j1 - j0, endpoint=False)
        x[j0:j1] = amp_b * exp_r * n_exp[j0:j1] * np.sin(np.pi * u)
        labels[i0:i1], labels[i1:j0], labels[j0:j1], labels[j1:k1] = 0, 1, 2, 3
        breaths.append(dict(onset=a0, insp_end=a1, exp_start=b0,
                            exp_end=b1, end=tb + period))
        for _ in range(rng.poisson(crackle_per_breath)):
            if rng.random() < 0.85:
                crackles.append(a0 + ti * rng.uniform(0.35, 1.0))  # late-ish inspiration
            else:
                crackles.append(b0 + te * rng.uniform(0, 1))       # occasional expiratory
        if rng.random() < wheeze_prob:
            ws = b0 + te * rng.uniform(0.05, 0.3)
            we = min(ws + rng.uniform(0.3, 0.8), b1)
            wheezes.append((ws, we, rng.uniform(300, 600)))
        tb += period

    for tc in crackles:
        n0 = int(tc * FS)
        L = min(int(0.025 * FS), n - n0)
        k = np.arange(L) / FS
        f = rng.uniform(250, 600)
        x[n0:n0 + L] += rng.choice([-1, 1]) * rng.uniform(2.5, 4.5) * np.exp(-k / 0.004) * np.sin(2 * np.pi * f * k)
    for ws, we, f in wheezes:
        i0, i1 = int(ws * FS), int(we * FS)
        tt = t[i0:i1]
        ph = 2 * np.pi * f * tt + 2 * np.sin(2 * np.pi * 1.5 * tt)
        x[i0:i1] += 0.5 * np.hanning(i1 - i0) * (np.sin(ph) + 0.3 * np.sin(2 * ph))
    if heart:                                  # heart sounds overlapping the lung band
        hb = rng.uniform(0.0, 0.5)
        while hb < duration - 0.5:
            for off, a in ((0.0, 1.2), (0.3, 0.8)):
                n0 = int((hb + off) * FS)
                L = min(int(0.1 * FS), n - n0)
                if L > 0:
                    k = np.arange(L) / FS
                    x[n0:n0 + L] += a * np.exp(-k / 0.02) * np.sin(2 * np.pi * 110 * k)
            hb += 0.8 + rng.normal(0, 0.03)
    bg = rng.standard_normal(n) * 0.6 * 10 ** (-snr_db / 20)
    if hard:                          # drifting background + loud non-respiratory bursts
        bg *= 1 + 0.8 * np.sin(2 * np.pi * t / rng.uniform(8, 20) + rng.uniform(0, 6))
        for _ in range(rng.poisson(duration / 5)):
            n0 = int(rng.uniform(0, duration - 1.2) * FS)
            L = int(rng.uniform(0.2, 1.0) * FS)
            x[n0:n0 + L] += rng.uniform(1.5, 4.0) * _bandnoise(rng, L, 100, 1500) * np.hanning(L)
    x += bg
    return dict(x=x, labels=labels, breaths=breaths,
                crackles=np.array(crackles), wheezes=wheezes, duration=duration)



# ----------------------------------------------------------------------------
# 2a. Optional denoiser (spectral Wiener gain, noise floor from quiet frames)
# ----------------------------------------------------------------------------
def denoise(x, alpha=1.5, gain_floor=0.15, quiet_pct=10):
    f, t, Z = signal.stft(x, FS, nperseg=256, noverlap=192)
    P = np.abs(Z) ** 2
    frame_e = P.sum(0)
    quiet = frame_e <= np.percentile(frame_e, quiet_pct * 2)      # quietest frames
    N = np.median(P[:, quiet], axis=1, keepdims=True)             # noise PSD per bin
    G = np.clip(1 - alpha * N / (P + 1e-18), gain_floor, 1.0)
    G = ndimage.uniform_filter1d(G, 3, axis=1)                    # smooth gain over time
    _, y = signal.istft(Z * G, FS, nperseg=256, noverlap=192)
    y = y[:len(x)]
    return np.pad(y, (0, len(x) - len(y)))

# ----------------------------------------------------------------------------
# 2. Front end: envelope, centroid, wheeze evidence, crackle candidates
# ----------------------------------------------------------------------------
def frontend(x, x_crk=None):
    sos = signal.butter(4, [100, 1000], "bandpass", fs=FS, output="sos")
    y = signal.sosfiltfilt(sos, x)
    f, tt, S = signal.spectrogram(y, FS, window="hann", nperseg=NPER,
                                  noverlap=NPER - HOP, mode="psd")
    band = (f >= 100) & (f <= 1000)
    fb, Sb = f[band], S[band]
    P = Sb.sum(0)

    env = ndimage.uniform_filter1d(signal.medfilt(np.sqrt(P), 15), 5)
    env = env / np.percentile(env, 95)
    floor = float(np.percentile(env, 5))
    env_n = env / (ndimage.maximum_filter1d(env, 80) + 0.05)        # per-breath loudness normalised
    env_n = env_n / np.percentile(env_n, 95)
    floor_n = float(np.percentile(env_n, 5))

    cen = signal.medfilt((fb[:, None] * Sb).sum(0) / (P + 1e-18), 15)
    act = env > 0.4
    ref = cen[act] if act.sum() > 20 else cen
    lo, hi = np.percentile(ref, [10, 90])
    cen = np.clip((cen - lo) / (hi - lo + 1e-9), 0, 1)

    wdb = 10 * np.log10(Sb.max(0) / (np.median(Sb, 0) + 1e-18) + 1e-9)  # peakiness (dB)
    wf = fb[Sb.argmax(0)]

    # crackle candidates: Teager-Kaiser energy, normalised by running median
    sos2 = signal.butter(4, [200, 1500], "bandpass", fs=FS, output="sos")
    y2 = signal.sosfiltfilt(sos2, x if x_crk is None else x_crk)
    psi = np.zeros_like(y2)
    psi[1:-1] = y2[1:-1] ** 2 - y2[:-2] * y2[2:]
    s = ndimage.uniform_filter1d(np.abs(psi), 10)
    m = len(s) // 20 * 20
    sd = s[:m].reshape(-1, 20).max(1)                      # 200 Hz
    base = ndimage.median_filter(sd, size=101, mode="nearest")
    ratio = sd / (base + 1e-12)
    pk, _ = signal.find_peaks(ratio, height=3.0, distance=5)
    return dict(tt=tt, env=env, env_n=env_n, floor_n=floor_n, cen=cen, floor=floor, wdb=wdb, wf=wf,
                ct=(pk * 20 + 10) / FS, cs=ratio[pk])


# ----------------------------------------------------------------------------
# 3. LungBeat phase tracker (template-matching PLL + events <-> phase coupling)
# ----------------------------------------------------------------------------
@dataclass
class Cfg:
    fi: float = 0.40        # template: inspiration fraction of cycle
    pi: float = 0.05        # inspiratory pause
    fe: float = 0.47        # expiration (expiratory pause = remainder)
    win: int = 60           # matching window (frames) = 1.2 s
    kp: float = 0.20        # phase gain
    ki: float = 0.08        # frequency gain
    lam_c: float = 0.3      # weight of spectral-centroid term
    lam_d: float = 2.0      # prior pulling the correction toward 0
    lam_ev: float = 0.05    # weight of event -> phase feedback
    crk_thr: float = 5.0    # base crackle threshold (x running median TKEO)
    wz_thr: float = 14.0    # base wheeze threshold (peak-to-median, dB)
    gate_c: tuple = (0.8, 1.2, 1.3, 1.3)     # threshold multipliers per phase
    gate_w: tuple = (1.15, 1.15, 0.85, 1.1)
    min_wheeze_frames: int = 8
    wz_tol: float = 25.0    # max dominant-frequency jump (Hz) between frames of one wheeze
    wmin: float = 0.08
    wmax: float = 0.80      # allowed breathing rate (Hz)
    norm: bool = True       # fit template to loudness-normalised envelope
    exp_amp: float = 0.65   # expiration/inspiration amplitude in template (1.0 when norm)


def template(phi, cfg, floor):
    """Expected (envelope, centroid, state) for breath phase phi (cycles)."""
    p = np.mod(phi, 1.0)
    b1 = cfg.fi
    b2 = b1 + cfg.pi
    b3 = b2 + cfg.fe
    a_exp = 1.0 if cfg.norm else cfg.exp_amp
    env = np.full(p.shape, floor)
    cen = np.zeros(p.shape)
    st = np.full(p.shape, 3, dtype=int)
    m = p < b1
    env[m] = floor + (1 - floor) * np.sin(np.pi * p[m] / b1)
    cen[m], st[m] = 1.0, 0
    m = (p >= b1) & (p < b2)
    cen[m], st[m] = 0.5, 1
    m = (p >= b2) & (p < b3)
    env[m] = floor + (a_exp - floor) * np.sin(np.pi * (p[m] - b2) / cfg.fe)
    st[m] = 2
    return env, cen, st


def acquire(env, cen, cfg, floor, T=15.0):
    """Broad rate + phase search with a robust (saturated) cost, so loud
    non-respiratory bursts cannot dominate the fit."""
    n = min(len(env), int(T / DT))
    k = np.arange(n) * DT
    e0 = np.minimum(env[:n], 1.5)
    best = (np.inf, 0.3, 0.0)
    for w in np.arange(0.10, cfg.wmax, 0.01):
        for p0 in np.arange(0, 1, 0.02):
            e, c, _ = template(p0 + w * k, cfg, floor)
            cost = (np.mean(np.minimum((e0 - e) ** 2, 0.25))
                    + cfg.lam_c * np.mean(e0 * np.minimum((cen[:n] - c) ** 2, 0.5)))
            if cost < best[0]:
                best = (cost, w, p0)
    return best[1], best[2]


def track(fr, cfg, use_gate=True, use_feedback=True):
    env, cen, tt, floor = fr["env"], fr["cen"], fr["tt"], fr["floor"]
    if cfg.norm:
        env, floor = fr["env_n"], fr["floor_n"]
    N = len(env)
    om, p0 = acquire(env, cen, cfg, floor)
    w_lo, w_hi = max(cfg.wmin, 0.7 * om), min(cfg.wmax, 1.4 * om)   # stay near the acquired rate
    W = int(np.clip(1.2 / om / DT, 50, 150))
    env_c = np.minimum(env, 1.5)                                  # robust to loud bursts
    age = (np.arange(W)[::-1]) * DT                      # time before "now" for each window frame
    phi = np.zeros(N)
    phi[0] = p0
    crk_cnt, wflag = np.zeros(N), np.zeros(N)
    crk_times = []
    gc = np.array(cfg.gate_c) if use_gate else np.ones(4)
    gw = np.array(cfg.gate_w) if use_gate else np.ones(4)
    ct, cs = fr["ct"], fr["cs"]
    ptr = int(np.searchsorted(ct, tt[0], side="right"))
    deltas = np.linspace(-0.15, 0.15, 61)

    for k in range(1, N):
        pred = phi[k - 1] + om * DT                             # PLL prediction
        s = int(template(np.array([pred]), cfg, floor)[2][0])   # phase prior
        while ptr < len(ct) and ct[ptr] <= tt[k]:               # gated crackle detection
            if cs[ptr] > cfg.crk_thr * gc[s]:
                crk_times.append(ct[ptr])
                crk_cnt[k] += 1
            ptr += 1
        wflag[k] = fr["wdb"][k] > cfg.wz_thr * gw[s]            # gated wheeze evidence
        new = pred
        if k >= W:                                              # fit template to a fresh window
            idx = np.arange(k - W + 1, k + 1)
            cand = (pred - om * age)[None, :] + deltas[:, None]
            e, c, st = template(cand, cfg, floor)
            cost = (np.minimum((env_c[idx] - e) ** 2, 0.25).mean(1)
                    + cfg.lam_c * (env_c[idx] * np.minimum((cen[idx] - c) ** 2, 0.5)).mean(1)
                    + cfg.lam_d * deltas ** 2)
            if use_feedback:                                    # events -> phase
                nc = crk_cnt[idx].sum()
                if nc > 0:
                    cost += cfg.lam_ev * min(1, nc / 3) * (crk_cnt[idx] * (st != 0)).sum(1) / nc
                nw = wflag[idx].sum()
                if nw > 0:
                    cost += cfg.lam_ev * min(1, nw / 10) * (wflag[idx] * (st != 2)).sum(1) / nw
            d = deltas[np.argmin(cost)]
            new = pred + cfg.kp * d
            om = float(np.clip(om + cfg.ki * d, w_lo, w_hi))
        phi[k] = max(new, phi[k - 1] + 0.3 * w_lo * DT)         # never stall
    phi = np.maximum.accumulate(phi) + 1e-7 * np.arange(N)
    return dict(phi=phi, crk_times=np.array(crk_times), wflag=wflag)


# ----------------------------------------------------------------------------
# 4. Boundary refinement -> per-breath segmentation ("beats")
# ----------------------------------------------------------------------------
def refine(phi, fr, cfg):
    """Per-breath boundaries. Snap to envelope valleys when possible; otherwise
    fall back to the tracker's own phase boundaries (never drop a breath)."""
    tt, env = fr["tt"], fr["env"]
    b1 = cfg.fi
    b2 = b1 + cfg.pi
    b3 = b2 + cfg.fe
    pe = 1 - b3

    def t_of(p):
        return float(np.interp(p, phi, tt))

    Tm = (tt[-1] - tt[0]) / max(phi[-1] - phi[0], 1e-6)       # mean breath period (s)
    half_w = float(np.clip(0.2 * Tm, 0.15, 0.45))

    def valley(tc, half=None):
        half = half_w if half is None else half
        a, b = np.searchsorted(tt, tc - half), np.searchsorted(tt, tc + half)
        if b - a < 5 or b > len(tt):
            return None
        seg = env[a:b]
        m = int(np.argmin(seg))
        lev = seg[m] + 0.1 * (1 - seg[m])
        i = m
        while i > 0 and seg[i] <= lev:
            i -= 1
        j = m
        while j < len(seg) - 1 and seg[j] <= lev:
            j += 1
        return tt[a + i], tt[a + j]       # (end of previous hump, start of next hump)

    breaths = []
    for k in range(int(np.floor(phi[0])), int(np.ceil(phi[-1]))):
        if min(k + 1, phi[-1]) - max(k, phi[0]) < 0.5:      # need >= half a cycle of data
            continue
        b = dict(onset=t_of(k), insp_end=t_of(k + b1), exp_start=t_of(k + b2),
                 exp_end=t_of(k + b3), end=t_of(k + 1), refined=False)
        v0, v1, v2 = valley(t_of(k - pe / 2)), valley(t_of(k + b1 + cfg.pi / 2)), valley(t_of(k + 1 - pe / 2))
        if v0 and v1 and v2:
            r = dict(onset=v0[1], insp_end=v1[0], exp_start=v1[1],
                     exp_end=v2[0], end=v2[1], refined=True)
            if r["onset"] < r["insp_end"] <= r["exp_start"] < r["exp_end"] <= r["end"]:
                b = r
        if b["end"] > b["onset"]:
            breaths.append(b)
    return breaths


def frame_labels(phi, tt, breaths, cfg, floor):
    lab = template(phi, cfg, floor)[2].copy()   # tracker label as fallback
    for b in breaths:
        for lo, hi, v in ((b["onset"], b["insp_end"], 0), (b["insp_end"], b["exp_start"], 1),
                          (b["exp_start"], b["exp_end"], 2), (b["exp_end"], b["end"], 3)):
            lab[(tt >= lo) & (tt < hi)] = v
    return lab


def wheeze_intervals(wflag, wf, tt, min_frames, tol=25.0):
    """Runs of flagged frames whose dominant frequency stays within `tol` Hz
    from frame to frame (a tonal ridge), at least `min_frames` long."""
    out, k, N = [], 0, len(wflag)
    while k < N:
        if wflag[k]:
            j = k + 1
            while j < N and wflag[j] and (tol is None or abs(wf[j] - wf[j - 1]) <= tol):
                j += 1
            if j - k >= min_frames:
                out.append((tt[k], tt[j - 1], float(np.median(wf[k:j]))))
            k = j
        else:
            k += 1
    return out


def beat_vectors(breaths, crk, whz):
    """One feature vector per breath: durations, I:E, crackle position, wheeze."""
    vecs = []
    for b in breaths:
        ti, te = b["insp_end"] - b["onset"], b["exp_end"] - b["exp_start"]
        c_in = crk[(crk >= b["onset"]) & (crk < b["insp_end"])]
        c_ex = crk[(crk >= b["exp_start"]) & (crk < b["exp_end"])]
        u = (c_in - b["onset"]) / max(ti, 1e-6)
        w = [(s, e, f) for s, e, f in whz if s >= b["exp_start"] - 0.1 and s < b["end"]]
        vecs.append(dict(
            duration=b["end"] - b["onset"], t_insp=ti, t_exp=te, ie_ratio=ti / max(te, 1e-6),
            crackles_early_insp=int((u < 1 / 3).sum()),
            crackles_mid_insp=int(((u >= 1 / 3) & (u < 2 / 3)).sum()),
            crackles_late_insp=int((u >= 2 / 3).sum()),
            crackles_exp=len(c_ex),
            wheeze_dur=sum(e - s for s, e, _ in w),
            wheeze_freq=float(np.mean([f for _, _, f in w])) if w else 0.0,
            event_density=(len(c_in) + len(c_ex)) / max(b["end"] - b["onset"], 1e-6)))
    return vecs


def run_lungbeat(x, cfg=None, use_gate=True, use_feedback=True, fr=None):
    cfg = cfg or Cfg()
    fr = fr or frontend(x)
    tr = track(fr, cfg, use_gate, use_feedback)
    breaths = refine(tr["phi"], fr, cfg)
    lab = frame_labels(tr["phi"], fr["tt"], breaths, cfg, fr["floor"])
    whz = wheeze_intervals(tr["wflag"], fr["wf"], fr["tt"], cfg.min_wheeze_frames, cfg.wz_tol)
    return dict(fr=fr, phi=tr["phi"], breaths=breaths, labels=lab, crackles=tr["crk_times"],
                wheezes=whz, wflag=tr["wflag"], tt=fr["tt"],
                beats=beat_vectors(breaths, tr["crk_times"], whz))


# ----------------------------------------------------------------------------
# 5. Fixed-window baseline
# ----------------------------------------------------------------------------
def fixed_baseline_events(fr, crk_thr, wz_thr, min_frames=6):
    """Same detectors, no phase: one global threshold."""
    crk = fr["ct"][fr["cs"] > crk_thr]
    whz = wheeze_intervals((fr["wdb"] > wz_thr).astype(float), fr["wf"], fr["tt"], min_frames, Cfg.wz_tol)
    return crk, whz


# ----------------------------------------------------------------------------
# 6. Evaluation
# ----------------------------------------------------------------------------
def f1_events(det, truth, tol=0.03):
    if len(det) == 0 or len(truth) == 0:
        return 0.0 if len(truth) else 1.0
    rec = np.mean([np.min(np.abs(det - t)) <= tol for t in truth])
    prec = np.mean([np.min(np.abs(truth - d)) <= tol for d in det])
    return 0.0 if rec + prec == 0 else 2 * prec * rec / (prec + rec)


def wheeze_f1(det, truth, tt):
    def mask(iv):
        m = np.zeros(len(tt), bool)
        for iv_ in iv:
            m |= (tt >= iv_[0]) & (tt <= iv_[1])
        return m
    a, b = mask(det), mask(truth)
    tp = (a & b).sum()
    return 1.0 if a.sum() + b.sum() == 0 else 2 * tp / (a.sum() + b.sum())


def onset_error(true_on, est_on, tol=0.5):
    est_on = np.asarray(est_on)
    if len(est_on) == 0:
        return np.nan, 0.0
    lo, hi = est_on.min() - tol, est_on.max() + tol
    t = true_on[(true_on > lo) & (true_on < hi)]
    err = np.array([np.min(np.abs(est_on - v)) for v in t])
    ok = err < tol
    return (err[ok].mean() * 1000 if ok.any() else np.nan), ok.mean() if len(ok) else 0.0


def fixed_window_stats(breaths, L):
    on = np.array([b["onset"] for b in breaths])
    en = np.array([b["end"] for b in breaths])
    dist = np.abs(on - np.round(on / L) * L)
    cut = np.floor(on / L) != np.floor((en - 1e-6) / L)
    return dist.mean() * 1000, cut.mean()


def evaluate(sig, out, fr):
    tt = out["tt"]
    true_lab = sig["labels"][np.minimum((tt * FS).astype(int), len(sig["labels"]) - 1)]
    acc4 = np.mean(out["labels"] == true_lab)
    act = np.isin(true_lab, (0, 2))
    acc_ie = np.mean(out["labels"][act] == true_lab[act])
    mae, det = onset_error(np.array([b["onset"] for b in sig["breaths"]]),
                           [b["onset"] for b in out["breaths"]])
    return dict(acc4=acc4, acc_ie=acc_ie, onset_mae_ms=mae, onset_rate=det,
                crk_f1=f1_events(out["crackles"], sig["crackles"]),
                whz_f1=wheeze_f1(out["wheezes"], [(a, b) for a, b, _ in sig["wheezes"]], tt))


def best_fixed_events(fr, sig):
    """Fixed-window pipeline with the threshold tuned per recording (generous)."""
    tt = fr["tt"]
    truth_w = [(a, b) for a, b, _ in sig["wheezes"]]
    bc = max(f1_events(fixed_baseline_events(fr, c, 99)[0], sig["crackles"]) for c in (3, 4, 5, 6, 8, 10, 14, 20))
    bw = max(wheeze_f1(fixed_baseline_events(fr, 99, w)[1], truth_w, tt) for w in (10, 12, 14, 16, 18, 20, 24))
    return bc, bw


CONDITIONS = [
    ("clean   SNR 15 dB, 16 bpm", dict(snr_db=15, rate_bpm=16)),
    ("noisy   SNR  5 dB, 16 bpm", dict(snr_db=5, rate_bpm=16)),
    ("fast    SNR 15 dB, 26 bpm", dict(snr_db=15, rate_bpm=26)),
]


def benchmark(seeds=(0, 1, 2, 3), duration=60.0):
    cfg = Cfg()
    print(f"{'condition':28s} {'method':26s} {'onset MAE':>9s} {'phase acc':>9s} {'I/E acc':>8s} {'crackle F1':>10s} {'wheeze F1':>9s}")
    for name, kw in CONDITIONS:
        R = {k: [] for k in ("full", "nofb", "nogate", "den_all", "den_phase")}
        FB, FIX = [], {2: [], 5: [], 8: []}
        for sd in seeds:
            sig = synth_lung(duration, seed=sd, crackle_per_breath=3, wheeze_prob=0.5, **kw)
            fr = frontend(sig["x"])
            xd = denoise(sig["x"])
            fr_all = frontend(xd)                      # denoise everything
            fr_phase = frontend(xd, x_crk=sig["x"])    # denoise phase/wheeze path only
            for key, (g, f) in dict(full=(True, True), nofb=(True, False), nogate=(False, True)).items():
                R[key].append(evaluate(sig, run_lungbeat(sig["x"], cfg, g, f, fr), fr))
            R["den_all"].append(evaluate(sig, run_lungbeat(xd, cfg, True, True, fr_all), fr_all))
            R["den_phase"].append(evaluate(sig, run_lungbeat(xd, cfg, True, True, fr_phase), fr_phase))
            FB.append(best_fixed_events(fr, sig))
            for L in FIX:
                FIX[L].append(fixed_window_stats(sig["breaths"], L))
        m = lambda lst, k: np.nanmean([r[k] for r in lst])
        for key, label in (("full", "LungBeat (full)"), ("nofb", "LungBeat - no feedback"),
                           ("nogate", "LungBeat - no gating"),
                           ("den_all", "Denoise all + LungBeat"),
                           ("den_phase", "Denoise phase only + LB")):
            r = R[key]
            print(f"{name:28s} {label:26s} {m(r,'onset_mae_ms'):7.0f}ms {m(r,'acc4'):9.2f} {m(r,'acc_ie'):8.2f} "
                  f"{m(r,'crk_f1'):10.2f} {m(r,'whz_f1'):9.2f}")
        print(f"{name:28s} {'Fixed windows (tuned thr)':26s} {'n/a':>9s} {'n/a':>9s} {'n/a':>8s} "
              f"{np.mean([a for a,_ in FB]):10.2f} {np.mean([b for _,b in FB]):9.2f}")
        for L in FIX:
            d = np.mean([a for a, _ in FIX[L]])
            c = np.mean([b for _, b in FIX[L]])
            print(f"{'':28s} fixed {L} s: boundary-to-breath-onset distance {d:5.0f} ms, "
                  f"{c*100:4.0f}% of breaths cut in half")
        print()


def demo_plot(path="lungbeat_demo.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sig = synth_lung(40, seed=1, crackle_per_breath=3, wheeze_prob=0.5, snr_db=10)
    out = run_lungbeat(sig["x"])
    fr, tt = out["fr"], out["tt"]
    cols = ["#4c9be8", "#cccccc", "#f0a050", "#eeeeee"]
    fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    for a, lab, title in ((ax[0], sig["labels"][np.minimum((tt * FS).astype(int), len(sig["labels"]) - 1)], "Ground truth"),
                          (ax[1], out["labels"], "LungBeat estimate")):
        a.plot(tt, fr["env"], "k", lw=1)
        for k in range(len(tt) - 1):
            a.axvspan(tt[k], tt[k + 1], color=cols[lab[k]], alpha=0.35, lw=0)
        a.set_title(title)
    for c in sig["crackles"]:
        ax[0].axvline(c, color="r", lw=0.6)
    for c in out["crackles"]:
        ax[1].axvline(c, color="r", lw=0.6)
    for s, e, _ in out["wheezes"]:
        ax[1].axvspan(s, e, ymin=0.9, color="g")
    ax[1].set_xlabel("time (s)  [blue=inspiration, orange=expiration, red=crackle, green=wheeze]")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    print("saved", path)


if __name__ == "__main__":
    benchmark()
    if "--plot" in sys.argv:
        demo_plot()
