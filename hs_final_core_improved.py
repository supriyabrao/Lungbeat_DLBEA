"""
hs_final_core.py - pure NumPy core of ARCE-HS-final (no dependency on the ARCE scripts).

Idea (Ellis-style dynamic programming, applied to breath cycles)
  Detected region STARTS are accurate cycle onsets (median error ~0.28 s) while region ENDS are not
  (~0.76 s). In ICBHI, cycles tile the recording, so a cycle's end is the next cycle's onset.
  We therefore pick a chain of onsets that (a) have strong onsets and (b) are spaced consistently with
  the recording's breathing period (a missed onset is allowed at a penalty and is filled by equal
  splitting; a very long gap is a "break"). Cycles run from onset to next onset.

Gates (these decide whether a recording emits anything, so noise-only clips stay empty)
  anchor_min : number of strict (HS2) regions required
  acf_gate   : rhythmicity of the smoothed level (autocorrelation peak in the 1.5-6 s lag range)
  min_cov    : fraction of the recording covered by strict regions

Everything takes plain Python lists / NumPy arrays and returns lists of (start_sec, end_sec).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FinalParams:
    # gates
    anchor_min: int = 1
    acf_gate: float = 0.0
    min_cov: float = 0.0
    # period
    period_mode: str = "fixed3"      # fixed3 | acf | anchor
    period_scale: float = 1.0
    # onset chain
    cand_mode: str = "rescue"        # rescue (HS2 + rescue, no extension) | full (HS3 regions)
    lam: float = 1.0                 # weight of the spacing cost against onset strength
    miss_pen: float = 0.5            # cost per missed cycle inside a link
    brk: float = 1.0                 # cost of a break link (gap too long to be filled)
    sigma: float = 0.35              # tolerance of log(interval / period)
    max_m: int = 4                   # longest gap (in periods) that can be filled
    # edges
    edge_snap_sec: float = 1.0
    end_blend: float = 1.0           # 1 = cycle ends at next onset; 0 = at its own region end
    tail_frac: float = 0.8           # minimum length of the last cycle of a chain, in periods (0 = off)


# ----------------------------------------------------------------- features
def acf_peak_lag(env, fs, pmin=1.5, pmax=6.0, fallback=3.0):
    """Unbiased-normalised autocorrelation peak of the level envelope in [pmin, pmax] s."""
    e = np.asarray(env, dtype=float)
    n = len(e)
    if n < 8 or not np.isfinite(e).all():
        return 0.0, fallback
    e = e - e.mean()
    if not np.any(e):
        return 0.0, fallback
    lo = int(round(pmin * fs))
    hi = min(int(round(pmax * fs)), n // 2)
    if hi <= lo:
        return 0.0, fallback
    f = np.fft.rfft(e, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf = acf / (acf[0] + 1e-12)
    lags = np.arange(n)
    acf = acf * n / np.maximum(n - lags, 1)           # unbiased
    k = lo + int(np.argmax(acf[lo:hi + 1]))
    return float(acf[k]), k / fs


def region_peak(lv, fs, c0, s, e):
    a = max(0, int(round((s - c0) * fs)))
    b = min(len(lv), int(round((e - c0) * fs)) + 1)
    if b <= a:
        return float(lv[min(a, len(lv) - 1)]) if len(lv) else 0.0
    return float(np.max(lv[a:b]))


def build_rec(strict, resc, full, lv, hop, c0, duration):
    """Everything hs7() needs for one recording. strict/resc/full are lists of (start, end) in seconds."""
    lv = np.asarray(lv, dtype=float)
    fs = 1.0 / hop
    peak, lag = acf_peak_lag(lv, fs)
    durs = [e - s for s, e in strict]
    p_anchor = float(np.clip(np.median(durs), 1.5, 5.0)) if durs else lag

    def cands(regs):
        return sorted((float(s), float(e), region_peak(lv, fs, c0, s, e)) for s, e in regs)

    return {"strict": [(float(s), float(e)) for s, e in strict],
            "cand_rescue": cands(resc), "cand_full": cands(full),
            "acf_peak": peak, "p_acf": float(lag), "p_anchor": p_anchor,
            "cov": float(sum(e - s for s, e in strict) / max(duration, 1e-9)),
            "duration": float(duration)}


# ---------------------------------------------------------------- baselines
def fixed_tiles(duration, win, hop, min_last=0.5):
    out, t = [], 0.0
    while t + win <= duration + 1e-9:
        out.append((t, t + win))
        t += hop
    if duration - t >= min_last and t + win > duration:
        out.append((t, duration))
    return out


def period_tiles(duration, period, scale):
    w = max(0.5, scale * period)
    return fixed_tiles(duration, w, w)


# ------------------------------------------------------------ onset chain DP
def chain_onsets(cands, P, lam, miss_pen, brk, sigma, max_m):
    """
    cands: sorted list of (start, end, strength).
    Returns (chain, ms): indices of the selected onsets and, for each consecutive pair, the number of
    cycles m between them (m = 0 means a break: the chain is cut there).
    """
    n = len(cands)
    if n == 0:
        return [], []
    st = np.array([c[0] for c in cands], dtype=float)
    sg = np.array([c[2] for c in cands], dtype=float)
    # Robust normalization: a single extreme envelope peak should not flatten the
    # relative scores of all other candidate onsets.
    q_lo, q_hi = np.percentile(sg, [10.0, 90.0])
    rng = q_hi - q_lo
    if rng > 1e-9:
        sn = np.clip((sg - q_lo) / rng, 0.0, 1.0)
    else:
        sn = np.full(n, 0.5, dtype=float)
    best = sn.copy()
    prev = -np.ones(n, dtype=int)
    mm = np.ones(n, dtype=int)
    for j in range(n):
        for i in range(j):
            d = st[j] - st[i]
            if d <= 0:
                continue
            c, m = brk, 0
            for k in range(1, max_m + 1):
                ck = (np.log(d / (k * P)) / sigma) ** 2 + miss_pen * (k - 1)
                if ck < c:
                    c, m = ck, k
            val = best[i] + sn[j] - lam * c
            if val > best[j]:
                best[j], prev[j], mm[j] = val, i, m
    j = int(np.argmax(best))
    chain, ms = [j], []
    while prev[j] >= 0:
        ms.append(int(mm[j]))
        j = int(prev[j])
        chain.append(j)
    chain.reverse()
    ms.reverse()
    return chain, ms


def _equal_cycles(s, e, P, min_len=0.5):
    L = e - s
    if L < min_len:
        return []
    n = max(1, int(round(L / P)))
    cuts = [s + k * L / n for k in range(n + 1)]
    return list(zip(cuts[:-1], cuts[1:]))


def build_cycles(cands, chain, ms, P, duration, edge_snap, blend, tail_frac):
    if not chain:
        return []
    sel = [cands[i] for i in chain]
    out = []

    def tail(s, e_reg, cap):
        near_end = duration - e_reg <= edge_snap
        end = duration if near_end else e_reg
        if tail_frac > 0:
            end = max(end, min(duration, s + tail_frac * P))
        return _equal_cycles(s, min(end, cap), P)

    s0 = sel[0][0]
    first_start = s0
    head_start = 0.0 if s0 <= edge_snap else s0
    if head_start < s0:
        if s0 - head_start >= 0.6 * P:
            out += _equal_cycles(head_start, s0, P)
        else:
            first_start = head_start
    starts = [c[0] for c in sel]
    starts[0] = first_start
    for k in range(len(sel) - 1):
        s_k, s_next, m = starts[k], sel[k + 1][0], ms[k]
        if m == 0:                                    # break: close the chain segment
            out += tail(s_k, sel[k][1], s_next)
        elif m == 1:
            e_k = min(max(sel[k][1], s_k + 0.8), s_next)
            end = blend * s_next + (1.0 - blend) * e_k
            if end - s_k >= 0.5:
                out.append((s_k, end))
        else:
            d = s_next - s_k
            cuts = [s_k + j * d / m for j in range(m + 1)]
            out += list(zip(cuts[:-1], cuts[1:]))
    out += tail(starts[-1], sel[-1][1], duration)
    return [(float(a), float(b)) for a, b in out if b - a >= 0.5]


# ------------------------------------------------------------------ the method
def gate_ok(rec, prm):
    return (len(rec["strict"]) >= prm.anchor_min and rec["acf_peak"] >= prm.acf_gate
            and rec["cov"] >= prm.min_cov)


def period_of(rec, prm):
    P = {"acf": rec["p_acf"], "anchor": rec["p_anchor"]}.get(prm.period_mode, 3.0)
    return float(np.clip(P * prm.period_scale, 1.5, 6.0))


def hs7(rec, prm):
    if not gate_ok(rec, prm):
        return []
    cands = rec["cand_full"] if prm.cand_mode == "full" else rec["cand_rescue"]
    if not cands:
        return []
    P = period_of(rec, prm)
    chain, ms = chain_onsets(cands, P, prm.lam, prm.miss_pen, prm.brk, prm.sigma, prm.max_m)
    return build_cycles(cands, chain, ms, P, rec["duration"], prm.edge_snap_sec,
                        prm.end_blend, prm.tail_frac)


# ------------------------------------------------------------ parameter search
def coordinate_search(options, start, evaluate, passes=3):
    """
    Coordinate-wise search (same budget style for every method).
    options : {name: [values]}; start : {name: value}; evaluate(dict) -> score (higher is better,
    -inf when infeasible). Returns (best_params_dict, best_score, n_evaluations).
    """
    cur, cache = dict(start), {}

    def score(d):
        key = tuple(sorted(d.items()))
        if key not in cache:
            cache[key] = evaluate(d)
        return cache[key]

    best = score(cur)
    for _ in range(passes):
        improved = False
        for name, vals in options.items():
            for v in vals:
                if v == cur[name]:
                    continue
                trial = dict(cur)
                trial[name] = v
                sc = score(trial)
                if sc > best + 1e-9:
                    cur, best, improved = trial, sc, True
        if not improved:
            break
    return cur, best, len(cache)
