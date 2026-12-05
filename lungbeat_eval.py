#!/usr/bin/env python3
"""
Evaluate the LungBeat phase-locked tracker (lungbeat_core.py) on ICBHI recordings and report
cycle COVERAGE, BOUNDARY agreement and NULL-MODEL values with explicit, printed definitions.

Usage (put this file next to lungbeat_core.py):
    python lungbeat_icbhi_eval.py "C:\\path\\to\\ICBHI\\audio_and_txt_files"
Options:
    --denoise        apply the optional spectral denoiser before tracking (default: off)
    --tol 0.3        boundary tolerance in seconds (default 0.3)
    --n-null 200     number of null draws per recording (default 200)
    --limit N        only the first N recordings (for a quick test)
    --out DIR        output folder (default: lungbeat_eval_out)

Definitions (all reported as % of reference cycles, pooled over recordings)
  Predicted breath      = interval (onset, end) from the tracker; consecutive breaths share a boundary.
  Boundary set          = all predicted onsets and ends.
  coverage_union(t)     = reference cycle counts as covered if at least a fraction t of its duration lies
                          inside the UNION of predicted breaths. One predicted breath can therefore cover
                          several reference cycles (many-to-one). Reported for t = 0.3, 0.5, 0.8.
  coverage_1to1_iou0.3  = share of reference cycles matched ONE-TO-ONE (greedy, descending IoU) to a
                          predicted breath with IoU >= 0.3. Cannot exceed n_predicted / n_reference.
  bnd_any               = reference cycle has a predicted boundary within +-tol of its start OR its end.
  bnd_onset             = a predicted ONSET within +-tol of the reference start.
  bnd_both              = a predicted boundary within +-tol of its start AND one within +-tol of its end.
Null models (same metrics; per recording the same NUMBER of boundaries as the tracker produced)
  null_uniform          = boundaries drawn uniformly at random over the recording.
  null_periodic         = boundaries equally spaced at the tracker's median cycle length, random phase.
  Consecutive null boundaries form the null "breaths". Mean and 2.5-97.5 percentile over draws are given.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lungbeat_core as lb


def load_wav(path):
    try:
        import soundfile as sf
        x, sr = sf.read(str(path), always_2d=False)
    except ImportError:
        from scipy.io import wavfile
        sr, x = wavfile.read(str(path))
        if x.dtype.kind in "iu":
            x = x.astype(float) / np.iinfo(x.dtype).max
        else:
            x = x.astype(float)
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x, int(sr)


def to_fs(x, sr, fs=lb.FS):
    if sr == fs:
        return x
    g = np.gcd(sr, fs)
    return signal.resample_poly(x, fs // g, sr // g)


def read_refs(txt):
    refs = []
    for line in Path(txt).read_text(errors="ignore").splitlines():
        p = line.split()
        if len(p) >= 2:
            try:
                s, e = float(p[0]), float(p[1])
                if e > s:
                    refs.append((s, e))
            except ValueError:
                pass
    return refs


def union(ivs):
    out = []
    for s, e in sorted(ivs):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def overlap_len(ref, uni):
    s, e = ref
    return sum(max(0.0, min(e, b) - max(s, a)) for a, b in uni)


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    un = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / un if un > 0 else 0.0


def greedy_match_count(refs, preds, thr=0.3):
    cand = [(iou(r, p), i, j) for i, r in enumerate(refs) for j, p in enumerate(preds) if iou(r, p) >= thr]
    cand.sort(key=lambda t: (-t[0], t[1], t[2]))
    ur, up, n = set(), set(), 0
    for v, i, j in cand:
        if i not in ur and j not in up:
            ur.add(i)
            up.add(j)
            n += 1
    return n


def metrics(refs, pred_ivs, onsets, boundaries, tol):
    """Counts (not percentages) for one recording."""
    uni = union(pred_ivs)
    b = np.asarray(sorted(boundaries))
    on = np.asarray(sorted(onsets))
    c = dict(n_ref=len(refs), cov30=0, cov50=0, cov80=0, bnd_any=0, bnd_onset=0, bnd_both=0)
    for r in refs:
        f = overlap_len(r, uni) / (r[1] - r[0])
        c["cov30"] += f >= 0.3
        c["cov50"] += f >= 0.5
        c["cov80"] += f >= 0.8
        ds = np.min(np.abs(b - r[0])) if len(b) else 9e9
        de = np.min(np.abs(b - r[1])) if len(b) else 9e9
        c["bnd_any"] += (ds <= tol) or (de <= tol)
        c["bnd_both"] += (ds <= tol) and (de <= tol)
        c["bnd_onset"] += (len(on) > 0 and np.min(np.abs(on - r[0])) <= tol)
    c["cov_1to1"] = greedy_match_count(refs, pred_ivs, 0.3)
    return c


def null_boundaries(kind, n_b, duration, period, rng):
    if n_b < 2:
        return np.array([])
    if kind == "uniform":
        return np.sort(rng.uniform(0, duration, n_b))
    start = rng.uniform(0, period)
    return np.arange(start, duration, period)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("icbhi_dir")
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="lungbeat_eval_out")
    a = ap.parse_args()

    root = Path(a.icbhi_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wavs = sorted(p for p in root.rglob("*.wav") if p.with_suffix(".txt").exists())
    if a.limit:
        wavs = wavs[:a.limit]
    if not wavs:
        raise SystemExit("No wav+txt pairs found.")

    rng = np.random.default_rng(0)
    keys = ["n_ref", "cov30", "cov50", "cov80", "cov_1to1", "bnd_any", "bnd_onset", "bnd_both"]
    tot = {k: 0 for k in keys}
    null_tot = {kind: np.zeros((a.n_null, len(keys))) for kind in ("uniform", "periodic")}
    rows, n_pred_total, fails = [], 0, []
    t0 = time.time()

    for k, w in enumerate(wavs, 1):
        try:
            x, sr = load_wav(w)
            x = to_fs(x, sr)
            x = x - x.mean()
            if a.denoise:
                x = lb.denoise(x)
            res = lb.run_lungbeat(x)
            breaths = res["breaths"]
            refs = read_refs(w.with_suffix(".txt"))
            if not refs:
                continue
            dur = len(x) / lb.FS
            pred = [(b["onset"], b["end"]) for b in breaths]
            onsets = [b["onset"] for b in breaths]
            bnds = sorted(set(onsets) | {b["end"] for b in breaths})
            c = metrics(refs, pred, onsets, bnds, a.tol)
            for kk in keys:
                tot[kk] += c[kk]
            n_pred_total += len(pred)
            rows.append(dict(recording=w.name, n_ref=len(refs), n_pred=len(pred), **{kk: c[kk] for kk in keys[1:]}))
            period = float(np.median([e - s for s, e in pred])) if pred else 3.0
            for kind in null_tot:
                for d in range(a.n_null):
                    nb = null_boundaries(kind, len(bnds), dur, period, rng)
                    nint = list(zip(nb[:-1], nb[1:])) if len(nb) > 1 else []
                    cn = metrics(refs, nint, nb[:-1] if len(nb) else [], nb, a.tol)
                    null_tot[kind][d] += [cn[kk] for kk in keys]
        except Exception as ex:
            fails.append((w.name, repr(ex)))
        if k % 25 == 0:
            print(f"{k}/{len(wavs)} recordings, {time.time()-t0:.0f}s", flush=True)

    nref = tot["n_ref"]
    pct = lambda v: 100.0 * v / max(nref, 1)
    summary = dict(
        recordings_processed=len(rows),
        recordings_failed=len(fails),
        n_reference_cycles=nref,
        n_predicted_breaths=n_pred_total,
        one_to_one_coverage_upper_bound_pct=100.0 * min(1.0, n_pred_total / max(nref, 1)),
        tolerance_s=a.tol,
        denoise=a.denoise,
        tracker={k: float(v) if not isinstance(v, tuple) else list(v) for k, v in vars(lb.Cfg()).items()},
        method={kk: pct(tot[kk]) for kk in keys[1:]},
        null={},
    )
    for kind, arr in null_tot.items():
        pc = 100.0 * arr[:, 1:] / max(nref, 1)
        summary["null"][kind] = {
            kk: dict(
                mean=float(pc[:, i].mean()),
                lo=float(np.percentile(pc[:, i], 2.5)),
                hi=float(np.percentile(pc[:, i], 97.5)),
            )
            for i, kk in enumerate(keys[1:])
        }

    pd.DataFrame(rows).to_csv(out / "per_recording.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 86)
    print(f"Recordings {len(rows)} (failed {len(fails)}) | reference cycles {nref} | predicted breaths {n_pred_total}")
    print(
        f"One-to-one upper bound on coverage: {summary['one_to_one_coverage_upper_bound_pct']:.1f}%"
        f"   tol = +-{a.tol} s   denoise={a.denoise}"
    )
    print(f"{'measure (% of reference cycles)':32s}{'tracker':>10s}{'null_uniform':>22s}{'null_periodic':>22s}")
    print("-" * 86)
    labels = {
        "cov30": "coverage_union(0.3)",
        "cov50": "coverage_union(0.5)",
        "cov80": "coverage_union(0.8)",
        "cov_1to1": "coverage_1to1_iou0.3",
        "bnd_any": "bnd_any",
        "bnd_onset": "bnd_onset",
        "bnd_both": "bnd_both",
    }
    for kk in keys[1:]:
        m = summary["method"][kk]
        nu = summary["null"]["uniform"][kk]
        np_ = summary["null"]["periodic"][kk]
        nu_str = f"{nu['mean']:5.1f} [{nu['lo']:4.1f}, {nu['hi']:4.1f}]"
        np_str = f"{np_['mean']:5.1f} [{np_['lo']:4.1f}, {np_['hi']:4.1f}]"
        print(f"{labels[kk]:32s}{m:9.1f}%{nu_str:>22s}{np_str:>22s}")
    print("=" * 86)
    print(f"Saved results to: {out.resolve()}")


if __name__ == "__main__":
    main()