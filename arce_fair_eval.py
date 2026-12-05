"""
arce_fair_eval.py - closes two reviewer objections for ARCE-HS3.

 1. Baselines not tuned like HS3  -> tune fixed windowing on DEV patients only, same objective,
                                     report constrained / free / period-matched variants.
 2. No noise-only validation      -> false segments per minute on phase-randomised real
                                     recordings, synthetic coloured noise, and optional real
                                     noise clips (--noise-dir).

Keep next to arce_hs3_experiment.py and hs4_refine.py (only its envelope/period helpers are used).

Usage
  python arce_fair_eval.py --limit 30 --workers 1        # smoke test
  python arce_fair_eval.py --workers 4 | Tee-Object -FilePath fair_report.txt
  python arce_fair_eval.py --workers 4 --noise-dir D:\\noise_clips
Flags: --skip-noise, --n-surrogate 60, --n-synth 10, --max-seg-ratio 1.05, plus all HS3 flags.
Not tuned here: ARCE_frozen (frozen by definition) and ARCE_valley_final (its parameters live in
arce_ha_experiment.py, which this script does not modify; tune them there on dev if you can).
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import arce_ha_experiment as base
import arce_hs_experiment as hs
import arce_hs2_experiment as h2
import arce_hs3_experiment as h3
import hs4_refine as r4

FW_C = "Fixed_tuned_constrained"
FW_F = "Fixed_tuned_free"
FW_P = "Fixed_period_matched"
NEW = (FW_C, FW_F, FW_P)
ALGORITHMS = h3.ALGORITHMS + NEW
PAIRS = (
    (h3.ALG_HS3, "Fixed_window_reference"),
    (h3.ALG_HS3, FW_C),
    (h3.ALG_HS3, FW_F),
    (h3.ALG_HS3, FW_P),
    (h3.ALG_HS3, h3.ALG_HS2),
    (h3.ALG_HS3, "ARCE_frozen"),
    (h3.ALG_HS3, "ARCE_valley_final"),
)


@dataclass(frozen=True)
class FairParams(h3.HS3Params):
    # HS3 = sweep2 winner
    rescue_min_region_sec: float = 1.2
    ext_max_sec: float = 2.0
    ext_drop_db: float = 14.0
    # tuned baselines (filled by tune_baselines)
    fw_win: float = 2.0
    fw_hop: float = 2.0
    fwu_win: float = 2.0
    fwu_hop: float = 1.0
    pm_scale: float = 1.0


# ------------------------------------------------------------ baselines
def fixed_tiles(duration, win, hop, min_last=0.5):
    """Windows of length `win` every `hop` s; a final partial window is kept if >= min_last."""
    out, t = [], 0.0
    while t + win <= duration + 1e-9:
        out.append((t, t + win))
        t += hop
    if duration - t >= min_last and t + win > duration:
        out.append((t, duration))
    return out


def period_of(audio, sr):
    env, efs = r4.envelope(audio, sr)
    return r4.estimate_period(env, efs)


def pm_tiles(duration, period, scale):
    w = max(0.5, scale * period)
    return fixed_tiles(duration, w, w)


# --------------------------------------------------------- run everything
def run_all(audio, sr, hp, rp, p: FairParams):
    """Returns ({alg: (segments, runtime_sec)}, ctx3)."""
    timed = {}
    t0 = time.perf_counter()
    timed["ARCE_frozen"] = (base.arce_frozen(audio, sr)[0], time.perf_counter() - t0)
    t0 = time.perf_counter()
    ctx3 = h3.build_ctx3(audio, sr, hp, p)
    t_ctx = time.perf_counter() - t0
    for name, ur, ue in ((h3.ALG_HS2, False, False), (h3.ALG_RESCUE, True, False),
                         (h3.ALG_EXTEND, False, True), (h3.ALG_HS3, True, True)):
        t1 = time.perf_counter()
        timed[name] = (h3.arce_hs3(ctx3, hp, rp, p, use_rescue=ur, use_extend=ue),
                       t_ctx + time.perf_counter() - t1)
    t0 = time.perf_counter()
    timed["ARCE_valley_final"] = (base.arce_valley_final(audio, sr), time.perf_counter() - t0)
    t0 = time.perf_counter()
    timed["Fixed_window_reference"] = (base.fixed_windows(audio, sr), time.perf_counter() - t0)
    dur = len(audio) / sr
    t0 = time.perf_counter()
    timed[FW_C] = (fixed_tiles(dur, p.fw_win, p.fw_hop), time.perf_counter() - t0)
    timed[FW_F] = (fixed_tiles(dur, p.fwu_win, p.fwu_hop), 0.0)
    t0 = time.perf_counter()
    timed[FW_P] = (pm_tiles(dur, period_of(audio, sr), p.pm_scale), time.perf_counter() - t0)
    return timed, ctx3


def process_recording5(job) -> dict:
    wav_str, hp_d, rp_d, hp3_d = job
    hp, rp, p = hs.HSParams(**hp_d), h2.RelParams(**rp_d), FairParams(**hp3_d)
    wav = Path(wav_str)
    out = {"recording": None, "metrics": [], "segments": [], "pairs": [], "error": None}
    try:
        audio, sr = base.preprocess(wav)
        refs = base.read_refs(wav.with_suffix(".txt"))
        if not refs:
            out["error"] = {"recording": wav.name, "error": "No readable reference annotation"}
            return out
        pid = base.patient_id(wav.name)
        timed, ctx3 = run_all(audio, sr, hp, rp, p)
        out["recording"] = {
            "recording": wav.name, "patient": pid, "split": hs.split_of(pid),
            "duration_sec": len(audio) / sr, "reference_cycles": len(refs),
            "relaxed_candidates": len(ctx3.relaxed),
            **{f"n_pred_{a}": len(timed[a][0]) for a in ALGORITHMS},
        }
        for alg, (preds, runtime) in timed.items():
            merged, fragmented = hs.boundary_diagnostics(refs, preds)
            for thr in base.IOU_THRESHOLDS:
                out["metrics"].append({
                    "recording": wav.name, "patient": pid, "split": hs.split_of(pid),
                    "algorithm": alg, "IoU_threshold": thr,
                    "reference_cycles": len(refs), "predicted_segments": len(preds),
                    **base.score_intervals(refs, preds, thr), "runtime_sec": runtime,
                    "n_merged_preds": merged, "n_fragmented_refs": fragmented,
                })
            for ri, pi, v in h3.matched_pairs(refs, preds, 0.30):
                out["pairs"].append({
                    "recording": wav.name, "split": hs.split_of(pid), "algorithm": alg, "IoU": v,
                    "start_err": preds[pi][0] - refs[ri][0], "end_err": preds[pi][1] - refs[ri][1],
                })
            for i, (s, e) in enumerate(preds, 1):
                out["segments"].append({"recording": wav.name, "algorithm": alg, "segment_id": i,
                                        "start_sec": s, "end_sec": e, "duration_sec": e - s})
    except Exception as exc:
        out["error"] = {"recording": wav.name, "error": repr(exc)}
    return out


# --------------------------------------------- 1. tune baselines (DEV only)
def tune_baselines(wavs, out_dir: Path, p0: FairParams, max_seg_ratio):
    dev = [w for w in wavs if hs.split_of(base.patient_id(w.name)) == "dev"]
    print(f"Baseline tuning: caching {len(dev)} dev recordings ...", flush=True)
    cache = []
    for w in dev:
        try:
            audio, sr = base.preprocess(w)
            refs = base.read_refs(w.with_suffix(".txt"))
            if refs:
                cache.append((len(audio) / sr, refs, period_of(audio, sr)))
        except Exception as exc:
            print(f"  skip {w.name}: {exc!r}")

    def evaluate(make):
        tot = {t: np.zeros(3) for t in base.IOU_THRESHOLDS}
        n_pred = n_ref = 0
        for dur, refs, per in cache:
            preds = make(dur, per)
            n_pred += len(preds)
            n_ref += len(refs)
            for t in base.IOU_THRESHOLDS:
                m = base.score_intervals(refs, preds, t)
                tot[t] += (m["TP"], m["FP"], m["FN"])
        f1 = {t: float(2 * v[0] / (2 * v[0] + v[1] + v[2])) if v.sum() else 0.0 for t, v in tot.items()}
        return {**{f"micro_F1_IoU{t}": v for t, v in f1.items()},
                "objective": float(np.mean(list(f1.values()))),
                "segs_per_cycle": n_pred / max(n_ref, 1)}

    rows = []
    for win in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        for hr in (0.5, 0.75, 1.0):
            hop = win * hr
            rows.append({"family": "fixed", "win": win, "hop": hop, "scale": np.nan,
                         **evaluate(lambda d, per, w=win, h=hop: fixed_tiles(d, w, h))})
    for sc in (0.6, 0.8, 1.0, 1.2, 1.4):
        rows.append({"family": "period", "win": np.nan, "hop": np.nan, "scale": sc,
                     **evaluate(lambda d, per, s=sc: pm_tiles(d, per, s))})
    df = pd.DataFrame(rows).sort_values("objective", ascending=False)
    df.to_csv(out_dir / "baseline_tuning_dev_only.csv", index=False)

    fx, pm = df[df.family == "fixed"], df[df.family == "period"]
    ok = fx[fx.segs_per_cycle <= max_seg_ratio] if max_seg_ratio else fx
    note = ""
    if ok.empty:
        ok, note = fx, f"NOTE: no fixed setting had dev segs_per_cycle <= {max_seg_ratio}; using best overall."
    c, f = ok.iloc[0], fx.iloc[0]
    pmc = pm[pm.segs_per_cycle <= max_seg_ratio] if max_seg_ratio else pm
    pbest = (pmc if not pmc.empty else pm).iloc[0]
    best = replace(p0, fw_win=float(c.win), fw_hop=float(c.hop), fwu_win=float(f.win),
                   fwu_hop=float(f.hop), pm_scale=float(pbest.scale))
    print("\nBaseline tuning (DEV only), top fixed settings:")
    print(fx.head(5).round(4).to_string(index=False))
    print("Period-matched settings:")
    print(pm.round(4).to_string(index=False))
    print(f"\nSelected -> constrained: win {c.win} hop {c.hop} | free: win {f.win} hop {f.hop} "
          f"| period-matched scale {pbest.scale}")
    if note:
        print(note)
    return best


# ------------------------------------------------- 2. noise-only validation
def phase_randomise(a, rng):
    X = np.fft.rfft(a)
    ph = rng.uniform(0, 2 * np.pi, len(X))
    ph[0] = 0.0
    if len(a) % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(X) * np.exp(1j * ph), n=len(a))


def coloured_noise(n, alpha, rng):
    X = rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)
    f = np.arange(len(X), dtype=float)
    f[0] = 1.0
    x = np.fft.irfft(X / f ** (alpha / 2), n=n)
    return x / (np.std(x) + 1e-12)


def boot_ci(x, rng, n=2000):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.nan, np.nan
    m = x[rng.integers(0, x.size, (n, x.size))].mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def noise_eval(wavs, out_dir: Path, hp, rp, p, n_surr, n_synth, noise_dir, seed):
    rng = np.random.default_rng(seed)
    dev = [w for w in wavs if hs.split_of(base.patient_id(w.name)) == "dev"][:n_surr]
    clips, sr0, stds = [], None, []
    for w in dev:
        try:
            a, sr = base.preprocess(w)
            sr0 = sr0 or sr
            stds.append(float(np.std(a)))
            clips.append(("phase_randomised_real", w.name, phase_randomise(a, rng), sr))
        except Exception as exc:
            print(f"  noise skip {w.name}: {exc!r}")
    if sr0:
        level, n = float(np.median(stds)) if stds else 0.05, int(30 * sr0)
        for kind, alpha in (("white", 0.0), ("pink", 1.0), ("brown", 2.0)):
            for i in range(n_synth):
                clips.append((f"synthetic_{kind}", f"{kind}_{i}", level * coloured_noise(n, alpha, rng), sr0))
    if noise_dir:
        for w in sorted(Path(noise_dir).rglob("*.wav")):
            try:
                a, sr = base.preprocess(w)
                clips.append(("real_noise_clips", w.name, a, sr))
            except Exception as exc:
                print(f"  noise skip {w.name}: {exc!r}")
    if not clips:
        print("Noise validation: no clips.")
        return
    print(f"\nNoise validation: {len(clips)} clips ...", flush=True)
    rows = []
    for src, name, a, sr in clips:
        try:
            timed, _ = run_all(a, sr, hp, rp, p)
            dur = len(a) / sr
            for alg, (preds, _) in timed.items():
                rows.append({"source": src, "clip": name, "algorithm": alg, "duration_sec": dur,
                             "n_segments": len(preds), "segs_per_min": 60 * len(preds) / dur})
        except Exception as exc:
            print(f"  noise error {name}: {exc!r}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "noise_validation_per_clip.csv", index=False)
    summ = []
    for (src, alg), g in df.groupby(["source", "algorithm"]):
        lo, hi = boot_ci(g["segs_per_min"], rng)
        summ.append({"source": src, "algorithm": alg, "clips": len(g),
                     "mean_false_segs_per_min": g["segs_per_min"].mean(),
                     "ci95_low": lo, "ci95_high": hi,
                     "clips_with_any_segment_%": 100 * (g["n_segments"] > 0).mean()})
    sdf = pd.DataFrame(summ)
    sdf["algorithm"] = pd.Categorical(sdf["algorithm"], list(ALGORITHMS), ordered=True)
    sdf = sdf.sort_values(["source", "algorithm"])
    sdf.to_csv(out_dir / "noise_validation_summary.csv", index=False)
    print("\nNOISE-ONLY CLIPS: false segments per minute (lower is better).")
    print("Read HS3 relative to HS2/frozen: zero is not expected on stationary noise.")
    print("Fixed windows cannot reject noise at all: their rate is set by the hop (60/hop).")
    print(sdf.round(3).to_string(index=False))


# -------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--skip-noise", action="store_true")
    ap.add_argument("--noise-dir", type=Path, default=None)
    ap.add_argument("--n-surrogate", type=int, default=60)
    ap.add_argument("--n-synth", type=int, default=10)
    ap.add_argument("--max-seg-ratio", type=float, default=1.05)
    mine, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    h3.OUTPUT_DIR = base.OUTPUT_DIR.parent / "ARCE_fair_eval"
    h3.ALGORITHMS = ALGORITHMS
    base.BOOTSTRAP_PAIRS = PAIRS
    h3.process_recording = process_recording5

    a = argparse.ArgumentParser(add_help=False)
    a.add_argument("--icbhi-dir", type=Path, default=base.ICBHI_DIR)
    a.add_argument("--output-dir", type=Path, default=h3.OUTPUT_DIR)
    a.add_argument("--min-snr-db", type=float, default=6.0)
    a.add_argument("--limit", type=int, default=None)
    a.add_argument("--seed", type=int, default=0)
    known, _ = a.parse_known_args(rest)
    known.output_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted(q for q in known.icbhi_dir.rglob("*.wav") if q.is_file())
    if known.limit:
        wavs = wavs[: known.limit]
    hp, rp = hs.HSParams(), h2.RelParams(min_snr_db=known.min_snr_db)

    chosen = tune_baselines(wavs, known.output_dir, FairParams(), mine.max_seg_ratio or None)
    h3.HS3Params = lambda: chosen          # h3.main() calls HS3Params() with no arguments
    h3.main()
    if not mine.skip_noise:
        noise_eval(wavs, known.output_dir, hp, rp, chosen, mine.n_surrogate, mine.n_synth,
                   mine.noise_dir, known.seed)
