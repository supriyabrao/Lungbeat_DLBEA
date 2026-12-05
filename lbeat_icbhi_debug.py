#!/usr/bin/env python3
"""
icbhi_debug.py - see WHY LungBeat succeeds or fails on real ICBHI recordings.

  python lbeat_icbhi_debug.py --data "<audio_and_txt_files folder>" --n 40
      -> table per recording: annotated breathing rate vs LungBeat rate,
         breaths found vs annotated cycles. Also saves debug_plots/*.png
         for the first --plots recordings (default 6).

  python lbeat_icbhi_debug.py --data "..." --file 101_1b1_Al_sc_Meditron
      -> plot just that recording.

Each plot (4 rows):
  1 envelope + EXPERT cycle boundaries (black dashed)
  2 envelope + LungBeat phase labels (blue = inspiration, orange = expiration)
  3 spectral centroid (what separates inspiration from expiration)
  4 LungBeat breath boundaries (green) + crackles (red) + wheezes (purple)
"""
import argparse
import glob
import os

import numpy as np

import lbeat_icbhi_eval as ev
import lbeat_engine as lb


def analyse(wav, mode="none"):
    ann = ev.load_ann(wav[:-4] + ".txt")
    x = ev.load_wav(wav)
    if mode == "none":
        fr = lb.frontend(x)
        xin = x
    else:
        xd = lb.denoise(x)
        fr = lb.frontend(xd, x_crk=x) if mode == "phase" else lb.frontend(xd)
        xin = xd
    out = lb.run_lungbeat(xin, lb.Cfg(), True, True, fr)
    return ann, x, fr, out


def summary_row(name, ann, x, fr, out):
    dur = len(x) / lb.FS
    cyc = ann[:, 1] - ann[:, 0]
    ann_bpm = 60.0 / np.median(cyc) if len(cyc) else np.nan
    phi = out["phi"]
    lb_bpm = 60.0 * (phi[-1] - phi[0]) / (fr["tt"][-1] - fr["tt"][0])
    ref = sum(b.get("refined", False) for b in out["breaths"])
    return dict(name=name, dur=dur, n_ann=len(ann), ann_bpm=ann_bpm, lb_bpm=lb_bpm,
                n_lb=len(out["breaths"]), n_ref=ref, floor=fr["floor"])


def plot(name, ann, x, fr, out, folder="debug_plots"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(folder, exist_ok=True)
    tt = fr["tt"]
    cols = ["#4c9be8", "#cccccc", "#f0a050", "#eeeeee"]
    fig, ax = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
    ax[0].plot(tt, fr["env"], "k", lw=1)
    for s, e, c, w in ann:
        ax[0].axvline(s, color="k", ls="--", lw=0.8)
        ax[0].text(s, ax[0].get_ylim()[1] * 0.95, f"c{int(c)}w{int(w)}", fontsize=7)
    ax[0].set_title(f"{name} - envelope + expert cycle starts (c=crackle, w=wheeze flags)")
    ax[1].plot(tt, fr["env"], "k", lw=1)
    for k in range(len(tt) - 1):
        ax[1].axvspan(tt[k], tt[k + 1], color=cols[out["labels"][k]], alpha=0.35, lw=0)
    ax[1].set_title("LungBeat phase labels (blue = inspiration, orange = expiration)")
    ax[2].plot(tt, fr["cen"], "m", lw=1)
    ax[2].set_title("normalised spectral centroid (high = inspiration-like)")
    ax[3].plot(tt, fr["env"], color="gray", lw=0.8)
    for b in out["breaths"]:
        ax[3].axvline(b["onset"], color="g" if b.get("refined") else "#99cc99", lw=1.2)
    for c in out["crackles"]:
        ax[3].axvline(c, color="r", lw=0.5, alpha=0.7)
    for s, e, _ in out["wheezes"]:
        ax[3].axvspan(s, e, ymin=0.9, color="purple")
    ax[3].set_title("LungBeat breath onsets (dark green = snapped to valley, light = tracker only), "
                    "crackles (red), wheezes (purple)")
    ax[3].set_xlabel("time (s)")
    plt.tight_layout()
    path = os.path.join(folder, name + ".png")
    plt.savefig(path, dpi=100)
    plt.close()
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database\Respiratory_Sound_Database\audio_and_txt_files")
    ap.add_argument("--file", default="")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--plots", type=int, default=6)
    ap.add_argument("--denoise", choices=["none", "phase", "all"], default="none")
    a = ap.parse_args()

    if a.file:
        wavs = [os.path.join(a.data, a.file.replace(".wav", "") + ".wav")]
        a.plots = 1
    else:
        allw = sorted(w for w in glob.glob(os.path.join(a.data, "*.wav")) if os.path.exists(w[:-4] + ".txt"))
        rng = np.random.default_rng(0)
        wavs = sorted(rng.choice(allw, min(a.n, len(allw)), replace=False))
    print(f"{'recording':34s} {'dur':>5s} {'annot':>5s} {'ann bpm':>7s} {'LB bpm':>7s} {'LB breaths':>10s} {'snapped':>7s}")
    rows = []
    for i, w in enumerate(wavs):
        name = os.path.basename(w)[:-4]
        try:
            ann, x, fr, out = analyse(w, a.denoise)
        except Exception as ex:
            print(f"{name:34s} ERROR {ex}")
            continue
        if len(ann) == 0:
            continue
        r = summary_row(name, ann, x, fr, out)
        rows.append(r)
        print(f"{name:34s} {r['dur']:5.1f} {r['n_ann']:5d} {r['ann_bpm']:7.1f} {r['lb_bpm']:7.1f} {r['n_lb']:10d} {r['n_ref']:7d}")
        if i < a.plots:
            plot(name, ann, x, fr, out)
    if rows:
        ab = np.array([r["ann_bpm"] for r in rows])
        lbm = np.array([r["lb_bpm"] for r in rows])
        ok = np.abs(lbm - ab) / ab < 0.2
        half = np.abs(lbm - ab / 2) / (ab / 2) < 0.2
        dbl = np.abs(lbm - ab * 2) / (ab * 2) < 0.2
        print(f"\nLungBeat rate within 20% of annotated rate: {ok.mean()*100:.0f}% of recordings")
        print(f"  locked to HALF the rate:   {half.mean()*100:.0f}%   locked to DOUBLE the rate: {dbl.mean()*100:.0f}%")
        print(f"breaths found / annotated cycles: {sum(r['n_lb'] for r in rows)} / {sum(r['n_ann'] for r in rows)}")
    if a.plots:
        print("\nplots saved in ./debug_plots")


if __name__ == "__main__":
    main()
