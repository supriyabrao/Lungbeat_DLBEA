#!/usr/bin/env python3
"""
run_4khz.py - re-run AI-Hybrid with every file resampled to 4 kHz and compare with Table 7.

Put this file in the folder that contains ai_hybrid.py and dass.py, then run:
    python run_4khz.py "C:\\path\\to\\Asthma Detection Dataset Version 2"
Optional:  --seeds 8   (default 8)     --highpass 0   (default 0 = no high-pass, as in Table 7)

Everything runs in this one process, so any error is shown on screen. The long output of
ai_hybrid.py goes to ai_hybrid_4khz_log.txt; progress lines are printed here.
"""
import argparse, contextlib, os, re, sys, threading, time, warnings
from math import gcd
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("five_class")
ap.add_argument("--seeds", type=int, default=8)
ap.add_argument("--highpass", type=float, default=0.0)
ap.add_argument("--heartbeat", type=float, default=60.0, help="seconds between still-running messages")
a = ap.parse_args()

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

five = Path(a.five_class.strip().strip('"'))
if not five.exists():
    sys.exit(f"Folder not found: {five}\n(Do not end the path with a backslash inside the quotes.)")
n_wav = len(list(five.rglob("*.wav")))
print(f"Dataset: {five}  ({n_wav} wav files)", flush=True)
if n_wav == 0:
    sys.exit("No .wav files found in that folder.")

try:
    import dass
    import ai_hybrid
except ImportError as e:
    sys.exit(f"Cannot import: {e}\nPut run_4khz.py in the same folder as ai_hybrid.py and dass.py, "
             f"and run: pip install numpy scipy pandas soundfile scikit-learn")
from scipy import signal

_orig = dass.sf.read


def _read_4k(path, *args, **kw):
    x, sr = _orig(path, *args, **kw)
    if getattr(x, "ndim", 1) == 2:
        x = x.mean(axis=1)
    if int(sr) != 4000:
        g = gcd(int(sr), 4000)
        x = signal.resample_poly(x, 4000 // g, int(sr) // g)
    return x, 4000


dass.sf.read = _read_4k

log_path = here / "ai_hybrid_4khz_log.txt"
out_dir = here / "ai_hybrid_4khz_out"


class Tee:
    """write everything to the log; echo only progress lines to the screen"""
    def __init__(self, fh):
        self.fh, self.buf = fh, ""

    def write(self, s):
        self.fh.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.startswith(("seed", "features:", "Classes")):
                sys.__stdout__.write(line + "\n")
                sys.__stdout__.flush()
        return len(s)

    def flush(self):
        self.fh.flush()


sys.argv = ["ai_hybrid.py", "--input", str(five), "--output", str(out_dir),
            "--seeds", str(a.seeds), "--highpass", str(a.highpass)]
print("Running AI-Hybrid with all files resampled to 4 kHz ...", flush=True)
print("(warnings are hidden; a message appears every minute so you know it is still working;")
print(" the first seed is the slowest because features are computed first)", flush=True)
t0 = time.time()
_done = threading.Event()


def _beat():
    while not _done.wait(a.heartbeat):
        sys.__stdout__.write(f"   ... still running, {(time.time() - t0) / 60:.1f} min elapsed\n")
        sys.__stdout__.flush()


threading.Thread(target=_beat, daemon=True).start()
try:
    with open(log_path, "w", encoding="utf-8", errors="ignore") as fh, \
         open(os.devnull, "w") as devnull, \
         contextlib.redirect_stdout(Tee(fh)), contextlib.redirect_stderr(devnull):
        ai_hybrid.main()
finally:
    _done.set()
print(f"Finished in {(time.time() - t0) / 60:.1f} min", flush=True)

txt = log_path.read_text(encoding="utf-8", errors="ignore")
NATIVE = {"fixed_1s": 0.759, "whole_recording": 0.756, "dense_stats": 0.766,
          "unsup_boaw": 0.656, "hybrid": 0.767, "rl_select": 0.660}
got = {}
for line in txt.splitlines():
    m = re.match(r"\s+(\w+)\s+([0-9.]+)\+/-([0-9.]+)\s+([0-9.]+)\+/-", line)
    if m and m.group(1) in NATIVE:
        got[m.group(1)] = float(m.group(2))
print(f"\n{'method':18s}{'native (Table 7)':>18s}{'4 kHz':>10s}{'change':>10s}")
for k, v in NATIVE.items():
    g = got.get(k)
    gg = g if g is not None else float("nan")
    print(f"{k:18s}{v:18.3f}{gg:10.3f}{(gg - v):+10.3f}")
if not got:
    print("\nNo scores were parsed. Open", log_path, "and send me the last 30 lines.")