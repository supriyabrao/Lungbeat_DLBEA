
import sys
from math import gcd
sys.path.insert(0, r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA")
import dass
from scipy import signal
_orig = dass.sf.read
def _rd(path, *a, **k):
    x, sr = _orig(path, *a, **k)
    if getattr(x, "ndim", 1) == 2:
        x = x.mean(axis=1)
    if int(sr) != 4000:
        g = gcd(int(sr), 4000)
        x = signal.resample_poly(x, 4000 // g, int(sr) // g)
    return x, 4000
dass.sf.read = _rd
sys.argv = ["ai_hybrid.py", "--input", r"C:\Users\supri\Desktop\obstructive_a\1\Asthma Detection Dataset Version 2", "--output", r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA\ai_hybrid_4khz_out", "--seeds", "8", "--highpass", "0"]
import ai_hybrid
ai_hybrid.main()
