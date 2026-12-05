# check2.py  -  patient-group check for the Asthma Detection Dataset
# Run:  python check2.py      (a window opens: choose the dataset folder)
import re, sys
from pathlib import Path

# ---- 1. choose the folder ---------------------------------------------
# Option A: leave PATH_HERE empty and pick the folder in a window.
# Option B: paste the folder path between the quotes, e.g. r"C:\Users\supri\Desktop\asthma_data"
PATH_HERE = r""

if PATH_HERE.strip():
    root = Path(PATH_HERE.strip())
else:
    import tkinter as tk
    from tkinter import filedialog
    tk.Tk().withdraw()
    chosen = filedialog.askdirectory(title="Choose the dataset folder (contains the class folders)")
    if not chosen:
        sys.exit("No folder chosen.")
    root = Path(chosen)
print("Using folder:", root)

# ---- 2. install check ---------------------------------------------------
try:
    import pandas as pd
    import numpy as np
except ImportError:
    sys.exit("Run this once in PowerShell:  pip install pandas numpy soundfile scikit-learn")

CLASSES = ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
PAT = re.compile(r'(?<![A-Za-z0-9])[Pp][-_ ]?(\d+)')   # P12, P_12, P-12, p12

# ---- 3. list files --------------------------------------------------------
rows = []
for f in root.rglob("*"):
    if f.suffix.lower() != ".wav":
        continue
    cls = next((p.lower() for p in f.parts if p.lower() in CLASSES), None)
    if cls is None:
        # class folder names may differ slightly (e.g. "Asthma", "COPD ", "bronchial_")
        cls = next((c for c in CLASSES for p in f.parts if c in p.lower()), None)
    m = PAT.search(f.stem)
    rows.append(dict(path=str(f), cls=cls, name=f.name,
                     pid=("P" + m.group(1)) if m else None))
df = pd.DataFrame(rows)

if df.empty:
    sys.exit("No .wav files found. Choose the folder that contains the class folders.")
print("\nTotal .wav files:", len(df))
print(df.cls.value_counts(dropna=False).to_string())
print("\nExample filenames (check that the P-identifier is picked up):")
print(df[["cls", "name", "pid"]].sample(min(8, len(df)), random_state=0).to_string(index=False))

# ---- number 3: files without an identifier ----------------------------------
nop = df[df.pid.isna()]
print("\n(3) Files WITHOUT a P-identifier:", len(nop))
if len(nop):
    print(nop.name.head(10).to_string(index=False))
df["pid_filled"] = df.pid.fillna("NOID_" + df.name)   # each such file = its own group

# ---- number 1: identifiers in more than one class folder ---------------------
tmp = df.dropna(subset=["pid"])
cls_per_pid = tmp.groupby("pid").cls.nunique()
multi = cls_per_pid[cls_per_pid > 1]
print("\n(1) Identifiers appearing in more than one class folder:", len(multi),
      "of", len(cls_per_pid), "distinct identifiers")
for pid in list(multi.index)[:15]:
    print("   ", pid, sorted(tmp[tmp.pid == pid].cls.dropna().unique()))

# ---- number 2: recordings per group -------------------------------------------
df["key_class_pid"] = df.cls.astype(str) + "|" + df.pid_filled
sizes = df.groupby("key_class_pid").size()
print("\n(2) Groups using key = class + identifier:", len(sizes), " (paper says 205)")
print("    Recordings per group: mean %.2f, median %.1f, min %d, max %d"
      % (sizes.mean(), sizes.median(), sizes.min(), sizes.max()))
print("    Groups using identifier alone:", df.pid_filled.nunique())

# ---- number 4 (optional): metadata-only random forest with both keys ---------
try:
    import soundfile as sf
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import balanced_accuracy_score
except ImportError:
    print("\nSkipping step (4): run  pip install soundfile scikit-learn  to enable it.")
    sys.exit()

def meta(path):
    x, sr = sf.read(path)
    if x.ndim > 1: x = x.mean(1)
    rms = np.sqrt((x ** 2).mean()) + 1e-12
    return [sr, len(x) / sr, x.mean(), rms, abs(x.mean()) / rms,
            (np.abs(x) >= 0.999 * np.abs(x).max()).mean()]

print("\nReading audio headers for step (4)... (can take a minute)")
X = np.array([meta(p) for p in df.path])
y = df.cls.astype(str).values

def run(groups, label):
    sc = []
    for seed in range(5):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        pred = np.empty(len(y), dtype=object)
        for tr, te in cv.split(X, y, groups):
            rf = RandomForestClassifier(300, random_state=seed).fit(X[tr], y[tr])
            pred[te] = rf.predict(X[te])
        sc.append(balanced_accuracy_score(y, pred))
    print("(4) %-26s balanced accuracy = %.3f +/- %.3f" % (label, np.mean(sc), np.std(sc)))

run(df.key_class_pid.values, "key = class + identifier")
run(df.pid_filled.values,    "key = identifier only")
print("\nDone. Copy everything printed above and send it to me.")