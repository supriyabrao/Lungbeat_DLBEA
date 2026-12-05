"""Can recording-setup metadata alone predict the class? (reads signal_quality.csv from a NAALSS run)"""
import re, sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score
warnings.filterwarnings("ignore")
path = sys.argv[1] if len(sys.argv) > 1 else "out/signal_quality.csv"
q = pd.read_csv(path)
q["cls"] = q.recording.str.split(r"[\\/]", regex=True).str[0]
q["pid"] = q.cls + "|" + q.recording.str.extract(r"(P\d+)", expand=False).fillna(q.recording)
cols = ["sample_rate_hz", "duration_s", "dc_offset_to_raw_rms_ratio", "clipped_sample_fraction",
        "raw_power_fraction_0_80", "raw_rms", "mean_amplitude"]
cols = [c for c in cols if c in q.columns]
pd.set_option("display.width", 200)
print(q.groupby("cls")[cols].median().round(4), "\n")
print("sample rates per class:\n", pd.crosstab(q.cls, q.sample_rate_hz), "\n")
X = q[cols].fillna(0).to_numpy(); y = pd.factorize(q.cls)[0]; g = q.pid.to_numpy()
accs = []
for seed in range(3):
    pred = np.zeros(len(y), dtype=int)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
        pred[te] = RandomForestClassifier(300, class_weight="balanced", random_state=seed, n_jobs=1).fit(X[tr], y[tr]).predict(X[te])
    accs.append(balanced_accuracy_score(y, pred))
print(f"Class from recording-setup metadata ONLY (patient-wise CV): {np.mean(accs):.3f}  (chance {1/len(set(y)):.3f})")
