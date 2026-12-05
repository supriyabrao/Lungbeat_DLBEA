"""
============================================================
ARCE Framework

Canonical Lung Beat Model (CLBM)

Learns canonical respiratory cycle distribution
using Isolation Forest

Author : Supriya Rao
============================================================
"""

import pandas as pd
import joblib

from pathlib import Path

from sklearn.ensemble import IsolationForest

from config import *

# ============================================================
# PATHS
# ============================================================

FEATURE_FILE = (
    DATASET_DIR
    / "canonical_features"
    / "canonical_features.csv"
)

MODEL_DIR = (
    DATASET_DIR
    / "canonical_model"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_FILE = MODEL_DIR / "clbm.pkl"

OUTPUT_FILE = MODEL_DIR / "canonical_features_scored.csv"

# ============================================================
# LOAD FEATURES
# ============================================================

print("="*60)
print("Canonical Lung Beat Model")
print("="*60)

df = pd.read_csv(FEATURE_FILE)

print("\nTotal Cycles :", len(df))

# Remove filename column

X = df.drop(columns=["file"])

# ============================================================
# TRAIN MODEL
# ============================================================

model = IsolationForest(

    n_estimators=300,

    contamination=0.02,

    random_state=42

)

model.fit(X)

# ============================================================
# PREDICTIONS
# ============================================================

prediction = model.predict(X)

score = model.decision_function(X)

df["prediction"] = prediction

df["anomaly_score"] = score

df.to_csv(

    OUTPUT_FILE,

    index=False

)

joblib.dump(

    model,

    MODEL_FILE

)

# ============================================================
# RESULTS
# ============================================================

normal = (prediction == 1).sum()

outlier = (prediction == -1).sum()

print()

print("Normal Canonical Beats :", normal)

print("Outlier Beats          :", outlier)

print()

print("Model Saved")

print(MODEL_FILE)

print()

print("Scored Feature File")

print(OUTPUT_FILE)

print()

print("="*60)