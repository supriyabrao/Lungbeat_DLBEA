"""
============================================================
ARCE V4

Canonical Lung Beat Classifier (CLBC)

Random Forest Training

Author : Supriya Rao
============================================================
"""

import joblib
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split

from config import *

# ============================================================
# PATHS
# ============================================================

DATASET = DATASET_DIR / "beat_dataset.csv"

MODEL_DIR = DATASET_DIR / "clbc"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_FILE = MODEL_DIR / "clbc.pkl"

FEATURE_IMPORTANCE = MODEL_DIR / "feature_importance.csv"

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("Training Canonical Lung Beat Classifier")
print("=" * 60)

df = pd.read_csv(DATASET)

# Remove filename
if "file" in df.columns:
    df = df.drop(columns=["file"])

X = df.drop(columns=["label"])
y = df["label"]

print("\nTotal Samples :", len(df))
print("Features      :", X.shape[1])

# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining :", len(X_train))
print("Testing  :", len(X_test))

# ============================================================
# RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ============================================================
# PREDICTION
# ============================================================

pred = model.predict(X_test)

prob = model.predict_proba(X_test)[:, 1]

# ============================================================
# METRICS
# ============================================================

print("\nAccuracy :", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall   :", recall_score(y_test, pred))
print("F1 Score :", f1_score(y_test, pred))
print("ROC AUC  :", roc_auc_score(y_test, prob))

print("\nConfusion Matrix\n")
print(confusion_matrix(y_test, pred))

print("\nClassification Report\n")
print(classification_report(y_test, pred))

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

importance.to_csv(
    FEATURE_IMPORTANCE,
    index=False
)

# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_FILE
)

print("\nModel Saved")
print(MODEL_FILE)

print("\nFeature Importance Saved")
print(FEATURE_IMPORTANCE)

print("=" * 60)