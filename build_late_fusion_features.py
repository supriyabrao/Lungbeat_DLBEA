from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fusion_results"

f = pd.read_csv(
    OUT / "fusion_obstructive_restrictive_complete.csv"
)

# ------------------------------------------------------------
# Standard feature names
# ------------------------------------------------------------
f = f.rename(columns={
    "probability_Healthy": "obstructive_healthy_prob",
    "probability_Asthma": "obstructive_asthma_prob",
    "probability_COPD": "obstructive_copd_prob",
    "restrictive_probability_ILD": "restrictive_ILD_prob"
})

# ------------------------------------------------------------
# Obstructive confidence
# ------------------------------------------------------------
ob_cols = [
    "obstructive_healthy_prob",
    "obstructive_asthma_prob",
    "obstructive_copd_prob"
]

f["obstructive_max_probability"] = f[ob_cols].max(axis=1)
f["obstructive_entropy"] = -np.sum(
    f[ob_cols] * np.log(
        np.clip(f[ob_cols], 1e-12, 1)
    ),
    axis=1
)

# ------------------------------------------------------------
# Dominant obstructive diagnosis
# ------------------------------------------------------------
labels = ["Healthy", "Asthma", "COPD"]

f["obstructive_dominant_diagnosis"] = (
    f[ob_cols]
    .idxmax(axis=1)
    .str.replace("obstructive_", "", regex=False)
    .str.replace("_prob", "", regex=False)
)

# ------------------------------------------------------------
# Restrictive confidence
# ------------------------------------------------------------
f["restrictive_confidence"] = (
    np.maximum(
        f["restrictive_ILD_prob"],
        1 - f["restrictive_ILD_prob"]
    )
)

# ------------------------------------------------------------
# Simple late-fusion risk representation
# ------------------------------------------------------------
f["combined_respiratory_abnormality_score"] = (
    (1 - f["obstructive_healthy_prob"]) +
    f["restrictive_ILD_prob"]
) / 2

# ------------------------------------------------------------
# Branch agreement
# ------------------------------------------------------------
f["branch_agreement"] = np.where(
    (
        (f["obstructive_copd_prob"] >= 0.5) &
        (f["restrictive_ILD_prob"] < 0.5)
    ) |
    (
        (f["obstructive_asthma_prob"] >= 0.5) &
        (f["restrictive_ILD_prob"] < 0.5)
    ) |
    (
        (f["obstructive_healthy_prob"] >= 0.5) &
        (f["restrictive_ILD_prob"] < 0.5)
    ),
    "obstructive-dominant",
    "restrictive-or-conflicting"
)

# ------------------------------------------------------------
# Final research feature columns
# ------------------------------------------------------------
feature_cols = [
    "subject_id_resolved",
    "obstructive_healthy_prob",
    "obstructive_asthma_prob",
    "obstructive_copd_prob",
    "restrictive_ILD_prob",
    "obstructive_max_probability",
    "obstructive_entropy",
    "restrictive_confidence",
    "combined_respiratory_abnormality_score",
    "obstructive_dominant_diagnosis",
    "branch_agreement"
]

final = f[feature_cols].copy()

# ------------------------------------------------------------
# Save
# ------------------------------------------------------------
final.to_csv(
    OUT / "patient_level_late_fusion_features.csv",
    index=False
)

print("=" * 70)
print("PATIENT-LEVEL LATE FUSION FEATURES")
print("=" * 70)
print("Patients:", len(final))
print()
print(final.to_string(index=False))
print()
print("Saved:")
print(
    OUT / "patient_level_late_fusion_features.csv"
)
