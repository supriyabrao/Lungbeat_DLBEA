from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fusion_results"

f = pd.read_csv(
    OUT / "patient_level_late_fusion_features.csv"
)

# ------------------------------------------------------------
# Dominant disease probability from Obstructive branch
# ------------------------------------------------------------
ob_cols = {
    "Healthy": "obstructive_healthy_prob",
    "Asthma": "obstructive_asthma_prob",
    "COPD": "obstructive_copd_prob"
}

f["obstructive_dominant_probability"] = f[
    list(ob_cols.values())
].max(axis=1)

# ------------------------------------------------------------
# Fusion decision
# ------------------------------------------------------------
def classify(row):
    ob_p = row["obstructive_dominant_probability"]
    ild_p = row["restrictive_ILD_prob"]

    if ob_p >= 0.60 and ild_p < 0.50:
        return "Obstructive-dominant"

    if ild_p >= 0.60 and ob_p < 0.60:
        return "Restrictive/ILD-dominant"

    if ob_p >= 0.60 and ild_p >= 0.60:
        return "Mixed-high-confidence"

    return "Low/discordant"

f["fusion_category"] = f.apply(classify, axis=1)

# ------------------------------------------------------------
# Fusion confidence
# ------------------------------------------------------------
f["fusion_confidence"] = (
    f["obstructive_dominant_probability"] +
    f["restrictive_ILD_prob"]
) / 2

# ------------------------------------------------------------
# Save
# ------------------------------------------------------------
f.to_csv(
    OUT / "patient_level_late_fusion_results.csv",
    index=False
)

print("=" * 70)
print("PATIENT-LEVEL LATE FUSION RESULTS")
print("=" * 70)

print("\nCategory counts:")
print(f["fusion_category"].value_counts())

print("\nPatient-level results:")
print(
    f[
        [
            "subject_id_resolved",
            "obstructive_dominant_diagnosis",
            "obstructive_dominant_probability",
            "restrictive_ILD_prob",
            "fusion_confidence",
            "fusion_category"
        ]
    ].to_string(index=False)
)

print("\nSaved:")
print(OUT / "patient_level_late_fusion_results.csv")
