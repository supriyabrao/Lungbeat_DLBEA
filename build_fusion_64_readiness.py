from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fusion_results"
OUT.mkdir(exist_ok=True)

# ============================================================
# 1. VERIFIED 64-SUBJECT MASTER COHORT
# ============================================================
cohort_file = ROOT / "_all_manifests_extracted" / "all_manifests" / "patient_level_fusion_dataset.csv"
cohort = pd.read_csv(cohort_file)

subjects = (
    cohort["subject_id_resolved"]
    .astype(str).str.strip().str.upper()
    .drop_duplicates().tolist()
)

assert len(subjects) == 64, f"Expected 64 subjects, found {len(subjects)}"

# ============================================================
# 2. EXISTING OBSTRUCTIVE RESNET18 PREDICTIONS
# ============================================================
test_file = ROOT / "datasets" / "test.csv"
pred_file = ROOT / "results" / "ResNet18" / "resnet18_predictions.csv"

test = pd.read_csv(test_file)
pred = pd.read_csv(pred_file)

assert len(test) == len(pred), (
    f"Row mismatch: test={len(test)}, prediction={len(pred)}"
)

def get_subject(x):
    m = re.search(r"(?:^|[\\/])(H\d{3}|P\d+)", str(x), re.I)
    return m.group(1).upper() if m else None

x = pred.copy()
x["subject_id_resolved"] = test["feature_path"].map(get_subject)

prob_cols = [
    "probability_Healthy",
    "probability_Asthma",
    "probability_COPD"
]

x = x[x["subject_id_resolved"].isin(subjects)].copy()

# Patient-level mean over available test segments.
ob = (
    x.groupby("subject_id_resolved")[prob_cols]
     .mean()
     .reset_index()
)

ob["obstructive_resnet18_available"] = True

# ============================================================
# 3. CREATE COMPLETE 64-SUBJECT READINESS MATRIX
# ============================================================
fusion = pd.DataFrame({"subject_id_resolved": subjects})

fusion = fusion.merge(
    ob,
    on="subject_id_resolved",
    how="left"
)

fusion["obstructive_resnet18_available"] = (
    fusion["obstructive_resnet18_available"]
    .fillna(False)
)

# DO NOT replace missing probabilities with zero.
fusion.to_csv(
    OUT / "fusion_64_subject_readiness.csv",
    index=False
)

# ============================================================
# 4. SUMMARY
# ============================================================
available = int(fusion["obstructive_resnet18_available"].sum())
missing = 64 - available

summary = pd.DataFrame({
    "item": [
        "Master cohort",
        "Obstructive ResNet18 available",
        "Obstructive ResNet18 missing"
    ],
    "value": [
        64,
        available,
        missing
    ]
})

summary.to_csv(
    OUT / "fusion_64_readiness_summary.csv",
    index=False
)

print("=" * 60)
print("64-SUBJECT FUSION PIPELINE STARTED")
print("=" * 60)
print("Master cohort:", 64)
print("Obstructive ResNet18 mapped:", available)
print("Obstructive ResNet18 missing:", missing)
print()
print("Created:")
print(OUT / "fusion_64_subject_readiness.csv")
print(OUT / "fusion_64_readiness_summary.csv")
