from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fusion_results"
OUT.mkdir(exist_ok=True)

# ============================================================
# MASTER 64-SUBJECT COHORT
# ============================================================
master = pd.read_csv(
    ROOT / "_all_manifests_extracted" / "all_manifests" /
    "patient_level_fusion_dataset.csv"
)

master["subject_id_resolved"] = (
    master["subject_id_resolved"]
    .astype(str).str.strip().str.upper()
)

# ============================================================
# OBSTRUCTIVE RESNET18
# ============================================================
ob_test = pd.read_csv(ROOT / "datasets" / "test.csv")
ob_pred = pd.read_csv(ROOT / "results" / "ResNet18" / "resnet18_predictions.csv")

def extract_subject(x):
    m = re.search(r"(H\d{3}|P\d+)", str(x), re.I)
    return m.group(1).upper() if m else None

ob = ob_pred.copy()
ob["subject_id_resolved"] = ob_test["feature_path"].map(extract_subject)

ob_cols = [
    "probability_Healthy",
    "probability_Asthma",
    "probability_COPD"
]

ob = (
    ob.dropna(subset=["subject_id_resolved"])
      .groupby("subject_id_resolved")[ob_cols]
      .mean()
      .reset_index()
)

# ============================================================
# RESTRICTIVE / ILD
# ============================================================
rfile = (
    ROOT / "results" / "Restrictive" / "BRACETS_ILD" /
    "ResNet18" / "resnet18_all_subjects_out_of_fold_predictions.csv"
)

r = pd.read_csv(rfile)

# Numeric BRACETS subject_id -> canonical P-subject mapping.
canonical_inventory = pd.read_csv(
    ROOT / "_all_manifests_extracted" / "all_manifests" /
    "recording_inventory_with_resolved_subjects.csv"
)

pid_to_subject = {}

for _, row in canonical_inventory.iterrows():
    pid = row.get("patient_id")
    sid = row.get("subject_id_resolved")

    if pd.notna(pid) and pd.notna(sid):
        try:
            pid_to_subject[str(int(float(pid)))] = str(sid).upper()
        except:
            pass

r["subject_id_resolved"] = r["subject_id"].apply(
    lambda x: pid_to_subject.get(
        str(int(float(x))) if pd.notna(x) else ""
    )
)

r = r.dropna(subset=["subject_id_resolved"]).copy()

r = r[
    [
        "subject_id_resolved",
        "predicted_probability_ILD",
        "predicted_label"
    ]
]

r = r.rename(
    columns={
        "predicted_probability_ILD": "restrictive_probability_ILD",
        "predicted_label": "restrictive_predicted_label"
    }
)

# ============================================================
# MERGE
# ============================================================
fusion = master.merge(
    ob,
    on="subject_id_resolved",
    how="left"
)

fusion = fusion.merge(
    r,
    on="subject_id_resolved",
    how="left"
)

# Availability flags
fusion["obstructive_available"] = fusion[
    "probability_COPD"
].notna()

fusion["restrictive_available"] = fusion[
    "restrictive_probability_ILD"
].notna()

# Only subjects with BOTH branches.
complete = fusion[
    fusion["obstructive_available"] &
    fusion["restrictive_available"]
].copy()

# ============================================================
# SAVE
# ============================================================
fusion.to_csv(
    OUT / "fusion_obstructive_restrictive_64_master.csv",
    index=False
)

complete.to_csv(
    OUT / "fusion_obstructive_restrictive_complete.csv",
    index=False
)

audit = pd.DataFrame({
    "metric": [
        "master_subjects",
        "obstructive_subjects",
        "restrictive_subjects",
        "both_branches_subjects"
    ],
    "value": [
        fusion["subject_id_resolved"].nunique(),
        int(fusion["obstructive_available"].sum()),
        int(fusion["restrictive_available"].sum()),
        len(complete)
    ]
})

audit.to_csv(
    OUT / "fusion_obstructive_restrictive_audit.csv",
    index=False
)

print("=" * 70)
print("VALID OBSTRUCTIVE + RESTRICTIVE PATIENT-LEVEL FUSION")
print("=" * 70)
print("Master subjects       :", fusion["subject_id_resolved"].nunique())
print("Obstructive subjects  :", int(fusion["obstructive_available"].sum()))
print("Restrictive subjects  :", int(fusion["restrictive_available"].sum()))
print("Both branches         :", len(complete))
print()
print("Saved:")
print(OUT / "fusion_obstructive_restrictive_64_master.csv")
print(OUT / "fusion_obstructive_restrictive_complete.csv")
print(OUT / "fusion_obstructive_restrictive_audit.csv")
