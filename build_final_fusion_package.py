from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fusion_results"

f = pd.read_csv(
    OUT / "patient_level_late_fusion_results.csv"
)

# ============================================================
# 1. BRANCH SUMMARY
# ============================================================
branch_summary = pd.DataFrame({
    "Metric": [
        "Patients in master cohort",
        "Obstructive patients available",
        "Restrictive/ILD patients available",
        "Complete two-branch patients",
        "Restrictive/ILD-dominant",
        "Mixed-high-confidence",
        "Obstructive-dominant",
        "Low/discordant"
    ],
    "Value": [
        64,
        54,
        25,
        len(f),
        int((f["fusion_category"] == "Restrictive/ILD-dominant").sum()),
        int((f["fusion_category"] == "Mixed-high-confidence").sum()),
        int((f["fusion_category"] == "Obstructive-dominant").sum()),
        int((f["fusion_category"] == "Low/discordant").sum())
    ]
})

branch_summary.to_csv(
    OUT / "fusion_final_branch_summary.csv",
    index=False
)

# ============================================================
# 2. DISEASE-WISE OBSTRUCTIVE SUMMARY
# ============================================================
disease_summary = (
    f.groupby("obstructive_dominant_diagnosis")
     .agg(
         patients=("subject_id_resolved", "count"),
         mean_obstructive_confidence=(
             "obstructive_dominant_probability", "mean"
         ),
         mean_ILD_probability=(
             "restrictive_ILD_prob", "mean"
         ),
         mean_fusion_confidence=(
             "fusion_confidence", "mean"
         )
     )
     .reset_index()
)

disease_summary.to_csv(
    OUT / "fusion_disease_summary.csv",
    index=False
)

# ============================================================
# 3. HIGH-CONFIDENCE MIXED CASES
# ============================================================
mixed = f[
    f["fusion_category"] == "Mixed-high-confidence"
].sort_values(
    "fusion_confidence",
    ascending=False
)

mixed.to_csv(
    OUT / "fusion_high_confidence_mixed_cases.csv",
    index=False
)

# ============================================================
# 4. THESIS-READY PATIENT TABLE
# ============================================================
patient_table = f[
    [
        "subject_id_resolved",
        "obstructive_dominant_diagnosis",
        "obstructive_dominant_probability",
        "restrictive_ILD_prob",
        "fusion_confidence",
        "fusion_category"
    ]
].copy()

patient_table["obstructive_dominant_probability"] = (
    patient_table["obstructive_dominant_probability"]
    .round(4)
)

patient_table["restrictive_ILD_prob"] = (
    patient_table["restrictive_ILD_prob"]
    .round(4)
)

patient_table["fusion_confidence"] = (
    patient_table["fusion_confidence"]
    .round(4)
)

patient_table.to_csv(
    OUT / "fusion_thesis_patient_table.csv",
    index=False
)

# ============================================================
# 5. FINAL TEXT REPORT
# ============================================================
report = []

report.append("PATIENT-LEVEL LATE FUSION ANALYSIS")
report.append("=" * 70)
report.append("")
report.append(f"Master cohort: 64 subjects")
report.append(f"Obstructive branch available: 54 subjects")
report.append(f"Restrictive/ILD branch available: 25 subjects")
report.append(f"Complete two-branch overlap: {len(f)} subjects")
report.append("")
report.append("Fusion category distribution:")
report.append(
    f"  Restrictive/ILD-dominant : "
    f"{int((f['fusion_category']=='Restrictive/ILD-dominant').sum())}"
)
report.append(
    f"  Mixed-high-confidence    : "
    f"{int((f['fusion_category']=='Mixed-high-confidence').sum())}"
)
report.append(
    f"  Obstructive-dominant     : "
    f"{int((f['fusion_category']=='Obstructive-dominant').sum())}"
)
report.append(
    f"  Low/discordant           : "
    f"{int((f['fusion_category']=='Low/discordant').sum())}"
)

report.append("")
report.append("Important methodological note:")
report.append(
    "The 18 complete subjects are used for patient-level late-fusion "
    "analysis only. They are not treated as a sufficiently large or "
    "balanced cohort for reporting supervised fusion accuracy."
)

report.append("")
report.append("High-confidence mixed cases:")
for sid in mixed["subject_id_resolved"]:
    report.append(f"  {sid}")

(OUT / "fusion_final_report.txt").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("=" * 70)
print("FINAL FUSION ANALYSIS PACKAGE CREATED")
print("=" * 70)
print("Branch summary        :", OUT / "fusion_final_branch_summary.csv")
print("Disease summary       :", OUT / "fusion_disease_summary.csv")
print("Mixed cases            :", OUT / "fusion_high_confidence_mixed_cases.csv")
print("Patient table          :", OUT / "fusion_thesis_patient_table.csv")
print("Final report           :", OUT / "fusion_final_report.txt")
print()
print("COMPLETE TWO-BRANCH PATIENTS:", len(f))
