from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fusion_results"
OUT.mkdir(exist_ok=True)

records = []

# ============================================================
# OBSTRUCTIVE MODELS
# ============================================================
ob_files = [
    ("Obstructive", "CNN", ROOT/"results/cnn/cnn_predictions.csv"),
    ("Obstructive", "CNN-Attention", ROOT/"results/CNN_Attention/cnn_attention_predictions.csv"),
    ("Obstructive", "CNN-BiLSTM", ROOT/"results/CNN_BiLSTM/cnn_bilstm_predictions.csv"),
    ("Obstructive", "EfficientNet-B0", ROOT/"results/EfficientNet_B0/efficientnet_b0_predictions.csv"),
    ("Obstructive", "ResNet18", ROOT/"results/ResNet18/resnet18_predictions.csv"),
    ("Obstructive", "SVM", ROOT/"results/SVM/svm_predictions.csv"),
]

# ============================================================
# PREDICTION FILE INVENTORY
# ============================================================
for branch, model, path in ob_files:
    if path.exists():
        df = pd.read_csv(path)
        records.append({
            "branch": branch,
            "model": model,
            "prediction_file": str(path.relative_to(ROOT)),
            "rows": len(df),
            "status": "AVAILABLE"
        })

# ============================================================
# KNOWN BRANCH RESULTS
# ============================================================
branch_files = [
    ("Pleural", "CNN", ROOT/"results/Pleural/CNN/cnn_pleural_test_predictions.csv"),
    ("Pleural", "CNN-Attention", ROOT/"results/Pleural/CNN_Attention/cnn_attention_pleural_test_predictions.csv"),
    ("Pleural", "CNN-BiLSTM", ROOT/"results/Pleural/CNN_BiLSTM/cnn_bilstm_pleural_test_predictions.csv"),
    ("Pleural", "EfficientNet-B0", ROOT/"results/Pleural/EfficientNet_B0/efficientnet_b0_pleural_test_predictions.csv"),
    ("Pleural", "ResNet18", ROOT/"results/Pleural/ResNet18/resnet18_pleural_test_predictions.csv"),
]

for branch, model, path in branch_files:
    if path.exists():
        df = pd.read_csv(path)
        records.append({
            "branch": branch,
            "model": model,
            "prediction_file": str(path.relative_to(ROOT)),
            "rows": len(df),
            "status": "AVAILABLE"
        })

# Restrictive
rpath = ROOT/"results/Restrictive/BRACETS_ILD/ResNet18/resnet18_all_subjects_out_of_fold_predictions.csv"
if rpath.exists():
    df = pd.read_csv(rpath)
    records.append({
        "branch": "Restrictive/ILD",
        "model": "ResNet18 OOF",
        "prediction_file": str(rpath.relative_to(ROOT)),
        "rows": len(df),
        "status": "AVAILABLE"
    })

# Vascular
vpath = ROOT/"models/vascular/vascular_resnet18_test_predictions.csv"
if vpath.exists():
    df = pd.read_csv(vpath)
    records.append({
        "branch": "Vascular",
        "model": "ResNet18",
        "prediction_file": str(vpath.relative_to(ROOT)),
        "rows": len(df),
        "status": "AVAILABLE"
    })

# Neoplastic
npath = ROOT/"Neoplastic_ResNet50_Results-20260903T075844Z-1-001/Neoplastic_ResNet50_Results/resnet18_groupaware_predictions.csv"
if npath.exists():
    df = pd.read_csv(npath)
    records.append({
        "branch": "Neoplastic",
        "model": "ResNet18 Group-Aware 5-Fold",
        "prediction_file": str(npath.relative_to(ROOT)),
        "rows": len(df),
        "status": "AVAILABLE"
    })

inventory = pd.DataFrame(records)
inventory.to_csv(OUT/"lungbeat_dlbea_final_model_inventory.csv", index=False)

# ============================================================
# FINAL FUSION STATUS
# ============================================================
status = pd.DataFrame({
    "component": [
        "Canonical patient cohort",
        "Obstructive branch",
        "Restrictive/ILD branch",
        "Pleural branch",
        "Vascular branch",
        "Neoplastic branch",
        "Valid patient-level fusion",
        "Five-disease patient-level fusion"
    ],
    "status": [
        "64 subjects verified",
        "54 subjects mapped from current test predictions",
        "25 subjects mapped",
        "Different cohort",
        "Different cohort / no patient mapping",
        "Different cohort / no patient mapping",
        "Obstructive + Restrictive: 18 subjects",
        "NOT VALID FROM CURRENT PREDICTION FILES"
    ]
})

status.to_csv(
    OUT/"lungbeat_dlbea_final_fusion_status.csv",
    index=False
)

# ============================================================
# FINAL REPORT
# ============================================================
report = """
LUNGBEAT-DLBEA FINAL ANALYSIS STATUS
=====================================

1. Canonical cohort
64 subjects verified.

2. Obstructive branch
Healthy / Asthma / COPD.
Current ResNet18 patient mapping: 54 subjects.

3. Restrictive / ILD branch
BRACETS-ILD.
Current defensible mapping: 25 subjects.

4. Valid patient-level overlap
18 subjects contain both Obstructive and Restrictive predictions.

5. Patient-level late-fusion analysis
Restrictive/ILD-dominant: 8
Mixed-high-confidence: 6
Obstructive-dominant: 3
Low/discordant: 1

6. Pleural
Current prediction cohort is different from the canonical 64-subject cohort.

7. Vascular
Current prediction file has no defensible mapping to the canonical cohort.

8. Neoplastic
Current prediction file has no defensible mapping to the canonical cohort.

9. Methodological conclusion
A five-disease patient-level fusion accuracy must NOT be reported from the
current prediction files.

The defensible contribution is:
(a) disease-specific branch models,
(b) patient-level late-fusion analysis for the valid overlapping cohort,
and
(c) explicit cohort/identity compatibility analysis.
"""

(OUT/"lungbeat_dlbea_final_status_report.txt").write_text(
    report.strip(),
    encoding="utf-8"
)

print("="*70)
print("LUNGBEAT-DLBEA FINAL CONSOLIDATION")
print("="*70)
print("Model inventory :", OUT/"lungbeat_dlbea_final_model_inventory.csv")
print("Fusion status   :", OUT/"lungbeat_dlbea_final_fusion_status.csv")
print("Final report    :", OUT/"lungbeat_dlbea_final_status_report.txt")
print()
print("FINAL STATUS: VALID TWO-BRANCH PATIENT-LEVEL FUSION = 18 SUBJECTS")
print("FIVE-DISEASE PATIENT-LEVEL FUSION = NOT VALID WITH CURRENT COHORTS")
