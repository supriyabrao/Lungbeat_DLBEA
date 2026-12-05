import os
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

# ============================================================
# PATHS
# ============================================================
ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
OUT_DIR = os.path.join(ROOT, "fusion_results")
os.makedirs(OUT_DIR, exist_ok=True)

OUTPUT = os.path.join(
    OUT_DIR,
    "LungBeat_DLBEA_Final_Results.xlsx"
)

# ============================================================
# VERIFIED STANDALONE RESULTS
# ============================================================
model_data = [
    # Branch, Model, Samples, Accuracy, Macro Precision,
    # Macro Recall, Macro F1, Balanced Accuracy, Notes

    ["Obstructive", "CNN", 128,
     0.539062, 0.493981, 0.515082, 0.457623, None, ""],

    ["Obstructive", "CNN-Attention", 128,
     0.617188, 0.573693, 0.651509, 0.570520, None, ""],

    ["Obstructive", "CNN-BiLSTM", 128,
     0.867188, 0.826927, 0.847626, 0.836752, None,
     "Best Obstructive model by Macro F1"],

    ["Obstructive", "EfficientNet-B0", 128,
     0.828125, 0.781955, 0.816950, 0.797772, None, ""],

    ["Obstructive", "ResNet18", 128,
     0.867188, 0.819625, 0.814489, 0.815058, None,
     "Same accuracy as CNN-BiLSTM"],

    ["Obstructive", "SVM", 128,
     0.796875, 0.756516, 0.738976, 0.744856, None, ""],

    ["Infectious", "CNN", 1859,
     0.9994620764, 0.9333333333, 0.9444444444,
     0.9326599327, 0.9444444444,
     "Best Infectious model by Macro F1 and Balanced Accuracy"],

    ["Infectious", "ResNet18", 1859,
     0.9946207639, 0.3315402546, 0.3333333333,
     0.3324343761, 0.3333333333,
     "High accuracy is misleading; Healthy/Pneumonia recall = 0%"],

    ["Infectious", "SVM", 1859,
     0.9989241528, 0.9166666667, 0.8333333333,
     0.8412698413, 0.8333333333, ""],

    ["Pleural", "CNN", 501,
     0.858283, 0.891412, 0.768448, 0.801476, None, ""],

    ["Pleural", "CNN-Attention", 501,
     0.844311, 0.872903, 0.748616, 0.779917, None, ""],

    ["Pleural", "CNN-BiLSTM", 501,
     0.862275, 0.886162, 0.779229, 0.810432, None, ""],

    ["Pleural", "EfficientNet-B0", 501,
     0.870259, 0.895604, 0.790845, 0.822438, None, ""],

    ["Pleural", "ResNet18", 501,
     0.872255, 0.909117, 0.788280, 0.822631, None,
     "Best Pleural accuracy and Macro F1"],

    ["Pleural", "SVM", 501,
     0.836327, 0.822552, 0.764845, 0.784884, None, ""],

    ["Pleural", "Recording-Temporal CNN-BiLSTM", 30,
     0.833333, 0.833333, 0.753968, 0.777778, None,
     "Only 30 evaluation samples; interpret separately"],

    ["Restrictive/ILD", "ResNet18 OOF", 32,
     0.968750, 0.980000, 0.937500, 0.956463, None,
     "Out-of-fold evaluation"],

    ["Neoplastic", "ResNet18 Group-Aware", 54,
     1.000000, 1.000000, 1.000000, 1.000000, None,
     "Group-aware evaluation"],

    ["Vascular", "ResNet18", 60,
     1.000000, 1.000000, 1.000000, 1.000000, None, ""],
]

model_columns = [
    "Disease Branch",
    "Model",
    "Samples",
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1",
    "Balanced Accuracy",
    "Notes"
]

df_models = pd.DataFrame(model_data, columns=model_columns)

# ============================================================
# BEST MODELS
# ============================================================
best_data = [
    ["Obstructive", "CNN-BiLSTM", 0.867188, 0.836752,
     "Highest Macro F1 among evaluated Obstructive models"],

    ["Infectious", "CNN", 0.9994620764, 0.9326599327,
     "Highest Macro F1 and Balanced Accuracy"],

    ["Pleural", "ResNet18", 0.872255, 0.822631,
     "Highest accuracy and Macro F1"],

    ["Restrictive/ILD", "ResNet18 OOF", 0.968750, 0.956463,
     "Out-of-fold evaluation"],

    ["Neoplastic", "ResNet18 Group-Aware", 1.000000, 1.000000,
     "Group-aware evaluation"],

    ["Vascular", "ResNet18", 1.000000, 1.000000,
     "Test evaluation"],
]

df_best = pd.DataFrame(
    best_data,
    columns=[
        "Disease Branch",
        "Best Model",
        "Accuracy",
        "Macro F1",
        "Selection Basis"
    ]
)

# ============================================================
# VALID 18-SUBJECT FUSION RESULTS
# ============================================================
fusion_file = os.path.join(
    OUT_DIR,
    "patient_level_late_fusion_results.csv"
)

if not os.path.exists(fusion_file):
    raise FileNotFoundError(
        f"Required fusion file not found:\n{fusion_file}"
    )

df_fusion = pd.read_csv(fusion_file)

# Keep useful columns if available
wanted_columns = [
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
    "branch_agreement",
]

available = [c for c in wanted_columns if c in df_fusion.columns]

df_fusion_final = df_fusion[available].copy()

# ============================================================
# FUSION CATEGORY SUMMARY
# ============================================================
category_col = "branch_agreement"

if category_col in df_fusion.columns:
    counts = df_fusion[category_col].value_counts()

    df_fusion_summary = pd.DataFrame({
        "Fusion Category": counts.index,
        "Subjects": counts.values
    })

    df_fusion_summary["Percentage"] = (
        df_fusion_summary["Subjects"] /
        len(df_fusion)
    )
else:
    df_fusion_summary = pd.DataFrame(
        columns=[
            "Fusion Category",
            "Subjects",
            "Percentage"
        ]
    )

# ============================================================
# COHORT VALIDITY
# ============================================================
cohort_data = [
    ["Canonical master cohort", 64,
     "H002-H007 + P1-P58"],

    ["Obstructive branch mapped", 54,
     "Defensible patient identity mapping"],

    ["Restrictive/ILD branch mapped", 25,
     "Defensible numeric patient-ID mapping"],

    ["Pleural branch mapped", 1,
     "Only P8 defensibly matched"],

    ["Vascular branch mapped", 0,
     "No defensible common patient mapping"],

    ["Neoplastic branch mapped", 0,
     "No defensible common patient mapping"],

    ["Valid Obstructive + Restrictive/ILD overlap", 18,
     "Used for patient-level late fusion"],

    ["Five-/six-disease patient-level fusion",
     "NOT VALID",
     "Current prediction cohorts do not form a validated common patient cohort"],
]

df_cohort = pd.DataFrame(
    cohort_data,
    columns=[
        "Cohort Item",
        "Count / Status",
        "Interpretation"
    ]
)

# ============================================================
# INFECTIOUS CLASS IMBALANCE
# ============================================================
df_infectious_classes = pd.DataFrame([
    ["Healthy", 4, 1.0000, 0.9994609164, 0.8000],
    ["Pneumonia", 6, 0.8333333333, 1.0000, 1.0000],
    ["COVID-19", 1849, 1.0000, 1.0000, 1.0000],
], columns=[
    "Class",
    "Support",
    "Sensitivity / Recall",
    "Specificity",
    "Precision"
])

# ============================================================
# METHOD NOTES
# ============================================================
notes = [
    ["Topic", "Final interpretation"],

    ["Standalone disease branches",
     "The six branches are reported independently because their prediction cohorts are not one common patient cohort."],

    ["Infectious branch",
     "CNN is selected using Macro F1 and Balanced Accuracy, not accuracy alone."],

    ["Infectious imbalance",
     "The test set contains Healthy=4, Pneumonia=6 and COVID-19=1849 samples, so overall accuracy is strongly influenced by the dominant class."],

    ["Infectious ResNet18",
     "Despite 99.46% accuracy, Healthy recall and Pneumonia recall are both 0%; Macro F1 is 33.24%."],

    ["Late fusion",
     "Only the 18-subject Obstructive + Restrictive/ILD overlap has defensible patient-level identity matching."],

    ["Fusion accuracy",
     "A combined disease-classification accuracy is not reported because there is no validated combined ground-truth target for the 18-subject fusion experiment."],

    ["Five-/six-disease fusion",
     "Not claimed from the current prediction cohorts."],
]

df_notes = pd.DataFrame(notes, columns=["Topic", "Final Interpretation"])

# ============================================================
# CREATE WORKBOOK
# ============================================================
wb = Workbook()

# Remove default
ws = wb.active
ws.title = "Model_Performance"

# ------------------------------------------------------------
# Helper function
# ------------------------------------------------------------
def write_dataframe(ws, df):
    ws.append(list(df.columns))

    for row in df.itertuples(index=False, name=None):
        ws.append(list(row))

    # header
    fill = PatternFill(
        fill_type="solid",
        fgColor="1F4E78"
    )

    font = Font(
        color="FFFFFF",
        bold=True
    )

    for cell in ws[1]:
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

    # body
    thin = Side(
        style="thin",
        color="D9E2F3"
    )

    for row in ws.iter_rows():
        for cell in row:
            cell.border = Border(
                bottom=thin
            )
            cell.alignment = Alignment(
                vertical="top",
                wrap_text=True
            )

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


# ------------------------------------------------------------
# Model performance
# ------------------------------------------------------------
write_dataframe(ws, df_models)

for row in ws.iter_rows(
    min_row=2,
    min_col=4,
    max_col=8
):
    for cell in row:
        if isinstance(cell.value, (int, float)):
            cell.number_format = "0.00%"

# ------------------------------------------------------------
# Best models
# ------------------------------------------------------------
ws = wb.create_sheet("Best_Models")
write_dataframe(ws, df_best)

for row in ws.iter_rows(
    min_row=2,
    min_col=3,
    max_col=4
):
    for cell in row:
        cell.number_format = "0.00%"

# ------------------------------------------------------------
# Fusion subjects
# ------------------------------------------------------------
ws = wb.create_sheet("Fusion_18_Subjects")
write_dataframe(ws, df_fusion_final)

for row in ws.iter_rows(min_row=2):
    for cell in row:
        if isinstance(cell.value, float):
            cell.number_format = "0.0000"

# ------------------------------------------------------------
# Fusion summary
# ------------------------------------------------------------
ws = wb.create_sheet("Fusion_Summary")
write_dataframe(ws, df_fusion_summary)

if "Percentage" in df_fusion_summary.columns:
    for row in ws.iter_rows(
        min_row=2,
        min_col=3,
        max_col=3
    ):
        for cell in row:
            cell.number_format = "0.00%"

# ------------------------------------------------------------
# Cohort validity
# ------------------------------------------------------------
ws = wb.create_sheet("Cohort_Validity")
write_dataframe(ws, df_cohort)

# ------------------------------------------------------------
# Infectious class metrics
# ------------------------------------------------------------
ws = wb.create_sheet("Infectious_Class_Metrics")
write_dataframe(ws, df_infectious_classes)

for row in ws.iter_rows(
    min_row=2,
    min_col=3,
    max_col=5
):
    for cell in row:
        cell.number_format = "0.00%"

# ------------------------------------------------------------
# Methodology notes
# ------------------------------------------------------------
ws = wb.create_sheet("Methodology_Notes")
write_dataframe(ws, df_notes)

# ============================================================
# COLUMN WIDTHS
# ============================================================
width_map = {
    "Model_Performance": {
        "A": 22, "B": 34, "C": 12,
        "D": 14, "E": 18, "F": 16,
        "G": 14, "H": 20, "I": 62
    },

    "Best_Models": {
        "A": 22, "B": 34,
        "C": 16, "D": 16, "E": 65
    },

    "Fusion_18_Subjects": {
        "A": 18, "B": 25, "C": 24,
        "D": 26, "E": 18, "F": 20,
        "G": 23, "H": 24, "I": 35,
        "J": 32, "K": 35
    },

    "Fusion_Summary": {
        "A": 36, "B": 14, "C": 16
    },

    "Cohort_Validity": {
        "A": 48, "B": 18, "C": 75
    },

    "Infectious_Class_Metrics": {
        "A": 20, "B": 14, "C": 24,
        "D": 18, "E": 18
    },

    "Methodology_Notes": {
        "A": 30, "B": 100
    },
}

for sheet_name, widths in width_map.items():
    ws = wb[sheet_name]

    for col, width in widths.items():
        ws.column_dimensions[col].width = width

    ws.row_dimensions[1].height = 30

# ============================================================
# ADD EXCEL TABLES
# ============================================================
def add_excel_table(ws, name):
    ref = ws.dimensions

    table = Table(
        displayName=name,
        ref=ref
    )

    style = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False
    )

    table.tableStyleInfo = style
    ws.add_table(table)


add_excel_table(
    wb["Model_Performance"],
    "ModelPerformance"
)

add_excel_table(
    wb["Best_Models"],
    "BestModels"
)

add_excel_table(
    wb["Fusion_18_Subjects"],
    "Fusion18Subjects"
)

add_excel_table(
    wb["Fusion_Summary"],
    "FusionSummary"
)

add_excel_table(
    wb["Cohort_Validity"],
    "CohortValidity"
)

add_excel_table(
    wb["Infectious_Class_Metrics"],
    "InfectiousClassMetrics"
)

add_excel_table(
    wb["Methodology_Notes"],
    "MethodologyNotes"
)

# ============================================================
# SAVE
# ============================================================
wb.save(OUTPUT)

print("=" * 70)
print("FINAL RESULTS WORKBOOK CREATED")
print("=" * 70)
print()
print("Output:")
print(OUTPUT)
print()
print("Sheets:")
for sheet in wb.sheetnames:
    print(" -", sheet)
print()
print("Fusion subjects:", len(df_fusion_final))
print("Standalone models:", len(df_models))
print("Disease branches:", df_models["Disease Branch"].nunique())
print()
print("DONE")