import os
import glob
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
OUT = os.path.join(ROOT, "fusion_results")
os.makedirs(OUT, exist_ok=True)

print("=" * 70)
print("LUNGBEAT-DLBEA FINAL METRICS EXTRACTION")
print("=" * 70)

# ------------------------------------------------------------
# Generic evaluator
# ------------------------------------------------------------
def evaluate_predictions(csv_path, true_col, pred_col, model_name, branch):
    df = pd.read_csv(csv_path)

    if true_col not in df.columns or pred_col not in df.columns:
        return None

    y_true = df[true_col].astype(str)
    y_pred = df[pred_col].astype(str)

    acc = accuracy_score(y_true, y_pred)

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    p_weight, r_weight, f1_weight, _ = precision_recall_fscore_support(
        y_true, y_pred,
        average="weighted",
        zero_division=0
    )

    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "branch": branch,
        "model": model_name,
        "samples": len(df),
        "accuracy": acc,
        "precision_macro": p_macro,
        "recall_macro": r_macro,
        "f1_macro": f1_macro,
        "precision_weighted": p_weight,
        "recall_weighted": r_weight,
        "f1_weighted": f1_weight,
        "classes": ", ".join(labels),
        "confusion_matrix": cm.tolist(),
    }


results = []

# ------------------------------------------------------------
# 1. OBSTRUCTIVE
# ------------------------------------------------------------
obstructive_files = {
    "CNN": r"results\cnn\cnn_predictions.csv",
    "CNN_Attention": r"results\CNN_Attention\cnn_attention_predictions.csv",
    "CNN_BiLSTM": r"results\CNN_BiLSTM\cnn_bilstm_predictions.csv",
    "DLBEA": r"results\dlbea\predictions.csv",
    "EfficientNet_B0": r"results\EfficientNet_B0\efficientnet_b0_predictions.csv",
    "ResNet18": r"results\ResNet18\resnet18_predictions.csv",
    "SVM": r"results\SVM\svm_predictions.csv",
}

for model, relpath in obstructive_files.items():
    path = os.path.join(ROOT, relpath)
    if not os.path.exists(path):
        print(f"SKIP: {path}")
        continue

    df = pd.read_csv(path)

    if "true_label" in df.columns and "predicted_label" in df.columns:
        row = evaluate_predictions(
            path,
            "true_label",
            "predicted_label",
            model,
            "Obstructive"
        )
        if row:
            results.append(row)

# ------------------------------------------------------------
# 2. PLEURAL
# ------------------------------------------------------------
pleural_files = {
    "CNN": r"results\Pleural\CNN\cnn_pleural_test_predictions.csv",
    "CNN_Attention": r"results\Pleural\CNN_Attention\cnn_attention_pleural_test_predictions.csv",
    "CNN_BiLSTM": r"results\Pleural\CNN_BiLSTM\cnn_bilstm_pleural_test_predictions.csv",
    "EfficientNet_B0": r"results\Pleural\EfficientNet_B0\efficientnet_b0_pleural_test_predictions.csv",
    "Recording_Temporal_CNN_BiLSTM":
        r"results\Pleural\Recording_Temporal_CNN_BiLSTM\recording_temporal_cnn_bilstm_test_predictions.csv",
    "ResNet18": r"results\Pleural\ResNet18\resnet18_pleural_test_predictions.csv",
    "SVM": r"results\Pleural\SVM\svm_pleural_test_predictions.csv",
}

for model, relpath in pleural_files.items():
    path = os.path.join(ROOT, relpath)
    if not os.path.exists(path):
        print(f"SKIP: {path}")
        continue

    df = pd.read_csv(path)

    if "true_label" in df.columns and "predicted_label" in df.columns:
        row = evaluate_predictions(
            path,
            "true_label",
            "predicted_label",
            model,
            "Pleural"
        )
        if row:
            results.append(row)

# ------------------------------------------------------------
# 3. RESTRICTIVE / ILD
# ------------------------------------------------------------
restrictive_path = os.path.join(
    ROOT,
    r"results\Restrictive\BRACETS_ILD\ResNet18\resnet18_all_subjects_out_of_fold_predictions.csv"
)

if os.path.exists(restrictive_path):
    df = pd.read_csv(restrictive_path)

    # OOF file contains true_label and predicted_label
    if "true_label" in df.columns and "predicted_label" in df.columns:
        row = evaluate_predictions(
            restrictive_path,
            "true_label",
            "predicted_label",
            "ResNet18_OOF",
            "Restrictive_ILD"
        )
        if row:
            results.append(row)

# # ------------------------------------------------------------
# 4. NEOPLASTIC
# ------------------------------------------------------------
neoplastic_candidates = glob.glob(
    os.path.join(ROOT, "**", "resnet18_groupaware_predictions.csv"),
    recursive=True
)

seen = set()

for path in neoplastic_candidates:
    df = pd.read_csv(path)

    if "true_label" not in df.columns or "predicted_label" not in df.columns:
        continue

    # Prevent duplicate copies of the same prediction file
    signature = (
        len(df),
        tuple(df.columns),
        tuple(df["true_label"].astype(str).head(10)),
        tuple(df["predicted_label"].astype(str).head(10))
    )

    if signature in seen:
        continue

    seen.add(signature)

    row = evaluate_predictions(
        path,
        "true_label",
        "predicted_label",
        "ResNet18_GroupAware",
        "Neoplastic"
    )

    if row:
        results.append(row)
# ------------------------------------------------------------
# 5. VASCULAR
# ------------------------------------------------------------
vascular_path = os.path.join(
    ROOT,
    r"models\vascular\vascular_resnet18_test_predictions.csv"
)

if os.path.exists(vascular_path):
    df = pd.read_csv(vascular_path)

    if "label" in df.columns and "predicted_label" in df.columns:
        row = evaluate_predictions(
            vascular_path,
            "label",
            "predicted_label",
            "ResNet18",
            "Vascular"
        )
        if row:
            results.append(row)

# ------------------------------------------------------------
# SAVE STANDALONE RESULTS
# ------------------------------------------------------------
metrics_df = pd.DataFrame(results)

if len(metrics_df):
    metrics_df = metrics_df.sort_values(
        ["branch", "accuracy"],
        ascending=[True, False]
    )

metrics_file = os.path.join(
    OUT,
    "final_standalone_model_metrics.csv"
)

metrics_df.to_csv(metrics_file, index=False)

print()
print("STANDALONE MODEL RESULTS")
print(metrics_df[
    [
        "branch",
        "model",
        "samples",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    ]
].to_string(index=False))

print()
print("Saved:")
print(metrics_file)

# ------------------------------------------------------------
# 6. VALID 18-SUBJECT FUSION
# ------------------------------------------------------------
fusion_path = os.path.join(
    OUT,
    "patient_level_late_fusion_results.csv"
)

if os.path.exists(fusion_path):
    fusion_df = pd.read_csv(fusion_path)

    print()
    print("=" * 70)
    print("VALID 18-SUBJECT LATE FUSION")
    print("=" * 70)

    print("Subjects:", len(fusion_df))
    print()
    print(
        fusion_df[
            [
                c for c in [
                    "subject_id_resolved",
                    "obstructive_dominant_diagnosis",
                    "branch_agreement"
                ]
                if c in fusion_df.columns
            ]
        ].to_string(index=False)
    )

    fusion_out = os.path.join(
        OUT,
        "final_18_subject_fusion_results.csv"
    )

    fusion_df.to_csv(fusion_out, index=False)

    print()
    print("Saved:")
    print(fusion_out)

print()
print("=" * 70)
print("DONE")
print("=" * 70)