import os
import glob
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================
ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
INFECTIOUS_ROOT = r"D:\infectious"

OUT_DIR = os.path.join(
    ROOT,
    "fusion_results",
    "thesis_figures"
)

os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 70)
print("LUNGBEAT-DLBEA THESIS FIGURE GENERATION")
print("=" * 70)
print("Output directory:")
print(OUT_DIR)
print()


# ============================================================
# HELPERS
# ============================================================
def find_first_existing(paths):
    for path in paths:
        if os.path.exists(path):
            return path
    return None


def save_figure(filename):
    path = os.path.join(OUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", path)


def get_prediction_columns(df):
    """
    Detect standard true/predicted columns used in this project.
    """
    true_candidates = [
        "true_label",
        "label",
        "target",
        "true_index",
        "true_class",
    ]

    pred_candidates = [
        "predicted_label",
        "predicted_index",
        "prediction",
        "predicted_class",
    ]

    true_col = next(
        (c for c in true_candidates if c in df.columns),
        None
    )

    pred_col = next(
        (c for c in pred_candidates if c in df.columns),
        None
    )

    return true_col, pred_col


# ============================================================
# SELECTED MODEL PREDICTION FILES
# ============================================================
selected_models = {
    "Obstructive_CNN_BiLSTM": find_first_existing([
        os.path.join(
            ROOT,
            r"results\CNN_BiLSTM\cnn_bilstm_predictions.csv"
        ),
    ]),

    "Infectious_CNN": find_first_existing([
        os.path.join(
            INFECTIOUS_ROOT,
            r"cnn_results\infectious_cnn_evaluation_predictions.csv"
        ),
    ]),

    "Pleural_ResNet18": find_first_existing([
        os.path.join(
            ROOT,
            r"results\Pleural\ResNet18\resnet18_pleural_test_predictions.csv"
        ),
    ]),

    "Restrictive_ILD_ResNet18": find_first_existing([
        os.path.join(
            ROOT,
            r"results\Restrictive\BRACETS_ILD\ResNet18\resnet18_all_subjects_out_of_fold_predictions.csv"
        ),
    ]),

    "Neoplastic_ResNet18_GroupAware": None,

    "Vascular_ResNet18": find_first_existing([
        os.path.join(
            ROOT,
            r"models\vascular\vascular_resnet18_test_predictions.csv"
        ),
    ]),
}


# Find Neoplastic prediction file automatically
neoplastic_candidates = glob.glob(
    os.path.join(
        ROOT,
        "**",
        "resnet18_groupaware_predictions.csv"
    ),
    recursive=True
)

if neoplastic_candidates:
    selected_models["Neoplastic_ResNet18_GroupAware"] = (
        neoplastic_candidates[0]
    )


# ============================================================
# REPORT FILE AVAILABILITY
# ============================================================
print("SELECTED MODEL FILES")
print("-" * 70)

for name, path in selected_models.items():
    if path is None:
        print(f"{name}: NOT FOUND")
    else:
        print(f"{name}:")
        print(f"  {path}")

print()


# ============================================================
# 1. CONFUSION MATRICES
# ============================================================
print("=" * 70)
print("GENERATING CONFUSION MATRICES")
print("=" * 70)

for model_name, path in selected_models.items():

    if path is None:
        print(f"SKIP {model_name}: file not found")
        continue

    try:
        df = pd.read_csv(path)

        true_col, pred_col = get_prediction_columns(df)

        if true_col is None or pred_col is None:
            print(
                f"SKIP {model_name}: "
                f"true/predicted columns not identified"
            )
            continue

        y_true = df[true_col].astype(str)
        y_pred = df[pred_col].astype(str)

        labels = sorted(
            set(y_true.unique()) |
            set(y_pred.unique())
        )

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=labels
        )

        fig, ax = plt.subplots(
            figsize=(7, 6)
        )

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=labels
        )

        disp.plot(
            ax=ax,
            values_format="d",
            colorbar=False
        )

        ax.set_title(
            model_name.replace("_", " ")
        )

        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")

        save_figure(
            f"confusion_matrix_{model_name}.png"
        )

    except Exception as e:
        print(
            f"ERROR {model_name}: {e}"
        )


# ============================================================
# 2. ROC CURVES
# ============================================================
print()
print("=" * 70)
print("GENERATING ROC CURVES")
print("=" * 70)


def detect_probability_columns(df):
    """
    Detect project-specific probability columns.
    """
    probability_cols = []

    for col in df.columns:
        col_lower = str(col).lower()

        if (
            "prob" in col_lower or
            "probability" in col_lower
        ):
            probability_cols.append(col)

    return probability_cols


def plot_multiclass_roc(
    df,
    true_col,
    probability_cols,
    title,
    filename
):
    if len(probability_cols) == 0:
        return False

    y_true_raw = df[true_col].astype(str)

    class_names = []

    for col in probability_cols:

        name = col

        for prefix in [
            "probability_",
            "prob_",
            "probability",
            "prob"
        ]:
            if name.lower().startswith(prefix.lower()):
                name = name[len(prefix):]
                name = name.lstrip("_")
                break

        class_names.append(name)

    unique_classes = sorted(
        y_true_raw.unique()
    )

    # Try to align probability columns with labels.
    probability_map = {}

    for col, cname in zip(
        probability_cols,
        class_names
    ):
        probability_map[cname.lower()] = col

    usable = []

    for cls in unique_classes:
        key = cls.lower()

        # direct match
        if key in probability_map:
            usable.append(
                (cls, probability_map[key])
            )
            continue

        # normalized matching
        normalized = (
            key.replace("-", "")
               .replace("_", "")
               .replace(" ", "")
        )

        found = None

        for cname, col in probability_map.items():

            normalized_cname = (
                cname.replace("-", "")
                    .replace("_", "")
                    .replace(" ", "")
            )

            if normalized == normalized_cname:
                found = col
                break

        if found is not None:
            usable.append(
                (cls, found)
            )

    if not usable:
        return False

    plt.figure(figsize=(8, 7))

    for cls, prob_col in usable:

        binary_true = (
            y_true_raw == cls
        ).astype(int)

        y_score = pd.to_numeric(
            df[prob_col],
            errors="coerce"
        )

        valid = (
            binary_true.notna() &
            y_score.notna()
        )

        binary_true = binary_true[valid]
        y_score = y_score[valid]

        if binary_true.nunique() < 2:
            continue

        fpr, tpr, _ = roc_curve(
            binary_true,
            y_score
        )

        roc_auc = auc(
            fpr,
            tpr
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{cls} (AUC={roc_auc:.3f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.25)

    save_figure(filename)

    return True


for model_name, path in selected_models.items():

    if path is None:
        continue

    try:
        df = pd.read_csv(path)

        true_col, _ = get_prediction_columns(df)

        if true_col is None:
            continue

        prob_cols = detect_probability_columns(df)

        if not prob_cols:
            print(
                f"SKIP ROC {model_name}: "
                f"no probability columns"
            )
            continue

        success = plot_multiclass_roc(
            df,
            true_col,
            prob_cols,
            model_name.replace("_", " ") + " ROC",
            f"roc_{model_name}.png"
        )

        if not success:
            print(
                f"SKIP ROC {model_name}: "
                f"could not align classes"
            )

    except Exception as e:
        print(
            f"ERROR ROC {model_name}: {e}"
        )


# ============================================================
# 3. PRECISION-RECALL CURVES
# ============================================================
print()
print("=" * 70)
print("GENERATING PRECISION-RECALL CURVES")
print("=" * 70)


for model_name, path in selected_models.items():

    if path is None:
        continue

    try:
        df = pd.read_csv(path)

        true_col, _ = get_prediction_columns(df)

        if true_col is None:
            continue

        prob_cols = detect_probability_columns(df)

        if not prob_cols:
            print(
                f"SKIP PR {model_name}: "
                f"no probability columns"
            )
            continue

        y_true_raw = df[true_col].astype(str)

        unique_classes = sorted(
            y_true_raw.unique()
        )

        probability_names = {
            col.lower(): col
            for col in prob_cols
        }

        plt.figure(figsize=(8, 7))

        plotted = False

        for cls in unique_classes:

            target_col = None

            # Exact normalized search
            cls_norm = (
                cls.lower()
                   .replace("-", "")
                   .replace("_", "")
                   .replace(" ", "")
            )

            for col in prob_cols:

                col_norm = (
                    str(col).lower()
                    .replace("probability_", "")
                    .replace("prob_", "")
                    .replace("probability", "")
                    .replace("prob", "")
                    .replace("-", "")
                    .replace("_", "")
                    .replace(" ", "")
                )

                if cls_norm == col_norm:
                    target_col = col
                    break

            if target_col is None:
                continue

            binary_true = (
                y_true_raw == cls
            ).astype(int)

            y_score = pd.to_numeric(
                df[target_col],
                errors="coerce"
            )

            valid = y_score.notna()

            binary_true = binary_true[valid]
            y_score = y_score[valid]

            if binary_true.nunique() < 2:
                continue

            precision, recall, _ = (
                precision_recall_curve(
                    binary_true,
                    y_score
                )
            )

            ap = average_precision_score(
                binary_true,
                y_score
            )

            plt.plot(
                recall,
                precision,
                linewidth=2,
                label=f"{cls} (AP={ap:.3f})"
            )

            plotted = True

        if plotted:
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title(
                model_name.replace("_", " ")
                + " Precision-Recall"
            )
            plt.legend()
            plt.grid(alpha=0.25)

            save_figure(
                f"pr_curve_{model_name}.png"
            )
        else:
            plt.close()

    except Exception as e:
        print(
            f"ERROR PR {model_name}: {e}"
        )


# ============================================================
# 4. MODEL COMPARISON FIGURE
# ============================================================
print()
print("=" * 70)
print("GENERATING MODEL COMPARISON FIGURE")
print("=" * 70)

metrics_file = os.path.join(
    ROOT,
    "fusion_results",
    "final_standalone_model_metrics.csv"
)

if os.path.exists(metrics_file):

    df_metrics = pd.read_csv(
        metrics_file
    )

    # Remove accidental duplicates
    df_metrics = (
        df_metrics
        .drop_duplicates(
            subset=[
                "branch",
                "model",
                "samples"
            ]
        )
    )

    best_models = {
        "Obstructive": "CNN_BiLSTM",
        "Infectious": "CNN",
        "Pleural": "ResNet18",
        "Restrictive_ILD": "ResNet18_OOF",
        "Neoplastic": "ResNet18_GroupAware",
        "Vascular": "ResNet18",
    }

    selected_rows = []

    for branch, model in best_models.items():

        mask = (
            df_metrics["branch"]
            .astype(str)
            .str.replace(
                "/",
                "_",
                regex=False
            )
            .eq(branch)
        )

        mask_model = (
            df_metrics["model"]
            .astype(str)
            .eq(model)
        )

        match = df_metrics[
            mask & mask_model
        ]

        if len(match):
            selected_rows.append(
                match.iloc[0]
            )

    if selected_rows:

        best_df = pd.DataFrame(
            selected_rows
        )

        x = np.arange(
            len(best_df)
        )

        width = 0.35

        plt.figure(
            figsize=(11, 7)
        )

        plt.bar(
            x - width / 2,
            best_df["accuracy"] * 100,
            width,
            label="Accuracy"
        )

        plt.bar(
            x + width / 2,
            best_df["f1_macro"] * 100,
            width,
            label="Macro F1"
        )

        plt.xticks(
            x,
            best_df["branch"],
            rotation=25,
            ha="right"
        )

        plt.ylabel("Percentage")
        plt.title(
            "Best Model Performance Across Disease Branches"
        )

        plt.legend()
        plt.grid(
            axis="y",
            alpha=0.25
        )

        save_figure(
            "comparative_best_model_performance.png"
        )

else:
    print(
        "SKIP comparison figure: "
        "final_standalone_model_metrics.csv not found"
    )


# ============================================================
# 5. 18-SUBJECT FUSION VISUALIZATION
# ============================================================
print()
print("=" * 70)
print("GENERATING 18-SUBJECT FUSION FIGURE")
print("=" * 70)

fusion_file = os.path.join(
    ROOT,
    "fusion_results",
    "patient_level_late_fusion_features.csv"
)

if os.path.exists(fusion_file):

    df_fusion = pd.read_csv(
        fusion_file
    )

    if {
        "subject_id_resolved",
        "restrictive_ILD_prob",
        "obstructive_max_probability"
    }.issubset(df_fusion.columns):

        plt.figure(
            figsize=(9, 7)
        )

        plt.scatter(
            df_fusion[
                "obstructive_max_probability"
            ],
            df_fusion[
                "restrictive_ILD_prob"
            ],
            s=60
        )

        for _, row in df_fusion.iterrows():

            plt.annotate(
                str(
                    row[
                        "subject_id_resolved"
                    ]
                ),
                (
                    row[
                        "obstructive_max_probability"
                    ],
                    row[
                        "restrictive_ILD_prob"
                    ]
                ),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8
            )

        plt.xlabel(
            "Obstructive Branch Dominant Probability"
        )

        plt.ylabel(
            "Restrictive / ILD Probability"
        )

        plt.title(
            "Patient-Level Obstructive–Restrictive/ILD Late Fusion"
        )

        plt.grid(alpha=0.25)

        save_figure(
            "fusion_18_subject_probability_scatter.png"
        )

    else:
        print(
            "SKIP fusion figure: "
            "required columns unavailable"
        )

else:
    print(
        "SKIP fusion figure: "
        "patient_level_late_fusion_features.csv not found"
    )


# ============================================================
# FINAL
# ============================================================
print()
print("=" * 70)
print("THESIS FIGURE GENERATION COMPLETED")
print("=" * 70)
print()
print("Figures are in:")
print(OUT_DIR)
print()

for filename in sorted(
    os.listdir(OUT_DIR)
):
    if filename.lower().endswith(
        (".png", ".jpg", ".jpeg")
    ):
        print(" -", filename)

print()
print("DONE")