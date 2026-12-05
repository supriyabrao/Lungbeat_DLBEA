"""
============================================================
LungBeat Evaluation Framework

Evaluation Script for DLBEA and Baseline Models

Author : Supriya Rao
============================================================
"""

import torch
import torch.nn.functional as F

import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm

from sklearn.preprocessing import label_binarize

# ----------------------------------------------------------
# Project Imports
# ----------------------------------------------------------

from dlbea.model import DLBEA
from dlbea.dataset import DLBEADataset

from dlbea_config import *

from utils.metrics import (
    compute_metrics,
    get_confusion_matrix,
    get_classification_report,
    sensitivity_specificity
)

from utils.helpers import (
    create_results_folder,
    save_predictions,
    save_metrics,
    save_classification_report,
    save_summary,
    save_roc_auc
)

from utils.plots import (
    plot_training_history,
    plot_confusion,
    plot_normalized_confusion,
    plot_roc_curve,
    plot_precision_recall_curve
)
# ----------------------------------------------------------
# Device
# ----------------------------------------------------------

DEVICE = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else

    "cpu"

)

print("="*70)
print("LUNGBEAT EVALUATION")
print("="*70)

print()

print("Device :", DEVICE)

# ----------------------------------------------------------
# Results Folder
# ----------------------------------------------------------

RESULTS_PATH = create_results_folder(RESULTS_DIR)

# ----------------------------------------------------------
# Dataset
# ----------------------------------------------------------

print()

print("Loading Test Dataset...")

test_dataset = DLBEADataset(

    csv_file=TEST_CSV,

    feature_root=FEATURE_ROOT,

    train=False

)

test_loader = torch.utils.data.DataLoader(

    dataset=test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0

)

print("Testing Samples :", len(test_dataset))

# ----------------------------------------------------------
# Load Model
# ----------------------------------------------------------

print()

print("Loading Best Model...")

model = DLBEA(

    num_classes=NUM_CLASSES

).to(DEVICE)

checkpoint = torch.load(

    BEST_MODEL_PATH,

    map_location=DEVICE

)

model.load_state_dict(checkpoint)

model.eval()

print("Model Loaded Successfully")
# ==========================================================
# INFERENCE
# ==========================================================

print()

print("=" * 70)
print("RUNNING INFERENCE")
print("=" * 70)

all_labels = []
all_predictions = []
all_probabilities = []

with torch.no_grad():

    for images, labels in tqdm(test_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # -------------------------------
        # Forward
        # -------------------------------

        outputs = model(images)

        probabilities = F.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        # -------------------------------
        # Save Results
        # -------------------------------

        all_labels.extend(

            labels.cpu().numpy()

        )

        all_predictions.extend(

            predictions.cpu().numpy()

        )

        all_probabilities.extend(

            probabilities.cpu().numpy()

        )

print()

print("Inference Completed Successfully")

# ==========================================================
# NUMPY ARRAYS
# ==========================================================

all_labels = np.array(all_labels)

all_predictions = np.array(all_predictions)

all_probabilities = np.array(all_probabilities)

print()

print("Prediction Shape :", all_predictions.shape)

print("Probability Shape :", all_probabilities.shape)

# ==========================================================
# METRICS
# ==========================================================

print()

print("=" * 70)
print("COMPUTING METRICS")
print("=" * 70)

metrics = compute_metrics(

    all_labels,

    all_predictions

)

conf_matrix = get_confusion_matrix(

    all_labels,

    all_predictions

)

classification_report = get_classification_report(

    all_labels,

    all_predictions,

    CLASS_NAMES

)

sensitivity, specificity = sensitivity_specificity(

    conf_matrix

)

print()

for key, value in metrics.items():

    print(f"{key:<25}: {value:.4f}")

print()

print("Sensitivity")

for cls, value in zip(

    CLASS_NAMES,

    sensitivity

):

    print(f"{cls:<12}: {value:.4f}")

print()

print("Specificity")

for cls, value in zip(

    CLASS_NAMES,

    specificity

):

    print(f"{cls:<12}: {value:.4f}")
    # ==========================================================
# SAVE REPORTS
# ==========================================================

print()

print("=" * 70)
print("SAVING REPORTS")
print("=" * 70)

save_predictions(

    y_true=all_labels,

    y_pred=all_predictions,

    class_names=CLASS_NAMES,

    save_path=RESULTS_PATH / "predictions.csv"

)

save_metrics(

    metrics,

    RESULTS_PATH / "metrics.txt"

)

save_classification_report(

    classification_report,

    RESULTS_PATH / "classification_report.csv"

)

save_summary(

    metrics,

    RESULTS_PATH / "evaluation_summary.txt"

)

print("Reports Saved Successfully")

# ==========================================================
# CONFUSION MATRIX
# ==========================================================

print()

print("=" * 70)
print("GENERATING CONFUSION MATRICES")
print("=" * 70)

plot_confusion(

    y_true=all_labels,

    y_pred=all_predictions,

    labels=CLASS_NAMES,

    save_folder=RESULTS_PATH

)

plot_normalized_confusion(

    y_true=all_labels,

    y_pred=all_predictions,

    labels=CLASS_NAMES,

    save_folder=RESULTS_PATH

)

print("Confusion Matrices Saved")

# ==========================================================
# TRAINING HISTORY
# ==========================================================

print()

print("=" * 70)
print("GENERATING TRAINING CURVES")
print("=" * 70)

try:

    plot_training_history(

        history_csv=TRAINING_HISTORY_CSV,

        save_folder=RESULTS_PATH

    )

    print("Training Curves Saved")

except Exception as e:

    print()

    print("Training History Not Available")

    print(e)

# ==========================================================
# SAVE CONFUSION MATRIX CSV
# ==========================================================

conf_df = pd.DataFrame(

    conf_matrix,

    index=CLASS_NAMES,

    columns=CLASS_NAMES

)

conf_df.to_csv(

    RESULTS_PATH / "confusion_matrix.csv"

)

print()

print("Confusion Matrix CSV Saved")

# ==========================================================
# PRINT RESULTS
# ==========================================================

print()

print("=" * 70)
print("FINAL EVALUATION RESULTS")
print("=" * 70)

for key, value in metrics.items():

    print(f"{key:<25}: {value:.4f}")

print()

print("Sensitivity")

for cls, value in zip(CLASS_NAMES, sensitivity):

    print(f"{cls:<12}: {value:.4f}")

print()

print("Specificity")

for cls, value in zip(CLASS_NAMES, specificity):

    print(f"{cls:<12}: {value:.4f}")

print()

print("Results saved to")

print(RESULTS_PATH)
# ==========================================================
# ROC CURVE
# ==========================================================

print()

print("=" * 70)
print("GENERATING ROC CURVE")
print("=" * 70)

roc_scores = plot_roc_curve(

    y_true=all_labels,

    y_score=all_probabilities,

    class_names=CLASS_NAMES,

    save_folder=RESULTS_PATH

)

save_roc_auc(

    roc_scores,

    RESULTS_PATH / "roc_auc.csv"

)

print("ROC Curve Saved")

# ==========================================================
# PRECISION-RECALL CURVE
# ==========================================================

print()

print("=" * 70)
print("GENERATING PRECISION-RECALL CURVE")
print("=" * 70)

plot_precision_recall_curve(

    y_true=all_labels,

    y_score=all_probabilities,

    class_names=CLASS_NAMES,

    save_folder=RESULTS_PATH

)

print("Precision-Recall Curve Saved")

# ==========================================================
# ROC SUMMARY
# ==========================================================

print()

print("=" * 70)
print("ROC-AUC SCORES")
print("=" * 70)

for cls, score in roc_scores.items():

    print(f"{cls:<12}: {score:.4f}")

# ==========================================================
# FINAL SUMMARY
# ==========================================================

print()

print("=" * 70)
print("LUNGBEAT EVALUATION COMPLETED")
print("=" * 70)

print()

print(f"Accuracy             : {metrics['Accuracy']:.4f}")

print(f"Precision            : {metrics['Precision']:.4f}")

print(f"Recall               : {metrics['Recall']:.4f}")

print(f"F1 Score             : {metrics['F1']:.4f}")

print(f"Balanced Accuracy    : {metrics['Balanced Accuracy']:.4f}")

print(f"MCC                  : {metrics['MCC']:.4f}")

print(f"Cohen Kappa          : {metrics['Cohen Kappa']:.4f}")

print()

print("Results Directory")

print(RESULTS_PATH)

print()

print("Framework : LungBeat")

print("Model     : DLBEA")

print("Status    : Evaluation Completed Successfully")

print("=" * 70)