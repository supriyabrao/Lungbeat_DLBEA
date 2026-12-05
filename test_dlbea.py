"""
============================================================
DLBEA Test Evaluation

Author : Supriya Rao
============================================================
"""

import torch
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from torch.utils.data import DataLoader

from dlbea.dataset import DLBEADataset
from dlbea.model import DLBEA

# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("DLBEA TESTING")
print("=" * 60)
print()

print("Device :", device)

# ============================================================
# DATASET
# ============================================================

test_dataset = DLBEADataset(
    "datasets/test.csv",
    "datasets/logmel",
    train=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)

print("Testing Samples :", len(test_dataset))
print()

# ============================================================
# MODEL
# ============================================================

model = DLBEA(
    num_classes=3
).to(device)

model.load_state_dict(
    torch.load(
        "best_dlbea.pth",
        map_location=device
    )
)

model.eval()

# ============================================================
# TESTING
# ============================================================

true_labels = []
pred_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        true_labels.extend(labels.numpy())

        pred_labels.extend(predicted.cpu().numpy())

# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    true_labels,
    pred_labels
)

precision = precision_score(
    true_labels,
    pred_labels,
    average="weighted"
)

recall = recall_score(
    true_labels,
    pred_labels,
    average="weighted"
)

f1 = f1_score(
    true_labels,
    pred_labels,
    average="weighted"
)

print("=" * 60)
print("RESULTS")
print("=" * 60)
print()

print(f"Accuracy : {accuracy*100:.2f}%")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print()
print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)
print()

print(confusion_matrix(
    true_labels,
    pred_labels
))

print()
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(classification_report(
    true_labels,
    pred_labels,
    target_names=[
        "Healthy",
        "Asthma",
        "COPD"
    ]
))