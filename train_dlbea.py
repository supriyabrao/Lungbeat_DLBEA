"""
============================================================
DLBEA TRAINER

CNN + BiLSTM + Attention

Author : Supriya Rao
============================================================
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from dlbea.dataset import DLBEADataset
from dlbea.model import DLBEA

from dlbea_config import (
    TRAIN_CSV,
    VALIDATION_CSV,
    FEATURE_ROOT,
    MODEL_DIR,
    RESULTS_DIR,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    NUM_CLASSES
)

# --------------------------------------------------------
# TRAINING SETTINGS
# --------------------------------------------------------

NUM_EPOCHS = EPOCHS

PATIENCE = 10

MODEL_DIR = Path(MODEL_DIR)

RESULT_DIR = Path(RESULTS_DIR)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# --------------------------------------------------------
# DEVICE
# --------------------------------------------------------

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("DLBEA TRAINING")
print("=" * 60)

print()
print("Device :", device)
# --------------------------------------------------------
# DATASETS
# --------------------------------------------------------

print()
print("=" * 60)
print("LOADING DATASETS")
print("=" * 60)

train_dataset = DLBEADataset(

    csv_file=TRAIN_CSV,

    feature_root=FEATURE_ROOT,

    train=True

)

valid_dataset = DLBEADataset(

    csv_file=VALIDATION_CSV,

    feature_root=FEATURE_ROOT,

    train=False

)

print()

print("Training Samples   :", len(train_dataset))

print("Validation Samples :", len(valid_dataset))

# --------------------------------------------------------
# DATALOADERS
# --------------------------------------------------------

train_loader = DataLoader(

    dataset=train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=0,

    pin_memory=torch.cuda.is_available()

)

valid_loader = DataLoader(

    dataset=valid_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=torch.cuda.is_available()

)

print()

print("Batch Size :", BATCH_SIZE)

print("Training Batches :", len(train_loader))

print("Validation Batches :", len(valid_loader))

# --------------------------------------------------------
# AUTOMATIC CLASS WEIGHTS
# --------------------------------------------------------

train_df = pd.read_csv(TRAIN_CSV)

label_map = {

    "Healthy": 0,

    "Asthma": 1,

    "COPD": 2

}

labels = train_df["label"].map(label_map).values

weights = compute_class_weight(

    class_weight="balanced",

    classes=np.unique(labels),

    y=labels

)

weights = torch.tensor(

    weights,

    dtype=torch.float32

).to(device)

print()

print("=" * 60)

print("CLASS WEIGHTS")

print("=" * 60)

for name, weight in zip(

    ["Healthy", "Asthma", "COPD"],

    weights

):

    print(f"{name:<12}: {weight:.4f}")
    # --------------------------------------------------------
# MODEL
# --------------------------------------------------------

print()

print("=" * 60)

print("BUILDING MODEL")

print("=" * 60)

model = DLBEA(

    num_classes=NUM_CLASSES

).to(device)

print(model)

# --------------------------------------------------------
# LOSS FUNCTION
# --------------------------------------------------------

criterion = nn.CrossEntropyLoss(

    weight=weights

)

# --------------------------------------------------------
# OPTIMIZER
# --------------------------------------------------------

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=1e-4

)

# --------------------------------------------------------
# LEARNING RATE SCHEDULER
# --------------------------------------------------------

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="max",

    factor=0.5,

    patience=5

)

# --------------------------------------------------------
# TRAINING VARIABLES
# --------------------------------------------------------

best_accuracy = 0.0

early_stop_counter = 0

train_loss_history = []

validation_loss_history = []

train_accuracy_history = []

validation_accuracy_history = []

# --------------------------------------------------------
# TRAINING CONFIGURATION
# --------------------------------------------------------

print()

print("=" * 60)

print("TRAINING CONFIGURATION")

print("=" * 60)

print(f"Device              : {device}")

print(f"Training Samples    : {len(train_dataset)}")

print(f"Validation Samples  : {len(valid_dataset)}")

print(f"Batch Size          : {BATCH_SIZE}")

print(f"Epochs              : {NUM_EPOCHS}")

print(f"Learning Rate       : {LEARNING_RATE}")

print(f"Weight Decay        : 1e-4")

print(f"Early Stopping      : {PATIENCE}")

print(f"Feature Directory   : {FEATURE_ROOT}")

print()

print("Training Ready...")

print()

print("=" * 60)

print("START TRAINING")

print("=" * 60)
# --------------------------------------------------------
# TRAINING LOOP
# --------------------------------------------------------

for epoch in range(NUM_EPOCHS):

    epoch_start = time.time()

    # ====================================================
    # TRAINING
    # ====================================================

    model.train()

    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for images, labels in train_loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        running_total += labels.size(0)

        running_correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)

    train_accuracy = 100.0 * running_correct / running_total

    train_loss_history.append(train_loss)

    train_accuracy_history.append(train_accuracy)

    # ====================================================
    # VALIDATION
    # ====================================================

    model.eval()

    running_loss = 0.0
    running_correct = 0
    running_total = 0

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            running_total += labels.size(0)

            running_correct += (predicted == labels).sum().item()

    validation_loss = running_loss / len(valid_loader)

    validation_accuracy = 100.0 * running_correct / running_total

    validation_loss_history.append(validation_loss)

    validation_accuracy_history.append(validation_accuracy)

    # ====================================================
    # LR Scheduler
    # ====================================================

    scheduler.step(validation_accuracy)

    current_lr = optimizer.param_groups[0]["lr"]

    # ====================================================
    # Save Best Model
    # ====================================================

    if validation_accuracy > best_accuracy:

        best_accuracy = validation_accuracy

        early_stop_counter = 0

        best_model_path = MODEL_DIR / "best_dlbea.pth"

        torch.save(

            model.state_dict(),

            best_model_path

        )

        model_status = "Best Model Saved"

    else:

        early_stop_counter += 1

        model_status = (
            f"No Improvement "
            f"({early_stop_counter}/{PATIENCE})"
        )

    epoch_time = time.time() - epoch_start

    # ====================================================
    # Epoch Summary
    # ====================================================

    print()

    print("=" * 60)

    print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")

    print()

    print(f"Train Loss        : {train_loss:.4f}")

    print(f"Train Accuracy    : {train_accuracy:.2f}%")

    print()

    print(f"Validation Loss   : {validation_loss:.4f}")

    print(f"Validation Acc.   : {validation_accuracy:.2f}%")

    print()

    print(f"Learning Rate     : {current_lr:.6f}")

    print(model_status)

    print(f"Epoch Time        : {epoch_time:.2f} sec")

    # ====================================================
    # Early Stopping
    # ====================================================

    if early_stop_counter >= PATIENCE:

        print()

        print("=" * 60)

        print("EARLY STOPPING TRIGGERED")

        print("=" * 60)

        break
    # --------------------------------------------------------
# SAVE TRAINING HISTORY
# --------------------------------------------------------

history = pd.DataFrame({

    "epoch": range(
        1,
        len(train_loss_history) + 1
    ),

    "train_loss": train_loss_history,

    "validation_loss": validation_loss_history,

    "train_accuracy": train_accuracy_history,

    "validation_accuracy": validation_accuracy_history

})

history_path = RESULT_DIR / "training_history.csv"

history.to_csv(

    history_path,

    index=False

)

# --------------------------------------------------------
# TRAINING SUMMARY
# --------------------------------------------------------

print()

print("=" * 60)

print("TRAINING COMPLETED")

print("=" * 60)

print()

print(f"Best Validation Accuracy : {best_accuracy:.2f}%")

print()

print("Best Model Saved To :")

print(MODEL_DIR / "best_dlbea.pth")

print()

print("Training History Saved To :")

print(history_path)

print()

print("=" * 60)

print("DLBEA TRAINING FINISHED SUCCESSFULLY")

print("=" * 60)