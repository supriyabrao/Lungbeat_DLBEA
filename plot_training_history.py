"""
============================================================
DLBEA Training History Plot

Author : Supriya Rao
============================================================
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------------
# Create output folder
# --------------------------------------------------------

os.makedirs("results", exist_ok=True)

# --------------------------------------------------------
# Load training history
# --------------------------------------------------------

history = pd.read_csv("results/training_history.csv")

print(history.head())

# --------------------------------------------------------
# Accuracy Plot
# --------------------------------------------------------

plt.figure(figsize=(8,6))

plt.plot(
    history["epoch"],
    history["train_accuracy"],
    linewidth=2,
    label="Training Accuracy"
)

plt.plot(
    history["epoch"],
    history["validation_accuracy"],
    linewidth=2,
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("DLBEA Training and Validation Accuracy")
plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "results/accuracy_curve.png",
    dpi=300
)

plt.close()

# --------------------------------------------------------
# Loss Plot
# --------------------------------------------------------

plt.figure(figsize=(8,6))

plt.plot(
    history["epoch"],
    history["train_loss"],
    linewidth=2,
    label="Training Loss"
)

plt.plot(
    history["epoch"],
    history["validation_loss"],
    linewidth=2,
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("DLBEA Training and Validation Loss")
plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "results/loss_curve.png",
    dpi=300
)

plt.close()

print()
print("="*60)
print("Plots Saved Successfully")
print("="*60)

print("results/accuracy_curve.png")
print("results/loss_curve.png")