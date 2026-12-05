"""
============================================================
Confusion Matrix Plot
DLBEA

Author : Supriya Rao
============================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# --------------------------------------------------------
# CREATE RESULTS FOLDER
# --------------------------------------------------------

os.makedirs("results", exist_ok=True)

# --------------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------------

cm = np.array([
    [10, 2, 0],
    [1, 30, 6],
    [1, 6, 72]
])

labels = [
    "Healthy",
    "Asthma",
    "COPD"
]

# --------------------------------------------------------
# PLOT
# --------------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 6))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot(
    cmap="Blues",
    ax=ax,
    colorbar=True,
    values_format="d"
)

plt.title("DLBEA Confusion Matrix")
plt.tight_layout()

# --------------------------------------------------------
# SAVE
# --------------------------------------------------------

save_path = os.path.join(
    "results",
    "confusion_matrix.png"
)

plt.savefig(
    save_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print()
print("Saved to:", save_path)