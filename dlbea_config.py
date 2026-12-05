"""
============================================================
DLBEA Configuration

Training and Evaluation Configuration

Author : Supriya Rao
============================================================
"""

from pathlib import Path

# ==========================================================
# PROJECT
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

# ==========================================================
# DATASET
# ==========================================================

DATASET_DIR = PROJECT_ROOT / "datasets"

MASTER_DATASET_CSV = DATASET_DIR / "master_dataset.csv"

TRAIN_CSV = DATASET_DIR / "train.csv"

VALIDATION_CSV = DATASET_DIR / "validation.csv"

TEST_CSV = DATASET_DIR / "test.csv"
FEATURE_ROOT = DATASET_DIR / "logmel"

# ==========================================================
# OUTPUTS
# ==========================================================

OUTPUT_DIR = PROJECT_ROOT / "outputs"

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

PLOT_DIR = OUTPUT_DIR / "plots"

LOG_DIR = OUTPUT_DIR / "logs"

# DLBEA outputs
MODEL_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results"
# ==========================================================
# MODEL FILES
# ==========================================================

BEST_MODEL_PATH = MODEL_DIR / "best_dlbea.pth"

TRAINING_HISTORY_CSV = RESULTS_DIR / "training_history.csv"
# ==========================================================
# TRAINING
# ==========================================================

NUM_CLASSES = 3

CLASS_NAMES = [

    "Healthy",

    "Asthma",

    "COPD"

]

BATCH_SIZE = 32

LEARNING_RATE = 3e-4

EPOCHS = 40

RANDOM_SEED = 42

# ==========================================================
# CREATE DIRECTORIES
# ==========================================================

for directory in [

    OUTPUT_DIR,

    CHECKPOINT_DIR,

    RESULTS_DIR,

    LOG_DIR

]:

    directory.mkdir(

        parents=True,

        exist_ok=True

    )

# ==========================================================
# VERIFY
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)

    print("DLBEA CONFIGURATION")

    print("=" * 60)

    print()

    print("Project :", PROJECT_ROOT)

    print("Dataset :", DATASET_DIR)

    print("Results :", RESULTS_DIR)

    print("Checkpoint :", BEST_MODEL_PATH)

    print("History :", TRAINING_HISTORY_CSV)

    print()

    print("Classes :", CLASS_NAMES)

    print("Batch Size :", BATCH_SIZE)

    print("=" * 60)