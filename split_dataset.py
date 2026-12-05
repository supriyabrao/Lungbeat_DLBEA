"""
============================================================
DLBEA Dataset Splitter

Author : Supriya Rao
============================================================
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# ============================================================
# PATHS
# ============================================================

MASTER_CSV = Path("datasets/master_dataset.csv")

TRAIN_CSV = Path("datasets/train.csv")
VALID_CSV = Path("datasets/validation.csv")
TEST_CSV = Path("datasets/test.csv")

# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(MASTER_CSV)

print("=" * 60)
print("DLBEA Dataset Splitter")
print("=" * 60)
print()

print("Total Samples :", len(df))
print()
print(df["label"].value_counts())
print()

# ============================================================
# TRAIN / TEST
# ============================================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42
)

valid_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=42
)

# ============================================================
# SAVE
# ============================================================

train_df.to_csv(TRAIN_CSV, index=False)
valid_df.to_csv(VALID_CSV, index=False)
test_df.to_csv(TEST_CSV, index=False)

# ============================================================
# SUMMARY
# ============================================================

print("Training   :", len(train_df))
print("Validation :", len(valid_df))
print("Testing    :", len(test_df))
print()

print("Training Distribution")
print(train_df["label"].value_counts())
print()

print("Validation Distribution")
print(valid_df["label"].value_counts())
print()

print("Testing Distribution")
print(test_df["label"].value_counts())