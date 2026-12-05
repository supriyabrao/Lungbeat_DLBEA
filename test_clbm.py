from pathlib import Path
import pandas as pd

from arce.filter_clbm import CLBM

MODEL = Path(
    "datasets/canonical_model/clbm.pkl"
)

REFERENCE = pd.read_csv(
    "datasets/canonical_features/canonical_features.csv"
)

FEATURE_COLUMNS = list(
    REFERENCE.drop(columns=["file"]).columns
)

clbm = CLBM(
    MODEL,
    FEATURE_COLUMNS
)

print("="*50)
print("CLBM Imported Successfully")
print("="*50)