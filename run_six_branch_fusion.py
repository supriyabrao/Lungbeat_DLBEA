"""
====================================================================
SIX-BRANCH LUNG SOUND DECISION-LEVEL FUSION
====================================================================

Purpose
-------
1. Locate existing prediction/result CSV files.
2. Identify disease-branch prediction files.
3. Inspect their columns and subject identifiers.
4. Build a subject-level prediction table.
5. Perform late decision-level fusion only when compatible
   probability/score columns are available.
6. Save diagnostic and fusion outputs.

IMPORTANT
---------
This script does NOT retrain any model.
It does NOT modify existing model files.
It first validates the available prediction outputs.
====================================================================
"""

from pathlib import Path
import pandas as pd
import numpy as np
import re
import json
import traceback

# ================================================================
# PROJECT PATH
# ================================================================

PROJECT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

OUTPUT_DIR = PROJECT / "fusion_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("SIX-BRANCH LUNG SOUND DECISION-LEVEL FUSION")
print("=" * 80)

print(f"\nProject:")
print(PROJECT)

print(f"\nOutput:")
print(OUTPUT_DIR)

# ================================================================
# BRANCH KEYWORDS
# ================================================================

BRANCH_KEYWORDS = {
    "Obstructive": [
        "obstructive",
        "oof",
        "test_predictions",
        "validation_predictions",
    ],
    "Restrictive": [
        "restrictive",
        "ild",
        "bracets",
    ],
    "Pleural": [
        "pleural",
    ],
    "Vascular": [
        "vascular",
    ],
    "Neoplastic": [
        "neoplastic",
        "groupaware",
        "resnet50",
    ],
    "General": [
        "general",
        "disease",
        "lungbeat",
    ],
}

# ================================================================
# FIND CSV FILES
# ================================================================

print("\n" + "=" * 80)
print("STEP 1 — SEARCHING FOR PREDICTION CSV FILES")
print("=" * 80)

csv_files = []

for p in PROJECT.rglob("*.csv"):

    # Ignore generated fusion outputs
    if OUTPUT_DIR in p.parents:
        continue

    name = p.name.lower()

    # Prediction/result-oriented files
    if any(
        key in name
        for key in [
            "prediction",
            "predictions",
            "probability",
            "probabilities",
            "oof",
            "evaluation",
            "result",
            "metric",
            "test",
            "validation",
        ]
    ):
        csv_files.append(p)

csv_files = sorted(set(csv_files))

print(f"\nCandidate CSV files found: {len(csv_files)}")

for i, p in enumerate(csv_files, 1):
    print(f"{i:03d}. {p}")

# ================================================================
# CLASSIFY FILES BY BRANCH
# ================================================================

print("\n" + "=" * 80)
print("STEP 2 — BRANCH DISCOVERY")
print("=" * 80)


def classify_branch(path):
    text = str(path).lower()

    scores = {}

    for branch, keywords in BRANCH_KEYWORDS.items():
        score = 0

        for keyword in keywords:
            if keyword in text:
                score += 1

        scores[branch] = score

    best_branch = max(scores, key=scores.get)

    if scores[best_branch] == 0:
        return "Unknown"

    return best_branch


branch_files = {
    branch: []
    for branch in BRANCH_KEYWORDS
}

branch_files["Unknown"] = []

for p in csv_files:
    branch = classify_branch(p)
    branch_files[branch].append(p)

for branch, files in branch_files.items():

    print(f"\n[{branch}]")

    if not files:
        print("  No candidate files found.")
    else:
        for p in files:
            print(f"  {p}")

# ================================================================
# INSPECT CSV STRUCTURES
# ================================================================

print("\n" + "=" * 80)
print("STEP 3 — INSPECTING CSV STRUCTURES")
print("=" * 80)


def inspect_csv(path):

    try:

        df = pd.read_csv(path)

        print("\n" + "-" * 80)
        print(path)
        print("-" * 80)

        print("Shape:", df.shape)

        print("Columns:")

        for col in df.columns:
            print(f"  - {col}")

        print("\nFirst rows:")

        print(
            df.head(3).to_string(
                index=False
            )
        )

        return df

    except Exception as e:

        print("ERROR:", e)

        return None


inspection_records = []

for branch, files in branch_files.items():

    for path in files:

        df = inspect_csv(path)

        if df is None:
            continue

        inspection_records.append(
            {
                "branch": branch,
                "file": str(path),
                "rows": len(df),
                "columns": json.dumps(
                    list(df.columns)
                ),
            }
        )

inspection_df = pd.DataFrame(
    inspection_records
)

inspection_file = (
    OUTPUT_DIR /
    "fusion_prediction_file_inventory.csv"
)

inspection_df.to_csv(
    inspection_file,
    index=False
)

print(
    f"\nSaved inspection inventory:\n{inspection_file}"
)

# ================================================================
# SUBJECT-ID DETECTION
# ================================================================

print("\n" + "=" * 80)
print("STEP 4 — DETECTING SUBJECT IDENTIFIERS")
print("=" * 80)

SUBJECT_COLUMNS = [
    "subject_id_resolved",
    "subject_id",
    "patient_id",
    "patient",
    "subject",
    "patient_id_resolved",
    "subject",
    "Subject_ID",
    "Patient_ID",
]


def find_subject_column(df):

    # Exact preferred columns
    for col in SUBJECT_COLUMNS:
        if col in df.columns:
            return col

    # Fallback search
    for col in df.columns:

        normalized = (
            str(col)
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        if (
            "subject" in normalized
            or "patient" in normalized
        ):
            return col

    return None


# ================================================================
# PROBABILITY / SCORE DETECTION
# ================================================================

PROBABILITY_TERMS = [
    "prob",
    "probability",
    "score",
    "confidence",
    "logit",
    "positive",
]


def find_score_columns(df):

    results = []

    for col in df.columns:

        name = str(col).lower()

        if any(
            term in name
            for term in PROBABILITY_TERMS
        ):

            results.append(col)

    return results


# ================================================================
# BUILD FILE METADATA
# ================================================================

print("\n" + "=" * 80)
print("STEP 5 — FILE COMPATIBILITY AUDIT")
print("=" * 80)

metadata = []

for branch, files in branch_files.items():

    for path in files:

        try:

            df = pd.read_csv(path)

            subject_col = find_subject_column(df)
            score_cols = find_score_columns(df)

            metadata.append(
                {
                    "branch": branch,
                    "file": str(path),
                    "rows": len(df),
                    "subject_column": subject_col,
                    "score_columns": "|".join(
                        map(str, score_cols)
                    ),
                    "n_score_columns": len(
                        score_cols
                    ),
                }
            )

            print("\nBranch:", branch)
            print("File:", path)
            print(
                "Subject column:",
                subject_col
            )
            print(
                "Score columns:",
                score_cols
            )

        except Exception as e:

            print(
                "\nCould not inspect:",
                path
            )
            print(e)


metadata_df = pd.DataFrame(metadata)

metadata_file = (
    OUTPUT_DIR /
    "fusion_compatibility_audit.csv"
)

metadata_df.to_csv(
    metadata_file,
    index=False
)

print(
    f"\nSaved compatibility audit:\n{metadata_file}"
)

# ================================================================
# CHECK PATIENT-LEVEL FUSION DATASET
# ================================================================

print("\n" + "=" * 80)
print("STEP 6 — LOADING PATIENT-LEVEL FUSION DATASET")
print("=" * 80)

possible_fusion_files = [

    PROJECT /
    "all_manifests" /
    "patient_level_fusion_dataset.csv",

    PROJECT /
    "master_framework" /
    "all_manifests" /
    "patient_level_fusion_dataset.csv",

]

fusion_dataset = None
fusion_dataset_path = None

for path in possible_fusion_files:

    if path.exists():

        fusion_dataset = pd.read_csv(path)
        fusion_dataset_path = path
        break

if fusion_dataset is None:

    # Search as fallback
    matches = list(
        PROJECT.rglob(
            "patient_level_fusion_dataset.csv"
        )
    )

    if matches:

        fusion_dataset_path = matches[0]

        fusion_dataset = pd.read_csv(
            fusion_dataset_path
        )

if fusion_dataset is None:

    print(
        "\nWARNING: patient_level_fusion_dataset.csv "
        "was not found."
    )

else:

    print(
        "\nLoaded:",
        fusion_dataset_path
    )

    print(
        "Shape:",
        fusion_dataset.shape
    )

    print(
        "\nColumns:"
    )

    for col in fusion_dataset.columns:
        print(" -", col)

    if "subject_id_resolved" in fusion_dataset:

        print(
            "\nUnique subjects:",
            fusion_dataset[
                "subject_id_resolved"
            ].nunique()
        )

# ================================================================
# DETERMINE WHETHER AUTOMATIC FUSION IS SAFE
# ================================================================

print("\n" + "=" * 80)
print("STEP 7 — FUSION READINESS CHECK")
print("=" * 80)

required_branches = [
    "Obstructive",
    "Restrictive",
    "Pleural",
    "Vascular",
    "Neoplastic",
]

readiness = []

for branch in required_branches:

    files = branch_files.get(
        branch,
        []
    )

    if len(files) == 0:

        status = "MISSING"

    else:

        usable = False

        for path in files:

            try:

                df = pd.read_csv(path)

                subject_col = find_subject_column(
                    df
                )

                score_cols = find_score_columns(
                    df
                )

                if (
                    subject_col is not None
                    and len(score_cols) > 0
                ):
                    usable = True
                    break

            except Exception:
                pass

        status = (
            "READY"
            if usable
            else
            "FOUND_BUT_SCHEMA_UNCLEAR"
        )

    readiness.append(
        {
            "branch": branch,
            "status": status,
            "candidate_files": len(files),
        }
    )

    print(
        f"{branch:15s}: {status}"
    )

readiness_df = pd.DataFrame(
    readiness
)

readiness_file = (
    OUTPUT_DIR /
    "fusion_readiness.csv"
)

readiness_df.to_csv(
    readiness_file,
    index=False
)

# ================================================================
# FINAL DECISION
# ================================================================

print("\n" + "=" * 80)
print("FINAL STATUS")
print("=" * 80)

missing = readiness_df[
    readiness_df["status"] == "MISSING"
]

unclear = readiness_df[
    readiness_df["status"]
    == "FOUND_BUT_SCHEMA_UNCLEAR"
]

if len(missing) > 0:

    print(
        "\nFusion is NOT executed yet."
    )

    print(
        "\nMissing branches:"
    )

    for x in missing["branch"]:
        print(" -", x)

elif len(unclear) > 0:

    print(
        "\nFusion is NOT executed yet."
    )

    print(
        "\nThese branches require schema inspection:"
    )

    for x in unclear["branch"]:
        print(" -", x)

else:

    print(
        "\nAll required branches appear to have "
        "compatible prediction files."
    )

    print(
        "\nHowever, automatic fusion is deliberately "
        "not performed in this first pass."
    )

    print(
        "We must verify the exact positive-class "
        "probability for each branch before fusion."
    )

print("\nOutputs created:")

print(
    " - fusion_prediction_file_inventory.csv"
)

print(
    " - fusion_compatibility_audit.csv"
)

print(
    " - fusion_readiness.csv"
)

print(
    "\nNo existing model/checkpoint was modified."
)

print("\n" + "=" * 80)
print("DISCOVERY + VALIDATION COMPLETE")
print("=" * 80)