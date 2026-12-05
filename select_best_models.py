from pathlib import Path
import pandas as pd
import re

ROOT = Path(r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA")
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "fusion"
OUT_DIR.mkdir(exist_ok=True)

print("=" * 90)
print("BEST MODEL SELECTION FOR SIX-BRANCH FUSION")
print("=" * 90)

# ------------------------------------------------------------------
# 1. Find evaluation/result files
# ------------------------------------------------------------------

extensions = {".csv", ".txt", ".json"}

files = []
for f in ROOT.rglob("*"):
    if f.is_file() and f.suffix.lower() in extensions:
        name = f.name.lower()

        # Focus on files likely to contain model performance
        keywords = [
            "result", "evaluation", "metric", "performance",
            "accuracy", "classification", "fold", "history",
            "report", "summary"
        ]

        if any(k in name for k in keywords):
            files.append(f)

print(f"\nCandidate result files found: {len(files)}")

for f in files:
    print(" -", f.relative_to(ROOT))


# ------------------------------------------------------------------
# 2. Read CSV result files and search for performance metrics
# ------------------------------------------------------------------

records = []

for f in files:

    if f.suffix.lower() != ".csv":
        continue

    try:
        df = pd.read_csv(f)

        cols_lower = {str(c).lower(): c for c in df.columns}

        metric_cols = {}

        for metric in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "f1_score",
            "auc",
            "roc_auc"
        ]:
            for c_lower, c_original in cols_lower.items():
                if metric in c_lower:
                    metric_cols[metric] = c_original

        if not metric_cols:
            continue

        for _, row in df.iterrows():

            record = {
                "source_file": str(f),
                "relative_file": str(f.relative_to(ROOT))
            }

            for metric, col in metric_cols.items():
                try:
                    record[metric] = float(row[col])
                except:
                    pass

            # Store possible model/fold identifiers
            for c in df.columns:
                c_low = str(c).lower()

                if any(x in c_low for x in [
                    "model", "architecture", "fold", "branch", "disease"
                ]):
                    record[str(c)] = row[c]

            records.append(record)

    except Exception as e:
        print(f"\nCould not read: {f.name}")
        print("Reason:", e)


# ------------------------------------------------------------------
# 3. Save extracted performance information
# ------------------------------------------------------------------

if records:

    result_df = pd.DataFrame(records)

    result_file = OUT_DIR / "fusion_candidate_performance.csv"
    result_df.to_csv(result_file, index=False)

    print("\n" + "=" * 90)
    print("PERFORMANCE INFORMATION EXTRACTED")
    print("=" * 90)

    print("Rows:", len(result_df))
    print("Saved:", result_file)

    print("\nColumns:")
    for c in result_df.columns:
        print(" -", c)

else:

    print("\nNo usable performance CSV files were detected.")

    print("\nThis does NOT mean the models are missing.")
    print("It means their evaluation metrics are not stored in recognizable CSV files.")

    result_df = pd.DataFrame()


# ------------------------------------------------------------------
# 4. Build model inventory by disease branch
# ------------------------------------------------------------------

model_records = []

for f in MODEL_DIR.rglob("*"):

    if not f.is_file():
        continue

    if f.suffix.lower() not in {
        ".pth", ".pt", ".pkl", ".joblib", ".h5", ".keras"
    }:
        continue

    path_lower = str(f).lower()

    # Disease branch detection
    if "pleural" in path_lower:
        branch = "Pleural"

    elif "restrictive" in path_lower or "bracets" in path_lower:
        branch = "Restrictive"

    elif "neoplastic" in path_lower:
        branch = "Neoplastic"

    elif "vascular" in path_lower:
        branch = "Vascular"

    elif "infectious" in path_lower:
        branch = "Infectious"

    else:
        branch = "Obstructive"

    # Architecture detection
    if "resnet18" in path_lower:
        architecture = "ResNet18"

    elif "resnet50" in path_lower:
        architecture = "ResNet50"

    elif "efficientnet" in path_lower:
        architecture = "EfficientNet-B0"

    elif "cnn_bilstm" in path_lower:
        architecture = "CNN-BiLSTM"

    elif "cnn_attention" in path_lower:
        architecture = "CNN-Attention"

    elif "cnn" in path_lower:
        architecture = "CNN"

    elif "svm" in path_lower:
        architecture = "SVM"

    elif "dlbea" in path_lower:
        architecture = "DLBEA"

    else:
        architecture = "Unknown"

    # Fold detection
    fold = None

    m = re.search(r"fold[_-]?(\d+)", f.name.lower())

    if m:
        fold = int(m.group(1))

    model_records.append({
        "disease_branch": branch,
        "architecture": architecture,
        "fold": fold,
        "filename": f.name,
        "full_path": str(f),
        "size_MB": round(f.stat().st_size / (1024 * 1024), 2)
    })


model_df = pd.DataFrame(model_records)

inventory_file = OUT_DIR / "fusion_model_candidates.csv"
model_df.to_csv(inventory_file, index=False)

print("\n" + "=" * 90)
print("MODEL CANDIDATES")
print("=" * 90)

print(
    model_df[
        ["disease_branch", "architecture", "fold", "filename", "size_MB"]
    ].to_string(index=False)
)

print("\nSaved:", inventory_file)


# ------------------------------------------------------------------
# 5. Branch summary
# ------------------------------------------------------------------

print("\n" + "=" * 90)
print("MODEL COUNT BY DISEASE BRANCH")
print("=" * 90)

print(
    model_df.groupby(
        ["disease_branch", "architecture"]
    ).size().reset_index(name="count").to_string(index=False)
)


# ------------------------------------------------------------------
# 6. IMPORTANT:
# Do NOT automatically choose a model based on filename or size.
# ------------------------------------------------------------------

print("\n" + "=" * 90)
print("SELECTION STATUS")
print("=" * 90)

branches = [
    "Obstructive",
    "Restrictive",
    "Pleural",
    "Vascular",
    "Neoplastic",
    "Infectious"
]

for branch in branches:

    subset = model_df[
        model_df["disease_branch"] == branch
    ]

    print(f"\n{branch}: {len(subset)} candidate model files")

    if len(subset) == 0:
        print("  WARNING: No model file detected.")

print("\n" + "=" * 90)
print("NEXT STEP")
print("=" * 90)

print("""
The candidate models have been inventoried.

We will NOT blindly select a model.

The next stage will identify the final model for each disease branch
using the actual validation/test performance and then construct the
six-branch patient-level fusion system.
""")

print("\nOutput directory:")
print(OUT_DIR)