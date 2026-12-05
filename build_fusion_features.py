from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fusion_results"
OUT.mkdir(exist_ok=True)

BRANCHES = [
    "Obstructive",
    "Restrictive",
    "Pleural",
    "Vascular",
    "Neoplastic",
    "Infectious"
]

def norm(x):
    return re.sub(r"[^a-z0-9]+", "_", str(x).lower()).strip("_")

def find_id(df):
    priority = [
        "subject_id",
        "patient_id",
        "subject",
        "patient",
        "subjectid",
        "patientid"
    ]

    cols = {norm(c): c for c in df.columns}

    for x in priority:
        if x in cols:
            return cols[x]

    for c in df.columns:
        n = norm(c)
        if "subject" in n or "patient" in n:
            return c

    return None

def probability_columns(df):
    result = []

    for c in df.columns:
        n = norm(c)

        if (
            n.startswith("prob_")
            or n.startswith("probability_")
            or "predicted_probability" in n
        ):
            result.append(c)

    return result

def predicted_column(df):
    for c in df.columns:
        n = norm(c)

        if n in [
            "predicted_label",
            "prediction",
            "predicted_class"
        ]:
            return c

    return None

def determine_branch(df, path):

    text = (
        str(path).lower()
        + " "
        + " ".join(map(str, df.columns)).lower()
    )

    # Explicit path/file rules first
    if "vascular_resnet18_test_predictions" in text:
        return "Vascular"

    if "resnet18_groupaware_predictions" in text:
        return "Neoplastic"

    # Content-based rules
    if "pulmonary_hypertension" in text:
        return "Vascular"

    if "pleural_abnormality" in text:
        return "Pleural"

    if "neoplastic" in text or "lung_cancer" in text:
        return "Neoplastic"

    if "infectious" in text or "pneumonia" in text:
        return "Infectious"

    if "restrictive" in text or "interstitial_lung_disease" in text:
        return "Restrictive"

    if "obstructive" in text or "copd" in text:
        return "Obstructive"

    return None

print("=" * 90)
print("LUNGBEAT DLBEA — CORRECTED FUSION BUILDER")
print("=" * 90)
print("Root:", ROOT)
print()

csv_files = list(ROOT.rglob("*.csv"))

print("CSV files inspected:", len(csv_files))
print()

candidates = []

for path in csv_files:

    try:
        df = pd.read_csv(path, nrows=5000)
    except Exception:
        continue

    branch = determine_branch(df, path)

    if branch is None:
        continue

    id_col = find_id(df)

    if id_col is None:
        continue

    probs = probability_columns(df)
    hard = predicted_column(df)

    # Prefer actual prediction files over metrics/history/confusion files.
    name = path.name.lower()

    score = 0

    if "prediction" in name:
        score += 100

    if "predictions" in name:
        score += 50

    if "test" in name:
        score += 20

    if "out_of_fold" in name:
        score += 20

    if probs:
        score += 50

    if hard:
        score += 10

    candidates.append({
        "branch": branch,
        "path": path,
        "id_col": id_col,
        "prob_cols": probs,
        "hard_col": hard,
        "rows": len(df),
        "subjects": df[id_col].dropna().astype(str).nunique(),
        "score": score
    })

if not candidates:
    raise SystemExit("NO prediction candidates found.")

cand = pd.DataFrame(candidates)

cand.to_csv(
    OUT / "fusion_all_candidates.csv",
    index=False
)

print("=" * 90)
print("CANDIDATES DISCOVERED")
print("=" * 90)

for branch in BRANCHES:

    b = cand[cand["branch"] == branch].copy()

    if b.empty:
        print(f"{branch:12s}: NOT FOUND")
        continue

    b = b.sort_values(
        ["score", "subjects"],
        ascending=[False, False]
    )

    for _, r in b.head(5).iterrows():

        print()
        print(branch)
        print("  File       :", r["path"])
        print("  ID column  :", r["id_col"])
        print("  Prob cols  :", r["prob_cols"])
        print("  Hard col   :", r["hard_col"])
        print("  Subjects   :", r["subjects"])
        print("  Score      :", r["score"])

print()
print("=" * 90)
print("SELECTING BEST FILE PER BRANCH")
print("=" * 90)

selected = {}

for branch in BRANCHES:

    b = cand[cand["branch"] == branch].copy()

    if b.empty:
        continue

    b["has_prob"] = b["prob_cols"].apply(
        lambda x: len(x) > 0
    )

    b = b.sort_values(
        ["has_prob", "score", "subjects"],
        ascending=[False, False, False]
    )

    selected[branch] = b.iloc[0]

    r = b.iloc[0]

    print()
    print(f"{branch}")
    print("  ", r["path"])
    print("  ID:", r["id_col"])
    print("  Probability:", r["prob_cols"])

print()
print("=" * 90)
print("CREATING PATIENT-LEVEL FEATURES")
print("=" * 90)

tables = {}

for branch, r in selected.items():

    path = Path(r["path"])
    df = pd.read_csv(path)

    id_col = r["id_col"]

    patient_id = (
        df[id_col]
        .astype(str)
        .str.strip()
    )

    probs = r["prob_cols"]

    if probs:

        # Pick disease-specific probability where possible.
        chosen = probs[0]

        keywords = {
            "Obstructive": ["obstructive", "copd"],
            "Restrictive": ["restrictive", "ild"],
            "Pleural": ["pleural"],
            "Vascular": ["pulmonary_hypertension", "hypertension"],
            "Neoplastic": ["neoplastic", "cancer"],
            "Infectious": ["infectious", "pneumonia"]
        }

        for col in probs:

            n = norm(col)

            if any(
                k in n
                for k in keywords.get(branch, [])
            ):
                chosen = col
                break

        score = pd.to_numeric(
            df[chosen],
            errors="coerce"
        )

        source = "probability"

    else:

        hard = r["hard_col"]

        if hard is None:
            print(branch, "SKIPPED — no score column")
            continue

        score = pd.to_numeric(
            df[hard],
            errors="coerce"
        )

        chosen = hard
        source = "hard_prediction"

    score_name = branch.lower() + "_score"

    temp = pd.DataFrame({
        "patient_id": patient_id,
        score_name: score
    })

    temp = temp[
        (temp["patient_id"] != "")
        & (temp["patient_id"] != "nan")
    ]

    # Patient-level aggregation.
    temp = (
        temp
        .groupby("patient_id", as_index=False)
        [score_name]
        .mean()
    )

    tables[branch] = temp

    print(
        f"{branch:12s}: "
        f"{len(temp):4d} patients | "
        f"{source} | "
        f"{chosen}"
    )

print()
print("=" * 90)
print("MERGING BRANCHES")
print("=" * 90)

fusion = None

for branch, table in tables.items():

    if fusion is None:
        fusion = table.copy()

    else:
        fusion = fusion.merge(
            table,
            on="patient_id",
            how="outer"
        )

fusion = fusion.sort_values(
    "patient_id"
).reset_index(drop=True)

all_path = (
    OUT /
    "patient_level_fusion_features_all.csv"
)

fusion.to_csv(
    all_path,
    index=False
)

score_cols = [
    c for c in fusion.columns
    if c.endswith("_score")
]

complete = fusion.dropna(
    subset=score_cols
)

complete_path = (
    OUT /
    "patient_level_fusion_features_complete.csv"
)

complete.to_csv(
    complete_path,
    index=False
)

print()
print("Feature columns:")

for c in score_cols:
    print(" ", c)

print()
print("Total patients:", len(fusion))
print("Complete patients:", len(complete))

print()
print("=" * 90)
print("BRANCH COVERAGE")
print("=" * 90)

for branch in BRANCHES:

    col = branch.lower() + "_score"

    if col not in fusion.columns:
        print(f"{branch:12s}: MISSING")
        continue

    n = fusion[col].notna().sum()

    print(
        f"{branch:12s}: "
        f"{n:4d} patients"
    )

print()
print("=" * 90)
print("OUTPUT")
print("=" * 90)

print(all_path)
print(complete_path)
print(OUT / "fusion_all_candidates.csv")

print()

if len(score_cols) == 6:
    print("STATUS: SIX-BRANCH FUSION TABLE READY")
else:
    print(
        "STATUS:",
        len(score_cols),
        "BRANCHES FOUND — NOT YET READY FOR SIX-BRANCH FUSION"
    )

print()
print("No missing values were replaced with zero.")
print("No model was retrained.")
print("Repeated recordings were aggregated at patient level.")