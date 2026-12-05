from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fusion_results"

MASTER = OUT / "fusion_64_subject_readiness.csv"
df = pd.read_csv(MASTER)

subjects = set(df["subject_id_resolved"].astype(str).str.upper())

def norm(x):
    return str(x).strip().upper()

def subject_from_text(x):
    s = str(x)
    patterns = [
        r"(H\d{3})",
        r"(P\d+)"
    ]
    for p in patterns:
        m = re.search(p, s, re.I)
        if m:
            return m.group(1).upper()
    return None

def inspect_file(label, path):
    print("\n" + "="*70)
    print(label)
    print("="*70)

    if not path.exists():
        print("NOT FOUND:", path)
        return

    try:
        x = pd.read_csv(path)
    except Exception as e:
        print("READ ERROR:", e)
        return

    print("Rows:", len(x))
    print("Columns:", list(x.columns))

    candidate_cols = []
    for c in x.columns:
        cl = c.lower()
        if any(k in cl for k in [
            "subject", "patient", "case", "recording",
            "path", "file", "filename", "sample", "id"
        ]):
            candidate_cols.append(c)

    print("Candidate identity columns:", candidate_cols)

    found = set()

    for c in candidate_cols:
        for v in x[c].dropna().astype(str):
            sid = subject_from_text(v)
            if sid:
                found.add(sid)

    valid = found & subjects

    print("Subject IDs detected:", len(found))
    print("IDs matching 64-subject cohort:", len(valid))

    if valid:
        print("Matched:", sorted(valid, key=lambda z: (z[0], int(z[1:]))))

# ============================================================
# BRANCH 2: PLEURAL
# ============================================================
inspect_file(
    "PLEURAL",
    ROOT / "results" / "Pleural" / "ResNet18" /
    "resnet18_pleural_test_predictions.csv"
)

# ============================================================
# BRANCH 3: RESTRICTIVE
# ============================================================
inspect_file(
    "RESTRICTIVE / ILD",
    ROOT / "results" / "Restrictive" / "BRACETS_ILD" /
    "ResNet18" / "resnet18_all_subjects_out_of_fold_predictions.csv"
)

# ============================================================
# BRANCH 4: VASCULAR
# ============================================================
inspect_file(
    "VASCULAR",
    ROOT / "models" / "vascular" /
    "vascular_resnet18_test_predictions.csv"
)

# ============================================================
# BRANCH 5: NEOPLASTIC
# ============================================================
possible_neoplastic = [
    ROOT / "Neoplastic_ResNet50_Results-20260903T075844Z-1-001" /
    "Neoplastic_ResNet50_Results" / "resnet18_groupaware_predictions.csv",
    ROOT / "results" / "Neoplastic" / "resnet18_groupaware_predictions.csv"
]

found_neoplastic = False

for p in possible_neoplastic:
    if p.exists():
        inspect_file("NEOPLASTIC", p)
        found_neoplastic = True
        break

if not found_neoplastic:
    print("\n" + "="*70)
    print("NEOPLASTIC")
    print("="*70)
    print("Prediction CSV not found in the expected locations.")

print("\n" + "="*70)
print("STAGE 2 COMPLETE")
print("="*70)
print("Do NOT merge these branches yet.")
print("We will only merge branches with demonstrably valid patient identity mapping.")
