from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fusion_results"

MASTER = OUT / "fusion_64_subject_readiness.csv"

# Canonical identity table
INV = ROOT / "_all_manifests_extracted" / "all_manifests" / "recording_inventory_with_resolved_subjects.csv"

# Branch files
PLEURAL = ROOT / "results" / "Pleural" / "ResNet18" / "resnet18_pleural_test_predictions.csv"
RESTRICTIVE = ROOT / "results" / "Restrictive" / "BRACETS_ILD" / "ResNet18" / "resnet18_all_subjects_out_of_fold_predictions.csv"
VASCULAR = ROOT / "models" / "vascular" / "vascular_resnet18_test_predictions.csv"
NEOPLASTIC = ROOT / "Neoplastic_ResNet50_Results-20260903T075844Z-1-001" / "Neoplastic_ResNet50_Results" / "resnet18_groupaware_predictions.csv"

fusion = pd.read_csv(MASTER)
subjects = set(fusion["subject_id_resolved"].astype(str).str.upper())

inv = pd.read_csv(INV)

print("="*80)
print("REAL PATIENT IDENTITY MAPPING")
print("="*80)

print("\nCanonical subjects:", len(subjects))

# ------------------------------------------------------------
# Canonical numeric patient_id -> resolved subject
# ------------------------------------------------------------
patient_map = {}

for _, r in inv.iterrows():
    pid = r.get("patient_id")
    sid = r.get("subject_id_resolved")

    if pd.notna(pid) and pd.notna(sid):
        try:
            pid_int = str(int(float(pid)))
            patient_map[pid_int] = str(sid).upper()
        except:
            pass

print("Canonical numeric patient IDs:", len(patient_map))

# ------------------------------------------------------------
# helper: extract filename / recording identity
# ------------------------------------------------------------
def possible_subjects(value):
    s = str(value)

    found = set()

    # Direct Pxx / Hxxx
    for m in re.findall(r"(H\d{3}|P\d+)", s, flags=re.I):
        found.add(m.upper())

    # Numeric patient ID immediately associated with identifier
    return found


def report_branch(name, path):
    print("\n" + "-"*80)
    print(name)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        return

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    direct = set()
    numeric_candidates = set()
    recording_matches = set()

    # A) Any explicit Pxx/Hxxx anywhere
    for col in df.columns:
        for v in df[col].dropna().astype(str):
            direct |= possible_subjects(v)

    direct_valid = direct & subjects

    # B) numeric patient_id / subject_id
    for col in ["patient_id", "patient_or_case_id", "subject_id"]:
        if col in df.columns:
            for v in df[col].dropna().astype(str):
                try:
                    n = str(int(float(v)))
                    numeric_candidates.add(n)
                except:
                    pass

    numeric_valid = {
        patient_map[n]
        for n in numeric_candidates
        if n in patient_map and patient_map[n] in subjects
    }

    # C) Exact recording identity matching
    canonical_recordings = {}

    for _, r in inv.iterrows():
        for col in ["recording", "filename"]:
            value = r.get(col)
            if pd.notna(value):
                key = str(value).strip().lower()
                canonical_recordings[key] = str(r["subject_id_resolved"]).upper()

    for col in ["recording_id", "segment_path", "feature_path", "path"]:
        if col in df.columns:
            for v in df[col].dropna().astype(str):
                s = v.strip().lower()

                # Exact recording / filename match
                if s in canonical_recordings:
                    recording_matches.add(canonical_recordings[s])
                    continue

                # Basename match
                base = Path(s).name
                if base in canonical_recordings:
                    recording_matches.add(canonical_recordings[base])
                    continue

                # Search canonical recording names contained in path
                for rec, sid in canonical_recordings.items():
                    if rec and rec in s:
                        recording_matches.add(sid)
                        break

    all_valid = (direct_valid | numeric_valid | recording_matches) & subjects

    print("Direct P/H IDs:", len(direct_valid), sorted(direct_valid))
    print("Numeric patient-ID matches:", len(numeric_valid), sorted(numeric_valid))
    print("Exact recording/filename matches:", len(recording_matches), sorted(recording_matches))
    print("TOTAL defensible matches:", len(all_valid), sorted(all_valid))

    if numeric_candidates:
        print("Raw numeric IDs seen:", sorted(numeric_candidates, key=lambda x: int(x))[:100])

# ------------------------------------------------------------
# Run
# ------------------------------------------------------------
report_branch("PLEURAL", PLEURAL)
report_branch("RESTRICTIVE / ILD", RESTRICTIVE)
report_branch("VASCULAR", VASCULAR)
report_branch("NEOPLASTIC", NEOPLASTIC)

print("\n" + "="*80)
print("IDENTITY MAPPING COMPLETE")
print("="*80)
