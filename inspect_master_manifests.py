from pathlib import Path
import pandas as pd
import json

PROJECT_ROOT = Path(r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA")
MANIFEST_ROOT = PROJECT_ROOT / "master_framework" / "manifests"
OUTPUT_ROOT = PROJECT_ROOT / "master_framework"

SUPPORTED = {".csv", ".tsv", ".xlsx", ".xls", ".json"}

# Keywords used only for identifying useful columns
COLUMN_GROUPS = {
    "patient_id": [
        "patient_id", "patientid", "patient", "subject_id",
        "subjectid", "subject", "participant_id", "participant"
    ],
    "recording_id": [
        "recording_id", "recordingid", "recording", "sample_id",
        "sampleid", "segment_id", "segmentid", "file_id"
    ],
    "audio_path": [
        "audio_path", "audio", "wav", "wav_path", "file",
        "file_path", "filepath", "filename", "path"
    ],
    "label": [
        "label", "class", "target", "diagnosis", "disease",
        "condition", "category"
    ],
    "split": [
        "split", "set", "subset", "partition"
    ]
}


def normalize_column(col):
    return (
        str(col)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def find_matching_columns(columns, keywords):
    matches = []

    normalized = {
        col: normalize_column(col)
        for col in columns
    }

    for original, norm in normalized.items():
        for keyword in keywords:
            if keyword in norm:
                matches.append(original)
                break

    return matches


def inspect_file(path, category):
    result = {
        "category": category,
        "file": path.name,
        "full_path": str(path),
        "extension": path.suffix.lower(),
        "rows": None,
        "columns": None,
        "patient_columns": "",
        "recording_columns": "",
        "audio_columns": "",
        "label_columns": "",
        "split_columns": "",
        "status": "OK",
        "error": ""
    }

    try:

        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path, nrows=5)

        elif path.suffix.lower() == ".tsv":
            df = pd.read_csv(path, sep="\t", nrows=5)

        elif path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(path, nrows=5)

        elif path.suffix.lower() == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):
                df = pd.DataFrame(data)

            elif isinstance(data, dict):
                df = pd.DataFrame(data)

            else:
                df = pd.DataFrame()

        else:
            return result

        columns = list(df.columns)

        result["columns"] = " | ".join(map(str, columns))

        result["patient_columns"] = " | ".join(
            map(str, find_matching_columns(
                columns, COLUMN_GROUPS["patient_id"]
            ))
        )

        result["recording_columns"] = " | ".join(
            map(str, find_matching_columns(
                columns, COLUMN_GROUPS["recording_id"]
            ))
        )

        result["audio_columns"] = " | ".join(
            map(str, find_matching_columns(
                columns, COLUMN_GROUPS["audio_path"]
            ))
        )

        result["label_columns"] = " | ".join(
            map(str, find_matching_columns(
                columns, COLUMN_GROUPS["label"]
            ))
        )

        result["split_columns"] = " | ".join(
            map(str, find_matching_columns(
                columns, COLUMN_GROUPS["split"]
            ))
        )

        # Get actual row count without loading huge files completely
        try:
            if path.suffix.lower() == ".csv":
                result["rows"] = sum(
                    1 for _ in open(
                        path,
                        "r",
                        encoding="utf-8",
                        errors="ignore"
                    )
                ) - 1

            elif path.suffix.lower() == ".tsv":
                result["rows"] = sum(
                    1 for _ in open(
                        path,
                        "r",
                        encoding="utf-8",
                        errors="ignore"
                    )
                ) - 1

            else:
                result["rows"] = "see file"

        except Exception:
            result["rows"] = "unknown"

    except Exception as e:
        result["status"] = "ERROR"
        result["error"] = str(e)

    return result


# ============================================================
# MAIN
# ============================================================

print("=" * 80)
print("MASTER MANIFEST INSPECTION")
print("=" * 80)

if not MANIFEST_ROOT.exists():
    raise FileNotFoundError(
        f"Manifest folder not found:\n{MANIFEST_ROOT}"
    )

all_results = []

categories = [
    "obstructive",
    "restrictive",
    "infectious",
    "vascular",
    "neoplastic",
    "pleural"
]

for category in categories:

    category_dir = MANIFEST_ROOT / category

    print(f"\n{'=' * 80}")
    print(f"CATEGORY: {category.upper()}")
    print(f"{'=' * 80}")

    if not category_dir.exists():
        print("Folder not found.")
        continue

    files = [
        f for f in category_dir.rglob("*")
        if f.is_file() and f.suffix.lower() in SUPPORTED
    ]

    print(f"Files found: {len(files)}")

    for file in files:

        result = inspect_file(file, category)
        all_results.append(result)

        print("\nFile:", file.name)
        print("Rows:", result["rows"])
        print("Columns:", result["columns"])

        print(
            "Patient columns:",
            result["patient_columns"] or "NONE FOUND"
        )

        print(
            "Recording columns:",
            result["recording_columns"] or "NONE FOUND"
        )

        print(
            "Audio columns:",
            result["audio_columns"] or "NONE FOUND"
        )

        print(
            "Label columns:",
            result["label_columns"] or "NONE FOUND"
        )

        print(
            "Split columns:",
            result["split_columns"] or "NONE FOUND"
        )

        if result["status"] == "ERROR":
            print("ERROR:", result["error"])


# Save inventory
inventory = pd.DataFrame(all_results)

output_file = OUTPUT_ROOT / "manifest_inventory.csv"
inventory.to_csv(output_file, index=False)

print("\n")
print("=" * 80)
print("INSPECTION COMPLETE")
print("=" * 80)
print(f"Total files inspected: {len(inventory)}")
print(f"Inventory saved to:\n{output_file}")
print("=" * 80)