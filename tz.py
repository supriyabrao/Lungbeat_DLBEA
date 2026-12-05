
from pathlib import Path
import zipfile

# ICBHI dataset folder
source_folder = Path(
    r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database\Respiratory_Sound_Database\audio_and_txt_files"
)

# ZIP output path
zip_path = source_folder.parent / "ICBHI_txt_annotations.zip"

if not source_folder.exists():
    raise FileNotFoundError(f"Folder not found: {source_folder}")

# Find only TXT files, including those in subfolders
txt_files = list(source_folder.rglob("*.txt"))

if not txt_files:
    raise FileNotFoundError("No .txt annotation files found.")

with zipfile.ZipFile(
    zip_path, mode="w", compression=zipfile.ZIP_DEFLATED
) as zip_file:

    for txt_file in txt_files:
        # Preserve relative folder structure
        archive_name = txt_file.relative_to(source_folder)
        zip_file.write(txt_file, arcname=str(archive_name))

print("ZIP created successfully!")
print(f"TXT files included: {len(txt_files)}")
print(f"ZIP location: {zip_path}")
