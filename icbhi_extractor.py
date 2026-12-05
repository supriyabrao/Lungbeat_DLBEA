"""
============================================================
ARCE Framework

ICBHI Ground Truth Respiratory Cycle Extractor

Author : Supriya Rao
============================================================
"""

import librosa
import soundfile as sf
import pandas as pd

from pathlib import Path
from tqdm import tqdm

from config import *

# ============================================================
# ICBHI PATHS
# ============================================================

ICBHI_DATA_DIR = Path(r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database\Respiratory_Sound_Database\audio_and_txt_files")

OUTPUT_DIR = DATASET_DIR / "canonical_lung_beats" / "icbhi"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

manifest = []


# ============================================================
# READ ANNOTATION FILE
# ============================================================

def read_annotation(txt_file):

    df = pd.read_csv(
        txt_file,
        sep="\t",
        header=None
    )

    df.columns = [
        "start",
        "end",
        "crackle",
        "wheeze"
    ]

    return df


# ============================================================
# EXTRACT CYCLES FROM ONE RECORDING
# ============================================================

def extract_cycles(wav_file):

    txt_file = wav_file.with_suffix(".txt")

    if not txt_file.exists():

        print(f"Missing annotation : {txt_file.name}")

        return

    audio, sr = librosa.load(
        wav_file,
        sr=TARGET_SAMPLE_RATE,
        mono=True
    )

    annotations = read_annotation(txt_file)

    for idx, row in annotations.iterrows():

        start_sample = int(row.start * sr)

        end_sample = int(row.end * sr)

        cycle = audio[start_sample:end_sample]

        cycle_name = (
            wav_file.stem
            +
            f"_cycle_{idx:03d}.wav"
        )

        output_path = OUTPUT_DIR / cycle_name

        sf.write(
            output_path,
            cycle,
            sr
        )

        manifest.append({

            "patient": wav_file.stem,

            "cycle_name": cycle_name,

            "start_time": row.start,

            "end_time": row.end,

            "duration": row.end - row.start,

            "crackle": int(row.crackle),

            "wheeze": int(row.wheeze),

            "sample_rate": sr

        })


# ============================================================
# PROCESS DATASET
# ============================================================

def process_dataset():

    print("=" * 70)
    print("ICBHI Ground Truth Respiratory Cycle Extraction")
    print("=" * 70)

    print("\nDataset Folder")

    print(ICBHI_DATA_DIR)

    if not ICBHI_DATA_DIR.exists():

        print("\nERROR : Folder not found")

        return

    wav_files = sorted(

        ICBHI_DATA_DIR.rglob("*.wav")

    )

    print("\nTotal Recordings :", len(wav_files))

    if len(wav_files) == 0:

        print("\nNo wav files found.")

        return

    for wav in tqdm(wav_files):

        extract_cycles(wav)

    manifest_df = pd.DataFrame(manifest)

    manifest_path = OUTPUT_DIR / "cycle_manifest.csv"

    manifest_df.to_csv(

        manifest_path,

        index=False

    )

    print("\n================================================")

    print("Respiratory Cycles Extracted :", len(manifest_df))

    print("Manifest :", manifest_path)

    print("Cycle Folder :", OUTPUT_DIR)

    print("================================================")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    process_dataset()