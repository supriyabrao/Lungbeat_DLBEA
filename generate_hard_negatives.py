"""
============================================================
ARCE V4

Hard Negative Generator

Creates difficult negative respiratory windows
from ICBHI recordings.

Author : Supriya Rao
============================================================
"""

import librosa
import soundfile as sf
import pandas as pd
import random

from pathlib import Path

from config import *

# ============================================================
# PATHS
# ============================================================

ICBHI_DIR = DATASET_DIR / r"C:\Users\supri\Desktop\obstructive_a\3\ICBHI_final_database\Respiratory_Sound_Database\audio_and_txt_files"

OUTPUT_DIR = DATASET_DIR / "hard_negative_beats"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET_SR = 16000

SHIFT_RANGE = 0.5       # seconds

# ============================================================
# READ ANNOTATIONS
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
# SAVE NEGATIVE
# ============================================================

def save_negative(audio,
                  sr,
                  start,
                  end,
                  filename):

    start = max(0.0, start)

    end = min(len(audio)/sr, end)

    if end <= start:

        return

    s = int(start*sr)

    e = int(end*sr)

    beat = audio[s:e]

    if len(beat) < sr:

        return

    sf.write(

        OUTPUT_DIR / filename,

        beat,

        sr

    )

# ============================================================
# MAIN
# ============================================================

wav_files = sorted(

    ICBHI_DIR.glob("*.wav")

)

print("="*60)

print("Generating Hard Negatives")

print("="*60)

count = 0

for wav in wav_files:

    txt = wav.with_suffix(".txt")

    if not txt.exists():

        continue

    audio, sr = librosa.load(

        wav,

        sr=TARGET_SR,

        mono=True

    )

    ann = read_annotation(txt)

    for idx, row in ann.iterrows():

        start = float(row.start)

        end = float(row.end)

        duration = end-start

        # -----------------------------------------
        # Shift Left
        # -----------------------------------------

        shift = random.uniform(
            0.2,
            SHIFT_RANGE
        )

        save_negative(

            audio,
            sr,

            start-shift,

            end-shift,

            wav.stem +
            f"_L_{idx}.wav"

        )

        # -----------------------------------------
        # Shift Right
        # -----------------------------------------

        shift = random.uniform(
            0.2,
            SHIFT_RANGE
        )

        save_negative(

            audio,
            sr,

            start+shift,

            end+shift,

            wav.stem +
            f"_R_{idx}.wav"

        )

        # -----------------------------------------
        # First Half
        # -----------------------------------------

        mid = start + duration/2

        save_negative(

            audio,
            sr,

            start,

            mid,

            wav.stem +
            f"_FH_{idx}.wav"

        )

        # -----------------------------------------
        # Second Half
        # -----------------------------------------

        save_negative(

            audio,
            sr,

            mid,

            end,

            wav.stem +
            f"_SH_{idx}.wav"

        )

        count += 4

print()

print("Hard Negatives Generated :", count)

print()

print("Saved To")

print(OUTPUT_DIR)

print()

print("="*60)