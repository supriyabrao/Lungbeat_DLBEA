import librosa
import pandas as pd

from pathlib import Path

from config import DATASET_DIR

from arce.pipeline import ARCE
from arce.filter_clbm import CLBM
from arce.crcs import load_profile
from arce.save_cycles import save_cycles


# --------------------------------------------------
# INPUT
# --------------------------------------------------

AUDIO = r"C:\Users\supri\Desktop\obstructive_a\2\RespiratoryDatabase@TR\H002_L1.wav"

# --------------------------------------------------
# LOAD CLBM
# --------------------------------------------------

reference = pd.read_csv(
    DATASET_DIR /
    "canonical_features" /
    "canonical_features.csv"
)

feature_columns = list(
    reference.drop(columns=["file"]).columns
)

clbm = CLBM(
    DATASET_DIR /
    "canonical_model" /
    "clbm.pkl",
    feature_columns
)

profile = load_profile(
    DATASET_DIR /
    "canonical_profile" /
    "canonical_profile.json"
)

# --------------------------------------------------
# CREATE PIPELINE
# --------------------------------------------------

pipeline = ARCE(
    clbm,
    feature_columns,
    profile
)

# --------------------------------------------------
# RUN PIPELINE
# --------------------------------------------------

cycles = pipeline.run(AUDIO)

# --------------------------------------------------
# LOAD AUDIO
# --------------------------------------------------

audio, sr = librosa.load(
    AUDIO,
    sr=16000,
    mono=True
)

# --------------------------------------------------
# SAVE CYCLES
# --------------------------------------------------

manifest = save_cycles(
    audio=audio,
    sr=sr,
    cycles=cycles,
    output_dir="datasets/arce_cycles/COPD",
    recording_name="H002_L1",
    label="COPD"
)

print()
print(manifest)