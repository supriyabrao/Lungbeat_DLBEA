"""
============================================================
ARCE V2
Adaptive Respiratory Cycle Extraction Framework

Configuration File

Author : Supriya Rao
============================================================
"""

from pathlib import Path

# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

# ============================================================
# DATASET PATHS
# ============================================================

DATASET_DIR = PROJECT_ROOT / "datasets"

# ----------------------------------------------------------------
# IMPORTANT
# ----------------------------------------------------------------
# If you want to use the processed audio from your OLD project,
# replace the path below with the exact location.
#
# Example:
#
# PROCESSED_AUDIO_DIR = Path(
#     r"C:\Users\supri\Desktop\obstructive_a\DLBEA_Framework\datasets\processed_audio"
# )
#
# Otherwise leave it as:
# ----------------------------------------------------------------

PROCESSED_AUDIO_DIR = DATASET_DIR / "processed_audio"

RAW_AUDIO_DIR = DATASET_DIR / "raw_audio"

RESPIRATORY_CYCLE_DIR = DATASET_DIR / "respiratory_cycles"

FEATURE_DIR = DATASET_DIR / "features"

NORMALIZED_FEATURE_DIR = DATASET_DIR / "normalized_features"

MANIFEST_DIR = DATASET_DIR / "manifests"

# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = PROJECT_ROOT / "outputs"

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

PLOT_DIR = OUTPUT_DIR / "plots"

LOG_DIR = OUTPUT_DIR / "logs"

# ============================================================
# AUDIO
# ============================================================

TARGET_SAMPLE_RATE = 16000

MONO = True

# ============================================================
# FILTER
# ============================================================

LOWCUT_FREQ = 100

HIGHCUT_FREQ = 2000

FILTER_ORDER = 4

# ============================================================
# ENVELOPE
# ============================================================

SMOOTHING_WINDOW = 1001


SMOOTHING_POLYORDER = 3

# ============================================================
# ARCE PARAMETERS
# ============================================================

ACTIVITY_THRESHOLD_FACTOR = 0.20

MERGE_GAP_DURATION = 0.30

MIN_CYCLE_DURATION = 0.80

MAX_CYCLE_DURATION = 6.00

MIN_CYCLE_ENERGY = 0.005

# ============================================================
# FEATURE EXTRACTION
# ============================================================

N_MELS = 128

N_FFT = 1024

HOP_LENGTH = 512

WIN_LENGTH = 1024

# ============================================================
# TRAINING
# ============================================================

BATCH_SIZE = 32

EPOCHS = 40

LEARNING_RATE = 3e-4

NUM_CLASSES = 9

RANDOM_SEED = 42

# ============================================================
# CREATE DIRECTORIES
# ============================================================

DIRECTORIES = [

    DATASET_DIR,

    RAW_AUDIO_DIR,

    RESPIRATORY_CYCLE_DIR,

    FEATURE_DIR,

    NORMALIZED_FEATURE_DIR,

    MANIFEST_DIR,

    OUTPUT_DIR,

    CHECKPOINT_DIR,

    PLOT_DIR,

    LOG_DIR

]

for directory in DIRECTORIES:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

# ============================================================
# VERIFY CONFIGURATION
# ============================================================

# ============================================================
# VERIFY DATASET
# ============================================================

def verify_paths():

    print("=" * 70)

    print("PROJECT ROOT")
    print(PROJECT_ROOT)

    print("\nPROCESSED AUDIO DIRECTORY")
    print(PROCESSED_AUDIO_DIR)

    print("\nExists :", PROCESSED_AUDIO_DIR.exists())

    if not PROCESSED_AUDIO_DIR.exists():

        return

    disease_folders = [

        folder

        for folder in PROCESSED_AUDIO_DIR.iterdir()

        if folder.is_dir()

    ]

    print("\nDisease Folders Found :", len(disease_folders))

    print()

    for folder in disease_folders:

        wav_files = list(folder.glob("*.wav"))

        print(f"{folder.name:20s} {len(wav_files)} wav files")

    print("=" * 70)


if __name__ == "__main__":

    verify_paths()