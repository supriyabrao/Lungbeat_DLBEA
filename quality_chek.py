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